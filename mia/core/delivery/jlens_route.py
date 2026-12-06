"""Jacobian-lens hand-off for the delivered read route (``MIA_WORKER=jlens``).

A request carries ``output_jlens = {"layers": [...], "top_k": 10}`` (a JSON string in ``vllm_xargs``). At request time
:func:`normalize` checks it against the loaded lens, makes the capture include every layer the lens needs plus the final
layer (the reference), and :func:`register` remembers the checked spec under the request's delivery keys. At read time the
route :func:`peek`s it, :func:`apply` sends the delivered rows to the worker's ``jlens_apply`` and adds the lens tensors to
the delivery, and :func:`forget` drops the spec once the delivery was sent. Raw rows go back only for layers named in
``output_hidden_states`` (none when it is absent).

Added tensors, per sample ``j`` and lens layer ``L`` (MIA numbering, the final layer ``n_layers`` always included):
``{j}/{L}/lens_ids`` int32 [rows, k], ``{j}/{L}/lens_logprobs`` float32 [rows, k],
``{j}/{L}/lens_kl`` float32 [rows]  (``KL(final || lens_L)``).
"""
from __future__ import annotations

from collections import OrderedDict
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from mia.errors import MiaConfigurationError, MiaRequestError
from mia.jlens.wire import pack, unpack

MAX_TOP_K = 100
SPECS_MAX = 65536             # bounded: a request that never reads its delivery leaks one small dict, not forever
CHUNK_BYTES = 32 << 20        # rows per jlens_apply call are cut so the pickled rows stay near this size
_SPECS: "OrderedDict[str, dict]" = OrderedDict()
_INFO_ATTR = "_mia_jlens_info"
_FIELDS = (("ids", "lens_ids"), ("logprobs", "lens_logprobs"), ("kl", "lens_kl"))


class JLensError(RuntimeError):
    """The lens readout of a delivery failed (the delivery is kept, so the read can be retried)."""


def engine_has_jlens(engine) -> bool:
    """True when ``engine`` was started with the jlens worker class."""
    for obj in (getattr(engine, "vllm_config", None),
                getattr(getattr(engine, "llm_engine", None), "vllm_config", None)):
        ext = getattr(getattr(obj, "parallel_config", None), "worker_extension_cls", None)
        if ext:
            return "jlensworker" in str(ext).lower()
    return False


async def engine_lens_info(engine) -> dict:
    """What the worker's lens serves (``jlens_info``), asked once per engine."""
    got = getattr(engine, _INFO_ATTR, None)
    if got is None:
        res = await engine.collective_rpc("jlens_info")
        got = next((r for r in res or () if isinstance(r, dict)), None)
        if got is None:
            raise MiaConfigurationError("jlens: the worker returned no lens info")
        setattr(engine, _INFO_ATTR, got)
    return got


def normalize(raw: Any, hs: Any, info: dict) -> Tuple[dict, Any]:
    """Check a request's ``output_jlens`` against the lens; return ``(spec, capture)``.

    ``hs`` is the request's ``output_hidden_states`` (None, a layer list, or True / 1 for every layer). ``spec`` is
    ``{"layers": sorted layers incl. the final one, "top_k", "rows": None | True | [layers], "capture": True | [layers]}``;
    ``capture`` is what the request must capture: the raw-row layers plus every lens layer plus the final layer.
    """
    if not isinstance(raw, dict):
        raise MiaRequestError('output_jlens must be an object like {"layers": [10, 20], "top_k": 10}')
    unknown = sorted(set(raw) - {"layers", "top_k"})
    if unknown:
        raise MiaRequestError(f"output_jlens: unknown field(s) {unknown}; allowed: layers, top_k")
    layers = raw.get("layers")
    if not isinstance(layers, (list, tuple)) or not layers:
        raise MiaRequestError("output_jlens.layers must be a non-empty list of MIA layers (1-based)")
    try:
        layers = sorted({int(L) for L in layers})
        top_k = int(raw.get("top_k", 10))
    except (TypeError, ValueError) as e:
        raise MiaRequestError(f"output_jlens: layers and top_k must be integers ({e})") from None
    if not 1 <= top_k <= MAX_TOP_K:
        raise MiaRequestError(f"output_jlens.top_k must be in 1..{MAX_TOP_K}, got {top_k}")
    served, n = list(info["layers"]), int(info["n_layers"])
    bad = [L for L in layers if L not in served]
    if bad:
        raise MiaRequestError(
            f"output_jlens.layers {bad} are not served by the lens loaded on this server (source "
            f"{info.get('source')!r}; serves MIA layers {served[0]}..{served[-1]}"
            f"{'' if len(served) == served[-1] - served[0] + 1 else ', with gaps: ' + str(served)}).")
    layers = sorted(set(layers) | {n})
    if isinstance(hs, (list, tuple)):
        rows = sorted({int(L) for L in hs})
    elif hs is None:
        rows = None
    else:         # True arrives as the int 1 through vllm_xargs; like a plain request, anything else means every layer
        rows = True
    capture: Any = True if rows is True else sorted(set(rows or ()) | set(layers))
    return {"layers": layers, "top_k": top_k, "rows": rows, "capture": capture}, capture


def register(keys: Sequence[str], spec: dict) -> None:
    for k in keys:
        _SPECS[str(k)] = spec
        _SPECS.move_to_end(str(k))
    while len(_SPECS) > SPECS_MAX:
        _SPECS.popitem(last=False)


def peek(keys: Optional[Sequence[str]]) -> Optional[dict]:
    for k in keys or ():
        s = _SPECS.get(str(k))
        if s is not None:
            return s
    return None


def forget(keys: Sequence[str]) -> None:
    for k in keys or ():
        _SPECS.pop(str(k), None)


async def apply(engine, samples: List[Dict[int, torch.Tensor]], spec: dict
                ) -> Tuple[List[Dict[int, torch.Tensor]], Dict[str, torch.Tensor], dict]:
    """Lens readout of delivered ``samples`` (``[{layer: [rows, d]}]``).

    Returns ``(samples without the raw layers the request did not ask for, lens tensors by wire name, metadata)``.
    Rows are independent, so a long sample is cut into row chunks and read out chunk by chunk.
    """
    info = await engine_lens_info(engine)
    n = int(info["n_layers"])
    need = list(spec["layers"])
    rows_ask = spec["rows"]
    wire = {"layers": need, "top_k": spec["top_k"]}
    extras: Dict[str, torch.Tensor] = {}
    kept: List[Dict[int, torch.Tensor]] = []
    for j, s in enumerate(samples):
        missing = [L for L in need if L not in s]
        if missing:
            raise JLensError(f"jlens: layers {missing} were not delivered for sample {j} (got {sorted(s)})")
        ref = s[n]
        if ref.dim() != 2:
            raise JLensError(f"jlens: sample {j} layer {n} has shape {tuple(ref.shape)}, want [rows, hidden]")
        n_rows, d = ref.shape
        per = max(1, CHUNK_BYTES // (len(need) * d * max(ref.element_size(), 1)))
        parts: List[dict] = []
        for r0 in range(0, n_rows, per):
            rows = {str(L): pack(s[L][r0:r0 + per]) for L in need}   # string keys, bytes: safe through the RPC encoder
            res = await engine.collective_rpc("jlens_apply", args=(rows, wire))
            got = next((r for r in res or () if r is not None), None)
            if got is None:
                raise JLensError("jlens: jlens_apply returned nothing")
            parts.append(got)
        for L in need:
            for field, name in _FIELDS:
                t = torch.cat([unpack(p[str(L)][field]) for p in parts]) if parts else torch.empty(0)
                extras[f"{j}/{L}/{name}"] = t.to(torch.uint8) if t.dtype == torch.bool else t
        kept.append({L: t for L, t in s.items() if rows_ask is True or (rows_ask and L in rows_ask)})
    meta = {"layers": need, "top_k": spec["top_k"], "n_layers": n, "source": info.get("source"),
            "n_prompts": info.get("n_prompts"), "rows": rows_ask}
    return kept, extras, meta
