"""Jacobian-lens worker (``MIA_WORKER=jlens``): hidden-state capture plus a server-side lens readout.

Capture is inherited unchanged from :class:`HSCaptureWorker`. On top of it this worker holds one lens (``MIA_JLENS``)
on the GPU and answers two RPCs:

  * ``jlens_info()``: what is loaded (source, layers in MIA numbering, d_model, prompts it was fitted on).
  * ``jlens_apply(rows, spec)``: ``rows = {L: [n, d] tensor}`` (MIA layers, including the final layer as the reference),
    ``spec = {"layers": [...], "top_k": k}``. Applies J, the model's own final norm and ``compute_logits`` (so soft-capping
    and tied or untied heads come for free) and returns small CPU tensors, see :func:`mia.jlens.apply.apply_lens`.

``MIA_JLENS`` is a local path, or ``<hub repo>:<file in repo>`` (revision from ``MIA_JLENS_REVISION``). Single GPU only.
The lens is read lazily on first use and also checked at hook install, so a bad setup fails the server start.
"""
from __future__ import annotations

import os
import re
from typing import Any, Dict, Optional

import torch

from mia.errors import MiaConfigurationError
from mia.jlens.apply import apply_lens
from mia.jlens.wire import pack, unpack
from mia.workers.hs_capture_worker import HSCaptureWorker

JLENS_ENV = "MIA_JLENS"
JLENS_REVISION_ENV = "MIA_JLENS_REVISION"
MAX_TOP_K = 100

_NORM_NAME = re.compile(r"(^|\.)(norm|ln_f|final_layernorm|final_layer_norm|final_norm)$")
_LAYER_STACK = re.compile(r"(^|\.)(layers|h|blocks)(\.|$)")


def resolve_lens_path(spec: str, revision: Optional[str] = None) -> str:
    """A local file as is; ``repo:file`` is fetched from the Hugging Face Hub."""
    if os.path.exists(spec):
        return spec
    if ":" not in spec:
        raise MiaConfigurationError(
            f"{JLENS_ENV}={spec!r} is not a file. Use a local path, or '<hub repo>:<file in repo>' "
            f"(for example neuronpedia/jacobian-lens:qwen2.5-1.5b-it/jlens/Salesforce-wikitext/"
            f"Qwen2.5-1.5B-Instruct_jacobian_lens.pt).")
    repo, fname = spec.split(":", 1)
    from huggingface_hub import hf_hub_download  # lazy: only needed for hub lenses
    return hf_hub_download(repo, fname, revision=revision or None)


def find_final_norm(model) -> torch.nn.Module:
    """The module applied to the last block's output before the LM head.

    Looks for a norm whose name is one of the usual ones and that is not inside the decoder stack. A norm that sits next
    to the decoder layer list (its parent also holds ``layers``) wins, so a vision tower's norm cannot tie with the
    language model's (Qwen3.8, Inkling-2). Otherwise it takes the shallowest, and refuses when two share that depth (it
    will not guess).
    """
    cands = [(n, m) for n, m in model.named_modules() if _NORM_NAME.search(n) and not _LAYER_STACK.search(n)]
    if not cands:
        raise MiaConfigurationError(
            f"jlens: no final norm found in {type(model).__name__} (looked for names ending in norm, ln_f, "
            f"final_layernorm, final_layer_norm, final_norm outside the decoder stack).")
    mods = dict(model.named_modules())
    beside_layers = [(n, m) for n, m in cands
                     if isinstance(getattr(mods.get(n.rpartition(".")[0]), "layers", None), torch.nn.ModuleList)]
    cands = beside_layers or cands
    depth = min(n.count(".") for n, _ in cands)
    best = [(n, m) for n, m in cands if n.count(".") == depth]
    if len(best) > 1:
        raise MiaConfigurationError(
            f"jlens: several equally deep final-norm candidates {[n for n, _ in best]} in {type(model).__name__}.")
    return best[0][1]


def load_lens_file(path: str) -> dict:
    """Read a jlens lens file: ``{"J": {l: [d, d]}, "source_layers", "d_model", "n_prompts", "provenance"}``."""
    raw = torch.load(path, map_location="cpu", weights_only=True)
    for key in ("J", "d_model"):
        if key not in raw:
            raise MiaConfigurationError(f"jlens: {path} is not a lens file (no {key!r}; keys {sorted(raw)})")
    return raw


LOOP_ADAPTER = "inkling2_loop"                    # lens provenance of a lens fitted per layer visit (workspace/lenskit.py)
LOOP_CAPTURE_POINT = "attn_res_partial_state"


def check_lens_fits(raw: dict, text_cfg, source: str) -> int:
    """Refuse a lens that was not fitted on this model's layers; return the number of MIA layers it reads out against.

    An ordinary model: ``num_hidden_layers``. A looped model (Inkling-2): one layer per visit plus the final mix, which is
    the lens target, so the final mix must be captured (``MIA_HS_FINAL_MIX=1``) and the lens must have been fitted per
    visit in the same order (its ``provenance`` says so).
    """
    from mia.core.runtime.stream_layout import FINAL_MIX_ENV, effective_layers, final_mix_enabled, layer_meta
    d_model = int(text_cfg.hidden_size)
    if int(raw["d_model"]) != d_model:
        raise MiaConfigurationError(
            f"jlens: lens {source!r} has d_model {raw['d_model']}, this model has hidden_size {d_model}; "
            f"it was fitted on a different model.")
    prov = raw.get("provenance") if isinstance(raw.get("provenance"), dict) else {}
    meta = layer_meta(text_cfg)
    if meta is None:
        if prov.get("adapter") == LOOP_ADAPTER:
            raise MiaConfigurationError(
                f"jlens: lens {source!r} was fitted per layer visit of a looped model ({LOOP_ADAPTER}); this model "
                f"has no layer loop.")
    else:
        if not final_mix_enabled():
            raise MiaConfigurationError(
                f"jlens: on a looped model the lens reads out through the final mix (the last MIA layer), which is "
                f"captured only with {FINAL_MIX_ENV}=1 at server start.")
        order = [layer for layer, _ in meta if layer is not None]
        want = {"adapter": LOOP_ADAPTER, "capture_point": LOOP_CAPTURE_POINT, "visit_order": order}
        bad = {k: prov.get(k) for k, v in want.items() if prov.get(k) != v}
        if bad:
            raise MiaConfigurationError(
                f"jlens: lens {source!r} was not fitted on this looped model's layer visits: provenance has {bad}, "
                f"this model needs adapter {LOOP_ADAPTER!r}, capture_point {LOOP_CAPTURE_POINT!r} and visit order "
                f"{order}.")
        if prov.get("target_layer") is not None and int(prov["target_layer"]) != len(order):
            raise MiaConfigurationError(
                f"jlens: lens {source!r} targets layer {prov['target_layer']}, this model's final mix is layer "
                f"{len(order)} (0-based visit count).")
    n_layers = effective_layers(text_cfg)
    too_deep = [int(l) for l in raw["J"] if int(l) >= n_layers - 1]
    if too_deep:   # the last MIA layer is the final basis, so a map for it means the lens belongs to a deeper model
        raise MiaConfigurationError(
            f"jlens: lens {source!r} has maps for blocks {sorted(too_deep)} but this model has {n_layers} layers; "
            f"it was fitted on a different model.")
    return n_layers


class JLensWorker(HSCaptureWorker):
    """Mixin injected into vLLM's GPU Worker via worker_extension_cls: HS capture plus the lens readout."""

    _jlens: Optional[Dict[str, Any]] = None

    # ----- startup -----
    def install_hooks(self):
        self._jlens_check_setup()
        super().install_hooks()

    def graph_install(self):
        self._jlens_check_setup()
        super().graph_install()

    def _jlens_check_setup(self) -> None:
        """Refuse parallel runs now, and load the lens so a bad file or a size mismatch stops the server start."""
        # lazy: keep mia.core.runtime out of import mia
        from mia.core.runtime.tp_shard import resolve_tp_coords
        _rank, tp = resolve_tp_coords(self)
        pp = int(getattr(self.parallel_config, "pipeline_parallel_size", 1) or 1)
        if tp > 1 or pp > 1:
            raise MiaConfigurationError(
                f"MIA_WORKER=jlens supports a single GPU only (got tensor_parallel_size={tp}, "
                f"pipeline_parallel_size={pp}): the lens needs the whole model's final norm and head in one process.")
        if getattr(self.model_runner, "model", None) is not None:
            self._jlens_state()

    # ----- the lens -----
    def _jlens_state(self) -> Dict[str, Any]:
        if self._jlens is not None:
            return self._jlens
        spec = os.environ.get(JLENS_ENV, "")
        if not spec:
            raise MiaConfigurationError(f"MIA_WORKER=jlens needs {JLENS_ENV} (a lens file, or '<hub repo>:<file>').")
        model = self.model_runner.model
        cfg = model.config
        text_cfg = cfg.get_text_config() if hasattr(cfg, "get_text_config") else getattr(cfg, "text_config", cfg)
        from mia.core.runtime.stream_layout import streams_per_token
        if streams_per_token(text_cfg) > 1:
            raise MiaConfigurationError(
                f"MIA_WORKER=jlens does not support models with {streams_per_token(text_cfg)} residual streams per token yet: "
                "the lens is trained on one stream and needs the model's own collapse of the streams first.")
        d_model = int(text_cfg.hidden_size)
        path = resolve_lens_path(spec, os.environ.get(JLENS_REVISION_ENV))
        raw = load_lens_file(path)
        n_layers = check_lens_fits(raw, text_cfg, spec)
        norm = find_final_norm(model)
        device = next(model.parameters()).device
        J = {int(l): j.to(device) for l, j in raw["J"].items()}
        prov = raw.get("provenance")
        self._jlens = {"J": J, "n_layers": n_layers, "d_model": d_model, "norm": norm, "device": device,
                       "source": spec, "n_prompts": raw.get("n_prompts"),
                       "provenance": prov if isinstance(prov, dict) else None}
        print(f"[mia/jlens] loaded {spec}: {len(J)} maps (MIA layers {self._jlens_layers()}), d_model {d_model}, "
              f"fitted on {raw.get('n_prompts')} prompts", flush=True)
        return self._jlens

    def _jlens_layers(self) -> list:
        """MIA layers the lens can read out: block l's map serves MIA layer l + 1, and the final layer is the reference."""
        st = self._jlens
        return sorted([l + 1 for l in st["J"]] + [st["n_layers"]])

    def jlens_info(self) -> dict:
        """What this worker has loaded (loads the lens on first call)."""
        st = self._jlens_state()
        return {"source": st["source"], "layers": self._jlens_layers(), "n_layers": st["n_layers"],
                "d_model": st["d_model"], "n_prompts": st["n_prompts"], "provenance": st["provenance"]}

    # ----- the readout -----
    def jlens_apply(self, rows: dict, spec: dict = None) -> dict:   # plain annotations: vLLM converts RPC args by them
        """``rows = {L: packed [n, d]}`` (MIA layers; must include the final layer, tensors packed by ``wire.pack``);
        ``spec = {"layers": [...], "top_k": k}``.

        Returns ``{str(L): {"ids", "logprobs", "kl": packed}}`` (see ``apply_lens``). Layer keys are strings
        and tensors travel as bytes because the RPC encoder does not keep integer keys or tensors.
        """
        st = self._jlens_state()
        spec = spec or {}
        top_k = int(spec.get("top_k", 10))
        if not 1 <= top_k <= MAX_TOP_K:
            raise ValueError(f"jlens: top_k must be in 1..{MAX_TOP_K}, got {top_k}")
        n = st["n_layers"]
        have = self._jlens_layers()
        rows = {int(L): unpack(t) if isinstance(t, (tuple, list)) and len(t) == 3 else t for L, t in rows.items()}
        layers = sorted({int(L) for L in spec["layers"]}) if spec.get("layers") else [L for L in have if L in rows]
        bad = [L for L in layers if L not in have]
        if bad:
            raise ValueError(f"jlens: layers {bad} are not covered by the lens (it serves {have})")
        model, norm, dev = self.model_runner.model, st["norm"], st["device"]
        params = list(norm.parameters())
        wdtype = params[0].dtype if params else torch.bfloat16

        def unembed(x: torch.Tensor) -> torch.Tensor:
            h = norm(x.to(dev, wdtype))
            h = h[0] if isinstance(h, tuple) else h
            logits = model.compute_logits(h)
            if logits is None:
                raise RuntimeError("jlens: compute_logits returned None (not the last pipeline stage?)")
            return logits.float()

        need = set(layers) | {n}
        dev_rows = {L: t.to(dev) for L, t in rows.items() if L in need}
        with torch.inference_mode():
            out = apply_lens(dev_rows, st["J"], n, unembed, layers=layers, top_k=top_k)
        return {str(L): {k: pack(t) for k, t in v.items()} for L, v in out.items()}
