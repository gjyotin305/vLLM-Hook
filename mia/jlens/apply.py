"""The lens math: captured residual rows -> top-k tokens and agreement with the final layer.

Pure torch; no vLLM import, so it runs on an HF model in a test and on a vLLM model in the worker.

Conventions (checked against workspace/jacobian-lens and docs/CHECKLIST.md item 1):
  * MIA layer L (1-based) is the output of decoder block L-1, before the final norm.
  * A jlens map ``J[l]`` (0-based block index l) takes block l's output to the LAST block's output, so MIA layer L
    uses ``J[L - 1]``. MIA layer ``n_layers`` is already in the final basis and uses no map.
  * ``unembed_fn`` takes float32 rows ``[r, d]`` in the final-block basis and returns float32 logits ``[r, vocab]``
    (final norm + LM head + any soft-capping; the caller supplies it, so the same code runs on HF and on vLLM).
"""
from __future__ import annotations

from typing import Callable, Dict, Optional, Sequence

import torch


def apply_lens(
    rows_by_layer: Dict[int, torch.Tensor],
    J_by_layer: Dict[int, torch.Tensor],
    n_layers: int,
    unembed_fn: Callable[[torch.Tensor], torch.Tensor],
    *,
    layers: Optional[Sequence[int]] = None,
    top_k: int = 10,
    chunk_rows: int = 64,
) -> Dict[int, Dict[str, torch.Tensor]]:
    """Lens readout for every requested MIA layer.

    Args:
        rows_by_layer: ``{L: [rows, d]}`` captured rows, MIA numbering. Must include ``n_layers`` (the reference).
        J_by_layer: ``{l: [d, d]}`` jlens maps keyed by 0-based block index.
        layers: MIA layers to read out (default: every layer in ``rows_by_layer``).
        chunk_rows: rows per unembed call, to bound the ``[rows, vocab]`` float32 buffer.

    Returns ``{L: {"ids": int32 [rows, k], "logprobs": float32 [rows, k], "kl": float32 [rows]}}``.
    ``kl = KL(final || lens_L)`` compares the layer's distribution with the final layer's; it is 0 for L = n_layers.
    """
    if n_layers not in rows_by_layer:
        raise ValueError(f"rows for the final layer {n_layers} are needed as the reference")
    layers = sorted(rows_by_layer) if layers is None else sorted(set(int(L) for L in layers))
    n_rows = rows_by_layer[n_layers].shape[0]
    for L in layers:
        if L not in rows_by_layer:
            raise ValueError(f"layer {L} was requested but not captured (have {sorted(rows_by_layer)})")
        if rows_by_layer[L].shape[0] != n_rows:
            raise ValueError(f"layer {L} has {rows_by_layer[L].shape[0]} rows, the final layer has {n_rows}")
        if not 1 <= L <= n_layers:
            raise ValueError(f"layer {L} is outside 1..{n_layers}")
        if L < n_layers and (L - 1) not in J_by_layer:
            raise ValueError(f"no lens map for layer {L} (block {L - 1}); lens has {sorted(J_by_layer)}")
    k = int(top_k)
    out = {L: {"ids": torch.empty(n_rows, k, dtype=torch.int32), "logprobs": torch.empty(n_rows, k),
               "kl": torch.empty(n_rows)} for L in layers}
    with torch.no_grad():
        for s in range(0, n_rows, max(int(chunk_rows), 1)):
            e = min(s + chunk_rows, n_rows)
            ref_lp = unembed_fn(rows_by_layer[n_layers][s:e].float()).float().log_softmax(-1)
            ref_p = ref_lp.exp()
            for L in layers:
                x = rows_by_layer[L][s:e].float()
                if L < n_layers:
                    x = x @ J_by_layer[L - 1].to(device=x.device, dtype=torch.float32).T
                lp = unembed_fn(x).float().log_softmax(-1)
                vals, ids = lp.topk(k, dim=-1)
                o = out[L]
                o["ids"][s:e] = ids.to(torch.int32).cpu()
                o["logprobs"][s:e] = vals.cpu()
                o["kl"][s:e] = (ref_p * (ref_lp - lp)).sum(-1).cpu()
    return out
