"""What "the residual stream after layer L" is for each model family, and how wide one captured row is.

Ordinary vLLM decoder layers return ``(hidden_states, residual)``: one stream split in two pieces whose sum is the
state (MIA's default). Hyper-connection models carry ``hc`` parallel streams per token, and some return the state
only in pieces to be combined by the next layer. For those, a registered adapter rebuilds the state with the
model's own combine op, and a captured row is ``hc * hidden_size`` wide: the streams side by side, stream-major
(``row.reshape(hc, hidden)`` gives them back), the layout vLLM and the checkpoint use.
"""
import os
from typing import Callable, Dict, List, Optional, Tuple

import torch

from mia.errors import MiaConfigurationError

_STREAM_ATTRS = ("hc_count", "hc_mult")     # Qwen4 / DeepSeek-V4 config names for the number of residual streams


def streams_per_token(text_cfg) -> int:
    for attr in _STREAM_ATTRS:
        v = getattr(text_cfg, attr, None)
        if isinstance(v, int) and v > 1:
            return v
    return 1


def capture_width(text_cfg) -> int:
    """Width of one captured row: ``hidden_size``, times the number of streams for hyper-connection models."""
    return int(text_cfg.hidden_size) * streams_per_token(text_cfg)


def _loop_core(text_cfg) -> Optional[Tuple[int, int, int]]:
    """(core_start, core_end, passes) of a looped model (Inkling-2 ``loop_config``), else None. ``loop_num_passes``
    overrides the checkpoint's pass count, as vLLM does for var-loop checkpoints."""
    loop = getattr(text_cfg, "loop_config", None)
    if not isinstance(loop, dict):
        return None
    passes = getattr(text_cfg, "loop_num_passes", None) or loop["num_passes"]
    return int(loop["core_start"]), int(loop["core_end"]), int(passes)


FINAL_MIX_ENV = "MIA_HS_FINAL_MIX"


def final_mix_enabled() -> bool:
    """Also capture the final mix (Inkling: the un-normed AttnRes mix before the final norm, MIA layer 49). Off by
    default: it costs one extra mix per forward and one more capture buffer. It is read at server start, because the
    buffers and the CUDA graph are fixed then."""
    return os.environ.get(FINAL_MIX_ENV, "0") == "1"


def layer_meta(text_cfg) -> Optional[List[Tuple[Optional[int], Optional[int]]]]:
    """For a looped model, ``(physical_layer, pass)`` of every effective layer in execution order (a layer in the loop
    core appears once per pass), then ``(None, None)`` for the final mix when it is enabled (MIA_HS_FINAL_MIX=1); None
    for an ordinary model."""
    loop = _loop_core(text_cfg)
    if loop is None:
        return None
    start, end, passes = loop
    n = int(text_cfg.num_hidden_layers)
    visits = [(i, 0) for i in range(start)]
    visits += [(i, p) for p in range(passes) for i in range(start, end)]
    visits += [(i, 0) for i in range(end, n)]
    return visits + ([(None, None)] if final_mix_enabled() else [])


def effective_layers(text_cfg) -> int:
    """How many layers MIA captures: ``num_hidden_layers`` for an ordinary model. For a looped model one per layer
    visit, plus one for the final mix when enabled (Inkling-2-Mini: 24 layers, core 6..18 x 3 passes -> 48, or 49)."""
    meta = layer_meta(text_cfg)
    return int(text_cfg.num_hidden_layers) if meta is None else len(meta)


LOOP_MODEL_CLASS = "Inkling2LoopModel"       # vLLM's looped Inkling-2 trunk: it drives its layers through _run_layer
_PLAIN_INKLING_CLASS = "Inkling2Model"       # the non-looped trunk: it never calls its layers as modules either


def loop_model_of(model, tp_size: int, where: str):
    """The looped trunk whose ``_run_layer`` MIA wraps; refuses what cannot be captured (TP > 1, no such class)."""
    found = [m for m in model.modules() if type(m).__name__ == LOOP_MODEL_CLASS]
    if len(found) != 1:
        raise MiaConfigurationError(
            f"{where}: the config declares a layer loop but the model has {len(found)} {LOOP_MODEL_CLASS} modules "
            f"(expected 1), so MIA cannot tell where each layer visit ends.")
    if int(tp_size) != 1:
        raise MiaConfigurationError(
            f"{where}: hidden-state capture of a looped model supports tensor_parallel_size 1 only (got {tp_size}): "
            "its layer visits are not captured per rank yet.")
    return found[0]


def refuse_unreachable_layers(model, where: str) -> None:
    """vLLM's plain ``Inkling2Model`` runs its layers without calling them as modules, so the per-layer capture would
    record nothing and report success: refuse it."""
    if any(type(m).__name__ == _PLAIN_INKLING_CLASS for m in model.modules()):
        raise MiaConfigurationError(
            f"{where}: {_PLAIN_INKLING_CLASS} does not call its decoder layers as modules, so MIA would capture "
            f"nothing. Only the looped checkpoints ({LOOP_MODEL_CLASS}, model_type inkling2_loop) are supported.")


def visit_table(text_cfg) -> Dict[Tuple[int, int], int]:
    """{(layer, pass): effective layer index (0-based)} for a looped model. When the config has vLLM's own
    ``layer_visit_ids`` it is checked against it, so a change of vLLM's loop rules cannot shift MIA's layers silently."""
    meta = layer_meta(text_cfg)
    table = {m: e for e, m in enumerate(m for m in meta if m != (None, None))}
    visit_ids = getattr(text_cfg, "layer_visit_ids", None)
    for layer in range(int(text_cfg.num_hidden_layers)) if visit_ids is not None else ():
        ids = list(visit_ids(layer))
        got = [table[(layer, p)] for p in range(len(ids))]
        if got != ids:
            raise MiaConfigurationError(
                f"MIA's visit order for layer {layer} is {got} but vLLM's layer_visit_ids says {ids}.")
    return table


def _qwen4_state(layer, out) -> torch.Tensor:
    """Qwen4 layers return ``(multi-stream state, mlp_out, injection)``; the layer's combine is applied by the next
    layer (or by the final mixer), so it is applied here to get the state after this layer: the same call vLLM makes
    itself when a pipeline stage ends. Returns ``[tokens, hc * hidden]``."""
    state, block_output, injection = out
    return layer.mlp_hyper_connection.combine(state, block_output, injection)


#: layer class name -> fn(layer, forward output) -> state tensor [tokens, capture_width]
LAYER_STATE: Dict[str, Callable] = {"Qwen4ExpDecoderLayer": _qwen4_state}


def layer_state_fn(layer_cls: type) -> Optional[Callable]:
    """The registered state adapter for a decoder layer class, or None for the default (hidden + residual)."""
    return LAYER_STATE.get(layer_cls.__name__)


def require_adapter_for_streams(text_cfg, layer_cls: type, where: str) -> None:
    """A multi-stream model whose layer has no adapter would be captured wrongly without any error: refuse."""
    n = streams_per_token(text_cfg)
    if n > 1 and layer_state_fn(layer_cls) is None:
        raise MiaConfigurationError(
            f"{where}: this model has {n} residual streams per token but MIA has no state adapter for "
            f"{layer_cls.__name__}, so its layer outputs would be captured wrongly. Adapters: {sorted(LAYER_STATE)}.")
