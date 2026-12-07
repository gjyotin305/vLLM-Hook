"""What "the residual stream after layer L" is for each model family, and how wide one captured row is.

Ordinary vLLM decoder layers return ``(hidden_states, residual)``: one stream split in two pieces whose sum is the
state (MIA's default). Hyper-connection models carry ``hc`` parallel streams per token, and some return the state
only in pieces to be combined by the next layer. For those, a registered adapter rebuilds the state with the
model's own combine op, and a captured row is ``hc * hidden_size`` wide: the streams side by side, stream-major
(``row.reshape(hc, hidden)`` gives them back), the layout vLLM and the checkpoint use.
"""
from typing import Callable, Dict, Optional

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
