"""CPU-only: how many streams a model has, how wide a captured row is, and which layers have a state adapter."""
from types import SimpleNamespace

import pytest
import torch

from mia.core.runtime.stream_layout import (
    LAYER_STATE, capture_width, layer_state_fn, require_adapter_for_streams, streams_per_token)
from mia.errors import MiaConfigurationError


def _cfg(**kw):
    return SimpleNamespace(hidden_size=2048, **kw)


def test_ordinary_model_is_one_stream():
    assert streams_per_token(_cfg()) == 1
    assert capture_width(_cfg()) == 2048


@pytest.mark.parametrize("attr", ["hc_count", "hc_mult"])
def test_hyper_connection_config_widens_the_row(attr):
    cfg = _cfg(**{attr: 4})
    assert streams_per_token(cfg) == 4
    assert capture_width(cfg) == 4 * 2048


def test_one_hc_stream_is_not_multi_stream():
    assert streams_per_token(_cfg(hc_count=1)) == 1


class Qwen4ExpDecoderLayer:                    # same class name as vLLM's: the adapter is looked up by name
    class _HC:
        def combine(self, state, block_output, injection):
            return state + block_output.unsqueeze(1).expand(-1, 4, -1).flatten(-2) * injection.sum(-1, keepdim=True)

    def __init__(self):
        self.mlp_hyper_connection = self._HC()


class PlainDecoderLayer:
    pass


def test_qwen4_adapter_rebuilds_the_state_with_the_layers_own_combine():
    layer = Qwen4ExpDecoderLayer()
    state, mlp_out, injection = torch.zeros(3, 8), torch.ones(3, 2), torch.ones(3, 4)
    fn = layer_state_fn(Qwen4ExpDecoderLayer)
    assert fn is LAYER_STATE["Qwen4ExpDecoderLayer"]
    out = fn(layer, (state, mlp_out, injection))
    assert out.shape == (3, 8)                  # [tokens, hc * hidden], not the first tensor's partial state
    assert torch.equal(out, layer.mlp_hyper_connection.combine(state, mlp_out, injection))


def test_plain_layers_have_no_adapter():
    assert layer_state_fn(PlainDecoderLayer) is None


def test_multi_stream_model_without_adapter_is_refused():
    with pytest.raises(MiaConfigurationError, match="no state adapter"):
        require_adapter_for_streams(_cfg(hc_mult=4), PlainDecoderLayer, "test")
    require_adapter_for_streams(_cfg(hc_count=4), Qwen4ExpDecoderLayer, "test")      # has one
    require_adapter_for_streams(_cfg(), PlainDecoderLayer, "test")                    # one stream: nothing to adapt
