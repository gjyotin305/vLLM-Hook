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


# --- effective layers: loop models run some layers more than once ---------------------------------------------------

from mia.core.runtime.stream_layout import effective_layers, layer_meta

LENS_VISIT_ORDER = list(range(6)) + list(range(6, 18)) * 3 + list(range(18, 24))    # workspace/inkling_lens.py


def _inkling(passes=3, override=None, **kw):
    return _cfg(num_hidden_layers=24, loop_config={"core_start": 6, "core_end": 18, "num_passes": passes,
                                                   "gate_rank": 64, "is_varloop": False},
                loop_num_passes=override, **kw)


def test_ordinary_model_keeps_its_layer_count():
    cfg = _cfg(num_hidden_layers=24)
    assert effective_layers(cfg) == 24
    assert layer_meta(cfg) is None
    assert effective_layers(_cfg(num_hidden_layers=24, loop_config=None)) == 24


def test_inkling_has_48_visits_and_the_final_mix_is_opt_in(monkeypatch):
    cfg = _inkling()
    monkeypatch.delenv("MIA_HS_FINAL_MIX", raising=False)
    assert effective_layers(cfg) == 48 and layer_meta(cfg)[-1] != (None, None)
    monkeypatch.setenv("MIA_HS_FINAL_MIX", "1")
    meta = layer_meta(cfg)
    assert effective_layers(cfg) == 49 == len(meta)
    assert [p for p, _ in meta[:-1]] == LENS_VISIT_ORDER          # the order the lens was fitted in
    assert meta[-1] == (None, None)
    assert meta[0] == (0, 0) and meta[6] == (6, 0) and meta[18] == (6, 1) and meta[30] == (6, 2) and meta[42] == (18, 0)
    assert [p for _, p in meta[6:18]] == [0] * 12 and [p for _, p in meta[18:30]] == [1] * 12


def test_pass_override_changes_the_count(monkeypatch):
    monkeypatch.delenv("MIA_HS_FINAL_MIX", raising=False)
    assert effective_layers(_inkling(passes=3, override=2)) == 6 + 12 * 2 + 6
    assert effective_layers(_inkling(passes=3, override=1)) == 24
    monkeypatch.setenv("MIA_HS_FINAL_MIX", "1")
    assert effective_layers(_inkling(passes=3, override=2)) == 6 + 12 * 2 + 6 + 1


def test_loop_and_multi_stream_are_independent():
    assert capture_width(_inkling()) == 2048 and streams_per_token(_inkling()) == 1


def _engine_cfg(text_cfg):
    return SimpleNamespace(
        model_config=SimpleNamespace(hf_text_config=text_cfg, dtype=torch.bfloat16),
        parallel_config=SimpleNamespace(pipeline_parallel_size=1, tensor_parallel_size=1),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=512),
        cache_config=SimpleNamespace(gpu_memory_utilization=0.5))


@pytest.mark.parametrize("cfg, final_mix, layers", [(_cfg(num_hidden_layers=24), "0", 24), (_inkling(), "0", 48),
                                                    (_inkling(), "1", 49)])
def test_memory_plan_sizes_one_buffer_per_effective_layer(monkeypatch, cfg, final_mix, layers):
    from mia.core.runtime.memory_plan import build_memory_plan
    monkeypatch.setenv("MIA_HS_FINAL_MIX", final_mix)
    plan = build_memory_plan(_engine_cfg(cfg), "hidden_states", total_bytes=80 << 30, tp_rank=0, check_fit=False)
    assert plan.layers == layers and plan.hidden == 2048
    assert sorted(int(b.name.split(".")[1]) for b in plan.buffers if b.name.startswith("hs.") and b.name[3].isdigit()) \
        == list(range(layers))
