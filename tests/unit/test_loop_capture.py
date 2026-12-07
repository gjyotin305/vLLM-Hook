"""CPU-only: the looped-model capture wrapper puts every layer visit (and the final mix) in the right slot."""
import sys
import types
from types import SimpleNamespace

import pytest
import torch

import mia.core.hooks.install_hs as ihs
from mia.core.runtime.stream_layout import (
    effective_layers, layer_meta, loop_model_of, refuse_unreachable_layers, visit_table)
from mia.errors import MiaConfigurationError

T, D = 3, 4


class _Cfg(SimpleNamespace):
    """vLLM's loop config rules (configs.py), enough for the checks."""

    def layer_visit_ids(self, layer_id):
        core = range(self.loop_config["core_start"], self.loop_config["core_end"])
        passes = self.loop_num_passes or self.loop_config["num_passes"]
        if not core or layer_id < core.start:
            return [layer_id]
        if layer_id >= core.stop:
            return [layer_id + (passes - 1) * len(core)]
        return [layer_id + p * len(core) for p in range(passes)]


def _cfg(passes=3):
    return _Cfg(hidden_size=D, num_hidden_layers=24, loop_num_passes=None,
                loop_config={"core_start": 6, "core_end": 18, "num_passes": passes, "gate_rank": 4, "is_varloop": False})


def _fake_model_class():
    """A stand-in for vLLM's Inkling2LoopModel: _run_layer writes a state that depends on (i, pass) into stack[nb]."""
    mod = types.ModuleType("fake_inkling_loop")
    mod.attn_res = lambda blocks, last, addend, query, norm, eps, nv: (last.float() * 0 + 7.0).unsqueeze(0)

    class Inkling2LoopModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.attn_res = SimpleNamespace(output_query=torch.zeros(1, D))

        def _run_layer(self, i, pass_idx, stack, num_blocks, *rest):
            stack[num_blocks].fill_(100 * pass_idx + i + 1)          # recognizable per (layer, pass)
            return num_blocks, "mixes"

    Inkling2LoopModel.__module__ = mod.__name__
    sys.modules[mod.__name__] = mod
    return Inkling2LoopModel


class _Host:
    def __init__(self):
        self.do_capture, self.hs_buf, self.capture_index = True, torch.zeros(2, D, dtype=torch.bfloat16), object()


def _visits():
    return ([(i, 0) for i in range(6)] + [(i, p) for p in range(3) for i in range(6, 18)]
            + [(i, 0) for i in range(18, 24)])


def _drive(model, cfg):
    stack = torch.zeros(5, T, D)
    for i, p in _visits():
        assert model._run_layer(i, p, stack, 0, None, None, None, None, None, None, None) == (0, "mixes")


@pytest.fixture(params=["1", "0"], ids=["final_mix_on", "final_mix_off"])
def wrapped(monkeypatch, request):
    monkeypatch.setenv("MIA_HS_FINAL_MIX", request.param)
    cls = _fake_model_class()
    monkeypatch.setattr(ihs, "_WRAPPED_LAYER_CLASSES", {})
    got = []
    monkeypatch.setattr(ihs, "_capture_hs", lambda h, buf, index: got.append((h.clone(), buf)))
    ihs._wrap_loop_class(cls)
    cfg = _cfg()
    model = cls()
    model._mia_hs_visit_of = visit_table(cfg)
    slots = {e: ihs._VisitSlot(model, e) for e in range(effective_layers(cfg))}
    hosts = {}
    for e, slot in slots.items():
        hosts[e] = _Host()
        setattr(slot, ihs._HS_HOST_ATTR, hosts[e])
    setattr(model, ihs._HS_SLOTS_ATTR, slots)
    return model, hosts, got, cfg


def test_every_visit_is_captured_into_its_own_slot_then_the_final_mix(wrapped):
    model, hosts, got, cfg = wrapped
    _drive(model, cfg)
    n = effective_layers(cfg)
    final = n == 49
    assert len(got) == n and len(hosts) == n
    order = [next(e for e, h in hosts.items() if h.hs_buf is buf) for _, buf in got]
    assert order == list(range(n))                                   # visit order, then the final mix if enabled
    for e, ((i, p), (h, _)) in enumerate(zip(_visits(), got[:48])):
        assert torch.all(h == 100 * p + i + 1), (e, i, p)           # the state right after that visit
    if final:
        assert torch.all(got[48][0] == 7.0)                          # the (faked) final mix
        assert got[48][0].dtype == torch.bfloat16                    # cast to the buffer's dtype: the op needs a match
    assert layer_meta(cfg)[18] == (6, 1) and (layer_meta(cfg)[-1] == (None, None)) == final


def test_an_unowned_slot_is_skipped(wrapped):
    model, hosts, got, cfg = wrapped
    hosts[5].do_capture = False
    _drive(model, cfg)
    assert len(got) == effective_layers(cfg) - 1 and all(buf is not hosts[5].hs_buf for _, buf in got)


def test_a_model_without_slots_runs_unchanged(wrapped):
    model, hosts, got, cfg = wrapped
    delattr(model, ihs._HS_SLOTS_ATTR)
    _drive(model, cfg)
    assert got == []


def test_a_looped_model_with_tp_above_one_is_refused():
    model = torch.nn.Sequential(_fake_model_class()())
    assert loop_model_of(model, 1, "x") is model[0]
    with pytest.raises(MiaConfigurationError, match="tensor_parallel_size 1"):
        loop_model_of(model, 2, "x")


def test_a_config_loop_without_the_loop_trunk_is_refused():
    with pytest.raises(MiaConfigurationError, match="0 Inkling2LoopModel"):
        loop_model_of(torch.nn.Linear(2, 2), 1, "x")


def test_plain_inkling_trunk_is_refused():
    class Inkling2Model(torch.nn.Module):
        pass
    with pytest.raises(MiaConfigurationError, match="capture nothing"):
        refuse_unreachable_layers(torch.nn.Sequential(Inkling2Model()), "x")
    refuse_unreachable_layers(torch.nn.Sequential(_fake_model_class()()), "x")      # the loop trunk passes


def test_visit_table_agrees_with_vllm_and_catches_a_difference():
    table = visit_table(_cfg())
    assert len(table) == 48 and table[(6, 1)] == 18 and table[(18, 0)] == 42
    cfg = _cfg()
    cfg.layer_visit_ids = lambda layer: [layer + 1]               # a vLLM that numbers visits differently
    with pytest.raises(MiaConfigurationError, match="visit order"):
        visit_table(cfg)


# --- the eager (forward-hook) path: a callback per visit instead of capture hosts ---------------------------------

@pytest.fixture(params=["1", "0"], ids=["final_mix_on", "final_mix_off"])
def eager(monkeypatch, request):
    monkeypatch.setenv("MIA_HS_FINAL_MIX", request.param)
    cls = _fake_model_class()
    monkeypatch.setattr(ihs, "_WRAPPED_LAYER_CLASSES", {})
    ihs._wrap_loop_class(cls)
    cfg = _cfg()
    model = cls()
    model._mia_hs_visit_of = visit_table(cfg)
    calls = []
    setattr(model, ihs._HS_CALLBACK_ATTR, lambda visit, state: calls.append((visit, state.clone())))
    return model, calls, cfg, request.param == "1"


def test_the_callback_gets_every_visit_in_order_and_the_final_mix_only_when_enabled(eager):
    model, calls, cfg, final = eager
    _drive(model, cfg)
    assert [v for v, _ in calls] == list(range(49 if final else 48))
    for (v, h), (i, p) in zip(calls[:48], _visits()):
        assert torch.all(h == 100 * p + i + 1), (v, i, p)
    if final:
        assert torch.all(calls[48][1] == 7.0) and calls[48][1].dtype == torch.float32    # the mix, in the stack's dtype


def test_install_hooks_for_a_looped_model_wires_the_callback_not_layer_hooks():
    """The forward-hook worker path (enforce_eager) has to cover looped models too: it must not refuse them."""
    import inspect
    from mia.workers import hs_capture_worker
    src = inspect.getsource(hs_capture_worker.HSCaptureWorker.install_hooks)
    assert "_HS_CALLBACK_ATTR" in src and "_wrap_loop_class" in src and "forward hooks on the layers cannot" not in src


# --- the eager worker resolves the batch once per step: a new step must not reuse the last step's table ---------------

def test_eager_hook_does_not_reuse_the_last_steps_requests_when_metadata_ids_repeat(monkeypatch):
    """hs_hook caches the step's request table keyed by id(attn_metadata). A freed metadata object's id can be reused by
    the next step's; the cache must still be dropped at every step, or the new request's rows land under the old one."""
    import mia.core.delivery.writer_process as wp
    import mia.core.runtime.model_backend as mb
    import mia.core.runtime.tp_shard as tps
    from mia.workers import hs_capture_worker as hcw

    monkeypatch.setenv("MIA_HS_FINAL_MIX", "0")
    monkeypatch.setattr(ihs, "_WRAPPED_LAYER_CLASSES", {})
    cls = _fake_model_class()
    cfg = _cfg()
    loop = cls()
    loop.config = cfg
    model = torch.nn.Sequential(loop)
    model.config = cfg

    class _Step(SimpleNamespace):
        def extra_args_for(self, i):
            return self.extra[i]

    current = {}

    def step_for(req_id):
        return _Step(req_ids=[req_id], extra=[{"output_hidden_states": True, "hs_mode": "last_token",
                                               "hooks_on": "both"}],
                     is_prefilling_np=[False], num_computed_tokens_np=[5], prompt_len_np=[5])

    metadata = SimpleNamespace(query_start_loc=torch.tensor([0, T]))        # ONE object for both steps: same id()
    monkeypatch.setattr(hcw, "require_v2_runner", lambda runner: None)
    monkeypatch.setattr(hcw, "install_request_arg_stash", lambda runner: {})
    monkeypatch.setattr(hcw, "step_view", lambda runner, batch, stash: current["step"])
    monkeypatch.setattr(hcw, "get_forward_context", lambda: SimpleNamespace(attn_metadata=metadata))
    monkeypatch.setattr(mb, "refuse_transformers_backend", lambda model, where: None)
    monkeypatch.setattr(tps, "refuse_pipeline_parallel", lambda pp, where: None)
    monkeypatch.setattr(tps, "resolve_tp_coords", lambda worker: (0, 1))
    monkeypatch.setattr(wp, "init_writer_process", lambda worker: None)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)      # CPU-only torch

    worker = hcw.HSCaptureWorker()
    worker.parallel_config = SimpleNamespace(pipeline_parallel_size=1, tensor_parallel_size=1)
    worker.model_runner = SimpleNamespace(model=model, prepare_inputs=lambda *a, **k: "batch")
    worker.install_hooks()

    for req in ("req-A", "req-B"):
        current["step"] = step_for(req)
        worker.model_runner.prepare_inputs()                               # the wrapped per-step entry point
        _drive(loop, cfg)

    got = {r: len(layers) for r, layers in worker._captured_states.items()}
    assert got == {"req-A": 48, "req-B": 48}, got                          # before the fix: {"req-A": 48} with 2 rows each
    assert all(len(e["hidden_states"]) == 1 for e in worker._captured_states["req-B"].values())
