"""CPU-only: the jlens worker accepts a lens only for the layers it was fitted on, and finds the language model's norm."""
from types import SimpleNamespace

import pytest
import torch

from mia.errors import MiaConfigurationError
from mia.workers.jlens_worker import check_lens_fits, find_final_norm

D = 8
INKLING_ORDER = list(range(6)) + list(range(6, 18)) * 3 + list(range(18, 24))      # the real lens's visit_order


def _inkling_cfg(passes=3):
    return SimpleNamespace(hidden_size=D, num_hidden_layers=24, loop_num_passes=None,
                           loop_config={"core_start": 6, "core_end": 18, "num_passes": passes, "gate_rank": 4,
                                        "is_varloop": False})


def _inkling_lens(**prov):
    p = {"adapter": "inkling2_loop", "capture_point": "attn_res_partial_state", "visit_order": INKLING_ORDER,
         "target_layer": 48, "n_visits": 48}
    p.update(prov)
    return {"J": {v: torch.eye(D) for v in range(48)}, "d_model": D, "provenance": p}


@pytest.fixture
def final_mix(monkeypatch):
    monkeypatch.setenv("MIA_HS_FINAL_MIX", "1")


def test_the_real_inkling_lens_provenance_is_accepted(final_mix):
    assert check_lens_fits(_inkling_lens(), _inkling_cfg(), "lens") == 49     # 48 visits + the final mix it targets


def test_a_looped_model_needs_the_final_mix_captured(monkeypatch):
    monkeypatch.setenv("MIA_HS_FINAL_MIX", "0")
    with pytest.raises(MiaConfigurationError, match="MIA_HS_FINAL_MIX=1"):
        check_lens_fits(_inkling_lens(), _inkling_cfg(), "lens")


@pytest.mark.parametrize("prov, why", [
    ({"visit_order": list(range(6)) + list(range(6, 18)) * 2 + list(range(18, 24))}, "visit_order"),  # 2 passes
    ({"adapter": None}, "adapter"),
    ({"capture_point": "layer_output"}, "capture_point"),
])
def test_a_lens_fitted_on_other_visits_is_refused(final_mix, prov, why):
    with pytest.raises(MiaConfigurationError, match=why):
        check_lens_fits(_inkling_lens(**prov), _inkling_cfg(), "lens")


def test_a_pass_override_changes_what_fits(final_mix):
    with pytest.raises(MiaConfigurationError, match="visit_order"):
        check_lens_fits(_inkling_lens(), _inkling_cfg(passes=2), "lens")


def test_wrong_target_and_wrong_width_are_refused(final_mix):
    with pytest.raises(MiaConfigurationError, match="targets layer 47"):
        check_lens_fits(_inkling_lens(target_layer=47), _inkling_cfg(), "lens")
    lens = _inkling_lens()
    lens["d_model"] = 2 * D
    with pytest.raises(MiaConfigurationError, match="d_model"):
        check_lens_fits(lens, _inkling_cfg(), "lens")


def test_ordinary_models_keep_their_rules(final_mix):
    cfg = SimpleNamespace(hidden_size=D, num_hidden_layers=28)
    plain = {"J": {l: torch.eye(D) for l in range(27)}, "d_model": D, "provenance": {"method": "jlens"}}
    assert check_lens_fits(plain, cfg, "lens") == 28
    with pytest.raises(MiaConfigurationError, match="no layer loop"):
        check_lens_fits(_inkling_lens(), cfg, "lens")
    plain["J"][27] = torch.eye(D)
    with pytest.raises(MiaConfigurationError, match="blocks \\[27\\]"):
        check_lens_fits(plain, cfg, "lens")


class _Norm(torch.nn.Module):
    pass


class _Trunk(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embed_norm, self.norm = _Norm(), _Norm()
        self.layers = torch.nn.ModuleList([torch.nn.Module()])


def test_final_norm_is_the_one_beside_the_decoder_layers():
    """Inkling-2: model.norm (beside model.layers), not model.embed_norm, and not a vision tower's norm at the same depth."""
    top = torch.nn.Module()
    top.model = _Trunk()
    top.visual = torch.nn.Module()
    top.visual.norm = _Norm()                               # same depth as model.norm: the old search refused
    assert find_final_norm(top) is top.model.norm


def test_final_norm_still_refuses_a_real_tie():
    top = torch.nn.Module()
    top.a, top.b = torch.nn.Module(), torch.nn.Module()
    top.a.norm, top.b.norm = _Norm(), _Norm()
    with pytest.raises(MiaConfigurationError, match="several equally deep"):
        find_final_norm(top)
