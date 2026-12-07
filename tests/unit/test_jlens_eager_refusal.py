"""output_jlens is served on the CUDA-graph delivery route only: an eager server must refuse it, not answer without a lens."""
import asyncio

import pytest

import mia.core._plugin as plugin
from mia.core.delivery import jlens_route
from mia.errors import MiaRequestError


@pytest.fixture
def lens_server(monkeypatch):
    async def info(_engine):
        return {"layers": [1, 2, 3], "final": 3}

    monkeypatch.setattr(jlens_route, "engine_has_jlens", lambda _e: True)
    monkeypatch.setattr(jlens_route, "engine_lens_info", info)
    monkeypatch.setattr(jlens_route, "normalize", lambda spec, hs, _info: ({"layers": [1, 3], "top_k": 5}, [1, 3]))
    monkeypatch.setenv(plugin.STAMP_ENV, "hybrid:test")


def _prepare(extra):
    asyncio.run(plugin._prepare_jlens(object(), extra))
    return extra


def test_eager_server_refuses_output_jlens(lens_server, monkeypatch):
    monkeypatch.setattr(plugin, "_engine_graph", lambda _e: False)
    with pytest.raises(MiaRequestError, match="CUDA-graph"):
        _prepare({"output_jlens": {"layers": [1], "top_k": 5}})


def test_graph_server_accepts_output_jlens(lens_server, monkeypatch):
    monkeypatch.setattr(plugin, "_engine_graph", lambda _e: True)
    extra = _prepare({"output_jlens": {"layers": [1], "top_k": 5}})
    assert extra["output_hidden_states"] == [1, 3] and extra["save_to_disk"] is False


def test_graph_server_without_the_hybrid_route_refuses(lens_server, monkeypatch):
    monkeypatch.setattr(plugin, "_engine_graph", lambda _e: True)
    monkeypatch.setenv(plugin.STAMP_ENV, "legacy:test")
    with pytest.raises(MiaRequestError, match="CUDA-graph"):
        _prepare({"output_jlens": {"layers": [1], "top_k": 5}})
