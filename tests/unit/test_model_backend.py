"""CPU-only: a model on vLLM's Transformers backend is refused, a native one is not."""
import pytest

from mia.core.runtime.model_backend import is_transformers_backend, refuse_transformers_backend
from mia.errors import MiaConfigurationError


def _cls(name, module, base=object):
    return type(name, (base,), {"__module__": module})


Native = _cls("Qwen3ForCausalLM", "vllm.model_executor.models.qwen3")
TfBackend = _cls("TransformersForCausalLM", "vllm.model_executor.models.transformers")
TfSubmodule = _cls("TransformersMoEForCausalLM", "vllm.model_executor.models.transformers.moe")
Subclass = _cls("MyModel", "somewhere.else", TfBackend)
Lookalike = _cls("TransformersForCausalLM", "vllm.model_executor.models.transformers_like")


def test_native_model_is_allowed():
    refuse_transformers_backend(Native(), "test")


@pytest.mark.parametrize("cls", [TfBackend, TfSubmodule, Subclass])
def test_transformers_backend_is_refused(cls):
    assert is_transformers_backend(cls())
    with pytest.raises(MiaConfigurationError, match="Transformers backend"):
        refuse_transformers_backend(cls(), "test")


def test_name_alone_is_not_enough():
    assert not is_transformers_backend(Lookalike())
