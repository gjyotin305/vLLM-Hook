"""Refuse models that run on vLLM's generic Transformers backend: hidden-state capture is wrong there."""
from mia.errors import MiaConfigurationError

_TRANSFORMERS_BACKEND_MODULE = "vllm.model_executor.models.transformers"


def is_transformers_backend(model) -> bool:
    """True if `model` is a vLLM Transformers-backend class (TransformersForCausalLM and its MoE / multimodal kin)."""
    return any(c.__module__ == _TRANSFORMERS_BACKEND_MODULE or c.__module__.startswith(_TRANSFORMERS_BACKEND_MODULE + ".")
               for c in type(model).__mro__)


def refuse_transformers_backend(model, where: str) -> None:
    """Raise MiaConfigurationError for a Transformers-backend model instead of capturing wrong data without a warning.

    Measured on Qwen2.5-1.5B (see docs/VLLM_NIGHTLY.md): relative L2 error about 1.0 against the HF truth, rows at
    0.01-0.15 of the true norm, and all_tokens prefill rows after the first all zero. Generation itself is unaffected,
    so nothing else would warn. The same happens with --model-impl transformers.
    """
    if is_transformers_backend(model):
        raise MiaConfigurationError(
            f"{where}: this model runs on vLLM's Transformers backend ({type(model).__name__}), where MIA's "
            "hidden-state capture returns wrong data. Use a model vLLM implements natively. (The vLLM nightly runs "
            "Qwen2/Qwen2.5 and Phi-3 on this backend; vLLM 0.32.0 and Qwen3 on the nightly run natively.) "
            "--model-impl transformers is refused the same way.")
