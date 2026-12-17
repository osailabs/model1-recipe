"""Layer 2 canonical model specifications & architecture registry."""

from model1.models.config import ModelConfig
from model1.models.registry import (
    GLOBAL_MODEL_REGISTRY,
    get_model_builder,
    list_models,
    register_model,
)

__all__ = [
    "GLOBAL_MODEL_REGISTRY",
    "ModelConfig",
    "get_model_builder",
    "list_models",
    "register_model",
]
