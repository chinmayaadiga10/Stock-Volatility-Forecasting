"""Deep learning model architectures and factory for volatility forecasting."""

from typing import Any, Dict, Type

from src.models.gru import GRUVolatilityModel
from src.models.lstm import LSTMVolatilityModel, TORCH_AVAILABLE
from src.models.transformer import TransformerVolatilityModel

SUPPORTED_MODELS: Dict[str, Type] = {
    "lstm": LSTMVolatilityModel,
    "gru": GRUVolatilityModel,
    "transformer": TransformerVolatilityModel,
}


def build_model(model_name: str, **kwargs: Any):
    """Instantiate a volatility forecasting model by name (case-insensitive).

    Supported names: ``"lstm"``, ``"gru"``, ``"transformer"``.
    """
    if not isinstance(model_name, str):
        raise ValueError(
            f"model_name must be a string, got {type(model_name).__name__}. "
            f"Supported models: {sorted(SUPPORTED_MODELS.keys())}"
        )

    key = model_name.strip().lower()
    if key not in SUPPORTED_MODELS:
        raise ValueError(
            f"Unsupported model '{model_name}'. "
            f"Supported models: {sorted(SUPPORTED_MODELS.keys())}"
        )

    model_cls = SUPPORTED_MODELS[key]
    return model_cls(**kwargs)


__all__ = [
    "TORCH_AVAILABLE",
    "LSTMVolatilityModel",
    "GRUVolatilityModel",
    "TransformerVolatilityModel",
    "SUPPORTED_MODELS",
    "build_model",
]
