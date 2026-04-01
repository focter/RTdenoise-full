from .base import BaseModel
from .deepfilter import DeepFilterModel
from .rnnoise import RNNoiseModel
from .passthrough import PassthroughModel


def get_model(name: str, **kwargs) -> BaseModel:
    """Factory: get model by name."""
    models = {
        'deepfilter': DeepFilterModel,
        'rnnoise': RNNoiseModel,
        'passthrough': PassthroughModel,
    }
    if name not in models:
        raise ValueError(f"Unknown model: {name}. Available: {list(models.keys())}")
    return models[name](**kwargs)
