"""PyTorch model definitions, custom layers, and utilities for loading/reconfiguring models."""

from torch import nn
from torchvision.models import get_model as tv_get_model
from torchvision.models import get_model_weights as tv_get_weights

from .fancy_layers import (
    Interpolate2d,
    LowRankConv2d,
    LowRankLinear,
    ProcrustesConv2d,
    ProcrustesLinear,
    Regressable,
    RegressableConv2d,
    RegressableLinear,
)
from .graph_module_plus import GraphModulePlus
from .retina import PreparedImage, Retina
from .sparse_auto_encoder import SparseAutoEncoder


def get_pretrained_model(name: str) -> nn.Module:
    """Load a torchvision model by name (see `torchvision.models.list_models()`) with its
    default pretrained weights."""
    weights = tv_get_weights(name).DEFAULT
    return tv_get_model(name, weights=weights)


__all__ = [
    "GraphModulePlus",
    "Interpolate2d",
    "LowRankConv2d",
    "LowRankLinear",
    "PreparedImage",
    "ProcrustesConv2d",
    "ProcrustesLinear",
    "Regressable",
    "RegressableConv2d",
    "RegressableLinear",
    "Retina",
    "SparseAutoEncoder",
    "get_pretrained_model",
]
