"""Continual-learning methods: HAM, and a control with a frozen backbone and the RanPAC head."""

from ..models.backbones import create_backbone
from .frozen_ranpac import FrozenRanPAC
from .ham import HAM

METHODS = {"ham": HAM, "frozen_ranpac": FrozenRanPAC}


def get_method(config):
    """Build the configured method (`active_method.name`) on its pretrained backbone."""
    name = config["active_method"]["name"]
    if name not in METHODS:
        raise ValueError(f"Unsupported method: {name}. Choose one of {sorted(METHODS)}.")
    return METHODS[name](create_backbone(config["backbone"]), config)
