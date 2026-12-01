"""Pretrained ViT backbones from timm, used as frozen feature extractors (classifier removed)."""

import timm


def create_backbone(name: str):
    """A timm Vision Transformer without its classification head.

    HAM puts its LoRA adapters on the fused qkv projections, which timm ViTs have.
    """
    if not name.startswith("vit"):
        raise ValueError("HAM supports timm Vision Transformer backbones, whose fused qkv "
                         "projections carry the LoRA adapters.")
    return timm.create_model(name, pretrained=True, num_classes=0)
