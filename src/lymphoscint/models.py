"""Pretrained CNN model builders, two-phase layer freezing, and Grad-CAM target layers."""

from __future__ import annotations

import torch.nn as nn
import timm

ARCH_SPECS: dict[str, dict[str, str]] = {
    "resnet50": {
        "display_name": "ResNet50",
        "head_prefix": "fc",
        "last_block_prefix": "layer4",
        "gradcam_layer": "layer4",
    },
    "densenet121": {
        "display_name": "DenseNet121",
        "head_prefix": "classifier",
        "last_block_prefix": "features.denseblock4",
        "gradcam_layer": "features.norm5",
    },
    "efficientnet_b0": {
        "display_name": "EfficientNetB0",
        "head_prefix": "classifier",
        "last_block_prefix": "blocks.6",
        "gradcam_layer": "conv_head",
    },
}


def list_architectures() -> list[str]:
    return list(ARCH_SPECS.keys())


def build_model(name: str, pretrained: bool = True, drop_rate: float = 0.2) -> nn.Module:
    """Instantiate a 2-class ImageNet-pretrained architecture via timm."""
    if name not in ARCH_SPECS:
        raise ValueError(f"Unknown model {name!r}. Supported: {list(ARCH_SPECS)}")
    return timm.create_model(name, pretrained=pretrained, num_classes=2, drop_rate=drop_rate)


def set_trainable_phase(model: nn.Module, name: str, phase: str) -> None:
    """Configure trainable parameters for two-stage transfer learning.

    phase='head': only classification head is trainable.
    phase='last_block': classification head + top convolutional block (+ final norm/conv_head) trainable.
    """
    if name not in ARCH_SPECS:
        raise ValueError(f"Unknown model {name!r}")
    if phase not in {"head", "last_block"}:
        raise ValueError(f"phase must be 'head' or 'last_block', got {phase!r}")

    spec = ARCH_SPECS[name]
    allowed_prefixes = [spec["head_prefix"]]
    if phase == "last_block":
        allowed_prefixes.append(spec["last_block_prefix"])
        if name == "densenet121":
            allowed_prefixes.append("features.norm5")
        elif name == "efficientnet_b0":
            allowed_prefixes.extend(["conv_head", "bn2", "blocks.5"])

    trainable_count = 0
    for param_name, param in model.named_parameters():
        is_allowed = any(
            param_name == pref or param_name.startswith(pref + ".")
            for pref in allowed_prefixes
        )
        param.requires_grad = is_allowed
        if is_allowed:
            trainable_count += param.numel()

    if trainable_count == 0:
        raise RuntimeError(f"No trainable parameters matched for {name} in phase={phase!r}")


def set_frozen_bn_eval(model: nn.Module) -> None:
    """Keep BatchNorm layers with frozen affine weights in eval mode so running stats don't drift on tiny batches."""
    for module in model.modules():
        if isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d)):
            weight = getattr(module, "weight", None)
            if weight is not None and not weight.requires_grad:
                module.eval()


def get_gradcam_target_layer(model: nn.Module, name: str) -> nn.Module:
    """Resolve the last spatial feature layer for Grad-CAM."""
    if name not in ARCH_SPECS:
        raise ValueError(f"Unknown model {name!r}")
    path = ARCH_SPECS[name]["gradcam_layer"]
    cur: nn.Module = model
    for attr in path.split("."):
        cur = getattr(cur, attr)
    return cur


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
