"""Backbone models."""

from vibrofm.models.mlp import MLP
from vibrofm.models.outputs import BackboneOutput
from vibrofm.models.SwinTransformer import SwinTransformer

# cfg.model -> backbone class. Register new backbones here.
BACKBONES = {
    "SwinTransformer": SwinTransformer,
}
"""`cfg.model` -> backbone class. Each class takes `cfg` and its `forward(freq_inputs)` returns a `BackboneOutput`."""


def register_backbone(name, cls):
    """Make a backbone class available as `model=name` (see notebook 4 and docs/guides/new_backbone.md).

    `cls(cfg)` must build the module, and its `forward(freq_inputs)` must return a `BackboneOutput`.
    Registering in a notebook lasts for that Python session; for the command line, add the class to `BACKBONES`.
    """
    BACKBONES[name] = cls
    return cls


def build_backbone(cfg):
    """Create the backbone named by `cfg.model` on `cfg.device`.

    The same module serves every stage: `model(x)` returns a `BackboneOutput` and each objective
    reads its part (`.modality_features` for FOCAL, `.features` for SimCLR and the KNN probe, `.logits` for finetuning).
    """
    if cfg.model not in BACKBONES:
        raise ValueError(f"Invalid model provided: {cfg.model}")
    return BACKBONES[cfg.model](cfg).to(cfg.device)


__all__ = ["BackboneOutput", "MLP", "SwinTransformer", "BACKBONES", "build_backbone", "register_backbone"]
