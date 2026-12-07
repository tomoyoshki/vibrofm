"""Learning objectives: the FOCAL pretraining framework/loss and the supervised (finetuning) losses."""

import torch.nn as nn

from vibrofm.config import LEARN_FRAMEWORKS
from vibrofm.objectives.focal import FOCAL, pretrain_loss, split_features
from vibrofm.objectives.focal_loss import FOCALLoss

# learn_framework -> (framework wrapper, pretraining loss). Register new frameworks here
# (and their train mode in vibrofm.config.LEARN_FRAMEWORKS).
FRAMEWORKS = {
    "FOCAL": (FOCAL, FOCALLoss),
}
"""`cfg.learn_framework` -> (framework wrapper class, pretraining loss class)."""


def register_objective(name, framework_cls, loss_cls):
    """Make a pretraining objective available as `learn_framework=name` (see notebook 4 and
    docs/guides/new_objective.md).

    `framework_cls(cfg, backbone)` encodes two augmented views, and `loss_cls(cfg)` compares them.
    Its settings are read from the `name:` section of the dataset YAML. Registering in a notebook lasts
    for that Python session; for the command line, add it to `FRAMEWORKS` and `config.LEARN_FRAMEWORKS`.
    """
    FRAMEWORKS[name] = (framework_cls, loss_cls)
    LEARN_FRAMEWORKS[name] = "contrastive"


def build_framework(cfg, backbone):
    """Wrap a backbone with the pretraining framework (e.g. FOCAL)."""
    if cfg.train_mode != "contrastive":
        raise ValueError(f"No pretraining framework for train mode {cfg.train_mode}")
    if cfg.learn_framework not in FRAMEWORKS:
        raise NotImplementedError(f"Invalid {cfg.train_mode} framework {cfg.learn_framework} provided")
    framework_cls, _ = FRAMEWORKS[cfg.learn_framework]
    return framework_cls(cfg, backbone).to(cfg.device)


def build_loss(cfg):
    """Loss for the current stage.

    - pretrain: the framework loss (FOCALLoss)
    - finetune / supervised: cross-entropy (it takes the raw logits and applies log-softmax itself)
    """
    if cfg.train_mode == "supervised" or cfg.stage == "finetune":
        return nn.CrossEntropyLoss()

    if cfg.train_mode == "contrastive":
        if cfg.learn_framework not in FRAMEWORKS:
            raise NotImplementedError(f"Loss function for {cfg.learn_framework} yet implemented")
        _, loss_cls = FRAMEWORKS[cfg.learn_framework]
        return loss_cls(cfg).to(cfg.device)

    raise ValueError(f"Invalid train mode provided: {cfg.train_mode}")


__all__ = [
    "FOCAL", "FOCALLoss", "split_features", "pretrain_loss",
    "build_framework", "build_loss", "register_objective", "FRAMEWORKS",
]
