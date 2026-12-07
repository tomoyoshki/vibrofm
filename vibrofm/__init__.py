"""VibroFM: multi-modal (seismic + acoustic) vehicle classification with FOCAL pretraining.

Typical use (see notebooks/ and docs/):

    from vibrofm import load_config, build_dataloader, Augmenter, build_backbone, build_loss
    from vibrofm.engine import PretrainTrainer, runs

    cfg = load_config("MOD", stage="pretrain", epochs=2, batch_size=128)
    trainer = PretrainTrainer(cfg, build_backbone(cfg), Augmenter(cfg), build_loss(cfg),
                              run_dir=runs.create_run(cfg))
    history = trainer.fit(build_dataloader(cfg, "train"), build_dataloader(cfg, "val"))

Packages:
    vibrofm.config      load_config(): options + data/<dataset>.yaml -> cfg
    vibrofm.data        datasets, dataloaders, Sample / describe(), Augmenter (augmentation + FFT)
    vibrofm.models      backbones (SwinTransformer); register_backbone() adds your own
    vibrofm.objectives  FOCAL framework and losses; register_objective() adds your own
    vibrofm.engine      trainers, evaluation, checkpoints, experiment folders
"""

from vibrofm.config import load_config
from vibrofm.data import Augmenter, Sample, build_dataloader, describe
from vibrofm.models import build_backbone, register_backbone
from vibrofm.objectives import build_framework, build_loss, register_objective
from vibrofm.utils import set_seed, setup_logging

__all__ = [
    "load_config",
    "build_dataloader",
    "Augmenter",
    "Sample",
    "describe",
    "build_backbone",
    "build_framework",
    "build_loss",
    "register_backbone",
    "register_objective",
    "set_seed",
    "setup_logging",
]
