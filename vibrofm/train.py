"""Train from the command line.

    python -m vibrofm.train -stage=pretrain -gpu=0 [-epochs=2] [-batch_size=128] [-seed=0]
    python -m vibrofm.train -stage=finetune -finetune_set=mod
    python -m vibrofm.train -stage=finetune -finetune_set=field2026

Pretraining creates a new weights/<dataset>_<model>/exp<N>_contrastive_FOCAL folder;
finetuning trains on top of the newest one (or `-model_weight=<run folder>`).
The same steps are available as a library; see `train()` below and notebooks/.
"""

import os
import sys
import logging
import warnings

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from vibrofm.cli import parse_cli_args
from vibrofm.config import load_config
from vibrofm.data import Augmenter, build_dataloader
from vibrofm.engine import runs
from vibrofm.engine.trainer import build_trainer
from vibrofm.models import build_backbone
from vibrofm.objectives import build_loss
from vibrofm.utils import set_seed, setup_logging

warnings.simplefilter("ignore", UserWarning)
np.set_printoptions(threshold=sys.maxsize)
torch.set_printoptions(threshold=sys.maxsize)


def train(cfg, root=None):
    """Run one training stage for `cfg`, saving into the weights/ layout under `root` (default: cwd)."""
    # Experiment folder: pretraining / supervised training start a new one, finetuning reuses one.
    if cfg.stage == "finetune":
        run_dir = runs.resolve_run(cfg, root)
    else:
        run_dir = runs.create_run(cfg, root)

    log_file, tensorboard_dir = runs.log_paths(cfg, run_dir)
    if os.path.exists(log_file):
        os.remove(log_file)
    setup_logging(log_file, fmt=logging.BASIC_FORMAT)

    logging.info(f"=\t[Device]: {cfg.device} (torch {torch.__version__})")
    logging.info(f"=\t[Model weights path]: {run_dir}")
    logging.info(f"=\t[Classifier weight file]: {os.path.basename(runs.checkpoint_path(cfg, run_dir, 'best'))}")
    logging.info(f"=\t[Finetune suffix]: {cfg.finetune_suffix}")
    logging.info(f"=\t[Tag suffix]: {cfg.tag_suffix}")
    runs.write_comments(cfg, run_dir)

    # Data
    train_loader = build_dataloader(cfg, "train")
    val_loader = build_dataloader(cfg, "val")
    test_loader = build_dataloader(cfg, "test")
    logging.info(f"{'='*30}Dataloaders loaded{'='*30}")
    logging.info(f"=\tTrain: {len(train_loader)}")
    logging.info(f"=\tVal: {len(val_loader)}")
    logging.info(f"=\tTest: {len(test_loader)}")
    logging.info(f"{'='*70}")

    # Model, objective, and trainer
    augmenter = Augmenter(cfg)
    model = build_backbone(cfg)
    writer = SummaryWriter(tensorboard_dir)
    loss_fn = build_loss(cfg)

    pretrained = None
    if cfg.stage == "finetune":
        source_stage = "train" if cfg.train_mode == "supervised" else "pretrain"
        which = "best" if cfg.train_mode == "supervised" else "latest"
        pretrained = runs.checkpoint_path(cfg, run_dir, which, stage=source_stage)

    trainer = build_trainer(cfg, model, augmenter, loss_fn, pretrained=pretrained, run_dir=run_dir, writer=writer)
    history = trainer.fit(train_loader, val_loader, test_loader)

    writer.flush()
    writer.close()
    return history


def main(argv=None):
    options = parse_cli_args(argv)
    seed, epochs = options.pop("seed"), options.pop("epochs")
    dataset, stage = options.pop("dataset"), options.pop("stage")
    if seed is not None:
        set_seed(seed)
    cfg = load_config(dataset, stage, epochs=epochs, option="train", **options)
    return train(cfg)


if __name__ == "__main__":
    main()
