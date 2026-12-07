"""Make the short pretraining runs that notebook 2 compares: one encoder, saved after 10, 50, 100 and 500 batches.

    python docs/scripts/pretrain_batches.py [-gpu 0]

The setup is notebook 2's: FOCAL on MOD, seed 0, batches of 128 windows, and the learning rate at its start value
(within one epoch, the trainer does not change it). Each encoder is saved like a pretraining checkpoint, next to the
reference encoder:

    weights/MOD_SwinTransformer/exp0_contrastive_FOCAL-reference/MOD_SwinTransformer_pretrain_{10,50,100,500}_batches.pt

One epoch is 299 batches, so the 500-batch encoder sees the data almost twice. On a free GPU this takes about 2 minutes.
"""

import argparse
import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from vibrofm import Augmenter, build_backbone, build_dataloader, load_config, set_seed  # noqa: E402
from vibrofm.engine import PretrainTrainer  # noqa: E402
from vibrofm.objectives import FOCALLoss  # noqa: E402

SAVE_AFTER = (10, 50, 100, 500)
FOLDER = REPO / "weights/MOD_SwinTransformer/exp0_contrastive_FOCAL-reference"


def batches(loader):
    """The loader's batches, epoch after epoch."""
    while True:
        yield from loader


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("-gpu", default="0")
    args = parser.parse_args()

    set_seed(0)
    cfg = load_config("MOD", stage="pretrain", epochs=1, batch_size=128, workers=8, gpu=args.gpu)
    trainer = PretrainTrainer(cfg, build_backbone(cfg), Augmenter(cfg), FOCALLoss(cfg))
    trainer.framework.train()
    for step, batch in enumerate(batches(build_dataloader(cfg, "train")), start=1):
        loss = trainer.train_step(batch)
        if step in SAVE_AFTER:
            path = FOLDER / f"MOD_SwinTransformer_pretrain_{step}_batches.pt"
            torch.save(trainer.backbone.state_dict(), path)
            print(f"{step} batches: FOCAL loss {loss:.1f}, saved {path.relative_to(REPO)}", flush=True)
        if step == max(SAVE_AFTER):
            break


if __name__ == "__main__":
    main()
