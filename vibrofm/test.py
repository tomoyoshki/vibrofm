"""Evaluate a finetuned model from the command line.

    python -m vibrofm.test -stage=finetune -finetune_set=mod

Loads the "latest" checkpoint of the matching stage from the newest run folder
(or `-model_weight=<run folder>`) and reports loss, accuracy, F1, and the confusion matrix
on the test split. With `-tsne=true` it also saves a t-SNE plot of the test-set features
next to the checkpoint (`<checkpoint>_tsne.png`).
"""

import os
import warnings

import matplotlib.pyplot as plt

from vibrofm.cli import parse_cli_args
from vibrofm.config import load_config
from vibrofm.data import Augmenter, build_dataloader
from vibrofm.engine import runs
from vibrofm.engine.checkpoint import load_weights
from vibrofm.engine.embeddings import extract_embeddings, plot_tsne
from vibrofm.engine.evaluation import evaluate
from vibrofm.models import build_backbone
from vibrofm.objectives import build_loss
from vibrofm.utils import set_seed

warnings.simplefilter("ignore", UserWarning)


def test(cfg, root=None, which="latest"):
    """Evaluate the `which` ("latest" or "best") checkpoint for `cfg` on the test split."""
    print(f"=\t[Finetune suffix]: {cfg.finetune_suffix}")
    print(f"=\t[Tag suffix]: {cfg.tag_suffix}")

    test_loader = build_dataloader(cfg, "test")
    augmenter = Augmenter(cfg)

    run_dir = runs.resolve_run(cfg, root)
    weight = runs.checkpoint_path(cfg, run_dir, which)
    model = load_weights(build_backbone(cfg), weight, include_class_layer=True, device=cfg.device)
    print(f"Weight: {weight}")

    metrics = evaluate(cfg, model, augmenter, test_loader, build_loss(cfg))
    print(metrics.report("Test"))

    if cfg.tsne:
        save_tsne(cfg, model, augmenter, test_loader, os.path.splitext(weight)[0] + "_tsne.png")

    # Same return values as before the Metrics refactor.
    return metrics.loss, metrics.acc, metrics.f1


def save_tsne(cfg, model, augmenter, loader, path):
    """Save a t-SNE plot of the features (the class head's input) of every 2nd window in `loader`."""
    embeddings, labels = extract_embeddings(cfg, model, augmenter, loader)
    class_names = cfg.dataset_config[cfg.task].get("class_names")
    ax = plot_tsne(embeddings, labels, class_names, title=f"{cfg.dataset} test set, t-SNE of the features")
    ax.figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(ax.figure)
    print(f"t-SNE plot: {path}")


def main(argv=None):
    options = parse_cli_args(argv)
    seed, _ = options.pop("seed"), options.pop("epochs")
    dataset, stage = options.pop("dataset"), options.pop("stage")
    if seed is not None:
        set_seed(seed)
    cfg = load_config(dataset, stage, option="test", **options)
    return test(cfg)


if __name__ == "__main__":
    main()
