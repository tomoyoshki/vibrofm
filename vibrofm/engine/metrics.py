"""`Metrics`: the result of evaluating a model on one split, and how it is logged.

    metrics = evaluate(cfg, model, augmenter, test_loader, loss_fn)
    metrics                         # Metrics(loss=1.9727, acc=0.1406, f1=0.0561, confusion=7x7)
    metrics.acc, metrics.f1, metrics.confusion
    print(metrics.report("Test"))   # the lines the trainers log, confusion matrix included
    metrics.to_record("test")       # {"test_loss": ..., "test_acc": ..., "test_f1": ..., "test_confusion": ...}

The evaluation functions in `evaluation.py` return a `Metrics`; the trainers turn it into a
history record with `to_record` and log it with `log`.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

import numpy as np

from vibrofm.utils.plot_style import BLUES, INK

# TensorBoard section for each split name.
TENSORBOARD_SECTIONS = {"Val": "Validation", "Test": "Evaluation"}


@dataclass(repr=False)
class Metrics:
    """Evaluation results on one split.

    `acc` is the accuracy, `f1` the macro F1 and `confusion` the confusion matrix
    (see `evaluation.eval_task_metrics`).
    """

    loss: float
    acc: Optional[float] = None
    f1: Optional[float] = None
    confusion: Optional[np.ndarray] = None

    @classmethod
    def from_task_metrics(cls, loss, metrics):
        """Build from the output of `eval_task_metrics`, `(acc, f1, confusion)`."""
        acc, f1, confusion = metrics
        return cls(loss=float(loss), acc=float(acc), f1=float(f1), confusion=confusion)

    @property
    def main(self):
        """The metric that picks the "best" checkpoint: accuracy."""
        return self.acc

    def to_record(self, prefix):
        """Flat dict for the training history, e.g. {"val_loss", "val_acc", "val_f1", "val_confusion"}."""
        return {f"{prefix}_{key}": getattr(self, key) for key in ["loss", "acc", "f1", "confusion"]}

    def lines(self, split=""):
        """The report as a list of log messages, e.g. ["Val loss: ...", "Val acc: ..., val f1: ...", ...]."""
        name = f"{split} " if split else ""
        lower = f"{split.lower()} " if split else ""
        return [
            f"{name}loss: {self.loss: .5f}",
            f"{name}acc: {self.acc: .5f}, {lower}f1: {self.f1: .5f}",
            f"{name}confusion matrix:\n {self.confusion} \n",
        ]

    def report(self, split=""):
        """The report as one string (what `log` writes)."""
        return "\n".join(self.lines(split))

    def log(self, split="Val", writer=None, step=None):
        """Log the report with `logging.info`, and write the scalars to TensorBoard if `writer` is given."""
        for line in self.lines(split):
            logging.info(line)
        if writer is not None:
            section = TENSORBOARD_SECTIONS.get(split, split)
            names = {"loss": "loss", "acc": "accuracy", "f1": "F1 score"}
            for key, name in names.items():
                writer.add_scalar(f"{section}/{split} {name}", getattr(self, key), step)

    def __repr__(self):
        fields = ["loss", "acc", "f1"]
        parts = [f"{key}={getattr(self, key):.4f}" for key in fields if getattr(self, key) is not None]
        if self.confusion is not None and np.ndim(self.confusion) == 2:
            parts.append("confusion={}x{}".format(*np.shape(self.confusion)))
        return f"Metrics({', '.join(parts)})"



def plot_confusion(confusion, class_names=None, *, ax=None, title=None):
    """Draw a confusion matrix: for each true class, the share of its windows given each predicted class.

    Args:
        confusion: window counts, shape [classes, classes], rows are true classes, e.g. `Metrics.confusion`.
        class_names: tick labels, indexed by class. Without them the ticks show the indices.
        ax: matplotlib axes to draw on. By default a new 5 x 5 inch figure.
        title: axes title.

    Returns:
        The matplotlib axes. Save the plot with `ax.figure.savefig(path)`.
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    confusion = np.asarray(confusion, dtype=float)
    totals = confusion.sum(axis=1, keepdims=True)
    shares = np.divide(confusion, totals, out=np.zeros_like(confusion), where=totals > 0)  # a class may have no windows
    names = [str(i) for i in range(len(confusion))] if class_names is None else list(class_names)

    if ax is None:
        _, ax = plt.subplots(figsize=(5, 5))
    ax.imshow(shares, cmap=LinearSegmentedColormap.from_list("shares", BLUES), vmin=0, vmax=1)
    ax.set_xticks(range(len(names)), names, rotation=45, ha="right")
    ax.set_yticks(range(len(names)), names)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    if title:
        ax.set_title(title)
    for (row, column), share in np.ndenumerate(shares):
        ax.text(column, row, f"{share:.0%}", ha="center", va="center", color="white" if share > 0.6 else INK)
    return ax
