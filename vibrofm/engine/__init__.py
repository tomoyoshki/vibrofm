"""Training engine: trainers, evaluation, checkpoints, and experiment folders."""

from vibrofm.engine import runs
from vibrofm.engine.checkpoint import class_layer_state, load_weights
from vibrofm.engine.embeddings import extract_embeddings, plot_tsne
from vibrofm.engine.evaluation import evaluate
from vibrofm.engine.knn import compute_knn
from vibrofm.engine.metrics import Metrics, plot_confusion
from vibrofm.engine.trainer import (
    BaseTrainer,
    FinetuneTrainer,
    PretrainTrainer,
    SupervisedTrainer,
    build_trainer,
)

__all__ = [
    "runs",
    "load_weights",
    "class_layer_state",
    "evaluate",
    "Metrics",
    "compute_knn",
    "extract_embeddings",
    "plot_tsne",
    "plot_confusion",
    "BaseTrainer",
    "PretrainTrainer",
    "FinetuneTrainer",
    "SupervisedTrainer",
    "build_trainer",
]
