"""Experiment configuration.

`load_config()` builds the single config object (`cfg`) that every VibroFM component
reads from. It merges three things:

1. Run options (dataset, stage, batch size, ...): the same options the CLI exposes.
2. The dataset YAML (`data/<dataset>.yaml`), stored as `cfg.dataset_config`.
   It holds data paths, model hyperparameters, FOCAL settings, and augmenter settings.
   `data/<dataset>.local.yaml`, if it exists, overrides it: put the paths of your machine there
   (git ignores it).
3. Derived values (task, train mode, number of classes, checkpoint name suffixes, ...).

Building a config has no side effects: it does not create folders, touch logging,
or change environment variables. Experiment folders are handled by `vibrofm.engine.runs`.

Example:
    cfg = load_config("MOD", stage="pretrain", epochs=2, batch_size=128)
    cfg = load_config("MOD", stage="finetune", finetune_set="mod",
                      overrides={"FOCAL.finetune_optimizer.start_lr": 1e-4})
    cfg = load_config("MOD", stage="finetune", finetune_set="field2026")
"""

import copy
import logging
from argparse import Namespace
from pathlib import Path

import torch
import yaml

# Repository root (the folder that contains `vibrofm/` and `data/`).
REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_CONFIG_DIR = REPO_ROOT / "data"

# Learning framework -> train mode. Register new frameworks here.
LEARN_FRAMEWORKS = {
    "FOCAL": "contrastive",
    "no": "supervised",
}
"""`learn_framework` -> train mode. A new pretraining framework needs an entry here ("contrastive")."""

# Default downstream task of each dataset.
DEFAULT_TASKS = {
    "MOD": "vehicle_classification",
}

# Run options and their defaults. These match the CLI flags in `vibrofm/cli.py`.
DEFAULTS = {
    "tag": None,
    "dataset": "MOD",
    "task": None,
    "model": "SwinTransformer",
    "learn_framework": "FOCAL",
    "stage": "pretrain",
    "label_ratio": 1.0,
    "finetune_run_id": None,
    "model_weight": None,
    "batch_size": None,
    "gpu": "0",
    "balanced_sample": False,
    "comments": None,
    "finetune_set": "default",
    "test_set": "default",
    "modality": None,
    "workers": 10,
    "progress": True,  # show tqdm progress bars
    "tsne": False,  # vibrofm.test: also save a t-SNE plot of the test-set features
}

BOOL_OPTIONS = {
    "progress",
    "balanced_sample",
    "tsne",
}


def to_bool(flag):
    """Convert "true"/"false" strings (CLI style) or bools to bool."""
    if isinstance(flag, bool):
        return flag
    return str(flag).lower() == "true"


def load_yaml(path):
    with open(path, "r") as f:
        return yaml.safe_load(f)


def merge_yaml(base, local):
    """Overwrite `base` with the values of `local`, section by section."""
    for key, value in local.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            merge_yaml(base[key], value)
        else:
            base[key] = value


def resolve_device(gpu):
    """Turn a GPU id ("0", 1, "cpu") into a torch.device."""
    gpu = str(gpu).strip().lower().replace("cuda:", "")
    if gpu in {"cpu", "-1", "none", ""} or not torch.cuda.is_available():
        if gpu not in {"cpu", "-1", "none", ""}:
            logging.warning("CUDA is not available, falling back to CPU.")
        return torch.device("cpu")
    gpu_id = int(gpu.split(",")[0])  # single-GPU training only
    torch.cuda.set_device(gpu_id)
    return torch.device(f"cuda:{gpu_id}")


def get_train_mode(learn_framework):
    """Train mode of a framework: "contrastive" for FOCAL, "supervised" for "no" (see `LEARN_FRAMEWORKS`)."""
    if learn_framework not in LEARN_FRAMEWORKS:
        raise ValueError(f"Invalid learn_framework provided: {learn_framework}")
    return LEARN_FRAMEWORKS[learn_framework]


def epochs_key(cfg):
    """Path (in `cfg.dataset_config`) of the epoch count used by the current stage."""
    if cfg.train_mode == "supervised":
        return (cfg.model, "lr_scheduler", "train_epochs")
    if cfg.stage == "pretrain":
        return (cfg.learn_framework, "pretrain_lr_scheduler", "train_epochs")
    if cfg.stage == "finetune":
        return (cfg.learn_framework, "finetune_lr_scheduler", "train_epochs")
    raise ValueError(f"No epoch setting for stage {cfg.stage}")


def get_epochs(cfg):
    """Epoch count of the current stage, read from the YAML (see `epochs_key`)."""
    node = cfg.dataset_config
    for key in epochs_key(cfg):
        node = node[key]
    return node


def set_by_path(config, dotted_key, value):
    """Set `config["a"]["b"]["c"] = value` from the key "a.b.c". Intermediate keys must exist."""
    keys = dotted_key.split(".") if isinstance(dotted_key, str) else list(dotted_key)
    node = config
    for key in keys[:-1]:
        if key not in node:
            raise KeyError(f"Unknown config key '{key}' in override '{dotted_key}'")
        node = node[key]
    node[keys[-1]] = value


def _finetune_suffix(cfg):
    """Checkpoint/log name suffix for finetuning, e.g. "_finetune_mod_1.0".

    The parts are `[_{modality}]_{finetune_set}_{label_ratio}[_exp{finetune_run_id}]`,
    so field2026 gives "_finetune_field2026_1.0".
    """
    parts = [
        cfg.modality,
        cfg.finetune_set,
        cfg.label_ratio,
        None if cfg.finetune_run_id is None else f"exp{cfg.finetune_run_id}",
    ]
    return "_finetune" + "".join(f"_{part}" for part in parts if part is not None)


def _batch_size(cfg):
    if cfg.batch_size is not None:
        return cfg.batch_size
    return 256 if cfg.stage == "pretrain" else 128


def load_config(
    dataset="MOD",
    stage="pretrain",
    *,
    epochs=None,
    overrides=None,
    config_path=None,
    option="train",
    workers=8,
    **options,
):
    """Build the experiment config.

    Args:
        dataset: dataset name; the YAML is read from `data/<dataset>.yaml`.
        stage: "pretrain" (FOCAL self-supervised), "finetune" (train the classifier head
            on top of a pretrained backbone), or "train" (supervised, with learn_framework="no").
        epochs: number of training epochs for this stage (written into the YAML scheduler
            setting, so the cosine LR schedule matches the run length).
        overrides: {"dotted.key.in.yaml": value} edits applied to `cfg.dataset_config`.
        config_path: explicit YAML path (defaults to `data/<dataset>.yaml`).
        option: "train" or "test" (test picks dataloaders from `test_set`).
        **options: any key of `DEFAULTS` (batch_size, gpu, finetune_set, ...).

    Returns:
        argparse.Namespace with the run options, `dataset_config`, and derived fields.
    """
    unknown = set(options) - set(DEFAULTS)
    if unknown:
        raise TypeError(f"Unknown config option(s): {sorted(unknown)}")

    values = dict(DEFAULTS)
    values.update(options)
    values["dataset"] = dataset
    values["stage"] = stage
    values["option"] = option
    cfg = Namespace(**values)

    # normalize option types (the CLI passes strings)
    for key in BOOL_OPTIONS:
        setattr(cfg, key, to_bool(getattr(cfg, key)))
    cfg.label_ratio = float(cfg.label_ratio)
    cfg.workers = workers
    cfg.gpu = str(cfg.gpu)

    # hardware
    cfg.device = resolve_device(cfg.gpu)

    # task and dataset YAML
    cfg.task = DEFAULT_TASKS[cfg.dataset] if cfg.task is None else cfg.task
    cfg.config_path = str(config_path or DATA_CONFIG_DIR / f"{cfg.dataset}.yaml")
    cfg.dataset_config = copy.deepcopy(load_yaml(cfg.config_path))
    local_path = Path(cfg.config_path).with_suffix(".local.yaml")
    if local_path.exists():
        merge_yaml(cfg.dataset_config, load_yaml(local_path) or {})

    if cfg.modality is not None:
        assert cfg.modality in cfg.dataset_config["modality_names"], f"Invalid modality provided: {cfg.modality}"
        cfg.dataset_config["modality_names"] = [cfg.modality]

    # derived settings
    cfg.sequence_sampler = cfg.learn_framework in {"FOCAL"}
    cfg.train_mode = get_train_mode(cfg.learn_framework)
    cfg.batch_size = _batch_size(cfg)
    cfg.finetune_suffix = _finetune_suffix(cfg)
    cfg.tag_suffix = cfg.finetune_suffix if cfg.stage == "finetune" else ""
    cfg.num_class = 1
    if cfg.stage in {"train", "finetune"}:
        cfg.num_class = cfg.dataset_config[cfg.task][cfg.finetune_set]["num_classes"]

    # user edits to the YAML
    if epochs is not None:
        set_by_path(cfg.dataset_config, epochs_key(cfg), int(epochs))
    for key, value in (overrides or {}).items():
        set_by_path(cfg.dataset_config, key, value)

    return cfg
