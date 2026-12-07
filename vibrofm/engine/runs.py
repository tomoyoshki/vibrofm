"""Experiment folders and checkpoint names.

Layout (unchanged from the original scripts):

    weights/
    └── {dataset}_{model}/
        └── exp{N}_{suffix}/
            ├── experiment_args.json
            ├── model_config.json
            ├── learn_framework_config.json
            ├── {dataset}_{model}_pretrain_{best,latest}.pt
            ├── {dataset}_{model}_{task}{ft}_{best,latest}.pt
            ├── pretrain_log.txt, pretrain_events/
            └── {task}{ft}_log.txt, {task}{ft}_events/

`suffix` is `contrastive_FOCAL` or `supervised_{task}_{label_ratio}`, and `{ft}` is
`cfg.finetune_suffix`, e.g. `_finetune_mod_1.0`.

Pretraining (and supervised training) creates a new `exp{N}` folder; finetuning and
testing reuse the newest matching folder (or the one passed as `model_weight`).
`root` defaults to the current working directory.
"""

import os
import json
import logging


def weights_root(cfg, root=None):
    """weights/{dataset}_{model} under `root`."""
    return os.path.join(os.path.abspath(root or os.getcwd()), "weights", f"{cfg.dataset}_{cfg.model}")


def run_suffix(cfg):
    """Folder suffix identifying the training mode, e.g. "contrastive_FOCAL"."""
    if cfg.train_mode == "supervised":
        suffix = f"supervised_{cfg.task}_{cfg.label_ratio}"
    elif cfg.train_mode == "contrastive":
        suffix = f"{cfg.train_mode}_{cfg.learn_framework}"
    else:
        raise ValueError(f"Unknown train mode: {cfg.train_mode}")

    if cfg.tag is not None:
        suffix += f"-{cfg.tag}"
    return suffix


def find_latest_run(cfg, root=None):
    """Return (run_id, run_dir) of the newest exp folder matching the config, or (-1, None)."""
    base = weights_root(cfg, root)
    suffix = run_suffix(cfg)
    newest_id, newest_dir = -1, None
    if not os.path.isdir(base):
        return newest_id, newest_dir

    for name in os.listdir(base):
        if name.split("_", 1)[-1] != suffix:
            continue
        run_id = int(name.split("_")[0][3:])
        if run_id > newest_id:
            newest_id, newest_dir = run_id, os.path.join(base, name)
    return newest_id, newest_dir


def resolve_run(cfg, root=None):
    """Run folder to finetune or test from: `cfg.model_weight` if given, else the newest run."""
    if cfg.model_weight is not None:
        return cfg.model_weight
    run_id, run_dir = find_latest_run(cfg, root)
    if run_id == -1:
        raise FileNotFoundError(f"No existing model weights for {run_suffix(cfg)} under {weights_root(cfg, root)}")
    return run_dir


def create_run(cfg, root=None):
    """Create the next exp{N}_{suffix} folder and record the config in it."""
    base = weights_root(cfg, root)
    os.makedirs(base, exist_ok=True)
    run_id, _ = find_latest_run(cfg, root)
    run_dir = os.path.join(base, f"exp{run_id + 1}_{run_suffix(cfg)}")
    os.makedirs(run_dir, exist_ok=True)

    with open(os.path.join(run_dir, "experiment_args.json"), "w") as f:
        record = {k: v for k, v in vars(cfg).items() if isinstance(v, str)}
        f.write(json.dumps(record, indent=4))

    with open(os.path.join(run_dir, "model_config.json"), "w") as f:
        f.write(json.dumps(cfg.dataset_config[cfg.model], indent=4))

    if cfg.train_mode != "supervised" and cfg.stage == "pretrain":
        with open(os.path.join(run_dir, "learn_framework_config.json"), "w") as f:
            f.write(json.dumps(cfg.dataset_config[cfg.learn_framework], indent=4))

    return run_dir


def checkpoint_path(cfg, run_dir, which="best", stage=None, class_layer_only=False):
    """Checkpoint file for a stage ("pretrain", "finetune", "train") and `which` in {best, latest}.

    `class_layer_only=True` gives the file that finetuning writes next to the full checkpoint. It
    holds only the class layer, so it works only with the encoder the layer was trained on.
    """
    stage = stage or cfg.stage
    if stage == "pretrain":
        name = f"{cfg.dataset}_{cfg.model}_pretrain_{which}.pt"
    elif stage == "finetune":
        name = f"{cfg.dataset}_{cfg.model}_{cfg.task}{cfg.finetune_suffix}_{which}.pt"
    else:  # supervised training ("train")
        name = f"{cfg.dataset}_{cfg.model}_{cfg.task}_{which}.pt"
    if class_layer_only:
        name = name[: -len(".pt")] + "_class_layer.pt"
    return os.path.join(run_dir, name)


def log_paths(cfg, run_dir):
    """(text log file, tensorboard folder) for the current stage."""
    if cfg.train_mode == "supervised":
        return (
            os.path.join(run_dir, f"{cfg.tag_suffix}train_log.txt"),
            os.path.join(run_dir, f"{cfg.tag_suffix}train_events"),
        )
    if cfg.stage == "pretrain":
        tag = "" if cfg.tag is None else f"{cfg.tag}"
        return os.path.join(run_dir, f"{tag}pretrain_log.txt"), os.path.join(run_dir, "pretrain_events")
    if cfg.stage == "finetune":
        name = f"{cfg.task}{cfg.finetune_suffix}"
        return os.path.join(run_dir, f"{name}_log.txt"), os.path.join(run_dir, f"{name}_events")
    raise ValueError(f"Invalid stage provided: {cfg.stage}")


def write_comments(cfg, run_dir):
    """Append `cfg.comments` to a comments file in the run folder (if any)."""
    if cfg.comments is None:
        return
    tag = "" if cfg.tag is None else f"_{cfg.tag}"
    tag = f"{tag}_{cfg.stage}"
    with open(os.path.join(run_dir, f"{tag}_comments.txt"), "a") as f:
        f.write(cfg.comments)
    logging.info(f"=\t[Comments]: {cfg.comments}")
