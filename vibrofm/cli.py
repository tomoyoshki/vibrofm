"""Command-line flags for `python -m vibrofm.train` and `python -m vibrofm.test`.

The flags map one-to-one onto `vibrofm.config.load_config` options, plus `-epochs` and `-seed`.
Booleans take true/false, e.g. `-tsne=true`.
"""

import argparse

from vibrofm.config import DEFAULTS


def _str(default):
    """CLI default as the original scripts used it (bools as "true"/"false" strings)."""
    if isinstance(default, bool):
        return "true" if default else "false"
    return default


# (flag, type, help). Defaults come from vibrofm.config.DEFAULTS.
FLAGS = [
    ("tag", str, "Run tag, appended to the run folder name as -<tag>."),
    ("dataset", str, "Dataset to use (reads data/<dataset>.yaml)."),
    ("task", str, "The downstream task to evaluate."),
    ("model", str, "The backbone model to use."),
    ("learn_framework", str, "Learning framework: FOCAL (self-supervised) or no (supervised)."),
    ("stage", str, "pretrain / finetune (FOCAL), or train (supervised)."),
    ("label_ratio", float, "Ratio of labeled data used in supervised training or finetuning."),
    ("finetune_run_id", int, "Run id when finetuning several times with label_ratio < 1."),
    ("model_weight", str, "Run folder to finetune/test from (default: newest matching run)."),
    ("batch_size", int, "Batch size (default: 256 for pretraining, 128 otherwise)."),
    ("gpu", str, "Which GPU to use."),
    ("balanced_sample", str, "Finetuning: draw windows so that every class is equally likely (true/false)."),
    ("comments", str, "Comments for this experiment."),
    ("finetune_set", str, "Dataset set to finetune on (key under the task in the YAML)."),
    ("test_set", str, "Dataset set to test on."),
    ("modality", str, "Use a single modality."),
    ("workers", int, "Dataloader worker processes."),
    ("tsne", str, "true: vibrofm.test also saves a t-SNE plot of the test-set features in the run folder."),
]


def build_parser():
    parser = argparse.ArgumentParser(description="VibroFM training / testing")
    for name, flag_type, help_text in FLAGS:
        parser.add_argument(f"-{name}", type=flag_type, default=_str(DEFAULTS[name]), help=help_text)
    parser.add_argument("-epochs", type=int, default=None, help="Epochs for this stage (default: from the YAML).")
    parser.add_argument("-seed", type=int, default=None, help="Random seed (default: not seeded).")
    return parser


def parse_cli_args(argv=None):
    """Parse CLI flags into a dict of `load_config` keyword arguments (+ "epochs", "seed")."""
    return vars(build_parser().parse_args(argv))
