import torch
import logging
import random
import numpy as np

from torch.utils.data import DataLoader
from vibrofm.data.datasets import MultiModalDataset, MultiModalSequenceDataset
from torch.utils.data import Sampler


def build_dataloader(cfg, split, *, batch_size=None, workers=None, max_samples=None):
    """Build the dataloader for a split ("train", "val", or "test") of the configured dataset.

    Which index file is used:
      - pretrain stage, train split: `pretrain_index_file`
      - otherwise: `<task>.<finetune_set>.<split>_index_file` (test option: `<task>.<test_set>...`)
    During FOCAL pretraining all splits use `MultiModalSequenceDataset` + `BatchSeqSampler`.

    Args:
        batch_size: defaults to `cfg.batch_size`.
        workers: dataloader worker processes, defaults to `cfg.workers`.
        max_samples: keep only the first N samples of the index file (for quick experiments).
    """
    batch_size = cfg.batch_size if batch_size is None else batch_size
    workers = cfg.workers if workers is None else workers

    # the set of the task whose index files are read
    set_name = "default"
    if cfg.stage in {"train", "finetune"}:
        set_name = cfg.finetune_set

    if cfg.option in {"test"}:
        if cfg.test_set == "default" and cfg.finetune_set != "default":
            set_name = cfg.finetune_set
        else:
            set_name = cfg.test_set

    # select the index file
    label_ratio = 1
    if split == "train":
        if cfg.train_mode not in {"supervised"} and cfg.stage == "pretrain":
            key = "pretrain_index_file"
            index_file = cfg.dataset_config[key]
        else:
            key = f"{cfg.task}.{set_name}.train_index_file"
            index_file = cfg.dataset_config[cfg.task][set_name]["train_index_file"]
            label_ratio = cfg.label_ratio
    elif split == "val":
        key = f"{cfg.task}.{set_name}.val_index_file"
        index_file = cfg.dataset_config[cfg.task][set_name]["val_index_file"]
    else:
        key = f"{cfg.task}.{set_name}.test_index_file"
        index_file = cfg.dataset_config[cfg.task][set_name]["test_index_file"]

    logging.info(f"=\tLoading {split} dataloader index file: {key}")

    # which sampler
    balanced = (
        cfg.balanced_sample
        and cfg.option == "train"
        and split == "train"
        and (cfg.train_mode == "supervised" or cfg.stage == "finetune")
    )
    sequences = cfg.sequence_sampler and cfg.train_mode == "contrastive" and cfg.stage == "pretrain"

    # the dataset
    if sequences:
        dataset = MultiModalSequenceDataset(cfg, index_file, max_samples=max_samples)
        batch_size = min(batch_size, len(dataset) * cfg.dataset_config["seq_len"])
    else:
        dataset = MultiModalDataset(cfg, index_file, label_ratio, balanced, max_samples=max_samples)
        batch_size = min(batch_size, len(dataset))

    # the dataloader, with a weighted sampler for class-balanced training
    if balanced:
        sampler = torch.utils.data.sampler.WeightedRandomSampler(dataset.sample_weights, dataset.epoch_len)
        dataloader = DataLoader(dataset, batch_size=batch_size, sampler=sampler, num_workers=workers)
        logging.info("=\tUsing class balanced sampler for training")
    elif sequences:
        sampler = BatchSeqSampler(cfg, batch_size, dataset)
        dataloader = DataLoader(dataset, batch_sampler=sampler, num_workers=workers)
    else:
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=(split == "train"), num_workers=workers)

    return dataloader


class BatchSeqSampler(Sampler):
    """Batch sampler for FOCAL pretraining: each batch is `batch_size // seq_len` whole subsequences.

    Subsequences of `MultiModalSequenceDataset` are shuffled every epoch; the sample indices of the
    chosen subsequences are concatenated, so consecutive rows of a batch are consecutive windows.
    """

    def __init__(self, cfg, batch_size, dataset):
        self.dataset = dataset
        self.cfg = cfg
        self.subseq_batch_size = batch_size // cfg.dataset_config["seq_len"]
        self.subseq_count = len(self.dataset.subseqs)
        self.subseq_indices = list(range(self.subseq_count))

    def __iter__(self):
        """
        Randomly sample a subset of subsequences, and return the list of contained sample indices.
        """
        random.shuffle(self.subseq_indices)

        # cut the shuffled subsequences into batches and list their sample indices
        for start in range(0, self.subseq_count, self.subseq_batch_size):
            batch_sample_indices = []
            batch_subseqs = [
                self.dataset.subseqs[subseq_index]
                for subseq_index in self.subseq_indices[start : start + self.subseq_batch_size]
            ]
            for subseq in batch_subseqs:
                batch_sample_indices.extend(self.dataset.subseq_to_sample_idx[subseq])

            yield batch_sample_indices

    def __len__(self):
        return np.ceil(self.subseq_count / self.subseq_batch_size).astype(int)
