"""Datasets of pre-windowed multi-modal samples.

Each sample is a `.pt` file listed in an index file (one absolute path per line):

    {"label": ..., "flag": ..., "data": {"shake": {"seismic": [1, 10, 20], "audio": [1, 10, 1600]}}}

`data[location][modality]` is a time-domain window split into 10 segments.
The FFT and augmentations happen later, on the GPU, in `vibrofm.data.augmenters.Augmenter`.

Both datasets return a `Sample(data, label, extra)` (see `vibrofm.data.sample`), which still unpacks
like a 3-tuple.

- `MultiModalDataset`: one sample per item, used for supervised training, finetuning, testing, and for
  pretraining with objectives that do not need subsequences (e.g. SimCLR in notebook 4).
  How the label is read depends on the dataset (see `PARSERS`). With the `site` parser it keeps only
  the windows recorded close to the vehicle (`keep_nearby`). With `balanced_sample=True` it also
  holds the per-window weights of a class-balanced sampler (`balance_weights`).
- `MultiModalSequenceDataset`: used for FOCAL pretraining. It groups consecutive windows
  of the same recording into short subsequences so the temporal losses can compare them.
"""

import logging
import os
import torch
import numpy as np

from torch.utils.data import DataLoader, Dataset
from random import shuffle

from vibrofm.data.sample import Sample

# Parser name -> MultiModalDataset method. Pick one per dataset set with a `parser:` key in the
# dataset YAML (e.g. vehicle_classification.field2026.parser: site); otherwise it is inferred
# from the file paths by `infer_parser`.
PARSERS = {
    "default": "parse_default",
    "site": "parse_site",
}
"""Parser name -> `MultiModalDataset` method that reads that dataset's label format."""

SITE_FOLDERS = ("2024-03-29-ICT", "2026-04-14-Field-Site")
"""Folders of windows made by `vibrofm.data.preprocess`; `infer_parser` reads them with `parse_site`."""


def infer_parser(index_file, pt_file=None):
    """Pick the label parser from the index/sample path."""
    if any(folder in index_file for folder in SITE_FOLDERS):
        return "site"
    return "default"


def vehicle_distances(sample):
    """{vehicle: distance to the node in metres} of a window made by `vibrofm.data.preprocess`."""
    vehicles = sample["label"]
    if isinstance(vehicles, str):
        vehicles = [vehicles]
    distance = sample["distance"]
    if not isinstance(distance, dict):
        distance = {vehicle: distance for vehicle in vehicles}
    return {vehicle: float(distance[vehicle]) for vehicle in vehicles}


class MultiModalDataset(Dataset):
    """One windowed sample per item. Returns `Sample(data, label, extra)`."""

    def __init__(self, cfg, index_file, label_ratio=1, balanced_sample=False, max_samples=None, parser=None):
        self.cfg = cfg
        self.index_file = index_file
        self.sample_files = list(np.loadtxt(index_file, dtype=str))
        set_config = cfg.dataset_config[cfg.task][cfg.finetune_set]
        self.label_dict = set_config.get("label_dict", None)
        self.distance_threshold = set_config.get("distance_threshold", 15)
        self.parser = parser or set_config.get("parser", None)
        if self.parser is not None and self.parser not in PARSERS:
            raise ValueError(f"Unknown parser '{self.parser}', choose from {list(PARSERS)}")

        if (self.parser or infer_parser(index_file)) == "site":
            self.sample_files = self.keep_nearby(self.sample_files)

        if label_ratio < 1:
            shuffle(self.sample_files)
            self.sample_files = self.sample_files[: round(len(self.sample_files) * label_ratio)]

        if max_samples is not None:
            self.sample_files = self.sample_files[:max_samples]

        if balanced_sample:
            self.sample_weights, self.epoch_len = self.balance_weights()

    def keep_nearby(self, files):
        """The windows whose nearest vehicle is closer than `distance_threshold` metres to the node.

        Reads every window once. Farther windows are dropped, so every window kept shows a vehicle.
        """
        loader = DataLoader(_NearestDistances(files), batch_size=256, num_workers=getattr(self.cfg, "workers", 0))
        distances = torch.cat(list(loader)).numpy()
        kept = [file for file, distance in zip(files, distances) if distance < self.distance_threshold]
        logging.info(f"=\tKept {len(kept)} of {len(files)} windows within {self.distance_threshold} m of a vehicle")
        return kept

    def balance_weights(self):
        """Per-window weights that make every class equally likely, for `WeightedRandomSampler`.

        Reads every window once to find its class. Returns (weights, windows drawn per epoch).
        An epoch draws as many windows as the dataset holds, so it takes as long as an unbalanced
        epoch; windows of rare classes are drawn several times, and common ones skipped.
        """
        loader = DataLoader(_ClassIndices(self), batch_size=256, num_workers=getattr(self.cfg, "workers", 0))
        classes = torch.cat(list(loader)).numpy()
        counts = np.bincount(classes, minlength=self.cfg.num_class)
        logging.info(f"=\tClass-balanced sampling, windows per class: {counts.tolist()}")
        weights = 1.0 / counts[classes]
        return torch.as_tensor(weights, dtype=torch.double), len(classes)

    def __len__(self):
        return len(self.sample_files)

    def __getitem__(self, index):
        pt_file = self.sample_files[index]
        sample = torch.load(pt_file)
        parser = self.parser or infer_parser(self.index_file, pt_file)
        return getattr(self, PARSERS[parser])(sample, pt_file)

    # ------------------------------------------------------------------ parsers
    def parse_default(self, sample, pt_file):
        """Integer label -> one-hot vector of size num_class. Used for MOD.

        Returns Sample(data, one_hot_label, -1). Single-label training takes argmax of the one-hot vector.
        In pretraining there is no class head (num_class is 1) and the pool has more vehicles than the
        task, so the label stays the class index, as in `MultiModalSequenceDataset`. Only the KNN probe reads it.
        """
        data = sample["data"]
        classes = sample["label"]
        if not isinstance(classes, list):
            classes = [classes]

        if self.cfg.stage == "pretrain":
            label = torch.FloatTensor([int(classes[0])])
        else:
            label = torch.FloatTensor([0] * self.cfg.num_class)
            for class_index in classes:
                if class_index >= 0:
                    label[class_index] = 1

        for location in data:
            for modality in data[location]:
                x = data[location][modality].reshape(1, 10, -1)
                if isinstance(x, np.ndarray):
                    x = torch.from_numpy(x)
                data[location][modality] = x.float()
        return Sample(data, label, -1)

    def parse_site(self, sample, pt_file):
        """Windows made by `vibrofm.data.preprocess` (ICT 2024, Field site 2026): one class per vehicle.

        The classes are the vehicles of `label_dict`, so the YAML `num_classes` is `len(label_dict)`.
        The dataset keeps only windows closer than `distance_threshold` metres to a vehicle
        (`keep_nearby`), and a window is labeled with its nearest vehicle.

        Returns Sample(data, one_hot_label, distance to that vehicle in metres).
        """
        if self.cfg.num_class != len(self.label_dict):
            raise ValueError(
                f"num_classes ({self.cfg.num_class}) must be len(label_dict) = {len(self.label_dict)}: "
                "one class per vehicle"
            )
        distance = vehicle_distances(sample)
        nearest = min(distance, key=distance.get)
        label = torch.zeros(self.cfg.num_class)
        label[self.label_dict[nearest]] = 1
        return Sample(sample["data"], label, distance[nearest])


class _NearestDistances(Dataset):
    """The distance from each window's nearest vehicle to the node (for `keep_nearby`)."""

    def __init__(self, files):
        self.files = files

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        return min(vehicle_distances(torch.load(self.files[index])).values())


class _ClassIndices(Dataset):
    """The class index of every window of a `MultiModalDataset` (for `balance_weights`)."""

    def __init__(self, dataset):
        self.dataset = dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        return self.dataset[index].label.argmax()


class MultiModalSequenceDataset(Dataset):
    """Samples for FOCAL pretraining, grouped into subsequences of consecutive windows.

    A sample file is named `<recording>_<window index>.pt`. Windows of one recording are sorted by
    index and cut into subsequences of `seq_len` (YAML `seq_len`, default 4); the last one is padded
    by repeating its final window. `BatchSeqSampler` (in `dataloader.py`) draws whole subsequences,
    so each batch is [num_subsequences * seq_len] samples in temporal order.

    Returns `Sample(data, label, sample_index)`: the extra field is the window's line in the index file.
    The FOCAL loss does not need it; it finds the subsequences from the order of the rows.
    """

    def __init__(self, cfg, index_file, max_samples=None):
        self.cfg = cfg
        self.sample_files = list(np.loadtxt(index_file, dtype=str))
        if max_samples is not None:
            self.sample_files = self.sample_files[:max_samples]
        self.label_dict = None
        if cfg.task in cfg.dataset_config and cfg.finetune_set in cfg.dataset_config[cfg.task]:
            self.label_dict = cfg.dataset_config[cfg.task][cfg.finetune_set].get("label_dict", None)
        self.partition_subsequences()

    def partition_subsequences(self):
        """Group the windows by recording, in time order, and cut each recording into subsequences.

        Sets `subseqs` (names "<recording>_<first position>") and `subseq_to_sample_idx`
        ({subsequence: [sample index, ...]}, always `seq_len` long).
        """
        seq_len = self.cfg.dataset_config["seq_len"]

        # {recording: [(sample index, sample file), ...]}; the window number follows the last underscore
        recordings = {}
        for sample_index, sample_file in enumerate(self.sample_files):
            recording = os.path.basename(sample_file).rsplit("_", 1)[0]
            recordings.setdefault(recording, []).append((sample_index, sample_file))

        # sort each recording's windows by window number
        for recording in recordings:
            recordings[recording].sort(key=lambda item: int(os.path.basename(item[1]).rsplit("_", 1)[1].split(".")[0]))
            recordings[recording] = [sample_index for sample_index, _ in recordings[recording]]

        # cut each recording into subsequences of seq_len windows
        self.subseqs = []
        self.subseq_to_sample_idx = {}
        for recording, sample_indices in recordings.items():
            for i in range(0, len(sample_indices), seq_len):
                subseq = f"{recording}_{i}"
                self.subseqs.append(subseq)

                # pad the last subsequence by repeating its final window
                members = sample_indices[i : i + seq_len]
                while len(members) < seq_len:
                    members.append(members[-1])

                self.subseq_to_sample_idx[subseq] = members

    def __len__(self):
        return len(self.subseqs)

    def __getitem__(self, sample_index):
        """Load one window by its index (the sampler yields the sample indices of whole subsequences)."""
        sample = torch.load(self.sample_files[sample_index])
        data = sample["data"]

        label = sample["label"]

        if isinstance(label, str):
            if self.label_dict is None or label not in self.label_dict:
                print(f"Label not in the dictionary: {label}")
            label = self.label_dict[label]
            label = torch.LongTensor([label]).long()

        label = label.float()
        label = label.unsqueeze(0).reshape(1)
        for location in data:
            for modality in data[location]:
                if data[location][modality].ndim == 2:
                    data[location][modality] = torch.from_numpy(data[location][modality]).unsqueeze(0).float()

        return Sample(data, label, sample_index)
