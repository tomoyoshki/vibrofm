"""`Sample`: what the datasets return, for one window or (after the DataLoader) a whole batch.

    sample = loader.dataset[0]         # one window
    batch = next(iter(loader))         # also a Sample; every tensor gains a leading batch dimension
    batch                              # in a notebook (or print(batch)) shows a shape table:
    # Sample
    #   shake/audio    [8, 1, 10, 1600]  float32  cpu
    #   shake/seismic  [8, 1, 10, 20]    float32  cpu
    #   label          [8, 7]            float32  cpu
    #   extra          [8]               int64    cpu
    batch.data["shake"]["seismic"]     # [b, 1, segments, samples per segment]
    batch.locations, batch.modalities  # ['shake'], ['audio', 'seismic']
    x, y, extra = batch                # still unpacks like a plain 3-tuple

`describe(x)` prints the same table for any nested dict of tensors, e.g. the Augmenter's
frequency-domain output or the per-modality embeddings.

`Sample` is a NamedTuple so that PyTorch's default collate function batches it into another
`Sample`, and code that unpacks `(data, label, extra)` keeps working unchanged.
"""

from typing import Any, NamedTuple

import numpy as np
import torch


class Sample(NamedTuple):
    """One multi-modal window, or a batch of them.

    Fields:
        data:  {location: {modality: tensor}} in the time domain.
               One window: [1, segments, samples per segment]; a batch: [b, 1, segments, samples per segment].
        label: the label in the dataset's format: a one-hot class vector, a class index, or a distance
               (see the parsers in `datasets.py`).
        extra: depends on the dataset: -1 (MOD), the distance to the window's vehicle in metres
               (ict2024, field2026), or, during pretraining, the sample's line number in the index file
               (`MultiModalSequenceDataset`).
    """

    data: dict
    label: Any
    extra: Any

    @property
    def locations(self):
        """Location names, e.g. ['shake']."""
        return list(self.data)

    @property
    def modalities(self):
        """Modality names across all locations, e.g. ['audio', 'seismic']."""
        names = []
        for modalities in self.data.values():
            names += [modality for modality in modalities if modality not in names]
        return names

    def __repr__(self):
        return format_table(self)


def describe(x):
    """Print the shape, dtype and device of every tensor in `x`.

    `x` can be a `Sample` (one window or a batch) or any nested dict of tensors, such as the
    Augmenter's output {location: {modality: tensor}} or embeddings {modality: tensor}.
    """
    print(format_table(x))


def format_table(x):
    """The table `describe` prints, as a string."""
    if isinstance(x, Sample):
        title = "Sample"
        rows = list(_flatten("", x.data)) + [("label", x.label), ("extra", x.extra)]
    else:
        title = type(x).__name__
        rows = list(_flatten("", x))

    cells = [(name, *_summarize(value)) for name, value in rows]
    if not cells:
        return f"{title} (empty)"
    widths = [max(len(c[i]) for c in cells) for i in range(4)]
    lines = ["  " + "  ".join(c[i].ljust(widths[i]) for i in range(4)).rstrip() for c in cells]
    return "\n".join([title] + lines)


def _flatten(prefix, value):
    """Yield ("location/modality", leaf) pairs from a nested dict."""
    if isinstance(value, dict):
        for key, child in value.items():
            yield from _flatten(f"{prefix}/{key}" if prefix else str(key), child)
    else:
        yield prefix, value


def _summarize(value):
    """(shape, dtype, device) strings for a tensor or array; (value, type, "") for anything else."""
    if isinstance(value, torch.Tensor):
        return str(list(value.shape)), str(value.dtype).replace("torch.", ""), str(value.device)
    if isinstance(value, np.ndarray):
        return str(list(value.shape)), str(value.dtype), "numpy"
    text = repr(value)
    return (text if len(text) <= 40 else text[:37] + "..."), type(value).__name__, ""
