import torch
import torch.nn as nn

from random import random


class ScalingAugmenter(nn.Module):
    """Multiply the signal by one random factor drawn from N(1, std) (YAML `scaling.std`).

    `forward(inputs, labels)` takes {location: {modality: [b, c, segments, samples]}} (time domain) and
    returns (augmented inputs, changed, labels). Each modality is changed with probability `prob`
    (YAML `scaling.prob`); `changed` is [b, num_modalities], 1 where that modality was changed.
    The labels pass through unchanged.
    """

    def __init__(self, cfg) -> None:
        super().__init__()
        self.cfg = cfg
        self.config = cfg.dataset_config["scaling"]
        self.prob = self.config["prob"]
        self.modalities = cfg.dataset_config["modality_names"]
        self.locations = cfg.dataset_config["location_names"]

    def forward(self, inputs, labels=None):
        augmented, changed = {}, []
        batch_size = None

        for location in self.locations:
            augmented[location] = {}
            for modality in self.modalities:
                x = inputs[location][modality]
                if batch_size is None:
                    batch_size = x.shape[0]

                if random() < self.prob:
                    factor = torch.normal(1.0, self.config["std"], size=(1,)).to(self.cfg.device)
                    augmented[location][modality] = x * factor
                    changed.append(1)
                else:
                    augmented[location][modality] = x
                    changed.append(0)

        changed = torch.Tensor(changed).to(self.cfg.device)
        changed = changed.unsqueeze(0).tile([batch_size, 1]).float()

        return augmented, changed, labels
