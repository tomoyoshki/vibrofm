import torch
import torch.nn as nn

from random import random

from tsai.data.transforms import TSTimeWarp
from tsai.data.core import TSTensor


class TimeWarpAugmenter(nn.Module):
    """Stretch and squeeze time with a smooth random curve (tsai's TSTimeWarp; YAML `magnitude`, `order` = number of knots).

    `forward(inputs, labels)` takes {location: {modality: [b, c, segments, samples]}} (time domain) and
    returns (augmented inputs, changed, labels). Each modality is changed with probability `prob`
    (YAML `time_warp.prob`); `changed` is [b, num_modalities], 1 where that modality was changed.
    The labels pass through unchanged.
    """

    def __init__(self, cfg) -> None:
        super().__init__()
        self.cfg = cfg
        self.config = cfg.dataset_config["time_warp"]
        self.prob = self.config["prob"]
        self.modalities = cfg.dataset_config["modality_names"]
        self.locations = cfg.dataset_config["location_names"]
        self.warp_func = TSTimeWarp(magnitude=self.config["magnitude"], order=self.config["order"])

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
                    b, c, i, s = x.shape
                    warped = self.warp_func(TSTensor(torch.reshape(x.clone(), (b, c, i * s))), split_idx=0)
                    augmented[location][modality] = warped.reshape(b, c, i, s).data
                    changed.append(1)
                else:
                    augmented[location][modality] = x
                    changed.append(0)

        changed = torch.Tensor(changed).to(self.cfg.device)
        changed = changed.unsqueeze(0).tile([batch_size, 1]).float()

        return augmented, changed, labels
