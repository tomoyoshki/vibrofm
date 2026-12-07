import torch
import torch.nn as nn

from random import random


class PhaseShiftAugmenter(nn.Module):
    """Rotate the phase of every frequency bin by one random angle in [-pi, pi); the magnitudes stay.

    `forward(inputs, labels)` takes {location: {modality: [b, 2, segments, bins]}} (frequency domain,
    real and imaginary parts as channels) and returns (augmented inputs, changed, labels). Each modality
    is changed with probability `prob` (YAML `phase_shift.prob`); `changed` is [b, num_modalities],
    1 where that modality was changed. The labels pass through unchanged.
    """

    def __init__(self, cfg) -> None:
        super().__init__()
        self.cfg = cfg
        self.config = cfg.dataset_config["phase_shift"]
        self.prob = self.config["prob"]
        self.modalities = cfg.dataset_config["modality_names"]
        self.locations = cfg.dataset_config["location_names"]

    def forward(self, inputs, labels):
        augmented, changed = {}, []
        batch_size = None

        for location in self.locations:
            augmented[location] = {}
            for modality in self.modalities:
                if batch_size is None:
                    batch_size = inputs[location][modality].shape[0]

                if random() < self.prob:
                    x = inputs[location][modality].clone()

                    # real and imaginary channels --> complex numbers
                    b, c, i, s = x.shape
                    x = x.reshape([b, c // 2, 2, i, s])
                    x = x.permute([0, 1, 3, 4, 2]).contiguous()
                    x = torch.view_as_complex(x)

                    # rotate every bin by the same random angle
                    angle = (random() - 0.5) * 2 * torch.pi
                    new_angles = x.angle() + angle
                    real = x.abs() * torch.cos(new_angles)
                    imag = x.abs() * torch.sin(new_angles)
                    x = torch.stack([real, imag], dim=-1)

                    # complex numbers --> real and imaginary channels
                    x = x.permute([0, 1, 4, 2, 3])
                    b, c1, c2, i, s = x.shape
                    augmented[location][modality] = x.reshape([b, c1 * c2, i, s])
                    changed.append(1)
                else:
                    augmented[location][modality] = inputs[location][modality]
                    changed.append(0)

        changed = torch.Tensor(changed).to(self.cfg.device)
        changed = changed.unsqueeze(0).tile([batch_size, 1]).float()

        return augmented, changed, labels
