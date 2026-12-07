import logging
import torch
import numpy as np

from vibrofm.data.augmenters.NoAugmenter import NoAugmenter
from vibrofm.data.augmenters.PermutationAugmenter import PermutationAugmenter
from vibrofm.data.augmenters.ScalingAugmenter import ScalingAugmenter
from vibrofm.data.augmenters.NegationAugmenter import NegationAugmenter
from vibrofm.data.augmenters.HorizontalFlipAugmenter import HorizontalFlipAugmenter
from vibrofm.data.augmenters.TimeWarpAugmenter import TimeWarpAugmenter
from vibrofm.data.augmenters.MagWarpAugmenter import MagWarpAugmenter

from vibrofm.data.augmenters.PhaseShiftAugmenter import PhaseShiftAugmenter


class Augmenter:
    """Turns a batch of raw time-domain windows into model inputs, on the GPU.

    `forward(option, time_inputs, labels=None)` does: move to the device -> time-domain augmentation -> FFT
    -> frequency-domain augmentation. `option` selects which augmentations run:
      - "random": one augmenter drawn at random from the FOCAL pool (pretraining; call twice for two views)
      - "fixed":  every augmenter in `<model>.fixed_augmenters`, in order (supervised training)
      - "no":     FFT only (finetuning, evaluation)

    Input:  time_inputs, {location: {modality: [b, 1, segments, samples per segment]}}
    Output: freq_inputs, {location: {modality: [b, 2, segments, samples per segment]}} (real and imaginary
            parts of the FFT); `(freq_inputs, labels)` when `labels` are given.

    The tensors in `time_inputs` are replaced in place by float tensors on the device.
    """

    def __init__(self, cfg) -> None:
        self.cfg = cfg
        self.modalities = cfg.dataset_config["modality_names"]
        self.locations = cfg.dataset_config["location_names"]

        self.load_augmenters(cfg)
        self.to(cfg.device)

    def forward(self, option, time_inputs, labels=None):
        """Augment and FFT one batch (see the class docstring)."""
        for location in time_inputs:
            for modality in time_inputs[location]:
                x = time_inputs[location][modality]
                if x.dim() < 4:
                    time_inputs[location][modality] = x.reshape(x.shape[0], 1, self.cfg.dataset_config["num_segments"], -1)

        time_inputs, labels = self.move_to_target_device(time_inputs, labels)

        if option == "fixed":
            freq_inputs = self.forward_fixed(time_inputs)
        elif option == "random":
            freq_inputs = self.forward_random(time_inputs)
        elif option == "no":
            freq_inputs = self.fft_preprocess(time_inputs)
        else:
            raise ValueError(f"Invalid augmentation option: {option}")

        return freq_inputs if labels is None else (freq_inputs, labels)

    def forward_fixed(self, time_inputs):
        """Every augmenter of the fixed lists, in order: time-domain ones, FFT, frequency-domain ones."""
        for augmenter in self.time_augmenters:
            time_inputs, _, _ = augmenter(time_inputs, None)

        freq_inputs = self.fft_preprocess(time_inputs)

        for augmenter in self.freq_augmenters:
            freq_inputs, _, _ = augmenter(freq_inputs, None)

        return freq_inputs

    def forward_random(self, time_inputs):
        """One augmenter drawn at random from both pools, applied before or after the FFT depending on its domain."""
        index = np.random.randint(len(self.aug_names))
        name, augmenter = self.aug_names[index], self.augmenters[index]

        if name in self.time_augmenter_pool:
            time_inputs, _, _ = augmenter(time_inputs, None)

        freq_inputs = self.fft_preprocess(time_inputs)

        if name in self.freq_augmenter_pool:
            freq_inputs, _, _ = augmenter(freq_inputs, None)

        return freq_inputs

    def move_to_target_device(self, time_inputs, labels):
        """Move the inputs (as float tensors) and the labels to the configured device."""
        device = self.cfg.device

        for location in time_inputs:
            for modality in time_inputs[location]:
                time_inputs[location][modality] = time_inputs[location][modality].float().to(device)

        if labels is not None:
            labels = labels.to(device)

        return time_inputs, labels

    def fft_preprocess(self, time_inputs):
        """FFT of every segment: [b, 1, segments, samples] -> [b, 2, segments, samples] (real, imaginary)."""
        freq_inputs = dict()

        for location in time_inputs:
            freq_inputs[location] = dict()
            for modality in time_inputs[location]:
                x = time_inputs[location][modality]
                if x.dim() < 4:
                    x = time_inputs[location][modality] = x.reshape(x.shape[0], 1, self.cfg.dataset_config["num_segments"], -1)
                spectrum = torch.view_as_real(torch.fft.fft(x, dim=-1))  # [b, c, segments, bins, 2]
                spectrum = spectrum.permute(0, 1, 4, 2, 3)  # [b, c, 2, segments, bins]
                b, c, parts, i, s = spectrum.shape
                freq_inputs[location][modality] = spectrum.reshape(b, c * parts, i, s)

        return freq_inputs

    def to(self, device):
        """Move the time-domain augmenters to the device."""
        for augmenter in self.time_augmenters:
            augmenter.to(device)

    def load_augmenters(self, cfg):
        """Load the time- and frequency-domain augmenters, and the combined pool `forward_random` draws from."""
        self.load_time_augmenters(cfg)
        self.load_freq_augmenters(cfg)

        self.aug_names = self.time_aug_names + self.freq_aug_names
        self.augmenters = self.time_augmenters + self.freq_augmenters

    def load_time_augmenters(self, cfg):
        """Time-domain augmenters: the FOCAL random pool when pretraining, else `<model>.fixed_augmenters`."""
        self.time_augmenter_pool = {
            "no": NoAugmenter,
            "permutation": PermutationAugmenter,
            "scaling": ScalingAugmenter,
            "negation": NegationAugmenter,
            "horizontal_flip": HorizontalFlipAugmenter,
            "time_warp": TimeWarpAugmenter,
            "mag_warp": MagWarpAugmenter,
        }

        if cfg.train_mode != "supervised" and cfg.stage == "pretrain":
            self.time_aug_names = cfg.dataset_config[cfg.learn_framework]["random_augmenters"]["time_augmenters"]
        else:
            # supervised training and finetuning
            self.time_aug_names = cfg.dataset_config[cfg.model]["fixed_augmenters"]["time_augmenters"]

        self.time_augmenters = []
        for name in self.time_aug_names:
            if name not in self.time_augmenter_pool:
                raise ValueError(f"Invalid augmenter provided: {name}")
            self.time_augmenters.append(self.time_augmenter_pool[name](cfg))
            logging.info(f"=\t[Loaded time augmenter]: {name}")

    def load_freq_augmenters(self, cfg):
        """Frequency-domain augmenters, chosen like the time-domain ones."""
        self.freq_augmenter_pool = {
            "no": NoAugmenter,
            "phase_shift": PhaseShiftAugmenter,
        }

        if cfg.train_mode != "supervised" and cfg.stage == "pretrain":
            self.freq_aug_names = cfg.dataset_config[cfg.learn_framework]["random_augmenters"]["freq_augmenters"]
        else:
            # supervised training and finetuning
            self.freq_aug_names = cfg.dataset_config[cfg.model]["fixed_augmenters"]["freq_augmenters"]

        self.freq_augmenters = []
        for name in self.freq_aug_names:
            if name not in self.freq_augmenter_pool:
                raise ValueError(f"Invalid augmenter provided: {name}")
            self.freq_augmenters.append(self.freq_augmenter_pool[name](cfg))
            logging.info(f"=\t[Loaded frequency augmenter]: {name}")
