import torch.nn as nn


class NoAugmenter(nn.Module):
    """Leaves the inputs unchanged (the YAML name "no"). Returns (inputs, None, labels), like the other augmenters."""

    def __init__(self, cfg) -> None:
        super().__init__()
        self.cfg = cfg

    def forward(self, inputs, labels=None):
        return inputs, None, labels
