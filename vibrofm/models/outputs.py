"""`BackboneOutput`: everything one backbone forward pass computes.

Like the output objects of Hugging Face models, a backbone returns all of its outputs in one object
and each consumer reads the part it needs:

    out = backbone(freq_inputs)
    out.logits          # finetuning, supervised training, evaluation
    out.features        # KNN probe, embedding plots, SimCLR
    out.modality_features  # per-modality encoder features; FOCAL pretraining

A new backbone only has to fill these fields to work with every objective and trainer. Pretraining
objectives keep their own projection heads, so a backbone needs none.
"""

from dataclasses import dataclass
from typing import Dict

import torch


@dataclass
class BackboneOutput:
    """Outputs of one backbone forward pass.

    Fields:
        modality_features: {modality: [b, c]}, the encoder feature of each modality.
        features: [b, num_modalities * c], `modality_features` concatenated in `modality_names` order;
            the input of the class head.
        logits: [b, num_class], the class head applied to `features` (no softmax/sigmoid).
    """

    modality_features: Dict[str, torch.Tensor]
    features: torch.Tensor
    logits: torch.Tensor
