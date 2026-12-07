# Copyright (c) Facebook, Inc. and its affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""FOCAL pretraining framework.

FOCAL learns from two augmented views of the same batch. For each view, the backbone gives one
feature per modality, and FOCAL's own projection head turns it into an embedding. `FOCALLoss`
(focal_loss.py) splits each embedding into a modality-shared half and a modality-private half and
combines contrastive, orthogonality, and temporal-ranking terms.
"""

import torch.nn as nn

from vibrofm.models.mlp import MLP


class FOCAL(nn.Module):
    """Encodes two augmented views with any backbone: returns ({modality: emb}, {modality: emb}).

    The backbone gives each modality's feature (`BackboneOutput.modality_features`), and FOCAL passes it
    through that modality's projection head. The heads belong to FOCAL, not to the backbone, so FOCAL works
    with any backbone that returns `modality_features`. Only `framework.backbone` is saved as the
    pretrained checkpoint, so the heads are dropped after pretraining.
    """

    def __init__(self, cfg, backbone):
        super().__init__()
        self.modalities = cfg.dataset_config["modality_names"]
        self.backbone = backbone

        # one projection head per modality, from one modality's feature to FOCAL's embedding
        feature_dim = backbone.feature_dim // len(self.modalities)
        emb_dim = cfg.dataset_config["FOCAL"]["emb_dim"]
        self.projectors = nn.ModuleDict({
            modality: MLP(feature_dim, emb_dim, hidden_dims=[emb_dim], act=nn.ReLU)
            for modality in self.modalities
        })

    def forward(self, aug_view1, aug_view2, proj_head=True):
        # 1. Encode both augmented views with the same encoder
        out1, out2 = self.backbone(aug_view1), self.backbone(aug_view2)

        # 2. Pass each sensor's embedding through its projection head
        return self.embeddings(out1, proj_head), self.embeddings(out2, proj_head)

    def embeddings(self, out, proj_head=True):
        """What FOCAL trains on: {modality: [b, emb_dim]}, or the plain modality features when `proj_head=False`."""
        # 1. The embedding of each sensor: all that FOCAL reads from the encoder
        features = out.modality_features
        if not proj_head:
            return features

        # 2. Each sensor's embedding through that sensor's projection head
        return {modality: self.projectors[modality](features[modality])
                for modality in self.modalities}


def split_features(embeddings):
    """Split each modality's embedding into its shared half and its private half.

    embeddings: {modality: [b, dim]} or {modality: [subsequences, seq_len, dim]}.
    Returns {modality: {"shared": [..., dim // 2], "private": [..., dim // 2]}}.
    """
    halves = {}

    for modality in embeddings:
        x = embeddings[modality]
        if x.ndim == 2:
            split_dim = x.shape[1] // 2
            halves[modality] = {
                "shared": x[:, 0:split_dim],
                "private": x[:, split_dim:],
            }
        else:
            b, seq, dim = x.shape
            split_dim = dim // 2
            halves[modality] = {
                "shared": x[:, :, 0:split_dim],
                "private": x[:, :, split_dim : 2 * split_dim],
            }

    return halves


def pretrain_loss(cfg, framework, augmenter, loss_fn, time_inputs):
    """Pretraining loss for one batch of raw time-domain inputs, for any registered objective.

    Two independent random augmentations (each followed by FFT) give two views; the framework encodes
    both and `loss_fn` compares them. For FOCAL the rows come in subsequences of `seq_len` windows,
    as the sequence sampler draws them.
    """
    aug_view1 = augmenter.forward("random", time_inputs)
    aug_view2 = augmenter.forward("random", time_inputs)
    embeddings1, embeddings2 = framework(aug_view1, aug_view2, proj_head=True)
    return loss_fn(embeddings1, embeddings2)
