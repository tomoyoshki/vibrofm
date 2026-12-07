import torch
import torch.nn as nn

from vibrofm.utils.tensor_utils import extract_non_diagonal_matrix
from vibrofm.objectives.focal import split_features

class FOCALLoss(nn.Module):
    """The FOCAL pretraining loss.

    `loss_fn(embeddings1, embeddings2)` takes the per-modality embeddings of two augmented views
    ({modality: [b, dim]}, rows ordered as subsequences of `seq_len` windows by the sequence sampler)
    and returns the weighted sum of four terms (weights from the `FOCAL` YAML section):

    - shared contrastive loss: the shared halves of different modalities of one window agree;
    - private contrastive loss: the private half of each modality agrees across the two views;
    - orthogonality loss: shared and private halves (and private halves of different modalities) stay orthogonal;
    - temporal ranking loss: windows of one subsequence stay closer than windows of different subsequences.

    Args:
        cfg: the config from `load_config`; reads `dataset_config["FOCAL"]` (temperature per backbone, margins, weights).
    """

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.config = cfg.dataset_config["FOCAL"]
        self.modalities = cfg.dataset_config["modality_names"]
        self.cross_entropy = nn.CrossEntropyLoss(reduction="mean")
        self.cosine_similarity = nn.CosineSimilarity(dim=-1)
        self.cosine_embedding_loss = nn.CosineEmbeddingLoss(reduction="mean")
        self.margin_ranking_loss = nn.MarginRankingLoss(margin=self.config["inter_rank_margin"], reduction="mean")

        # the temperature, per backbone or one for all
        if isinstance(self.config["temperature"], dict):
            self.temperature = self.config["temperature"][cfg.model]
        else:
            self.temperature = self.config["temperature"]

    def mask_correlated_samples(self, seq_len, num_subseqs):
        """[seq_len, 2N, 2N] mask, N = num_subseqs: False on the diagonal and at the positive pairs, True elsewhere."""
        n = 2 * num_subseqs
        diag_mat = torch.eye(num_subseqs).to(self.cfg.device)
        mask = torch.ones((n, n)).to(self.cfg.device)

        mask = mask.fill_diagonal_(0)
        mask[0:num_subseqs, num_subseqs : 2 * num_subseqs] -= diag_mat
        mask[num_subseqs : 2 * num_subseqs, 0:num_subseqs] -= diag_mat

        mask = mask.unsqueeze(0).repeat(seq_len, 1, 1).bool()

        return mask

    def forward_contrastive_loss(self, embeddings1, embeddings2):
        """Contrastive (InfoNCE) loss between two sets of embeddings, [subsequences, seq_len, dim] each.

        At each position of the subsequences, row k of `embeddings1` and row k of `embeddings2` are the
        positive pair; the other subsequences at that position are the negatives.
        """
        num_subseqs, seq_len, dim = embeddings1.shape

        # [seq_len, subsequences, dim]: compare across subsequences, one position at a time
        a = embeddings1.transpose(0, 1)
        b = embeddings2.transpose(0, 1)
        n = 2 * num_subseqs

        # cosine similarity of every pair, divided by the temperature
        z = torch.cat((a, b), dim=1)
        sim = self.cosine_similarity(z.unsqueeze(2), z.unsqueeze(1)) / self.temperature
        sim_i_j = torch.diagonal(sim, num_subseqs, dim1=-2, dim2=-1)
        sim_j_i = torch.diagonal(sim, -num_subseqs, dim1=-2, dim2=-1)

        # the positive pair in column 0, the negatives after it
        positive_samples = torch.cat((sim_i_j, sim_j_i), dim=1).reshape(seq_len, n, 1)
        negative_samples = sim[self.mask_correlated_samples(seq_len, num_subseqs)].reshape(seq_len, n, -1)

        labels = torch.zeros(seq_len * n).to(positive_samples.device).long()
        logits = torch.cat((positive_samples, negative_samples), dim=2).reshape(seq_len * n, -1)
        return self.cross_entropy(logits, labels)

    def forward_orthogonality_loss(self, embeddings1, embeddings2):
        """Push `embeddings1` and `embeddings2` towards orthogonality, row by row. Inputs: [subsequences, seq_len, dim]."""
        # [subsequences, seq_len, dim] --> [subsequences * seq_len, dim]
        flat1 = embeddings1.reshape(-1, embeddings1.shape[-1])
        flat2 = embeddings2.reshape(-1, embeddings2.shape[-1])

        # target -1 asks the cosine embedding loss for a cosine of 0 or less
        return self.cosine_embedding_loss(flat1, flat2, target=-torch.ones(flat1.shape[0]).to(embeddings1.device))

    def forward_temporal_inter_ranking_loss(self, embeddings):
        """Windows of one subsequence should be closer to each other than to windows of other subsequences.

        embeddings: [subsequences, seq_len, dim]
        """
        num_subseqs, seq_len, dim = embeddings.shape
        flat = embeddings.reshape(num_subseqs * seq_len, dim)

        # Euclidean distance between every pair of windows, [subsequences, subsequences, seq_len, seq_len]
        distance = torch.cdist(flat, flat, p=2)
        distance = distance.reshape(num_subseqs, seq_len, num_subseqs, seq_len)
        distance = distance.permute(0, 2, 1, 3)

        # mean distance between two subsequences (a window's distance to itself left out), [subsequences, subsequences]
        mask = torch.ones(num_subseqs * seq_len, num_subseqs * seq_len).to(self.cfg.device).fill_diagonal_(0)
        mask = mask.reshape(num_subseqs, seq_len, num_subseqs, seq_len).permute(0, 2, 1, 3)
        distance = (distance * mask).sum(dim=[2, 3]) / mask.sum(dim=[2, 3])

        # the distance within a subsequence should be lower than between subsequences
        avg_intra_seq_dist = torch.diagonal(distance, 0, dim1=0, dim2=1).repeat_interleave(num_subseqs - 1)
        avg_inter_seq_dist = extract_non_diagonal_matrix(distance).flatten()

        # target -1: the first input should be the smaller one
        return self.margin_ranking_loss(
            avg_intra_seq_dist,
            avg_inter_seq_dist,
            -torch.ones_like(avg_intra_seq_dist).to(self.cfg.device),
        )

    def forward(self, embeddings1, embeddings2):
        """
        loss = shared contrastive loss + private contrastive loss + orthogonality loss + temporal ranking loss
        Procedure:
            (1) Reshape the embeddings into subsequences and split them into shared and private halves.
            (2) Shared contrastive loss between the modalities, in each view.
            (3) Private contrastive loss between the two views, in each modality.
            (4) Temporal ranking loss of each modality, in each view.
            (5) Orthogonality loss between shared and private halves, and between the modalities' private halves.
        """
        seq_len = self.cfg.dataset_config["seq_len"]

        # Step 1: {modality: [b, dim]} --> {modality: [subsequences, seq_len, dim]}, then the two halves
        sequences1, sequences2 = {}, {}
        for modality in self.modalities:
            sequences1[modality] = embeddings1[modality].reshape(-1, seq_len, embeddings1[modality].shape[-1])
            sequences2[modality] = embeddings2[modality].reshape(-1, seq_len, embeddings2[modality].shape[-1])

        halves1 = split_features(sequences1)
        halves2 = split_features(sequences2)

        # Step 2: shared space contrastive loss
        shared_contrastive_loss = 0
        for halves in [halves1, halves2]:
            for i, modality1 in enumerate(self.modalities):
                for modality2 in self.modalities[i + 1 :]:
                    shared_contrastive_loss += self.forward_contrastive_loss(
                        halves[modality1]["shared"],
                        halves[modality2]["shared"],
                    )

        # Step 3: private space contrastive loss
        private_contrastive_loss = 0
        for modality in self.modalities:
            private_contrastive_loss += self.forward_contrastive_loss(
                halves1[modality]["private"],
                halves2[modality]["private"],
            )

        # Step 4: temporal ranking loss
        temporal_consistency_loss = 0
        for sequences in [sequences1, sequences2]:
            for modality in self.modalities:
                temporal_consistency_loss += self.forward_temporal_inter_ranking_loss(sequences[modality])

        # Step 5: orthogonality loss
        orthogonality_loss = 0
        for halves in [halves1, halves2]:
            for i, modality in enumerate(self.modalities):
                # shared vs private
                orthogonality_loss += self.forward_orthogonality_loss(
                    halves[modality]["shared"],
                    halves[modality]["private"],
                )

                # private vs the other modalities' private
                for modality2 in self.modalities[i + 1 :]:
                    orthogonality_loss += self.forward_orthogonality_loss(
                        halves[modality]["private"],
                        halves[modality2]["private"],
                    )

        loss = (
            shared_contrastive_loss * self.config["shared_contrastive_loss_weight"]
            + private_contrastive_loss * self.config["private_contrastive_loss_weight"]
            + orthogonality_loss * self.config["orthogonal_loss_weight"]
            + temporal_consistency_loss * self.config["rank_loss_weight"]
        )
        return loss
