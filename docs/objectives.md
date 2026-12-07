# Objectives

VibroFM learns its backbone with **FOCAL**, then fits a classifier on top with a standard supervised loss. The examples use MOD (Moving Object Detection).

FOCAL is a self-supervised learning method we developed for multimodal time-series sensor signals (*FOCAL: Contrastive Learning for Multimodal Time-Series Sensing Signals in Factorized Orthogonal Latent Space*, NeurIPS 2023). We found that these signals carry two kinds of information: some is **shared** across modalities, and some is **specific** to one modality. FOCAL's objective is built on this: it splits each modality's embedding into a **shared** half and a **private** half:

- **Cross-modal agreement:** the shared halves of different modalities are pulled together.
- **Augmentation invariance:** each modality's private half is made invariant to augmentation.
- **Orthogonality:** shared and private halves are pushed apart.
- **Temporal ranking:** windows recorded close together in time (a subsequence of consecutive windows) must stay closer in embedding space than to the other windows of the batch.

Code: [`vibrofm/objectives/focal.py`](../vibrofm/objectives/focal.py) (the `FOCAL` wrapper, `split_features`, `pretrain_loss`) and [`vibrofm/objectives/focal_loss.py`](../vibrofm/objectives/focal_loss.py) (`FOCALLoss`).

```python
from vibrofm import load_config, build_backbone, build_framework, build_loss
cfg = load_config("MOD", stage="pretrain")
framework = build_framework(cfg, build_backbone(cfg))   # FOCAL(cfg, backbone)
loss_fn = build_loss(cfg)                               # FOCALLoss(cfg)
```

## FOCAL pretraining

### One step

`pretrain_loss(cfg, framework, augmenter, loss_fn, time_inputs)`:

1. Draws **two independent random views** of the same batch. Each call to `Augmenter.forward("random", …)` picks one augmenter from the pool (see [data.md](data.md#three-modes)).
2. Runs the shared backbone on both views and passes each modality's 256-dimensional feature (`BackboneOutput.modality_features`) through FOCAL's own projection head, `framework.projectors[modality]`: `Linear(256, 256) → ReLU → Linear(256, 256)`. The heads belong to FOCAL, not to the backbone, so FOCAL pretrains any backbone that returns `modality_features` (see [models.md](models.md#heads-and-the-output-object)). Only the backbone is saved.
3. Calls `loss_fn(embeddings1, embeddings2)`, the `FOCALLoss`.

Inside the loss, each modality's features are reshaped to `[B, seq_len=4, 256]`, where `B` is the number of subsequences in the batch (batch size / 4). This relies on the [sequence sampler](data.md#multimodalsequencedataset--batchseqsampler-focal-pretraining) putting 4 consecutive windows of one recording next to each other. `split_features` then cuts every embedding in half: **shared = dims 0–127, private = dims 128–255**.

### The contrastive building block

`forward_contrastive_loss(a, b)` is an NT-Xent loss (normalized temperature-scaled cross-entropy, the loss of the contrastive method SimCLR). It is computed **separately for each of the 4 temporal positions** t in a subsequence:

- Candidates: the 2B embeddings `{a[i, t], b[i, t]}` for i = 1..B.
- The positive for `a[i, t]` is `b[i, t]`, and the positive for `b[i, t]` is `a[i, t]`.
- The negatives are the other 2B − 2 embeddings **at the same position t**, which come from other subsequences.
- Similarity is cosine divided by temperature τ (`FOCAL.temperature.SwinTransformer = 0.07`), followed by cross-entropy over [positive, negatives].

Windows from the same subsequence are *never* used as negatives for each other.

### The four terms

Notation: modalities m ∈ {seismic, audio}, views v ∈ {1, 2}. Superscripts *sh* and *pr* mark the shared and private halves.

| Term | Pairs compared | Count (2 modalities) | What it encourages |
|---|---|---|---|
| **Shared contrastive** | `NT-Xent(z^sh_seismic,v, z^sh_audio,v)` for each view v | 2 | The two modalities of the *same* sample agree in the shared space (cross-modal alignment) |
| **Private contrastive** | `NT-Xent(z^pr_m,1, z^pr_m,2)` for each modality m | 2 | Each modality's private space is invariant to augmentation (two views of the same sample match) |
| **Orthogonality** | `CosineEmbeddingLoss(z^sh_m, z^pr_m)` for each m and v, plus `(z^pr_seismic, z^pr_audio)` for each v; target −1, margin 0, i.e. `mean(max(0, cos))` | 6 | Shared and private halves carry different information, and so do the private spaces of different modalities |
| **Temporal (inter-sequence ranking)** | On the full 256-dimensional embedding of each modality and view: the mean Euclidean distance between windows of the **same** subsequence (excluding self-pairs) must be smaller than the mean distance to every **other** subsequence by `inter_rank_margin`. `MarginRankingLoss` with y = −1: `max(0, d_intra − d_inter + 1)` | 4 | Windows close in time stay close in embedding space |

```
loss = 1 · shared + 1 · private + 3 · orthogonality + 5 · temporal
       (shared_contrastive_loss_weight, private_contrastive_loss_weight,
        orthogonal_loss_weight, rank_loss_weight)
```

### FOCAL config (`FOCAL:` in the YAML)

| Key | Default | Meaning |
|---|---|---|
| `emb_dim` | 256 | projector output (split 128 shared / 128 private) |
| `temperature.SwinTransformer` | 0.07 | NT-Xent temperature |
| `shared_contrastive_loss_weight`, `private_contrastive_loss_weight` | 1, 1 | term weights |
| `orthogonal_loss_weight`, `rank_loss_weight` | 3, 5 | term weights |
| `inter_rank_margin` | 1 | ranking margin |
| `random_augmenters` | see [data.md](data.md#5-augmenter-reference) | pool for the two views |
| `pretrain_optimizer`, `pretrain_lr_scheduler` | AdamW 1e-3, cosine, 6000 epochs | used by the engine |
| `finetune_optimizer`, `finetune_lr_scheduler` | Adam 1e-3, cosine, 200 epochs | used by the engine |

## Monitoring pretraining: the KNN probe

The FOCAL loss alone doesn't show whether the embeddings are useful, so pretraining periodically runs a **KNN probe**, a k-nearest-neighbours classifier on the embeddings:

1. Embed every window of the pretraining **train** loader with the backbone (`BackboneOutput.features`, no projector). Each window gives the seismic and audio features concatenated, `[512]`.
2. Fit a scikit-learn `KNeighborsClassifier` (default k = 5) on those embeddings and their labels, for the task's 7 classes only. The pretraining pool has 11 label values (0–10; see [data.md](data.md#datasets-referenced-by-datamodyaml)), but the validation and test windows hold only the 7 classes, so `knn_label_map` keeps labels 0–6 (the same indices in both) and leaves the bicycle, forester, pickup and scooter windows out of the probe. The confusion matrix is 7 × 7, in class order.
3. Embed the validation and test windows, predict with the KNN, and report accuracy, macro-F1 (the F1 score averaged over classes) and the confusion matrix. Along with this, the FOCAL loss is computed on the validation and test windows with fresh random views.

The *best* pretraining checkpoint is chosen by the **lowest validation FOCAL loss**, not by KNN accuracy. See [engine.md](engine.md).

## Downstream losses (finetune / supervised / test)

The engine reads `BackboneOutput.logits`, `[b, num_class]`.

The loss is `nn.CrossEntropyLoss` on the raw logits (it applies log-softmax itself), and the prediction is the class with the largest logit.

The one-hot labels from the dataset parsers are turned into class indices with `argmax`.

---

**Next:** [Engine](engine.md) · [Models](models.md) · [Data](data.md) · [Framework overview](framework.md)
