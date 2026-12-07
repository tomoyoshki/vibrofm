# Add a self-supervised objective

A pretraining objective has two parts, both registered under one name (`cfg.learn_framework`):

- a **framework** module that wraps the backbone and turns two augmented views into embeddings, and
- a **loss** module that compares them.

This page adds SimCLR (a simple framework for contrastive learning), the objective of [notebook 4](../../notebooks/04_make_it_your_own.ipynb), to the package: one shared projection head, and a contrastive loss where the two views of a window are positives and all other windows are negatives. The example below was trained end to end (pretraining → finetuning) for one epoch on MOD (Moving Object Detection), with both the Swin (shifted-window) Transformer backbone and the [`SimpleCNN`](new_backbone.md) backbone.

## How pretraining calls an objective

`PretrainTrainer` runs `pretrain_loss` on every batch. That function is *not* specific to FOCAL. It augments `batch.data` twice with `Augmenter('random')` to get two views, calls `framework(aug_view1, aug_view2, proj_head)` to get `(z1, z2)`, and returns `loss_fn(z1, z2)`.

So an objective fits *as long as* it has these signatures:

| Module | Signature | Returns |
|---|---|---|
| framework | `__init__(self, cfg, backbone)`, with the backbone stored as `self.backbone` | |
| | `forward(self, aug_view1, aug_view2, proj_head)` | embeddings of both views (any structure your loss understands) |
| loss | `__init__(self, cfg)` | |
| | `forward(self, z1, z2)` | a scalar loss |

Inside `forward`, call `self.backbone(aug_view1)` (and the same for the second view) and read the field of the [`BackboneOutput`](../models.md#heads-and-the-output-object) you need. SimCLR uses `features`, all modalities concatenated. FOCAL uses `modality_features`, one per modality.

## 1. Write the framework and the loss

Put both classes in `vibrofm/objectives/simclr.py`. The framework encodes each view with the backbone and passes its `features` through a projection head:

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

from vibrofm.models import MLP


class SimCLR(nn.Module):
    """Encodes two augmented views with one shared projection head."""

    def __init__(self, cfg, backbone):
        super().__init__()
        self.backbone = backbone  # saved as the pretraining checkpoint
        emb_dim = cfg.dataset_config["SimCLR"]["emb_dim"]
        self.projector = MLP(backbone.feature_dim, emb_dim,
                             hidden_dims=[emb_dim], act=nn.ReLU)

    def forward(self, aug_view1, aug_view2, proj_head=True):
        # `pretrain_loss` passes proj_head; SimCLR always uses its projector
        z1 = self.projector(self.backbone(aug_view1).features)
        z2 = self.projector(self.backbone(aug_view2).features)
        return z1, z2
```

The loss is NT-Xent (normalized temperature-scaled cross-entropy). The two views of a window are positives, and every other view in the batch is a negative:

```python
class SimCLRLoss(nn.Module):
    """NT-Xent loss over the 2b views of a batch."""

    def __init__(self, cfg):
        super().__init__()
        self.temperature = cfg.dataset_config["SimCLR"]["temperature"]

    def forward(self, z1, z2):
        b = z1.shape[0]
        z = F.normalize(torch.cat([z1, z2]), dim=1)  # [2b, emb_dim]
        similarity = z @ z.T / self.temperature  # [2b, 2b]
        similarity.fill_diagonal_(float("-inf"))  # not its own positive
        # view i's positive is the other view of the same window
        targets = torch.cat([torch.arange(b, 2 * b), torch.arange(0, b)])
        return F.cross_entropy(similarity, targets.to(z.device))
```

The projection head lives **in the framework**, *not* in the backbone, as FOCAL's heads do. That is what lets one objective pretrain any backbone. *Only* `framework.backbone` is saved as the pretraining checkpoint, so the head is dropped after pretraining, as is usual for SimCLR.

## 2. Register it

In [`vibrofm/objectives/__init__.py`](../../vibrofm/objectives/__init__.py):

```python
from vibrofm.objectives.simclr import SimCLR, SimCLRLoss

FRAMEWORKS = {
    "FOCAL": (FOCAL, FOCALLoss),
    "SimCLR": (SimCLR, SimCLRLoss),
}
```

In [`vibrofm/config.py`](../../vibrofm/config.py), give it a train mode:

```python
LEARN_FRAMEWORKS = {
    "FOCAL": "contrastive",
    "SimCLR": "contrastive",   # new
    "no": "supervised",
}
```

In a notebook, `register_objective("SimCLR", SimCLR, SimCLRLoss)` does both for that Python session, as notebook 4 does.

SimCLR needs no sequence sampler: each batch holds random windows of the pretraining pool. Only FOCAL uses the sequence sampler, for its temporal loss.

## 3. Add its YAML section

The engine reads the optimizer, learning-rate (LR) schedule and augmentation pool from the section named after the framework. `data/MOD.yaml` already has this `SimCLR:` section, which notebook 4 uses; an objective of your own needs one like it. It starts with the loss settings and the pretraining optimizer and schedule:

```yaml
SimCLR:
        emb_dim: 128
        temperature: 0.1
        pretrain_optimizer:
                name: "AdamW"
                start_lr: 0.001
                warmup_lr: 0.000001
                min_lr: 0.0000001
                weight_decay: 0.05
        pretrain_lr_scheduler:
                name: "cosine"
                warmup_prefix: True
                warmup_epochs: 0
                train_epochs: 1000
                decay_epochs: 500
                decay_rate: 0.2
```

In the same section, the optimizer and schedule used when you finetune a SimCLR-pretrained backbone:

```yaml
        finetune_optimizer:
                name: "Adam"
                start_lr: 0.001
                warmup_lr: 0.000001
                min_lr: 0.000001
                weight_decay: 0.005
        finetune_lr_scheduler:
                name: "cosine"
                warmup_prefix: True
                warmup_epochs: 0
                train_epochs: 200
                decay_epochs: 50
                decay_rate: 0.2
```

And the augmentation pool. `Augmenter("random")` draws one augmentation from it for each view:

```yaml
        random_augmenters:
                time_augmenters: [permutation, negation, time_warp,
                                  horizontal_flip, mag_warp, scaling]
                freq_augmenters: ["phase_shift"]
```

## 4. Run it

```bash
python -m vibrofm.train -stage=pretrain -learn_framework=SimCLR -gpu=0 \
    -epochs=2 -batch_size=128
python -m vibrofm.train -stage=finetune -learn_framework=SimCLR \
    -finetune_set=mod -gpu=0 -epochs=3
python -m vibrofm.test -stage=finetune -learn_framework=SimCLR \
    -finetune_set=mod -gpu=0
```

Runs go to `weights/MOD_SwinTransformer/exp<N>_contrastive_SimCLR`. Finetuning and testing find the newest `contrastive_SimCLR` run, just as they do for FOCAL.

**Without any extra code**, you also get the k-nearest-neighbours (KNN) probe during pretraining, the "best" checkpoint by validation loss, TensorBoard logging, finetuning and evaluation.

## Things to know

- **Objectives that don't fit "two views → loss".** Masked reconstruction, more than two views, or a momentum encoder that is updated outside the loss need their own trainer: subclass `BaseTrainer` and implement `train_step`, `validate` and `is_improvement` (see [Engine](../engine.md#trainers-vibrofmenginetrainerpy)).
- **`proj_head`.** `pretrain_loss` passes `proj_head=True`. Accept the argument even if you ignore it.
- **Projection heads.** Keep them in the framework, as FOCAL and SimCLR do. A backbone returns only `modality_features`, `features` and `logits`.
- **What finetuning trains.** For every framework, only parameters whose name contains `class_layer` (`set_learnable_params_finetune` in `vibrofm/engine/checkpoint.py`).
- **Per-model settings.** FOCAL keys its `temperature` and finetune `weight_decay` by backbone name. Your section can use plain values, as above, or do the same.
