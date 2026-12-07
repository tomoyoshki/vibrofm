# Add a backbone

A backbone turns the frequency-domain inputs into features. Every objective and trainer talks to it through **one call**, `backbone(freq_inputs)`, which returns a [`BackboneOutput`](../models.md#heads-and-the-output-object). A new backbone works with FOCAL and SimCLR pretraining, finetuning, supervised training and evaluation *as long as it fills that object*. The pretraining objectives bring their own projection heads, so a backbone needs none.

This page builds `SimpleCNN`, the small convolutional neural network (CNN) of [notebook 4](../../notebooks/04_make_it_your_own.ipynb), and registers it in the package, so the command line can use it too. The example below was trained end to end (FOCAL pretraining → finetuning, pretraining with the contrastive method [SimCLR](new_objective.md), and supervised training) for one epoch on MOD (Moving Object Detection).

## What the engine expects

| Requirement | Why |
|---|---|
| `__init__(self, cfg)` takes the config from `load_config` | `build_backbone(cfg)` calls `BACKBONES[cfg.model](cfg)` |
| `forward(freq_inputs)` takes `{location: {modality: [b, 2, segments, L]}}` | the [`Augmenter`](../data.md#4-from-time-domain-to-model-input-the-augmenter) output: real and imaginary parts of the fast Fourier transform (FFT) as 2 channels |
| `forward` returns `BackboneOutput(modality_features, features, logits)` | each part of the engine reads its own field: FOCAL `modality_features`, SimCLR and the k-nearest-neighbours (KNN) probe `features`, finetuning `logits` |
| the class head is a module named **`class_layer`**, with `cfg.num_class` outputs | finetuning trains only parameters whose name contains `class_layer`, and loading a pretrained backbone skips them (`num_class` is 1 during pretraining) |
| `self.feature_dim` = size of `features` | the objectives size their projection heads with it: FOCAL's from `feature_dim / number of modalities`, [SimCLR](new_objective.md)'s from `feature_dim` |

## 1. Write the module

Put it in `vibrofm/models/simple_cnn.py`. The class is shown in four parts below; together they make the whole file.

Start with the imports and read the settings from the config:

```python
import torch
import torch.nn as nn

from vibrofm.models import BackboneOutput


class SimpleCNN(nn.Module):
    """A small CNN backbone: one convolutional encoder per modality."""

    def __init__(self, cfg):
        super().__init__()
        self.modalities = cfg.dataset_config["modality_names"]
        self.locations = cfg.dataset_config["location_names"]
        config = cfg.dataset_config["SimpleCNN"]
        dim = config["modality_dim"]  # size of each modality's feature
        ch = config["channels"]
        in_channels = 2  # real and imaginary FFT parts
```

Still in `__init__`, build one encoder per modality. Each turns `[b, 2, segments, L]` into `[b, dim]`. `BatchNorm2d` comes first because the raw spectra are **not normalized** and have a large DC offset (a constant, 0 Hz component):

```python
        self.encoders = nn.ModuleDict({
            modality: nn.Sequential(
                nn.BatchNorm2d(in_channels),
                nn.Conv2d(in_channels, ch, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.AdaptiveAvgPool2d((4, 4)),
                nn.Flatten(),
                nn.Linear(ch * 4 * 4, dim),
                nn.ReLU(),
            )
            for modality in self.modalities
        })
        self.feature_dim = dim * len(self.modalities)  # size of `features`
```

Then the class head. It **must be called `class_layer`**: finetuning trains only it, and loading a pretrained backbone skips it. There are no projection heads: FOCAL and SimCLR build their own.

```python
        self.class_layer = nn.Linear(self.feature_dim, cfg.num_class)
```

Finally, `forward` encodes each modality at every location, averages over the locations, and fills a `BackboneOutput`:

```python
    def forward(self, freq_inputs):
        modality_features = {}
        for modality in self.modalities:
            encoded = [self.encoders[modality](freq_inputs[location][modality])
                       for location in self.locations]
            modality_features[modality] = torch.stack(encoded).mean(dim=0)
        features = torch.cat(list(modality_features.values()), dim=1)

        return BackboneOutput(
            modality_features=modality_features,
            features=features,
            logits=self.class_layer(features),
        )
```

## 2. Register it

In [`vibrofm/models/__init__.py`](../../vibrofm/models/__init__.py):

```python
from vibrofm.models.simple_cnn import SimpleCNN

BACKBONES = {
    "SwinTransformer": SwinTransformer,
    "SimpleCNN": SimpleCNN,
}
```

In a notebook, `register_backbone("SimpleCNN", SimpleCNN)` does the same for that Python session, as notebook 4 does.

## 3. Add its YAML section

The engine reads a few settings by model name. `data/MOD.yaml` already has this `SimpleCNN:` section, which notebook 4 uses; a backbone of your own needs one like it. It starts with the model's sizes and `fixed_augmenters`, which supervised training and finetuning use:

```yaml
SimpleCNN:
        modality_dim: 128
        channels: 16
        fixed_augmenters:
                time_augmenters: ["no"]
                freq_augmenters: ["phase_shift"]
```

In the same section, `optimizer` and `lr_scheduler` set up supervised training:

```yaml
        optimizer:
                name: "AdamW"
                start_lr: 0.001
                warmup_lr: 0.000001
                min_lr: 0.0000001
                weight_decay: 0.05
        lr_scheduler:
                name: "cosine"
                warmup_prefix: True
                warmup_epochs: 0
                train_epochs: 100
                decay_epochs: 50
                decay_rate: 0.2
```

FOCAL keeps two settings per backbone. `data/MOD.yaml` already has them for `SimpleCNN`; a backbone of your own needs an entry in both:

```yaml
FOCAL:
        temperature:
                SwinTransformer: 0.07
                SimpleCNN: 0.07          # new
        finetune_optimizer:
                weight_decay:
                        SwinTransformer: 0.005
                        SimpleCNN: 0.005  # new
```

## 4. Run it

Select the backbone with `model` (`-model` on the command line):

```bash
# FOCAL pretraining, then finetuning
python -m vibrofm.train -stage=pretrain -model=SimpleCNN -gpu=0 \
    -epochs=2 -batch_size=128
python -m vibrofm.train -stage=finetune -model=SimpleCNN -finetune_set=mod \
    -gpu=0 -epochs=3

# supervised training from scratch
python -m vibrofm.train -stage=train -model=SimpleCNN -learn_framework=no \
    -finetune_set=mod -gpu=0 -epochs=3
```

Or check the output in Python:

```python
cfg = load_config("MOD", stage="pretrain", model="SimpleCNN",
                  epochs=2, batch_size=128)
backbone = build_backbone(cfg)
batch = next(iter(build_dataloader(cfg, "val")))
out = backbone(Augmenter(cfg).forward("no", batch.data))
describe(out.modality_features)   # {seismic: [b, 128], audio: [b, 128]}
```

Runs go to `weights/MOD_SimpleCNN/exp<N>_...`, and checkpoints are named `MOD_SimpleCNN_...`.

## Things to know

- **Input scale.** The spectra are not normalized. The seismic channel has a large DC component, so normalize early (`SimpleCNN` uses `BatchNorm2d`, the Swin (shifted-window) Transformer uses LayerNorm after the patch embedding). Without it, the example's FOCAL loss was about **3,000 instead of about 30**.
- **Locations.** MOD has one location (`shake`). Notebook 4's `SimpleCNN` reads that one; the version on this page averages over locations, so it also runs on multi-location data.
- **Freezing.** During pretraining, parameters whose name contains `patch_embed` are frozen (as in the contrastive method Momentum Contrast v3, MoCo v3). During finetuning, only parameters whose name contains `class_layer` train. Name your modules accordingly, or avoid those names.
