# Framework overview

VibroFM is a small **foundation-model pipeline** for multi-modal vibration sensing. It is built from four parts, each in its own sub-package:

- **data** (`vibrofm.data`): turns `.pt` windows into frequency-domain batches with a fast Fourier transform (FFT).
- **model** (`vibrofm.models`): a Swin (shifted-window) Transformer backbone that encodes each modality.
- **objective** (`vibrofm.objectives`): FOCAL self-supervised contrastive learning, or a supervised loss.
- **engine** (`vibrofm.engine`): the train / validate / checkpoint loops.

One YAML file per dataset configures all of them, and `load_config` turns it into a *single* `cfg` object. Training runs in three stages: **pretrain** (self-supervised FOCAL on the pretraining pool, without its labels), **finetune** (a classifier head on the frozen backbone), and **test**.

The examples use MOD (Moving Object Detection), a vehicle dataset of seismic and acoustic recordings.

## The big picture

The four parts in code:

```python
from vibrofm import load_config, build_dataloader, Augmenter
from vibrofm import build_backbone, build_framework, build_loss

cfg = load_config("MOD", stage="pretrain", epochs=2, batch_size=128)
train_loader = build_dataloader(cfg, "train")
augmenter = Augmenter(cfg)          # time-domain augmentation -> FFT -> frequency-domain augmentation
backbone = build_backbone(cfg)      # SwinTransformer
loss_fn = build_loss(cfg)           # FOCALLoss
```

How these are wired into a training loop is covered in [engine.md](engine.md).

## Three stages

| | **Pretrain** | **Finetune** | **Test** |
|---|---|---|---|
| Goal | learn general seismic/acoustic representations without using labels | train a classifier for one site/task | measure the finetuned model |
| Data | `pretrain_index_file`, read as subsequences of 4 consecutive windows | `<task>.<finetune_set>.train/val` | `<task>.<finetune_set>.test` |
| Augmenter mode | `random`, twice per batch (two views) | `no` (FFT only) | `no` |
| Backbone output used | `out.modality_features` → FOCAL's projection heads → per-modality embeddings | `out.logits` | `out.logits` |
| Trainable | everything except `patch_embed` (frozen, as in the contrastive method Momentum Contrast v3, MoCo v3) | only parameters whose name contains `class_layer`, the class head. That makes finetuning a **linear probe**. | — |
| Loss | `FOCALLoss` (see [objectives.md](objectives.md)) | cross-entropy | same as finetune |
| Validation | k-nearest-neighbours (KNN) classifier on backbone embeddings, plus the FOCAL loss on the validation split | accuracy / macro-F1 | accuracy / macro-F1 / confusion matrix |
| Starts from | random initialization | the pretrain `_latest` checkpoint (everything except `class_layer`) | the finetune checkpoint |

A fourth path, **supervised** training from scratch, exists for baselines (`learn_framework="no"`, `stage="train"`). It trains the whole network with the `fixed` augmenter.

**Why train only the head?** The pretrained features already have a good structure, so a lightweight task head on top is enough. Training only the head is fast and uses little memory: for MOD the head has 3,591 parameters, against 11.2 million in the whole model.

## Where configuration comes from

Everything is read from [`data/MOD.yaml`](../data/MOD.yaml) (with your own paths in `data/MOD.local.yaml`) plus the options passed to `load_config` (or the command-line flags).

| YAML section | Configures | Read by |
|---|---|---|
| `pretrain_index_file`, `vehicle_classification` | index files, classes, label maps | `vibrofm.data` |
| `num_segments`, `location_names`, `modality_names`, `loc_mod_in_freq_channels`, `loc_mod_spectrum_len`, `seq_len` | input geometry (`loc_mod_*` keys are set per location and modality) | data, models, objectives |
| `SwinTransformer` | backbone size, windows, patches, heads; also the optimizer / scheduler / `fixed_augmenters` for supervised training | `vibrofm.models`, engine |
| `FOCAL` | embedding size, temperature, loss weights and margin, pretrain / finetune optimizer and learning-rate (LR) schedule, including `train_epochs`, `random_augmenters` | `vibrofm.objectives`, engine |
| `permutation`, `scaling`, `time_warp`, `mag_warp`, `negation`, `horizontal_flip`, `phase_shift` | per-augmenter parameters | `vibrofm.data.augmenters` |

Options that are not in the YAML (stage, task, finetune set, batch size, GPU, epochs) are passed to `load_config(...)`. Values derived from them, such as `cfg.num_class` and `cfg.train_mode`, are computed there too. Any YAML value can be **overridden** *without editing the file*:

```python
cfg = load_config("MOD", stage="pretrain",
                  overrides={"FOCAL.temperature.SwinTransformer": 0.1})
```

## Package map

| Module | Responsibility |
|---|---|
| [`vibrofm/config.py`](../vibrofm/config.py) | `load_config`: YAML + options → `cfg`. No side effects (creates no folders and touches no logging). |
| [`vibrofm/cli.py`](../vibrofm/cli.py) | the command-line flags behind `python -m vibrofm.train` / `vibrofm.test` |
| [`vibrofm/data/preprocess.py`](../vibrofm/data/preprocess.py) | raw Parquet recordings → `.pt` windows → index files; `python -m vibrofm.data.preprocess` |
| [`vibrofm/data/datasets.py`](../vibrofm/data/datasets.py) | `MultiModalDataset` (with a per-dataset parser registry) and `MultiModalSequenceDataset` |
| [`vibrofm/data/dataloader.py`](../vibrofm/data/dataloader.py) | `build_dataloader`, `BatchSeqSampler` |
| [`vibrofm/data/augmenters/`](../vibrofm/data/augmenters/) | `Augmenter` (time-domain augmentation → FFT → frequency-domain augmentation) and the individual augmenters |
| [`vibrofm/models/`](../vibrofm/models/) | `SwinTransformer`, Swin blocks, padding. `build_backbone` |
| [`vibrofm/objectives/`](../vibrofm/objectives/) | `FOCAL` wrapper, `FOCALLoss`, `pretrain_loss`. `build_framework`, `build_loss` |
| [`vibrofm/engine/`](../vibrofm/engine/) | trainers, evaluation, the KNN probe, optimizers and learning-rate schedulers, checkpoints, run folders |
| [`vibrofm/train.py`](../vibrofm/train.py), [`vibrofm/test.py`](../vibrofm/test.py) | command-line entry points |

## Command line

The same three stages from a shell. Run from the repository root:

```bash
python -m vibrofm.train -stage=pretrain -gpu=0
python -m vibrofm.train -stage=finetune -finetune_set=mod -gpu=0
python -m vibrofm.test -stage=finetune -finetune_set=mod -gpu=0
```

## Outputs on disk

Every pretraining run gets a new numbered folder. Finetuning and testing reuse the **newest** matching folder, unless you point them at one with `-model_weight`.

```
weights/
└── MOD_SwinTransformer/
    └── exp0_contrastive_FOCAL/
        ├── experiment_args.json         # string-valued run options
        ├── model_config.json            # the SwinTransformer YAML section
        ├── learn_framework_config.json  # the FOCAL YAML section
        ├── pretrain_log.txt
        ├── pretrain_events/             # TensorBoard
        ├── MOD_SwinTransformer_pretrain_best.pt
        ├── MOD_SwinTransformer_pretrain_latest.pt
        ├── <finetune>_log.txt
        ├── <finetune>_events/                 # TensorBoard
        ├── MOD_SwinTransformer_<finetune>_best.pt                  # encoder and class layer
        ├── MOD_SwinTransformer_<finetune>_best_class_layer.pt      # class layer only
        ├── MOD_SwinTransformer_<finetune>_latest.pt
        └── MOD_SwinTransformer_<finetune>_latest_class_layer.pt
```

Here `<finetune>` stands for `vehicle_classification_finetune_mod_1.0`.

- The model folder is `{dataset}_{model}`.
- Each run folder is `exp{N}_{train_mode}_{framework}[-{tag}]`.
- Pretraining checkpoints hold *only* the backbone `state_dict`: `best` has the lowest validation loss, `latest` is from the last validation.
- Finetuning saves every checkpoint twice: the full model, and the class layer alone (`..._class_layer.pt`).

Finetune files are named `{dataset}_{model}_{task}_finetune[_{modality}]_{finetune_set}_{label_ratio}[_exp{run_id}]_{best|latest}.pt`. Supervised runs use `exp{N}_supervised_{task}_{label_ratio}/` with `{dataset}_{model}_{task}_{best|latest}.pt`.

---

**Next:** [Data](data.md) · [Models](models.md) · [Objectives](objectives.md) · [Engine](engine.md)
