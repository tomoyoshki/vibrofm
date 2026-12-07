# API reference

The pages in this section are generated from the docstrings in the `vibrofm` package. This page lists the main classes and functions and what they are for, in the order data flows through them.

## Classes at a glance

| Name | Module | What it is |
|---|---|---|
| [`load_config`](config.md#vibrofm.config.load_config) | `vibrofm.config` | Builds the experiment config (`cfg`) from `data/<dataset>.yaml` plus run options. Has no side effects. |
| [`Sample`](data.md#vibrofm.data.sample.Sample) | `vibrofm.data` | What a dataset returns: `data`, `label`, `extra`. One window or one batch. |
| [`describe`](data.md#vibrofm.data.sample.describe) | `vibrofm.data` | Prints the shape, dtype and device of every tensor in a `Sample` or a nested dict. |
| [`build_dataloader`](data.md#vibrofm.data.dataloader.build_dataloader) | `vibrofm.data` | Dataloader for a split, picking the right dataset and sampler for the stage. |
| [`MultiModalDataset`](data.md#vibrofm.data.datasets.MultiModalDataset) | `vibrofm.data` | One window per item (finetune, supervised, test). Labels are read by a parser. |
| [`MultiModalSequenceDataset`](data.md#vibrofm.data.datasets.MultiModalSequenceDataset) | `vibrofm.data` | Windows grouped into subsequences of consecutive windows (FOCAL pretraining). |
| [`Augmenter`](data.md#vibrofm.data.augmenters.Augmenter.Augmenter) | `vibrofm.data` | On the GPU: time-domain augmentation → fast Fourier transform (FFT) → frequency-domain augmentation. |
| [`build_backbone`](models.md#vibrofm.models.build_backbone) | `vibrofm.models` | Creates the backbone named by `cfg.model` (registry: `BACKBONES`). |
| [`SwinTransformer`](models.md#vibrofm.models.SwinTransformer.SwinTransformer) | `vibrofm.models` | The multi-modal Swin (shifted-window) Transformer backbone. |
| [`BackboneOutput`](models.md#vibrofm.models.outputs.BackboneOutput) | `vibrofm.models` | Everything one forward pass computes: `modality_features`, `features`, `logits`. |
| [`build_framework`](objectives.md#vibrofm.objectives.build_framework) / [`build_loss`](objectives.md#vibrofm.objectives.build_loss) | `vibrofm.objectives` | The pretraining wrapper and the loss for the current stage (registry: `FRAMEWORKS`). |
| [`FOCAL`](objectives.md#vibrofm.objectives.focal.FOCAL) | `vibrofm.objectives` | Encodes two augmented views with one backbone. |
| [`FOCALLoss`](objectives.md#vibrofm.objectives.focal_loss.FOCALLoss) | `vibrofm.objectives` | Shared/private contrastive, orthogonality and temporal ranking terms. |
| [`PretrainTrainer`](engine.md#vibrofm.engine.trainer.PretrainTrainer) | `vibrofm.engine` | Self-supervised pretraining loop with the k-nearest-neighbours (KNN) probe. |
| [`FinetuneTrainer`](engine.md#vibrofm.engine.trainer.FinetuneTrainer) | `vibrofm.engine` | Trains the class head on a frozen pretrained backbone. |
| [`SupervisedTrainer`](engine.md#vibrofm.engine.trainer.SupervisedTrainer) | `vibrofm.engine` | Trains the whole model from scratch with labels. |
| [`evaluate`](engine.md#vibrofm.engine.evaluation.evaluate) | `vibrofm.engine` | Evaluates a classifier on a dataloader. |
| [`Metrics`](engine.md#vibrofm.engine.metrics.Metrics) | `vibrofm.engine` | Evaluation results on one split, with `report`, `log` and `to_record`. |
| [`plot_tsne`](engine.md#vibrofm.engine.embeddings.plot_tsne) | `vibrofm.engine` | t-SNE (t-distributed stochastic neighbour embedding) plot of embeddings from `extract_embeddings`, one color per class. |
| [`plot_confusion`](engine.md#vibrofm.engine.metrics.plot_confusion) | `vibrofm.engine` | Confusion matrix plot: for each true class, the share of its windows given each predicted class. |
| [`runs`](engine.md#vibrofm.engine.runs) | `vibrofm.engine` | Creates and finds the `weights/exp<N>_*` experiment folders and checkpoint paths. |

## Where to plug in

| To add | Register in | Guide |
|---|---|---|
| a backbone | `BACKBONES` in `vibrofm/models/__init__.py`, or `register_backbone()` in a notebook | [Add a backbone](../guides/new_backbone.md) |
| a self-supervised objective | `FRAMEWORKS` in `vibrofm/objectives/__init__.py` and `LEARN_FRAMEWORKS` in `vibrofm/config.py`, or `register_objective()` in a notebook | [Add a self-supervised objective](../guides/new_objective.md) |
| a dataset label format | `PARSERS` in `vibrofm/data/datasets.py` | [Data](../data.md#3-dataset-classes-vibrofmdatadatasetspy) |
