# Engine

The engine (`vibrofm.engine`) turns the pieces from the other pages into training runs: trainers with a shared epoch loop, evaluation, checkpoints, and the `weights/` experiment folders. Everything the command line does is available as **plain Python calls**, so a notebook can run, inspect, and change each step. The examples use MOD (Moving Object Detection).

## Pretrain → finetune → evaluate in Python

The whole pipeline takes three steps. First, the imports:

```python
from vibrofm import load_config, build_dataloader, Augmenter
from vibrofm import build_backbone, build_loss, setup_logging
from vibrofm.engine import PretrainTrainer, FinetuneTrainer, evaluate, runs

setup_logging()  # the engine reports progress through `logging`
```

**1. Pretrain with FOCAL.** `create_run` makes the run folder for the checkpoints, `weights/MOD_SwinTransformer/exp<N>_contrastive_FOCAL`:

```python
cfg = load_config("MOD", stage="pretrain", epochs=2, batch_size=128)
run_dir = runs.create_run(cfg)
trainer = PretrainTrainer(cfg, build_backbone(cfg), Augmenter(cfg),
                          build_loss(cfg), run_dir=run_dir)

train_loader = build_dataloader(cfg, "train")
val_loader = build_dataloader(cfg, "val")
history = trainer.fit(train_loader, val_loader)
```

**2. Finetune the classifier head.** Build the classifier from the finetuning config:

```python
cfg = load_config("MOD", stage="finetune", finetune_set="mod", epochs=3)
model = build_backbone(cfg)
augmenter = Augmenter(cfg)
loss_fn = build_loss(cfg)
```

Then train it. `pretrained` is the backbone checkpoint from step 1; the trainer loads it and trains *only* the head:

```python
checkpoint = runs.checkpoint_path(cfg, run_dir, "latest", stage="pretrain")
trainer = FinetuneTrainer(cfg, model, augmenter, loss_fn, run_dir=run_dir,
                          pretrained=checkpoint)
trainer.fit(build_dataloader(cfg, "train"), build_dataloader(cfg, "val"))
```

**3. Evaluate** on the test split:

```python
test_loader = build_dataloader(cfg, "test")
metrics = evaluate(cfg, model, augmenter, test_loader, loss_fn)
metrics  # Metrics(loss=..., acc=..., f1=..., confusion=7x7)
print(metrics.report("Test"))  # loss, accuracy, F1 and the confusion matrix
```

The notebooks in [`notebooks/`](../notebooks/) walk through the same steps with explanations.

## Trainers ([`vibrofm/engine/trainer.py`](../vibrofm/engine/trainer.py))

All trainers share **one loop**, `BaseTrainer.fit(train_loader, val_loader, test_loader=None, val_every=None, max_batches=None)`. Each epoch runs `train_step()` on every batch, with a progress bar that shows the running mean loss. `max_batches=10` uses only the first 10 batches of each loader per epoch, for training and for the evaluation inside `fit`, which makes a quick try; the notebooks use it. Every `val_every` epochs it calls `validate()`, which logs the metrics and returns a record, then saves the `latest` checkpoint, and the `best` one if the record improved. Finally it steps the learning-rate (LR) scheduler.

The stages differ *only* in what trains, how one batch becomes a loss, and how validation works:

| Trainer | `stage` | Trains | One step | Validation | "best" checkpoint | `val_every` default |
|---|---|---|---|---|---|---|
| `PretrainTrainer` | `pretrain` | the backbone, except the patch embedding (frozen) | two `random` views → the framework (backbone and projection heads) → its loss (`FOCALLoss` for FOCAL) | k-nearest-neighbours (KNN) probe fit on training embeddings; pretraining loss + KNN accuracy on the validation and test splits | lowest validation pretraining loss | 10 |
| `FinetuneTrainer` | `finetune` | `class_layer` (the linear head) | fast Fourier transform (FFT) only (`no`) → logits → cross-entropy | accuracy, macro-F1, confusion matrix | highest validation accuracy | 5 for MOD, else 3 |
| `SupervisedTrainer` | `train` | the whole model, from scratch | `fixed` augmentation → logits → loss | same as finetune | same as finetune | same as finetune |

`build_trainer(cfg, model, augmenter, loss_fn, ...)` picks the right one from the config; the command-line interface (CLI) uses it. Supervised training runs with `learn_framework="no"`.

Details worth knowing:

- **Pretraining checkpoints hold the backbone only** (`framework.backbone.state_dict()`).
- **Finetuning saves two files per checkpoint**: the whole classifier (`..._latest.pt`, 46 MB), and the class layer alone (`..._latest_class_layer.pt`, a few KB). The backbone is frozen, so the pretrained backbone plus the class layer gives exactly the whole classifier. A class-layer file works *only* with the backbone it was trained on:

  ```python
  load_weights(model, pretrained, include_class_layer=False)  # the backbone
  load_weights(model, runs.checkpoint_path(cfg, run_dir, "latest", class_layer_only=True))
  ```

  Supervised training saves only the whole classifier, since its backbone trains too.
- **`FinetuneTrainer(pretrained=path)`** loads a backbone checkpoint without its `class_layer` before freezing the backbone. You can also load weights yourself with `load_weights(model, path, include_class_layer=False)` and leave `pretrained` out.
- **Validation runs on epoch 0, then every `val_every` epochs, and on the last epoch**, so the `latest` checkpoint is always the final model. Pass `fit(..., val_every=1)` to validate every epoch.
- **The "best" checkpoint is only written when the metric improves.** Finetuning starts from accuracy 0, so a run whose first validation accuracy is exactly 0 has no `best` file yet.
- **`test_loader` is optional.** When given, it is evaluated alongside the validation split at every validation (the CLI passes it; for MOD the validation and test index files list the same windows).

### What `fit` returns

`fit` returns `trainer.history`, a list with one record per validation:

```python
{"epoch": 0, "train_loss": 1.93,
 "val_loss": 1.90, "val_acc": 0.26, "val_f1": 0.11, "val_confusion": array(...),
 "test_loss": ..., "test_acc": ..., "test_f1": ..., "test_confusion": ...,
 "val_metric": 0.26}
```

`val_metric` is what decides "best" for finetuning.

## Epochs, optimizers, and learning-rate schedules

The epoch count is **part of the config**, *not* a `fit` argument, because the cosine LR schedule is built from it:

```python
cfg = load_config("MOD", stage="pretrain", epochs=2)
# sets FOCAL.pretrain_lr_scheduler.train_epochs = 2
```

For finetuning and supervised training, `epochs` sets `train_epochs` in that stage's schedule, listed in the table.

| Stage | Optimizer (YAML) | Schedule (YAML) | YAML default |
|---|---|---|---|
| pretrain | `FOCAL.pretrain_optimizer` (AdamW, learning rate 1e-3, weight decay 0.05) | `FOCAL.pretrain_lr_scheduler` (cosine) | 6000 epochs |
| finetune | `FOCAL.finetune_optimizer` (Adam, learning rate 1e-3) | `FOCAL.finetune_lr_scheduler` (cosine) | 200 epochs |
| supervised | `SwinTransformer.optimizer` (AdamW, learning rate 1e-4) | `SwinTransformer.lr_scheduler` (cosine) | 500 epochs |

Built by `define_optimizer` / `define_lr_scheduler` in [`optimizer.py`](../vibrofm/engine/optimizer.py) and [`lr_scheduler.py`](../vibrofm/engine/lr_scheduler.py) (Adam, AdamW, stochastic gradient descent (SGD); cosine, step). The scheduler steps **once per epoch**. Change any of these with `overrides`, e.g. `overrides={"FOCAL.finetune_optimizer.start_lr": 1e-4}`.

## Evaluation ([`vibrofm/engine/evaluation.py`](../vibrofm/engine/evaluation.py))

| Function | Use |
|---|---|
| `evaluate(cfg, model, augmenter, loader, loss_fn)` | Evaluate a classifier; returns `Metrics`. The trainers also use it for validation |
| `eval_pretrained_model(cfg, framework, knn, augmenter, loader, loss_fn)` | Pretraining loss + KNN accuracy, as `Metrics` |
| `compute_knn(cfg, backbone, augmenter, train_loader)` ([`knn.py`](../vibrofm/engine/knn.py)) | Fit the KNN probe, for the task's classes only (`knn_label_map`), on backbone embeddings |
| `val_and_logging(...)` | What the trainers call: validation (and test) evaluation, logging, TensorBoard, returns the record |

### Embeddings and t-SNE ([`vibrofm/engine/embeddings.py`](../vibrofm/engine/embeddings.py))

Accuracy says how well the head separates the classes. A t-SNE plot (t-distributed stochastic neighbour embedding) shows how the backbone's features are arranged before the head:

```python
from vibrofm.engine import extract_embeddings, plot_tsne

embeddings, labels = extract_embeddings(cfg, model, augmenter, test_loader)
plot_tsne(embeddings, labels, class_names, title="test set")
```

| Function | Use |
|---|---|
| `extract_embeddings(cfg, model, augmenter, loader, field="features")` | One embedding and one class index per window, as numpy arrays. `field` is `"features"` (the class head's input), or a modality name (`"seismic"`, `"audio"`) |
| `plot_tsne(embeddings, labels, class_names=None, ax=None, ...)` | 2-D t-SNE, one color per class. Same settings as the original FOCAL evaluation: every 2nd window, perplexity 20, seed 123 |
| `plot_confusion(confusion, class_names=None, ax=None, ...)` | confusion matrix of `Metrics.confusion`, as the share of each true class |

On the command line, `python -m vibrofm.test ... -tsne=true` saves the plot of the test set next to the checkpoint, as `<checkpoint>_tsne.png`.

### `Metrics` ([`vibrofm/engine/metrics.py`](../vibrofm/engine/metrics.py))

Every evaluation function returns a `Metrics` dataclass:

| Field | Meaning |
|---|---|
| `loss` | mean loss over the batches |
| `acc`, `f1`, `confusion` | accuracy, macro F1, confusion matrix |

```python
metrics.main                      # accuracy
metrics.report("Test")            # text, with the confusion matrix
metrics.log("Val", writer, step)  # logging.info + TensorBoard scalars
metrics.to_record("val")          # {"val_loss": ..., "val_acc": ..., ...}
```

`main` is what picks the "best" checkpoint, and `report` is the text the trainers log. The trainers build each history record from `to_record("val")` and `to_record("test")`, so `pd.DataFrame(history)` works as before.

## Experiment folders ([`vibrofm/engine/runs.py`](../vibrofm/engine/runs.py))

The layout is the one shown in [framework.md](framework.md#outputs-on-disk). `runs` creates and finds those folders; nothing is created *until you call it*.

| Function | Returns |
|---|---|
| `create_run(cfg, root=None)` | a new `exp<N>_<suffix>` folder, with `experiment_args.json`, `model_config.json`, `learn_framework_config.json` |
| `find_latest_run(cfg, root=None)` | `(N, folder)` of the newest matching run, or `(-1, None)` |
| `resolve_run(cfg, root=None)` | `cfg.model_weight` if set, else the newest run (error if none) |
| `checkpoint_path(cfg, run_dir, which="best", stage=None, class_layer_only=False)` | the `.pt` path for a stage (`pretrain` / `finetune` / `train`), or of the class-layer file that finetuning saves next to it |
| `log_paths(cfg, run_dir)` | `(text log, TensorBoard folder)` for the stage |

`root` defaults to the current directory, so the CLI writes to `./weights` as before. Notebooks pass the repository root so they share runs with the CLI.

## Reference pretrained weights

Pretraining FOCAL until it converges takes far longer than a tutorial allows: the YAML default is 6000 epochs. A converged encoder from the original FOCAL code comes as a ready-made run folder:

```
weights/MOD_SwinTransformer/exp0_contrastive_FOCAL-reference/
├── README.md                                # the files, where the encoder comes from, test results, checksums
├── MOD_SwinTransformer_pretrain_latest.pt   # encoder only
├── MOD_SwinTransformer_pretrain_{10,50,100,500}_batches.pt   # one short run, saved after 10, 50, 100 and 500 batches, for notebook 2
├── MOD_SwinTransformer_vehicle_classification_finetune_{mod,ict2024,field2026}_1.0_{latest,best}.pt          # encoder and that set's class layer
└── MOD_SwinTransformer_vehicle_classification_finetune_{ict2024,field2026}_1.0_{latest,best}_class_layer.pt  # class layer only
```

Notebooks 2 and 3 read the encoder and the ICT and Field site class-layer files. Notebook 2 also compares one short pretraining run, saved after 10, 50, 100 and 500 batches by [`docs/scripts/pretrain_batches.py`](scripts/pretrain_batches.py), with notebook 2's own setup. Those two class layers were finetuned for 10 epochs; finetuning a site again with `-tag=reference` *overwrites* its files. The notebooks themselves save nothing.

Download `reference_weights.zip` from [Box](https://uofi.box.com/s/hoo9vb35i348fv6z7rcpcn19ztqvma3v), next to the datasets, and unzip it at the root of the repository: it creates this folder. (`weights/` is not tracked by git.) Then finetune and test with `-tag=reference`, or with `load_config(..., tag="reference")` in Python:

```bash
python -m vibrofm.train -stage=finetune -finetune_set=mod -tag=reference -gpu=0 -epochs=100
python -m vibrofm.test -stage=finetune -finetune_set=mod -tag=reference -gpu=0 -tsne=true
```

With a linear head finetuned for 100 epochs (4 to 12 minutes on one GPU, depending on load), it reaches about **0.97** test accuracy on MOD. MOD's test windows are held out from training, but they come from the same recordings as the training windows.

The file holds *only* the encoder. The class head is not in it, so it keeps its initial weights. FOCAL's projection heads belong to the FOCAL framework, not to the encoder, and pretraining never saves them. The folder's README lists the files, where the encoder comes from, their test results and their SHA-256 checksums.

## Logging, TensorBoard, reproducibility

- `setup_logging(log_file=None)` sends the engine's `logging.info` output to the console (and a file). The CLI logs to `<run>/<stage>_log.txt`.
- Pass `writer=SummaryWriter(folder)` to a trainer for TensorBoard scalars (train loss every 200 steps, validation and test metrics) and, during pretraining, an embedding projector of the validation set.
- `set_seed(seed)` seeds Python, NumPy and PyTorch and makes cuDNN deterministic. With the same seed, data and `workers=0`, two runs give **identical weights**. On the CLI: `-seed=0 -workers=0`.
- `load_config(..., progress=False)` hides the tqdm progress bars. The evaluation bars inside `fit` disappear when they finish; the training bar of each epoch stays.

## Command line ([`vibrofm/train.py`](../vibrofm/train.py), [`vibrofm/test.py`](../vibrofm/test.py), [`vibrofm/cli.py`](../vibrofm/cli.py))

The CLI is a **thin wrapper**: flags → `load_config` → the same builders and `build_trainer` → `fit`.

```bash
python -m vibrofm.train -stage=pretrain -gpu=0 -batch_size=128 -epochs=2
python -m vibrofm.train -stage=finetune -finetune_set=mod -gpu=0 -epochs=3
python -m vibrofm.test -stage=finetune -finetune_set=mod -gpu=0
```

Each flag maps onto a `load_config` option; `python -m vibrofm.train -h` lists them. Booleans take `true`/`false`. Flags worth knowing: `-epochs` (override the YAML epoch count), `-seed`, `-workers` (dataloader processes, default 10), `-tag=reference` (the [reference weights](#reference-pretrained-weights)), `-balanced_sample=true` (finetuning: draw every class equally often) and `-tsne=true` (test only: also save a t-SNE plot). Testing loads the `latest` finetune checkpoint of the newest run, or of `-model_weight=<run folder>`.

## Extending

| To add | Where |
|---|---|
| a backbone | a module in `vibrofm/models/` taking `cfg` and returning a `BackboneOutput`, registered in `BACKBONES` ([`models/__init__.py`](../vibrofm/models/__init__.py)). Step by step: [Add a backbone](guides/new_backbone.md) |
| a pretraining framework | a wrapper + loss in `vibrofm/objectives/`, registered in `FRAMEWORKS` ([`objectives/__init__.py`](../vibrofm/objectives/__init__.py)) and its train mode in `LEARN_FRAMEWORKS` ([`config.py`](../vibrofm/config.py)). Step by step: [Add a self-supervised objective](guides/new_objective.md) |
| a dataset | a YAML set (index files, `num_classes`, optional `label_dict`) and, for a new label format, a `parse_<name>` method registered in `PARSERS` ([`data/datasets.py`](../vibrofm/data/datasets.py)) |
| an augmenter | a module in `vibrofm/data/augmenters/`, added to the time or frequency pool in `Augmenter.load_*_augmenters` |
| a training procedure | a `BaseTrainer` subclass implementing `train_step`, `validate`, and `is_improvement` |

In a notebook, `register_backbone(name, cls)` and `register_objective(name, framework, loss)` register them for that Python session, as [notebook 4](../notebooks/04_make_it_your_own.ipynb) does.

---

**Next:** [Framework overview](framework.md) · [Data](data.md) · [Models](models.md) · [Objectives](objectives.md)
