# Data

This page explains what VibroFM's input data looks like on disk, how it gets into a batch, and what happens to a batch before the model sees it. **In short:** every sample is a `.pt` file holding one short window of seismic and acoustic signal. Index files list which samples belong to which split. A dataset class turns each file into a `Sample(data, label, extra)`, and the DataLoader stacks those into a batch of the same type. On the GPU, the `Augmenter` then applies time-domain augmentation, a fast Fourier transform (FFT) per segment, and frequency-domain augmentation. The model *only ever* sees frequency-domain tensors.

The examples use MOD (Moving Object Detection), the vehicle dataset that these pages and notebooks train on.

Each sample is 2 s of ground vibration (geophone) and sound (microphone) from one sensor node, like this:

![One MOD window: the seismic and acoustic signals of a car passing a sensor node](assets/data/mod_window.png)

The figure is made by [`docs/scripts/data_figures.py`](scripts/data_figures.py).

---

## 1. One sample on disk

Each sample is a dictionary saved with `torch.save`:

```python
sample = torch.load(".../MOD/individual_time_samples/tesla_rs3_347.pt")
# {
#   "label": tensor(4),
#   "flag":  {"shake": {"audio": True, "seismic": True}},
#   "data":  {"shake": {"seismic": Tensor(1, 10, 20),
#                       "audio":   Tensor(1, 10, 1600)}},
# }
```

`label` is the class index; some datasets store a name or a list of names instead. `flag` marks which sensors were available; the code does not read it.

| Level | Meaning | MOD value |
|---|---|---|
| `"shake"` | **location** (sensor node, named after the Raspberry Shake sensor). The code nests everything as `location → modality`. Some names from the original code shorten them to `loc` and `mod`, for example the YAML key `loc_mod_spectrum_len`; `mod` there means modality, *not* the MOD dataset. | one location, `shake` |
| `"seismic"`, `"audio"` | **modality** | 2 modalities (`modality_names` in the YAML) |
| dim 0 | time-domain channels | 1 |
| dim 1 | **segments** per window | 10 (`num_segments`) |
| dim 2 | samples per segment | seismic 20, audio 1600 (`loc_mod_spectrum_len`) |

So one window holds 10 × 20 = 200 seismic samples and 10 × 1600 = 16,000 audio samples: 2 s at 100 Hz and 8 kHz, so each segment is 0.2 s.

Windows of the field deployments are made from their raw Parquet recordings by [`vibrofm/data/preprocess.py`](../vibrofm/data/preprocess.py). They have the same layout, plus each vehicle's distance to the node: see [Datasets: from raw files to training samples](datasets.md#from-raw-files-to-training-samples) and [Appendix 1](../notebooks/appendix/A1_bring_your_own_data.ipynb).

---

## 2. Index files and the dataset YAML

A split is described by a plain-text **index file** with one absolute `.pt` path per line. The dataset YAML ([`data/MOD.yaml`](../data/MOD.yaml)) points at the index files:

```yaml
pretrain_index_file: /path/to/MOD/pretrain_index.txt  # pretrain stage only

vehicle_classification:            # <- task
  class_names: [Polaris, Warhog, Truck, motor, tesla, mustang, walk]
  mod:                             # <- finetune set (finetune_set=...)
    train_index_file: /path/to/MOD/train_index.txt
    val_index_file:   /path/to/MOD/val_index.txt
    test_index_file:  /path/to/MOD/test_index.txt
    num_classes: 7
    distance_threshold: 35
  field2026:
    num_classes: 2                       # the 2 vehicles
    label_dict: {wagoneer: 0, kona: 1}   # name -> class index
    distance_threshold: 25               # keep windows closer than this (m)
    ...
```

The paths in `data/MOD.yaml` are placeholders. Put the paths of your machine in `data/MOD.local.yaml`, with the same keys: `load_config` reads it on top of `data/MOD.yaml`, and git ignores it.

| Key | Used for |
|---|---|
| `pretrain_index_file` | the pretraining pool, used without its labels (they are still read, but only for the k-nearest-neighbours (KNN) probe) |
| `<task>.<set>.{train,val,test}_index_file` | finetune, supervised, and test splits. `default` is used when no `finetune_set` is given |
| `<task>.<set>.num_classes` | size of the classification head (`cfg.num_class`) |
| `<task>.<set>.label_dict` | maps string labels in the `.pt` files to class indices |
| `<task>.<set>.distance_threshold` | a vehicle only counts as present when it is closer than this (meters), for datasets that store distance |
| `<task>.<set>.parser` | *(optional)* which parser to use. See §3 |

The YAML has one task, `vehicle_classification`.

### Datasets referenced by `data/MOD.yaml`

| Set | Stage | Index | Notes |
|---|---|---|---|
| MOD pretrain pool | pretrain | `pretrain_index_file` | 38,116 windows: all 5,842 `individual_time_samples` (the MOD **train** split) plus 32,274 `extra_time_samples`. It shares no files with the validation and test splits. Labels span 11 classes (0–10). The extra recordings add bicycle (7), forester (8), pickup (9) and scooter (10) on top of the 7 finetune classes; the KNN probe leaves those four out. |
| `mod` / `default` | finetune / test | `vehicle_classification.mod` | 7 classes. train 5,842 / validation 1,493 / test 1,493. **The validation and test index files list the same windows**, held out from training but cut from the same recordings as the training windows. |
| `ict2024` | finetune | `vehicle_classification.ict2024` | ICT (Illinois Center for Transportation) 2024: 4 vehicles, windows within 15 m of the vehicle. Split by run; test uses the validation index. See [Datasets](datasets.md#ict-2024-03-29) |
| `field2026` | finetune | `vehicle_classification.field2026` | Field site 2026: 2 vehicles, windows within 25 m of the vehicle. Train and validation are the first 10 and the last 5 minutes of the long runs; test is the 5-minute validation runs. See [Datasets](datasets.md#field-site-2026) |

**Why pretrain first?** Labels are expensive: someone has to note which vehicle passed and when. Pretraining needs no labels, so it can use every recording, including vehicles outside the 7 finetune classes. Each new site then only needs labels to train a small head on top of the same encoder.

---

## 3. Dataset classes ([`vibrofm/data/datasets.py`](../vibrofm/data/datasets.py))

### `MultiModalDataset`: finetune, supervised, test

`__getitem__` loads one `.pt` file and hands it to a **parser** that knows that dataset's label format. Every parser returns a [`Sample(data, label, extra)`](#sample-one-window-or-one-batch).

| Parser | Used by | Label produced |
|---|---|---|
| `default` | MOD (and anything not matched below) | one-hot vector of length `num_classes`, with a 1 at the class index; training turns it into the index with `argmax` |
| `site` | windows made by `preprocess.py` (`ict2024`, `field2026`) | one class per vehicle in `label_dict`, so `num_classes` is `len(label_dict)`. The dataset keeps only the windows closer than `distance_threshold` to a vehicle, and labels each with that vehicle. `extra` = distance to the vehicle |

The parser is taken from the set's `parser:` key in the YAML. Without that key, it is *inferred from the paths*: index files under `2024-03-29-ICT` or `2026-04-14-Field-Site` get `site`, everything else `default`. To add a new dataset, write a parser function, register it, and set `parser: <name>` in the YAML.

Other knobs: `label_ratio < 1` keeps a random fraction of the training files, for label-efficiency experiments.

### `MultiModalSequenceDataset` + `BatchSeqSampler`: FOCAL pretraining

FOCAL's temporal loss needs **groups of consecutive windows**. The sequence dataset does that grouping:

1. Group files by recording. The recording ID is the file name up to the last `_`, so `tesla_rs3_978.pt` → recording `tesla_rs3`, window 978.
2. Sort each recording by window number and chunk it into **subsequences of `seq_len = 4`** windows. A short last chunk is padded by repeating its final window.
3. `BatchSeqSampler` shuffles the subsequences every epoch and yields `batch_size // seq_len` of them per batch, flattened. With the default `batch_size=256` that is 64 subsequences × 4 windows. Rows come out ordered `[s0w0, s0w1, s0w2, s0w3, s1w0, …]`, which the loss reshapes to `[-1, 4, dim]`.

During FOCAL pretraining the sequence dataset is used for **train, validation and test** (`cfg.sequence_sampler` is set for FOCAL only). Here `__getitem__` returns `Sample(data, label, sample_index)`.

Other objectives, such as SimCLR in [notebook 4](../notebooks/04_make_it_your_own.ipynb), pretrain on `MultiModalDataset` batches of random windows. In pretraining its labels stay class indices, which only the KNN probe reads.

### Dataloaders ([`vibrofm/data/dataloader.py`](../vibrofm/data/dataloader.py))

```python
from vibrofm import load_config, build_dataloader
cfg = load_config("MOD", stage="pretrain", batch_size=128)
train_loader = build_dataloader(cfg, "train")  # sequence sampler (FOCAL pretraining)
val_loader = build_dataloader(cfg, "val", max_samples=512)  # quick subset
```

Default batch size: 256 for pretraining, 128 otherwise. During FOCAL pretraining the sequence sampler shuffles subsequences in every split; otherwise only the training split is shuffled. With `balanced_sample=True`, finetuning draws its training windows with a `WeightedRandomSampler` instead, so that every class is equally likely; an epoch still draws as many windows as the split holds. `max_samples` keeps the first N lines of the index file. Batches stay **on the CPU**, in the time domain. Moving to the GPU and the FFT happen in the `Augmenter`.

### `Sample`: one window or one batch

Both dataset classes return a `Sample` ([`vibrofm/data/sample.py`](../vibrofm/data/sample.py)), a named tuple with three fields. The DataLoader's default collate function stacks a list of them into another `Sample`, so a batch has the same fields, each with a leading batch dimension.

| Field | One window | Batch |
|---|---|---|
| `data` | `{location: {modality: [1, 10, L]}}`, time domain | `{location: {modality: [b, 1, 10, L]}}` |
| `label` | depends on the parser (table above), e.g. a one-hot vector for MOD | stacked, e.g. `[b, num_classes]` |
| `extra` | `-1` (MOD), distance to the nearest vehicle (ict2024, field2026), sample index (pretraining) | `[b]` |

In a notebook, a batch shows itself as a table of shapes; `print(batch)` gives the same table:

```python
batch = next(iter(loader))
batch
# Sample
#   shake/audio    [32, 1, 10, 1600]  float32  cpu
#   shake/seismic  [32, 1, 10, 20]    float32  cpu
#   label          [32, 1]            float32  cpu
#   extra          [32]               int64    cpu
```

The fields are reached by name, and a `Sample` still unpacks like a 3-tuple, which is what the engine does. `describe` prints the same table for any nested dict of tensors:

```python
batch.data["shake"]["seismic"]      # [32, 1, 10, 20]
batch.locations, batch.modalities   # ['shake'], ['audio', 'seismic']
time_inputs, labels, extra = batch
describe(freq_inputs)
```

`Augmenter.forward` reshapes the tensors in the dict you pass and moves them to the GPU **in place**. So after `augmenter.forward(..., batch.data)`, `describe(batch)` shows `cuda` for the data.

---

## 4. From time domain to model input: the `Augmenter`

[`vibrofm/data/augmenters/Augmenter.py`](../vibrofm/data/augmenters/Augmenter.py) runs on the GPU, inside the training loop:

1. Each tensor is reshaped to `[b, c, num_segments, L]` and moved to `cfg.device`.
2. Time-domain augmenters (§5).
3. **FFT per segment.** `torch.fft.fft` over the last axis gives a full complex spectrum (L bins, negative frequencies included). `view_as_real` then stacks real and imaginary parts as **2 channels**: `[b, 1, 10, L] → [b, 2, 10, L]`. The result is a small "spectrogram image": 10 segments (time) × L frequency bins, with real and imaginary as channels. This is why `loc_mod_in_freq_channels` is 2.
4. Frequency-domain augmenters (§5).

There is **no amplitude normalization** of the inputs. The raw MOD seismic signal carries a large constant offset (around 16,500), so FFT bin 0, the constant (DC, 0 Hz) component, dominates the seismic spectrum (see [Appendix 2](../notebooks/appendix/A2_data_pipeline.ipynb)).

### Three modes

```python
augmenter = Augmenter(cfg)
x = augmenter.forward("random", time_inputs)            # pretraining
x, y = augmenter.forward("no", time_inputs, labels)     # finetuning, evaluation
x, y = augmenter.forward("fixed", time_inputs, labels)  # supervised
```

| Mode | Used by | What it does | Which augmenters |
|---|---|---|---|
| `random` | pretraining | Draws **one** augmenter uniformly from the combined time + frequency pool, applies it, and runs the FFT. FOCAL calls this twice on the same batch to make two independent **views**. | `FOCAL.random_augmenters` (time: `permutation`, `negation`, `time_warp`, `horizontal_flip`, `mag_warp`, `scaling`; frequency: `phase_shift`) |
| `fixed` | supervised training | Applies **every** configured augmenter, in order | `SwinTransformer.fixed_augmenters` (time: `no`; frequency: `phase_shift`) |
| `no` | finetuning, validation, test, KNN probe | FFT only | none |

Each augmenter fires with its own probability `prob`, flipping the coin separately per (location, modality). Its random parameters (the permutation, scale factor, phase angle, …) are **shared by the whole batch**, *not* drawn per sample. So under `random`, a view can come out unaugmented for one modality.

---

## 5. Augmenter reference

Each augmenter is configured by the YAML section of the same name.

### Time domain (`vibrofm/data/augmenters/`)

| Name | Effect | YAML |
|---|---|---|
| `no` | identity | — |
| `permutation` | shuffles the order of the 10 segments | `prob: 0.5` |
| `negation` | `x → −x` | `prob: 0.5` |
| `horizontal_flip` | reverses the window in time (flips segments and samples) | `prob: 0.5` |
| `scaling` | multiplies by one factor drawn from a normal distribution with mean 1 and standard deviation `std` | `prob: 0.5, std: 0.2` |
| `time_warp` | smooth random distortion of the time axis (`TSTimeWarp` from the tsai library) over the whole window | `prob: 0.5, magnitude: 0.2, order: 6` |
| `mag_warp` | smooth random amplitude envelope (`TSMagWarp` from the tsai library) | `prob: 0.5, magnitude: 0.05, order: 4` |

### Frequency domain

| Name | Effect | YAML |
|---|---|---|
| `no` | identity | — |
| `phase_shift` | rotates the phase of every bin by one random angle in [−π, π), leaving magnitudes unchanged | `prob: 0.5` |

---

## 6. Try it

Load one small batch and look at it:

```python
from vibrofm import load_config, build_dataloader, Augmenter, describe

cfg = load_config("MOD", stage="pretrain", batch_size=32)
loader = build_dataloader(cfg, "train", max_samples=256)
batch = next(iter(loader))
describe(batch)
# Sample
#   shake/audio    [32, 1, 10, 1600]  float32  cpu
#   shake/seismic  [32, 1, 10, 20]    float32  cpu
#   label          [32, 1]            float32  cpu
#   extra          [32]               int64    cpu
```

Then run the FFT through the `Augmenter`. The real and imaginary parts become 2 channels, and the data is now on the GPU:

```python
augmenter = Augmenter(cfg)
freq = augmenter.forward("no", batch.data)
describe(freq)
# dict
#   shake/audio    [32, 2, 10, 1600]  float32  cuda:0
#   shake/seismic  [32, 2, 10, 20]    float32  cuda:0
```

---

**Next:** [Framework overview](framework.md) · [Models](models.md) · [Objectives](objectives.md)
