# Models

VibroFM's backbone is a **Swin (shifted-window) Transformer** applied *separately* to each modality's frequency-domain "image" (segments × frequency bins). Each modality has its own branch: patch embedding, three Swin stages, and a linear projection to a 256-dimensional modality feature. The two modality features are concatenated for the classification head (finetune/test), and also returned separately for the pretraining objective, which adds its own projection heads (small multilayer perceptrons, MLPs). The code lives in [`vibrofm/models/SwinTransformer.py`](../vibrofm/models/SwinTransformer.py), with building blocks in [`SwinModules.py`](../vibrofm/models/SwinModules.py).

```python
from vibrofm import load_config, build_backbone
cfg = load_config("MOD", stage="pretrain")
backbone = build_backbone(cfg)  # SwinTransformer, 11.2 million parameters
```

**Why a Swin Transformer?** After the FFT, each window looks like a small image, with time segments on one axis and frequency on the other. A Swin Transformer is an image model: it first learns local time-frequency patterns, then combines them into larger ones, stage by stage.

## Architecture

Each modality has its own branch with the same structure. The steps below follow one branch; [Heads and the output object](#heads-and-the-output-object) covers what happens after the branches.

### Step by step (one modality)

1. **Input.** `freq_inputs[location][modality]` has shape `[b, 2, 10, L]`, with batch size `b`: 2 channels (real and imaginary parts of the fast Fourier transform, FFT), 10 segments, and L frequency bins (seismic 20, audio 1600). See [data.md](data.md#4-from-time-domain-to-model-input-the-augmenter).
2. **Stride reshape** (`in_stride`, 1 for both modalities, so a no-op). It folds `stride` neighbouring bins into channels.
3. **Padding** (`pad_input`, `get_padded_size` in [`padding_utils.py`](../vibrofm/models/padding_utils.py)). Zero-pads the bottom and right of the grid so that height and width divide `window_size × patch_size × 2^(stages−1)`. With 3 stages, 3×3 windows and patches `[1, 40]` / `[1, 1]`, that gives audio 10×1600 → **12×1920** and seismic 10×20 → **12×24**.
4. **PatchEmbed.** A strided `Conv2d` cuts the grid into non-overlapping patches and projects each patch to `time_freq_out_channels = 64`, followed by LayerNorm. Patch sizes are `[1, 40]` for audio and `[1, 1]` for seismic. Each token therefore covers one segment × 40 audio bins, or one segment × 1 seismic bin.
5. **Swin stages** (`time_freq_block_num: [2, 2, 4]`, built by `build_swin_stages` in `SwinModules.py`). Each block is window attention over 3×3 token windows. Blocks alternate between regular and shifted windows (shift = window // 2). `PatchMerging` after stages 1 and 2 halves the grid and doubles the width: 64 → 128 → 256.
6. **Modality feature.** The final token grid is flattened and a `Linear` maps it to `loc_out_channels = 256` (`mod_in_layers`).

### Locations and modalities

Inputs and parameters are nested `location → modality`. The backbone supports a **single location**, and MOD (Moving Object Detection) has one (`shake`, named after the Raspberry Shake sensor). Some names from the original code keep short forms: in `mod_in_layers`, `loc_out_channels` and `loc_mod_spectrum_len`, `loc` means location and `mod` means modality, not the MOD dataset. Parameter names keep the location level, for example `patch_embed.shake.audio`, so checkpoints from earlier runs still load. A config with more than one location raises an error when the model is built.

## Heads and the output object

`backbone(freq_inputs)` *always* returns a `BackboneOutput` ([`vibrofm/models/outputs.py`](../vibrofm/models/outputs.py)). Like a Hugging Face model output, it holds every result of the forward pass, and each consumer reads the field it needs:

| Field | Shape | What it is | Read by |
|---|---|---|---|
| `modality_features` | `{modality: [b, 256]}` | the encoder feature of each modality | FOCAL (through its own projection heads), `extract_embeddings` with a modality as `field` |
| `features` | `[b, 512]` | `modality_features` concatenated in `modality_names` order | k-nearest-neighbours (KNN) probe, embedding plots, SimCLR |
| `logits` | `[b, num_class]` | `class_layer(features)`, before softmax/sigmoid | finetune, supervised, test |

```python
out = backbone(freq_inputs)
out.logits.shape                  # [b, num_class]
framework.embeddings(out)         # what FOCAL trains on: its projection heads on out.modality_features
```

Every field is computed on every call. The class head is small and has no dropout, so this does *not* change any random draws or results. The projection heads of pretraining belong to the objective, not to the backbone: FOCAL's are `Linear(256, 256) → ReLU → Linear(256, 256)` per modality (`FOCAL.emb_dim`).

`class_layer` is a single `Linear(512, num_class)` when `SwinTransformer.pretrained_head: "linear"` (the default). With any other value it becomes an MLP: `Linear(512, fc_dim=512) → GELU → Linear(512, num_class)`.

The class head, and the projection heads of FOCAL and SimCLR, are built with **`MLP`** ([`vibrofm/models/mlp.py`](../vibrofm/models/mlp.py)): Linear layers with an activation between them. You choose the hidden sizes and the activation:

```python
from vibrofm.models import MLP

MLP(512, 7)                       # Linear(512, 7)
MLP(512, 7, hidden_dims=[512])    # Linear → GELU → Linear
MLP(256, 256, hidden_dims=[256], act=nn.ReLU)  # Linear → ReLU → Linear
```

`MLP` is an `nn.Sequential`, so its layers are numbered `0`, `1`, `2`, … and checkpoint names look like `class_layer.0.weight`.

`num_class` comes from the task/set config (`cfg.num_class`). It is **1 during pretraining**, so that class layer is just a placeholder and is skipped when a pretrained checkpoint is loaded for finetuning.

One parameter is built but **never used** on the forward path: `absolute_pos_embed`, used only when `APE: True` (absolute positional embedding).

## Shapes at a glance (MOD, batch `b`)

| Tensor | Seismic | Audio |
|---|---|---|
| time input (per modality) | `[b, 1, 10, 20]` | `[b, 1, 10, 1600]` |
| after FFT (model input) | `[b, 2, 10, 20]` | `[b, 2, 10, 1600]` |
| padded | `[b, 2, 12, 24]` | `[b, 2, 12, 1920]` |
| tokens after PatchEmbed | 12 × 24 tokens, 64 channels | 12 × 48 tokens, 64 channels |
| after stage 1 / 2 / 3 | 6×12×128 → 3×6×256 → 3×6×256 | 6×24×128 → 3×12×256 → 3×12×256 |
| modality feature | `[b, 256]` | `[b, 256]` |
| logits | `[b, num_class]` (from the concatenated `[b, 512]`) | |

## Config knobs (`SwinTransformer:` in the YAML)

| Key | Default | Meaning |
|---|---|---|
| `time_freq_out_channels` | 64 | token width after patch embedding (doubles at each merge) |
| `time_freq_head_num` | 4 | attention heads in every Swin block |
| `time_freq_block_num` | `[2, 2, 4]` per modality | blocks per stage (its length sets the number of stages) |
| `window_size` | `[3, 3]` per modality | attention window, in tokens (segments × frequency patches) |
| `patch_size.freq` | audio `[1, 40]`, seismic `[1, 1]` | patch height (segments) × width (bins) |
| `in_stride` | 1 | bins folded into channels before patching |
| `loc_out_channels` | 256 | modality feature size |
| `dropout_ratio`, `attn_drop_rate`, `drop_path_rate` | 0.2, 0.2, 0.1 | regularization (stochastic depth rises linearly across blocks) |
| `APE` | `False` | absolute positional embedding |
| `pretrained_head`, `fc_dim` | `"linear"`, 512 | classification head type |
| `optimizer`, `lr_scheduler`, `fixed_augmenters` | — | used only by **supervised** training |

Related top-level keys: `modality_names`, `location_names`, `num_segments`, `loc_mod_in_freq_channels` (2 = real + imaginary), `loc_mod_spectrum_len`, and `FOCAL.emb_dim` (projector output size).

---

**Next:** [Objectives](objectives.md) · [Data](data.md) · [Framework overview](framework.md)
