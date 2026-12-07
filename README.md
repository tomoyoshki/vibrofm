# VibroFM

Multi-modal vibration and audio classification framework, with **FOCAL** pretraining and finetuning and a Swin (shifted-window) Transformer backbone. FOCAL is the contrastive learning method of *FOCAL: Contrastive Learning for Multimodal Time-Series Sensing Signals in Factorized Orthogonal Latent Space* (NeurIPS 2023).

## Overview

VibroFM classifies vehicles from multi-modal sensor data (seismic + acoustic). It uses a FOCAL contrastive pretraining stage that learns shared and private feature spaces for each modality, followed by supervised finetuning for vehicle classification.

**Key capabilities:**

- Multi-modal fusion of seismic and acoustic sensor streams
- FOCAL contrastive pretraining with modality-shared and modality-private representations
- Swin Transformer backbone for spatial-temporal pattern extraction
- Data augmentation in time and frequency domains (permutation, warp, phase shift, etc.)
- Transfer learning across collection sites
- Usable as a Python package: config, data, models, objectives, and training engine can be called from notebooks

**Tutorial:** start with [docs/](docs/README.md) and the four hands-on [notebooks/](notebooks/): look at the data,
pretrain, finetune and test, then plug in your own encoder and objective. Appendices 1 to 3 (notebooks) and the docs' "Under the hood" pages hold the details.
The docs also build into a website with guides for adding a backbone or a self-supervised objective and an
API reference: `pip install -e ".[docs]"`, then `just docs` (or `mkdocs serve`).

## Installation

```bash
git clone https://github.com/tomoyoshki/vibrofm.git
cd vibrofm
conda create -n vibrofm python=3.10
conda activate vibrofm
pip install -r requirements.txt
pip install -e .   # optional: import vibrofm from anywhere (e.g. notebooks/)
```

Requires a CUDA-capable GPU.

Optionally install [just](https://github.com/casey/just) for the short `just` commands below.

## Data


Download the datasets and the reference weights from [Box](https://uofi.box.com/s/63zoq1j7b4vysxrshtt9pfon3r3gwc11). Each data archive unpacks into its own folder. Unzip the ones you need into one folder, for example `/your/data`:

| Archive | Size | Contents | Needed for |
|---|---|---|---|
| `MOD.zip` | 2.6 GB | `MOD/`: 39,609 windows and the four index files | pretraining, finetuning on `mod`; notebooks 2 and 4, Appendices 2 and 3 |
| `2024-03-29-ICT.zip` | 6.0 GB | `2024-03-29-ICT/`: 90,170 windows (`samples/`) and `indices/` | `ict2024`; notebook 3 |
| `2026-04-14-Field-Site.zip` | 3.8 GB | `2026-04-14-Field-Site/`: 57,520 windows (`samples/`) and `indices/` | `field2026`; notebook 3, Appendix 1 |
| `2024-03-29-ICT_raw.zip` | 3.1 GB | `2024-03-29-ICT/raw/`: the raw Parquet recordings | optional: rebuilding the ICT windows |
| `2026-04-14-Field-Site_raw.zip` | 1.6 GB | `2026-04-14-Field-Site/raw/`: the raw Parquet recordings | Appendix 1; rebuilding the Field site windows |

The same folder holds `reference_weights.zip` (0.5 GB): the pretrained encoder, four short pretraining snapshots for notebook 2, and the finetuned models. Unzip it at the root of the repository, not in your data folder. It creates `weights/MOD_SwinTransformer/exp0_contrastive_FOCAL-reference/`, which notebooks 2 and 3 and `-tag=reference` use (see [docs/engine.md](docs/engine.md#reference-pretrained-weights)).

### Supported Datasets

| Dataset | Tag | Vehicle Classes |
|---------|-----|-----------------|
| MOD, Moving Object Detection (pretraining) | `mod` | Polaris, Warhog, Truck, motor, tesla, mustang, walk |
| ICT 2024 (finetuning) | `ict2024` | Mercedes-Benz GLE 350, Mazda MX-5 Miata, Mazda CX-30, Ford Mustang |
| Field site 2026 (finetuning) | `field2026` | wagoneer, kona |

### Data Setup

After unzipping, point the index files and the config at your folder:

1. **Index files** — Each line of an index file is the absolute path of one window, starting with `/path/to/`, for example `/path/to/MOD/individual_time_samples/tesla_rs3_978.pt`. Replace that start with your folder:
   ```bash
   cd /your/data
   sed -i 's#^/path/to/#/your/data/#' MOD/*_index.txt */indices/*.txt   # macOS: sed -i '' ...
   ```

2. **Dataset config** — The paths in `data/MOD.yaml` are placeholders. Put yours in `data/MOD.local.yaml`, which overrides it and is not tracked by git:
   ```yaml
   pretrain_index_file: /your/data/MOD/pretrain_index.txt
   vehicle_classification:
     default:
       train_index_file: /your/data/MOD/train_index.txt
       val_index_file: /your/data/MOD/val_index.txt
       test_index_file: /your/data/MOD/test_index.txt
     mod:
       train_index_file: /your/data/MOD/train_index.txt
       val_index_file: /your/data/MOD/val_index.txt
       test_index_file: /your/data/MOD/test_index.txt
     ict2024:
       train_index_file: /your/data/2024-03-29-ICT/indices/train_index.txt
       val_index_file: /your/data/2024-03-29-ICT/indices/val_index.txt
       test_index_file: /your/data/2024-03-29-ICT/indices/val_index.txt   # the test split reuses val
     field2026:
       train_index_file: /your/data/2026-04-14-Field-Site/indices/train_index.txt
       val_index_file: /your/data/2026-04-14-Field-Site/indices/val_index.txt
       test_index_file: /your/data/2026-04-14-Field-Site/indices/test_index.txt
       raw_dir: /your/data/2026-04-14-Field-Site/raw   # Appendix 1 only
   ```

3. **Optional: rebuild the ICT 2024 and Field site 2026 windows** from the raw recordings (see [docs/datasets.md](docs/datasets.md#from-raw-files-to-training-samples)). The archives already hold them; this writes the windows and index files into `samples/` and `indices/` again, replacing the downloaded ones:
   ```bash
   python -m vibrofm.data.preprocess -raw=/your/data/2024-03-29-ICT/raw -out=/your/data/2024-03-29-ICT -train_runs 1 3 5 7 -val_runs 0 2 4 6
   python -m vibrofm.data.preprocess -raw=/your/data/2026-04-14-Field-Site/raw -out=/your/data/2026-04-14-Field-Site -train_runs 0 1 2 6 7 8 -test_runs 3 4 5 9 10 -train_minutes 10 -val_minutes 5
   ```

## Training

Run from the repository root. The GPU number defaults to 0; only single-GPU training is currently supported.

```bash
python -m vibrofm.train -stage=pretrain -gpu=0
python -m vibrofm.train -stage=finetune -finetune_set=ict2024
python -m vibrofm.test  -stage=finetune -finetune_set=ict2024
```

Useful flags: `-epochs=N` (override the YAML epoch count, e.g. for a quick run), `-batch_size=N`, `-seed=N`,
`-workers=N`, `-model_weight=<run folder>`, `-tag=reference` (start from the reference encoder), `-balanced_sample=true` (finetuning: draw every class equally often). The `just` recipes below wrap the same commands.
The same steps are available from Python; see [docs/engine.md](docs/engine.md).

### `just` recipes

Run `just` with no arguments to list them.

| Recipe | Runs |
|---|---|
| `just pretrain [gpu] [flags]` | `python -m vibrofm.train -stage=pretrain` |
| `just finetune [set] [gpu] [flags]` | `python -m vibrofm.train -stage=finetune` on a set: `mod` (default), `ict2024` or `field2026` |
| `just test [set] [gpu] [flags]` | `python -m vibrofm.test -stage=finetune` on the same sets |
| `just preprocess <raw> <out>` | `python -m vibrofm.data.preprocess`: raw Parquet recordings → `.pt` windows and index files |
| `just docs [port]` | `mkdocs serve`: the docs at http://127.0.0.1:8000 (on a remote server, forward the port) |
| `just docs-server [port]` | `mkdocs serve -a 0.0.0.0:8000`: the docs for other machines on the network, at `http://<server>:8000` |

Extra flags go after the set and the GPU number. For example, on GPU 1, pretrain with a smaller batch, or finetune and test ICT 2024 from the reference encoder (`-tag=reference`) and save a t-SNE plot (`-tsne=true`):

```bash
just pretrain 1 -batch_size=128
just finetune ict2024 1 -tag=reference -epochs=10
just test ict2024 1 -tag=reference -tsne=true
```

## Model Architecture

The backbone is a **Swin Transformer** (`vibrofm/models/SwinTransformer.py`). Pretrained weights are stored under `weights/` and the latest checkpoint is loaded automatically:

```
weights/
└── MOD_SwinTransformer/
    ├── exp0_contrastive_FOCAL/
    ├── exp..._contrastive_FOCAL/
    └── exp[LATEST]_contrastive_FOCAL/
```

To load a specific run, pass its folder with `-model_weight=<path to expN_... folder>`; otherwise the latest run is used.
See [docs/models.md](docs/models.md) for the architecture.

## Project Structure

```
vibrofm/
├── vibrofm/
│   ├── config.py              # load_config(): run options + data/<dataset>.yaml -> cfg
│   ├── data/                  # raw-file preprocessing, datasets, dataloaders, Augmenter (time-domain augmentation -> FFT -> frequency-domain augmentation)
│   │   └── augmenters/        # individual time/frequency augmenters
│   ├── models/                # SwinTransformer backbone and building blocks
│   ├── objectives/            # FOCAL framework and loss
│   ├── engine/                # trainers, evaluation, checkpoints, experiment folders
│   ├── utils/                 # seeding, logging, tensor helpers
│   ├── cli.py                 # command-line flags
│   ├── train.py               # training entry point (python -m vibrofm.train)
│   └── test.py                # evaluation entry point (python -m vibrofm.test)
├── data/                      # dataset YAML configs
├── docs/                      # tutorial: data, framework, models, objectives, engine, guides, API reference
├── notebooks/                 # hands-on tutorial notebooks 1 to 4
│   └── appendix/              # Appendices 1 to 3: the details
├── mkdocs.yml                 # documentation website (mkdocs serve)
└── weights/                   # saved model checkpoints (created by training)
```

## Citation

If you use VibroFM or FOCAL, please cite:

```bibtex
@article{liu2023focal,
  title={Focal: Contrastive learning for multimodal time-series sensing signals in factorized orthogonal latent space},
  author={Liu, Shengzhong and Kimura, Tomoyoshi and Liu, Dongxin and Wang, Ruijie and Li, Jinyang and Diggavi, Suhas and Srivastava, Mani and Abdelzaher, Tarek},
  journal={Advances in Neural Information Processing Systems},
  volume={36},
  pages={47309--47338},
  year={2023}
}

@inproceedings{kimura2024vibrofm,
  title={Vibrofm: Towards micro foundation models for robust multimodal iot sensing},
  author={Kimura, Tomoyoshi and Li, Jinyang and Wang, Tianshi and Chen, Yizhuo and Wang, Ruijie and Kara, Denizhan and Wigness, Maggie and Bhattacharyya, Joydeep and Srivatsa, Mudhakar and Liu, Shengzhong and others},
  booktitle={2024 IEEE 21st International Conference on Mobile Ad-Hoc and Smart Systems (MASS)},
  pages={10--18},
  year={2024},
  organization={IEEE}
}
```
