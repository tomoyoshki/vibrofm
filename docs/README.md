# VibroFM tutorial

VibroFM learns to recognize vehicles from the vibrations they make. This tutorial explains the idea and lets you run it: look at the data, pretrain an encoder without labels, then train a small classifier on top.

**The running example: sensing vehicles by vibration.** These pages use one demonstration throughout: telling vehicles apart by the vibrations they make. Each sensor node records the ground vibration (a geophone) and the sound (a microphone) of passing vehicles. The encoder is pretrained on MOD (Moving Object Detection) and then adapted to two other deployments, ICT 2024 and Field site 2026.

The examples use **MOD**, a vehicle dataset of co-located seismic and acoustic recordings, and **FOCAL**, the contrastive pretraining method of *FOCAL: Contrastive Learning for Multimodal Time-Series Sensing Signals in Factorized Orthogonal Latent Space* (NeurIPS 2023).

## What you will learn

By the end you will be able to:

1. **explain the idea:** pretrain one encoder on unlabeled seismic and acoustic recordings, then adapt it to a new site or task by training only a small head;
2. **say why it suits sensing systems:** the encoder is pretrained once and shared, and adapting it to a new site trains a few thousand parameters instead of millions;
3. **run it:** look at the data, pretrain, finetune and test at two new sites, and see what the encoder learned;
4. **know where to plug in** your own data, model or objective.

## The tutorial

Four notebooks, in order, in [`notebooks/`](../notebooks/):

| Notebook | What you do | Run time (one GPU) |
|---|---|---|
| [1. Data](../notebooks/01_data.ipynb) | the datasets in one table, the two sites and their vehicles, a raw recording, how it is cut into windows, and what the model sees | nothing to run |
| [2. Pretrain](../notebooks/02_pretrain.ipynb) | the data and its augmented views (with the augmentations VibroFM provides), the encoder and its size per sensor, FOCAL and the trainer (one iteration, then 150 batches and a KNN check), and what pretraining learned: a KNN check and t-SNE of encoders trained for 10 to 500 batches and in full | under 2 min |
| [3. Finetune and test](../notebooks/03_finetune_and_test.ipynb) | train a small head on the frozen reference encoder (one iteration, then one epoch), then test the saved heads of ICT 2024 and Field site 2026, how few labels a head needs (against a model trained from scratch), and size and speed on a Raspberry Pi | under 1 min |
| [4. Make it your own](../notebooks/04_make_it_your_own.ipynb) | FOCAL's framework code, a second method (SimCLR, framework and loss) and your own encoder (a small CNN), fully implemented; register them, and pretrain the CNN with both methods for 10 batches | under 1 min |

## Quickstart

### 1. Environment

```bash
conda create -n vibrofm python=3.10
conda activate vibrofm
pip install -r requirements.txt
pip install -e .   # so `import vibrofm` works from any folder
```

A **CUDA GPU** is expected. Use `gpu="cpu"` / `-gpu=cpu` for CPU-only experiments (*slow*).

### 2. Data

**Download the datasets** (see the main [README](../README.md#data)), then point the index files and `data/MOD.local.yaml` at your copy. See [data.md](data.md#2-index-files-and-the-dataset-yaml) for what each YAML key means.

### 3. Run it from the command line

The notebooks' steps, with the [`just`](../README.md#just-recipes) recipes (each one prints the `python -m vibrofm...` command it runs):

```bash
just pretrain 0 -batch_size=128 -epochs=1
just finetune ict2024 0 -tag=reference -epochs=10
just test ict2024 0 -tag=reference -tsne=true
```

`-tag=reference` starts from the [reference encoder](engine.md#reference-pretrained-weights), which was pretrained in full (6000 epochs). If a shared GPU runs out of memory, **lower `-batch_size`**.

## Under the hood

None of this is needed for the tutorial. It is here for when you want the details or want to build on the code.

| Page | What it covers |
|---|---|
| [Framework overview](framework.md) | The big picture: data → model → objective → engine, the three stages, configuration, outputs on disk |
| [Data](data.md) | Sample format, index files, datasets and parsers, the sequence sampler, the fast Fourier transform (FFT) and augmentations |
| [Datasets](datasets.md) | The ICT (Illinois Center for Transportation) and Field site 2026 deployments: the ICT node map, runs, example signals and spectrograms, raw file format, and turning raw files into windows |
| [Models](models.md) | The Swin (shifted-window) Transformer backbone, shapes at every step, heads and forward modes |
| [Objectives](objectives.md) | FOCAL pretraining (shared/private spaces, the four loss terms), the k-nearest-neighbours (KNN) probe, finetuning losses |
| [Engine](engine.md) | Trainers, evaluation, checkpoints and experiment folders, the command line, how to extend |
| [Appendix 1. Bring your own data](../notebooks/appendix/A1_bring_your_own_data.ipynb) | Notebook: turn raw Parquet recordings into `.pt` windows and index files (Field site 2026) |
| [Appendix 2. Data pipeline](../notebooks/appendix/A2_data_pipeline.ipynb) | Notebook: load samples, the `Augmenter` and each augmentation, pretraining batches, and the code behind notebook 1's figures |
| [Appendix 3. Pretraining in detail](../notebooks/appendix/A3_pretraining_in_detail.ipynb) | Notebook: the FOCAL components, a full training step with the update, a short run, and what the checkpoint holds |
| [Add a backbone](guides/new_backbone.md) | Guide: write, register and train a new backbone (worked example: a small convolutional network) |
| [Add a self-supervised objective](guides/new_objective.md) | Guide: write, register and train a new pretraining objective (worked example: SimCLR) |
| [API reference](api/index.md) | The main classes at a glance, and reference pages generated from the docstrings |

## Building this documentation as a website

The pages are **plain Markdown**, readable on GitHub. They also build into a website with [MkDocs](https://www.mkdocs.org/) (Material theme), which adds search, rendered notebooks and the API reference:

```bash
pip install -e ".[docs]"
just docs           # preview at http://127.0.0.1:8000 (mkdocs serve)
just docs-server    # for other machines, at http://<server>:8000
mkdocs build        # static site in site/
```

On a remote server, either forward the port (`ssh -L 8000:localhost:8000 <server>`, or let VS Code forward it) and run `just docs`, or run `just docs-server`, which anyone who can reach the server's port 8000 can open. Both take another port as an argument, e.g. `just docs-server 8080`.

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
