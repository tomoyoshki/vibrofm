"""Make the figure for docs/data.md: one MOD window, as it is stored on disk.

    python docs/scripts/data_figures.py

Writes docs/assets/data/mod_window.png: the seismic and acoustic signals of one 2 s window.
The window is a loud one (90th percentile of acoustic RMS, so the microphone does not clip)
of one recording in MOD's training split.
"""

import argparse
import io
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))  # works without pip install

from vibrofm import load_config  # noqa: E402
from vibrofm.utils.plot_style import ACOUSTIC, SEISMIC, use_plot_style  # noqa: E402

MODALITIES = [("seismic", "seismic", 100, SEISMIC), ("audio", "acoustic", 8000, ACOUSTIC)]  # key, label, Hz, color


def loud_window(index_file, recording, quantile=0.9):
    """(path, sample) of the window of `recording` at the given quantile of acoustic RMS."""
    paths = [line.strip() for line in open(index_file) if Path(line.strip()).name.startswith(recording + "_")]
    if not paths:
        raise ValueError(f"no window of {recording!r} in {index_file}")

    def rms(path):
        audio = torch.load(path)["data"]["shake"]["audio"].double()
        return (audio - audio.mean()).pow(2).mean().item()

    ranked = sorted(paths, key=rms)
    path = ranked[int(quantile * (len(ranked) - 1))]
    return path, torch.load(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--recording", default="mustang0528_rs3", help="MOD recording to take the window from.")
    parser.add_argument("--out", type=Path, default=REPO / "docs/assets/data/mod_window.png")
    args = parser.parse_args()

    task = load_config("MOD", gpu="cpu").dataset_config["vehicle_classification"]
    path, sample = loud_window(task["mod"]["train_index_file"], args.recording)
    vehicle = task["class_names"][int(sample["label"])]
    print(f"{Path(path).name}: {vehicle}")

    use_plot_style()
    fig, axes = plt.subplots(2, 1, figsize=(8, 3.6), sharex=True)
    for ax, (key, label, rate, color) in zip(axes, MODALITIES):
        x = sample["data"]["shake"][key].reshape(-1).numpy()  # [1, 10, L] -> segments back to back
        x = x - x.mean()  # the geophone has a large constant offset
        ax.plot(np.arange(x.size) / rate, x, lw=0.5 if key == "audio" else 1.1, color=color)
        ax.set_title(label)
        ax.set_ylabel("counts")
        ax.yaxis.set_major_formatter("{x:,.0f}")
    axes[-1].set_xlim(0, 2)
    axes[-1].set_xlabel("time [s]")
    fig.align_ylabels()
    fig.tight_layout()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    fig.savefig(buf, dpi=200, format="png")
    plt.close(fig)
    Image.open(buf).convert("RGB").quantize(256).save(args.out, optimize=True)  # 256 colours: smaller file
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
