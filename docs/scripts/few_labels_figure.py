"""Make the figure of notebook 3, section 3.5.2: test accuracy with few labels, VibroFM against training from scratch.

    python docs/scripts/few_labels_figure.py

Writes docs/assets/tutorial/few_labels.png: one bar chart per site, at 5, 10, 25 and 100% of the labeled training
windows. Both models learn from the same windows: `label_ratio` picks them at random after `set_seed(seed)`.

- VibroFM: the reference encoder, frozen, and a new class layer per site (the table of section 3.5.1).
- From scratch: the whole Swin Transformer (`SupervisedTrainer`, `learn_framework="no"`), with the same number of
  optimizer steps at every share: 150 epochs of all the labeled windows (4,950 steps at ICT, 3,450 at the Field
  site). The model after the last step is tested.

Below 100%, each number is the mean of 3 random picks (seeds 0, 1 and 2). The figure is drawn at 100 pixels per
inch, like notebook 1's, so it shows smaller than the page width.
"""

import io
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))  # works without pip install

from vibrofm.utils.plot_style import GRAY, use_plot_style  # noqa: E402

SHARES = ["5%", "10%", "25%", "100%"]
ACCURACY = {  # test accuracy at each share
    "ICT 2024": {"VibroFM": [0.80, 0.85, 0.88, 0.90], "From scratch": [0.30, 0.33, 0.34, 0.82]},
    "Field site 2026": {"VibroFM": [0.88, 0.91, 0.92, 0.93], "From scratch": [0.57, 0.60, 0.66, 0.75]},
}
COLORS = {"VibroFM": "#0d9488", "From scratch": GRAY}
OUT = REPO / "docs/assets/tutorial/few_labels.png"


def main():
    use_plot_style()
    x = np.arange(len(SHARES))
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 3.2), sharey=True)
    for ax, (site, models) in zip(axes, ACCURACY.items()):
        for i, (model, values) in enumerate(models.items()):
            ax.bar(x + (i - 0.5) * 0.4, values, width=0.37, color=COLORS[model], label=model)
        ax.set_xticks(x, SHARES)
        ax.set_xlabel("labels used")
        ax.set_title(site)
    axes[0].set_ylabel("test accuracy")
    axes[0].set_ylim(0, 1)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1))

    buf = io.BytesIO()
    fig.savefig(buf, dpi=100, format="png", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    Image.open(buf).convert("RGB").quantize(256).save(OUT, optimize=True)
    print("wrote", OUT.relative_to(REPO))


if __name__ == "__main__":
    main()
