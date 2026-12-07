"""Make the diagrams of notebooks 02, 03 and 04.

    python docs/scripts/diagrams.py

Writes two files per diagram to docs/assets/tutorial/:

- `<name>.svg`, for the website: docs/hooks.py puts it into the page, where docs/stylesheets/extra.css gives it the
  page's font and the colors of the light or dark theme.
- `<name>.png`, the same diagram in the light theme, drawn by Chrome at its display width (`display`: 800 pixels
  for the diagrams of notebooks 02 and 03, 640 for `distorted_copies`). The notebooks embed it, so GitHub and Jupyter show it.

It also draws `augmented_views.png` for notebook 02: the same window and two augmentations of it, as the seismic
signal and the acoustic picture (a plain figure, no SVG).

After a change, embed the new PNG files in the notebooks again. The website swaps a picture for its SVG only if the
embedded PNG and the one in docs/assets are the same file.

The pictures in the diagrams are the MOD window of notebook 1 (cyan box) and two real augmented views of it.
"""

import argparse
import base64
import io
import subprocess
import sys
import tempfile
from pathlib import Path

import matplotlib
import numpy as np
import torch
from PIL import Image

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))  # works without pip install

from vibrofm import Augmenter, load_config, set_seed  # noqa: E402

WINDOW = "mustang0528_rs3_165.pt"  # the window in the cyan box
VIEWS = {"shuffled": ("permutation", 41), "reversed": ("horizontal_flip", 32)}  # augmentation, and a seed that draws it
EXAMPLES = [("pieces shuffled", "permutation"), ("time reversed", "horizontal_flip")]  # augmented_views.png
WIDTH = 800  # the website's text column, in pixels


# ------------------------------------------------------------------ pictures
def load_window():
    """{modality: [1, segments, samples]} of the MOD window WINDOW."""
    task = load_config("MOD", stage="finetune", finetune_set="mod", gpu="cpu", progress=False).dataset_config["vehicle_classification"]
    files = [f for key in ("train_index_file", "test_index_file") for f in open(task["mod"][key]).read().split()]
    return torch.load(next(f for f in files if Path(f).name == WINDOW))["data"]["shake"]


def picture(freq):
    """log10(1 + |FFT|) of one window, [frequency, piece], without 0 Hz and the mirrored half."""
    magnitude = freq[0].pow(2).sum(0).sqrt().numpy()
    return np.log10(magnitude[:, 1:magnitude.shape[-1] // 2] + 1).T


def window_pictures():
    """{"window" | "shuffled" | "reversed": {modality: [frequency, time] magnitudes}}."""
    data = load_window()
    augmenter = Augmenter(load_config("MOD", stage="pretrain", gpu="cpu", progress=False, batch_size=4))

    def run(mode):
        out = augmenter.forward(mode, {"shake": {m: x[None].float().clone() for m, x in data.items()}})
        out = out[0] if isinstance(out, tuple) else out
        magnitude = {m: x[0].pow(2).sum(0).sqrt().numpy() for m, x in out["shake"].items()}
        return {m: np.log10(x[:, 1:x.shape[-1] // 2] + 1).T for m, x in magnitude.items()}

    pictures = {"window": run("no")}
    for name, (augmentation, seed) in VIEWS.items():
        np.random.seed(seed)
        drawn = augmenter.aug_names[np.random.randint(len(augmenter.aug_names))]
        assert drawn == augmentation, f"seed {seed} draws {drawn}, not {augmentation}"
        set_seed(seed)
        pictures[name] = run("random")
    return pictures


def data_uri(values, like):
    """The picture as a PNG data URI, with the color range of `like`."""
    low, high = like.min(), like.max()
    rgb = matplotlib.colormaps["magma"](np.clip((values - low) / (high - low), 0, 1))[::-1, :, :3]
    image = Image.fromarray((rgb * 255).round().astype("uint8"))
    few_rows = len(values) < 50  # seismic: keep its squares sharp; acoustic: average its many rows
    image = image.resize((480, 360), Image.Resampling.NEAREST if few_rows else Image.Resampling.BOX)
    buffer = io.BytesIO()
    image.quantize(128).save(buffer, "PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


# ------------------------------------------------------------------ shapes
class Diagram:
    """Collects the shapes of one SVG."""

    def __init__(self, name, height, pictures, left=0, display=0.8, width=WIDTH):
        """`display`: shown width, as a share of the 800-pixel text column (the PNG is drawn that wide too).
        `width`: the drawing's width in units; more than 800 draws it smaller, with `left` centering it."""
        self.name, self.height, self.pictures, self.left, self.parts = name, height, pictures, left, []
        self.display, self.width = display, width

    def picture(self, which, modality, x, y, w, h):
        uri = data_uri(self.pictures[which][modality], self.pictures["window"][modality])
        self.parts.append(f'<image href="{uri}" x="{x}" y="{y}" width="{w}" height="{h}" preserveAspectRatio="none"/>')

    def text(self, x, y, text, style=""):
        self.parts.append(f'<text x="{x}" y="{y}" class="{style}">{text}</text>')

    def lines(self, x, y, lines, style="", step=23):
        for i, line in enumerate(lines):
            self.text(x, y + (i - (len(lines) - 1) / 2) * step, line, style)

    def rect(self, x, y, w, h, kind, radius=0):
        self.parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{radius}" class="d-{kind}"/>')

    def box(self, x, y, w, h, text, kind):
        self.rect(x, y, w, h, kind, radius=8)
        self.text(x + w / 2, y + h / 2, text, "d-bold")

    def arrow(self, x1, y1, x2, y2, both=False, dashed=False):
        start = f' marker-start="url(#{self.name}-tip)"' if both else ""
        kind = "d-arrow d-arrow-dash" if dashed else "d-arrow"
        self.parts.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" class="{kind}" marker-end="url(#{self.name}-tip)"{start}/>')

    def line(self, x1, y1, x2, y2, kind):
        self.parts.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" class="d-{kind}"/>')

    def circle(self, x, y, r, kind):
        self.parts.append(f'<circle cx="{x}" cy="{y}" r="{r}" class="d-{kind}"/>')

    def path(self, d, kind):
        self.parts.append(f'<path d="{d}" class="d-{kind}"/>')

    def dashes(self, x, y1, y2):
        self.parts.append(f'<line x1="{x}" y1="{y1}" x2="{x}" y2="{y2}" class="d-dash"/>')

    def svg(self):
        tip = (f'<defs><marker id="{self.name}-tip" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="8" markerHeight="8" '
               'markerUnits="userSpaceOnUse" orient="auto-start-reverse"><path d="M0 0.6L8 4L0 7.4z" class="d-tip"/></marker></defs>')
        head = (f'<svg xmlns="http://www.w3.org/2000/svg" class="diagram" viewBox="{self.left} 0 {self.width} {self.height}" '
                f'style="width: {self.display * 100:g}%" role="img">')
        return "\n".join([head, tip, *self.parts, "</svg>"]) + "\n"


# ------------------------------------------------------------------ the four diagrams
def architecture(pictures):
    """The encoder that pretraining trains: one branch per sensor, then the joined features. No head: that comes in notebook 03."""
    d = Diagram("architecture", 272, pictures, left=-160, display=1.0)  # 480 units wide, so this centers it
    for y, modality, name in ((8, "seismic", "seismic"), (148, "audio", "acoustic")):
        d.picture("window", modality, 0, y, 140, 92)
        d.arrow(152, y + 46, 186, y + 46)
        d.box(196, y + 10, 160, 72, f"{name} branch", name)
    d.arrow(366, 58, 432, 96)
    d.arrow(366, 190, 432, 152)
    d.rect(444, 58, 36, 66, "seismic")
    d.rect(444, 124, 36, 66, "acoustic")
    d.text(462, 212, "features", "d-small")
    d.text(276, 258, "the encoder, pretrained here without labels", "d-small")
    return d


def distorted_copies(pictures):
    d = Diagram("distorted_copies", 206, pictures)
    for i, (which, caption) in enumerate((("window", "one window"), ("shuffled", "pieces shuffled"), ("reversed", "time reversed"))):
        d.picture(which, "audio", i * 276, 0, 248, 168)
        d.text(124 + i * 276, 190, caption)
    return d


def focal(pictures):
    d = Diagram("focal", 364, pictures, display=1.0)
    views = [("shuffled", "augmented view 1", dict(picture=0, shared=122, private=250)),
             ("reversed", "augmented view 2", dict(picture=696, shared=574, private=446))]
    for y, modality, name in ((72, "seismic", "seismic"), (250, "audio", "acoustic")):
        for which, _, x in views:
            d.picture(which, modality, x["picture"], y, 104, 72)
            d.text(x["picture"] + 52, y - 16, name, "d-small")
            d.box(x["shared"], y, 104, 72, "shared", "shared")
            d.box(x["private"], y, 104, 72, "private", name)
        d.arrow(362, y + 36, 438, y + 36, both=True)  # the private halves, across the views
        for x in (238, 562):
            d.dashes(x, y - 8, y + 80)
    d.lines(400, 197, ["private:", "cross-view", "alignment"])
    for x, side in ((174, "start"), (626, "end")):  # the shared halves, across the sensors
        d.arrow(x, 152, x, 242, both=True)
        d.lines(x + (12 if side == "start" else -12), 197, ["shared:", "cross-modal", "alignment"], f"d-{side}")
    for x, (_, title, _) in zip((177, 623), views):
        d.text(x, 14, title, "d-bold")
    for x in (238, 562):
        d.text(x, 348, "kept apart", "d-small")
    return d


def one_encoder_two_heads(pictures):
    d = Diagram("one_encoder_two_heads", 246, pictures, left=-102, display=1.0, width=1000)  # full width, centered
    d.picture("window", "seismic", 0, 40, 112, 76)
    d.picture("window", "audio", 0, 126, 112, 76)
    d.arrow(124, 121, 160, 121)
    d.box(170, 76, 150, 90, "encoder", "shared")
    d.text(245, 188, "shared, frozen", "d-small")
    heads = [(56, "ICT head", ["Mercedes-Benz GLE 350", "Mazda MX-5 Miata", "Mazda CX-30", "Ford Mustang"]),
             (196, "Field site head", ["wagoneer", "kona"])]
    for y, name, vehicles in heads:
        bend = -14 if y < 121 else 14
        d.arrow(330, 121 + bend, 398, y - 0.4 * bend)
        d.box(410, y - 34, 150, 68, name, "head")
        d.arrow(570, y, 598, y)
        d.lines(608, y, vehicles, "d-start", step=24)
    return d


# ------------------------------------------------------------------ notebook 4: plug in your own (no text)
CARD = 84  # an icon card of the choices below a slot


def icon_cnn(d, x, y):
    """Three stacks of feature maps, smaller from left to right."""
    for dx, w, h in ((12, 20, 50), (40, 16, 38), (64, 12, 26)):
        top = y + CARD / 2 - h / 2
        d.rect(x + dx + 4, top - 4, w, h, "shared", radius=2)
        d.rect(x + dx, top, w, h, "shared", radius=2)


def icon_transformer(d, x, y):
    """A row of tokens, with attention arcs between them."""
    for a, b, h in ((0, 4, 34), (1, 3, 20), (0, 2, 16), (2, 4, 16)):
        ax, bx = x + 17 + a * 13, x + 17 + b * 13
        d.path(f"M{ax} {y + 54} Q{(ax + bx) / 2} {y + 54 - 2 * h} {bx} {y + 54}", "line-shared")
    for i in range(5):
        d.rect(x + 12 + i * 13, y + 56, 10, 10, "shared", radius=1)


def icon_swin(d, x, y):
    """Patches in windows, and the shifted windows (dashed)."""
    x0, y0, s = x + 14, y + 14, 56
    d.rect(x0, y0, s, s, "shared")
    for k in (14, 42):
        d.line(x0 + k, y0, x0 + k, y0 + s, "line-muted")
        d.line(x0, y0 + k, x0 + s, y0 + k, "line-muted")
    d.line(x0 + 28, y0, x0 + 28, y0 + s, "line-shared")
    d.line(x0, y0 + 28, x0 + s, y0 + 28, "line-shared")
    d.rect(x0 + 14, y0 + 14, 28, 28, "empty")


def icon_plus(d, x, y):
    """Your own."""
    c = CARD / 2
    d.line(x + c, y + c - 16, x + c, y + c + 16, "plus")
    d.line(x + c - 16, y + c, x + c + 16, y + c, "plus")


def icon_focal(d, x, y):
    """Shared halves aligned across the sensors; private halves kept apart from them."""
    for top, private in ((y + 12, "seismic"), (y + 52, "acoustic")):
        d.rect(x + 14, top, 20, 20, "shared", radius=3)
        d.rect(x + 50, top, 20, 20, private, radius=3)
    d.arrow(x + 24, y + 33, x + 24, y + 51, both=True)
    d.line(x + 42, y + 8, x + 42, y + 76, "empty")


def icon_contrastive(d, x, y):
    """A positive pair pulled together, other windows pushed away."""
    cx, cy = x + CARD / 2, y + CARD / 2
    d.circle(cx, cy, 36, "card")
    d.line(cx - 6, cy, cx + 6, cy, "line-shared")
    d.circle(cx - 7, cy, 4.5, "dot-shared")
    d.circle(cx + 7, cy, 4.5, "dot-shared")
    for sx, sy in ((-1, -1), (1, -1), (-1, 1), (1, 1)):
        d.circle(cx + sx * 15, cy + sy * 15, 3.5, "dot-muted")
        d.line(cx + sx * 19, cy + sy * 19, cx + sx * 27, cy + sy * 27, "line-muted")


def icon_masked(d, x, y):
    """Some pieces hidden, then filled in."""
    for i in range(5):
        hidden = i in (1, 3)
        d.rect(x + 12 + i * 13, y + 16, 11, 11, "empty" if hidden else "shared", radius=1)
        d.rect(x + 12 + i * 13, y + 57, 11, 11, "shared", radius=1)
    d.arrow(x + CARD / 2, y + 32, x + CARD / 2, y + 51)


def tray(d, x, y, icons):
    """Cards of interchangeable choices, each with a dashed arrow up into the slot above."""
    for i, icon in enumerate(icons):
        cx = x + i * (CARD + 12)
        d.rect(cx, y, CARD, CARD, "card" if icon is not icon_plus else "slot", radius=10)
        icon(d, cx, y)
        d.arrow(cx + CARD / 2, y - 4, cx + CARD / 2, y - 32, dashed=True)


def your_encoder(pictures):
    """Any encoder fits the slot: the same two pictures in, the same embeddings out."""
    d = Diagram("your_encoder", 272, pictures, left=-22, display=1.0)
    d.picture("window", "seismic", 0, 30, 100, 46)
    d.picture("window", "audio", 0, 84, 100, 46)
    d.arrow(110, 53, 240, 68)
    d.arrow(110, 107, 240, 92)
    d.rect(250, 20, 300, 120, "slot", radius=16)
    d.arrow(558, 68, 634, 45)
    d.arrow(558, 92, 634, 115)
    d.rect(644, 20, 24, 50, "seismic", radius=3)
    d.rect(644, 90, 24, 50, "acoustic", radius=3)
    d.arrow(676, 45, 720, 60)
    d.arrow(676, 115, 720, 100)
    d.rect(730, 40, 26, 40, "seismic")
    d.rect(730, 80, 26, 40, "acoustic")
    tray(d, 214, 180, [icon_cnn, icon_transformer, icon_swin, icon_plus])
    return d


def your_objective(pictures):
    """Any objective fits the slot: two augmented views through one shared encoder, then the comparison."""
    d = Diagram("your_objective", 342, pictures, left=-5, display=1.0)
    d.picture("window", "seismic", 0, 90, 70, 36)
    d.picture("window", "audio", 0, 132, 70, 36)
    for view, top, enc in (("shuffled", 30, 45), ("reversed", 152, 167)):
        d.arrow(78, 129, 104, top + 39)
        d.picture(view, "seismic", 112, top, 70, 36)
        d.picture(view, "audio", 112, top + 42, 70, 36)
        d.arrow(190, top + 39, 214, enc + 25)
        d.rect(222, enc, 60, 50, "shared", radius=8)
        d.arrow(290, enc + 25, 304, enc + 25)
        d.rect(312, enc, 20, 25, "seismic")
        d.rect(312, enc + 25, 20, 25, "acoustic")
        d.arrow(340, enc + 25, 410, 120 if top < 100 else 160)
    d.dashes(252, 99, 163)  # one encoder, used for both views
    d.rect(420, 70, 360, 140, "slot", radius=16)
    tray(d, 414, 250, [icon_focal, icon_contrastive, icon_masked, icon_plus])
    return d


# ------------------------------------------------------------------ files
def write_png(svg, height, path, chrome, scale=0.8):
    """Draw the SVG in the website's light theme, at `scale` pixels per unit."""
    css = (REPO / "docs/stylesheets/extra.css").as_uri()
    with tempfile.TemporaryDirectory() as folder:
        page, shot = Path(folder) / "page.html", Path(folder) / "shot.png"
        page.write_text(f'<!doctype html><meta charset="utf-8"><link rel="stylesheet" href="{css}">'
                        '<style>body { margin: 0; background: #fff }</style>'
                        f'<body data-md-color-scheme="default"><div style="width: {WIDTH}px">{svg}</div>')
        subprocess.run([chrome, "--headless=new", "--disable-gpu", "--no-sandbox", "--hide-scrollbars", f"--user-data-dir={folder}/profile",
                        f"--force-device-scale-factor={scale}", f"--window-size={WIDTH},{height + 300}", "--virtual-time-budget=3000",
                        f"--screenshot={shot}", page.as_uri()], check=True, capture_output=True, timeout=120)
        image = Image.open(shot).convert("RGB").crop((0, 0, scale * WIDTH, scale * height))
    image.save(path, optimize=True)


def augmented_views(path):
    """The window and EXAMPLES: its seismic signal in 10 pieces, and its acoustic picture."""
    import matplotlib.pyplot as plt
    from vibrofm.utils.plot_style import MUTED, SEISMIC, use_plot_style

    use_plot_style()
    names = [name for _, name in EXAMPLES]
    augmenter = Augmenter(load_config("MOD", stage="pretrain", gpu="cpu", progress=False,
                                      overrides={f"{name}.prob": 1.0 for name in names}))  # always applied, for the example
    by_name = dict(zip(augmenter.time_aug_names, augmenter.time_augmenters))
    data = load_window()
    window = lambda: {"shake": {m: x[None].float().clone() for m, x in data.items()}}
    views = [("one window", "", window())]
    for title, name in EXAMPLES:
        set_seed(0)
        views.append((title, name, by_name[name](window(), None)[0]))
    pictures = [picture(augmenter.fft_preprocess(inputs)["shake"]["audio"]) for _, _, inputs in views]
    low, high = pictures[0].min(), pictures[0].max()
    fig, axes = plt.subplots(2, 3, figsize=(8, 3.6), sharex=True, sharey="row")
    for j, ((title, name, inputs), image) in enumerate(zip(views, pictures)):
        seismic = inputs["shake"]["seismic"][0].reshape(-1).numpy()
        axes[0, j].plot(np.arange(seismic.size) / 100, seismic - data["seismic"].float().mean().item(), lw=0.6, color=SEISMIC)
        for piece in range(1, 10):
            axes[0, j].axvline(piece * 0.2, color=MUTED, lw=0.5, ls=":")
        axes[0, j].set_title(title, fontsize=9.5, pad=14)
        axes[0, j].text(0.5, 1.03, name, transform=axes[0, j].transAxes, fontsize=8, color=MUTED, va="bottom", ha="center")
        axes[1, j].imshow(image, origin="lower", aspect="auto", cmap="magma", vmin=low, vmax=high, extent=[0, 2, 0, 4000])
        axes[1, j].set_xlabel("time [s]", fontsize=8.5)
    axes[0, 0].set_ylabel("seismic", fontsize=8.5)
    axes[1, 0].set_ylabel("acoustic [Hz]", fontsize=8.5)
    for ax in axes.flat:
        ax.tick_params(labelsize=7.5)
        ax.yaxis.set_major_formatter("{x:,.0f}")
    axes[0, 0].set_yticks([])
    fig.tight_layout(h_pad=0.5, w_pad=0.6)
    fig.savefig(path, dpi=100)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=REPO / "docs/assets/tutorial")
    parser.add_argument("--chrome", default="google-chrome", help="Chrome or Chromium, for the PNG files")
    parser.add_argument("--only", nargs="+", help="draw only these diagrams, e.g. --only your_encoder your_objective")
    args = parser.parse_args()
    pictures = window_pictures()
    for draw in (architecture, distorted_copies, focal, one_encoder_two_heads, your_encoder, your_objective):
        if args.only and draw.__name__ not in args.only:
            continue
        diagram = draw(pictures)
        svg = diagram.svg()
        (args.out / f"{diagram.name}.svg").write_text(svg)
        height = round(diagram.height * WIDTH / diagram.width)  # drawn height at 800 pixels wide
        write_png(svg, height, args.out / f"{diagram.name}.png", args.chrome, scale=diagram.display)
        print("wrote", diagram.name)
    if not args.only or "augmented_views" in args.only:
        augmented_views(args.out / "augmented_views.png")
        print("wrote augmented_views")


if __name__ == "__main__":
    main()
