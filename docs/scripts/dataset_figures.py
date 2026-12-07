"""Make the figures for docs/datasets.md from the raw ICT and Field site 2026 recordings.

    python docs/scripts/dataset_figures.py --raw /path/to/raw

It writes these figures to docs/assets/datasets/:

- `<site>_map.jpg` (ICT only): sensor nodes and one run's vehicle GPS track on satellite imagery
  (Esri World Imagery tiles, downloaded when the script runs). No map is drawn or downloaded for
  Field site 2026.
- `<site>_pass.png`: each vehicle at its closest pass to any node: distance to that node,
  then the seismic and acoustic waveforms and spectrograms, +-15 s around the closest approach.

And, for notebook 01 (drawn with --notebook-figures), the two sites side by side:

- `site_maps.jpg`: the ICT map (drawn with more of its surroundings, so it has the same shape) next to
  the saved Field site 2026 map, field_site_map.jpg, which this script does not draw or download.
- `site_passes.png`: one car per site at its closest pass, the car whose GPS track the map shows.

and notebook 01's walk from one Field site 2026 recording to the model's input:

- `field_vehicles.jpg`: photos of the site's two vehicle models (Wikimedia Commons, CC BY-SA 4.0; see VEHICLE_PHOTOS).
- `field_raw.png`: 100 s of one node's raw recording, with the stretches where the vehicle is within CLOSE_M.
- `field_windows.png`: how that recording is cut into 2 s windows, and one window as `preprocess.py` saves it.
- `field_model_input.png`: that window as the model reads it, after the Augmenter's FFT.

Notebook 01's figures are drawn at 100 pixels per inch (NOTEBOOK_DPI), so they show smaller than the page width.

Raw layout (one folder per site, `<raw>/<site folder>/raw/`):

    run_ids.parquet          one row per run: run_id, label (vehicle), ...
    sensor_location.parquet  sensor_id (rs1, rs2, ...), latitude, longitude
    run<N>_<node>_geo.parquet   timestamp [s], samples (geophone counts, 200 Hz)
    run<N>_<node>_mic.parquet   timestamp [s], samples (microphone counts, 16 kHz)
    run<N>_<node>_dis.parquet   time (UTC, 1 Hz), vehicle-to-node distance [m]
    run<N>[_<vehicle>]_gps.parquet  time (UTC, 1 Hz), latitude, longitude, elevation
"""

import argparse
import io
import math
import sys
import urllib.request
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from PIL import Image
from scipy import signal

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # works without pip install

from vibrofm.data import preprocess  # noqa: E402
from vibrofm.utils.plot_style import ACOUSTIC, GRAY, MUTED, RULE, SEISMIC, use_plot_style  # noqa: E402

SITES = {  # key: (raw folder, draw a map, name shown in the figures)
    "ict": ("2024-03-29-ICT", True, "ICT 2024"),
    "field_site": ("2026-04-14-Field-Site", False, "Field site 2026"),
}
FIELD_MAP = Path(__file__).resolve().parents[1] / "assets" / "datasets" / "field_site_map.jpg"  # kept, not redrawn
NAMES = {  # vehicle label in the raw files: name shown in the figures (other labels are shown as they are)
    "gle350": "Mercedes-Benz GLE 350",
    "miata": "Mazda MX-5 Miata",
    "cx30": "Mazda CX-30",
    "mustang": "Ford Mustang",
}
MAP_RUN = 0  # run whose GPS track is drawn on the map
HALF_WINDOW = 15  # seconds shown on each side of the closest approach
NOTEBOOK_DPI = 100  # notebook 01's figures: 1 inch = 100 px
STRETCH = {"run": 2, "node": "rs7", "before": 30, "after": 70}  # Field site 2026: 100 s around the kona's closest pass
CLOSE_M = 30  # field_raw.png boxes the stretches where the vehicle is within this many metres
WINDOW_COLOR = "#06b6d4"  # the highlighted 2 s window (cyan, as in notebook 01's MOD gallery)
VEHICLE_PHOTOS = [  # (label, name, Commons file, image URL); all by MercurySable99, CC BY-SA 4.0
    ("kona", "Hyundai Kona", "2024_Hyundai_Kona_SEL,_front_right,_05-18-2024.jpg",
     "https://upload.wikimedia.org/wikipedia/commons/thumb/e/ef/2024_Hyundai_Kona_SEL%2C_front_right%2C_05-18-2024.jpg/"
     "1280px-2024_Hyundai_Kona_SEL%2C_front_right%2C_05-18-2024.jpg"),
    ("wagoneer", "Jeep Wagoneer", "2022_Jeep_Wagoneer_Series_I,_front_right,_07-13-2023.jpg",
     "https://upload.wikimedia.org/wikipedia/commons/thumb/b/b6/2022_Jeep_Wagoneer_Series_I%2C_front_right%2C_07-13-2023.jpg/"
     "1280px-2022_Jeep_Wagoneer_Series_I%2C_front_right%2C_07-13-2023.jpg"),
]
MODALITIES = [  # file suffix, label, sample rate, spectrogram window, max frequency shown, color
    ("geo", "seismic", 200, 128, 100, SEISMIC),
    ("mic", "acoustic", 16000, 2048, 8000, ACOUSTIC),
]
TILE_URL = "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"
TILE_ZOOM = 19
MAX_ASPECT = 1.5  # widen the map so height / width stays below this


# ------------------------------------------------------------------ loading
def read_runs(raw):
    """Run table with one vehicle name per run (Field site 2026 stores the label as a list)."""
    runs = pd.read_parquet(raw / "run_ids.parquet")
    runs["vehicle"] = runs["label"].map(lambda v: v if isinstance(v, str) else v[0])
    return runs


def read_distance(raw, run, node):
    """Vehicle-to-node distance at 1 Hz as (epoch seconds, metres), sorted by time."""
    d = pd.read_parquet(raw / f"run{run}_{node}_dis.parquet")
    col = next(c for c in d.columns if c != "time")  # "distance" (ICT) or the vehicle name (Field site 2026)
    t = d["time"].map(pd.Timestamp.timestamp).to_numpy()
    order = np.argsort(t)
    return t[order], d[col].to_numpy()[order]


def read_window(path, t0, t1):
    """Samples with t0 <= timestamp < t1, read without loading the whole file."""
    table = pq.read_table(path, columns=["timestamp", "samples"],
                          filters=[("timestamp", ">=", t0), ("timestamp", "<", t1)])
    df = table.to_pandas().sort_values("timestamp")
    return df["timestamp"].to_numpy(), df["samples"].to_numpy(dtype=float)


def covered(ts, t0, t1, rate):
    """True if [t0, t1) is recorded without gaps longer than 0.5 s."""
    if len(ts) < 0.95 * (t1 - t0) * rate:
        return False
    gaps = np.diff(np.concatenate([[t0], ts, [t1]]))
    return gaps.max() < 0.5


def closest_pass(raw, runs, vehicle, pad):
    """The (run, node, time, distance) where `vehicle` came closest to a node, with full data around it."""
    nodes = pd.read_parquet(raw / "sensor_location.parquet")["sensor_id"]
    candidates = []
    for run in runs.loc[runs["vehicle"] == vehicle, "run_id"]:
        for node in nodes:
            if not (raw / f"run{run}_{node}_dis.parquet").exists():
                continue
            t, d = read_distance(raw, run, node)
            i = int(np.argmin(d))
            candidates.append((d[i], int(run), node, t[i]))
    for dist, run, node, tc in sorted(candidates):
        t0, t1 = tc - pad, tc + pad
        if all(covered(read_window(raw / f"run{run}_{node}_{suffix}.parquet", t0, t1)[0], t0, t1, rate)
               for suffix, _, rate, *_ in MODALITIES):
            return run, node, tc, dist
    raise RuntimeError(f"no complete pass found for {vehicle}")


# ------------------------------------------------------------------ map
def lonlat_to_px(lon, lat, z):
    """Web Mercator pixel coordinates at zoom z (256-px tiles)."""
    n = 256 * 2**z
    x = (lon + 180) / 360 * n
    lat = np.radians(lat)
    y = (1 - np.log(np.tan(lat) + 1 / np.cos(lat)) / math.pi) / 2 * n
    return x, y


def fetch_basemap(x0, y0, x1, y1, z):
    """Satellite image covering pixel box [x0, x1) x [y0, y1) at zoom z."""
    tx0, tx1, ty0, ty1 = int(x0 // 256), int(x1 // 256), int(y0 // 256), int(y1 // 256)
    img = Image.new("RGB", ((tx1 - tx0 + 1) * 256, (ty1 - ty0 + 1) * 256))
    for tx in range(tx0, tx1 + 1):
        for ty in range(ty0, ty1 + 1):
            req = urllib.request.Request(TILE_URL.format(z=z, x=tx, y=ty), headers={"User-Agent": "docs-figure-script"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                tile = Image.open(io.BytesIO(resp.read())).convert("RGB")
            img.paste(tile, ((tx - tx0) * 256, (ty - ty0) * 256))
    left, top = x0 - tx0 * 256, y0 - ty0 * 256
    return img.crop((round(left), round(top), round(left + x1 - x0), round(top + y1 - y0)))


def node_map(raw, out, margin_m=30, max_aspect=MAX_ASPECT, fmt="jpg"):
    """Save the map to `out` (a path or a file object); a tall site is widened so height / width <= max_aspect."""
    nodes = pd.read_parquet(raw / "sensor_location.parquet")
    gps = pd.read_parquet(next(raw.glob(f"run{MAP_RUN}_*gps.parquet")))
    vehicle = read_runs(raw).set_index("run_id").loc[MAP_RUN, "vehicle"]

    z = TILE_ZOOM
    m_per_px = 156543.03392 * math.cos(math.radians(nodes["latitude"].mean())) / 2**z
    nx, ny = lonlat_to_px(nodes["longitude"].to_numpy(), nodes["latitude"].to_numpy(), z)
    gx, gy = lonlat_to_px(gps["longitude"].to_numpy(), gps["latitude"].to_numpy(), z)
    pad = margin_m / m_per_px
    x0, x1 = min(nx.min(), gx.min()) - pad, max(nx.max(), gx.max()) + pad
    y0, y1 = min(ny.min(), gy.min()) - pad, max(ny.max(), gy.max()) + pad
    if (y1 - y0) > max_aspect * (x1 - x0):  # tall site: widen to show the surroundings
        extra = ((y1 - y0) / max_aspect - (x1 - x0)) / 2
        x0, x1 = x0 - extra, x1 + extra
    img = fetch_basemap(x0, y0, x1, y1, z)

    nx, ny, gx, gy = nx - x0, ny - y0, gx - x0, gy - y0  # pixels of the image
    north = np.array([0, -1])
    if img.height > img.width:  # tall site: turn the map on its side, north to the left
        width, img = img.width, img.transpose(Image.Transpose.ROTATE_90)
        nx, ny, gx, gy, north = ny, width - nx, gy, width - gx, np.array([-1, 0])

    fig, ax = plt.subplots(figsize=(8, 8 * img.height / img.width))
    ax.imshow(img)
    ax.plot(gx, gy, color="#ffd54f", lw=1.2, alpha=0.9, label=f"{NAMES.get(vehicle, vehicle)} GPS track, run {MAP_RUN}")
    ax.scatter(nx, ny, s=60, c="#e53935", edgecolors="white", linewidths=1.2, zorder=3, label="sensor node")
    for name, x, y in zip(nodes["sensor_id"], nx, ny):
        side = 1 if y < ny.mean() else -1  # names away from the road: above the upper nodes, below the lower ones
        ax.annotate(name, (x, y), xytext=(0, 8 * side), textcoords="offset points", color="white", fontsize=9, weight=600,
                    ha="center", va="bottom" if side > 0 else "top")
    bar = 50 / m_per_px  # 50 m scale bar
    bx, by = img.width * 0.05, img.height * 0.95
    ax.plot([bx, bx + bar], [by, by], color="white", lw=3)
    ax.text(bx + bar / 2, by - img.height * 0.012, "50 m", color="white", ha="center", va="bottom", fontsize=9)
    tail = np.array([0.065, 0.1]) * (img.width, img.height) - 0.02 * img.width * north  # north arrow, top left
    tip = tail + 0.04 * img.width * north
    ax.annotate("", tip, tail, arrowprops=dict(arrowstyle="-|>", color="white", lw=1.8, shrinkA=0, shrinkB=0))
    ax.annotate("N", tail - 0.014 * img.width * north, color="white", fontsize=10, weight=600, ha="center", va="center")
    ax.legend(loc="upper right", fontsize=8, frameon=True, framealpha=0.9, edgecolor="none")
    ax.set_axis_off()
    jpg = {"pil_kwargs": {"quality": 85, "optimize": True}} if fmt == "jpg" else {}
    fig.savefig(out, format=fmt, dpi=194, bbox_inches="tight", pad_inches=0.02, **jpg)
    plt.close(fig)


def site_maps(ict_raw, out_path, dpi=200):
    """The ICT map and the saved Field site 2026 map side by side, same width and height."""
    field = Image.open(FIELD_MAP).convert("RGB")
    aspect = field.height / field.width
    buf = io.BytesIO()
    node_map(ict_raw, buf, max_aspect=1 / aspect, fmt="png")  # the ICT map lies on its side, so this sets its shape
    ict = Image.open(buf).convert("RGB")
    h = round(ict.width * aspect)  # trim the few pixels the tight bounding box leaves over
    if h <= ict.height:
        top = (ict.height - h) // 2
        ict = ict.crop((0, top, ict.width, top + h))
    else:
        w = round(ict.height / aspect)
        left = (ict.width - w) // 2
        ict = ict.crop((left, 0, left + w, ict.height))
    fig, axes = plt.subplots(1, 2, figsize=(8, 4 * aspect + 0.35))
    for ax, img, key in zip(axes, [ict, field], SITES):
        ax.imshow(img)
        ax.set_title(SITES[key][2], fontsize=9)
        ax.set_axis_off()
    fig.tight_layout(w_pad=1.0)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight", pad_inches=0.04, pil_kwargs={"quality": 85, "optimize": True})
    plt.close(fig)


# ------------------------------------------------------------------ vehicle passes
def pass_figure(raw, out_path):
    """Every vehicle of one site."""
    runs = read_runs(raw)
    columns = [(raw, runs, vehicle, NAMES.get(vehicle, vehicle)) for vehicle in dict.fromkeys(runs["vehicle"])]
    passes(columns, out_path)


def site_passes(raws, out_path, figsize=(8, 7.6), dpi=200):
    """One car per site: the one whose GPS track the map shows. `raws` maps a site key to its raw folder."""
    columns = []
    for key, raw in raws.items():
        runs = read_runs(raw)
        vehicle = runs.set_index("run_id").loc[MAP_RUN, "vehicle"]
        columns.append((raw, runs, vehicle, f"{SITES[key][2]} · {NAMES.get(vehicle, vehicle)}"))
    passes(columns, out_path, figsize, dpi)


def passes(columns, out_path, figsize=(8, 7.6), dpi=200):
    """One column per (raw folder, run table, vehicle, title): the vehicle at its closest pass to a node."""
    pad = HALF_WINDOW + 1  # read a little more so the spectrograms reach the plot edges
    fig, axes = plt.subplots(5, len(columns), figsize=figsize, sharex=True, squeeze=False,
                             gridspec_kw=dict(height_ratios=[0.6, 0.8, 1.2, 0.8, 1.2]))
    for j, (raw, runs, vehicle, title) in enumerate(columns):
        run, node, tc, dist = closest_pass(raw, runs, vehicle, pad)
        print(f"  {vehicle}: run {run}, node {node}, closest approach {dist:.1f} m")
        t, d = read_distance(raw, run, node)
        keep = np.abs(t - tc) <= pad
        axes[0, j].plot(t[keep] - tc, d[keep], color=GRAY, lw=1.2)
        axes[0, j].set_title(title, fontsize=9, pad=15)
        axes[0, j].text(0.5, 1.06, f"run {run}, node {node}, {dist:.1f} m", transform=axes[0, j].transAxes,
                        fontsize=8, color=MUTED, va="bottom", ha="center")
        for k, (suffix, label, rate, nperseg, fmax, color) in enumerate(MODALITIES):
            ts, x = read_window(raw / f"run{run}_{node}_{suffix}.parquet", tc - pad, tc + pad)
            x = x - x.mean()  # the geophone has a large constant offset
            axes[1 + 2 * k, j].plot(ts - tc, x, lw=0.35, color=color)
            f, st, S = signal.spectrogram(x, fs=rate, nperseg=nperseg, noverlap=nperseg * 3 // 4)
            db = 10 * np.log10(S + 1e-12)
            axes[2 + 2 * k, j].pcolormesh(st + ts[0] - tc, f, db, shading="auto", cmap="magma", rasterized=True,
                                          vmin=np.percentile(db, 5), vmax=np.percentile(db, 99.5))
            axes[2 + 2 * k, j].set_ylim(0, fmax)
    for i, label in enumerate(["distance\n[m]", "seismic\n[counts]", "seismic\n[Hz]", "acoustic\n[counts]", "acoustic\n[Hz]"]):
        axes[i, 0].set_ylabel(label, fontsize=8.5)
    for ax in axes.flat:
        ax.set_xlim(-HALF_WINDOW, HALF_WINDOW)
        ax.yaxis.set_major_locator(plt.MaxNLocator(4))
        ax.yaxis.set_major_formatter("{x:,.0f}")
        ax.tick_params(labelsize=7.5)
    for ax in axes[-1]:
        ax.set_xlabel("time from closest\napproach [s]" if len(columns) > 2 else "time from closest approach [s]", fontsize=8.5)
    fig.align_ylabels(axes[:, 0])
    fig.tight_layout(h_pad=0.6, w_pad=0.6)
    buf = io.BytesIO()
    fig.savefig(buf, dpi=dpi, format="png")
    plt.close(fig)
    Image.open(buf).convert("RGB").quantize(256).save(out_path, optimize=True)  # 256 colours: ~3x smaller


# ------------------------------------------------------------------ notebook 01: one recording, from raw to model input
def save_small(fig, out_path):
    """Save a notebook 01 figure at NOTEBOOK_DPI, in 256 colours."""
    buf = io.BytesIO()
    fig.savefig(buf, dpi=NOTEBOOK_DPI, format="png", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    Image.open(buf).convert("RGB").quantize(256).save(out_path, optimize=True)


def vehicle_photos(out_path):
    """The Field site's two vehicle models side by side (photos downloaded from Wikimedia Commons)."""
    fig, axes = plt.subplots(1, len(VEHICLE_PHOTOS), figsize=(5.2, 1.95))
    for ax, (label, name, _, url) in zip(axes, VEHICLE_PHOTOS):
        req = urllib.request.Request(url, headers={"User-Agent": "docs-figure-script"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            img = Image.open(io.BytesIO(resp.read())).convert("RGB")
        w = min(img.width, round(img.height * 1.45))  # same shape for both: crop the sides
        img = img.crop(((img.width - w) // 2, 0, (img.width + w) // 2, img.height))
        ax.imshow(img)
        ax.set_title(f"{name}  ({label})", fontsize=9.5)
        ax.set_axis_off()
    fig.tight_layout(w_pad=1.0)
    fig.savefig(out_path, dpi=NOTEBOOK_DPI, bbox_inches="tight", pad_inches=0.03, pil_kwargs={"quality": 88, "optimize": True})
    plt.close(fig)


def stretch_of(raw):
    """(run table, vehicle, closest-approach time, distance times, metres) of the STRETCH recording."""
    runs = preprocess.read_runs(raw)
    vehicle = runs.loc[STRETCH["run"], "vehicles"][0]
    times, metres = preprocess.read_distance(raw, STRETCH["run"], STRETCH["node"], [vehicle])[vehicle]
    return runs, vehicle, times[np.argmin(metres)], times, metres


def close_spans(times, metres, t0, t1, limit=CLOSE_M):
    """[(start, end)] of the stretches of [t0, t1] where the distance is below `limit` (distance read at 1 Hz)."""
    grid = np.arange(t0, t1, 0.1)
    close = np.interp(grid, times, metres) < limit
    edges = np.flatnonzero(np.diff(np.r_[0, close.astype(int), 0]))
    return [(grid[a], grid[b - 1]) for a, b in zip(edges[::2], edges[1::2])]


def raw_stretch(raw, out_path):
    """100 s of one node: distance, then the raw seismic and acoustic samples, with the close stretches boxed."""
    _, vehicle, tc, times, metres = stretch_of(raw)
    t0, t1 = tc - STRETCH["before"], tc + STRETCH["after"]
    fig, axes = plt.subplots(3, 1, figsize=(6.4, 3.6), sharex=True, gridspec_kw=dict(height_ratios=[0.7, 1, 1]))
    keep = (times >= t0 - 1) & (times <= t1 + 1)
    axes[0].plot(times[keep] - t0, metres[keep], color=GRAY, lw=1.2)
    axes[0].axhline(CLOSE_M, color=MUTED, lw=0.8, ls="--")
    axes[0].text(t1 - t0, CLOSE_M, f"{CLOSE_M} m ", ha="right", va="bottom", fontsize=8, color=MUTED)
    for ax, modality, color in [(axes[1], "seismic", SEISMIC), (axes[2], "audio", ACOUSTIC)]:
        ts, x = preprocess.read_signal(raw, STRETCH["run"], STRETCH["node"], modality, t0, t1)
        ax.plot(ts - t0, x - x.mean(), lw=0.3, color=color, rasterized=True)
    for a, b in close_spans(times, metres, t0, t1):
        for ax in axes:
            ax.axvspan(a - t0, b - t0, facecolor=RULE, alpha=0.45, edgecolor=MUTED, lw=1.0, zorder=0)
    axes[0].set_title(f"{SITES['field_site'][2]}: node {STRETCH['node']}, run {STRETCH['run']} ({vehicle})", fontsize=10)
    for ax, label in zip(axes, ["distance\n[m]", "seismic\n[counts]", "acoustic\n[counts]"]):
        ax.set_ylabel(label, fontsize=8.5)
        ax.yaxis.set_major_locator(plt.MaxNLocator(3))
        ax.yaxis.set_major_formatter("{x:,.0f}")
        ax.tick_params(labelsize=8)
    axes[-1].set_xlim(0, t1 - t0)
    axes[-1].set_xlabel("time [s]", fontsize=8.5)
    fig.align_ylabels(axes)
    fig.tight_layout(h_pad=0.4)
    save_small(fig, out_path)


def window_of(raw, samples_dir):
    """(window number, start time, saved sample) of the window that starts 1 s before the closest approach."""
    runs, _, tc, _, _ = stretch_of(raw)
    start = runs.loc[STRETCH["run"], "start"]
    k = int(tc - start) - 1  # window k covers [start + k * HOP, start + k * HOP + WINDOW)
    path = samples_dir / f"run{STRETCH['run']}_{STRETCH['node']}_{k}.pt"
    sample = torch.load(path)
    assert abs(sample["t0"] - (start + k * preprocess.HOP)) < 1e-6
    return k, sample["t0"], sample


def windows_figure(raw, samples_dir, out_path):
    """2 s windows that start every second on 8 s of the seismic signal; then one window as saved, in 10 pieces."""
    k, w0, sample = window_of(raw, samples_dir)
    fig = plt.figure(figsize=(6.4, 3.8))
    outer = fig.add_gridspec(2, 1, height_ratios=[1.35, 1.1], hspace=0.42)
    top = outer[0].subgridspec(2, 1, height_ratios=[0.42, 1], hspace=0.04)
    bottom = outer[1].subgridspec(1, 2, wspace=0.28)
    bars, strip = fig.add_subplot(top[0]), fig.add_subplot(top[1])
    a, b = w0 - 3, w0 + 5
    ts, x = preprocess.read_signal(raw, STRETCH["run"], STRETCH["node"], "seismic", a, b)
    strip.plot(ts - w0, x - x.mean(), lw=0.5, color=SEISMIC)
    starts = np.arange(-3, 4) * preprocess.HOP  # windows that start in the 8 s shown
    for i, s0 in enumerate(starts):
        chosen = s0 == 0
        bars.add_patch(plt.Rectangle((s0 + 0.04, 1 - (i % 2)), preprocess.WINDOW - 0.08, 0.7, lw=0,
                                     facecolor=WINDOW_COLOR if chosen else RULE))
    strip.axvspan(0, preprocess.WINDOW, fill=False, edgecolor=WINDOW_COLOR, lw=1.5)
    bars.set_xlim(a - w0, b - w0)
    bars.set_ylim(-0.1, 1.8)
    bars.set_axis_off()
    bars.set_title(f"2 s windows, one every {preprocess.HOP:.0f} s (cyan: the window below)", fontsize=9.5)
    strip.set_xlim(a - w0, b - w0)
    strip.set_ylabel("seismic\n[counts]", fontsize=8.5)
    strip.set_xlabel("time [s]", fontsize=8.5, labelpad=1)
    strip.yaxis.set_major_locator(plt.MaxNLocator(3))
    strip.yaxis.set_major_formatter("{x:,.0f}")
    for j, (modality, label, color) in enumerate([("seismic", "seismic", SEISMIC), ("audio", "acoustic", ACOUSTIC)]):
        ax = fig.add_subplot(bottom[j])
        y = sample["data"][preprocess.LOCATION][modality].reshape(-1).numpy()
        rate = preprocess.RATES[modality]
        ax.plot(np.arange(y.size) / rate, y - y.mean(), lw=0.6 if modality == "seismic" else 0.25, color=color)
        for piece in range(1, preprocess.SEGMENTS):
            ax.axvline(piece * preprocess.WINDOW / preprocess.SEGMENTS, color=MUTED, lw=0.6, ls=":")
        ax.set_xlim(0, preprocess.WINDOW)
        ax.set_title(f"{label}: {y.size:,} samples at {rate:,} Hz", fontsize=9)
        ax.set_xlabel("time in the window [s]", fontsize=8.5, labelpad=1)
        ax.yaxis.set_major_locator(plt.MaxNLocator(3))
        ax.yaxis.set_major_formatter("{x:,.0f}")
    for ax in fig.axes:
        ax.tick_params(labelsize=8)
    save_small(fig, out_path)


def model_input_figure(raw, samples_dir, out_path):
    """The same window after the Augmenter's FFT: each of the 10 pieces turned into its frequencies."""
    from vibrofm import Augmenter, load_config

    _, _, sample = window_of(raw, samples_dir)
    cfg = load_config("MOD", stage="finetune", finetune_set="field2026", gpu="cpu", progress=False)
    window = {modality: x[None] for modality, x in sample["data"][preprocess.LOCATION].items()}
    freq = Augmenter(cfg).forward("no", {preprocess.LOCATION: window})[preprocess.LOCATION]
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.3))
    for ax, (modality, label) in zip(axes, [("seismic", "seismic"), ("audio", "acoustic")]):
        magnitude = freq[modality][0].pow(2).sum(0).sqrt().numpy()  # [pieces, bins]
        half = magnitude.shape[-1] // 2  # 0 Hz up to half the rate; the rest mirrors it
        picture = np.log10(magnitude[:, 1:half] + 1)  # skip 0 Hz, the constant offset
        rate = preprocess.RATES[modality]
        ax.imshow(picture.T, origin="lower", aspect="auto", cmap="magma", extent=[0, preprocess.WINDOW, 0, rate / 2])
        ax.set_title(f"{label}: 10 pieces", fontsize=9)
        ax.set_xlabel("time in the window [s]", fontsize=8.5)
        ax.yaxis.set_major_formatter("{x:,.0f}")
        ax.tick_params(labelsize=8)
    axes[0].set_ylabel("frequency [Hz]", fontsize=8.5)
    fig.tight_layout(w_pad=1.2)
    save_small(fig, out_path)


def samples_folder():
    """The Field site 2026 windows: next to the folder of the field2026 index files (data/MOD.local.yaml)."""
    from vibrofm import load_config

    sets = load_config("MOD", gpu="cpu").dataset_config["vehicle_classification"]
    return Path(sets["field2026"]["train_index_file"]).parents[1] / "samples"


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--raw", type=Path, required=True, help="folder that holds the site folders")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "assets" / "datasets")
    parser.add_argument("--sites", nargs="+", default=list(SITES), choices=list(SITES))
    parser.add_argument("--skip-maps", action="store_true", help="only redraw the vehicle-pass figures")
    parser.add_argument("--notebook-figures", action="store_true",
                        help="only draw notebook 01's figures: the site maps and passes, small, and the Field site walk")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    use_plot_style()
    raws = {key: args.raw / SITES[key][0] / "raw" for key in args.sites}
    if args.notebook_figures:  # notebook 01: small figures
        site_maps(raws["ict"], args.out / "site_maps.jpg", dpi=110)
        site_passes(raws, args.out / "site_passes.png", figsize=(6.4, 6.0), dpi=NOTEBOOK_DPI)
        field, samples = raws["field_site"], samples_folder()
        vehicle_photos(args.out / "field_vehicles.jpg")
        raw_stretch(field, args.out / "field_raw.png")
        windows_figure(field, samples, args.out / "field_windows.png")
        model_input_figure(field, samples, args.out / "field_model_input.png")
        print("wrote", sorted(p.name for p in args.out.iterdir()))
        return
    for key, raw in raws.items():
        print(SITES[key][0])
        if SITES[key][1] and not args.skip_maps:
            node_map(raw, args.out / f"{key}_map.jpg")
        pass_figure(raw, args.out / f"{key}_pass.png")
    print("wrote", sorted(p.name for p in args.out.iterdir()))


if __name__ == "__main__":
    main()
