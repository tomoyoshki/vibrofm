"""Raw parquet recordings -> windowed `.pt` samples -> index files.

A deployment is one folder of parquet files (see docs/datasets.md, "Raw files"):

    run_ids.parquet            one row per run: run_id, label (the vehicles), start_time, end_time, ...
    run<N>_<node>_geo.parquet  seismic: timestamp (Unix seconds), samples (counts), 200 Hz
    run<N>_<node>_mic.parquet  audio: timestamp, samples, 16 kHz
    run<N>_<node>_dis.parquet  distance from the vehicle to the node in metres, 1 Hz

`convert_node` cuts one node's recording of one run into windows and saves one `.pt` file per
window, in the layout of the MOD samples:

    {"data": {"shake": {"seismic": [1, 10, 20], "audio": [1, 10, 1600]}},  # float32, raw counts
     "label": ["kona"],             # the vehicles of the run
     "distance": {"kona": 37.2},    # mean distance from each vehicle to the node over the window
     "run": 0, "node": "rs1", "t0": 1776188280.0}  # where the window comes from

Files are named `run<N>_<node>_<window>.pt`. The pretraining sequence sampler groups files by the
part before the last underscore, so one node's recording of one run is one sequence.
`write_index_files` then lists the files of each split. Splits are chosen by run, and the training
runs can also be cut in time (`-train_minutes`, `-val_minutes`). Field site 2026:

    python -m vibrofm.data.preprocess -raw=/path/to/raw/2026-04-14-Field-Site/raw \\
        -out=/path/to/2026-04-14-Field-Site \\
        -train_runs 0 1 2 6 7 8 -test_runs 3 4 5 9 10 -train_minutes 10 -val_minutes 5
"""

import argparse
import glob
import os
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from scipy.signal import resample_poly

RAW_RATES = {"seismic": 200, "audio": 16000}
"""Sampling rates of the raw recordings, in Hz."""
RATES = {"seismic": 100, "audio": 8000}
"""Sampling rates of the samples, in Hz. These are MOD's, so a window has the model's input size."""
FILE_KINDS = {"seismic": "geo", "audio": "mic"}
WINDOW = 2.0  # window length, s
HOP = 1.0  # time between window starts, s
SEGMENTS = 10  # a window is cut into this many segments ([1, 10, L])
LOCATION = "shake"  # location key of the samples (the backbone takes one location)

FIELD2026_SPLIT = {"train": [0, 1, 2, 6, 7, 8], "test": [3, 4, 5, 9, 10]}
"""Field site 2026 runs of each split: the ~15-minute runs train, the ~5-minute validation runs test."""
FIELD2026_MINUTES = {"train": 10, "val": 5}
"""Field site 2026: the first 10 minutes of each training run train, its last 5 minutes validate."""


def read_runs(raw_dir):
    """`run_ids.parquet`, indexed by run, with `vehicles` (a list) and `start`/`end` (Unix seconds)."""
    runs = pq.read_table(os.path.join(raw_dir, "run_ids.parquet")).to_pandas()
    runs["vehicles"] = [[v] if isinstance(v, str) else list(v) for v in runs["label"]]
    runs["start"] = runs["start_time"].map(pd.Timestamp.timestamp)
    runs["end"] = runs["end_time"].map(pd.Timestamp.timestamp)
    return runs.set_index("run_id")


def run_nodes(raw_dir, run):
    """Nodes that have a seismic, an audio and a distance file for `run`, sorted by number."""
    nodes = []
    for path in glob.glob(os.path.join(raw_dir, f"run{run}_*_geo.parquet")):
        node = os.path.basename(path)[len(f"run{run}_") : -len("_geo.parquet")]
        if all(os.path.exists(os.path.join(raw_dir, f"run{run}_{node}_{k}.parquet")) for k in ("mic", "dis")):
            nodes.append(node)
    return sorted(nodes, key=lambda node: int(node.lstrip("rs")))


def read_signal(raw_dir, run, node, modality, start=None, end=None):
    """(timestamps, samples) of one node's seismic or audio recording, only [start, end) if given.

    The audio files hold about 15 million rows per run, so pass `start` and `end` to read a slice.
    """
    path = os.path.join(raw_dir, f"run{run}_{node}_{FILE_KINDS[modality]}.parquet")
    filters = None
    if start is not None:
        filters = [("timestamp", ">=", start), ("timestamp", "<", end)]
    table = pq.read_table(path, columns=["timestamp", "samples"], filters=filters)
    return table["timestamp"].to_numpy(), table["samples"].to_numpy()


def read_distance(raw_dir, run, node, vehicles):
    """{vehicle: (times in Unix seconds, metres)}, sorted by time.

    Field site 2026 names each distance column after its vehicle; ICT has one column, `distance`.
    """
    df = pq.read_table(os.path.join(raw_dir, f"run{run}_{node}_dis.parquet")).to_pandas()
    df = df.sort_values("time")
    times = df["time"].map(pd.Timestamp.timestamp).to_numpy()
    if "distance" in df.columns:
        return {vehicles[0]: (times, df["distance"].to_numpy())}
    return {vehicle: (times, df[vehicle].to_numpy()) for vehicle in vehicles}


def cut_window(timestamps, samples, t0, raw_rate, rate, window=WINDOW, segments=SEGMENTS):
    """The [t0, t0 + window) slice of a recording, resampled to `rate` and cut into segments.

    Returns a float32 array [1, segments, window * rate / segments], or None when samples are
    missing (the window starts in a gap, runs past the end, or has a gap inside).
    """
    n = round(window * raw_rate)
    i0 = np.searchsorted(timestamps, t0)
    if i0 + n > len(timestamps) or timestamps[i0] - t0 >= 1 / raw_rate:
        return None
    if timestamps[i0 + n - 1] - timestamps[i0] > (n - 0.5) / raw_rate:
        return None
    # resample_poly low-pass filters before it downsamples; "line" padding avoids edge
    # artifacts from the seismic DC offset
    resampled = resample_poly(samples[i0 : i0 + n].astype(np.float64), rate, raw_rate, padtype="line")
    return resampled.astype(np.float32).reshape(1, segments, -1)


def mean_distance(times, metres, t0, window=WINDOW):
    """Mean distance over [t0, t0 + window], interpolated linearly between the 1 Hz readings."""
    return float(np.interp(t0 + np.linspace(0, window, 21), times, metres).mean())


def convert_node(raw_dir, run, node, out_dir, runs=None, window=WINDOW, hop=HOP):
    """Cut one node's recording of one run into windows and save one `.pt` file per window.

    Windows start every `hop` seconds from the run's start time. Window `k` starts at
    `start + k * hop` and is saved as `run<run>_<node>_<k>.pt`; windows with missing samples are
    skipped. `runs` is `read_runs(raw_dir)`, read here if not given.

    Returns the number of windows saved.
    """
    info = (read_runs(raw_dir) if runs is None else runs).loc[run]
    vehicles = info["vehicles"]
    signals = {modality: read_signal(raw_dir, run, node, modality) for modality in RATES}
    distances = read_distance(raw_dir, run, node, vehicles)
    os.makedirs(out_dir, exist_ok=True)

    saved = 0
    for k in range(int((info["end"] - info["start"] - window) // hop) + 1):
        t0 = info["start"] + k * hop
        data = {modality: cut_window(*signals[modality], t0, RAW_RATES[modality], RATES[modality], window) for modality in RATES}
        if any(x is None for x in data.values()):
            continue
        sample = {
            "data": {LOCATION: {modality: torch.from_numpy(x) for modality, x in data.items()}},
            "label": list(vehicles),
            "distance": {v: mean_distance(*distances[v], t0, window) for v in vehicles},
            "run": int(run),
            "node": node,
            "t0": float(t0),
        }
        torch.save(sample, os.path.join(out_dir, f"run{run}_{node}_{k}.pt"))
        saved += 1
    return saved


def _convert_job(raw_dir, out_dir, runs, job):
    run, node = job
    return convert_node(raw_dir, run, node, out_dir, runs=runs)


def convert_site(raw_dir, out_dir, runs=None, nodes=None, workers=8):
    """`convert_node` for every node of every run (or only the given runs and nodes).

    Returns {(run, node): windows saved}.
    """
    table = read_runs(raw_dir)
    jobs = []
    for run in table.index if runs is None else runs:
        for node in run_nodes(raw_dir, run):
            if nodes is None or node in nodes:
                jobs.append((run, node))
    with ProcessPoolExecutor(workers) as pool:
        counts = pool.map(partial(_convert_job, raw_dir, out_dir, table), jobs)
    return dict(zip(jobs, counts))


def time_split(start, length, minutes, window=WINDOW):
    """Split of a training-run window that starts `start` seconds into a run of `length` seconds.

    `minutes={"train": 10, "val": 5}`: windows that end within the first 10 minutes are "train",
    windows that start within the last 5 minutes are "val", and the windows in between are left
    out (None), so the two splits never share a moment of recording.
    """
    if start + window <= minutes["train"] * 60:
        return "train"
    if start >= length - minutes["val"] * 60:
        return "val"
    return None


def write_index_files(sample_dir, index_dir, split, minutes=None, runs=None, hop=HOP):
    """Write `<name>_index.txt` for each split, listing its sample files.

    `split` maps a split name to its runs, e.g. `{"train": [0, 1, 2], "val": [3]}`. With `minutes`,
    the "train" runs are also cut in time into train and val (see `time_split`); `runs` is then
    `read_runs(raw_dir)`, for the run lengths. Returns {name: number of files}.
    """
    files = sorted(glob.glob(os.path.join(os.path.abspath(sample_dir), "*.pt")))
    chosen = {name: [] for name in split}
    if minutes is not None:
        chosen.setdefault("val", [])
        length = runs["end"] - runs["start"]
        too_short = [run for run in split["train"] if length[run] < 60 * (minutes["train"] + minutes["val"])]
        if too_short:
            raise ValueError(f"runs {too_short} are shorter than {minutes['train'] + minutes['val']} minutes")
    for path in files:
        run, _, window = os.path.basename(path)[: -len(".pt")].split("_")
        run = int(run[len("run") :])
        for name, split_runs in split.items():
            if run not in split_runs:
                continue
            if name == "train" and minutes is not None:
                name = time_split(int(window) * hop, length[run], minutes)
            if name is not None:
                chosen[name].append(path)
    os.makedirs(index_dir, exist_ok=True)
    for name, paths in chosen.items():
        with open(os.path.join(index_dir, f"{name}_index.txt"), "w") as f:
            f.write("".join(path + "\n" for path in paths))
    return {name: len(paths) for name, paths in chosen.items()}


def main(argv=None):
    parser = argparse.ArgumentParser(description="Raw parquet recordings -> .pt windows -> index files")
    parser.add_argument("-raw", required=True, help="Folder of parquet files, e.g. .../2026-04-14-Field-Site/raw.")
    parser.add_argument("-out", required=True, help="Output folder: writes <out>/samples and <out>/indices.")
    parser.add_argument("-train_runs", type=int, nargs="+", required=True, help="Runs of the train split.")
    parser.add_argument("-val_runs", type=int, nargs="*", default=[], help="Runs of the val split.")
    parser.add_argument("-test_runs", type=int, nargs="*", default=[], help="Runs of the test split.")
    parser.add_argument("-train_minutes", type=float, help="Cut the train runs in time: their first N minutes train ...")
    parser.add_argument("-val_minutes", type=float, help="... and their last N minutes validate.")
    parser.add_argument("-workers", type=int, default=8, help="Processes converting (run, node) pairs in parallel.")
    args = parser.parse_args(argv)
    if (args.train_minutes is None) != (args.val_minutes is None):
        parser.error("give both -train_minutes and -val_minutes, or neither")

    sample_dir = os.path.join(args.out, "samples")
    all_runs = args.train_runs + args.val_runs + args.test_runs
    counts = convert_site(args.raw, sample_dir, runs=all_runs, workers=args.workers)
    for (run, node), n in counts.items():
        print(f"run {run} {node}: {n} windows")
    print(f"{sum(counts.values())} windows in {sample_dir}")

    split = {name: r for name, r in [("train", args.train_runs), ("val", args.val_runs), ("test", args.test_runs)] if r}
    minutes = None
    if args.train_minutes is not None:
        minutes = {"train": args.train_minutes, "val": args.val_minutes}
    index_dir = os.path.join(args.out, "indices")
    counts = write_index_files(sample_dir, index_dir, split, minutes=minutes, runs=read_runs(args.raw))
    for name, n in counts.items():
        print(f"{name}_index.txt: {n} files")


if __name__ == "__main__":
    main()
