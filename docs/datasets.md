# Datasets

The finetuning sets ICT and Field site 2026 come from field deployments. ICT is the test site of the Illinois Center for Transportation in Rantoul, Illinois. In each one, a **single vehicle** drives a fixed route past a set of sensor nodes. Every node records ground vibration with a geophone and sound with a microphone. GPS on the vehicle gives its distance to every node once per second. This page describes these two deployments: where the nodes were, which vehicles drove, how the runs are split, and what a vehicle passing a node looks like in both modalities.

The figures are made from the raw recordings by [`docs/scripts/dataset_figures.py`](scripts/dataset_figures.py):

```bash
python docs/scripts/dataset_figures.py --raw /path/to/raw
```

## At a glance

| | ICT | Field site 2026 |
|---|---|---|
| Date | 2024-03-29 | 2026-04-14 |
| Raw folder | `2024-03-29-ICT/raw` | `2026-04-14-Field-Site/raw` |
| Sensor nodes | 8 Raspberry Shake nodes: `rs1`, `rs2`, `rs3`, `rs5`, `rs6`, `rs7`, `rs8`, `rs10` | 8, same names |
| Layout | two lines of four nodes, 30–38 m apart, on either side of an oval loop on a concrete pad, about 160 m end to end | spread over about 190 m along two sides of a loop road |
| Seismic | geophone, channel `EH3`, 200 Hz | same |
| Acoustic | microphone, 16 kHz | same |
| Vehicles | Ford Mustang (`mustang`), Mazda MX-5 Miata (`miata`), Mercedes-Benz GLE 350 (`gle350`), Mazda CX-30 (`cx30`) | `kona` (Hyundai), `wagoneer` (Jeep) |
| Runs | 8: per vehicle, one 15-minute run and one 45–50-minute run; the long runs train, the 15-minute runs test | 11: per vehicle, three runs of about 15 minutes (counter-clockwise, clockwise, forward and back), then two or three validation runs of about 5 minutes |
| Recording time | about 4.1 h | about 2.0 h |
| Vehicle position | GPS at 1 Hz, and its distance to every node | same |
| YAML set | `vehicle_classification.ict2024` | `vehicle_classification.field2026` |

## ICT (2024-03-29)

![ICT sensor nodes and a GPS track](assets/datasets/ict_map.jpg)

*Sensor nodes and the Ford Mustang's GPS track in run 0, on satellite imagery.[^imagery]*

The eight nodes sit in two lines on either side of a paved oval. The vehicle drives laps of the oval, so it passes every node on each lap, a few metres away.

### Runs

From `run_ids.parquet`. The length is the run's start-to-end time; a single node's recording can have gaps. The set is as recorded; VibroFM uses the runs the other way round: the long runs train, and the 15-minute runs validate and test.

| Run | Vehicle | Set | Start (UTC) | Length |
|---|---|---|---|---|
| 0 | Ford Mustang | train | 18:42 | 15.0 min |
| 1 | Ford Mustang | test | 18:57 | 46.8 min |
| 2 | Mazda MX-5 Miata | train | 19:55 | 15.0 min |
| 3 | Mazda MX-5 Miata | test | 20:10 | 50.2 min |
| 4 | Mercedes-Benz GLE 350 | train | 21:20 | 15.0 min |
| 5 | Mercedes-Benz GLE 350 | test | 21:35 | 44.6 min |
| 6 | Mazda CX-30 | train | 22:37 | 15.0 min |
| 7 | Mazda CX-30 | test | 22:52 | 46.5 min |

### A vehicle passing a node

![ICT: each vehicle at its closest pass to a node](assets/datasets/ict_pass.png)

Each column is one vehicle at its closest pass to any node, over all of its runs. The column title gives the run, the node and the closest distance. From top to bottom, the rows are:

1. the vehicle's distance to that node;
2. the seismic waveform and its spectrogram;
3. the acoustic waveform and its spectrogram.

The window is 15 s on either side of the closest approach. Waveforms are raw counts with the mean removed.

For all four vehicles, the seismic and acoustic energy **rise sharply within about 2 s** of the closest approach measured by GPS, which is logged once per second.

## Field site 2026

Recorded on 2026-04-14. The nodes line two sides of a loop road. The comment in the run table names each run's route.

### Runs

From `run_ids.parquet`. The comments are copied as recorded. There is *no* train/test column; the comments mark the validation runs.

| Run | Vehicle | Comment | Start (UTC) | Length |
|---|---|---|---|---|
| 0 | `kona` | Hyundai Anticlocksise | 17:38 | 16.4 min |
| 1 | `kona` | Hyundai Clockwise | 17:56 | 15.9 min |
| 2 | `kona` | Hyundai forward and back | 18:18 | 15.2 min |
| 3 | `kona` | Hyundai counter clockwise validation | 18:35 | 5.3 min |
| 4 | `kona` | Clockwise Hyundai validation | 18:42 | 5.2 min |
| 5 | `kona` | Forward and back Hyundai validation | 18:48 | 5.7 min |
| 6 | `wagoneer` | counterclockwise train | 19:09 | 15.5 min |
| 7 | `wagoneer` | clockwise train | 19:27 | 15.2 min |
| 8 | `wagoneer` | Jeep train forward and back | 19:45 | 16.7 min |
| 9 | `wagoneer` | Jeep validation counter clockwise | 20:15 | 5.3 min |
| 10 | `wagoneer` | Jeep clock Val | 20:22 | 4.0 min |

### A vehicle passing a node

![Field site 2026: each vehicle at its closest pass to a node](assets/datasets/field_site_pass.png)

The layout is the same as the ICT figure. Both vehicles came closest to node `rs7`. The acoustic peak is as clear as at ICT. The seismic channel at `rs7`, however, carries a **steady band around 20–25 Hz** through the whole window, and the vehicle's seismic signature is *weaker* than at ICT.

## Raw files

Each site is one folder of Parquet files, `<raw>/<site>/raw/`:

| File | Columns | Rate |
|---|---|---|
| `run_ids.parquet` | one row per run: `run_id`, `label`, `start_time`, `end_time`, plus `set` (ICT) or `comment` (Field site 2026) | |
| `sensor_location.parquet` | `sensor_id`, `latitude`, `longitude`, plus `terrain` (ICT) | |
| `run<N>_<node>_geo.parquet` (geophone, seismic) | `timestamp` (Unix seconds), `samples` (counts), `channel` (`EH3`) | 200 Hz |
| `run<N>_<node>_mic.parquet` (microphone, audio) | `timestamp`, `samples`, plus `sample_rate` (ICT) or `channel` (Field site 2026) | 16 kHz |
| `run<N>_<node>_dis.parquet` (distance) | `time` (UTC) and the vehicle-to-node distance in metres: column `distance` (ICT) or the vehicle name (Field site 2026) | 1 Hz |
| `run<N>_gps.parquet` (ICT), `run<N>_<vehicle>_gps.parquet` (Field site 2026) | `time`, `latitude`, `longitude`, `elevation` | 1 Hz |

At Field site 2026, the `geo` and `mic` files also keep an `original_timestamp` column next to `timestamp`.

The `mic` files hold about 15 million rows per node and run, so read **only the time range you need**:

```python
import pyarrow.parquet as pq

path = ".../2024-03-29-ICT/raw/run0_rs1_mic.parquet"
t0 = 1711737781.0  # Unix seconds: one minute into ICT run 0
table = pq.read_table(
    path,
    columns=["timestamp", "samples"],
    filters=[("timestamp", ">=", t0), ("timestamp", "<", t0 + 2)],
)
```

### Node coordinates

From `sensor_location.parquet`. All ICT nodes are on concrete.

| Node | ICT latitude, longitude |
|---|---|
| `rs1` | 40.288056, -88.126114 |
| `rs2` | 40.288040, -88.126556 |
| `rs3` | 40.288536, -88.126112 |
| `rs5` | 40.288529, -88.126563 |
| `rs6` | 40.289020, -88.126118 |
| `rs7` | 40.289015, -88.126524 |
| `rs8` | 40.289482, -88.126124 |
| `rs10` | 40.289476, -88.126479 |

## From raw files to training samples

The model does *not* read these files. Training uses windowed `.pt` samples (see [Data, §1](data.md#1-one-sample-on-disk)) listed in index files. [`vibrofm/data/preprocess.py`](../vibrofm/data/preprocess.py) makes both from a deployment's raw folder, and [Appendix 1](../notebooks/appendix/A1_bring_your_own_data.ipynb) walks through it on Field site 2026:

```bash
python -m vibrofm.data.preprocess -raw=/path/to/raw/2026-04-14-Field-Site/raw \
    -out=/path/to/2026-04-14-Field-Site \
    -train_runs 0 1 2 6 7 8 -test_runs 3 4 5 9 10 -train_minutes 10 -val_minutes 5
```

With 8 processes this takes about 20 s. It writes 57,520 windows (3.8 GB) to `<out>/samples` and the index files to `<out>/indices`, which is where the `field2026` set should point (see [Data, §2](data.md#2-index-files-and-the-dataset-yaml)): 28,686 train, 14,333 validation and 12,165 test windows.

ICT's windows come from the same command, with its own split (each vehicle's long run trains, and its 15-minute run tests):

```bash
python -m vibrofm.data.preprocess -raw=/path/to/raw/2024-03-29-ICT/raw \
    -out=/path/to/2024-03-29-ICT -train_runs 1 3 5 7 -val_runs 0 2 4 6
```

That writes 90,170 windows (5.9 GB): 69,357 train and 20,813 validation.

| Step | What `preprocess.py` does |
|---|---|
| Windows | 2 s long, one starting every second from the run's start time (`WINDOW`, `HOP`). A window with any missing sample is skipped. At Field site 2026 that skips 0.1–0.8 % of each run's windows. |
| Resampling | seismic 200 → 100 Hz and audio 16 → 8 kHz, with `scipy.signal.resample_poly`, which low-pass filters first. These are the rates of MOD (Moving Object Detection), the dataset the other pages train on, so a window is `[1, 10, 20]` seismic and `[1, 10, 1600]` audio. The values stay raw counts. |
| Sample | one file per node and window, `run<N>_<node>_<window>.pt`, with the node as the location `shake`. It also holds `label` (the run's vehicles), `distance` (each vehicle's mean distance to the node over the window, in metres), `run`, `node` and `t0`. |
| Split | by run and by time, so overlapping neighbouring windows never land in two splits. `-train_runs`, `-val_runs` and `-test_runs` pick each split's runs. `-train_minutes` and `-val_minutes` also cut every training run in time: its first minutes train, its last minutes validate, and the windows in between are left out. Field site 2026 (`FIELD2026_SPLIT`, `FIELD2026_MINUTES`): the first 10 minutes of runs 0–2 and 6–8 train, their last 5 minutes validate, and runs 3–5, 9 and 10 test. |


| | `ict2024` | `field2026` |
|---|---|---|
| Classes | Mercedes-Benz GLE 350 (`gle350`) 0, Mazda MX-5 Miata (`miata`) 1, Mazda CX-30 (`cx30`) 2, Ford Mustang (`mustang`) 3 | `wagoneer` 0, `kona` 1 |
| Index files | `train_index.txt` and `val_index.txt` from `preprocess.py` (runs 1, 3, 5, 7 train; 0, 2, 4, 6 validate); test uses the validation index | `train_index.txt`, `val_index.txt` and `test_index.txt` from `preprocess.py`: the first 10 minutes of the long runs train, their last 5 minutes validate, and the 5-minute validation runs test |
| Parser | `site` (the YAML's `parser:` key) | `site` (the YAML's `parser:` key) |
| Windows used | only those closer than `distance_threshold` to the vehicle, each labelled with the run's vehicle; farther windows are left out | same |
| `distance_threshold` | 15 m: 4,114 train and 1,251 test windows (6 % of all) | 25 m: 2,944 train, 1,497 validation and 1,182 test windows (10 % of all) |
| `extra` | distance to the vehicle | distance to the vehicle |

The parsers are described in [Data, §3](data.md#3-dataset-classes-vibrofmdatadatasetspy).

[^imagery]: Satellite imagery: Esri World Imagery (Esri, Maxar, Earthstar Geographics, and the GIS User Community), downloaded by the figure script.
