# Reference Data and Technical Conventions

> For installation, configuration, and commands, see `README.md`. This document
> preserves the data conventions, verification rules, and product definitions
> needed to reproduce or modify the code.

## 1. Reference Dataset

- Period: 2019–2024.
- Stations: 2411 candidates, 2233 with both factors and observations, and 2187
  after QC.
- Samples: 4384 forecast cycles from 2019-01-01 00 UTC at 12 h intervals.
- Source leads: 3–72 h at 3 h intervals (24 slots), then 78–240 h at 6 h
  intervals (28 slots).
- Evaluation grid: 3–240 h at 3 h intervals (80 slots), declared by the dataset
  YAML.
- Annual cycle counts are derived from the time axis: 732 in leap years and 730
  otherwise. Never split years by a fixed count.

Local YAML overrides hold all real paths; scripts contain no hard-coded paths.

## 2. Inputs and Factor Layout

| File | Shape or format | Purpose |
|---|---|---|
| `data{station_id}.npy` | `(4384, 52, 31)` | NWP factors and the only feature source |
| `sta/{station_id}.csv` | Hourly CSV | Observation target source |
| `sta/2024/{station_id}.csv` | Hourly CSV | Additional 2024 observations, deduplicated by time |

| Source index | Variable | Unit |
|---|---|---|
| 0 / 1 / 2 | 2T / MSL / 2D | K / Pa / K |
| 3 / 4 | 10U / 10V | m/s |
| 5 | Accumulated precipitation | m |
| 6–9 | T at 1000 / 925 / 850 / 700 hPa | K |
| 11–14 | GH at 1000 / 925 / 850 / 700 hPa | gpm |
| 16–19 | RH at 1000 / 925 / 850 / 700 hPa | % |
| 21–24 | U at 1000 / 925 / 850 / 700 hPa | m/s |
| 26–29 | V at 1000 / 925 / 850 / 700 hPa | m/s |
| 10 / 15 / 20 / 25 / 30 | Corresponding 500 hPa columns | Entirely NaN; discarded |

The final 26 factors comprise five surface variables, precipitation, and five
upper-air variables on four levels. Accumulated precipitation is converted to
mm/h before lead interpolation. A different column layout requires an adapter
change; these indices must not be applied blindly.

`label{station_id}.npy` is deprecated. Checks at stations 57687 and 58238 found
that it closely matches NWP 10V rather than independent station observations.
Training on it would fit NWP to itself. Targets must come from cleaned and
aligned hourly station CSV observations.

## 3. Observation Cleaning and Station QC

`src/workflow.py` applies these rules in order:

1. Identify calm code `999017` and missing-value codes before range checks.
2. Convert wind direction `360 → 0`, retain `[0, 360)`, and retain wind speed
   in `[0, 1000)`.
3. Apply direction/speed special-code and pairwise missing-value rules.
4. Reject both direction and speed when adjacent wind speeds jump by more than
   10 m/s.
5. Restore `999017` when the calm marker is present and speed is below 0.3 m/s.
6. Convert missing precipitation codes to NaN and NWP accumulated precipitation
   to mm/h.
7. Deduplicate root-directory and 2024-subdirectory observations by UTC time.

Reference QC removes 46 stations with more than 30% observation missingness.
Outputs are:

- `docs/results/qc/station_qc.csv`
- `docs/results/qc/stations_ok.txt`
- `docs/results/qc/stations_dropped.txt`

## 4. Training and Verification Conventions

Six leave-one-year-out folds include:

- ECMWF-IFS: direct synthesis from 10U/10V;
- PDFM: quantile mapping;
- MLR: multiple linear regression;
- LightGBM-A: speed, sine, and cosine angular encoding;
- LightGBM-B: UV vector decomposition.

Training and verification must cover the same station set. Limited-station or
incomplete-year outputs are smoke checks and must not be mixed with full common-
sample results.

Main tables use wind-speed samples valid in all five models and non-calm wind-
direction samples valid in all five models. Own-sample results are written only
to `*_own_samples.csv` supplements. Direction OA/kappa excludes calm samples;
`--calm-mode include` is reserved for legacy comparisons.

Annual, monthly, lead, hour-of-day, station, and sector summaries are merged
through squared errors, counts, and confusion matrices rather than by averaging
per-fold RMSE. Main outputs are:

- `docs/results/tables/table4_ab.csv`
- `docs/results/tables/table5_overall.csv`
- `docs/results/tables/table5_by_year.csv`
- `docs/results/figures/`

## 5. Cache and Capacity

| `cache.mode` | Stored arrays | Reference size | Purpose |
|---|---|---:|---|
| `none` | No files | 0 | On-demand preprocessing |
| `obs` | `dir/spd/pre` | 2.63 GiB | Rebuild features on demand |
| `full` | `x/dir/spd/pre` | 25.38 GiB | Repeated experiments and unified/per-lead schemes |

Reference sizes correspond to 2233 stations, 4384 samples, 24 hours, and 26
factors. `y/uv` are reconstructed from `dir/spd` on loading, and legacy full
caches remain readable. Estimates cover float32 array payloads but exclude small
NPZ metadata overhead.

Verification uses per-fold memory maps and adaptive station blocks. One 80-slot
fold requires about 46 GB and must not be loaded as a single array.

## 6. Deployment and Modelling Schemes

The deployment product trains on all 52 source slots and outputs 80 slots at 3 h
intervals. Intermediate slots after 72 h are linearly interpolated and contain
no new forecast information. Inputs use the same 26 factors, with precipitation
converted to mm/h.

| Item | Convention |
|---|---|
| Output | `<pred_dir>/../deploy/{station_id}.npz` |
| Arrays | `dir/dir_b/spd/spd_b`, all float32 |
| Reference shape | `(4384, 80)` |
| Reference storage | About 18 GB for A+B across 2187 stations |

A writes `dir/spd`; B writes `dir_b/spd_b`. Inference requires complete features
at all 80 slots and returns NaN otherwise, without forward filling. An A-only
file can be completed with B later.

The four schemes differ only in how LightGBM-A is organized:

| Scheme | Definition |
|---|---|
| Unified | One model pools all stations and lead times |
| Per lead | One model per lead, pooling stations |
| Per station | One model per station |
| Per station and lead | One model for each station/lead pair |

All schemes share training years, held-out years, feature masks, and target
masks. The per-lead scheme rearranges station reads into lead caches and supports
per-lead score and per-fold checkpoints. `--work-dir`, `--result-dir`, and
`--lead-workers` control the cache directory, isolated tables, and outer
parallelism.

## 7. Download Failure and Recovery Conventions

- Requests are serial and organized into half-year slices and station batches.
- Successful responses append station CSVs and atomically update
  `.download_state.json`.
- Changing batch size does not repeat completed slices.
- Empty responses and explicit errors preserve temporary files; later station
  batches continue.
- Empty responses are not retried immediately; explicit errors default to two
  attempts.
- Stations are finalized independently after all slices; a station without any
  observations receives a header-only CSV.
- Only explicit `--restart` clears incomplete state and temporary CSVs.
- `download.log` is a single rotating file with at most one backup.
- Real requests require `~/.nmcdev/config.ini`; offline workflows and synthetic
  tests do not load the client.
