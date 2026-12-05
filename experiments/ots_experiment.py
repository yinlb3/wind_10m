#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Run the unified optimal-threshold speed correction as experiment 6.

Scheme 1 pools every station and lead time in each fold's training years.
It selects forecast thresholds by cumulative threat score and applies a
continuous piecewise-linear mapping. Raw NWP direction is retained but is
not evaluated. Predictions and scores are isolated from the five main models.

Founded in 2026-12-05
Modified in 2026-12-05
@author: yinlb
"""

import argparse
import os
import pathlib
import time
import typing

import numpy as np
import pandas as pd

from experiments import experiment_common as common
from src import workflow
from train import uv_to_ds
from verify import ScoreAcc

OBS_THRESHOLDS = (0.3, 1.6, 3.4, 5.5, 8.0)
BIN_SIZE = 0.1
MAX_SPEED = 60.0
MIN_SAMPLES = 100
MODEL_NAME = 'OTS-1'
SPEED_SCORE_KEYS = (
    'n_ws', 'ws_cc', 'ws_mae', 'ws_rmse', 'ws_bias', 'ws_mre',
    'ws_oa', 'ws_kappa', 'ws_ts1', 'ws_ts2', 'ws_ts3', 'ws_ts4',
    'ws_ts5', 'ws_ts6', 'ws_ts7', 'ws_ts8',
)


def _obs_thresholds(values: typing.Sequence[float]) -> tuple:
    """Validate and return strictly increasing observation thresholds."""
    out = tuple(float(value) for value in values)
    if not out or any(not np.isfinite(value) or value <= 0 for value in out):
        raise ValueError('Observation thresholds must be finite and positive')
    if any(right <= left for left, right in zip(out, out[1:])):
        raise ValueError('Observation thresholds must be strictly increasing')
    return out


def joint_histogram(
    nwp: np.ndarray, obs: np.ndarray, bin_size: float = BIN_SIZE,
    max_speed: float = MAX_SPEED,
) -> np.ndarray:
    """Accumulate valid forecast/observation pairs into fixed-width bins.

    Values above ``max_speed`` are retained in the uppermost bin. Non-finite
    and negative pairs are excluded.

    Args:
        nwp: Raw NWP wind speeds.
        obs: Cleaned observed wind speeds.
        bin_size: Histogram bin width in m/s.
        max_speed: Upper histogram bound in m/s.

    Returns:
        np.ndarray: Integer joint counts with forecast and observation axes.
    """
    nwp_val = np.asarray(nwp)
    obs_val = np.asarray(obs)
    if nwp_val.shape != obs_val.shape:
        raise ValueError('Forecast and observation shapes must match')
    if bin_size <= 0 or max_speed <= bin_size:
        raise ValueError('Histogram bounds and bin size must be positive')
    keep = (
        np.isfinite(nwp_val) & np.isfinite(obs_val)
        & (nwp_val >= 0) & (obs_val >= 0)
    )
    n_bins = int(np.ceil(max_speed / bin_size))
    forecast = np.asarray(nwp_val[keep], dtype=np.float64)
    observed = np.asarray(obs_val[keep], dtype=np.float64)
    forecast_bin = np.minimum(
        np.floor(forecast / bin_size + 1e-6).astype(np.int64), n_bins - 1
    )
    observed_bin = np.minimum(
        np.floor(observed / bin_size + 1e-6).astype(np.int64), n_bins - 1
    )
    flat = forecast_bin * n_bins + observed_bin
    counts = np.bincount(flat, minlength=n_bins * n_bins)
    return counts.reshape(n_bins, n_bins).astype(np.int64, copy=False)


def fit_histogram(
    histogram: np.ndarray, bin_size: float = BIN_SIZE,
    max_speed: float = MAX_SPEED,
    obs_thresholds: typing.Sequence[float] = OBS_THRESHOLDS,
    min_samples: int = MIN_SAMPLES,
) -> dict:
    """Select monotone forecast thresholds from a joint histogram.

    For each observed exceedance threshold, cumulative threat score is
    evaluated from the same joint counts. Thresholds are fitted from high to
    low observed speeds so every selected forecast threshold is bounded by
    the preceding higher-speed threshold.

    Args:
        histogram: Joint counts returned by :func:`joint_histogram`.
        bin_size: Histogram bin width in m/s.
        max_speed: Upper histogram bound in m/s.
        obs_thresholds: Observed exceedance thresholds in m/s.
        min_samples: Minimum valid pairs for a learned mapping.

    Returns:
        dict: JSON-serializable mapping parameters and training diagnostics.
    """
    thresholds = _obs_thresholds(obs_thresholds)
    hist = np.asarray(histogram, dtype=np.int64)
    if hist.ndim != 2 or hist.shape[0] != hist.shape[1]:
        raise ValueError('The joint histogram must be a square matrix')
    n_samples = int(hist.sum())
    if n_samples < min_samples:
        return {
            'obs_thresholds': list(thresholds),
            'forecast_thresholds': list(thresholds),
            'ts': [np.nan] * len(thresholds),
            'n_samples': n_samples,
            'fallback': True,
            'bin_size': float(bin_size),
            'max_speed': float(max_speed),
        }

    n_bins = hist.shape[0]
    suffix = np.zeros((n_bins + 1, n_bins + 1), dtype=np.int64)
    suffix[:n_bins, :n_bins] = (
        hist[::-1, ::-1].cumsum(axis=0).cumsum(axis=1)[::-1, ::-1]
    )
    selected = list()
    scores = list()
    upper = n_bins
    for threshold in reversed(thresholds):
        obs_bin = min(int(round(threshold / bin_size)), n_bins)
        event_count = int(suffix[0, obs_bin])
        if event_count == 0:
            chosen = min(upper, obs_bin)
            selected.append(float(chosen * bin_size))
            scores.append(np.nan)
            upper = chosen
            continue
        candidates = np.arange(1, upper + 1, dtype=np.int64)
        if candidates.size == 0:
            candidates = np.array([0], dtype=np.int64)
        hits = suffix[candidates, obs_bin]
        denominator = (
            suffix[candidates, 0] + event_count - hits
        )
        ts = np.divide(
            hits, denominator,
            out=np.zeros(hits.shape, dtype=np.float64), where=denominator > 0,
        )
        best_score = float(ts.max())
        best = np.flatnonzero(ts == best_score)
        chosen = int(candidates[best[-1]])
        selected.append(float(chosen * bin_size))
        scores.append(best_score)
        upper = chosen
    return {
        'obs_thresholds': list(thresholds),
        'forecast_thresholds': list(reversed(selected)),
        'ts': list(reversed(scores)),
        'n_samples': n_samples,
        'fallback': False,
        'bin_size': float(bin_size),
        'max_speed': float(max_speed),
    }


def fit_ots(
    nwp: np.ndarray, obs: np.ndarray,
    obs_thresholds: typing.Sequence[float] = OBS_THRESHOLDS,
    bin_size: float = BIN_SIZE, max_speed: float = MAX_SPEED,
    min_samples: int = MIN_SAMPLES,
) -> dict:
    """Fit scheme 1 directly from forecast and observation arrays.

    Args:
        nwp: Raw NWP wind speeds.
        obs: Cleaned observed wind speeds.
        obs_thresholds: Observed exceedance thresholds in m/s.
        bin_size: Histogram bin width in m/s.
        max_speed: Upper histogram bound in m/s.
        min_samples: Minimum valid pairs for a learned mapping.

    Returns:
        dict: Mapping parameters and training diagnostics.
    """
    histogram = joint_histogram(nwp, obs, bin_size, max_speed)
    return fit_histogram(
        histogram, bin_size, max_speed, obs_thresholds, min_samples
    )


def apply_ots(
    nwp: np.ndarray, forecast_thresholds: typing.Sequence[float],
    obs_thresholds: typing.Sequence[float] = OBS_THRESHOLDS,
) -> np.ndarray:
    """Apply a continuous piecewise-linear OTS mapping.

    The first and last segments pass through the origin and the last fitted
    knot, respectively, following the legacy scheme. Repeated forecast
    thresholds are collapsed by keeping their highest observation threshold.

    Args:
        nwp: Raw NWP wind speeds to correct.
        forecast_thresholds: Fitted nondecreasing positive thresholds.
        obs_thresholds: Matching observed thresholds.

    Returns:
        np.ndarray: Float32 corrected speeds; invalid inputs remain NaN.
    """
    observed = _obs_thresholds(obs_thresholds)
    forecast = [float(value) for value in forecast_thresholds]
    if len(forecast) != len(observed):
        raise ValueError('Forecast and observation threshold counts differ')
    if any(not np.isfinite(value) or value <= 0 for value in forecast):
        raise ValueError('Forecast thresholds must be finite and positive')
    if any(right < left for left, right in zip(forecast, forecast[1:])):
        raise ValueError('Forecast thresholds must be nondecreasing')
    x_knots = list()
    y_knots = list()
    for x_value, y_value in zip(forecast, observed):
        if x_knots and x_value == x_knots[-1]:
            y_knots[-1] = y_value
        else:
            x_knots.append(x_value)
            y_knots.append(y_value)

    values = np.asarray(nwp)
    valid = np.isfinite(values) & (values >= 0)
    source = values[valid].astype(np.float64)
    corrected = np.interp(source, x_knots, y_knots)
    low = source < x_knots[0]
    corrected[low] = source[low] / x_knots[0] * y_knots[0]
    high = source > x_knots[-1]
    corrected[high] = source[high] / x_knots[-1] * y_knots[-1]
    out = np.full(values.shape, np.nan, dtype=np.float32)
    out[valid] = corrected.astype(np.float32)
    return out


def nwp_direction_speed(arrays: dict, marker: float) -> typing.Tuple:
    """Return raw NWP direction and speed from the surface u/v columns."""
    raw = uv_to_ds(arrays['x'][..., 3:5], marker)
    return raw[..., 0], raw[..., 1]


def _identity(
    stations: typing.Sequence[str], year: int, train_years: list,
    obs_thresholds: tuple, bin_size: float, max_speed: float,
) -> dict:
    """Build the immutable identity of one fold checkpoint."""
    return {
        'method': MODEL_NAME,
        'scheme': 'unified',
        'year': int(year),
        'train_years': train_years,
        'stations': list(stations),
        'obs_thresholds': list(obs_thresholds),
        'bin_size': float(bin_size),
        'max_speed': float(max_speed),
    }


def run_fold(
    stations: typing.Sequence[str], cfg: dict, year: int,
    out_dir: pathlib.Path,
    obs_thresholds: typing.Sequence[float] = OBS_THRESHOLDS,
    bin_size: float = BIN_SIZE, max_speed: float = MAX_SPEED,
    loader: typing.Callable = workflow.load_arrays,
) -> dict:
    """Fit and apply one held-out-year scheme 1 prediction.

    Existing complete folds are reused. Interrupted predictions are rebuilt
    through a temporary NPY file and atomically moved into place.

    Args:
        stations: Station IDs in output order.
        cfg: Configuration dictionary.
        year: Held-out forecast-initial year.
        out_dir: Isolated experiment output directory.
        obs_thresholds: Observed exceedance thresholds in m/s.
        bin_size: Histogram bin width in m/s.
        max_speed: Upper histogram bound in m/s.
        loader: Station-array loader, injectable for synthetic tests.

    Returns:
        dict: Fold mapping, speed scores, and serialized score accumulator.
    """
    begin = time.time()
    out_dir = pathlib.Path(out_dir)
    checkpoint_dir = out_dir / 'checkpoints'
    pred_dir = out_dir / 'pred'
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    pred_dir.mkdir(parents=True, exist_ok=True)
    slices = workflow.year_slices(cfg)
    if year not in slices:
        raise ValueError('Unknown held-out year: {0}'.format(year))
    train_years = [other for other in sorted(slices) if other != year]
    train_index = np.concatenate([
        np.arange(*slices[other]) for other in train_years
    ])
    thresholds = _obs_thresholds(obs_thresholds)
    identity = _identity(
        stations, year, train_years, thresholds, bin_size, max_speed
    )
    checkpoint = checkpoint_dir / 'fit_{0}.json'.format(year)
    pred_path = pred_dir / 'ots_1_{0}.npy'.format(year)
    start, end = slices[year]
    shape = (end - start, len(workflow.target_hours(cfg)), len(stations), 2)
    if checkpoint.exists():
        payload = common.read_json(checkpoint)
        if any(payload[key] != value for key, value in identity.items()):
            raise ValueError('OTS fold checkpoint identity mismatch')
        if pred_path.exists():
            if np.load(pred_path, mmap_mode='r').shape != shape:
                raise ValueError('OTS prediction shape mismatch')
            return payload
        mapping = payload['mapping']
    else:
        if pred_path.exists():
            raise ValueError('OTS prediction exists without its fit checkpoint')
        histogram = None
        for index, station in enumerate(stations, 1):
            arrays = loader(station, cfg)
            if arrays is not None:
                _, speed = nwp_direction_speed(
                    arrays, float(cfg['obs']['calm_marker'])
                )
                block = joint_histogram(
                    speed[train_index], arrays['spd'][train_index],
                    bin_size, max_speed,
                )
                histogram = block if histogram is None else histogram + block
            if index % 10 == 0 or index == len(stations):
                print(
                    'OTS-1 fit {0}: {1}/{2} stations'.format(
                        year, index, len(stations)
                    ),
                    flush=True,
                )
        if histogram is None:
            histogram = joint_histogram(
                np.array([]), np.array([]), bin_size, max_speed
            )
        mapping = fit_histogram(
            histogram, bin_size, max_speed, thresholds, MIN_SAMPLES
        )

    marker = float(cfg['obs']['calm_marker'])
    acc = ScoreAcc(marker)
    temporary = pred_dir / 'ots_1_{0}.tmp.npy'.format(year)
    prediction = np.lib.format.open_memmap(
        temporary, mode='w+', dtype=np.float32, shape=shape
    )
    prediction[:] = np.nan
    for index, station in enumerate(stations, 1):
        arrays = loader(station, cfg)
        if arrays is None:
            continue
        direction, speed = nwp_direction_speed(arrays, marker)
        corrected = apply_ots(
            speed[start:end], mapping['forecast_thresholds'], thresholds
        )
        raw_direction = direction[start:end]
        prediction[:, :, index - 1, 0] = raw_direction
        prediction[:, :, index - 1, 1] = corrected
        observed_speed = arrays['spd'][start:end]
        mask_ws = np.isfinite(observed_speed) & np.isfinite(corrected)
        mask_wd = np.zeros(mask_ws.shape, dtype=bool)
        acc.add(
            arrays['dir'][start:end], observed_speed,
            raw_direction, corrected, mask_ws, mask_wd,
        )
        if index % 10 == 0 or index == len(stations):
            print(
                'OTS-1 predict {0}: {1}/{2} stations'.format(
                    year, index, len(stations)
                ),
                flush=True,
            )
    prediction.flush()
    del prediction
    os.replace(temporary, pred_path)
    result = acc.result()
    scores = {key: result[key] for key in SPEED_SCORE_KEYS}
    payload = {
        **identity,
        'mapping': mapping,
        'scores': scores,
        'acc': common.acc_to_dict(acc),
        'prediction_shape': list(shape),
        'sample_scope': 'OTS-1 own valid speed samples',
        'direction': 'Raw NWP direction retained and not evaluated',
        'elapsed_seconds': time.time() - begin,
    }
    common.atomic_json(checkpoint, payload)
    return payload


def _write_csv(frame: pd.DataFrame, path: pathlib.Path) -> None:
    """Write one score table through an atomic sibling replacement."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    frame.to_csv(temporary, index=False, encoding='utf-8-sig')
    os.replace(temporary, path)


def main(
    limit: int = 0, years_wanted: typing.Optional[list] = None,
    output_dir: typing.Optional[str] = None,
) -> None:
    """Run resumable scheme 1 folds and aggregate own-sample speed scores."""
    cfg = workflow.load_config()
    stations = workflow.station_ids(cfg)
    if limit:
        stations = stations[:limit]
    all_years = sorted(workflow.year_slices(cfg))
    years = years_wanted or all_years
    unknown = set(years) - set(all_years)
    if unknown:
        raise ValueError('Unknown years: {0}'.format(sorted(unknown)))
    out_dir = (
        pathlib.Path(output_dir) if output_dir
        else common.experiment_root(cfg) / 'exp6_ots'
    )
    payloads = [
        run_fold(stations, cfg, year, out_dir) for year in years
    ]
    total = ScoreAcc(float(cfg['obs']['calm_marker']))
    year_rows = list()
    for payload in payloads:
        total.merge(common.acc_from_dict(payload['acc']))
        year_rows.append({
            'model': MODEL_NAME,
            'year': payload['year'],
            **payload['scores'],
        })
    overall = total.result()
    overall = {key: overall[key] for key in SPEED_SCORE_KEYS}
    overall.update(model=MODEL_NAME, sample_scope='OTS-1 own valid speeds')
    _write_csv(
        pd.DataFrame(year_rows), out_dir / 'tables' / 'exp6_ots_by_year.csv'
    )
    _write_csv(
        pd.DataFrame([overall]), out_dir / 'tables' / 'exp6_ots_overall.csv'
    )
    common.atomic_json(out_dir / 'complete.json', {
        'experiment': 6,
        'method': MODEL_NAME,
        'scheme': 'unified',
        'scope': 'formal' if not limit and years == all_years else 'smoke',
        'stations': len(stations),
        'years': years,
    })
    print('Experiment 6 output: {0}'.format(out_dir), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--limit', type=int, default=0)
    parser.add_argument('--years', type=str, default='')
    parser.add_argument('--output-dir', type=str, default='')
    args = parser.parse_args()
    main(
        limit=args.limit,
        years_wanted=[
            int(item) for item in args.years.split(',') if item.strip()
        ] or None,
        output_dir=args.output_dir or None,
    )
