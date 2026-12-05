#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Diagnose LightGBM-B, cross-fit speed calibration, and evaluate an A+B hybrid.

Founded in 2026-11-30
Modified in 2026-12-05
@author: yinlb
"""

import argparse
import os
import pathlib
import typing

import numpy as np
import pandas as pd

from experiments import experiment_common as common
import verify
from src import workflow
from train import CALM_SPEED, MODELS
from core.memory import station_block_size

GLOBAL_CAL = 'B-global-cal'
STATION_CAL = 'B-station-cal'
HYBRID = 'A-speed+B-direction'
EVAL_MODELS = ('LightGBM-A', 'LightGBM-B', GLOBAL_CAL, STATION_CAL, HYBRID)


def fit_affine(
    predictor: np.ndarray, target: np.ndarray,
    fallback: typing.Tuple[float, float] = (1.0, 0.0),
) -> typing.Tuple[float, float]:
    """Fit target = slope * predictor + intercept on mutually finite rows.

    Args:
        predictor: Predictor values.
        target: Target values.
        fallback: Parameters used with insufficient rows or zero variance.

    Returns:
        tuple: Slope and intercept.
    """
    x = np.asarray(predictor, dtype=np.float64)
    y = np.asarray(target, dtype=np.float64)
    keep = np.isfinite(x) & np.isfinite(y)
    x = x[keep]
    y = y[keep]
    if len(x) < 2:
        return fallback
    sums = np.array([
        len(x), x.sum(), y.sum(), np.sum(x * x), np.sum(x * y)
    ])
    return affine_from_sums(sums, fallback)


def affine_from_sums(
    sums: np.ndarray, fallback: typing.Tuple[float, float] = (1.0, 0.0),
) -> typing.Tuple[float, float]:
    """Recover affine parameters from n/x/y/xx/xy regression sums."""
    n, sx, sy, sxx, sxy = np.asarray(sums, dtype=np.float64)
    variance = n * sxx - sx * sx
    if n < 2 or variance <= 1e-12:
        return fallback
    slope = (n * sxy - sx * sy) / variance
    intercept = (sy - slope * sx) / n
    return float(slope), float(intercept)


def apply_calibration(
    direction: np.ndarray, speed: np.ndarray,
    slope: typing.Union[float, np.ndarray],
    intercept: typing.Union[float, np.ndarray], marker: float,
) -> typing.Tuple[np.ndarray, np.ndarray]:
    """Calibrate B speed while retaining B direction and A-style calm rules."""
    calibrated = speed * slope + intercept
    calm = np.isfinite(calibrated) & (
        (calibrated == marker) | (calibrated < CALM_SPEED)
    )
    calibrated = np.where(calm, np.maximum(calibrated, CALM_SPEED), calibrated)
    out_dir = np.where(calm, marker, direction).astype(np.float32)
    return out_dir, calibrated.astype(np.float32)


def make_hybrid(a: np.ndarray, b: np.ndarray, marker: float) -> np.ndarray:
    """Combine A speed with B direction using A speed for calm labels."""
    speed = a[..., 1].astype(np.float32).copy()
    calm = (speed == marker) | (speed < CALM_SPEED)
    speed = np.where(calm, np.maximum(speed, CALM_SPEED), speed)
    direction = np.where(calm, marker, b[..., 0])
    return np.stack([direction, speed], axis=-1).astype(np.float32)


def _regression_sums(obs: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """Accumulate per-station affine regression sums over samples and leads."""
    keep = np.isfinite(obs) & np.isfinite(pred)
    x = np.where(keep, pred, 0.0)
    y = np.where(keep, obs, 0.0)
    axes = (0, 1)
    return np.stack([
        keep.sum(axis=axes), x.sum(axis=axes), y.sum(axis=axes),
        (x * x).sum(axis=axes), (x * y).sum(axis=axes),
    ], axis=-1).astype(np.float64)


def _new_diagnostics(n_station: int) -> dict:
    """Create count/sum/squared-error arrays for each diagnostic group."""
    return {
        'grade': [np.zeros(9), np.zeros(9), np.zeros(9)],
        'lead': [np.zeros(80), np.zeros(80), np.zeros(80)],
        'month': [np.zeros(12), np.zeros(12), np.zeros(12)],
        'station': [
            np.zeros(n_station), np.zeros(n_station), np.zeros(n_station)
        ],
    }


def _update_group(stats: list, error: np.ndarray, labels: np.ndarray) -> None:
    """Add grouped count, signed error, and squared error sums."""
    valid = np.isfinite(error) & (labels >= 0)
    group = labels[valid].astype(np.int64)
    values = error[valid]
    size = len(stats[0])
    stats[0] += np.bincount(group, minlength=size)
    stats[1] += np.bincount(group, weights=values, minlength=size)
    stats[2] += np.bincount(group, weights=values * values, minlength=size)


def _update_diagnostics(
    stats: dict, error: np.ndarray, ob_spd: np.ndarray,
    labels: dict, first: int,
) -> None:
    """Update B error diagnostics for one station block."""
    _update_group(stats['grade'], error, verify.speed_grade(ob_spd))
    n_station = error.shape[2]
    _update_group(
        stats['lead'], error,
        np.broadcast_to(labels['lead'][..., None], error.shape),
    )
    _update_group(
        stats['month'], error,
        np.broadcast_to(labels['month'][..., None], error.shape),
    )
    valid = np.isfinite(error)
    station = stats['station']
    station[0][first:first + n_station] += valid.sum(axis=(0, 1))
    station[1][first:first + n_station] += np.nansum(error, axis=(0, 1))
    station[2][first:first + n_station] += np.nansum(
        error * error, axis=(0, 1)
    )


def _collect_year(year: int, stations: list, cfg: dict) -> dict:
    """Collect calibration sums and own-sample B diagnostics for one year."""
    pred = verify.load_pred(cfg, 'LightGBM-B', year, len(stations))
    if pred is None:
        raise FileNotFoundError(
            'Missing LightGBM-B prediction for ' + str(year)
        )
    slices = workflow.year_slices(cfg)
    start, end = slices[year]
    labels = {
        key: value[start:end] for key, value in verify.time_labels(cfg).items()
    }
    sums = np.zeros((len(stations), 5), dtype=np.float64)
    diagnostics = _new_diagnostics(len(stations))
    block_size = station_block_size(len(stations), pred.shape[1], 3)
    for first in range(0, len(stations), block_size):
        last = min(first + block_size, len(stations))
        ob_dir, ob_spd = verify.load_obs(cfg, stations[first:last], year)
        del ob_dir
        pr_spd = pred[:, :, first:last, 1]
        sums[first:last] = _regression_sums(ob_spd, pr_spd)
        error = pr_spd - ob_spd
        _update_diagnostics(diagnostics, error, ob_spd, labels, first)
        print('  B diagnostics {0}: {1}/{2}'.format(year, last, len(stations)),
              flush=True)
    return {
        'year': year,
        'sums': sums.tolist(),
        'diagnostics': {
            key: [array.tolist() for array in value]
            for key, value in diagnostics.items()
        },
    }


def _parameters(sums_by_year: dict, year: int) -> tuple:
    """Fit global/station calibrators on all years except the evaluated year."""
    total = sum(
        value for other, value in sums_by_year.items() if other != year
    )
    global_params = affine_from_sums(total.sum(axis=0))
    station_params = np.array([
        affine_from_sums(row, global_params) for row in total
    ])
    return global_params, station_params


def _evaluate_year(year: int, stations: list, cfg: dict, sums: dict) -> dict:
    """Evaluate B, two calibrations, and A+B on common samples."""
    marker = float(cfg['obs']['calm_marker'])
    global_params, station_params = _parameters(sums, year)
    baseline = {
        name: verify.load_pred(cfg, name, year, len(stations))
        for name in MODELS
    }
    if any(pred is None for pred in baseline.values()):
        raise FileNotFoundError('Baseline prediction missing for ' + str(year))
    acc = {name: verify.ScoreAcc(marker) for name in EVAL_MODELS}
    n_hour = baseline['LightGBM-B'].shape[1]
    block_size = station_block_size(len(stations), n_hour, 7)
    for first in range(0, len(stations), block_size):
        last = min(first + block_size, len(stations))
        block = {
            name: pred[:, :, first:last, :] for name, pred in baseline.items()
        }
        ob_dir, ob_spd = verify.load_obs(cfg, stations[first:last], year)
        mask_ws, mask_wd = verify.common_masks(
            ob_dir, ob_spd, list(block.values()), marker
        )
        a = block['LightGBM-A']
        b = block['LightGBM-B']
        global_dir, global_spd = apply_calibration(
            b[..., 0], b[..., 1], *global_params, marker
        )
        station_dir, station_spd = apply_calibration(
            b[..., 0], b[..., 1],
            station_params[first:last, 0][None, None, :],
            station_params[first:last, 1][None, None, :], marker,
        )
        hybrid = make_hybrid(a, b, marker)
        variants = {
            'LightGBM-A': a,
            'LightGBM-B': b,
            GLOBAL_CAL: np.stack([global_dir, global_spd], axis=-1),
            STATION_CAL: np.stack([station_dir, station_spd], axis=-1),
            HYBRID: hybrid,
        }
        for name, pred in variants.items():
            acc[name].add(
                ob_dir, ob_spd, pred[..., 0], pred[..., 1],
                mask_ws, mask_wd,
            )
        print('  B evaluation {0}: {1}/{2}'.format(year, last, len(stations)),
              flush=True)
    scores = {}
    for name in EVAL_MODELS:
        scores[name] = acc[name].result()
        scores[name]['model'] = name
        scores[name]['year'] = year
    return {
        'year': year,
        'scores': scores,
        'acc': {name: common.acc_to_dict(acc[name]) for name in EVAL_MODELS},
        'global_params': global_params,
        'station_params': station_params.tolist(),
    }


def _write_csv(frame: pd.DataFrame, path: pathlib.Path) -> None:
    """Write one table atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    frame.to_csv(temporary, index=False, encoding='utf-8-sig')
    os.replace(temporary, path)


def _diagnostic_rows(payloads: dict, stations: list) -> dict:
    """Merge annual B diagnostics and convert them to output tables."""
    merged = _new_diagnostics(len(stations))
    for payload in payloads.values():
        for key, value in payload['diagnostics'].items():
            for index in range(3):
                merged[key][index] += np.asarray(value[index])
    tables = {}
    for key, value in merged.items():
        count, total, square = value
        labels = stations if key == 'station' else list(range(len(count)))
        frame = pd.DataFrame({
            key: labels,
            'n_ws': count.astype(np.int64),
            'ws_bias': np.divide(
                total, count, out=np.full_like(total, np.nan), where=count > 0
            ),
            'ws_rmse': np.sqrt(
                np.divide(square, count, out=np.full_like(square, np.nan),
                          where=count > 0)
            ),
            'sample_scope': 'LightGBM-B own finite speed samples',
        })
        tables[key] = frame
    return tables


def main(limit: int = 0, output_dir: typing.Optional[str] = None) -> None:
    """Run resumable B diagnostics, calibration, and hybrid evaluation."""
    cfg = workflow.load_config()
    stations = workflow.station_ids(cfg)
    if limit:
        stations = stations[:limit]
    years = sorted(workflow.year_slices(cfg))
    out_dir = (
        pathlib.Path(output_dir) if output_dir
        else common.experiment_root(cfg) / 'exp3_models'
    )
    diag_dir = out_dir / 'diagnostics'
    eval_dir = out_dir / 'evaluation'
    table_dir = out_dir / 'tables'
    for path in (diag_dir, eval_dir, table_dir):
        path.mkdir(parents=True, exist_ok=True)
    collected = {}
    for year in years:
        path = diag_dir / '{0}.json'.format(year)
        if path.exists():
            collected[year] = common.read_json(path)
        else:
            collected[year] = _collect_year(year, stations, cfg)
            common.atomic_json(path, collected[year])
    sums = {
        year: np.asarray(payload['sums'], dtype=np.float64)
        for year, payload in collected.items()
    }
    for key, frame in _diagnostic_rows(collected, stations).items():
        _write_csv(frame, table_dir / 'b_diagnostics_{0}.csv'.format(key))

    totals = {
        name: verify.ScoreAcc(float(cfg['obs']['calm_marker']))
        for name in EVAL_MODELS
    }
    year_rows = list()
    param_rows = list()
    for year in years:
        path = eval_dir / '{0}.json'.format(year)
        if path.exists():
            payload = common.read_json(path)
        else:
            payload = _evaluate_year(year, stations, cfg, sums)
            common.atomic_json(path, payload)
        year_rows.extend(payload['scores'].values())
        global_params = payload['global_params']
        station_params = np.asarray(payload['station_params'])
        for index, station in enumerate(stations):
            param_rows.append({
                'year': year,
                'station': station,
                'global_slope': global_params[0],
                'global_intercept': global_params[1],
                'station_slope': station_params[index, 0],
                'station_intercept': station_params[index, 1],
            })
        for name in EVAL_MODELS:
            totals[name].merge(common.acc_from_dict(payload['acc'][name]))
    overall_rows = list()
    for name in EVAL_MODELS:
        row = totals[name].result()
        row['model'] = name
        overall_rows.append(row)
    _write_csv(pd.DataFrame(overall_rows), table_dir / 'exp3_overall.csv')
    _write_csv(pd.DataFrame(year_rows), table_dir / 'exp3_by_year.csv')
    _write_csv(pd.DataFrame(param_rows), table_dir / 'calibration_params.csv')
    common.atomic_json(out_dir / 'run_manifest.json', {
        'experiment': 3,
        'diagnostic_samples': 'B own finite speed samples',
        'evaluation_samples': 'original five-model common samples',
        'calibration': 'leave-one-year-out affine fit on other OOF years',
        'validation_limitation': (
            'Cross-fitted secondary analysis, not independent nested '
            'confirmation; other-year base predictions come from models '
            'whose training folds differ.'
        ),
    })
    common.atomic_json(out_dir / 'complete.json', {
        'experiment': 3,
        'scope': 'smoke' if limit else 'formal',
        'stations': len(stations),
        'years': years,
    })
    print('Experiment 3 output: {0}'.format(out_dir), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--limit', type=int, default=0)
    parser.add_argument('--output-dir', type=str, default='')
    args = parser.parse_args()
    main(limit=args.limit, output_dir=args.output_dir or None)
