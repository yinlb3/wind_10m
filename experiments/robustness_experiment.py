#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Compute paired-station bootstrap and lead-group robustness summaries.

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
from src import workflow

SEED = 20230718


def paired_bootstrap(
    values_a: np.ndarray, values_baseline: np.ndarray,
    n_bootstraps: int, seed: int,
) -> dict:
    """Bootstrap the station-mean RMSE reduction using paired station draws.

    Args:
        values_a: Per-station RMSE for model A.
        values_baseline: Per-station RMSE for a comparison model.
        n_bootstraps: Number of paired station resamples.
        seed: Random seed.

    Returns:
        dict: Point estimates and percentile confidence intervals.
    """
    a = np.asarray(values_a, dtype=float)
    baseline = np.asarray(values_baseline, dtype=float)
    keep = np.isfinite(a) & np.isfinite(baseline)
    a = a[keep]
    baseline = baseline[keep]
    n_station = len(a)
    if n_station < 2:
        raise ValueError('At least two paired stations are required')
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, n_station, size=(n_bootstraps, n_station))
    mean_a = a[indices].mean(axis=1)
    mean_baseline = baseline[indices].mean(axis=1)
    reductions = mean_baseline - mean_a
    percentages = reductions / mean_baseline * 100.0
    point_a = float(a.mean())
    point_baseline = float(baseline.mean())
    reduction = point_baseline - point_a
    return {
        'n_stations': n_station,
        'n_bootstraps': int(n_bootstraps),
        'seed': int(seed),
        'mean_a': point_a,
        'mean_baseline': point_baseline,
        'reduction': reduction,
        'percent_reduction': reduction / point_baseline * 100.0,
        'reduction_ci_low': float(np.percentile(reductions, 2.5)),
        'reduction_ci_high': float(np.percentile(reductions, 97.5)),
        'percent_ci_low': float(np.percentile(percentages, 2.5)),
        'percent_ci_high': float(np.percentile(percentages, 97.5)),
    }


def original_lead_mask(cfg: dict) -> np.ndarray:
    """Return which target-grid leads exist in the source NWP grid."""
    return np.isin(workflow.target_hours(cfg), workflow.lead_hours(cfg))


def lead_period(hour: float) -> str:
    """Map one lead hour to the approved medium-range period label."""
    if hour <= 72:
        return '3-72 h'
    if hour <= 120:
        return '75-120 h'
    return '123-240 h'


def _write_csv(frame: pd.DataFrame, path: pathlib.Path) -> None:
    """Write one result CSV atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    frame.to_csv(temporary, index=False, encoding='utf-8-sig')
    os.replace(temporary, path)


def _period_rows(frame: pd.DataFrame, hours: np.ndarray, metric: str) -> list:
    """Compute equally weighted model/period summaries of lead RMSE."""
    if len(frame) != len(hours):
        raise ValueError('Lead table length does not match the target grid')
    rows = list()
    for model in frame.columns:
        values = frame[model].to_numpy(dtype=float)
        for period in ('3-72 h', '75-120 h', '123-240 h'):
            keep = np.array([lead_period(hour) == period for hour in hours])
            selected = values[keep]
            selected = selected[np.isfinite(selected)]
            rows.append({
                'metric': metric,
                'model': model,
                'period': period,
                'n_leads': len(selected),
                'mean_rmse': float(selected.mean()),
                'min_rmse': float(selected.min()),
                'max_rmse': float(selected.max()),
                'weighting': 'equal lead slots',
            })
    return rows


def _interpolation_rows(
    frame: pd.DataFrame, hours: np.ndarray, original: np.ndarray, metric: str,
) -> list:
    """Compare original and interpolated lead slots after 72 hours."""
    rows = list()
    late = hours > 72
    for model in frame.columns:
        values = frame[model].to_numpy(dtype=float)
        for is_original, label in ((True, 'original'), (False, 'interpolated')):
            keep = late & (original == is_original)
            selected = values[keep]
            selected = selected[np.isfinite(selected)]
            rows.append({
                'metric': metric,
                'model': model,
                'lead_type': label,
                'n_leads': len(selected),
                'mean_rmse': float(selected.mean()),
                'min_rmse': float(selected.min()),
                'max_rmse': float(selected.max()),
                'weighting': 'equal lead slots after 72 h',
            })
    return rows


def main(
    output_dir: typing.Optional[str] = None,
    result_dir: typing.Optional[str] = None,
    n_bootstraps: int = 2000,
) -> None:
    """Run all table-based robustness analyses without retraining models."""
    cfg = workflow.load_config()
    out_dir = (
        pathlib.Path(output_dir) if output_dir
        else common.experiment_root(cfg) / 'exp5_robustness'
    )
    table_dir = (
        pathlib.Path(result_dir) if result_dir
        else workflow.result_root(cfg) / 'tables'
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    bootstrap_rows = list()
    for metric, filename in (
        ('ws', 'group_station_ws_rmse.csv'),
        ('wd', 'group_station_wd_rmse.csv'),
    ):
        station = pd.read_csv(table_dir / filename, dtype={'station': str})
        for baseline in ('ECMWF-IFS', 'MLR', 'LightGBM-B'):
            row = paired_bootstrap(
                station['LightGBM-A'].to_numpy(),
                station[baseline].to_numpy(),
                n_bootstraps,
                SEED,
            )
            row['metric'] = metric
            row['baseline'] = baseline
            row['estimand'] = 'paired station-mean RMSE reduction'
            bootstrap_rows.append(row)
    _write_csv(
        pd.DataFrame(bootstrap_rows), out_dir / 'bootstrap_station_rmse.csv'
    )

    hours = workflow.target_hours(cfg)
    original = original_lead_mask(cfg)
    period_rows = list()
    interpolation_rows = list()
    lead_files = (
        ('ws', 'group_lead_rmse'), ('wd', 'group_lead_dir_rmse')
    )
    for metric, stem in lead_files:
        frame = pd.read_csv(table_dir / (stem + '.csv'), index_col='group')
        period_rows.extend(_period_rows(frame, hours, metric))
        interpolation_rows.extend(
            _interpolation_rows(frame, hours, original, metric)
        )
    _write_csv(pd.DataFrame(period_rows), out_dir / 'lead_period_summary.csv')
    _write_csv(
        pd.DataFrame(interpolation_rows),
        out_dir / 'lead_interpolation_summary.csv',
    )
    common.atomic_json(out_dir / 'run_manifest.json', {
        'experiment': 5,
        'bootstrap_estimand': 'paired station-mean RMSE reduction',
        'confidence_interval': '2.5th and 97.5th percentiles',
        'lead_weighting': 'equal lead slots; source tables have no lead counts',
        'original_leads_after_72': hours[original & (hours > 72)].tolist(),
        'interpolated_leads_after_72': hours[
            ~original & (hours > 72)
        ].tolist(),
        'n_bootstraps': n_bootstraps,
        'seed': SEED,
        'source_tables': str(table_dir),
    })
    common.atomic_json(out_dir / 'complete.json', {
        'experiment': 5,
        'scope': 'formal',
        'bootstrap_rows': len(bootstrap_rows),
        'period_rows': len(period_rows),
        'interpolation_rows': len(interpolation_rows),
    })
    print('Experiment 5 output: {0}'.format(out_dir), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=str, default='')
    parser.add_argument('--result-dir', type=str, default='')
    parser.add_argument('--bootstraps', type=int, default=2000)
    args = parser.parse_args()
    main(
        output_dir=args.output_dir or None,
        result_dir=args.result_dir or None,
        n_bootstraps=args.bootstraps,
    )
