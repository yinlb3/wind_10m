#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Audit raw NWP/observation coverage and annual weighting sensitivity.

Founded in 2026-11-30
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

COUNT_NAMES = ('n_total', 'n_nwp', 'n_obs', 'n_both')


def _add_count(target: dict, key: typing.Any, values: np.ndarray) -> None:
    """Add total/NWP/observation/shared counts to one dictionary key."""
    if key not in target:
        target[key] = [0, 0, 0, 0]
    for index, value in enumerate(values):
        target[key][index] += int(value)


def count_coverage(arrays: dict, cfg: dict) -> dict:
    """Count valid NWP, observation, and shared samples by time group.

    Args:
        arrays: Station arrays containing ``x`` and ``spd``.
        cfg: Configuration dictionary.

    Returns:
        dict: Counts keyed by year, year/month, and year/lead index.
    """
    x_val = arrays['x']
    spd_val = arrays['spd']
    n_sample, n_hour = spd_val.shape
    times = workflow.sample_times(cfg)
    initial_years = workflow.sample_years(cfg)
    years = np.broadcast_to(initial_years[:, None], spd_val.shape)
    months = times.month.to_numpy().reshape(n_sample, n_hour)
    nwp = np.isfinite(x_val).all(axis=2)
    obs = np.isfinite(spd_val)
    masks = (np.ones(spd_val.shape, dtype=bool), nwp, obs, nwp & obs)
    out = {'year': {}, 'year_month': {}, 'year_lead': {}}
    for year in sorted(np.unique(years).tolist()):
        year_mask = years == year
        _add_count(
            out['year'], year, [int(mask[year_mask].sum()) for mask in masks]
        )
        for month in sorted(np.unique(months[year_mask]).tolist()):
            group = year_mask & (months == month)
            _add_count(
                out['year_month'], (year, month),
                [int(mask[group].sum()) for mask in masks],
            )
        for lead in range(n_hour):
            group = year_mask[:, lead]
            _add_count(
                out['year_lead'], (year, lead),
                [int(mask[:, lead][group].sum()) for mask in masks],
            )
    return out


def year_sensitivity(frame: pd.DataFrame) -> list:
    """Compute pooled and equally weighted annual RMSE sensitivity rows.

    Args:
        frame: Annual table with model, year, RMSE, and sample count.

    Returns:
        list: One sensitivity dictionary per model.
    """
    rows = list()
    for model, group in frame.groupby('model', sort=False):
        rmse = group['ws_rmse'].to_numpy(dtype=float)
        count = group['n_ws'].to_numpy(dtype=np.int64)
        years = group['year'].to_numpy(dtype=int)
        sse = rmse ** 2 * count
        keep = years != 2021
        rows.append({
            'model': model,
            'pooled_all_rmse': float(np.sqrt(sse.sum() / count.sum())),
            'leave_2021_rmse': float(
                np.sqrt(sse[keep].sum() / count[keep].sum())
            ),
            'equal_year_rmse': float(rmse.mean()),
            'n_all': int(count.sum()),
            'n_without_2021': int(count[keep].sum()),
            'n_2021': int(count[~keep].sum()),
        })
    return rows


def _json_record(station: str, counts: dict) -> dict:
    """Convert tuple-keyed coverage counts to a JSON checkpoint record."""
    return {
        'station': station,
        'year': {str(key): value for key, value in counts['year'].items()},
        'year_month': {
            '{0}-{1:02d}'.format(*key): value
            for key, value in counts['year_month'].items()
        },
        'year_lead': {
            '{0}:{1}'.format(*key): value
            for key, value in counts['year_lead'].items()
        },
    }


def _sum_records(records: list, key_name: str) -> dict:
    """Sum one coverage dimension across station checkpoint records."""
    totals = {}
    for record in records:
        for key, values in record[key_name].items():
            if key not in totals:
                totals[key] = [0, 0, 0, 0]
            for index in range(4):
                totals[key][index] += int(values[index])
    return totals


def _rows_from_totals(totals: dict, key_name: str) -> list:
    """Convert aggregated counts to table rows with coverage fractions."""
    rows = list()
    for key, values in totals.items():
        row = {key_name: key}
        row.update(dict(zip(COUNT_NAMES, values)))
        total = max(values[0], 1)
        row['nwp_coverage'] = values[1] / total
        row['obs_coverage'] = values[2] / total
        row['shared_coverage'] = values[3] / total
        rows.append(row)
    return rows


def _write_csv(frame: pd.DataFrame, path: pathlib.Path) -> None:
    """Write a CSV through an atomic sibling-file replacement."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    frame.to_csv(temporary, index=False, encoding='utf-8-sig')
    os.replace(temporary, path)


def _station_year_rows(records: list) -> list:
    """Expand per-station annual coverage checkpoint records."""
    rows = list()
    for record in records:
        for year, values in record['year'].items():
            row = {'station': record['station'], 'year': int(year)}
            row.update(dict(zip(COUNT_NAMES, values)))
            total = max(values[0], 1)
            row['nwp_coverage'] = values[1] / total
            row['obs_coverage'] = values[2] / total
            row['shared_coverage'] = values[3] / total
            rows.append(row)
    return rows


def _write_outputs(records: list, out_dir: pathlib.Path, cfg: dict) -> None:
    """Aggregate station checkpoints and write coverage/sensitivity tables."""
    by_year = _rows_from_totals(_sum_records(records, 'year'), 'year')
    by_month = _rows_from_totals(
        _sum_records(records, 'year_month'), 'year_month'
    )
    by_lead = _rows_from_totals(
        _sum_records(records, 'year_lead'), 'year_lead'
    )
    by_year.sort(key=lambda row: row['year'])
    by_month.sort(key=lambda row: row['year_month'])
    by_lead.sort(
        key=lambda row: tuple(int(item) for item in row['year_lead'].split(':'))
    )
    _write_csv(pd.DataFrame(by_year), out_dir / 'coverage_by_year.csv')
    _write_csv(pd.DataFrame(by_month), out_dir / 'coverage_by_month.csv')
    _write_csv(pd.DataFrame(by_lead), out_dir / 'coverage_by_year_lead.csv')
    station_year = _station_year_rows(records)
    station_year.sort(key=lambda row: (row['station'], row['year']))
    _write_csv(
        pd.DataFrame(station_year), out_dir / 'coverage_by_station_year.csv'
    )
    annual_path = (
        workflow.result_root(cfg) / 'tables' / 'table5_by_year.csv'
    )
    annual = pd.read_csv(annual_path)
    _write_csv(
        pd.DataFrame(year_sensitivity(annual)),
        out_dir / 'year_weighting_sensitivity.csv',
    )


def main(limit: int = 0, output_dir: typing.Optional[str] = None) -> None:
    """Run the resumable raw-coverage audit.

    Args:
        limit: Number of leading stations for a smoke run (0 means all).
        output_dir: Isolated output directory (default: experiment 1 root).
    """
    begin = time.time()
    cfg = workflow.load_config()
    stations = workflow.station_ids(cfg)
    if limit:
        stations = stations[:limit]
    out_dir = (
        pathlib.Path(output_dir) if output_dir
        else common.experiment_root(cfg) / 'exp1_coverage'
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    progress_path = out_dir / 'coverage_detail.jsonl'
    records = common.read_jsonl(progress_path) if progress_path.exists() else []
    done = {record['station'] for record in records}
    if done - set(stations):
        raise ValueError(
            'Checkpoint contains stations outside the selected run'
        )
    for index, station in enumerate(stations, 1):
        if station in done:
            continue
        arrays = workflow.build_station(station, cfg)
        if arrays is None:
            raise ValueError('No observations available for station ' + station)
        record = _json_record(station, count_coverage(arrays, cfg))
        common.append_jsonl(progress_path, record)
        records.append(record)
        done.add(station)
        if len(done) % 10 == 0 or len(done) == len(stations):
            elapsed = time.time() - begin
            remaining = len(stations) - len(done)
            common.atomic_json(out_dir / 'status.json', {
                'experiment': 1,
                'completed_stations': len(done),
                'total_stations': len(stations),
                'current_station': station,
                'elapsed_seconds': elapsed,
                'eta_seconds': elapsed / len(done) * remaining,
            })
            print(
                'Coverage {0}/{1} stations; ETA {2:.1f} min'.format(
                    len(done), len(stations),
                    elapsed / len(done) * remaining / 60,
                ),
                flush=True,
            )
    _write_outputs(records, out_dir, cfg)
    common.atomic_json(out_dir / 'complete.json', {
        'experiment': 1,
        'stations': len(stations),
        'records': len(records),
        'elapsed_seconds': time.time() - begin,
        'scope': 'smoke' if limit else 'formal',
    })
    print('Experiment 1 output: {0}'.format(out_dir), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--limit', type=int, default=0)
    parser.add_argument('--output-dir', type=str, default='')
    args = parser.parse_args()
    main(limit=args.limit, output_dir=args.output_dir or None)
