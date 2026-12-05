#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Train and evaluate a direct-angle ablation against angular/vector models.

Founded in 2026-11-30
Modified in 2026-12-05
@author: yinlb
"""

import argparse
import os
import pathlib
import time
import typing
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from experiments import experiment_common as common
import verify
from src import workflow
from train import (
    CALM_SPEED, FILE_NAMES, MODELS, WORKER_THREADS, _with_jobs, fit_lgb,
    predict_multi,
)
from core.memory import station_block_size

RAW_NAME = 'LightGBM-Raw'
EVAL_MODELS = (RAW_NAME, 'LightGBM-A', 'LightGBM-B')


def raw_to_ds(raw: np.ndarray, marker: float) -> np.ndarray:
    """Convert speed/raw-degree predictions to direction and speed.

    Args:
        raw: Array with speed and raw degrees in the last dimension.
        marker: Calm-wind direction marker.

    Returns:
        np.ndarray: Direction/speed array with degrees in [0, 360).
    """
    speed = raw[..., 0].astype(np.float32).copy()
    calm = (speed == marker) | (speed < CALM_SPEED)
    speed = np.where(calm, np.maximum(speed, CALM_SPEED), speed)
    direction = raw[..., 1] % 360.0
    direction = np.where(calm, marker, direction)
    return np.stack([direction, speed], axis=-1).astype(np.float32)


def process_raw_station(
    arrays: dict, cfg: dict, year_start: int, year_end: int,
    train_index: np.ndarray,
) -> np.ndarray:
    """Fit speed and direct direction using exactly A's training rows.

    Args:
        arrays: Complete station arrays.
        cfg: Configuration dictionary.
        year_start: First held-out sample index.
        year_end: Last held-out sample index, exclusive.
        train_index: Training sample indices.

    Returns:
        np.ndarray: Held-out direction/speed predictions.
    """
    marker = float(cfg['obs']['calm_marker'])
    te_x = arrays['x'][year_start:year_end]
    tr_x = arrays['x'][train_index]
    tr_y = arrays['y'][train_index]
    tr_dir = arrays['dir'][train_index]
    shape = (*te_x.shape[:2], 2)
    fx_flat = tr_x.reshape(-1, tr_x.shape[-1])
    sc_flat = tr_y.reshape(-1, tr_y.shape[-1])
    dir_flat = tr_dir.reshape(-1)
    keep = (
        (~np.isnan(fx_flat).any(axis=1))
        & (~np.isnan(sc_flat).any(axis=1))
    )
    te_mask = ~np.isnan(te_x).any(axis=2)
    if keep.sum() < 100 or not te_mask.any():
        return np.full(shape, np.nan, dtype=np.float32)
    raw_target = np.stack(
        [sc_flat[keep, 0], dir_flat[keep]], axis=-1
    ).astype(np.float32)
    models = fit_lgb(fx_flat[keep], raw_target, cfg)
    pred = np.full(shape, np.nan, dtype=np.float32)
    pred[te_mask] = raw_to_ds(
        predict_multi(models, te_x[te_mask]), marker
    )
    return pred


def _raw_station_task(task: tuple) -> int:
    """Train one station chunk and write its shared prediction memmap."""
    (stations, cfg, start, end, train_index,
     pred_path, block_start) = task
    prediction = np.load(pred_path, mmap_mode='r+')
    done = 0
    for offset, station in enumerate(stations):
        arrays = workflow.load_arrays(station, cfg)
        if arrays is None:
            continue
        result = process_raw_station(
            arrays, cfg, start, end, train_index
        )
        prediction[:, :, block_start + offset, :] = result
        done += 1
    prediction.flush()
    return done


def _write_csv(frame: pd.DataFrame, path: pathlib.Path) -> None:
    """Write one result table atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    frame.to_csv(temporary, index=False, encoding='utf-8-sig')
    os.replace(temporary, path)


def train_raw(
    stations: list, cfg: dict, years: list, out_dir: pathlib.Path,
    cores: int, scope: str,
) -> None:
    """Train raw-angle folds with resumable station chunks."""
    pred_dir = out_dir / 'pred'
    checkpoint_dir = out_dir / 'checkpoints'
    pred_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    slices = workflow.year_slices(cfg)
    n_hour = len(workflow.target_hours(cfg))
    n_worker = max(1, min(len(stations), (cores or os.cpu_count() or 4) // 7))
    cfg_worker = _with_jobs(
        cfg, max(2, (cores or os.cpu_count() or 4) // n_worker)
    )
    for year in years:
        begin = time.time()
        start, end = slices[year]
        train_index = np.concatenate([
            np.arange(*slices[other]) for other in sorted(slices)
            if other != year
        ])
        shape = (end - start, n_hour, len(stations), 2)
        path = pred_dir / 'lgb_raw_{0}.npy'.format(year)
        checkpoint = checkpoint_dir / 'train_{0}.json'.format(year)
        state = (
            common.read_json(checkpoint) if checkpoint.exists()
            else {'year': year, 'stations': stations, 'shape': list(shape),
                  'done_chunks': [], 'complete': False}
        )
        if state['year'] != year or state['stations'] != stations:
            raise ValueError('Raw-angle fold checkpoint identity mismatch')
        if state['shape'] != list(shape):
            raise ValueError('Raw-angle prediction shape mismatch')
        if path.exists() and state['done_chunks']:
            prediction = np.load(path, mmap_mode='r+')
            if prediction.shape != shape:
                raise ValueError('Raw-angle memmap has the wrong shape')
        else:
            prediction = np.lib.format.open_memmap(
                path, mode='w+', dtype=np.float32, shape=shape
            )
            prediction[:] = np.nan
            state['done_chunks'] = []
            state['complete'] = False
        prediction.flush()
        del prediction
        step = max(1, (len(stations) + n_worker - 1) // n_worker)
        chunks = [
            (stations[first:first + step], first)
            for first in range(0, len(stations), step)
        ]
        tasks = [
            (chunk, cfg_worker, start, end, train_index, str(path), first)
            for index, (chunk, first) in enumerate(chunks)
            if index not in state['done_chunks']
        ]
        print(
            'Raw-angle {0}: {1}/{2} chunks already complete'.format(
                year, len(chunks) - len(tasks), len(chunks)
            ),
            flush=True,
        )
        if tasks:
            with ProcessPoolExecutor(max_workers=len(tasks)) as pool:
                for task_index, done in zip(
                    [index for index in range(len(chunks))
                     if index not in state['done_chunks']],
                    pool.map(_raw_station_task, tasks),
                ):
                    state['done_chunks'].append(task_index)
                    state['done_chunks'].sort()
                    common.atomic_json(checkpoint, state)
                    print(
                        '  raw {0} chunk {1}/{2}; {3} stations'.format(
                            year, len(state['done_chunks']), len(chunks), done
                        ),
                        flush=True,
                    )
        state['complete'] = True
        state['elapsed_seconds'] = time.time() - begin
        common.atomic_json(checkpoint, state)
    common.atomic_json(out_dir / 'train_complete.json', {
        'scope': scope,
        'stations': len(stations),
        'years': years,
    })


def _evaluate_year(
    year: int, stations: list, cfg: dict, raw_path: pathlib.Path,
) -> dict:
    """Evaluate raw/A/B on the original five-model common masks plus raw."""
    marker = float(cfg['obs']['calm_marker'])
    slices = workflow.year_slices(cfg)
    start, end = slices[year]
    n_hour = len(workflow.target_hours(cfg))
    raw = np.load(raw_path, mmap_mode='r')
    baseline = {
        name: verify.load_pred(cfg, name, year, len(stations))
        for name in MODELS
    }
    if any(pred is None for pred in baseline.values()):
        raise FileNotFoundError(
            'A baseline prediction is missing for ' + str(year)
        )
    predictions = {RAW_NAME: raw, **baseline}
    selected = {name: predictions[name] for name in EVAL_MODELS}
    acc = {name: verify.ScoreAcc(marker) for name in EVAL_MODELS}
    lead = {
        name: [np.zeros(n_hour), np.zeros(n_hour, dtype=np.int64)]
        for name in EVAL_MODELS
    }
    labels = verify.time_labels(cfg)['lead'][start:end]
    block_size = station_block_size(len(stations), n_hour, 7)
    for first in range(0, len(stations), block_size):
        last = min(first + block_size, len(stations))
        block_stations = stations[first:last]
        block = {
            name: pred[:, :, first:last, :]
            for name, pred in predictions.items()
        }
        ob_dir, ob_spd = verify.load_obs(cfg, block_stations, year)
        mask_ws, mask_wd = verify.common_masks(
            ob_dir, ob_spd, list(block.values()), marker
        )
        for name, pred in selected.items():
            pred = pred[:, :, first:last, :]
            pr_dir = pred[..., 0]
            pr_spd = pred[..., 1]
            acc[name].add(
                ob_dir, ob_spd, pr_dir, pr_spd, mask_ws, mask_wd
            )
            error = np.where(mask_ws, pr_spd - ob_spd, np.nan)
            sse, count = verify.group_error_stats(
                error, labels[..., None], n_hour
            )
            lead[name][0] += sse
            lead[name][1] += count
        print(
            '  raw eval {0}: stations {1}/{2}'.format(
                year, last, len(stations)
            ),
            flush=True,
        )
    scores = {}
    for name in EVAL_MODELS:
        scores[name] = acc[name].result()
        scores[name]['model'] = name
        scores[name]['year'] = year
    return {
        'year': year,
        'scores': scores,
        'acc': {name: common.acc_to_dict(acc[name]) for name in EVAL_MODELS},
        'lead': {
            name: [lead[name][0].tolist(), lead[name][1].tolist()]
            for name in EVAL_MODELS
        },
    }


def evaluate_raw(
    stations: list, cfg: dict, years: list, out_dir: pathlib.Path,
) -> None:
    """Resume and aggregate the raw-angle common-sample evaluation."""
    eval_dir = out_dir / 'evaluation'
    table_dir = out_dir / 'tables'
    eval_dir.mkdir(parents=True, exist_ok=True)
    table_dir.mkdir(parents=True, exist_ok=True)
    marker = float(cfg['obs']['calm_marker'])
    totals = {name: verify.ScoreAcc(marker) for name in EVAL_MODELS}
    total_lead = {
        name: [np.zeros(len(workflow.target_hours(cfg))),
               np.zeros(len(workflow.target_hours(cfg)), dtype=np.int64)]
        for name in EVAL_MODELS
    }
    year_rows = list()
    for year in years:
        checkpoint = eval_dir / '{0}.json'.format(year)
        if checkpoint.exists():
            payload = common.read_json(checkpoint)
        else:
            payload = _evaluate_year(
                year, stations, cfg, out_dir / 'pred' / (
                    'lgb_raw_{0}.npy'.format(year)
                )
            )
            common.atomic_json(checkpoint, payload)
        year_rows.extend(payload['scores'].values())
        for name in EVAL_MODELS:
            acc = common.acc_from_dict(payload['acc'][name])
            totals[name].merge(acc)
            total_lead[name][0] += np.asarray(payload['lead'][name][0])
            total_lead[name][1] += np.asarray(payload['lead'][name][1])
    overall_rows = list()
    lead_rows = list()
    for name in EVAL_MODELS:
        row = totals[name].result()
        row['model'] = name
        overall_rows.append(row)
        rmse = verify.rmse_from_stats(*total_lead[name])
        for index, value in enumerate(rmse, 1):
            lead_rows.append({
                'model': name,
                'lead_index': index,
                'ws_rmse': value,
                'n_ws': int(total_lead[name][1][index - 1]),
            })
    _write_csv(pd.DataFrame(overall_rows), table_dir / 'exp4_overall.csv')
    _write_csv(pd.DataFrame(year_rows), table_dir / 'exp4_by_year.csv')
    _write_csv(pd.DataFrame(lead_rows), table_dir / 'exp4_by_lead.csv')


def main(
    limit: int = 0, years_wanted: typing.Optional[list] = None,
    cores: int = 0, output_dir: typing.Optional[str] = None,
) -> None:
    """Train and evaluate the direct-angle ablation."""
    cfg = workflow.load_config()
    stations = workflow.station_ids(cfg)
    if limit:
        stations = stations[:limit]
    all_years = sorted(workflow.year_slices(cfg))
    years = years_wanted or all_years
    out_dir = (
        pathlib.Path(output_dir) if output_dir
        else common.experiment_root(cfg) / 'exp4_angle'
    )
    scope = (
        'formal' if not limit and years == all_years else 'smoke'
    )
    train_raw(stations, cfg, years, out_dir, cores, scope)
    evaluate_raw(stations, cfg, years, out_dir)
    common.atomic_json(out_dir / 'complete.json', {
        'experiment': 4,
        'scope': scope,
        'stations': len(stations),
        'years': years,
    })
    print('Experiment 4 output: {0}'.format(out_dir), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--limit', type=int, default=0)
    parser.add_argument('--years', type=str, default='')
    parser.add_argument('--cores', type=int, default=0)
    parser.add_argument('--output-dir', type=str, default='')
    args = parser.parse_args()
    main(
        limit=args.limit,
        years_wanted=[
            int(item) for item in args.years.split(',') if item.strip()
        ] or None,
        cores=args.cores,
        output_dir=args.output_dir or None,
    )
