#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Compare the four modelling schemes of the paper (tables 6 and 7).

Scheme 1 (unified) trains one model on every station and lead time, scheme 2
(by lead time) one model per lead time, scheme 3 (by station) one model per
station, and scheme 4 (by station and lead time) one model per station and
lead time. Scheme 1 may stream through ``lightgbm.Sequence``; scheme 2 uses
one resumable station-to-lead disk rearrangement instead of whole-fold RAM
preloading or repeated per-lead scans of every station.

Founded in 2026-11-04
Modified in 2026-12-05
@author: yinlb
"""

import argparse
import hashlib
import os
import pathlib
import shutil
import time
import typing
from concurrent.futures import ProcessPoolExecutor

import lightgbm as lgbm
import numpy as np
import pandas as pd

from src import workflow
from train import fit_lgb, process_station, sc_to_ds
from verify import ScoreAcc, write_text
from experiments import experiment_common as common

SCHEMES = ('unified', 'lead', 'station', 'station_lead')
PROGRESS_EVERY = 100


class CacheSequence(lgbm.Sequence):
    """
    Stream feature rows from per-station caches and retain only the labels.

    Args:
        station_ids: Stations to stream.
        cfg: Configuration dictionary.
        rows: Sample indices of the training years.
        slots: Lead-time slots to keep.
        target: Target column index in the (speed, sin, cos) array.
    """

    def __init__(
        self,
        station_ids: typing.Sequence[str],
        cfg: dict,
        rows: np.ndarray,
        slots: typing.Sequence[int],
        target: int,
    ) -> None:
        self.station_ids = list(station_ids)
        self.cfg = cfg
        self.rows = rows
        self.slots = list(slots)
        self.target = target
        self.n_feature = len(workflow.factor_columns(cfg)[0])
        self.offsets = np.zeros(len(station_ids) + 1, dtype=np.int64)
        self._cache = {}
        self._order = []
        self._cache_size = 4
        labels = list()
        for index in range(len(station_ids)):
            _, target_val = self._station_data(index)
            labels.append(target_val)
            self.offsets[index + 1] = self.offsets[index] + len(target_val)
        if labels and self.offsets[-1] > 0:
            self.labels = np.concatenate(labels).astype(np.float32, copy=False)
        else:
            self.labels = np.empty(0, dtype=np.float32)

    def __len__(self) -> int:
        """Return the total number of valid feature rows."""
        return int(self.offsets[-1])

    def _station_data(
        self, index: int
    ) -> typing.Tuple[np.ndarray, np.ndarray]:
        """Load one station, keeping a few recent blocks in memory."""
        cached = self._cache.get(index)
        if cached is not None:
            return cached
        arr = workflow.load_arrays(self.station_ids[index], self.cfg)
        if arr is None:
            x_val = np.empty((0, self.n_feature), dtype=np.float32)
            target_val = np.empty(0, dtype=np.float32)
        else:
            x_all = arr['x'][self.rows][:, self.slots]
            y_all = arr['y'][self.rows][:, self.slots]
            x_val = x_all.reshape(-1, x_all.shape[-1])
            y_val = y_all.reshape(-1, y_all.shape[-1])
            keep = (
                (~np.isnan(x_val).any(axis=1))
                & (~np.isnan(y_val).any(axis=1))
            )
            x_val = x_val[keep]
            target_val = y_val[keep, self.target]
        self._cache[index] = (x_val, target_val)
        self._order.append(index)
        if len(self._order) > self._cache_size:
            old = self._order.pop(0)
            self._cache.pop(old, None)
        return x_val, target_val

    def _get_one(self, index: int) -> np.ndarray:
        """Return one feature row by its global valid-row index."""
        if index < 0:
            index += len(self)
        if index < 0 or index >= len(self):
            raise IndexError('Sequence index out of range')
        station = int(np.searchsorted(self.offsets, index, side='right') - 1)
        local = index - int(self.offsets[station])
        x_val, _ = self._station_data(station)
        # LightGBM's Sequence sampling path requires double precision.
        return x_val[local].astype(np.float64, copy=False)

    def __getitem__(self, index):
        """Return one row or a two-dimensional batch of feature rows."""
        if isinstance(index, (int, np.integer)):
            return self._get_one(int(index))
        if isinstance(index, slice):
            indices = range(*index.indices(len(self)))
        elif isinstance(index, (list, np.ndarray)):
            indices = index
        else:
            raise TypeError(
                'Sequence index must be integer, slice or list, got {0}'
                .format(type(index).__name__)
            )
        rows = [self._get_one(int(item)) for item in indices]
        if not rows:
            return np.empty((0, self.n_feature), dtype=np.float64)
        return np.stack(rows)


def parallel_budget(cfg: dict) -> int:
    """
    Return the total thread budget shared by the four schemes.

    Args:
        cfg: Configuration dictionary.

    Returns:
        int: Inner threads x outer workers, close to the core count.
    """
    fixed = int(cfg['parallel']['n_total'])
    if fixed > 0:
        return fixed
    cores = os.cpu_count() or 4
    reserve = int(cfg['parallel']['reserve'])
    return max(4, (cores - reserve) // 4 * 4)


def _split(items: typing.Sequence, parts: int) -> typing.List[list]:
    """
    Split a sequence into roughly equal contiguous chunks.

    Args:
        items: Sequence to split.
        parts: Number of chunks.

    Returns:
        typing.List[list]: Chunks in the original order.
    """
    parts = max(1, int(parts))
    step = max(1, (len(items) + parts - 1) // parts)
    return [list(items[i:i + step]) for i in range(0, len(items), step)]


def _with_jobs(cfg: dict, n_jobs: int) -> dict:
    """
    Return a copy of the configuration with a fixed thread count.

    Args:
        cfg: Configuration dictionary.
        n_jobs: Threads used inside one worker.

    Returns:
        dict: Copied configuration.
    """
    cfg_one = dict(cfg)
    cfg_one['model'] = dict(cfg['model'])
    cfg_one['model']['lgb_n_jobs'] = int(n_jobs)
    return cfg_one


def lgb_params(cfg: dict) -> dict:
    """
    Return the LightGBM parameters shared by every scheme.

    Args:
        cfg: Configuration dictionary.

    Returns:
        dict: Parameter dictionary.
    """
    params = dict(cfg['model'].get('lgb_params') or {})
    params.update(
        n_jobs=cfg['model']['lgb_n_jobs'],
        bin_construct_sample_cnt=int(cfg['model']['bin_sample_cnt']),
        verbose=-1,
        force_col_wise=True,
        random_state=cfg['model']['random_seed'],
    )
    return params


def fit_frames(
    station_ids: typing.Sequence[str],
    cfg: dict,
    rows: np.ndarray,
    slots: typing.Sequence[int],
) -> typing.List[lgbm.Booster]:
    """
    Fit one streaming model per angular-encoding target.

    Args:
        station_ids: Training stations.
        cfg: Configuration dictionary.
        rows: Sample indices of the training years.
        slots: Lead-time slots to keep.

    Returns:
        typing.List[lgbm.Booster]: Speed, sine and cosine models.
    """
    params = lgb_params(cfg)
    models = list()
    for target in range(3):
        sequence = CacheSequence(station_ids, cfg, rows, slots, target)
        dataset = lgbm.Dataset(
            sequence, label=sequence.labels, params=params,
            free_raw_data=False,
        )
        models.append(lgbm.train(params, dataset))
    return models


def predict_sc(
    models: typing.Sequence[typing.Any],
    x_val: np.ndarray,
    marker: float,
) -> np.ndarray:
    """
    Predict angular targets on rows with complete features.

    Args:
        models: Speed, sine and cosine models.
        x_val: Features with shape (n_samples, n_features).
        marker: Calm-wind direction marker.

    Returns:
        np.ndarray: Direction and speed, with NaN on incomplete feature rows.
    """
    pred = np.full((x_val.shape[0], 2), np.nan, dtype=np.float32)
    valid = ~np.isnan(x_val).any(axis=1)
    if valid.any():
        columns = [model.predict(x_val[valid]) for model in models]
        pred[valid] = sc_to_ds(np.stack(columns, axis=-1), marker)
    return pred


def score_frames(
    models: typing.List[lgbm.Booster],
    station_ids: typing.Sequence[str],
    cfg: dict,
    rows: np.ndarray,
    slots: typing.Sequence[int],
    marker: float,
) -> ScoreAcc:
    """
    Score streaming models on one fold without storing the predictions.

    Args:
        models: Speed, sine and cosine models.
        station_ids: Evaluation stations.
        cfg: Configuration dictionary.
        rows: Sample indices of the held-out year.
        slots: Lead-time slots to score.
        marker: Calm-wind direction marker.

    Returns:
        ScoreAcc: Accumulated scores and sample counts.
    """
    acc = ScoreAcc(marker)
    for index, sta in enumerate(station_ids, 1):
        arr = workflow.load_arrays(sta, cfg)
        x_all = arr['x'][rows][:, slots]
        x_val = x_all.reshape(-1, x_all.shape[-1])
        pred = predict_sc(models, x_val, marker)
        acc.add(
            arr['dir'][rows][:, slots].reshape(-1),
            arr['spd'][rows][:, slots].reshape(-1),
            pred[..., 0], pred[..., 1],
        )
        if index % PROGRESS_EVERY == 0 or index == len(station_ids):
            print('    scored {0}/{1}'.format(index, len(station_ids)),
                  flush=True)
    return acc



def fold_rows(
    cfg: dict, year: int
) -> typing.Tuple[np.ndarray, np.ndarray]:
    """
    Return the training and held-out sample indices of one fold.

    Args:
        cfg: Configuration dictionary.
        year: Held-out year.

    Returns:
        typing.Tuple[np.ndarray, np.ndarray]: Training and test indices.
    """
    slices = workflow.year_slices(cfg)
    if year not in slices:
        raise ValueError('Unknown year: {0}'.format(year))
    test = np.arange(slices[year][0], slices[year][1])
    train = np.concatenate([
        np.arange(*slices[other])
        for other in sorted(slices) if other != year
    ])
    return train, test


def run_unified(
    station_ids: typing.Sequence[str], cfg: dict, year: int, marker: float,
    n_jobs: int,
) -> ScoreAcc:
    """
    Run scheme 1: one model for every station and lead time.

    Args:
        station_ids: Stations of the fold.
        cfg: Configuration dictionary.
        year: Held-out year.
        marker: Calm-wind direction marker.
        n_jobs: Threads used by LightGBM.

    Returns:
        ScoreAcc: Accumulated scores of the fold.
    """
    train, test = fold_rows(cfg, year)
    slots = list(range(len(workflow.target_hours(cfg))))
    cfg_one = _with_jobs(cfg, n_jobs)
    models = fit_frames(station_ids, cfg_one, train, slots)
    return score_frames(models, station_ids, cfg_one, test, slots, marker)


def load_eval_matrix(
    station_ids: typing.Sequence[str], cfg: dict, rows: np.ndarray,
    slots: typing.Sequence[int],
) -> dict:
    """
    Load the held-out rows of one fold into one in-memory matrix.

    The rows carry the features plus the observed direction and speed, so the
    scoring step never has to read a station file again. Rows are ordered
    station -> sample -> slot and the slot index is kept.

    Args:
        station_ids: Stations of the fold.
        cfg: Configuration dictionary.
        rows: Sample indices of the held-out year.
        slots: Lead-time slots to keep.

    Returns:
        dict: 'x', 'dir', 'spd', 'slot' and per-station 'offsets'.
    """
    n_feature = len(workflow.factor_columns(cfg)[0])
    n_slot = len(slots)
    n_station = len(station_ids)
    counts = np.zeros(n_station, dtype=np.int64)
    for index, sta in enumerate(station_ids):
        arr = workflow.load_arrays(sta, cfg)
        if arr is None:
            continue
        x_all = arr['x'][rows][:, slots]
        keep = ~np.isnan(x_all.reshape(-1, x_all.shape[-1])).any(axis=1)
        counts[index] = int(keep.sum())
    offsets = np.zeros(n_station + 1, dtype=np.int64)
    np.cumsum(counts, out=offsets[1:])
    total = int(offsets[-1])
    x_buf = np.empty((total, n_feature), dtype=np.float32)
    dir_buf = np.empty(total, dtype=np.float32)
    spd_buf = np.empty(total, dtype=np.float32)
    slot_buf = np.empty(total, dtype=np.int16)
    for index, sta in enumerate(station_ids):
        arr = workflow.load_arrays(sta, cfg)
        if arr is None:
            continue
        x_all = arr['x'][rows][:, slots]
        dir_all = arr['dir'][rows][:, slots]
        spd_all = arr['spd'][rows][:, slots]
        x_flat = x_all.reshape(-1, x_all.shape[-1])
        keep = ~np.isnan(x_flat).any(axis=1)
        slot_full = np.tile(np.arange(n_slot, dtype=np.int16), len(rows))
        block = slice(int(offsets[index]), int(offsets[index + 1]))
        x_buf[block] = x_flat[keep]
        dir_buf[block] = dir_all.reshape(-1)[keep]
        spd_buf[block] = spd_all.reshape(-1)[keep]
        slot_buf[block] = slot_full[keep]
    return {
        'x': x_buf, 'dir': dir_buf, 'spd': spd_buf,
        'slot': slot_buf, 'offsets': offsets,
    }


class LeadCache:
    """Persistent station-to-lead rearrangement with byte-level resume."""

    def __init__(
        self, cache_dir: pathlib.Path, cfg: dict, year: int,
        station_ids: typing.Sequence[str], n_feature: int,
    ) -> None:
        """Open or resume one fold's lead cache."""
        self.cache_dir = pathlib.Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.cfg = cfg
        self.year = int(year)
        self.station_ids = list(station_ids)
        self.n_feature = int(n_feature)
        self.n_slot = len(workflow.target_hours(cfg))
        self.train, self.test = fold_rows(cfg, year)
        self.counts = {
            'train': [0] * self.n_slot,
            'test': [0] * self.n_slot,
        }
        self.next_station = 0
        self.offsets = {}
        self.handles = {}
        self.signature = {
            'year': self.year,
            'stations': self.station_ids,
            'n_feature': self.n_feature,
            'n_slot': self.n_slot,
            'train': self.train.tolist(),
            'test': self.test.tolist(),
        }
        manifest_path = self.cache_dir / 'manifest.json'
        progress_path = self.cache_dir / 'progress.json'
        if manifest_path.exists():
            manifest = common.read_json(manifest_path)
            if manifest['signature'] != self.signature:
                raise ValueError('Lead-cache identity does not match this run')
            if manifest.get('complete'):
                self.next_station = len(self.station_ids)
                self.counts = manifest['counts']
                return
        progress = (
            common.read_json(progress_path) if progress_path.exists()
            else {'next_station': 0, 'offsets': {}, 'counts': self.counts}
        )
        self.next_station = int(progress['next_station'])
        self.offsets = {
            key: int(value) for key, value in progress['offsets'].items()
        }
        self.counts = {
            key: [int(item) for item in value]
            for key, value in progress['counts'].items()
        }
        for path in self.cache_dir.glob('*.dat'):
            with open(path, 'r+b') as handle:
                handle.truncate(self.offsets.get(path.name, 0))
        if not manifest_path.exists():
            common.atomic_json(manifest_path, {
                'signature': self.signature,
                'counts': self.counts,
                'complete': False,
            })
        if not progress_path.exists():
            common.atomic_json(progress_path, progress)

    def _handle(self, name: str):
        """Open one raw float32 file at its checkpointed append offset."""
        if name not in self.handles:
            path = self.cache_dir / name
            mode = 'r+b' if path.exists() else 'wb'
            handle = open(path, mode)
            handle.seek(self.offsets.get(name, 0))
            self.handles[name] = handle
        return self.handles[name]

    def _write(self, kind: str, slot: int, values: np.ndarray) -> None:
        """Append one C-order float32 block to a lead array."""
        if values.shape[0] == 0:
            return
        name = '{0}_{1}.dat'.format(kind, slot)
        array = np.asarray(values, dtype=np.float32, order='C')
        handle = self._handle(name)
        handle.write(array.tobytes(order='C'))
        self.offsets[name] = handle.tell()

    def append_station(
        self, station: str, arrays: typing.Optional[dict]
    ) -> None:
        """Append one station exactly once, distributing rows by lead."""
        expected = self.station_ids[self.next_station]
        if station != expected:
            raise ValueError(
                'Lead-cache station order mismatch: {0} != {1}'.format(
                    station, expected
                )
            )
        if arrays is not None:
            x_train = arrays['x'][self.train]
            y_train = arrays['y'][self.train]
            x_test = arrays['x'][self.test]
            dir_test = arrays['dir'][self.test]
            spd_test = arrays['spd'][self.test]
            for slot in range(self.n_slot):
                x_tr = x_train[:, slot]
                y_tr = y_train[:, slot]
                keep = (
                    (~np.isnan(x_tr).any(axis=1))
                    & (~np.isnan(y_tr).any(axis=1))
                )
                self._write('train_x', slot, x_tr[keep])
                self._write('train_y', slot, y_tr[keep])
                self.counts['train'][slot] += int(keep.sum())

                x_te = x_test[:, slot]
                keep_test = ~np.isnan(x_te).any(axis=1)
                self._write('test_x', slot, x_te[keep_test])
                self._write('test_dir', slot, dir_test[:, slot][keep_test])
                self._write('test_spd', slot, spd_test[:, slot][keep_test])
                self.counts['test'][slot] += int(keep_test.sum())
        self.next_station += 1

    def checkpoint(self) -> None:
        """Flush data and record the next station and byte offsets."""
        for handle in self.handles.values():
            handle.flush()
            os.fsync(handle.fileno())
        common.atomic_json(self.cache_dir / 'progress.json', {
            'next_station': self.next_station,
            'offsets': self.offsets,
            'counts': self.counts,
        })

    def finish(self) -> None:
        """Mark the rearranged cache complete with final row counts."""
        self.checkpoint()
        common.atomic_json(self.cache_dir / 'manifest.json', {
            'signature': self.signature,
            'counts': self.counts,
            'complete': True,
        })

    def close(self) -> None:
        """Flush and close all raw array handles."""
        for handle in self.handles.values():
            handle.flush()
            os.fsync(handle.fileno())
            handle.close()
        self.handles.clear()


def build_lead_cache(
    station_ids: typing.Sequence[str], cfg: dict, year: int,
    cache_dir: pathlib.Path, progress_every: int = 10,
) -> dict:
    """Build or resume one fold's lead-major cache with one station pass."""
    manifest_path = cache_dir / 'manifest.json'
    if manifest_path.exists():
        manifest = common.read_json(manifest_path)
        if manifest.get('complete'):
            if manifest['signature']['stations'] != list(station_ids):
                raise ValueError('Lead-cache station list mismatch')
            return manifest
    n_feature = len(workflow.factor_columns(cfg)[0])
    writer = LeadCache(cache_dir, cfg, year, station_ids, n_feature)
    begin = time.time()
    try:
        while writer.next_station < len(station_ids):
            index = writer.next_station
            station = station_ids[index]
            writer.append_station(station, workflow.load_arrays(station, cfg))
            if (index + 1) % progress_every == 0:
                writer.checkpoint()
            completed = index + 1
            if completed % progress_every == 0 or completed == len(station_ids):
                elapsed = time.time() - begin
                remaining = len(station_ids) - completed
                eta = elapsed / max(completed, 1) * remaining / 60
                print(
                    '  lead cache {0}/{1}; ETA {2:.1f} min'.format(
                        completed, len(station_ids), eta
                    ),
                    flush=True,
                )
        writer.finish()
    finally:
        writer.close()
    return common.read_json(manifest_path)


def _memmap_lead(
    cache_dir: pathlib.Path, kind: str, slot: int, rows: int, columns: int,
) -> np.ndarray:
    """Open one completed raw lead array without copying it into RAM."""
    if rows == 0:
        return np.empty((0, columns), dtype=np.float32)
    path = cache_dir / '{0}_{1}.dat'.format(kind, slot)
    return np.memmap(
        path, dtype=np.float32, mode='r', shape=(rows, columns)
    )


def open_lead_arrays(cache_dir: pathlib.Path, slot: int) -> dict:
    """Open the train/test arrays belonging to exactly one lead slot."""
    manifest = common.read_json(cache_dir / 'manifest.json')
    if not manifest.get('complete'):
        raise ValueError('Lead cache is not complete')
    n_feature = int(manifest['signature']['n_feature'])
    train_rows = int(manifest['counts']['train'][slot])
    test_rows = int(manifest['counts']['test'][slot])
    return {
        'train_x': _memmap_lead(
            cache_dir, 'train_x', slot, train_rows, n_feature
        ),
        'train_y': _memmap_lead(cache_dir, 'train_y', slot, train_rows, 3),
        'test_x': _memmap_lead(
            cache_dir, 'test_x', slot, test_rows, n_feature
        ),
        'test_dir': _memmap_lead(
            cache_dir, 'test_dir', slot, test_rows, 1
        ).reshape(-1),
        'test_spd': _memmap_lead(
            cache_dir, 'test_spd', slot, test_rows, 1
        ).reshape(-1),
    }


def _lead_task(task: tuple) -> tuple:
    """Fit and score only unfinished leads in one slot chunk.

    Args:
        task: (stations, cfg, year, slots, marker, n_jobs, cache_dir).

    Returns:
        tuple: Overall accumulator and {slot: accumulator}.
    """
    station_ids, cfg, year, slots, marker, n_jobs, cache_dir = task
    del station_ids, year
    cfg_one = _with_jobs(cfg, n_jobs)
    params = lgb_params(cfg_one)
    total = ScoreAcc(marker)
    per_slot = {}
    for slot in slots:
        checkpoint = cache_dir / 'slot_{0}.json'.format(slot)
        if checkpoint.exists():
            payload = common.read_json(checkpoint)
            slot_acc = common.acc_from_dict(payload['acc'])
            total.merge(slot_acc)
            per_slot[slot] = slot_acc
            continue
        begin = time.time()
        arrays = open_lead_arrays(cache_dir, slot)
        features = arrays['train_x']
        labels = arrays['train_y']
        slot_acc = ScoreAcc(marker)
        if features.shape[0] >= 100:
            models = list()
            for target in range(3):
                dataset = lgbm.Dataset(
                    features, label=np.asarray(labels[:, target]),
                    params=params, free_raw_data=False,
                )
                models.append(lgbm.train(params, dataset))
                del dataset
            pred = predict_sc(models, arrays['test_x'], marker)
            slot_acc.add(
                arrays['test_dir'], arrays['test_spd'],
                pred[..., 0], pred[..., 1],
            )
        common.atomic_json(checkpoint, {'acc': common.acc_to_dict(slot_acc)})
        total.merge(slot_acc)
        per_slot[slot] = slot_acc
        print(
            '    lead {0} done in {1:.1f} s'.format(
                slot + 1, time.time() - begin
            ),
            flush=True,
        )
        del arrays, features, labels
    return total, per_slot


def _station_task(task: tuple) -> ScoreAcc:
    """
    Run scheme 3 on one chunk of stations.

    Args:
        task: (stations, cfg, year, marker, n_jobs).

    Returns:
        ScoreAcc: Accumulator of the chunk.
    """
    station_ids, cfg, year, marker, n_jobs = task
    train, test = fold_rows(cfg, year)
    cfg_one = _with_jobs(cfg, n_jobs)
    total = ScoreAcc(marker)
    for sta in station_ids:
        arr = workflow.load_arrays(sta, cfg)
        result = process_station(
            arr, cfg_one, test[0], test[-1] + 1, train, ('LightGBM-A',)
        )
        pred = result.get('LightGBM-A')
        if pred is None:
            continue
        total.add(
            arr['dir'][test], arr['spd'][test],
            pred[..., 0], pred[..., 1],
        )
    return total


def _station_lead_task(task: tuple) -> tuple:
    """
    Run scheme 4 on one chunk of stations, one thread per model.

    Args:
        task: (stations, cfg, year, marker).

    Returns:
        tuple: Overall accumulator and per-slot accumulators.
    """
    station_ids, cfg, year, marker = task
    train, test = fold_rows(cfg, year)
    cfg_one = _with_jobs(cfg, 1)
    n_slot = len(workflow.target_hours(cfg))
    total = ScoreAcc(marker)
    slot_acc = [ScoreAcc(marker) for _ in range(n_slot)]
    for sta in station_ids:
        arr = workflow.load_arrays(sta, cfg)
        for slot in range(n_slot):
            x_tr = arr['x'][train][:, slot]
            y_tr = arr['y'][train][:, slot]
            keep = (
                (~np.isnan(x_tr).any(axis=1))
                & (~np.isnan(y_tr).any(axis=1))
            )
            if keep.sum() < 100:
                continue
            models = fit_lgb(x_tr[keep], y_tr[keep], cfg_one)
            x_te = arr['x'][test][:, slot]
            pred = predict_sc(models, x_te, marker)
            args = (
                arr['dir'][test][:, slot].reshape(-1),
                arr['spd'][test][:, slot].reshape(-1),
                pred[..., 0], pred[..., 1],
            )
            slot_acc[slot].add(*args)
            total.add(*args)
    return total, slot_acc


def _available_gb() -> float:
    """
    Return the currently available RAM in GB.

    Returns:
        float: Available memory, or -1.0 when psutil is unavailable.
    """
    try:
        import psutil
    except ImportError:
        return -1.0
    return psutil.virtual_memory().available / 1024 ** 3


def _preload_need_gb(
    n_station: int, n_sample: int, n_slot: int
) -> float:
    """
    Estimate the RAM needed by the preloaded matrix and its Dataset.

    Per row the estimate counts 26 float32 features (104 B), the label, uv
    and slot buffers (20 B), the binned Dataset (26 B) and the gradients (8 B).

    Args:
        n_station: Number of stations.
        n_sample: Training samples per station.
        n_slot: Lead-time slots.

    Returns:
        float: Upper-bound estimate in GB.
    """
    rows = float(n_station) * float(n_sample) * float(n_slot)
    return rows * 158.0 / 1024 ** 3


def decide_stream(
    cfg: dict, n_station: int, n_sample: int, n_slot: int
) -> typing.Tuple[bool, float, float]:
    """
    Decide whether the training rows must be streamed.

    Args:
        cfg: Configuration dictionary.
        n_station: Number of stations.
        n_sample: Training samples per station.
        n_slot: Lead-time slots.

    Returns:
        typing.Tuple[bool, float, float]: Use stream, available GB, need GB.
    """
    mode = str(cfg['model']['stream']).lower()
    avail = _available_gb()
    need = _preload_need_gb(n_station, n_sample, n_slot)
    if mode == 'true':
        return True, avail, need
    if mode == 'false':
        return False, avail, need
    if avail < 0:
        return True, avail, need
    return avail < need * 1.3, avail, need


def _score_slots(
    models: dict, station_ids: typing.Sequence[str], cfg: dict,
    rows: np.ndarray, slots: typing.Sequence[int], marker: float,
) -> typing.Tuple[ScoreAcc, dict]:
    """
    Score the given slots with already fitted per-slot models.

    Args:
        models: Booster list keyed by slot index.
        station_ids: Stations of the fold.
        cfg: Configuration dictionary.
        rows: Sample indices of the held-out year.
        slots: Slots to score.
        marker: Calm-wind direction marker.

    Returns:
        typing.Tuple[ScoreAcc, dict]: Overall and per-slot accumulators.
    """
    acc = ScoreAcc(marker)
    per_slot = {slot: ScoreAcc(marker) for slot in slots}
    for sta in station_ids:
        arr = workflow.load_arrays(sta, cfg)
        for slot in slots:
            x_val = arr['x'][rows][:, slot]
            pred = predict_sc(models[slot], x_val, marker)
            args = (
                arr['dir'][rows][:, slot].reshape(-1),
                arr['spd'][rows][:, slot].reshape(-1),
                pred[..., 0], pred[..., 1],
            )
            per_slot[slot].add(*args)
            acc.add(*args)
    return acc, per_slot


def load_matrix(
    station_ids: typing.Sequence[str], cfg: dict, rows: np.ndarray,
    slots: typing.Sequence[int],
) -> dict:
    """
    Load every training row into one in-memory matrix.

    Rows are ordered station -> sample -> slot. The slot index of every row is
    kept so that the lead-time scheme can slice its own subset.

    Args:
        station_ids: Training stations.
        cfg: Configuration dictionary.
        rows: Sample indices of the training years.
        slots: Lead-time slots to keep.

    Returns:
        dict: 'x', 'y', 'uv', 'slot' and the per-station 'offsets'.
    """
    n_feature = len(workflow.factor_columns(cfg)[0])
    n_slot = len(slots)
    n_station = len(station_ids)
    counts = np.zeros(n_station, dtype=np.int64)
    for index, sta in enumerate(station_ids):
        arr = workflow.load_arrays(sta, cfg)
        if arr is None:
            continue
        x_all = arr['x'][rows][:, slots]
        y_all = arr['y'][rows][:, slots]
        x_flat = x_all.reshape(-1, x_all.shape[-1])
        y_flat = y_all.reshape(-1, y_all.shape[-1])
        keep = (
            (~np.isnan(x_flat).any(axis=1))
            & (~np.isnan(y_flat).any(axis=1))
        )
        counts[index] = int(keep.sum())
    offsets = np.zeros(n_station + 1, dtype=np.int64)
    np.cumsum(counts, out=offsets[1:])
    total = int(offsets[-1])
    print(
        '  preloading {0} rows ({1:.1f} GB)'.format(
            total, total * (n_feature + 5) * 4 / 1024 ** 3
        ),
        flush=True,
    )
    x_buf = np.empty((total, n_feature), dtype=np.float32)
    y_buf = np.empty((total, 3), dtype=np.float32)
    uv_buf = np.empty((total, 2), dtype=np.float32)
    slot_buf = np.empty(total, dtype=np.int16)
    for index, sta in enumerate(station_ids):
        arr = workflow.load_arrays(sta, cfg)
        if arr is None:
            continue
        x_all = arr['x'][rows][:, slots]
        y_all = arr['y'][rows][:, slots]
        uv_all = arr['uv'][rows][:, slots]
        x_flat = x_all.reshape(-1, x_all.shape[-1])
        y_flat = y_all.reshape(-1, y_all.shape[-1])
        uv_flat = uv_all.reshape(-1, uv_all.shape[-1])
        keep = (
            (~np.isnan(x_flat).any(axis=1))
            & (~np.isnan(y_flat).any(axis=1))
        )
        slot_full = np.tile(np.arange(n_slot, dtype=np.int16), len(rows))
        block = slice(int(offsets[index]), int(offsets[index + 1]))
        x_buf[block] = x_flat[keep]
        y_buf[block] = y_flat[keep]
        uv_buf[block] = uv_flat[keep]
        slot_buf[block] = slot_full[keep]
    return {
        'x': x_buf, 'y': y_buf, 'uv': uv_buf,
        'slot': slot_buf, 'offsets': offsets,
    }


def run_unified_matrix(
    station_ids: typing.Sequence[str], cfg: dict, year: int, marker: float,
    n_total: int,
) -> ScoreAcc:
    """
    Run scheme 1 from a preloaded matrix instead of a Sequence.

    Args:
        station_ids: Stations of the fold.
        cfg: Configuration dictionary.
        year: Held-out year.
        marker: Calm-wind direction marker.
        n_total: Threads used by LightGBM.

    Returns:
        ScoreAcc: Accumulated scores of the fold.
    """
    train, test = fold_rows(cfg, year)
    slots = list(range(len(workflow.target_hours(cfg))))
    matrix = load_matrix(station_ids, cfg, train, slots)
    cfg_one = _with_jobs(cfg, n_total)
    params = lgb_params(cfg_one)
    models = list()
    for target in range(3):
        dataset = lgbm.Dataset(
            matrix['x'], label=matrix['y'][:, target], params=params,
            free_raw_data=False,
        )
        models.append(lgbm.train(params, dataset))
    del matrix
    return score_frames(models, station_ids, cfg_one, test, slots, marker)


def run_lead_matrix(
    station_ids: typing.Sequence[str], cfg: dict, year: int, marker: float,
    n_total: int,
) -> typing.Tuple[ScoreAcc, list]:
    """
    Run scheme 2 from a preloaded matrix, one model per lead time.

    Args:
        station_ids: Stations of the fold.
        cfg: Configuration dictionary.
        year: Held-out year.
        marker: Calm-wind direction marker.
        n_total: Threads used by LightGBM.

    Returns:
        typing.Tuple[ScoreAcc, list]: Overall and per-slot accumulators.
    """
    train, test = fold_rows(cfg, year)
    n_slot = len(workflow.target_hours(cfg))
    slots = list(range(n_slot))
    matrix = load_matrix(station_ids, cfg, train, slots)
    cfg_one = _with_jobs(cfg, n_total)
    params = lgb_params(cfg_one)
    total = ScoreAcc(marker)
    per_slot = list()
    for slot in slots:
        index = np.flatnonzero(matrix['slot'] == slot)
        if index.size < 100:
            per_slot.append(ScoreAcc(marker))
            continue
        models = list()
        for target in range(3):
            dataset = lgbm.Dataset(
                matrix['x'][index], label=matrix['y'][index, target],
                params=params, free_raw_data=False,
            )
            models.append(lgbm.train(params, dataset))
        slot_acc = _score_slots(
            {slot: models}, station_ids, cfg_one, test, [slot], marker
        )[1][slot]
        total.merge(slot_acc)
        per_slot.append(slot_acc)
    del matrix
    return total, per_slot


def lead_cache_path(
    work_dir: pathlib.Path, cfg: dict,
    station_ids: typing.Sequence[str], year: int,
) -> pathlib.Path:
    """Return a cache path unique to the grid, stations, and held-out year."""
    identity = workflow.cache_descriptor(cfg) + '\n' + '\n'.join(station_ids)
    digest = hashlib.sha256(identity.encode('utf-8')).hexdigest()[:16]
    return pathlib.Path(work_dir) / 'lead_{0}_{1}'.format(year, digest)


def run_lead_parallel(
    station_ids: typing.Sequence[str], cfg: dict, year: int, marker: float,
    n_total: int, work_dir: typing.Optional[pathlib.Path] = None,
    lead_workers: int = 0,
) -> typing.Tuple[ScoreAcc, list]:
    """Run scheme 2 after one resumable station-to-lead disk rearrangement.

    Args:
        station_ids: Stations of the fold.
        cfg: Configuration dictionary.
        year: Held-out year.
        marker: Calm-wind direction marker.
        n_total: Total thread budget.
        work_dir: Persistent lead-cache root.
        lead_workers: Outer lead workers (0 uses the total thread budget).

    Returns:
        typing.Tuple[ScoreAcc, list]: Overall and per-slot accumulators.
    """
    n_slot = len(workflow.target_hours(cfg))
    outer = max(1, min(lead_workers or n_total, n_slot))
    inner = max(1, n_total // outer)
    if work_dir is None:
        work_dir = workflow.pred_root(cfg).parent / 'benchmark_work'
    cache = lead_cache_path(work_dir, cfg, station_ids, year)
    print('  lead cache: {0}'.format(cache), flush=True)
    begin = time.time()
    build_lead_cache(station_ids, cfg, year, cache)
    prepare_seconds = time.time() - begin
    begin = time.time()
    slots = list(range(n_slot))
    chunks = _split(slots, outer)
    tasks = [
        (station_ids, cfg, year, chunk, marker, inner, cache)
        for chunk in chunks
    ]
    with ProcessPoolExecutor(max_workers=len(chunks)) as pool:
        results = list(pool.map(_lead_task, tasks))
    total = ScoreAcc(marker)
    per_slot = [None] * n_slot
    for acc, slot_results in results:
        total.merge(acc)
        for slot, slot_acc in slot_results.items():
            per_slot[slot] = slot_acc
    if any(acc is None for acc in per_slot):
        raise RuntimeError('At least one lead has no score checkpoint')
    common.atomic_json(cache / 'timing.json', {
        'prepare_seconds': prepare_seconds,
        'train_score_seconds': time.time() - begin,
        'outer': outer,
        'inner': inner,
    })
    return total, per_slot


def run_station_parallel(
    station_ids: typing.Sequence[str], cfg: dict, year: int, marker: float,
    n_total: int,
) -> ScoreAcc:
    """
    Run scheme 3 with four workers over the stations.

    Args:
        station_ids: Stations of the fold.
        cfg: Configuration dictionary.
        year: Held-out year.
        marker: Calm-wind direction marker.
        n_total: Total thread budget.

    Returns:
        ScoreAcc: Accumulated scores of the fold.
    """
    outer = 4
    inner = max(2, n_total // outer)
    chunks = _split(station_ids, outer)
    tasks = [(chunk, cfg, year, marker, inner) for chunk in chunks]
    with ProcessPoolExecutor(max_workers=len(chunks)) as pool:
        results = list(pool.map(_station_task, tasks))
    total = ScoreAcc(marker)
    for acc in results:
        total.merge(acc)
    return total


def run_site_lead(
    station_ids: typing.Sequence[str], cfg: dict, year: int, marker: float,
    n_total: int,
) -> typing.Tuple[ScoreAcc, list]:
    """
    Run scheme 4 with one worker per thread, stations split between them.

    Args:
        station_ids: Stations of the fold.
        cfg: Configuration dictionary.
        year: Held-out year.
        marker: Calm-wind direction marker.
        n_total: Total thread budget.

    Returns:
        typing.Tuple[ScoreAcc, list]: Overall and per-slot accumulators.
    """
    chunks = _split(station_ids, n_total)
    tasks = [(chunk, cfg, year, marker) for chunk in chunks]
    n_slot = len(workflow.target_hours(cfg))
    with ProcessPoolExecutor(max_workers=len(chunks)) as pool:
        results = list(pool.map(_station_lead_task, tasks))
    total = ScoreAcc(marker)
    per_slot = [ScoreAcc(marker) for _ in range(n_slot)]
    for acc, slot_results in results:
        total.merge(acc)
        for slot, slot_acc in enumerate(slot_results):
            per_slot[slot].merge(slot_acc)
    return total, per_slot


def read_fold_checkpoint(
    path: pathlib.Path, scheme: str, year: int,
    station_ids: typing.Sequence[str], n_slot: int,
) -> dict:
    """Read a fold checkpoint only when its run identity matches exactly."""
    payload = common.read_json(path)
    expected = {
        'scheme': scheme,
        'year': int(year),
        'stations': list(station_ids),
        'n_slot': int(n_slot),
    }
    for key, value in expected.items():
        if payload.get(key) != value:
            raise ValueError(
                'Fold checkpoint {0} mismatch for {1}'.format(path, key)
            )
    return payload


def main(
    schemes: typing.Sequence[str] = SCHEMES,
    limit: int = 0,
    years: typing.Optional[typing.Sequence[int]] = None,
    subset: int = 0,
    cores: int = 0,
    no_stream: bool = False,
    seed: int = 42,
    result_dir: typing.Optional[str] = None,
    work_dir: typing.Optional[str] = None,
    lead_workers: int = 0,
    keep_lead_cache: bool = False,
) -> None:
    """
    Run the selected schemes and write tables 6 and 7.

    Stations are sampled at random rather than taken from the head of the
    station list, because consecutive station identifiers cluster in space and
    a head slice would bias every score. The seed is fixed so that a smaller
    run can be reproduced exactly.

    Args:
        schemes: Scheme names to run.
        limit: Number of randomly sampled stations (0 means all).
        years: Held-out years to run (None means all folds).
        subset: Shared random station count for scheme 4 (0 means all).
        cores: Override of the thread budget (0 uses the configuration).
        no_stream: Preload the matrix instead of streaming.
        seed: Random seed used for the station sampling.
        result_dir: Isolated table directory (None uses configured tables).
        work_dir: Persistent checkpoint/cache directory.
        lead_workers: Outer workers for scheme 2 (0 uses all threads).
        keep_lead_cache: Retain caches after durable fold checkpoints.
    """
    unknown = [name for name in schemes if name not in SCHEMES]
    if unknown:
        print(
            'Unknown scheme: {0}; valid: {1}'.format(
                ', '.join(unknown), ', '.join(SCHEMES)
            ),
            flush=True,
        )
        return
    cfg = workflow.load_config()
    n_total = parallel_budget(cfg)
    if cores:
        n_total = int(cores)
    print(
        'Parallel budget: cores={0}  total={1}'.format(
            os.cpu_count(), n_total
        ),
        flush=True,
    )
    station_ids = workflow.station_ids(cfg)
    rng = np.random.default_rng(seed)
    if limit and limit < len(station_ids):
        picked = sorted(rng.choice(len(station_ids), limit, replace=False))
        station_ids = [station_ids[index] for index in picked]
    if 'station_lead' in schemes and subset:
        if subset < len(station_ids):
            picked = sorted(
                rng.choice(len(station_ids), subset, replace=False)
            )
            station_ids = [station_ids[index] for index in picked]
    slices = workflow.year_slices(cfg)
    year_list = list(years) if years else sorted(slices)
    n_slot = len(workflow.target_hours(cfg))
    n_train = int(cfg['constants']['n_samples']) - max(
        end - start for start, end in slices.values()
    )
    stream, avail_gb, need_gb = decide_stream(
        cfg, len(station_ids), n_train, n_slot
    )
    if no_stream:
        stream = False
    print(
        'Preload: need={0:.1f} GB  available={1:.1f} GB  stream={2}'.format(
            need_gb, avail_gb, stream
        ),
        flush=True,
    )
    marker = float(cfg['obs']['calm_marker'])
    table_dir = (
        pathlib.Path(result_dir) if result_dir
        else workflow.result_root(cfg) / 'tables'
    )
    work_root = (
        pathlib.Path(work_dir) if work_dir
        else workflow.pred_root(cfg).parent / 'benchmark_work'
    )
    checkpoint_dir = work_root / 'folds'
    table_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    rows = list()
    lead_rows = list()
    total_acc = {scheme: ScoreAcc(marker) for scheme in schemes}
    slot_totals = {scheme: {} for scheme in schemes}
    minutes = {scheme: 0.0 for scheme in schemes}
    for scheme in schemes:
        for year in year_list:
            checkpoint = checkpoint_dir / '{0}_{1}.json'.format(scheme, year)
            per_slot = None
            if checkpoint.exists():
                payload = read_fold_checkpoint(
                    checkpoint, scheme, year, station_ids, n_slot
                )
                acc = common.acc_from_dict(payload['acc'])
                elapsed = float(payload['minutes'])
                scores = payload['scores']
                if payload['per_slot'] is not None:
                    per_slot = [
                        common.acc_from_dict(item)
                        for item in payload['per_slot']
                    ]
                print(
                    'Resume {0} {1}: fold checkpoint is complete'.format(
                        scheme, year
                    ),
                    flush=True,
                )
            else:
                begin = time.time()
                print(
                    'Scheme {0}  year {1}  stations {2}'.format(
                        scheme, year, len(station_ids)
                    ),
                    flush=True,
                )
                if scheme == 'unified':
                    if stream:
                        acc = run_unified(
                            station_ids, cfg, year, marker, n_total
                        )
                    else:
                        acc = run_unified_matrix(
                            station_ids, cfg, year, marker, n_total
                        )
                elif scheme == 'lead':
                    acc, per_slot = run_lead_parallel(
                        station_ids, cfg, year, marker, n_total,
                        work_dir=work_root, lead_workers=lead_workers,
                    )
                elif scheme == 'station':
                    acc = run_station_parallel(
                        station_ids, cfg, year, marker, n_total
                    )
                else:
                    acc, per_slot = run_site_lead(
                        station_ids, cfg, year, marker, n_total
                    )
                elapsed = (time.time() - begin) / 60.0
                scores = acc.result()
                scores['scheme'] = scheme
                scores['year'] = year
                scores['n_stations'] = len(station_ids)
                scores['minutes'] = round(elapsed, 1)
                common.atomic_json(checkpoint, {
                    'scheme': scheme,
                    'year': year,
                    'stations': station_ids,
                    'n_slot': n_slot,
                    'scores': scores,
                    'minutes': elapsed,
                    'acc': common.acc_to_dict(acc),
                    'per_slot': (
                        None if per_slot is None else [
                            common.acc_to_dict(item) for item in per_slot
                        ]
                    ),
                })
                if scheme == 'lead' and not keep_lead_cache:
                    cache = lead_cache_path(
                        work_root, cfg, station_ids, year
                    )
                    try:
                        shutil.rmtree(cache)
                    except OSError as exc:
                        print('  cache cleanup deferred: {0}'.format(exc),
                              flush=True)
            total_acc[scheme].merge(acc)
            minutes[scheme] += elapsed
            rows.append(scores)
            if per_slot is not None:
                for slot, slot_acc in enumerate(per_slot, 1):
                    if slot not in slot_totals[scheme]:
                        slot_totals[scheme][slot] = ScoreAcc(marker)
                    slot_totals[scheme][slot].merge(slot_acc)
                    item = slot_acc.result()
                    item['scheme'] = scheme
                    item['year'] = year
                    item['lead_index'] = slot
                    lead_rows.append(item)
            print(
                '  done in {0:.1f} min'.format(scores['minutes']),
                flush=True,
            )

    table = pd.DataFrame(rows)
    table.to_csv(
        table_dir / 'table6_by_fold.csv', index=False,
        encoding='utf-8-sig'
    )
    write_text(
        table, table_dir, 'table6_by_fold',
        'Table 6 modelling schemes by fold', index=False,
    )
    overall_rows = list()
    for scheme, acc in total_acc.items():
        item = acc.result()
        item['scheme'] = scheme
        item['n_stations'] = len(station_ids)
        item['minutes'] = round(minutes[scheme], 1)
        overall_rows.append(item)
    overall = pd.DataFrame(overall_rows)
    overall.to_csv(
        table_dir / 'table6_schemes.csv', index=False,
        encoding='utf-8-sig'
    )
    write_text(
        overall, table_dir, 'table6_schemes',
        'Table 6 modelling schemes (pooled folds)', index=False,
    )
    if lead_rows:
        lead_table = pd.DataFrame(lead_rows)
        lead_table.to_csv(
            table_dir / 'table7_by_lead.csv', index=False,
            encoding='utf-8-sig'
        )
        write_text(
            lead_table, table_dir, 'table7_by_lead',
            'Table 7 scores by fold and lead index', index=False,
        )
        pooled_lead_rows = list()
        for scheme, slots in slot_totals.items():
            for slot, acc in sorted(slots.items()):
                item = acc.result()
                item['scheme'] = scheme
                item['lead_index'] = slot
                pooled_lead_rows.append(item)
        pooled_lead = pd.DataFrame(pooled_lead_rows)
        pooled_lead.to_csv(
            table_dir / 'table7_overall.csv', index=False,
            encoding='utf-8-sig'
        )
        write_text(
            pooled_lead, table_dir, 'table7_overall',
            'Table 7 pooled scores by lead index', index=False,
        )
    n_slot = len(workflow.target_hours(cfg))
    lead_outer = max(1, min(lead_workers or n_total, n_slot))
    meta = (
        'cores={0}  n_total={1}\n'.format(os.cpu_count(), n_total)
        + 'unified: inner={0} outer=1\n'.format(n_total)
        + 'lead: inner={0} outer={1}\n'.format(
            max(1, n_total // lead_outer), lead_outer)
        + 'station: inner={0} outer=4\n'.format(max(2, n_total // 4))
        + 'station_lead: inner=1 outer={0}\n'.format(n_total)
        + 'stations={0}  years={1}  seed={2}  random={3}\n'.format(
            len(station_ids), ','.join(str(item) for item in year_list),
            seed, bool(limit)
        )
        + 'stream={0}  need={1:.1f}GB  available={2:.1f}GB\n'.format(
            stream, need_gb, avail_gb
        )
    )
    (table_dir / 'table6_meta.txt').write_text(meta, encoding='utf-8')
    print('Result dir: {0}'.format(table_dir), flush=True)


if __name__ == '__main__':
    print('Program benchmark_schemes.py started', flush=True)
    parser = argparse.ArgumentParser(
        description='Compare the four modelling schemes'
    )
    parser.add_argument(
        '--schemes', type=str, default=','.join(SCHEMES),
        help='schemes to run, comma separated (default: all four)',
    )
    parser.add_argument(
        '--limit', type=int, default=0,
        help='number of randomly sampled stations (0 means all, the default)',
    )
    parser.add_argument(
        '--seed', type=int, default=42,
        help='random seed for the station sampling (default: 42)',
    )
    parser.add_argument(
        '--years', type=str, default='',
        help='held-out years, comma separated (empty means all six)',
    )
    parser.add_argument(
        '--subset', type=int, default=0,
        help='shared random station count, only used with station_lead '
             '(0 means all, the default)',
    )
    parser.add_argument(
        '--cores', type=int, default=0,
        help='override the thread budget (0 uses the configuration)',
    )
    parser.add_argument(
        '--no-stream', action='store_true',
        help='preload the matrix instead of streaming (needs large RAM)',
    )
    parser.add_argument(
        '--result-dir', type=str, default='',
        help='isolated table directory (default: configured result tables)',
    )
    parser.add_argument(
        '--work-dir', type=str, default='',
        help='persistent checkpoint and lead-cache directory',
    )
    parser.add_argument(
        '--lead-workers', type=int, default=0,
        help='outer workers for scheme 2 (0 uses the total thread budget)',
    )
    parser.add_argument(
        '--keep-lead-cache', action='store_true',
        help='retain completed lead caches after their fold checkpoints',
    )
    args = parser.parse_args()
    main(
        schemes=[item.strip() for item in args.schemes.split(',') if item],
        limit=args.limit,
        years=[
            int(item) for item in args.years.split(',') if item.strip()
        ] or None,
        subset=args.subset,
        cores=args.cores,
        no_stream=args.no_stream,
        seed=args.seed,
        result_dir=args.result_dir or None,
        work_dir=args.work_dir or None,
        lead_workers=args.lead_workers,
        keep_lead_cache=args.keep_lead_cache,
    )

