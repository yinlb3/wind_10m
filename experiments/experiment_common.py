#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Shared checkpoint and output helpers for the additional experiments.

Founded in 2026-11-30
Modified in 2026-11-30
@author: yinlb
"""

import json
import os
import pathlib
import typing

import numpy as np

from verify import ScoreAcc

ACC_SCALARS = (
    'n_ws', 's_abs', 's_sq', 's_mre', 'n_mre', 's_o', 's_p',
    's_oo', 's_pp', 's_op', 'n_wd', 'n_wd_base', 's_wabs', 's_wsq',
)


def experiment_root(cfg: dict) -> pathlib.Path:
    """Return the isolated experiment root beside the prediction directory.

    Args:
        cfg: Configuration dictionary.

    Returns:
        pathlib.Path: Experiment output root.
    """
    return pathlib.Path(cfg['paths']['pred_dir']).parent / 'experiments'


def atomic_json(path: pathlib.Path, payload: typing.Any) -> None:
    """Write JSON atomically so a partial file is never considered complete.

    Args:
        path: Destination JSON path.
        payload: JSON-serializable object.
    """
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    with open(temporary, 'w', encoding='utf-8') as handle:
        json.dump(
            payload, handle, ensure_ascii=False, indent=2, sort_keys=True
        )
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def read_json(path: pathlib.Path) -> typing.Any:
    """Read one JSON object from disk.

    Args:
        path: JSON path.

    Returns:
        typing.Any: Decoded object.
    """
    with open(path, 'r', encoding='utf-8') as handle:
        return json.load(handle)


def acc_to_dict(acc: ScoreAcc) -> dict:
    """Serialize every accumulator field needed for exact score merging.

    Args:
        acc: Score accumulator.

    Returns:
        dict: JSON-serializable accumulator state.
    """
    payload = {
        'marker': acc.marker,
        'include_calm': acc.include_calm,
    }
    for name in ACC_SCALARS:
        value = getattr(acc, name)
        payload[name] = int(value) if name.startswith('n_') else float(value)
    for name in ('cm_ws', 'cm_wd', 'cm_wd_grade'):
        payload[name] = getattr(acc, name).tolist()
    return payload


def acc_from_dict(payload: dict) -> ScoreAcc:
    """Restore a score accumulator from :func:`acc_to_dict` output.

    Args:
        payload: Serialized accumulator state.

    Returns:
        ScoreAcc: Restored accumulator.
    """
    mode = 'include' if payload['include_calm'] else 'exclude'
    acc = ScoreAcc(float(payload['marker']), mode)
    for name in ACC_SCALARS:
        value = payload[name]
        converted = int(value) if name.startswith('n_') else float(value)
        setattr(acc, name, converted)
    for name in ('cm_ws', 'cm_wd', 'cm_wd_grade'):
        setattr(acc, name, np.asarray(payload[name], dtype=np.int64))
    return acc


def append_jsonl(path: pathlib.Path, payload: dict) -> None:
    """Append and durably flush one complete JSON-lines checkpoint record.

    Args:
        path: JSON-lines progress file.
        payload: JSON-serializable record.
    """
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(payload, ensure_ascii=False, sort_keys=True) + '\n'
    with open(path, 'a', encoding='utf-8', newline='\n') as handle:
        handle.write(line)
        handle.flush()
        os.fsync(handle.fileno())


def read_jsonl(path: pathlib.Path) -> list:
    """Read complete JSON-lines records and reject partial checkpoint lines.

    Args:
        path: JSON-lines progress file.

    Returns:
        list: Decoded records in their original order.

    Raises:
        ValueError: If any non-empty line is invalid JSON.
    """
    rows = list()
    with open(path, 'r', encoding='utf-8') as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(
                    'Incomplete JSONL record in {0} at line {1}'.format(
                        path, line_number
                    )
                ) from exc
    return rows
