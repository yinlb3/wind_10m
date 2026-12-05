#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Synthetic checks for the resumable lead-major benchmark cache.

Founded in 2026-11-30
Modified in 2026-12-05
@author: yinlb
"""

import pathlib
import tempfile
import unittest
from unittest import mock

import numpy as np

import benchmark_schemes as benchmark
from src import workflow


class LeadCacheTest(unittest.TestCase):
    """Verify lead-cache values, ordering, masks, and crash recovery."""

    def setUp(self) -> None:
        """Create two tiny stations with three distinct initial years."""
        self.cfg = workflow.load_config()
        self.cfg['constants'].update(
            n_samples=3, start_time='2021-01-01 00:00:00', cycle_hours=8760
        )
        self.cfg['lead'].update(grid_start=3, grid_end=6, grid_step=3)
        self.arrays = {}
        for station_index, station in enumerate(('00001', '00002')):
            sample = np.arange(3, dtype=np.float32)[:, None, None]
            lead = np.arange(2, dtype=np.float32)[None, :, None]
            feature = np.arange(26, dtype=np.float32)[None, None, :]
            target = np.arange(3, dtype=np.float32)[None, None, :]
            base = station_index * 100000.0
            x_val = base + sample * 1000 + lead * 100 + feature
            y_val = base + sample * 1000 + lead * 100 + target
            direction = np.broadcast_to(
                base + sample[..., 0] * 1000 + lead[..., 0] * 100,
                (3, 2),
            ).copy()
            speed = direction + 10.0
            self.arrays[station] = {
                'x': x_val.astype(np.float32),
                'y': y_val.astype(np.float32),
                'uv': np.zeros((3, 2, 2), dtype=np.float32),
                'dir': direction.astype(np.float32),
                'spd': speed.astype(np.float32),
            }
        self.arrays['00001']['x'][0, 0, 0] = np.nan
        self.arrays['00001']['y'][2, 1, 1] = np.nan
        self.arrays['00002']['x'][1, 1, 0] = np.nan

    def test_cache_matches_matrix_and_recovers_partial_write(self) -> None:
        """Resume must truncate uncheckpointed bytes and preserve row order."""
        self.assertTrue(hasattr(benchmark, 'LeadCache'))
        stations = ['00001', '00002']
        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = pathlib.Path(tmp) / 'lead_cache'
            writer = benchmark.LeadCache(
                cache_dir, self.cfg, 2022, stations, 26
            )
            writer.append_station('00001', self.arrays['00001'])
            writer.checkpoint()
            writer.close()
            with open(cache_dir / 'train_x_0.dat', 'ab') as handle:
                handle.write(b'partial garbage')

            writer = benchmark.LeadCache(
                cache_dir, self.cfg, 2022, stations, 26
            )
            writer.append_station('00002', self.arrays['00002'])
            writer.finish()
            writer.close()

            with mock.patch.object(
                benchmark.workflow, 'load_arrays',
                side_effect=lambda station, cfg: self.arrays[station],
            ):
                train, test = benchmark.fold_rows(self.cfg, 2022)
                old_train = benchmark.load_matrix(
                    stations, self.cfg, train, [0, 1]
                )
                old_test = benchmark.load_eval_matrix(
                    stations, self.cfg, test, [0, 1]
                )
            for slot in (0, 1):
                arrays = benchmark.open_lead_arrays(cache_dir, slot)
                train_index = old_train['slot'] == slot
                test_index = old_test['slot'] == slot
                np.testing.assert_array_equal(
                    arrays['train_x'], old_train['x'][train_index]
                )
                np.testing.assert_array_equal(
                    arrays['train_y'], old_train['y'][train_index]
                )
                np.testing.assert_array_equal(
                    arrays['test_x'], old_test['x'][test_index]
                )
                np.testing.assert_array_equal(
                    arrays['test_dir'], old_test['dir'][test_index]
                )
                np.testing.assert_array_equal(
                    arrays['test_spd'], old_test['spd'][test_index]
                )
                del arrays

    def test_lead_task_reuses_completed_score_checkpoint(self) -> None:
        """A scored lead must not be trained again after interruption."""
        from experiments import experiment_common as common
        from verify import ScoreAcc

        acc = ScoreAcc(999017.0)
        acc.add(
            np.array([90.0], dtype=np.float32),
            np.array([2.0], dtype=np.float32),
            np.array([80.0], dtype=np.float32),
            np.array([2.5], dtype=np.float32),
        )
        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = pathlib.Path(tmp)
            common.atomic_json(cache_dir / 'slot_0.json', {
                'acc': common.acc_to_dict(acc),
            })
            try:
                total, per_slot = benchmark._lead_task((
                    [], self.cfg, 2022, [0], 999017.0, 1, cache_dir
                ))
            except FileNotFoundError as exc:
                self.fail('Completed lead was recomputed: {0}'.format(exc))
        np.testing.assert_equal(total.result(), acc.result())
        np.testing.assert_equal(per_slot[0].result(), acc.result())

    def test_fold_checkpoint_validates_run_identity(self) -> None:
        """A checkpoint from another station sample must be rejected."""
        from experiments import experiment_common as common
        from verify import ScoreAcc

        acc = ScoreAcc(999017.0)
        payload = {
            'scheme': 'lead',
            'year': 2022,
            'stations': ['00001', '00002'],
            'n_slot': 2,
            'scores': {'n_ws': 0},
            'minutes': 1.25,
            'acc': common.acc_to_dict(acc),
            'per_slot': [common.acc_to_dict(acc), common.acc_to_dict(acc)],
        }
        self.assertTrue(hasattr(benchmark, 'read_fold_checkpoint'))
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / 'fold.json'
            common.atomic_json(path, payload)
            restored = benchmark.read_fold_checkpoint(
                path, 'lead', 2022, ['00001', '00002'], 2
            )
            self.assertEqual(restored['minutes'], 1.25)
            with self.assertRaises(ValueError):
                benchmark.read_fold_checkpoint(
                    path, 'lead', 2022, ['00001'], 2
                )


if __name__ == '__main__':
    unittest.main()
