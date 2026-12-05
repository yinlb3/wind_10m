#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Tests for the unified optimal-threshold speed correction experiment.

Founded in 2026-12-05
Modified in 2026-12-05
@author: yinlb
"""

import json
import pathlib
import tempfile
import unittest

import numpy as np

from src import workflow

try:
    from experiments import ots_experiment as ots
except ImportError:
    ots = None


class OTSExperimentTest(unittest.TestCase):
    """Check unified OTS fitting, mapping, and held-out fold output."""

    def test_fit_recovers_multiplicative_bias(self) -> None:
        """A perfect 1:2 forecast/observation relation needs half thresholds."""
        self.assertIsNotNone(ots)
        base = np.tile(
            np.arange(1, 101, dtype=np.float32) / 10.0, 5
        )
        nwp = np.concatenate([base, [np.nan]])
        obs = np.concatenate([base * 2.0, [4.0]])
        fitted = ots.fit_ots(
            nwp, obs, obs_thresholds=(1.0, 2.0, 4.0)
        )
        self.assertFalse(fitted['fallback'])
        np.testing.assert_allclose(
            fitted['forecast_thresholds'], [0.5, 1.0, 2.0], atol=1e-6
        )
        np.testing.assert_allclose(fitted['ts'], [1.0, 1.0, 1.0])
        corrected = ots.apply_ots(
            np.array([0.25, 0.5, 1.0, 2.0, 4.0], dtype=np.float32),
            fitted['forecast_thresholds'],
            obs_thresholds=(1.0, 2.0, 4.0),
        )
        np.testing.assert_allclose(
            corrected, [0.5, 1.0, 2.0, 4.0, 8.0], rtol=1e-5
        )

    def test_insufficient_samples_use_identity_mapping(self) -> None:
        """Too few valid pairs must not produce unstable learned thresholds."""
        self.assertIsNotNone(ots)
        fitted = ots.fit_ots(
            np.array([1.0, 2.0, np.nan], dtype=np.float32),
            np.array([2.0, 4.0, 5.0], dtype=np.float32),
            obs_thresholds=(1.0, 2.0, 4.0),
        )
        self.assertTrue(fitted['fallback'])
        self.assertEqual(fitted['n_samples'], 2)
        self.assertEqual(fitted['forecast_thresholds'], [1.0, 2.0, 4.0])
        values = np.array([0.5, 1.0, 3.0, 8.0], dtype=np.float32)
        corrected = ots.apply_ots(
            values,
            fitted['forecast_thresholds'],
            obs_thresholds=(1.0, 2.0, 4.0),
        )
        np.testing.assert_allclose(corrected, values)

    def test_mapping_deduplicates_thresholds_and_preserves_missing(
        self
    ) -> None:
        """Zero-width segments must not divide by zero or erase NaN values."""
        self.assertIsNotNone(ots)
        values = np.array([0.0, 0.5, 2.0, 3.0, np.nan], dtype=np.float32)
        corrected = ots.apply_ots(
            values,
            [0.5, 0.5, 2.0],
            obs_thresholds=(1.0, 2.0, 4.0),
        )
        np.testing.assert_allclose(corrected[:4], [0.0, 2.0, 4.0, 6.0])
        self.assertTrue(np.isnan(corrected[-1]))

    def test_run_fold_excludes_held_out_year(self) -> None:
        """A 2020 fit must learn 2019's 2x relation, not 2020's 3x relation."""
        self.assertIsNotNone(ots)
        cfg = workflow.load_config()
        cfg['constants']['n_samples'] = 1460
        cfg['lead'].update(grid_start=3, grid_end=3, grid_step=3)
        stations = ['a', 'b']
        arrays = {}
        held_out_nwp = {}
        for station in stations:
            base = np.resize(
                np.arange(1, 101, dtype=np.float32) / 10.0, 1460
            )
            speed = base.reshape(1460, 1)
            observed = speed * np.where(
                np.arange(1460)[:, None] < 730, 2.0, 3.0
            )
            x_val = np.zeros((1460, 1, 5), dtype=np.float32)
            x_val[..., 3] = -speed
            arrays[station] = {
                'x': x_val,
                'dir': np.full((1460, 1), 90.0, dtype=np.float32),
                'spd': observed.astype(np.float32),
            }
            held_out_nwp[station] = speed[730:]

        def loader(station: str, config: dict) -> dict:
            self.assertIs(config, cfg)
            return arrays[station]

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = pathlib.Path(tmp)
            ots.run_fold(
                stations, cfg, 2020, out_dir,
                obs_thresholds=(1.0, 2.0, 4.0), loader=loader,
            )
            with open(
                out_dir / 'checkpoints' / 'fit_2020.json',
                'r', encoding='utf-8',
            ) as handle:
                fitted = json.load(handle)
            np.testing.assert_allclose(
                fitted['mapping']['forecast_thresholds'],
                [0.5, 1.0, 2.0], atol=1e-6,
            )
            prediction = np.load(out_dir / 'pred' / 'ots_1_2020.npy')
            self.assertEqual(prediction.shape, (730, 1, 2, 2))
            self.assertEqual(prediction.dtype, np.float32)
            for index, station in enumerate(stations):
                np.testing.assert_allclose(
                    prediction[..., index, 1],
                    held_out_nwp[station] * 2.0, rtol=1e-5,
                )
            self.assertEqual(fitted['scores']['n_ws'], 1460)

        self.assertFalse((out_dir / 'pred' / 'ots_1_2019.npy').exists())


if __name__ == '__main__':
    unittest.main()
