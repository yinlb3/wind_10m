#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Tests for the resumable experiment utilities and analyses.

Founded in 2026-11-30
Modified in 2026-12-05
@author: yinlb
"""

import json
import pathlib
import tempfile
import unittest

import numpy as np

from verify import ScoreAcc

try:
    from experiments import experiment_common as common
except ImportError:
    common = None


class ExperimentCommonTest(unittest.TestCase):
    """Exercise checkpoint persistence without external experiment data."""

    def test_atomic_json_and_score_round_trip(self) -> None:
        """A restored accumulator must preserve every score and matrix."""
        self.assertIsNotNone(common)
        acc = ScoreAcc(999017.0)
        acc.add(
            np.array([0.0, 90.0, 999017.0], dtype=np.float32),
            np.array([1.0, 2.0, 0.2], dtype=np.float32),
            np.array([10.0, 80.0, 999017.0], dtype=np.float32),
            np.array([1.5, 1.0, 0.2], dtype=np.float32),
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / 'state.json'
            common.atomic_json(path, common.acc_to_dict(acc))
            restored = common.acc_from_dict(common.read_json(path))
        np.testing.assert_equal(restored.result(), acc.result())
        np.testing.assert_array_equal(restored.cm_ws, acc.cm_ws)
        np.testing.assert_array_equal(restored.cm_wd, acc.cm_wd)
        np.testing.assert_array_equal(
            restored.cm_wd_grade, acc.cm_wd_grade
        )

    def test_jsonl_rejects_a_truncated_final_record(self) -> None:
        """A partial checkpoint line must not be silently accepted as done."""
        self.assertIsNotNone(common)
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / 'progress.jsonl'
            common.append_jsonl(path, {'station': '00001'})
            common.append_jsonl(path, {'station': '00002'})
            with open(path, 'ab') as handle:
                handle.write(b'{"station":"00003"')
            with self.assertRaises(ValueError):
                common.read_jsonl(path)

    def test_jsonl_returns_complete_records_in_order(self) -> None:
        """Resume must retain the original station completion order."""
        self.assertIsNotNone(common)
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / 'progress.jsonl'
            common.append_jsonl(path, {'station': '00001', 'n': 2})
            common.append_jsonl(path, {'station': '00002', 'n': 3})
            rows = common.read_jsonl(path)
        self.assertEqual(
            rows, [{'station': '00001', 'n': 2}, {'station': '00002', 'n': 3}]
        )


class CoverageExperimentTest(unittest.TestCase):
    """Check coverage masks and annual sensitivity calculations."""

    def test_coverage_separates_nwp_obs_and_shared(self) -> None:
        """Missing values must affect only their corresponding coverage mask."""
        try:
            from experiments import coverage_experiment as coverage
        except ImportError:
            coverage = None
        self.assertIsNotNone(coverage)
        from src import workflow

        cfg = workflow.load_config()
        cfg['constants']['n_samples'] = 2
        cfg['lead'].update(grid_start=3, grid_end=6, grid_step=3)
        arrays = {
            'x': np.ones((2, 2, 2), dtype=np.float32),
            'spd': np.ones((2, 2), dtype=np.float32),
        }
        arrays['x'][0, 0, 0] = np.nan
        arrays['x'][1, 1, 1] = np.nan
        arrays['spd'][0, 1] = np.nan
        result = coverage.count_coverage(arrays, cfg)
        self.assertEqual(
            result['year'][2019], [4, 2, 3, 1]
        )
        self.assertEqual(
            result['year_lead'][(2019, 0)], [2, 1, 2, 1]
        )
        self.assertEqual(
            result['year_lead'][(2019, 1)], [2, 1, 1, 0]
        )
        self.assertEqual(
            result['year_month'][(2019, 1)], [4, 2, 3, 1]
        )

    def test_coverage_uses_forecast_initial_year(self) -> None:
        """A 2024 forecast must stay in 2024 even when valid in 2025."""
        from experiments import coverage_experiment as coverage
        from src import workflow

        cfg = workflow.load_config()
        cfg['constants']['n_samples'] = 1
        cfg['constants']['start_time'] = '2024-12-31 00:00:00'
        cfg['lead'].update(grid_start=240, grid_end=240, grid_step=3)
        arrays = {
            'x': np.ones((1, 1, 2), dtype=np.float32),
            'spd': np.ones((1, 1), dtype=np.float32),
        }
        result = coverage.count_coverage(arrays, cfg)
        self.assertEqual(result['year'], {2024: [1, 1, 1, 1]})
        self.assertNotIn(2025, result['year'])

    def test_year_sensitivity_uses_sse_and_counts(self) -> None:
        """Leave-one-year-out RMSE must pool SSE rather than average RMSE."""
        try:
            from experiments import coverage_experiment as coverage
        except ImportError:
            coverage = None
        self.assertIsNotNone(coverage)
        import pandas as pd

        frame = pd.DataFrame({
            'model': ['A', 'A', 'A'],
            'year': [2019, 2020, 2021],
            'ws_rmse': [1.0, 3.0, 5.0],
            'n_ws': [100, 100, 10],
        })
        row = coverage.year_sensitivity(frame)[0]
        self.assertAlmostEqual(row['pooled_all_rmse'], np.sqrt(1250 / 210))
        self.assertAlmostEqual(row['leave_2021_rmse'], np.sqrt(5))
        self.assertAlmostEqual(row['equal_year_rmse'], 3.0)


class RobustnessExperimentTest(unittest.TestCase):
    """Check paired bootstrap and lead-grid interpretation."""

    def test_bootstrap_deterministic_and_ignores_nan_pairs(self) -> None:
        """Resampling must pair stations and use only mutually valid RMSE."""
        try:
            from experiments import robustness_experiment as robustness
        except ImportError:
            robustness = None
        self.assertIsNotNone(robustness)
        first = np.array([1.0, 2.0, np.nan])
        baseline = np.array([2.0, 4.0, 100.0])
        one = robustness.paired_bootstrap(first, baseline, 100, 42)
        two = robustness.paired_bootstrap(first, baseline, 100, 42)
        self.assertEqual(one, two)
        self.assertEqual(one['n_stations'], 2)
        self.assertAlmostEqual(one['mean_a'], 1.5)
        self.assertAlmostEqual(one['mean_baseline'], 3.0)
        self.assertAlmostEqual(one['reduction'], 1.5)
        self.assertAlmostEqual(one['percent_reduction'], 50.0)

    def test_original_and_interpolated_leads_match_source_grid(self) -> None:
        """Only source NWP slots may be labelled non-interpolated."""
        try:
            from experiments import robustness_experiment as robustness
        except ImportError:
            robustness = None
        self.assertIsNotNone(robustness)
        from src import workflow

        cfg = workflow.load_config()
        original = robustness.original_lead_mask(cfg)
        hours = workflow.target_hours(cfg)
        self.assertTrue(original[np.flatnonzero(hours == 72)[0]])
        self.assertFalse(original[np.flatnonzero(hours == 75)[0]])
        self.assertTrue(original[np.flatnonzero(hours == 78)[0]])
        self.assertTrue(original[np.flatnonzero(hours == 240)[0]])
        self.assertEqual(robustness.lead_period(72), '3-72 h')
        self.assertEqual(robustness.lead_period(75), '75-120 h')
        self.assertEqual(robustness.lead_period(240), '123-240 h')


class AngleAblationTest(unittest.TestCase):
    """Check direct-angle conversion and A-equivalent speed training."""

    def test_raw_prediction_wraps_degrees_and_handles_calm(self) -> None:
        """Raw degrees must be wrapped only after model prediction."""
        try:
            from experiments import angle_ablation as angle
        except ImportError:
            angle = None
        self.assertIsNotNone(angle)
        raw = np.array([[0.2, 370.0], [2.0, -10.0]], dtype=np.float32)
        result = angle.raw_to_ds(raw, 999017.0)
        np.testing.assert_array_equal(
            result,
            np.array([[999017.0, 0.3], [350.0, 2.0]], dtype=np.float32),
        )

    def test_raw_model_speed_matches_a_training_rows(self) -> None:
        """Changing only the direction target must not change speed fitting."""
        try:
            from experiments import angle_ablation as angle
        except ImportError:
            angle = None
        self.assertIsNotNone(angle)
        from src import workflow
        from train import process_station

        rng = np.random.default_rng(123)
        cfg = workflow.load_config()
        cfg['model']['lgb_n_jobs'] = 1
        cfg['lead'].update(grid_start=3, grid_end=3, grid_step=3)
        x_val = rng.normal(size=(120, 1, 26)).astype(np.float32)
        speed = rng.uniform(0.5, 10.0, size=(120, 1)).astype(np.float32)
        direction = rng.uniform(0.0, 360.0, size=(120, 1)).astype(np.float32)
        arrays = {
            'x': x_val,
            'dir': direction,
            'spd': speed,
            'y': workflow.encode_sc(direction, speed, cfg),
            'uv': workflow.encode_uv(direction, speed, cfg),
        }
        train_index = np.arange(100)
        expected = process_station(
            arrays, cfg, 100, 120, train_index, ('LightGBM-A',)
        )['LightGBM-A']
        actual = angle.process_raw_station(
            arrays, cfg, 100, 120, train_index
        )
        np.testing.assert_array_equal(actual[..., 1], expected[..., 1])


class ModelExperimentTest(unittest.TestCase):
    """Check calibration fitting and hybrid construction."""

    def test_affine_fit_and_constant_predictor_fallback(self) -> None:
        """A constant predictor must use the supplied global fallback."""
        try:
            from experiments import model_experiments as models
        except ImportError:
            models = None
        self.assertIsNotNone(models)
        slope, intercept = models.fit_affine(
            np.array([1.0, 2.0, 3.0]), np.array([3.0, 5.0, 7.0])
        )
        self.assertAlmostEqual(slope, 2.0)
        self.assertAlmostEqual(intercept, 1.0)
        fallback = models.fit_affine(
            np.array([2.0, 2.0]), np.array([3.0, 5.0]), fallback=(1.5, 0.5)
        )
        self.assertEqual(fallback, (1.5, 0.5))

    def test_hybrid_uses_a_speed_b_direction_and_a_calm_mask(self) -> None:
        """Hybrid calm labels must follow A speed rather than B direction."""
        try:
            from experiments import model_experiments as models
        except ImportError:
            models = None
        self.assertIsNotNone(models)
        a = np.array([[10.0, 2.0], [20.0, 0.2]], dtype=np.float32)
        b = np.array([[80.0, 1.0], [70.0, 1.5]], dtype=np.float32)
        result = models.make_hybrid(a, b, 999017.0)
        np.testing.assert_array_equal(
            result,
            np.array([[80.0, 2.0], [999017.0, 0.3]], dtype=np.float32),
        )


if __name__ == '__main__':
    unittest.main()
