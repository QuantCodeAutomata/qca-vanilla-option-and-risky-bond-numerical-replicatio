"""
test_calibration.py
-------------------
Tests for src/calibration.py

Tests:
1. make_targets produces correct bond and call prices
2. Calibration converges for simple cases
3. Calibrated model matches targets
"""

import pytest
import numpy as np
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.calibration import make_targets, run_calibration
from src.black_scholes import atm_call_price_from_vol, atm_forward_strike


class TestMakeTargets:
    def test_bond_prices_decreasing(self):
        """Risky bond prices should decrease with maturity."""
        S0, r, q = 50.0, 0.04, 0.02
        cal_times = np.array([0.5, 1.0, 2.0, 5.0])
        B, C = make_targets(S0, r, q, 0.05, 0.40, cal_times)
        assert np.all(np.diff(B) < 0)

    def test_bond_formula(self):
        """Bond price should equal exp(-r*T)*exp(-s*T)."""
        S0, r, q, s = 50.0, 0.04, 0.02, 0.05
        cal_times = np.array([1.0, 2.0])
        B, _ = make_targets(S0, r, q, s, 0.40, cal_times)
        for i, T in enumerate(cal_times):
            expected = np.exp(-r * T) * np.exp(-s * T)
            assert abs(B[i] - expected) < 1e-10

    def test_call_prices_positive(self):
        """ATM call prices should be positive."""
        S0, r, q = 50.0, 0.04, 0.02
        cal_times = np.array([0.5, 1.0, 2.0])
        _, C = make_targets(S0, r, q, 0.05, 0.40, cal_times)
        assert np.all(C > 0)

    def test_call_prices_match_bs(self):
        """ATM call prices should match Black-Scholes formula."""
        S0, r, q, sigma = 50.0, 0.04, 0.02, 0.40
        cal_times = np.array([1.0, 2.0])
        _, C = make_targets(S0, r, q, 0.05, sigma, cal_times)
        for i, T in enumerate(cal_times):
            expected = atm_call_price_from_vol(S0, r, q, T, sigma)
            assert abs(C[i] - expected) < 1e-8


class TestRunCalibration:
    """Integration tests for the full calibration pipeline."""

    def test_calibration_runs_without_error(self):
        """Calibration should complete without raising exceptions."""
        result = run_calibration(
            S0=50.0, r=0.04, q=0.02,
            risky_spread=0.05, atm_vol=0.40,
            intensity_power=2.0,
            T_max=1.0,  # short horizon for speed
            cal_freq=1.0 / 12.0,
            N_z=100,
            z_width=5.0,
            dt_step=1.0 / 52.0,
            tol=1e-4,
            max_alternations=10,
        )
        assert "a_vals" in result
        assert "b_vals" in result
        assert len(result["a_vals"]) > 0

    def test_calibrated_params_positive(self):
        """Calibrated a and b should be positive."""
        result = run_calibration(
            S0=50.0, r=0.04, q=0.02,
            risky_spread=0.05, atm_vol=0.40,
            intensity_power=2.0,
            T_max=1.0,
            cal_freq=1.0 / 12.0,
            N_z=100,
            z_width=5.0,
            dt_step=1.0 / 52.0,
            tol=1e-4,
            max_alternations=10,
        )
        assert np.all(result["a_vals"] > 0)
        assert np.all(result["b_vals"] > 0)

    def test_calibration_fit_quality(self):
        """Calibrated model should approximately match targets."""
        result = run_calibration(
            S0=50.0, r=0.04, q=0.02,
            risky_spread=0.05, atm_vol=0.40,
            intensity_power=2.0,
            T_max=1.0,
            cal_freq=1.0 / 12.0,
            N_z=100,
            z_width=5.0,
            dt_step=1.0 / 52.0,
            tol=1e-4,
            max_alternations=10,
        )
        # Residuals should be small
        if len(result["residuals_B"]) > 0:
            assert result["residuals_B"].max() < 0.05
        if len(result["residuals_C"]) > 0:
            assert result["residuals_C"].max() < 0.05
