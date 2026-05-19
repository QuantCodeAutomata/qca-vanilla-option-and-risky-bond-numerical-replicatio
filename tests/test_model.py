"""
test_model.py
-------------
Unit tests for src/model.py
"""

import pytest
import numpy as np
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.model import (
    default_intensity,
    default_intensity_log,
    make_intensity_fn,
    make_intensity_log_fn,
    discount_factor,
    forward_price,
)


class TestDefaultIntensity:
    def test_at_reference_price(self):
        """lambda(S0) = c when S = S0."""
        c, S0, p = 0.05, 50.0, 2.0
        lam = default_intensity(S0, c, S0, p)
        assert abs(lam - c) < 1e-12

    def test_below_reference_increases(self):
        """lambda increases as S decreases below S0 for p > 0."""
        c, S0, p = 0.05, 50.0, 2.0
        lam_low = default_intensity(25.0, c, S0, p)
        lam_ref = default_intensity(50.0, c, S0, p)
        assert lam_low > lam_ref

    def test_above_reference_decreases(self):
        """lambda decreases as S increases above S0 for p > 0."""
        c, S0, p = 0.05, 50.0, 2.0
        lam_high = default_intensity(100.0, c, S0, p)
        lam_ref = default_intensity(50.0, c, S0, p)
        assert lam_high < lam_ref

    def test_p_zero_constant(self):
        """For p=0, lambda = c regardless of S."""
        c, S0, p = 0.05, 50.0, 0.0
        for S in [10.0, 50.0, 100.0, 200.0]:
            lam = default_intensity(S, c, S0, p)
            assert abs(lam - c) < 1e-12

    def test_c_zero(self):
        """For c=0, lambda = 0 everywhere."""
        S0, p = 50.0, 2.0
        for S in [10.0, 50.0, 100.0]:
            lam = default_intensity(S, 0.0, S0, p)
            assert abs(lam) < 1e-12

    def test_negative_S_raises(self):
        """Negative stock price should raise ValueError."""
        with pytest.raises(ValueError):
            default_intensity(-10.0, 0.05, 50.0, 2.0)

    def test_zero_S_raises(self):
        """Zero stock price should raise ValueError."""
        with pytest.raises(ValueError):
            default_intensity(0.0, 0.05, 50.0, 2.0)

    def test_array_input(self):
        """Vectorised input should return array of same shape."""
        S = np.array([25.0, 50.0, 100.0])
        lam = default_intensity(S, 0.05, 50.0, 2.0)
        assert lam.shape == S.shape

    def test_power_scaling(self):
        """lambda(S) = c*(S0/S)^p: verify exact formula."""
        c, S0, p = 0.05, 50.0, 2.0
        S = 25.0
        expected = c * (S0 / S) ** p
        assert abs(default_intensity(S, c, S0, p) - expected) < 1e-12


class TestDefaultIntensityLog:
    def test_consistency_with_stock_space(self):
        """Log-space and stock-space intensities should agree."""
        c, S0, p = 0.05, 50.0, 2.0
        S = 30.0
        z = np.log(S)
        z0 = np.log(S0)
        lam_log = default_intensity_log(z, c, z0, p)
        lam_stock = default_intensity(S, c, S0, p)
        assert abs(lam_log - lam_stock) < 1e-10


class TestDiscountFactor:
    def test_zero_maturity(self):
        """Discount factor at T=0 should be 1."""
        assert abs(discount_factor(0.04, 0.0) - 1.0) < 1e-12

    def test_positive_rate(self):
        """Discount factor should be < 1 for positive rate and T > 0."""
        assert discount_factor(0.04, 1.0) < 1.0

    def test_formula(self):
        """Verify exp(-r*T) formula."""
        r, T = 0.04, 5.0
        expected = np.exp(-r * T)
        assert abs(discount_factor(r, T) - expected) < 1e-12


class TestForwardPrice:
    def test_formula(self):
        """Verify S0*exp((r-q)*T) formula."""
        S0, r, q, T = 50.0, 0.04, 0.02, 1.0
        expected = S0 * np.exp((r - q) * T)
        assert abs(forward_price(S0, r, q, T) - expected) < 1e-10

    def test_zero_maturity(self):
        """Forward price at T=0 should equal S0."""
        assert abs(forward_price(50.0, 0.04, 0.02, 0.0) - 50.0) < 1e-10
