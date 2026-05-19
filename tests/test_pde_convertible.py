"""
test_pde_convertible.py
-----------------------
Tests for src/pde_convertible.py

Tests:
1. Bond floor is positive
2. Convertible >= bond floor (conversion right adds value)
3. Recovery convergence at low S
4. Callable convertible <= uncallable convertible
"""

import pytest
import numpy as np
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.pde_convertible import price_convertible, price_at_S0


def make_simple_params(T: float = 5.0, sigma: float = 0.30, c: float = 0.05):
    """Create simple constant parameter arrays for testing."""
    S0 = 50.0
    y0 = np.log(S0)
    n_intervals = max(int(np.round(T / (1.0 / 12.0))), 1)
    a_times = np.array([(i + 1) / 12.0 for i in range(n_intervals)])
    a_vals = np.full(n_intervals, c)
    b_vals = np.full(n_intervals, sigma)
    return a_times, a_vals, b_vals, y0


class TestPriceConvertible:
    def test_bond_floor_positive(self):
        """Bond floor should be positive."""
        T = 5.0
        a_times, a_vals, b_vals, y0 = make_simple_params(T)
        z, v = price_convertible(
            S0=50.0, T=T, r=0.04, q=0.02,
            notional=100.0, coupon_rate=0.03, coupon_freq=2,
            recovery_frac=0.40, conversion_ratio=1.0,
            call_price=None, call_start=None,
            put_price=None, put_dates=None,
            a_times=a_times, a_vals=a_vals,
            b_times=a_times, b_vals=b_vals,
            y0=y0, intensity_power=2.0,
            N_z=100, theta_fd=0.5, n_rannacher=2,
            dt_step=1.0 / 52.0, price_bond_floor=True,
        )
        bf = price_at_S0(z, v, 50.0)
        assert bf > 0.0

    def test_convertible_geq_bond_floor(self):
        """Convertible value should be >= bond floor at S0."""
        T = 5.0
        a_times, a_vals, b_vals, y0 = make_simple_params(T)

        z_bf, v_bf = price_convertible(
            S0=50.0, T=T, r=0.04, q=0.02,
            notional=100.0, coupon_rate=0.03, coupon_freq=2,
            recovery_frac=0.40, conversion_ratio=1.0,
            call_price=None, call_start=None,
            put_price=None, put_dates=None,
            a_times=a_times, a_vals=a_vals,
            b_times=a_times, b_vals=b_vals,
            y0=y0, intensity_power=2.0,
            N_z=100, theta_fd=0.5, n_rannacher=2,
            dt_step=1.0 / 52.0, price_bond_floor=True,
        )

        z_cv, v_cv = price_convertible(
            S0=50.0, T=T, r=0.04, q=0.02,
            notional=100.0, coupon_rate=0.03, coupon_freq=2,
            recovery_frac=0.40, conversion_ratio=1.0,
            call_price=None, call_start=None,
            put_price=None, put_dates=None,
            a_times=a_times, a_vals=a_vals,
            b_times=a_times, b_vals=b_vals,
            y0=y0, intensity_power=2.0,
            N_z=100, theta_fd=0.5, n_rannacher=2,
            dt_step=1.0 / 52.0, price_bond_floor=False,
        )

        bf = price_at_S0(z_bf, v_bf, 50.0)
        cv = price_at_S0(z_cv, v_cv, 50.0)
        assert cv >= bf - 0.5  # allow small numerical tolerance

    def test_recovery_at_low_S(self):
        """At very low S, bond floor should approach recovery value."""
        T = 5.0
        a_times, a_vals, b_vals, y0 = make_simple_params(T, c=0.10)
        recovery = 0.40 * 100.0  # 40

        z, v = price_convertible(
            S0=50.0, T=T, r=0.04, q=0.02,
            notional=100.0, coupon_rate=0.03, coupon_freq=2,
            recovery_frac=0.40, conversion_ratio=1.0,
            call_price=None, call_start=None,
            put_price=None, put_dates=None,
            a_times=a_times, a_vals=a_vals,
            b_times=a_times, b_vals=b_vals,
            y0=y0, intensity_power=2.0,
            N_z=150, theta_fd=0.5, n_rannacher=2,
            dt_step=1.0 / 52.0, price_bond_floor=True,
        )

        # At very low S (e.g. S=1), bond floor should be near recovery
        bf_low = price_at_S0(z, v, 1.0)
        assert bf_low < recovery + 10.0  # should be near or below recovery

    def test_callable_leq_uncallable(self):
        """Callable convertible should be <= uncallable convertible."""
        T = 5.0
        a_times, a_vals, b_vals, y0 = make_simple_params(T)

        z_nc, v_nc = price_convertible(
            S0=50.0, T=T, r=0.04, q=0.02,
            notional=100.0, coupon_rate=0.03, coupon_freq=2,
            recovery_frac=0.40, conversion_ratio=1.0,
            call_price=None, call_start=None,
            put_price=None, put_dates=None,
            a_times=a_times, a_vals=a_vals,
            b_times=a_times, b_vals=b_vals,
            y0=y0, intensity_power=2.0,
            N_z=100, theta_fd=0.5, n_rannacher=2,
            dt_step=1.0 / 52.0, price_bond_floor=False,
        )

        z_c, v_c = price_convertible(
            S0=50.0, T=T, r=0.04, q=0.02,
            notional=100.0, coupon_rate=0.03, coupon_freq=2,
            recovery_frac=0.40, conversion_ratio=1.0,
            call_price=100.0, call_start=2.0,
            put_price=None, put_dates=None,
            a_times=a_times, a_vals=a_vals,
            b_times=a_times, b_vals=b_vals,
            y0=y0, intensity_power=2.0,
            N_z=100, theta_fd=0.5, n_rannacher=2,
            dt_step=1.0 / 52.0, price_bond_floor=False,
        )

        cv_nc = price_at_S0(z_nc, v_nc, 50.0)
        cv_c = price_at_S0(z_c, v_c, 50.0)
        # Callable should be <= uncallable (issuer call reduces value)
        assert cv_c <= cv_nc + 1.0  # allow small numerical tolerance

    def test_price_at_S0_interpolation(self):
        """price_at_S0 should return a reasonable value."""
        T = 2.0
        a_times, a_vals, b_vals, y0 = make_simple_params(T)
        z, v = price_convertible(
            S0=50.0, T=T, r=0.04, q=0.02,
            notional=100.0, coupon_rate=0.03, coupon_freq=2,
            recovery_frac=0.40, conversion_ratio=1.0,
            call_price=None, call_start=None,
            put_price=None, put_dates=None,
            a_times=a_times, a_vals=a_vals,
            b_times=a_times, b_vals=b_vals,
            y0=y0, intensity_power=2.0,
            N_z=100, theta_fd=0.5, n_rannacher=2,
            dt_step=1.0 / 52.0, price_bond_floor=True,
        )
        price = price_at_S0(z, v, 50.0)
        assert 0.0 < price < 200.0
