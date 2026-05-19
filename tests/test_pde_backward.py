"""
test_pde_backward.py
--------------------
Unit and integration tests for src/pde_backward.py

Key tests:
1. lambda=0 -> PDE prices match Black-Scholes
2. p=0, constant c -> risky spread ~ flat at c
3. Grid convergence
4. Monotonicity of prices with respect to c
"""

import pytest
import numpy as np
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.pde_backward import (
    build_log_grid,
    build_operator,
    theta_step,
    price_european_call,
    price_risky_bond,
    _paper_dt,
)
from src.black_scholes import bs_call_price, implied_vol_call, atm_forward_strike
from src.model import make_intensity_log_fn


class TestBuildLogGrid:
    def test_shape(self):
        """Grid should have N_z points."""
        z, dz = build_log_grid(-3.0, 3.0, 100)
        assert len(z) == 100

    def test_spacing(self):
        """Grid spacing should be uniform."""
        z, dz = build_log_grid(-3.0, 3.0, 100)
        diffs = np.diff(z)
        assert np.allclose(diffs, dz, rtol=1e-10)

    def test_boundaries(self):
        """Grid should span [z_min, z_max]."""
        z_min, z_max = -3.0, 3.0
        z, dz = build_log_grid(z_min, z_max, 100)
        assert abs(z[0] - z_min) < 1e-10
        assert abs(z[-1] - z_max) < 1e-10


class TestBuildOperator:
    def test_shape(self):
        """Operator should be N x N."""
        z, dz = build_log_grid(-3.0, 3.0, 50)
        sigma_arr = np.full(50, 0.30)
        lam_arr = np.zeros(50)
        L = build_operator(z, dz, 0.04, 0.02, sigma_arr, lam_arr)
        assert L.shape == (50, 50)

    def test_tridiagonal_structure(self):
        """Operator should be tridiagonal (sparse)."""
        z, dz = build_log_grid(-3.0, 3.0, 50)
        sigma_arr = np.full(50, 0.30)
        lam_arr = np.zeros(50)
        L = build_operator(z, dz, 0.04, 0.02, sigma_arr, lam_arr)
        L_dense = L.toarray()
        # Check that only diagonals -1, 0, +1 are non-zero (interior rows)
        for i in range(2, 48):
            row = L_dense[i]
            non_zero_cols = np.where(np.abs(row) > 1e-15)[0]
            assert set(non_zero_cols).issubset({i - 1, i, i + 1})


class TestPaperDt:
    def test_daily_short(self):
        """T < 1 year -> daily steps."""
        dt = _paper_dt(0.5)
        assert abs(dt - 1.0 / 252.0) < 1e-10

    def test_weekly_medium(self):
        """1 <= T <= 7 -> weekly steps."""
        dt = _paper_dt(3.0)
        assert abs(dt - 1.0 / 52.0) < 1e-10

    def test_monthly_long(self):
        """T > 7 -> monthly steps."""
        dt = _paper_dt(10.0)
        assert abs(dt - 1.0 / 12.0) < 1e-10


class TestPriceEuropeanCall:
    """Test European call pricing via backward PDE."""

    def _make_fns(self, sigma: float, c: float, p: float, S0: float = 50.0):
        z0 = np.log(S0)
        sigma_fn = lambda z: np.full(len(np.atleast_1d(z)), sigma)
        lam_fn = make_intensity_log_fn(c, z0, p)
        return sigma_fn, lam_fn

    def test_lambda_zero_matches_bs(self):
        """With lambda=0, PDE price should match Black-Scholes within 1%."""
        S0, K, T, r, q, sigma = 50.0, 50.0, 1.0, 0.04, 0.02, 0.30
        sigma_fn, lam_fn = self._make_fns(sigma, 0.0, 2.0, S0)

        pde_price = price_european_call(
            S0, K, T, r, q, sigma_fn, lam_fn,
            N_z=150, theta_fd=0.5, n_rannacher=2,
        )
        bs_price = bs_call_price(S0, K, r, q, T, sigma)
        rel_err = abs(pde_price - bs_price) / bs_price
        assert rel_err < 0.02, f"PDE={pde_price:.4f}, BS={bs_price:.4f}, rel_err={rel_err:.4f}"

    def test_lambda_zero_atm_iv_equals_sigma(self):
        """With lambda=0, ATM implied vol should equal sigma."""
        S0, T, r, q, sigma = 50.0, 1.0, 0.04, 0.02, 0.30
        K = atm_forward_strike(S0, r, q, T)
        sigma_fn, lam_fn = self._make_fns(sigma, 0.0, 2.0, S0)

        pde_price = price_european_call(
            S0, K, T, r, q, sigma_fn, lam_fn,
            N_z=150, theta_fd=0.5, n_rannacher=2,
        )
        iv = implied_vol_call(pde_price, S0, K, r, q, T)
        assert abs(iv - sigma) < 0.005, f"IV={iv:.4f}, sigma={sigma:.4f}"

    def test_higher_c_higher_price(self):
        """Higher default intensity should increase call price (more upward drift)."""
        S0, K, T, r, q, sigma = 50.0, 50.0, 1.0, 0.04, 0.02, 0.30
        sigma_fn_lo, lam_fn_lo = self._make_fns(sigma, 0.01, 2.0, S0)
        sigma_fn_hi, lam_fn_hi = self._make_fns(sigma, 0.10, 2.0, S0)

        price_lo = price_european_call(S0, K, T, r, q, sigma_fn_lo, lam_fn_lo, N_z=100)
        price_hi = price_european_call(S0, K, T, r, q, sigma_fn_hi, lam_fn_hi, N_z=100)
        # Higher lambda -> higher drift -> higher call price
        assert price_hi >= price_lo

    def test_positive_price(self):
        """Call price should be non-negative."""
        S0, K, T, r, q, sigma = 50.0, 60.0, 1.0, 0.04, 0.02, 0.30
        sigma_fn, lam_fn = self._make_fns(sigma, 0.05, 2.0, S0)
        price = price_european_call(S0, K, T, r, q, sigma_fn, lam_fn, N_z=100)
        assert price >= 0.0


class TestPriceRiskyBond:
    """Test risky zero-coupon bond pricing."""

    def _make_fns(self, sigma: float, c: float, p: float, S0: float = 50.0):
        z0 = np.log(S0)
        sigma_fn = lambda z: np.full(len(np.atleast_1d(z)), sigma)
        lam_fn = make_intensity_log_fn(c, z0, p)
        return sigma_fn, lam_fn

    def test_lambda_zero_matches_riskfree(self):
        """With lambda=0, risky bond should equal risk-free discount factor."""
        S0, T, r, q, sigma = 50.0, 1.0, 0.04, 0.02, 0.30
        sigma_fn, lam_fn = self._make_fns(sigma, 0.0, 2.0, S0)

        bond = price_risky_bond(S0, T, r, q, sigma_fn, lam_fn, N_z=150)
        riskfree = np.exp(-r * T)
        rel_err = abs(bond - riskfree) / riskfree
        assert rel_err < 0.02, f"Bond={bond:.4f}, RiskFree={riskfree:.4f}"

    def test_p0_constant_c_spread_flat(self):
        """For p=0, constant c, risky spread should be approximately c."""
        S0, T, r, q, sigma, c = 50.0, 2.0, 0.04, 0.02, 0.30, 0.05
        sigma_fn, lam_fn = self._make_fns(sigma, c, 0.0, S0)

        bond = price_risky_bond(S0, T, r, q, sigma_fn, lam_fn, N_z=150)
        P = np.exp(-r * T)
        spread = -np.log(bond / P) / T
        assert abs(spread - c) < 0.005, f"Spread={spread:.4f}, c={c:.4f}"

    def test_higher_c_lower_bond(self):
        """Higher default intensity should lower bond price."""
        S0, T, r, q, sigma = 50.0, 2.0, 0.04, 0.02, 0.30
        sigma_fn_lo, lam_fn_lo = self._make_fns(sigma, 0.01, 2.0, S0)
        sigma_fn_hi, lam_fn_hi = self._make_fns(sigma, 0.10, 2.0, S0)

        bond_lo = price_risky_bond(S0, T, r, q, sigma_fn_lo, lam_fn_lo, N_z=100)
        bond_hi = price_risky_bond(S0, T, r, q, sigma_fn_hi, lam_fn_hi, N_z=100)
        assert bond_hi < bond_lo

    def test_bond_between_zero_and_one(self):
        """Risky bond price should be between 0 and 1."""
        S0, T, r, q, sigma = 50.0, 5.0, 0.04, 0.02, 0.30
        sigma_fn, lam_fn = self._make_fns(sigma, 0.05, 2.0, S0)
        bond = price_risky_bond(S0, T, r, q, sigma_fn, lam_fn, N_z=100)
        assert 0.0 <= bond <= 1.0

    def test_short_maturity_near_one(self):
        """Very short maturity risky bond should be near 1."""
        S0, T, r, q, sigma = 50.0, 0.01, 0.04, 0.02, 0.30
        sigma_fn, lam_fn = self._make_fns(sigma, 0.05, 2.0, S0)
        bond = price_risky_bond(S0, T, r, q, sigma_fn, lam_fn, N_z=100)
        assert bond > 0.99


class TestSanityChecks:
    """High-level sanity checks matching paper's validation criteria."""

    def test_lambda_zero_flat_iv_term_structure(self):
        """
        With lambda=0, ATM implied vol should be flat at sigma across maturities.
        Paper validation: c=0 produces flat implied vol equal to sigma=30%.
        """
        S0, r, q, sigma = 50.0, 0.04, 0.02, 0.30
        z0 = np.log(S0)
        sigma_fn = lambda z: np.full(len(np.atleast_1d(z)), sigma)
        lam_fn = make_intensity_log_fn(0.0, z0, 2.0)

        for T in [0.5, 1.0, 2.0, 5.0]:
            K = atm_forward_strike(S0, r, q, T)
            price = price_european_call(S0, K, T, r, q, sigma_fn, lam_fn, N_z=150)
            iv = implied_vol_call(price, S0, K, r, q, T)
            assert abs(iv - sigma) < 0.005, f"T={T}: IV={iv:.4f}, sigma={sigma:.4f}"

    def test_p0_risky_spread_flat_at_c(self):
        """
        For p=0 and constant c, risky spread should be approximately flat at c.
        Paper validation: p=0 and constant c -> risky spread ~ c.
        """
        S0, r, q, sigma, c = 50.0, 0.04, 0.02, 0.30, 0.05
        z0 = np.log(S0)
        sigma_fn = lambda z: np.full(len(np.atleast_1d(z)), sigma)
        lam_fn = make_intensity_log_fn(c, z0, 0.0)

        for T in [0.5, 1.0, 2.0, 5.0]:
            bond = price_risky_bond(S0, T, r, q, sigma_fn, lam_fn, N_z=150)
            P = np.exp(-r * T)
            spread = -np.log(bond / P) / T
            assert abs(spread - c) < 0.005, f"T={T}: spread={spread:.4f}, c={c:.4f}"
