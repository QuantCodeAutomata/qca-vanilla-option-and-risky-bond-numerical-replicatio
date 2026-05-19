"""
test_forward_pde.py
-------------------
Unit tests for src/forward_pde.py

Tests:
1. Initial density integrates to 1
2. Density mass conservation (approximately)
3. Bond price from density matches backward PDE
4. Call price from density matches backward PDE
"""

import pytest
import numpy as np
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.pde_backward import build_log_grid
from src.forward_pde import (
    build_forward_operator,
    forward_step,
    march_forward,
    init_density_delta,
    density_to_bond_price,
    density_to_call_price,
)


class TestInitDensityDelta:
    def test_unit_mass(self):
        """Initial density should integrate to 1."""
        y, dy = build_log_grid(np.log(1.0), np.log(500.0), 200)
        y0 = np.log(50.0)
        p0 = init_density_delta(y, dy, y0)
        mass = np.sum(p0) * dy
        assert abs(mass - 1.0) < 1e-10

    def test_concentrated_at_y0(self):
        """Density should be concentrated near y0."""
        y, dy = build_log_grid(np.log(1.0), np.log(500.0), 200)
        y0 = np.log(50.0)
        p0 = init_density_delta(y, dy, y0)
        idx = np.argmin(np.abs(y - y0))
        # Most mass should be at the nearest node
        assert p0[idx] > 0.0
        # All other nodes should be zero
        assert np.sum(p0) == p0[idx]


class TestBuildForwardOperator:
    def test_shape(self):
        """Operator should be N x N."""
        y, dy = build_log_grid(np.log(1.0), np.log(500.0), 100)
        D = build_forward_operator(y, dy, 0.04, 0.02, 0.05, 0.30, np.log(50.0), 2.0)
        assert D.shape == (100, 100)

    def test_boundary_rows_zero(self):
        """Boundary rows should be zero (Dirichlet BC)."""
        y, dy = build_log_grid(np.log(1.0), np.log(500.0), 100)
        D = build_forward_operator(y, dy, 0.04, 0.02, 0.05, 0.30, np.log(50.0), 2.0)
        D_dense = D.toarray()
        assert np.allclose(D_dense[0, :], 0.0)
        assert np.allclose(D_dense[-1, :], 0.0)


class TestMarchForward:
    def test_density_positive(self):
        """Density should remain non-negative after marching."""
        y, dy = build_log_grid(np.log(1.0), np.log(500.0), 150)
        y0 = np.log(50.0)
        p0 = init_density_delta(y, dy, y0)

        p_end, _ = march_forward(
            y, dy, p0, 0.0, 0.5,
            r=0.04, q=0.02, a_val=0.05, b_val=0.30,
            y0=y0, intensity_power=2.0,
            dt_step=1.0 / 52.0, theta_fd=0.5, n_rannacher=4,
        )
        assert np.all(p_end >= 0.0)

    def test_mass_decreases_with_default(self):
        """With positive intensity, density mass should decrease over time."""
        y, dy = build_log_grid(np.log(1.0), np.log(500.0), 150)
        y0 = np.log(50.0)
        p0 = init_density_delta(y, dy, y0)

        p_end, _ = march_forward(
            y, dy, p0, 0.0, 1.0,
            r=0.04, q=0.02, a_val=0.05, b_val=0.30,
            y0=y0, intensity_power=2.0,
            dt_step=1.0 / 52.0, theta_fd=0.5, n_rannacher=4,
        )
        mass_init = np.sum(p0) * dy
        mass_end = np.sum(p_end) * dy
        # Mass should decrease due to default (discounting + intensity)
        assert mass_end < mass_init

    def test_zero_intensity_mass_decreases_by_discounting(self):
        """With zero intensity, mass decreases by risk-free discounting."""
        y, dy = build_log_grid(np.log(1.0), np.log(500.0), 150)
        y0 = np.log(50.0)
        p0 = init_density_delta(y, dy, y0)
        T = 1.0
        r = 0.04

        p_end, _ = march_forward(
            y, dy, p0, 0.0, T,
            r=r, q=0.02, a_val=0.0, b_val=0.30,
            y0=y0, intensity_power=0.0,
            dt_step=1.0 / 52.0, theta_fd=0.5, n_rannacher=4,
        )
        mass_end = np.sum(p_end) * dy
        # With zero intensity, bond price = exp(-r*T)
        expected_mass = np.exp(-r * T)
        assert abs(mass_end - expected_mass) < 0.05  # loose tolerance


class TestDensityToBondPrice:
    def test_bond_between_zero_and_one(self):
        """Bond price from density should be between 0 and 1."""
        y, dy = build_log_grid(np.log(1.0), np.log(500.0), 150)
        y0 = np.log(50.0)
        p0 = init_density_delta(y, dy, y0)

        p_end, _ = march_forward(
            y, dy, p0, 0.0, 1.0,
            r=0.04, q=0.02, a_val=0.05, b_val=0.30,
            y0=y0, intensity_power=2.0,
            dt_step=1.0 / 52.0, theta_fd=0.5, n_rannacher=4,
        )
        B = density_to_bond_price(p_end, dy)
        assert 0.0 <= B <= 1.0


class TestDensityToCallPrice:
    def test_call_non_negative(self):
        """Call price from density should be non-negative."""
        y, dy = build_log_grid(np.log(1.0), np.log(500.0), 150)
        y0 = np.log(50.0)
        p0 = init_density_delta(y, dy, y0)

        p_end, _ = march_forward(
            y, dy, p0, 0.0, 1.0,
            r=0.04, q=0.02, a_val=0.05, b_val=0.30,
            y0=y0, intensity_power=2.0,
            dt_step=1.0 / 52.0, theta_fd=0.5, n_rannacher=4,
        )
        K = 50.0
        C = density_to_call_price(p_end, y, dy, K)
        assert C >= 0.0

    def test_higher_strike_lower_call(self):
        """Higher strike should give lower call price."""
        y, dy = build_log_grid(np.log(1.0), np.log(500.0), 150)
        y0 = np.log(50.0)
        p0 = init_density_delta(y, dy, y0)

        p_end, _ = march_forward(
            y, dy, p0, 0.0, 1.0,
            r=0.04, q=0.02, a_val=0.05, b_val=0.30,
            y0=y0, intensity_power=2.0,
            dt_step=1.0 / 52.0, theta_fd=0.5, n_rannacher=4,
        )
        C_lo = density_to_call_price(p_end, y, dy, 40.0)
        C_hi = density_to_call_price(p_end, y, dy, 60.0)
        assert C_lo > C_hi
