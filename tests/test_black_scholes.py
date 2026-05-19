"""
test_black_scholes.py
---------------------
Unit tests for src/black_scholes.py
"""

import pytest
import numpy as np
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.black_scholes import (
    bs_call_price,
    bs_put_price,
    implied_vol_call,
    atm_forward_strike,
    atm_call_price_from_vol,
)


class TestBSCallPrice:
    def test_intrinsic_deep_itm(self):
        """Deep ITM call should be close to intrinsic value."""
        price = bs_call_price(100.0, 50.0, 0.04, 0.0, 1.0, 0.20)
        intrinsic = 100.0 * np.exp(-0.0) - 50.0 * np.exp(-0.04)
        assert price > intrinsic * 0.99

    def test_zero_for_deep_otm(self):
        """Deep OTM call should be near zero."""
        price = bs_call_price(50.0, 500.0, 0.04, 0.0, 1.0, 0.20)
        assert price < 0.01

    def test_put_call_parity(self):
        """Put-call parity: C - P = S*exp(-q*T) - K*exp(-r*T)."""
        S, K, r, q, T, sigma = 50.0, 55.0, 0.04, 0.02, 1.0, 0.30
        call = bs_call_price(S, K, r, q, T, sigma)
        put = bs_put_price(S, K, r, q, T, sigma)
        parity = S * np.exp(-q * T) - K * np.exp(-r * T)
        assert abs(call - put - parity) < 1e-8

    def test_zero_vol_returns_intrinsic(self):
        """Zero vol should return discounted intrinsic."""
        S, K, r, q, T = 60.0, 50.0, 0.04, 0.02, 1.0
        price = bs_call_price(S, K, r, q, T, 0.0)
        intrinsic = max(S * np.exp(-q * T) - K * np.exp(-r * T), 0.0)
        assert abs(price - intrinsic) < 1e-8

    def test_positive_price(self):
        """Call price should always be non-negative."""
        for sigma in [0.10, 0.30, 0.50]:
            price = bs_call_price(50.0, 50.0, 0.04, 0.02, 1.0, sigma)
            assert price >= 0.0

    def test_known_value(self):
        """Test against a known Black-Scholes value."""
        # ATM call: S=K=100, r=0.05, q=0, T=1, sigma=0.20
        # d+ = (0 + 0.05 + 0.02)*1 / 0.20 = 0.35
        # d- = 0.35 - 0.20 = 0.15
        from scipy.stats import norm
        S, K, r, q, T, sigma = 100.0, 100.0, 0.05, 0.0, 1.0, 0.20
        d_plus = (np.log(S / K) + (r - q + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
        d_minus = d_plus - sigma * np.sqrt(T)
        expected = S * np.exp(-q * T) * norm.cdf(d_plus) - K * np.exp(-r * T) * norm.cdf(d_minus)
        computed = bs_call_price(S, K, r, q, T, sigma)
        assert abs(computed - expected) < 1e-8


class TestImpliedVolCall:
    def test_roundtrip(self):
        """Price -> implied vol -> price should be consistent."""
        S, K, r, q, T, sigma = 50.0, 50.0, 0.04, 0.02, 1.0, 0.30
        price = bs_call_price(S, K, r, q, T, sigma)
        iv = implied_vol_call(price, S, K, r, q, T)
        assert abs(iv - sigma) < 1e-5

    def test_roundtrip_otm(self):
        """OTM option roundtrip."""
        S, K, r, q, T, sigma = 50.0, 60.0, 0.04, 0.02, 1.0, 0.25
        price = bs_call_price(S, K, r, q, T, sigma)
        iv = implied_vol_call(price, S, K, r, q, T)
        assert abs(iv - sigma) < 1e-4

    def test_roundtrip_itm(self):
        """ITM option roundtrip."""
        S, K, r, q, T, sigma = 60.0, 50.0, 0.04, 0.02, 1.0, 0.35
        price = bs_call_price(S, K, r, q, T, sigma)
        iv = implied_vol_call(price, S, K, r, q, T)
        assert abs(iv - sigma) < 1e-4

    def test_below_intrinsic_returns_nan(self):
        """Price below intrinsic should return NaN."""
        S, K, r, q, T = 60.0, 50.0, 0.04, 0.0, 1.0
        intrinsic = max(S * np.exp(-q * T) - K * np.exp(-r * T), 0.0)
        iv = implied_vol_call(intrinsic * 0.5, S, K, r, q, T)
        assert np.isnan(iv)

    def test_zero_maturity_returns_nan(self):
        """Zero maturity should return NaN."""
        iv = implied_vol_call(5.0, 50.0, 50.0, 0.04, 0.02, 0.0)
        assert np.isnan(iv)


class TestATMForwardStrike:
    def test_formula(self):
        """Verify K = S0*exp((r-q)*T)."""
        S0, r, q, T = 50.0, 0.04, 0.02, 2.0
        K = atm_forward_strike(S0, r, q, T)
        expected = S0 * np.exp((r - q) * T)
        assert abs(K - expected) < 1e-10

    def test_zero_maturity(self):
        """ATM forward at T=0 should equal S0."""
        K = atm_forward_strike(50.0, 0.04, 0.02, 0.0)
        assert abs(K - 50.0) < 1e-10


class TestATMCallPriceFromVol:
    def test_positive_price(self):
        """ATM call price should be positive."""
        price = atm_call_price_from_vol(50.0, 0.04, 0.02, 1.0, 0.30)
        assert price > 0.0

    def test_higher_vol_higher_price(self):
        """Higher vol should give higher ATM call price."""
        p1 = atm_call_price_from_vol(50.0, 0.04, 0.02, 1.0, 0.20)
        p2 = atm_call_price_from_vol(50.0, 0.04, 0.02, 1.0, 0.40)
        assert p2 > p1
