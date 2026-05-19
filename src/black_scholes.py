"""
black_scholes.py
----------------
Black-Scholes pricing and implied-volatility inversion utilities.

Uses scipy.stats.norm for the normal CDF — Context7 confirmed.
Implied-vol inversion uses scipy.optimize.brentq — Context7 confirmed.

Custom — Context7 found no library equivalent for the exact implied-vol
inversion with default-free discounting convention used in this paper.
"""

from __future__ import annotations
import numpy as np
from scipy.stats import norm
from scipy.optimize import brentq
from typing import Union


def bs_call_price(
    S: float,
    K: float,
    r: float,
    q: float,
    T: float,
    sigma: float,
) -> float:
    """
    Black-Scholes European call price with continuous dividend yield.

    C = S*exp(-q*T)*N(d+) - K*exp(-r*T)*N(d-)

    Parameters
    ----------
    S     : spot price
    K     : strike
    r     : risk-free rate
    q     : dividend yield
    T     : time to maturity (years)
    sigma : volatility

    Returns
    -------
    float : call price
    """
    if T <= 0:
        return max(S * np.exp(-q * T) - K * np.exp(-r * T), 0.0)
    if sigma <= 0:
        return max(S * np.exp(-q * T) - K * np.exp(-r * T), 0.0)
    d_plus = (np.log(S / K) + (r - q + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    d_minus = d_plus - sigma * np.sqrt(T)
    return S * np.exp(-q * T) * norm.cdf(d_plus) - K * np.exp(-r * T) * norm.cdf(d_minus)


def bs_put_price(
    S: float,
    K: float,
    r: float,
    q: float,
    T: float,
    sigma: float,
) -> float:
    """
    Black-Scholes European put price via put-call parity.

    Parameters
    ----------
    S     : spot price
    K     : strike
    r     : risk-free rate
    q     : dividend yield
    T     : time to maturity
    sigma : volatility

    Returns
    -------
    float : put price
    """
    call = bs_call_price(S, K, r, q, T, sigma)
    return call - S * np.exp(-q * T) + K * np.exp(-r * T)


def implied_vol_call(
    price: float,
    S: float,
    K: float,
    r: float,
    q: float,
    T: float,
    tol: float = 1e-8,
    max_iter: int = 200,
) -> float:
    """
    Invert Black-Scholes call price to implied volatility using Brent's method.

    Parameters
    ----------
    price    : observed call price
    S        : spot price
    K        : strike
    r        : risk-free rate
    q        : dividend yield
    T        : time to maturity
    tol      : convergence tolerance
    max_iter : maximum iterations

    Returns
    -------
    float : implied volatility (annualised), or NaN if inversion fails
    """
    if T <= 0:
        return np.nan
    intrinsic = max(S * np.exp(-q * T) - K * np.exp(-r * T), 0.0)
    if price < intrinsic - tol:
        return np.nan

    def objective(sigma: float) -> float:
        return bs_call_price(S, K, r, q, T, sigma) - price

    try:
        # Bracket: sigma in [1e-6, 10.0]
        lo, hi = 1e-6, 10.0
        f_lo = objective(lo)
        f_hi = objective(hi)
        if f_lo * f_hi > 0:
            return np.nan
        iv = brentq(objective, lo, hi, xtol=tol, maxiter=max_iter)
        return iv
    except (ValueError, RuntimeError):
        return np.nan


def atm_forward_strike(
    S0: float,
    r: float,
    q: float,
    T: float,
) -> float:
    """
    ATM-forward strike K = S0 * exp((r-q)*T).

    Parameters
    ----------
    S0 : initial stock price
    r  : risk-free rate
    q  : dividend yield
    T  : maturity

    Returns
    -------
    float
    """
    return S0 * np.exp((r - q) * T)


def atm_call_price_from_vol(
    S0: float,
    r: float,
    q: float,
    T: float,
    sigma_imp: float,
) -> float:
    """
    ATM-forward call price from implied volatility.

    Parameters
    ----------
    S0       : initial stock price
    r        : risk-free rate
    q        : dividend yield
    T        : maturity
    sigma_imp: implied volatility

    Returns
    -------
    float : call price
    """
    K = atm_forward_strike(S0, r, q, T)
    return bs_call_price(S0, K, r, q, T, sigma_imp)
