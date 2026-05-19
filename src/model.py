"""
model.py
--------
Reduced-form defaultable equity model specification.

Under the risk-neutral measure the stock follows:
  dS/S = (r - q + lambda) dt + sigma dW - dN
where N is a Cox process with intensity lambda(t,S) and the stock jumps to zero
at default.

Default intensity: lambda(t, S) = a(t) * (S0/S)^p
Diffusion volatility: sigma(t, S) = b(t)

For constant-parameter experiments: a(t) = c, b(t) = sigma_const.

Custom — Context7 found no library equivalent for this exact reduced-form
defaultable equity model.
"""

from __future__ import annotations
import numpy as np
from typing import Union, Callable


def default_intensity(
    S: Union[float, np.ndarray],
    c: float,
    S0: float,
    p: float,
) -> Union[float, np.ndarray]:
    """
    Compute the state-dependent default intensity lambda(S) = c * (S0/S)^p.

    Parameters
    ----------
    S  : stock price (scalar or array, must be > 0)
    c  : intensity level (annualised, e.g. 0.05 for 5%)
    S0 : reference stock price (e.g. 50)
    p  : elasticity exponent (>= 0)

    Returns
    -------
    lambda value(s) with same shape as S
    """
    S = np.asarray(S, dtype=float)
    if np.any(S <= 0):
        raise ValueError("Stock price S must be strictly positive.")
    return c * (S0 / S) ** p


def default_intensity_log(
    z: Union[float, np.ndarray],
    c: float,
    z0: float,
    p: float,
) -> Union[float, np.ndarray]:
    """
    Compute default intensity in log-stock space: lambda(z) = c * exp(-p*(z-z0)).

    Parameters
    ----------
    z  : log-stock price ln(S)
    c  : intensity level
    z0 : log of reference stock price ln(S0)
    p  : elasticity exponent

    Returns
    -------
    lambda value(s)
    """
    z = np.asarray(z, dtype=float)
    return c * np.exp(-p * (z - z0))


def make_intensity_fn(
    c: float,
    S0: float,
    p: float,
) -> Callable[[np.ndarray], np.ndarray]:
    """
    Factory: return a vectorised intensity function lambda(S).

    Parameters
    ----------
    c  : intensity level
    S0 : reference stock price
    p  : elasticity exponent

    Returns
    -------
    Callable that maps S-array -> lambda-array
    """
    def _lam(S: np.ndarray) -> np.ndarray:
        return default_intensity(S, c, S0, p)
    return _lam


def make_intensity_log_fn(
    c: float,
    z0: float,
    p: float,
) -> Callable[[np.ndarray], np.ndarray]:
    """
    Factory: return a vectorised intensity function lambda(z) in log-space.

    Parameters
    ----------
    c  : intensity level
    z0 : ln(S0)
    p  : elasticity exponent

    Returns
    -------
    Callable that maps z-array -> lambda-array
    """
    def _lam(z: np.ndarray) -> np.ndarray:
        return default_intensity_log(z, c, z0, p)
    return _lam


def discount_factor(r: float, T: float) -> float:
    """
    Continuously compounded risk-free discount factor exp(-r*T).

    Parameters
    ----------
    r : risk-free rate
    T : time to maturity

    Returns
    -------
    float
    """
    return np.exp(-r * T)


def forward_price(S0: float, r: float, q: float, T: float) -> float:
    """
    ATM-forward strike K(T) = S0 * exp((r-q)*T).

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
