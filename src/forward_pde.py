"""
forward_pde.py
--------------
Forward Fokker-Planck PDE solver for the state-price density in log-stock space.

For the reduced-form defaultable equity model with:
  lambda(t,S) = a(t) * (S0/S)^p
  sigma(t,S)  = b(t)

The forward PDE for the state-price density p_density(T, y) is:
  dp/dT = -d/dy [H(T,y) p] + 0.5 * b(T)^2 * d^2p/dy^2 - G(T,y) * p

where:
  H(T,y) = r - q + lambda(T,e^y) - 0.5*b(T)^2
  G(T,y) = r + (1-p_exp)*lambda(T,e^y)   [p_exp = intensity exponent]

Equivalently in operator form:
  dp/dT = D p

with D assembled via finite differences.

Custom — Context7 found no library equivalent for this exact forward PDE.
Uses scipy.sparse.diags and scipy.sparse.linalg.spsolve — Context7 confirmed.
"""

from __future__ import annotations
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from typing import Tuple, Optional


def build_forward_operator(
    y: np.ndarray,
    dy: float,
    r: float,
    q: float,
    a_val: float,
    b_val: float,
    y0: float,
    intensity_power: float,
) -> sp.csr_matrix:
    """
    Assemble the forward Fokker-Planck operator D.

    dp/dT = D p

    D p = -d/dy [H p] + 0.5*b^2 * d^2p/dy^2 - G*p

    Using centered differences for both terms.

    Parameters
    ----------
    y              : log-stock grid (N,)
    dy             : grid spacing
    r              : risk-free rate
    q              : dividend yield
    a_val          : current intensity level a(t)
    b_val          : current diffusion volatility b(t)
    y0             : ln(S0)
    intensity_power: exponent p in lambda = a*(S0/S)^p

    Returns
    -------
    D : sparse CSR matrix (N x N)
    """
    N = len(y)
    p_exp = intensity_power

    # Compute lambda on grid: lambda = a*(S0/S)^p = a*exp(-p*(y-y0))
    lam = a_val * np.exp(-p_exp * (y - y0))

    # Drift coefficient H(y) = r - q + lambda - 0.5*b^2
    H = r - q + lam - 0.5 * b_val ** 2

    # Reaction coefficient G = r + lambda (adjoint of backward operator)
    # Forward PDE: dp/dT = -d/dy[H*p] + 0.5*b^2*d^2p/dy^2 - (r+lambda)*p
    G = r + lam

    half_b2 = 0.5 * b_val ** 2

    # Use CONSERVATIVE form for advection: -d/dy[H*p] ≈ -(H_{j+1}*p_{j+1} - H_{j-1}*p_{j-1})/(2*dy)
    # This preserves mass conservation: sum_j [-d/dy(H*p)]_j * dy = 0 (with zero BCs)
    #
    # Coefficients for interior nodes j=1,...,N-2:
    #   coeff of p_{j-1}: +H_{j-1}/(2*dy) + half_b2/dy^2
    #   coeff of p_j:     -2*half_b2/dy^2 - G_j
    #   coeff of p_{j+1}: -H_{j+1}/(2*dy) + half_b2/dy^2
    #
    # Sub-diagonal (j-1 -> j): uses H at node j-1
    a_sub = H[:-1] / (2 * dy) + half_b2 / dy ** 2   # coeff of p_{j-1} for row j
    # Main diagonal: diffusion + reaction only (advection contributes 0 in conservative form)
    a_dia = -2 * half_b2 / dy ** 2 - G
    # Super-diagonal (j+1 -> j): uses H at node j+1
    a_sup = -H[1:] / (2 * dy) + half_b2 / dy ** 2   # coeff of p_{j+1} for row j

    D = sp.diags(
        [a_sub, a_dia, a_sup],
        offsets=[-1, 0, 1],
        shape=(N, N),
        format="lil",
    )

    # Dirichlet BCs: density = 0 at boundaries
    D[0, :] = 0.0
    D[-1, :] = 0.0

    return D.tocsr()


def forward_step(
    p: np.ndarray,
    D: sp.csr_matrix,
    dt: float,
    theta_fd: float,
) -> np.ndarray:
    """
    Advance the forward PDE one time step.

    (I/dt - theta*D) p^{n+1} = (I/dt + (1-theta)*D) p^n

    Parameters
    ----------
    p        : current density (N,)
    D        : forward operator (N x N)
    dt       : time step
    theta_fd : implicitness (0.5 = CN, 1 = fully implicit)

    Returns
    -------
    p_new : density at next time (N,)
    """
    N = len(p)
    I = sp.eye(N, format="csr")

    A = I / dt - theta_fd * D
    rhs = (I / dt + (1.0 - theta_fd) * D).dot(p)

    # Enforce zero density at boundaries
    rhs[0] = 0.0
    rhs[-1] = 0.0

    p_new = spla.spsolve(A, rhs)
    # Clip negative densities (numerical noise)
    p_new = np.maximum(p_new, 0.0)
    return p_new


def march_forward(
    y: np.ndarray,
    dy: float,
    p_init: np.ndarray,
    t_start: float,
    t_end: float,
    r: float,
    q: float,
    a_val: float,
    b_val: float,
    y0: float,
    intensity_power: float,
    dt_step: float = 1.0 / 52.0,
    theta_fd: float = 0.5,
    n_rannacher: int = 2,
    rannacher_count_in: int = 0,
) -> Tuple[np.ndarray, int]:
    """
    March the forward PDE from t_start to t_end with constant a_val, b_val.

    Parameters
    ----------
    y                  : log-stock grid (N,)
    dy                 : grid spacing
    p_init             : initial density (N,)
    t_start            : start time
    t_end              : end time
    r                  : risk-free rate
    q                  : dividend yield
    a_val              : intensity level on this interval
    b_val              : diffusion vol on this interval
    y0                 : ln(S0)
    intensity_power    : exponent p
    dt_step            : time step size
    theta_fd           : FD theta
    n_rannacher        : total Rannacher startup steps
    rannacher_count_in : how many Rannacher steps already done

    Returns
    -------
    p_end           : density at t_end (N,)
    rannacher_count : updated Rannacher count
    """
    duration = t_end - t_start
    if duration <= 0:
        return p_init.copy(), rannacher_count_in

    N_steps = max(int(np.round(duration / dt_step)), 1)
    dt = duration / N_steps

    D = build_forward_operator(y, dy, r, q, a_val, b_val, y0, intensity_power)

    p = p_init.copy()
    rannacher_count = rannacher_count_in

    for _ in range(N_steps):
        th = 1.0 if rannacher_count < n_rannacher else theta_fd
        rannacher_count += 1
        p = forward_step(p, D, dt, th)

    return p, rannacher_count


def init_density_delta(
    y: np.ndarray,
    dy: float,
    y0: float,
) -> np.ndarray:
    """
    Initialise the state-price density as a discrete Dirac delta at y0.

    The density integrates to 1: sum(p) * dy = 1.

    Parameters
    ----------
    y  : log-stock grid (N,)
    dy : grid spacing
    y0 : log of initial stock price

    Returns
    -------
    p0 : initial density (N,)
    """
    p0 = np.zeros(len(y))
    idx = np.argmin(np.abs(y - y0))
    p0[idx] = 1.0 / dy
    return p0


def density_to_bond_price(
    p: np.ndarray,
    dy: float,
) -> float:
    """
    Compute risky zero-coupon bond price from density: B = integral p(y) dy.

    Parameters
    ----------
    p  : state-price density (N,)
    dy : grid spacing

    Returns
    -------
    float : bond price
    """
    return float(np.sum(p) * dy)


def density_to_call_price(
    p: np.ndarray,
    y: np.ndarray,
    dy: float,
    K: float,
) -> float:
    """
    Compute call price from density: C = integral_{ln K}^{inf} p(y)*(exp(y)-K) dy.

    Parameters
    ----------
    p  : state-price density (N,)
    y  : log-stock grid (N,)
    dy : grid spacing
    K  : strike price

    Returns
    -------
    float : call price
    """
    mask = y >= np.log(K)
    integrand = p[mask] * (np.exp(y[mask]) - K)
    return float(np.sum(integrand) * dy)
