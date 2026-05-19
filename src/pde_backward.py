"""
pde_backward.py
---------------
Backward finite-difference PDE solver for the reduced-form defaultable equity
model in log-stock space.

PDE (in log-stock z = ln S):
  v_t + L v = -lambda * R_V

where the spatial operator is:
  L v = mu_eff * v_z + 0.5*sigma^2 * v_zz - (r + lambda) * v

with mu_eff = r - q + lambda - 0.5*sigma^2.

Time marching is backward from maturity T to 0 using a theta scheme
(Crank-Nicolson theta=0.5 with optional Rannacher startup).

Custom — Context7 found no library equivalent for this exact PDE.
Uses scipy.sparse.diags and scipy.sparse.linalg.spsolve — Context7 confirmed.
"""

from __future__ import annotations
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from typing import Callable, Optional, Tuple


def build_log_grid(
    z_min: float,
    z_max: float,
    N_z: int,
) -> Tuple[np.ndarray, float]:
    """
    Build a uniform log-stock grid.

    Parameters
    ----------
    z_min : lower log-stock boundary
    z_max : upper log-stock boundary
    N_z   : number of interior + boundary points

    Returns
    -------
    z  : array of shape (N_z,)
    dz : grid spacing
    """
    z = np.linspace(z_min, z_max, N_z)
    dz = z[1] - z[0]
    return z, dz


def build_operator(
    z: np.ndarray,
    dz: float,
    r: float,
    q: float,
    sigma_arr: np.ndarray,
    lam_arr: np.ndarray,
) -> sp.csr_matrix:
    """
    Assemble the spatial operator matrix L for the backward PDE.

    L v = mu_eff * v_z + 0.5*sigma^2 * v_zz - (r + lambda) * v

    Uses centered differences for first and second derivatives.
    Dirichlet boundary conditions are enforced by zeroing the first and last rows.

    Parameters
    ----------
    z        : log-stock grid (N,)
    dz       : grid spacing
    r        : risk-free rate
    q        : dividend yield
    sigma_arr: diffusion volatility on grid (N,)
    lam_arr  : default intensity on grid (N,)

    Returns
    -------
    L : sparse CSR matrix (N x N)
    """
    N = len(z)
    mu_eff = r - q + lam_arr - 0.5 * sigma_arr ** 2  # (N,)
    half_sig2 = 0.5 * sigma_arr ** 2                  # (N,)
    reaction = -(r + lam_arr)                          # (N,)

    # Coefficients for interior nodes
    # v_z  ~ (v_{j+1} - v_{j-1}) / (2*dz)
    # v_zz ~ (v_{j+1} - 2*v_j + v_{j-1}) / dz^2
    a_sub = -mu_eff / (2 * dz) + half_sig2 / dz ** 2   # coeff of v_{j-1}
    a_dia = reaction - 2 * half_sig2 / dz ** 2          # coeff of v_j
    a_sup = mu_eff / (2 * dz) + half_sig2 / dz ** 2     # coeff of v_{j+1}

    # Build tridiagonal
    diag_main = a_dia.copy()
    diag_sub = a_sub[1:].copy()
    diag_sup = a_sup[:-1].copy()

    L = sp.diags(
        [diag_sub, diag_main, diag_sup],
        offsets=[-1, 0, 1],
        shape=(N, N),
        format="lil",
    )

    # Dirichlet BCs: zero out first and last rows
    L[0, :] = 0.0
    L[0, 0] = 1.0
    L[-1, :] = 0.0
    L[-1, -1] = 1.0

    return L.tocsr()


def theta_step(
    v: np.ndarray,
    L: sp.csr_matrix,
    rhs_source: np.ndarray,
    dt: float,
    theta: float,
    bc_lo: float,
    bc_hi: float,
) -> np.ndarray:
    """
    Advance one time step backward using the theta scheme.

    (I/dt - theta*L) v^{n-1} = (I/dt + (1-theta)*L) v^n + source

    Parameters
    ----------
    v          : current solution vector (N,)
    L          : spatial operator matrix (N x N)
    rhs_source : source term -lambda*R_V on grid (N,)
    dt         : time step size
    theta      : implicitness parameter (0.5 = Crank-Nicolson, 1 = fully implicit)
    bc_lo      : Dirichlet BC at lower boundary
    bc_hi      : Dirichlet BC at upper boundary

    Returns
    -------
    v_new : solution at previous time (N,)
    """
    N = len(v)
    I = sp.eye(N, format="csr")

    A = I / dt - theta * L
    rhs = (I / dt + (1.0 - theta) * L).dot(v) + rhs_source

    # Enforce Dirichlet BCs
    rhs[0] = bc_lo
    rhs[-1] = bc_hi

    v_new = spla.spsolve(A, rhs)
    return v_new


def price_european_call(
    S0: float,
    K: float,
    T: float,
    r: float,
    q: float,
    sigma_fn: Callable[[np.ndarray], np.ndarray],
    lam_fn: Callable[[np.ndarray], np.ndarray],
    N_z: int = 150,
    z_min: Optional[float] = None,
    z_max: Optional[float] = None,
    theta_fd: float = 0.5,
    n_rannacher: int = 2,
    dt_target: Optional[float] = None,
) -> float:
    """
    Price a European call option using the backward PDE in log-stock space.

    Parameters
    ----------
    S0         : initial stock price
    K          : strike price
    T          : maturity (years)
    r          : risk-free rate
    q          : dividend yield
    sigma_fn   : callable z -> sigma(z) on log-stock grid
    lam_fn     : callable z -> lambda(z) on log-stock grid
    N_z        : number of spatial grid points
    z_min      : lower log-stock boundary (default: ln(S0) - 5*sigma*sqrt(T))
    z_max      : upper log-stock boundary (default: ln(S0) + 5*sigma*sqrt(T))
    theta_fd   : finite-difference theta (0.5 = CN, 1 = fully implicit)
    n_rannacher: number of fully-implicit startup steps
    dt_target  : target time step (if None, use paper's schedule)

    Returns
    -------
    float : call price at S0
    """
    z0 = np.log(S0)
    sigma_ref = float(np.mean(sigma_fn(np.array([z0]))))

    if z_min is None:
        z_min = z0 - 6.0 * sigma_ref * np.sqrt(max(T, 0.1)) - 3.0
    if z_max is None:
        z_max = z0 + 6.0 * sigma_ref * np.sqrt(max(T, 0.1)) + 3.0

    z, dz = build_log_grid(z_min, z_max, N_z)

    # Time grid
    if dt_target is None:
        dt_target = _paper_dt(T)
    N_t = max(int(np.ceil(T / dt_target)), 4)
    dt = T / N_t
    times = np.linspace(T, 0.0, N_t + 1)

    # Terminal payoff: max(S - K, 0) = max(exp(z) - K, 0)
    v = np.maximum(np.exp(z) - K, 0.0)

    # Precompute grid quantities
    sigma_arr = sigma_fn(z)
    lam_arr = lam_fn(z)
    source = -lam_arr * 0.0  # recovery R_V = 0 for calls

    L = build_operator(z, dz, r, q, sigma_arr, lam_arr)

    # Boundary conditions for call: 0 at low S, S*exp(-q*T)-K*exp(-r*T) at high S
    # We use time-varying BCs
    for i_t in range(N_t):
        t_curr = times[i_t]
        t_prev = times[i_t + 1]
        tau = t_curr  # time remaining at current step

        bc_lo = 0.0
        # Upper BC: intrinsic value of call (no default at high S)
        S_hi = np.exp(z_max)
        tau_prev = t_prev
        bc_hi = max(S_hi * np.exp(-q * tau_prev) - K * np.exp(-r * tau_prev), 0.0)

        th = 1.0 if i_t < n_rannacher else theta_fd
        v = theta_step(v, L, source, dt, th, bc_lo, bc_hi)

    # Interpolate to S0
    price = np.interp(z0, z, v)
    return float(price)


def price_risky_bond(
    S0: float,
    T: float,
    r: float,
    q: float,
    sigma_fn: Callable[[np.ndarray], np.ndarray],
    lam_fn: Callable[[np.ndarray], np.ndarray],
    N_z: int = 150,
    z_min: Optional[float] = None,
    z_max: Optional[float] = None,
    theta_fd: float = 0.5,
    n_rannacher: int = 2,
    dt_target: Optional[float] = None,
) -> float:
    """
    Price a risky zero-coupon bond (zero recovery) using the backward PDE.

    Terminal payoff: 1 if alive at T.
    Recovery R_V = 0.

    Parameters
    ----------
    S0         : initial stock price
    T          : maturity (years)
    r          : risk-free rate
    q          : dividend yield (not used in bond PDE but kept for consistency)
    sigma_fn   : callable z -> sigma(z)
    lam_fn     : callable z -> lambda(z)
    N_z        : number of spatial grid points
    z_min      : lower log-stock boundary
    z_max      : upper log-stock boundary
    theta_fd   : finite-difference theta
    n_rannacher: number of fully-implicit startup steps
    dt_target  : target time step

    Returns
    -------
    float : risky bond price at S0
    """
    z0 = np.log(S0)
    sigma_ref = float(np.mean(sigma_fn(np.array([z0]))))

    if z_min is None:
        z_min = z0 - 6.0 * sigma_ref * np.sqrt(max(T, 0.1)) - 3.0
    if z_max is None:
        z_max = z0 + 6.0 * sigma_ref * np.sqrt(max(T, 0.1)) + 3.0

    z, dz = build_log_grid(z_min, z_max, N_z)

    if dt_target is None:
        dt_target = _paper_dt(T)
    N_t = max(int(np.ceil(T / dt_target)), 4)
    dt = T / N_t

    # Terminal payoff: 1 everywhere (alive)
    v = np.ones(N_z)

    sigma_arr = sigma_fn(z)
    lam_arr = lam_fn(z)
    source = np.zeros(N_z)  # R_V = 0

    L = build_operator(z, dz, r, q, sigma_arr, lam_arr)

    for i_t in range(N_t):
        t_prev = T - (i_t + 1) * dt
        # BC: at low S, bond value -> 0 (default certain)
        bc_lo = 0.0
        # BC: at high S, bond value -> exp(-r*tau) (no default)
        bc_hi = np.exp(-r * max(t_prev, 0.0))

        th = 1.0 if i_t < n_rannacher else theta_fd
        v = theta_step(v, L, source, dt, th, bc_lo, bc_hi)

    price = np.interp(z0, z, v)
    return float(price)


def price_on_grid(
    S0: float,
    T: float,
    r: float,
    q: float,
    sigma_fn: Callable[[np.ndarray], np.ndarray],
    lam_fn: Callable[[np.ndarray], np.ndarray],
    payoff_fn: Callable[[np.ndarray], np.ndarray],
    recovery_fn: Callable[[np.ndarray], np.ndarray],
    bc_lo_fn: Callable[[float], float],
    bc_hi_fn: Callable[[float, float], float],
    N_z: int = 150,
    z_min: Optional[float] = None,
    z_max: Optional[float] = None,
    theta_fd: float = 0.5,
    n_rannacher: int = 2,
    dt_target: Optional[float] = None,
    event_times: Optional[np.ndarray] = None,
    event_fn: Optional[Callable[[np.ndarray, np.ndarray, float], np.ndarray]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    General backward PDE solver returning the full price surface at t=0.

    Parameters
    ----------
    S0          : initial stock price
    T           : maturity
    r           : risk-free rate
    q           : dividend yield
    sigma_fn    : callable z -> sigma(z)
    lam_fn      : callable z -> lambda(z)
    payoff_fn   : callable z -> terminal payoff
    recovery_fn : callable z -> recovery value R_V(z)
    bc_lo_fn    : callable tau -> BC at lower boundary (tau = time remaining)
    bc_hi_fn    : callable (tau, z_max) -> BC at upper boundary
    N_z         : spatial grid points
    z_min       : lower log-stock boundary
    z_max       : upper log-stock boundary
    theta_fd    : FD theta
    n_rannacher : Rannacher startup steps
    dt_target   : target time step
    event_times : sorted array of event times (e.g. coupon dates)
    event_fn    : callable (v, z, t) -> v after applying event at time t

    Returns
    -------
    z     : log-stock grid (N_z,)
    v     : price at t=0 on grid (N_z,)
    """
    z0 = np.log(S0)
    sigma_ref = float(np.mean(sigma_fn(np.array([z0]))))

    if z_min is None:
        z_min = z0 - 6.0 * sigma_ref * np.sqrt(max(T, 0.1)) - 3.0
    if z_max is None:
        z_max = z0 + 6.0 * sigma_ref * np.sqrt(max(T, 0.1)) + 3.0

    z, dz = build_log_grid(z_min, z_max, N_z)

    if dt_target is None:
        dt_target = _paper_dt(T)

    # Build time grid including event times
    all_times = [0.0, T]
    if event_times is not None:
        all_times.extend(event_times.tolist())
    all_times = sorted(set(all_times))

    # Create fine time grid
    N_t = max(int(np.ceil(T / dt_target)), 4)
    fine_times = np.linspace(0.0, T, N_t + 1)
    all_times_set = set(np.round(all_times, 10))
    for t in fine_times:
        all_times_set.add(round(t, 10))
    time_grid = np.array(sorted(all_times_set))
    time_grid = time_grid[::-1]  # backward: T -> 0

    # Terminal payoff
    v = payoff_fn(z)

    sigma_arr = sigma_fn(z)
    lam_arr = lam_fn(z)
    recovery_arr = recovery_fn(z)
    source = -lam_arr * recovery_arr

    L = build_operator(z, dz, r, q, sigma_arr, lam_arr)

    event_set = set()
    if event_times is not None:
        for et in event_times:
            event_set.add(round(et, 10))

    rannacher_count = 0
    for i_t in range(len(time_grid) - 1):
        t_curr = time_grid[i_t]
        t_prev = time_grid[i_t + 1]
        dt_step = t_curr - t_prev

        if dt_step <= 0:
            continue

        tau_prev = t_prev
        bc_lo = bc_lo_fn(tau_prev)
        bc_hi = bc_hi_fn(tau_prev, z_max)

        th = 1.0 if rannacher_count < n_rannacher else theta_fd
        rannacher_count += 1

        v = theta_step(v, L, source, dt_step, th, bc_lo, bc_hi)

        # Apply event at t_prev if it's an event time
        if round(t_prev, 10) in event_set and event_fn is not None:
            v = event_fn(v, z, t_prev)

    return z, v


def _paper_dt(T: float) -> float:
    """
    Return the time step size following the paper's schedule:
    - daily (1/252) for T < 1 year
    - weekly (1/52) for 1 <= T <= 7 years
    - monthly (1/12) for T > 7 years

    Parameters
    ----------
    T : maturity in years

    Returns
    -------
    float : time step
    """
    if T < 1.0:
        return 1.0 / 252.0
    elif T <= 7.0:
        return 1.0 / 52.0
    else:
        return 1.0 / 12.0
