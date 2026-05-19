"""
pde_convertible.py
------------------
Backward PDE pricing for convertible bonds and straight risky coupon bonds
under the reduced-form defaultable equity model.

Features:
- Semiannual coupons
- Fixed-fraction recovery on default
- Conversion right (continuous)
- Issuer call (callable after call_start)
- Investor put (at specified put dates)

Custom — Context7 found no library equivalent for this exact convertible PDE.
Uses scipy.sparse — Context7 confirmed.
"""

from __future__ import annotations
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from typing import List, Optional, Tuple, Callable


def build_operator_td(
    z: np.ndarray,
    dz: float,
    r: float,
    q: float,
    sigma_arr: np.ndarray,
    lam_arr: np.ndarray,
) -> sp.csr_matrix:
    """
    Assemble backward PDE spatial operator (same as pde_backward.build_operator).

    L v = mu_eff * v_z + 0.5*sigma^2 * v_zz - (r + lambda) * v

    Parameters
    ----------
    z        : log-stock grid (N,)
    dz       : grid spacing
    r        : risk-free rate
    q        : dividend yield
    sigma_arr: diffusion vol on grid (N,)
    lam_arr  : intensity on grid (N,)

    Returns
    -------
    L : sparse CSR matrix
    """
    N = len(z)
    mu_eff = r - q + lam_arr - 0.5 * sigma_arr ** 2
    half_sig2 = 0.5 * sigma_arr ** 2
    reaction = -(r + lam_arr)

    a_sub = -mu_eff / (2 * dz) + half_sig2 / dz ** 2
    a_dia = reaction - 2 * half_sig2 / dz ** 2
    a_sup = mu_eff / (2 * dz) + half_sig2 / dz ** 2

    diag_main = a_dia.copy()
    diag_sub = a_sub[1:].copy()
    diag_sup = a_sup[:-1].copy()

    L = sp.diags(
        [diag_sub, diag_main, diag_sup],
        offsets=[-1, 0, 1],
        shape=(N, N),
        format="lil",
    )
    L[0, :] = 0.0
    L[0, 0] = 1.0
    L[-1, :] = 0.0
    L[-1, -1] = 1.0
    return L.tocsr()


def theta_step_td(
    v: np.ndarray,
    L: sp.csr_matrix,
    source: np.ndarray,
    dt: float,
    theta: float,
    bc_lo: float,
    bc_hi: float,
) -> np.ndarray:
    """
    One backward theta step.

    Parameters
    ----------
    v      : current solution (N,)
    L      : spatial operator
    source : source term (N,)
    dt     : time step
    theta  : implicitness
    bc_lo  : lower BC
    bc_hi  : upper BC

    Returns
    -------
    v_new : solution at previous time (N,)
    """
    N = len(v)
    I = sp.eye(N, format="csr")
    A = I / dt - theta * L
    rhs = (I / dt + (1.0 - theta) * L).dot(v) + source
    rhs[0] = bc_lo
    rhs[-1] = bc_hi
    return spla.spsolve(A, rhs)


def price_convertible(
    S0: float,
    T: float,
    r: float,
    q: float,
    notional: float,
    coupon_rate: float,
    coupon_freq: float,
    recovery_frac: float,
    conversion_ratio: float,
    call_price: Optional[float],
    call_start: Optional[float],
    put_price: Optional[float],
    put_dates: Optional[List[float]],
    a_times: np.ndarray,
    a_vals: np.ndarray,
    b_times: np.ndarray,
    b_vals: np.ndarray,
    y0: float,
    intensity_power: float,
    N_z: int = 250,
    z_min: Optional[float] = None,
    z_max: Optional[float] = None,
    theta_fd: float = 0.5,
    n_rannacher: int = 4,
    dt_step: float = 1.0 / 52.0,
    price_bond_floor: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Price a convertible bond (or straight risky bond) on the full stock grid.

    Parameters
    ----------
    S0               : initial stock price
    T                : maturity (years)
    r                : risk-free rate
    q                : dividend yield
    notional         : face value (e.g. 100)
    coupon_rate      : annual coupon rate (e.g. 0.03)
    coupon_freq      : coupons per year (e.g. 2 for semiannual)
    recovery_frac    : recovery fraction on default (e.g. 0.40)
    conversion_ratio : shares per bond (e.g. 1.0)
    call_price       : issuer call price H (None if not callable)
    call_start       : earliest callable date (None if not callable)
    put_price        : investor put price h (None if no put)
    put_dates        : list of put exercise dates (None if no put)
    a_times          : monthly calibration times (N_cal,)
    a_vals           : calibrated intensity levels (N_cal,)
    b_times          : monthly calibration times (N_cal,)
    b_vals           : calibrated diffusion vols (N_cal,)
    y0               : ln(S0)
    intensity_power  : exponent p
    N_z              : spatial grid points
    z_min            : lower log-stock boundary
    z_max            : upper log-stock boundary
    theta_fd         : FD theta
    n_rannacher      : Rannacher startup steps
    dt_step          : target time step
    price_bond_floor : if True, disable conversion/call/put (price straight bond)

    Returns
    -------
    z : log-stock grid (N_z,)
    v : price at t=0 on grid (N_z,)
    """
    sigma_ref = float(np.mean(b_vals))

    if z_min is None:
        z_min = y0 - 7.0 * sigma_ref * np.sqrt(T) - 3.0
    if z_max is None:
        z_max = y0 + 7.0 * sigma_ref * np.sqrt(T) + 3.0

    z = np.linspace(z_min, z_max, N_z)
    dz = z[1] - z[0]
    S_grid = np.exp(z)

    # Build event schedule
    coupon_amount = notional * coupon_rate / coupon_freq
    coupon_dates = []
    t = 1.0 / coupon_freq
    while t <= T + 1e-10:
        coupon_dates.append(round(t, 10))
        t += 1.0 / coupon_freq
    coupon_dates = sorted(set(coupon_dates))

    put_date_set = set()
    if put_dates is not None and not price_bond_floor:
        for pd in put_dates:
            put_date_set.add(round(pd, 10))

    # Build time grid including all event dates
    all_events = set(coupon_dates) | put_date_set | {T}
    N_t = max(int(np.ceil(T / dt_step)), 4)
    fine_times = np.linspace(0.0, T, N_t + 1)
    for ft in fine_times:
        all_events.add(round(ft, 10))
    time_grid = np.array(sorted(all_events))[::-1]  # backward: T -> 0

    # Terminal payoff: notional + final coupon (if coupon on maturity)
    # Standard: at maturity, bond redeems at notional
    v = np.full(N_z, notional)

    # Recovery value: fixed fraction of notional
    recovery_notional = recovery_frac * notional

    rannacher_count = 0

    for i_t in range(len(time_grid) - 1):
        t_curr = time_grid[i_t]
        t_prev = time_grid[i_t + 1]
        dt = t_curr - t_prev

        if dt <= 1e-12:
            continue

        # Get calibrated parameters for this time interval
        # a(t) and b(t) are piecewise flat on monthly intervals
        a_val = _interp_piecewise(t_curr, a_times, a_vals)
        b_val = _interp_piecewise(t_curr, b_times, b_vals)

        lam_arr = a_val * np.exp(-intensity_power * (z - y0))
        sigma_arr = np.full(N_z, b_val)

        source = lam_arr * recovery_notional  # source = lambda * R_V

        L = build_operator_td(z, dz, r, q, sigma_arr, lam_arr)

        # Boundary conditions
        # Lower BC: recovery value (default certain at S->0)
        bc_lo = recovery_notional
        # Upper BC: at high S, bond value ~ notional * exp(-r*tau) (no default)
        tau_prev = t_prev
        bc_hi = notional * np.exp(-r * tau_prev)

        th = 1.0 if rannacher_count < n_rannacher else theta_fd
        rannacher_count += 1

        v = theta_step_td(v, L, source, dt, th, bc_lo, bc_hi)

        # Apply events at t_prev
        t_prev_r = round(t_prev, 10)

        # 1. Add coupon
        if t_prev_r in set(round(c, 10) for c in coupon_dates):
            v = v + coupon_amount

        # 2. Investor put floor
        if t_prev_r in put_date_set and not price_bond_floor:
            v = np.maximum(v, put_price)

        # 3. Issuer call cap (callable region)
        if (call_price is not None and call_start is not None
                and t_prev <= call_start + 1e-10 and not price_bond_floor):
            # Callable from call_start to maturity
            if t_prev >= call_start - 1e-10:
                # Issuer calls if V > max(H, L*S)
                call_floor = np.maximum(call_price, conversion_ratio * S_grid)
                v = np.minimum(v, call_floor)

        # 4. Conversion right (continuous)
        if not price_bond_floor:
            conversion_value = conversion_ratio * S_grid
            v = np.maximum(v, conversion_value)

    return z, v


def _interp_piecewise(
    t: float,
    times: np.ndarray,
    vals: np.ndarray,
) -> float:
    """
    Piecewise-flat interpolation: return val for the interval containing t.

    Parameters
    ----------
    t     : query time
    times : interval endpoints (monthly calibration times)
    vals  : values on each interval

    Returns
    -------
    float : interpolated value
    """
    if len(vals) == 0:
        raise ValueError("Empty calibration arrays.")
    if t <= times[0]:
        return float(vals[0])
    if t >= times[-1]:
        return float(vals[-1])
    idx = np.searchsorted(times, t, side='right') - 1
    idx = min(idx, len(vals) - 1)
    return float(vals[idx])


def price_at_S0(
    z: np.ndarray,
    v: np.ndarray,
    S0: float,
) -> float:
    """
    Interpolate price at S0 from the grid solution.

    Parameters
    ----------
    z  : log-stock grid
    v  : price on grid
    S0 : stock price

    Returns
    -------
    float : price at S0
    """
    return float(np.interp(np.log(S0), z, v))
