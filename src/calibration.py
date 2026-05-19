"""
calibration.py
--------------
Interval-by-interval calibration of piecewise-flat a(t) and b(t) to
flat risky spread and flat ATM implied volatility term structures.

Uses the forward Fokker-Planck PDE (forward_pde.py) and alternating
one-dimensional root searches (scipy.optimize.brentq).

Custom — Context7 found no library equivalent for this exact calibration.
"""

from __future__ import annotations
import numpy as np
from scipy.optimize import brentq
from typing import List, Tuple, Optional
import warnings

from src.pde_backward import build_log_grid
from src.forward_pde import (
    march_forward,
    init_density_delta,
    density_to_bond_price,
    density_to_call_price,
)
from src.black_scholes import atm_call_price_from_vol, atm_forward_strike


def make_targets(
    S0: float,
    r: float,
    q: float,
    risky_spread: float,
    atm_vol: float,
    cal_times: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build target risky bond prices and ATM call prices at calibration dates.

    Parameters
    ----------
    S0           : initial stock price
    r            : risk-free rate
    q            : dividend yield
    risky_spread : flat risky spread (e.g. 0.05 for 500 bp)
    atm_vol      : flat ATM implied volatility (e.g. 0.40 for 40%)
    cal_times    : array of calibration maturities (years)

    Returns
    -------
    B_target : risky zero-coupon bond prices (len(cal_times),)
    C_target : ATM call prices (len(cal_times),)
    """
    B_target = np.exp(-r * cal_times) * np.exp(-risky_spread * cal_times)
    C_target = np.array([
        atm_call_price_from_vol(S0, r, q, T, atm_vol)
        for T in cal_times
    ])
    return B_target, C_target


def calibrate_interval(
    y: np.ndarray,
    dy: float,
    p_start: np.ndarray,
    t_start: float,
    t_end: float,
    r: float,
    q: float,
    y0: float,
    intensity_power: float,
    B_target: float,
    C_target: float,
    K_atm: float,
    dt_step: float = 1.0 / 52.0,
    theta_fd: float = 0.5,
    n_rannacher: int = 2,
    rannacher_count_in: int = 0,
    max_alternations: int = 20,
    tol: float = 1e-6,
    a_init: float = 0.05,
    b_init: float = 0.30,
    a_bounds: Tuple[float, float] = (1e-6, 5.0),
    b_bounds: Tuple[float, float] = (1e-4, 2.0),
) -> Tuple[float, float, np.ndarray, int, int, float, float]:
    """
    Calibrate a_i and b_i on interval [t_start, t_end] by alternating root search.

    Algorithm:
      1. Fix a_i, solve for b_i to match C_target (call price)
      2. Fix b_i, solve for a_i to match B_target (bond price)
      3. Repeat until both residuals < tol

    Parameters
    ----------
    y                  : log-stock grid
    dy                 : grid spacing
    p_start            : density at t_start
    t_start            : interval start time
    t_end              : interval end time
    r                  : risk-free rate
    q                  : dividend yield
    y0                 : ln(S0)
    intensity_power    : exponent p
    B_target           : target bond price at t_end
    C_target           : target call price at t_end
    K_atm              : ATM strike at t_end
    dt_step            : PDE time step
    theta_fd           : FD theta
    n_rannacher        : Rannacher startup steps
    rannacher_count_in : Rannacher steps already done
    max_alternations   : max alternation iterations
    tol                : convergence tolerance
    a_init             : initial guess for a
    b_init             : initial guess for b
    a_bounds           : (a_min, a_max) for root search
    b_bounds           : (b_min, b_max) for root search

    Returns
    -------
    a_cal       : calibrated intensity level
    b_cal       : calibrated diffusion vol
    p_end       : density at t_end
    rannacher_count : updated Rannacher count
    n_iters     : number of alternations used
    res_B       : final bond price residual
    res_C       : final call price residual
    """
    a_cur = a_init
    b_cur = b_init

    def march_and_compute(a_val: float, b_val: float) -> Tuple[np.ndarray, float, float]:
        p_end, rc = march_forward(
            y, dy, p_start, t_start, t_end,
            r, q, a_val, b_val, y0, intensity_power,
            dt_step, theta_fd, n_rannacher, rannacher_count_in,
        )
        B_model = density_to_bond_price(p_end, dy)
        C_model = density_to_call_price(p_end, y, dy, K_atm)
        return p_end, B_model, C_model

    def obj_b(b_val: float) -> float:
        _, _, C_model = march_and_compute(a_cur, b_val)
        return C_model - C_target

    def obj_a(a_val: float) -> float:
        _, B_model, _ = march_and_compute(a_val, b_cur)
        return B_model - B_target

    rannacher_count = rannacher_count_in
    n_iters = 0

    for iteration in range(max_alternations):
        # Step 1: fix a, solve for b to match call price
        try:
            f_lo = obj_b(b_bounds[0])
            f_hi = obj_b(b_bounds[1])
            if f_lo * f_hi < 0:
                b_cur = brentq(obj_b, b_bounds[0], b_bounds[1], xtol=tol * 0.1, maxiter=100)
            else:
                # No bracket: keep current b
                pass
        except (ValueError, RuntimeError):
            pass

        # Step 2: fix b, solve for a to match bond price
        try:
            f_lo = obj_a(a_bounds[0])
            f_hi = obj_a(a_bounds[1])
            if f_lo * f_hi < 0:
                a_cur = brentq(obj_a, a_bounds[0], a_bounds[1], xtol=tol * 0.1, maxiter=100)
            else:
                pass
        except (ValueError, RuntimeError):
            pass

        n_iters = iteration + 1

        # Check convergence
        p_end, B_model, C_model = march_and_compute(a_cur, b_cur)
        res_B = abs(B_model - B_target)
        res_C = abs(C_model - C_target)

        if res_B < tol and res_C < tol:
            break

    # Final march to get density
    p_end, rannacher_count = march_forward(
        y, dy, p_start, t_start, t_end,
        r, q, a_cur, b_cur, y0, intensity_power,
        dt_step, theta_fd, n_rannacher, rannacher_count_in,
    )

    return a_cur, b_cur, p_end, rannacher_count, n_iters, res_B, res_C


def run_calibration(
    S0: float,
    r: float,
    q: float,
    risky_spread: float,
    atm_vol: float,
    intensity_power: float,
    T_max: float = 15.0,
    cal_freq: float = 1.0 / 12.0,
    N_z: int = 150,
    z_width: float = 8.0,
    dt_step: float = 1.0 / 52.0,
    theta_fd: float = 0.5,
    n_rannacher: int = 4,
    tol: float = 1e-6,
    max_alternations: int = 20,
    a_bounds: Tuple[float, float] = (1e-6, 5.0),
    b_bounds: Tuple[float, float] = (1e-4, 2.0),
) -> dict:
    """
    Run the full interval-by-interval calibration.

    Parameters
    ----------
    S0              : initial stock price
    r               : risk-free rate
    q               : dividend yield
    risky_spread    : flat risky spread target
    atm_vol         : flat ATM implied vol target
    intensity_power : exponent p (fixed exogenously)
    T_max           : maximum calibration horizon
    cal_freq        : calibration interval length (default monthly = 1/12)
    N_z             : spatial grid points
    z_width         : half-width of log-stock domain in units of sigma*sqrt(T_max)
    dt_step         : PDE time step
    theta_fd        : FD theta
    n_rannacher     : Rannacher startup steps
    tol             : convergence tolerance
    max_alternations: max alternation iterations per interval
    a_bounds        : search bounds for a
    b_bounds        : search bounds for b

    Returns
    -------
    dict with keys:
      cal_times, a_vals, b_vals, B_model, C_model, B_target, C_target,
      residuals_B, residuals_C, n_iters, feasible, failure_time
    """
    y0 = np.log(S0)
    sigma_ref = atm_vol

    # Build spatial grid
    z_min = y0 - z_width * sigma_ref * np.sqrt(T_max) - 2.0
    z_max = y0 + z_width * sigma_ref * np.sqrt(T_max) + 2.0
    y, dy = build_log_grid(z_min, z_max, N_z)

    # Calibration times
    n_intervals = max(int(np.round(T_max / cal_freq)), 1)
    cal_times = np.array([(i + 1) * cal_freq for i in range(n_intervals)])

    B_target, C_target = make_targets(S0, r, q, risky_spread, atm_vol, cal_times)

    # Initial density: Dirac at y0
    p = init_density_delta(y, dy, y0)

    a_vals = []
    b_vals = []
    B_model_list = []
    C_model_list = []
    res_B_list = []
    res_C_list = []
    n_iters_list = []
    feasible = True
    failure_time = None

    a_prev = risky_spread
    b_prev = atm_vol
    rannacher_count = 0

    for i, t_end in enumerate(cal_times):
        t_start = cal_times[i - 1] if i > 0 else 0.0
        K_atm = atm_forward_strike(S0, r, q, t_end)

        try:
            a_cal, b_cal, p_new, rannacher_count, n_it, res_B, res_C = calibrate_interval(
                y, dy, p, t_start, t_end,
                r, q, y0, intensity_power,
                B_target[i], C_target[i], K_atm,
                dt_step, theta_fd, n_rannacher, rannacher_count,
                max_alternations, tol,
                a_init=a_prev, b_init=b_prev,
                a_bounds=a_bounds, b_bounds=b_bounds,
            )

            if res_B > 1e-3 or res_C > 1e-3:
                warnings.warn(
                    f"Calibration at T={t_end:.3f} did not converge: "
                    f"res_B={res_B:.2e}, res_C={res_C:.2e}"
                )
                if res_B > 0.01 or res_C > 0.01:
                    feasible = False
                    failure_time = t_end

            a_vals.append(a_cal)
            b_vals.append(b_cal)
            B_model_list.append(density_to_bond_price(p_new, dy))
            C_model_list.append(density_to_call_price(p_new, y, dy, K_atm))
            res_B_list.append(res_B)
            res_C_list.append(res_C)
            n_iters_list.append(n_it)

            p = p_new
            a_prev = a_cal
            b_prev = b_cal

            if not feasible:
                break

        except Exception as e:
            warnings.warn(f"Calibration failed at T={t_end:.3f}: {e}")
            feasible = False
            failure_time = t_end
            break

    return {
        "cal_times": cal_times[:len(a_vals)],
        "a_vals": np.array(a_vals),
        "b_vals": np.array(b_vals),
        "B_model": np.array(B_model_list),
        "C_model": np.array(C_model_list),
        "B_target": B_target[:len(a_vals)],
        "C_target": C_target[:len(a_vals)],
        "residuals_B": np.array(res_B_list),
        "residuals_C": np.array(res_C_list),
        "n_iters": np.array(n_iters_list),
        "feasible": feasible,
        "failure_time": failure_time,
        "y": y,
        "dy": dy,
        "y0": y0,
    }
