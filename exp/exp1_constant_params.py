"""
exp1_constant_params.py
-----------------------
Experiment 1: Vanilla Option and Risky Bond Numerical Replication
Under Constant-Parameter Reduced-Form Defaultable Equity Model.

Reproduces Figures 1-5 from the paper:
  - Figure 1A: ATM implied-vol term structure, p=2, varying c
  - Figure 1B: ATM implied-vol term structure, c=5%, varying p
  - Figure 2:  Implied-vol skew vs strike, p=2, varying c
  - Figure 3:  Implied-vol skew vs p (ambiguous maturity, test 0.5y/1y/5y)
  - Figure 4A: Risky-spread term structure, p=2, varying c
  - Figure 4B: Risky-spread term structure, c=5%, varying p
  - Figure 5:  Risky-spread term structure, varying sigma

Sanity checks:
  - lambda=0 -> implied vol = sigma (flat)
  - p=0, constant c -> risky spread ~ flat at c
"""

from __future__ import annotations
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from typing import List, Tuple

from src.model import make_intensity_log_fn, forward_price
from src.black_scholes import implied_vol_call, atm_forward_strike
from src.pde_backward import (
    build_log_grid,
    build_operator,
    theta_step,
    _paper_dt,
)

# ─── Common parameters ────────────────────────────────────────────────────────
R = 0.04       # risk-free rate
Q = 0.02       # dividend yield
S0 = 50.0      # initial stock price
SIGMA_BASE = 0.30  # baseline diffusion volatility
Z0 = np.log(S0)

# Grid parameters
N_Z = 150
Z_HALF_WIDTH = 7.0  # half-width in units of sigma*sqrt(T_max)

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def make_grid(T: float, sigma: float = SIGMA_BASE) -> Tuple[np.ndarray, float]:
    """Build log-stock grid for a given maturity."""
    z_min = Z0 - Z_HALF_WIDTH * sigma * np.sqrt(max(T, 0.5)) - 2.0
    z_max = Z0 + Z_HALF_WIDTH * sigma * np.sqrt(max(T, 0.5)) + 2.0
    return build_log_grid(z_min, z_max, N_Z)


def price_call_backward(
    S0: float,
    K: float,
    T: float,
    r: float,
    q: float,
    sigma: float,
    c: float,
    intensity_power: float,
    N_z: int = N_Z,
    theta_fd: float = 0.5,
    n_rannacher: int = 2,
) -> float:
    """
    Price European call via backward PDE with constant parameters.

    Parameters
    ----------
    S0             : initial stock price
    K              : strike
    T              : maturity
    r, q           : rates
    sigma          : diffusion vol
    c              : intensity level
    intensity_power: exponent p
    N_z            : spatial grid points
    theta_fd       : FD theta
    n_rannacher    : Rannacher startup steps

    Returns
    -------
    float : call price
    """
    z, dz = make_grid(T, sigma)
    z0 = np.log(S0)

    lam_fn = make_intensity_log_fn(c, Z0, intensity_power)
    lam_arr = lam_fn(z)
    sigma_arr = np.full(len(z), sigma)

    # Terminal payoff
    v = np.maximum(np.exp(z) - K, 0.0)

    L = build_operator(z, dz, r, q, sigma_arr, lam_arr)
    source = np.zeros(len(z))  # R_V = 0 for calls

    dt = _paper_dt(T)
    N_t = max(int(np.ceil(T / dt)), 4)
    dt = T / N_t

    for i_t in range(N_t):
        tau_prev = T - (i_t + 1) * dt
        bc_lo = 0.0
        S_hi = np.exp(z[-1])
        bc_hi = max(S_hi * np.exp(-q * tau_prev) - K * np.exp(-r * tau_prev), 0.0)
        th = 1.0 if i_t < n_rannacher else theta_fd
        v = theta_step(v, L, source, dt, th, bc_lo, bc_hi)

    return float(np.interp(z0, z, v))


def price_risky_bond_backward(
    S0: float,
    T: float,
    r: float,
    q: float,
    sigma: float,
    c: float,
    intensity_power: float,
    N_z: int = N_Z,
    theta_fd: float = 0.5,
    n_rannacher: int = 2,
) -> float:
    """
    Price risky zero-coupon bond (zero recovery) via backward PDE.

    Parameters
    ----------
    S0             : initial stock price
    T              : maturity
    r, q           : rates
    sigma          : diffusion vol
    c              : intensity level
    intensity_power: exponent p
    N_z            : spatial grid points
    theta_fd       : FD theta
    n_rannacher    : Rannacher startup steps

    Returns
    -------
    float : bond price
    """
    z, dz = make_grid(T, sigma)
    z0 = np.log(S0)

    lam_fn = make_intensity_log_fn(c, Z0, intensity_power)
    lam_arr = lam_fn(z)
    sigma_arr = np.full(len(z), sigma)

    v = np.ones(len(z))  # terminal payoff = 1

    L = build_operator(z, dz, r, q, sigma_arr, lam_arr)
    source = np.zeros(len(z))

    dt = _paper_dt(T)
    N_t = max(int(np.ceil(T / dt)), 4)
    dt = T / N_t

    for i_t in range(N_t):
        tau_prev = T - (i_t + 1) * dt
        bc_lo = 0.0
        bc_hi = np.exp(-r * max(tau_prev, 0.0))
        th = 1.0 if i_t < n_rannacher else theta_fd
        v = theta_step(v, L, source, dt, th, bc_lo, bc_hi)

    return float(np.interp(z0, z, v))


def compute_atm_implied_vol(
    S0: float,
    T: float,
    r: float,
    q: float,
    sigma: float,
    c: float,
    intensity_power: float,
) -> float:
    """
    Compute ATM-forward implied volatility for given parameters.

    Parameters
    ----------
    S0             : initial stock price
    T              : maturity
    r, q           : rates
    sigma          : diffusion vol
    c              : intensity level
    intensity_power: exponent p

    Returns
    -------
    float : implied volatility
    """
    K = atm_forward_strike(S0, r, q, T)
    price = price_call_backward(S0, K, T, r, q, sigma, c, intensity_power)
    iv = implied_vol_call(price, S0, K, r, q, T)
    return iv


def compute_risky_spread(
    S0: float,
    T: float,
    r: float,
    q: float,
    sigma: float,
    c: float,
    intensity_power: float,
) -> float:
    """
    Compute risky spread s(T) = -(1/T)*ln(B(0,T)/P(0,T)).

    Parameters
    ----------
    S0             : initial stock price
    T              : maturity
    r, q           : rates
    sigma          : diffusion vol
    c              : intensity level
    intensity_power: exponent p

    Returns
    -------
    float : risky spread
    """
    B = price_risky_bond_backward(S0, T, r, q, sigma, c, intensity_power)
    P = np.exp(-r * T)
    if B <= 0 or P <= 0:
        return np.nan
    return -np.log(B / P) / T


# ─── Maturity grids ───────────────────────────────────────────────────────────
def make_maturity_grid() -> np.ndarray:
    """
    Build maturity grid for term-structure plots (up to 30 years).
    Uses daily/weekly/monthly spacing as per paper.
    """
    mats = []
    # Daily: 1 month to 1 year
    for m in range(1, 13):
        mats.append(m / 12.0)
    # Weekly: 1 to 7 years
    for w in range(1, 7 * 52 + 1, 4):
        t = w / 52.0
        if 1.0 < t <= 7.0:
            mats.append(t)
    # Monthly: 7 to 30 years
    for m in range(85, 361, 1):
        t = m / 12.0
        if 7.0 < t <= 30.0:
            mats.append(t)
    return np.unique(np.array(mats))


# ─── Figure 1 ─────────────────────────────────────────────────────────────────
def figure1(maturities: np.ndarray) -> pd.DataFrame:
    """
    Reproduce Figure 1: ATM implied-vol term structures.

    Panel A: p=2, c in {0%, 3%, 5%, 10%}
    Panel B: c=5%, p in {0, 0.5, 2}

    Parameters
    ----------
    maturities : array of maturities

    Returns
    -------
    DataFrame with columns for each parameter set
    """
    print("Computing Figure 1...")

    # Panel A: p=2, varying c
    p_A = 2.0
    c_vals_A = [0.0, 0.03, 0.05, 0.10]
    results_A = {}
    for c in c_vals_A:
        ivs = []
        for T in maturities:
            iv = compute_atm_implied_vol(S0, T, R, Q, SIGMA_BASE, c, p_A)
            ivs.append(iv)
        results_A[f"c={c*100:.0f}%"] = ivs
        print(f"  Panel A: c={c*100:.0f}% done")

    # Panel B: c=5%, varying p
    c_B = 0.05
    p_vals_B = [0.0, 0.5, 2.0]
    results_B = {}
    for p in p_vals_B:
        ivs = []
        for T in maturities:
            iv = compute_atm_implied_vol(S0, T, R, Q, SIGMA_BASE, c_B, p)
            ivs.append(iv)
        results_B[f"p={p}"] = ivs
        print(f"  Panel B: p={p} done")

    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    ax = axes[0]
    for label, ivs in results_A.items():
        ax.plot(maturities, np.array(ivs) * 100, label=label)
    ax.set_xlabel("Maturity (years)")
    ax.set_ylabel("ATM Implied Volatility (%)")
    ax.set_title("Figure 1A: ATM Vol Term Structure (p=2, varying c)")
    ax.legend()
    ax.set_xlim(0, 30)
    ax.grid(True, alpha=0.3)

    ax = axes[1]
    for label, ivs in results_B.items():
        ax.plot(maturities, np.array(ivs) * 100, label=label)
    ax.set_xlabel("Maturity (years)")
    ax.set_ylabel("ATM Implied Volatility (%)")
    ax.set_title("Figure 1B: ATM Vol Term Structure (c=5%, varying p)")
    ax.legend()
    ax.set_xlim(0, 30)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "figure1_atm_vol_term_structure.png"), dpi=150)
    plt.close()

    # Save data
    df_A = pd.DataFrame(results_A, index=maturities)
    df_A.index.name = "maturity"
    df_B = pd.DataFrame(results_B, index=maturities)
    df_B.index.name = "maturity"
    df_A.to_csv(os.path.join(RESULTS_DIR, "figure1A_data.csv"))
    df_B.to_csv(os.path.join(RESULTS_DIR, "figure1B_data.csv"))

    print("Figure 1 saved.")
    return df_A, df_B


# ─── Figure 2 ─────────────────────────────────────────────────────────────────
def figure2() -> pd.DataFrame:
    """
    Reproduce Figure 2: Implied-vol skew vs strike.

    p=2, c in {2%, 5%, 10%}, T in {0.5, 5}
    Strike as percent of forward.

    Returns
    -------
    DataFrame with skew data
    """
    print("Computing Figure 2...")

    p = 2.0
    c_vals = [0.02, 0.05, 0.10]
    maturities = [0.5, 5.0]
    # Strike grid: 60% to 140% of forward
    strike_pcts = np.linspace(0.60, 1.40, 41)

    all_data = []
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for ax_idx, T in enumerate(maturities):
        K_fwd = atm_forward_strike(S0, R, Q, T)
        ax = axes[ax_idx]

        for c in c_vals:
            ivs = []
            for pct in strike_pcts:
                K = pct * K_fwd
                price = price_call_backward(S0, K, T, R, Q, SIGMA_BASE, c, p)
                iv = implied_vol_call(price, S0, K, R, Q, T)
                ivs.append(iv)
                all_data.append({
                    "maturity": T,
                    "strike_pct": pct * 100,
                    "c": c,
                    "implied_vol": iv,
                })
            ax.plot(strike_pcts * 100, np.array(ivs) * 100, label=f"c={c*100:.0f}%")

        ax.set_xlabel("Strike (% of Forward)")
        ax.set_ylabel("Implied Volatility (%)")
        ax.set_title(f"Figure 2: IV Skew, T={T}y, p=2")
        ax.legend()
        ax.grid(True, alpha=0.3)
        print(f"  T={T}y done")

    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "figure2_iv_skew.png"), dpi=150)
    plt.close()

    df = pd.DataFrame(all_data)
    df.to_csv(os.path.join(RESULTS_DIR, "figure2_data.csv"), index=False)
    print("Figure 2 saved.")
    return df


# ─── Figure 3 ─────────────────────────────────────────────────────────────────
def figure3() -> pd.DataFrame:
    """
    Reproduce Figure 3: IV skew vs p (ambiguous maturity).

    c=5%, varying p, test T in {0.5, 1, 5}.
    Strike as percent of forward.

    Returns
    -------
    DataFrame with skew data
    """
    print("Computing Figure 3...")

    c = 0.05
    p_vals = [0.0, 0.5, 1.0, 2.0, 3.0]
    candidate_maturities = [0.5, 1.0, 5.0]
    strike_pcts = np.linspace(0.60, 1.40, 41)

    all_data = []
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    for ax_idx, T in enumerate(candidate_maturities):
        K_fwd = atm_forward_strike(S0, R, Q, T)
        ax = axes[ax_idx]

        for p in p_vals:
            ivs = []
            for pct in strike_pcts:
                K = pct * K_fwd
                price = price_call_backward(S0, K, T, R, Q, SIGMA_BASE, c, p)
                iv = implied_vol_call(price, S0, K, R, Q, T)
                ivs.append(iv)
                all_data.append({
                    "maturity": T,
                    "strike_pct": pct * 100,
                    "p": p,
                    "implied_vol": iv,
                })
            ax.plot(strike_pcts * 100, np.array(ivs) * 100, label=f"p={p}")

        ax.set_xlabel("Strike (% of Forward)")
        ax.set_ylabel("Implied Volatility (%)")
        ax.set_title(f"Figure 3: IV Skew vs p, T={T}y, c=5%")
        ax.legend()
        ax.grid(True, alpha=0.3)
        print(f"  T={T}y done")

    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "figure3_iv_skew_vs_p.png"), dpi=150)
    plt.close()

    df = pd.DataFrame(all_data)
    df.to_csv(os.path.join(RESULTS_DIR, "figure3_data.csv"), index=False)
    print("Figure 3 saved.")
    return df


# ─── Figure 4 ─────────────────────────────────────────────────────────────────
def figure4(maturities: np.ndarray) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Reproduce Figure 4: Risky-spread term structures.

    Panel A: p=2, varying c
    Panel B: c=5%, p in {0, 2, 3}

    Parameters
    ----------
    maturities : array of maturities

    Returns
    -------
    Tuple of DataFrames (Panel A, Panel B)
    """
    print("Computing Figure 4...")

    # Panel A: p=2, varying c
    p_A = 2.0
    c_vals_A = [0.01, 0.03, 0.05, 0.10]
    results_A = {}
    for c in c_vals_A:
        spreads = []
        for T in maturities:
            s = compute_risky_spread(S0, T, R, Q, SIGMA_BASE, c, p_A)
            spreads.append(s)
        results_A[f"c={c*100:.0f}%"] = spreads
        print(f"  Panel A: c={c*100:.0f}% done")

    # Panel B: c=5%, varying p
    c_B = 0.05
    p_vals_B = [0.0, 2.0, 3.0]
    results_B = {}
    for p in p_vals_B:
        spreads = []
        for T in maturities:
            s = compute_risky_spread(S0, T, R, Q, SIGMA_BASE, c_B, p)
            spreads.append(s)
        results_B[f"p={p}"] = spreads
        print(f"  Panel B: p={p} done")

    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    ax = axes[0]
    for label, spreads in results_A.items():
        ax.plot(maturities, np.array(spreads) * 100, label=label)
    ax.set_xlabel("Maturity (years)")
    ax.set_ylabel("Risky Spread (%)")
    ax.set_title("Figure 4A: Risky Spread Term Structure (p=2, varying c)")
    ax.legend()
    ax.set_xlim(0, 30)
    ax.grid(True, alpha=0.3)

    ax = axes[1]
    for label, spreads in results_B.items():
        ax.plot(maturities, np.array(spreads) * 100, label=label)
    ax.set_xlabel("Maturity (years)")
    ax.set_ylabel("Risky Spread (%)")
    ax.set_title("Figure 4B: Risky Spread Term Structure (c=5%, varying p)")
    ax.legend()
    ax.set_xlim(0, 30)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "figure4_risky_spread.png"), dpi=150)
    plt.close()

    df_A = pd.DataFrame(results_A, index=maturities)
    df_A.index.name = "maturity"
    df_B = pd.DataFrame(results_B, index=maturities)
    df_B.index.name = "maturity"
    df_A.to_csv(os.path.join(RESULTS_DIR, "figure4A_data.csv"))
    df_B.to_csv(os.path.join(RESULTS_DIR, "figure4B_data.csv"))

    print("Figure 4 saved.")
    return df_A, df_B


# ─── Figure 5 ─────────────────────────────────────────────────────────────────
def figure5(maturities: np.ndarray) -> pd.DataFrame:
    """
    Reproduce Figure 5: Risky-spread term structures varying sigma.

    lambda = 10%*(50/S)^2, sigma in {15%, 30%, 50%}

    Parameters
    ----------
    maturities : array of maturities

    Returns
    -------
    DataFrame with spread data
    """
    print("Computing Figure 5...")

    c = 0.10
    p = 2.0
    sigma_vals = [0.15, 0.30, 0.50]
    results = {}

    for sigma in sigma_vals:
        spreads = []
        for T in maturities:
            s = compute_risky_spread(S0, T, R, Q, sigma, c, p)
            spreads.append(s)
        results[f"sigma={sigma*100:.0f}%"] = spreads
        print(f"  sigma={sigma*100:.0f}% done")

    fig, ax = plt.subplots(figsize=(8, 5))
    for label, spreads in results.items():
        ax.plot(maturities, np.array(spreads) * 100, label=label)
    ax.set_xlabel("Maturity (years)")
    ax.set_ylabel("Risky Spread (%)")
    ax.set_title("Figure 5: Risky Spread vs Sigma (lambda=10%*(50/S)^2)")
    ax.legend()
    ax.set_xlim(0, 30)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "figure5_risky_spread_sigma.png"), dpi=150)
    plt.close()

    df = pd.DataFrame(results, index=maturities)
    df.index.name = "maturity"
    df.to_csv(os.path.join(RESULTS_DIR, "figure5_data.csv"))
    print("Figure 5 saved.")
    return df


# ─── Sanity checks ────────────────────────────────────────────────────────────
def sanity_checks() -> dict:
    """
    Run sanity checks:
    1. lambda=0 -> implied vol = sigma (flat)
    2. p=0, constant c -> risky spread ~ flat at c

    Returns
    -------
    dict with check results
    """
    print("Running sanity checks...")
    results = {}

    # Check 1: lambda=0 -> implied vol = sigma
    test_mats = [0.5, 1.0, 2.0, 5.0]
    ivs_zero_lambda = []
    for T in test_mats:
        iv = compute_atm_implied_vol(S0, T, R, Q, SIGMA_BASE, 0.0, 2.0)
        ivs_zero_lambda.append(iv)
    max_dev = max(abs(iv - SIGMA_BASE) for iv in ivs_zero_lambda)
    results["lambda0_max_iv_deviation"] = max_dev
    results["lambda0_pass"] = max_dev < 0.005
    print(f"  Check 1 (lambda=0): max IV deviation = {max_dev:.4f} (pass={results['lambda0_pass']})")

    # Check 2: p=0, constant c -> risky spread ~ flat at c
    c_test = 0.05
    spreads_p0 = []
    for T in test_mats:
        s = compute_risky_spread(S0, T, R, Q, SIGMA_BASE, c_test, 0.0)
        spreads_p0.append(s)
    max_spread_dev = max(abs(s - c_test) for s in spreads_p0)
    results["p0_max_spread_deviation"] = max_spread_dev
    results["p0_pass"] = max_spread_dev < 0.005
    print(f"  Check 2 (p=0): max spread deviation = {max_spread_dev:.4f} (pass={results['p0_pass']})")

    return results


def run_exp1() -> dict:
    """
    Run all Experiment 1 computations and save results.

    Returns
    -------
    dict with all results
    """
    print("=" * 60)
    print("Experiment 1: Constant-Parameter Numerical Replication")
    print("=" * 60)

    # Use a coarser maturity grid for speed
    maturities_coarse = np.concatenate([
        np.array([0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0,
                  7.0, 10.0, 15.0, 20.0, 25.0, 30.0])
    ])

    # Sanity checks
    sanity = sanity_checks()

    # Figures
    df1A, df1B = figure1(maturities_coarse)
    df2 = figure2()
    df3 = figure3()
    df4A, df4B = figure4(maturities_coarse)
    df5 = figure5(maturities_coarse)

    return {
        "sanity": sanity,
        "fig1A": df1A,
        "fig1B": df1B,
        "fig2": df2,
        "fig3": df3,
        "fig4A": df4A,
        "fig4B": df4B,
        "fig5": df5,
    }


if __name__ == "__main__":
    results = run_exp1()
    print("\nExperiment 1 complete.")
    print(f"Sanity checks: {results['sanity']}")
