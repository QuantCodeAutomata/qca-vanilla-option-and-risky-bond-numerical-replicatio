"""
exp2_calibration.py
-------------------
Experiment 2: Joint Calibration via Forward Fokker-Planck PDE.

Calibrates piecewise-flat a(t) and b(t) to:
  - Flat risky spread of 500 bp
  - Flat ATM implied volatility of 40%

Reproduces Figure 6: calibrated a(t) and b(t) for p in {2, 1, 0.5, 0}.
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
import warnings

from src.calibration import run_calibration

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

# ─── Common parameters ────────────────────────────────────────────────────────
S0 = 50.0
R = 0.04
Q = 0.02
RISKY_SPREAD = 0.05   # 500 bp
ATM_VOL = 0.40        # 40%
T_MAX = 15.0          # years
CAL_FREQ = 1.0 / 12.0  # monthly
N_Z = 150
DT_STEP = 1.0 / 52.0  # weekly


def run_exp2() -> dict:
    """
    Run Experiment 2: calibration for p in {2, 1, 0.5, 0}.

    Returns
    -------
    dict with calibration results for each p
    """
    print("=" * 60)
    print("Experiment 2: Forward PDE Calibration")
    print("=" * 60)

    p_vals = [2.0, 1.0, 0.5, 0.0]
    all_results = {}

    for p in p_vals:
        print(f"\nCalibrating for p={p}...")
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            result = run_calibration(
                S0=S0,
                r=R,
                q=Q,
                risky_spread=RISKY_SPREAD,
                atm_vol=ATM_VOL,
                intensity_power=p,
                T_max=T_MAX,
                cal_freq=CAL_FREQ,
                N_z=N_Z,
                z_width=7.0,
                dt_step=DT_STEP,
                theta_fd=0.5,
                n_rannacher=4,
                tol=1e-5,
                max_alternations=15,
                a_bounds=(1e-6, 3.0),
                b_bounds=(1e-4, 2.0),
            )

        all_results[p] = result
        n_cal = len(result["cal_times"])
        print(f"  Calibrated {n_cal} intervals, feasible={result['feasible']}")
        if result["failure_time"] is not None:
            print(f"  Failure at T={result['failure_time']:.3f}")
        if n_cal > 0:
            print(f"  a range: [{result['a_vals'].min():.4f}, {result['a_vals'].max():.4f}]")
            print(f"  b range: [{result['b_vals'].min():.4f}, {result['b_vals'].max():.4f}]")
            print(f"  Max res_B: {result['residuals_B'].max():.2e}")
            print(f"  Max res_C: {result['residuals_C'].max():.2e}")

        # Save CSV
        df = pd.DataFrame({
            "maturity": result["cal_times"],
            "a_val": result["a_vals"],
            "b_val": result["b_vals"],
            "B_model": result["B_model"],
            "C_model": result["C_model"],
            "B_target": result["B_target"],
            "C_target": result["C_target"],
            "res_B": result["residuals_B"],
            "res_C": result["residuals_C"],
            "n_iters": result["n_iters"],
        })
        df.to_csv(
            os.path.join(RESULTS_DIR, f"exp2_calibration_p{p:.1f}.csv"),
            index=False,
        )

    # ─── Figure 6: calibrated a(t) and b(t) ──────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    ax_a = axes[0]
    ax_b = axes[1]

    colors = ["blue", "orange", "green", "red"]
    for (p, result), color in zip(all_results.items(), colors):
        if len(result["cal_times"]) == 0:
            continue
        label = f"p={p}"
        ax_a.step(result["cal_times"], result["a_vals"] * 100,
                  where="post", label=label, color=color)
        ax_b.step(result["cal_times"], result["b_vals"] * 100,
                  where="post", label=label, color=color)

    ax_a.set_xlabel("Maturity (years)")
    ax_a.set_ylabel("a(t) (%)")
    ax_a.set_title("Figure 6A: Calibrated Intensity Level a(t)")
    ax_a.legend()
    ax_a.grid(True, alpha=0.3)

    ax_b.set_xlabel("Maturity (years)")
    ax_b.set_ylabel("b(t) (%)")
    ax_b.set_title("Figure 6B: Calibrated Diffusion Vol b(t)")
    ax_b.legend()
    ax_b.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "figure6_calibration.png"), dpi=150)
    plt.close()

    # ─── Validation plot: model vs target ─────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for (p, result), color in zip(all_results.items(), colors):
        if len(result["cal_times"]) == 0:
            continue
        label = f"p={p}"
        axes[0].plot(result["cal_times"], result["B_model"], "--", color=color, label=f"{label} model")
        axes[0].plot(result["cal_times"], result["B_target"], ":", color=color, alpha=0.5)
        axes[1].plot(result["cal_times"], result["C_model"], "--", color=color, label=f"{label} model")
        axes[1].plot(result["cal_times"], result["C_target"], ":", color=color, alpha=0.5)

    axes[0].set_title("Risky Bond: Model vs Target")
    axes[0].set_xlabel("Maturity (years)")
    axes[0].set_ylabel("Bond Price")
    axes[0].legend(fontsize=7)
    axes[0].grid(True, alpha=0.3)

    axes[1].set_title("ATM Call: Model vs Target")
    axes[1].set_xlabel("Maturity (years)")
    axes[1].set_ylabel("Call Price")
    axes[1].legend(fontsize=7)
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "exp2_fit_quality.png"), dpi=150)
    plt.close()

    print("\nExperiment 2 complete.")
    return all_results


if __name__ == "__main__":
    results = run_exp2()
