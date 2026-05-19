"""
exp3_convertible.py
-------------------
Experiment 3: Convertible Bond Pricing Under Jointly Calibrated Model.

Prices two stylized convertible bonds (Case A and Case B) under:
1. Calibrated model (joint calibration to risky spread + ATM vol)
2. Naive benchmark model (constant sigma + constant lambda)

Reproduces:
- Table 2: pricing comparison
- Figure 7: price vs stock surface
- Figure 8: error ratio vs stock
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
from src.pde_convertible import price_convertible, price_at_S0
from src.model import make_intensity_log_fn

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

# ─── Contract specifications ──────────────────────────────────────────────────
CASES = {
    "A": {
        "T": 10.0,
        "notional": 100.0,
        "coupon_rate": 0.03,
        "coupon_freq": 2,
        "recovery_frac": 0.40,
        "conversion_ratio": 1.0,
        "call_price": 100.0,
        "call_start": 5.0,
        "put_price": 100.0,
        "put_dates": [6.0, 8.0],
        "risky_spread": 0.03,
        "atm_vol": 0.40,
        "S0": 50.0,
        "r": 0.04,
        "q": 0.02,
    },
    "B": {
        "T": 5.0,
        "notional": 100.0,
        "coupon_rate": 0.015,
        "coupon_freq": 2,
        "recovery_frac": 0.40,
        "conversion_ratio": 1.0,
        "call_price": 100.0,
        "call_start": 3.0,
        "put_price": 100.0,
        "put_dates": [4.0],
        "risky_spread": 0.02,
        "atm_vol": 0.25,
        "S0": 50.0,
        "r": 0.04,
        "q": 0.02,
    },
}

P_VALS = [2.0, 1.0, 0.5, 0.0]
N_Z = 250
DT_STEP = 1.0 / 52.0


def calibrate_case(case: dict, p: float) -> dict:
    """
    Run calibration for a given case and p value.

    Parameters
    ----------
    case : contract specification dict
    p    : intensity exponent

    Returns
    -------
    dict : calibration result
    """
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        result = run_calibration(
            S0=case["S0"],
            r=case["r"],
            q=case["q"],
            risky_spread=case["risky_spread"],
            atm_vol=case["atm_vol"],
            intensity_power=p,
            T_max=case["T"],
            cal_freq=1.0 / 12.0,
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
    return result


def price_with_calibrated(
    case: dict,
    cal_result: dict,
    p: float,
    price_bond_floor: bool = False,
) -> Tuple_like:
    """
    Price convertible or bond floor using calibrated parameters.

    Parameters
    ----------
    case            : contract specification
    cal_result      : calibration result dict
    p               : intensity exponent
    price_bond_floor: if True, price straight risky bond

    Returns
    -------
    (z, v) : log-stock grid and price surface
    """
    a_times = cal_result["cal_times"]
    a_vals = cal_result["a_vals"]
    b_times = cal_result["cal_times"]
    b_vals = cal_result["b_vals"]
    y0 = cal_result["y0"]

    z, v = price_convertible(
        S0=case["S0"],
        T=case["T"],
        r=case["r"],
        q=case["q"],
        notional=case["notional"],
        coupon_rate=case["coupon_rate"],
        coupon_freq=case["coupon_freq"],
        recovery_frac=case["recovery_frac"],
        conversion_ratio=case["conversion_ratio"],
        call_price=case["call_price"] if not price_bond_floor else None,
        call_start=case["call_start"] if not price_bond_floor else None,
        put_price=case["put_price"] if not price_bond_floor else None,
        put_dates=case["put_dates"] if not price_bond_floor else None,
        a_times=a_times,
        a_vals=a_vals,
        b_times=b_times,
        b_vals=b_vals,
        y0=y0,
        intensity_power=p,
        N_z=N_Z,
        theta_fd=0.5,
        n_rannacher=4,
        dt_step=DT_STEP,
        price_bond_floor=price_bond_floor,
    )
    return z, v


def price_with_naive(
    case: dict,
    p: float,
    price_bond_floor: bool = False,
) -> Tuple_like:
    """
    Price convertible or bond floor using naive constant parameters.

    Naive model: sigma = atm_vol (constant), lambda = risky_spread*(S0/S)^p

    Parameters
    ----------
    case            : contract specification
    p               : intensity exponent
    price_bond_floor: if True, price straight risky bond

    Returns
    -------
    (z, v) : log-stock grid and price surface
    """
    S0 = case["S0"]
    T = case["T"]
    r = case["r"]
    q = case["q"]
    sigma_naive = case["atm_vol"]
    c_naive = case["risky_spread"]
    y0 = np.log(S0)

    # Build constant parameter arrays matching the calibration time grid
    n_intervals = max(int(np.round(T / (1.0 / 12.0))), 1)
    a_times = np.array([(i + 1) / 12.0 for i in range(n_intervals)])
    a_vals = np.full(n_intervals, c_naive)
    b_vals = np.full(n_intervals, sigma_naive)

    z, v = price_convertible(
        S0=S0,
        T=T,
        r=r,
        q=q,
        notional=case["notional"],
        coupon_rate=case["coupon_rate"],
        coupon_freq=case["coupon_freq"],
        recovery_frac=case["recovery_frac"],
        conversion_ratio=case["conversion_ratio"],
        call_price=case["call_price"] if not price_bond_floor else None,
        call_start=case["call_start"] if not price_bond_floor else None,
        put_price=case["put_price"] if not price_bond_floor else None,
        put_dates=case["put_dates"] if not price_bond_floor else None,
        a_times=a_times,
        a_vals=a_vals,
        b_times=a_times,
        b_vals=b_vals,
        y0=y0,
        intensity_power=p,
        N_z=N_Z,
        theta_fd=0.5,
        n_rannacher=4,
        dt_step=DT_STEP,
        price_bond_floor=price_bond_floor,
    )
    return z, v


# Type alias for return type
Tuple_like = tuple


def run_exp3() -> dict:
    """
    Run Experiment 3: convertible bond pricing and comparison.

    Returns
    -------
    dict with all results
    """
    print("=" * 60)
    print("Experiment 3: Convertible Bond Pricing")
    print("=" * 60)

    table2_rows = []
    fig7_data = {}
    fig8_data = {}

    for case_name, case in CASES.items():
        print(f"\n--- Case {case_name} ---")
        fig7_data[case_name] = {}
        fig8_data[case_name] = {}

        for p in P_VALS:
            print(f"  p={p}...")

            # Calibrate
            cal_result = calibrate_case(case, p)
            if not cal_result["feasible"] or len(cal_result["a_vals"]) == 0:
                print(f"    Calibration infeasible for p={p}")
                continue

            # Price calibrated convertible
            z_cal, v_cal = price_with_calibrated(case, cal_result, p, price_bond_floor=False)
            # Price calibrated bond floor
            z_bf, v_bf = price_with_calibrated(case, cal_result, p, price_bond_floor=True)

            # Price naive convertible
            z_naive, v_naive = price_with_naive(case, p, price_bond_floor=False)
            # Price naive bond floor
            z_naive_bf, v_naive_bf = price_with_naive(case, p, price_bond_floor=True)

            # Point prices at S0
            S0 = case["S0"]
            V_cal = price_at_S0(z_cal, v_cal, S0)
            BF_cal = price_at_S0(z_bf, v_bf, S0)
            V_naive = price_at_S0(z_naive, v_naive, S0)
            BF_naive = price_at_S0(z_naive_bf, v_naive_bf, S0)

            # Table 2 metrics
            diff = V_naive - V_cal
            premium_cal = V_cal - BF_cal
            pct_diff_a = (diff / premium_cal * 100) if abs(premium_cal) > 0.01 else np.nan
            pct_diff_b = ((BF_naive - BF_cal) / BF_cal * 100) if abs(BF_cal) > 0.01 else np.nan

            print(f"    V_cal={V_cal:.2f}, BF_cal={BF_cal:.2f}, "
                  f"V_naive={V_naive:.2f}, BF_naive={BF_naive:.2f}")
            print(f"    Diff={diff:.2f}, %Diff_a={pct_diff_a:.1f}%, %Diff_b={pct_diff_b:.1f}%")

            table2_rows.append({
                "Case": case_name,
                "p": p,
                "V_calibrated": V_cal,
                "BF_calibrated": BF_cal,
                "V_naive": V_naive,
                "BF_naive": BF_naive,
                "Diff": diff,
                "pct_diff_a": pct_diff_a,
                "pct_diff_b": pct_diff_b,
            })

            # Store for figures
            fig7_data[case_name][p] = {
                "z_cal": z_cal, "v_cal": v_cal,
                "z_bf": z_bf, "v_bf": v_bf,
            }
            fig8_data[case_name][p] = {
                "z_cal": z_cal, "v_cal": v_cal,
                "z_bf": z_bf, "v_bf": v_bf,
                "z_naive": z_naive, "v_naive": v_naive,
            }

    # ─── Table 2 ──────────────────────────────────────────────────────────────
    df_table2 = pd.DataFrame(table2_rows)
    df_table2.to_csv(os.path.join(RESULTS_DIR, "table2_pricing_comparison.csv"), index=False)
    print("\nTable 2:")
    print(df_table2.to_string(index=False))

    # ─── Figure 7: price vs stock ──────────────────────────────────────────────
    for case_name in CASES:
        if not fig7_data[case_name]:
            continue
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        S_range = np.exp(np.linspace(np.log(5), np.log(200), 200))

        for p, data in fig7_data[case_name].items():
            z_cal = data["z_cal"]
            v_cal = data["v_cal"]
            z_bf = data["z_bf"]
            v_bf = data["v_bf"]

            v_cal_S = np.interp(np.log(S_range), z_cal, v_cal)
            v_bf_S = np.interp(np.log(S_range), z_bf, v_bf)

            axes[0].plot(S_range, v_cal_S, label=f"p={p}")
            axes[1].plot(S_range, v_bf_S, label=f"p={p}")

        axes[0].set_xlabel("Stock Price S")
        axes[0].set_ylabel("Convertible Price")
        axes[0].set_title(f"Figure 7A: Convertible Price vs S (Case {case_name})")
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        axes[0].set_xlim(5, 200)

        axes[1].set_xlabel("Stock Price S")
        axes[1].set_ylabel("Bond Floor")
        axes[1].set_title(f"Figure 7B: Bond Floor vs S (Case {case_name})")
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        axes[1].set_xlim(5, 200)

        plt.tight_layout()
        plt.savefig(
            os.path.join(RESULTS_DIR, f"figure7_price_surface_case{case_name}.png"),
            dpi=150,
        )
        plt.close()

    # ─── Figure 8: error ratio vs stock ───────────────────────────────────────
    for case_name in CASES:
        if not fig8_data[case_name]:
            continue
        fig, ax = plt.subplots(figsize=(8, 5))
        S_range = np.exp(np.linspace(np.log(10), np.log(150), 200))

        for p, data in fig8_data[case_name].items():
            z_cal = data["z_cal"]
            v_cal = data["v_cal"]
            z_bf = data["z_bf"]
            v_bf = data["v_bf"]
            z_naive = data["z_naive"]
            v_naive = data["v_naive"]

            v_cal_S = np.interp(np.log(S_range), z_cal, v_cal)
            v_bf_S = np.interp(np.log(S_range), z_bf, v_bf)
            v_naive_S = np.interp(np.log(S_range), z_naive, v_naive)

            premium = v_cal_S - v_bf_S
            error = v_naive_S - v_cal_S
            # Avoid division by near-zero premium
            ratio = np.where(np.abs(premium) > 0.5, error / premium, np.nan)

            ax.plot(S_range, ratio * 100, label=f"p={p}")

        ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
        ax.set_xlabel("Stock Price S")
        ax.set_ylabel("Error Ratio (%)")
        ax.set_title(f"Figure 8: Naive vs Calibrated Error Ratio (Case {case_name})")
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_xlim(10, 150)
        ax.set_ylim(-200, 200)

        plt.tight_layout()
        plt.savefig(
            os.path.join(RESULTS_DIR, f"figure8_error_ratio_case{case_name}.png"),
            dpi=150,
        )
        plt.close()

    print("\nExperiment 3 complete.")
    return {"table2": df_table2, "fig7": fig7_data, "fig8": fig8_data}


if __name__ == "__main__":
    results = run_exp3()
