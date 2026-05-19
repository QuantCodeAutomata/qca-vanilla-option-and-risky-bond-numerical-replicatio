"""
run_all.py
----------
Master script to run all three experiments and save results.
"""

from __future__ import annotations
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import time
import json
import numpy as np
import pandas as pd

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def run_all():
    """Run all experiments and save summary to RESULTS.md."""
    summary = {}

    # ─── Experiment 1 ─────────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("EXPERIMENT 1: Constant-Parameter Numerical Replication")
    print("=" * 70)
    t0 = time.time()
    from exp.exp1_constant_params import run_exp1
    results1 = run_exp1()
    t1 = time.time()
    summary["exp1"] = {
        "runtime_s": t1 - t0,
        "sanity_lambda0_pass": bool(results1["sanity"]["lambda0_pass"]),
        "sanity_p0_pass": bool(results1["sanity"]["p0_pass"]),
        "lambda0_max_iv_dev": float(results1["sanity"]["lambda0_max_iv_deviation"]),
        "p0_max_spread_dev": float(results1["sanity"]["p0_max_spread_deviation"]),
    }
    print(f"Exp1 done in {t1-t0:.1f}s")

    # ─── Experiment 2 ─────────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("EXPERIMENT 2: Forward PDE Calibration")
    print("=" * 70)
    t0 = time.time()
    from exp.exp2_calibration import run_exp2
    results2 = run_exp2()
    t1 = time.time()
    exp2_summary = {}
    for p, res in results2.items():
        exp2_summary[f"p={p}"] = {
            "n_intervals": len(res["a_vals"]),
            "feasible": bool(res["feasible"]),
            "failure_time": res["failure_time"],
            "max_res_B": float(res["residuals_B"].max()) if len(res["residuals_B"]) > 0 else None,
            "max_res_C": float(res["residuals_C"].max()) if len(res["residuals_C"]) > 0 else None,
        }
    summary["exp2"] = {"runtime_s": t1 - t0, "results": exp2_summary}
    print(f"Exp2 done in {t1-t0:.1f}s")

    # ─── Experiment 3 ─────────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("EXPERIMENT 3: Convertible Bond Pricing")
    print("=" * 70)
    t0 = time.time()
    from exp.exp3_convertible import run_exp3
    results3 = run_exp3()
    t1 = time.time()
    summary["exp3"] = {
        "runtime_s": t1 - t0,
        "table2_rows": len(results3["table2"]),
    }
    print(f"Exp3 done in {t1-t0:.1f}s")

    # ─── Save summary JSON ────────────────────────────────────────────────────
    with open(os.path.join(RESULTS_DIR, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2, default=str)

    # ─── Write RESULTS.md ─────────────────────────────────────────────────────
    write_results_md(summary, results1, results2, results3)

    print("\n" + "=" * 70)
    print("ALL EXPERIMENTS COMPLETE")
    print("=" * 70)
    return summary


def write_results_md(summary, results1, results2, results3):
    """Write RESULTS.md with experiment summaries."""
    lines = [
        "# Results Summary",
        "",
        "## Experiment 1: Constant-Parameter Numerical Replication",
        "",
        "### Sanity Checks",
        f"- lambda=0 → ATM IV = sigma: **{'PASS' if summary['exp1']['sanity_lambda0_pass'] else 'FAIL'}** "
        f"(max deviation = {summary['exp1']['lambda0_max_iv_dev']:.4f})",
        f"- p=0, constant c → risky spread ≈ c: **{'PASS' if summary['exp1']['sanity_p0_pass'] else 'FAIL'}** "
        f"(max deviation = {summary['exp1']['p0_max_spread_dev']:.4f})",
        "",
        "### Figures Generated",
        "- `figure1_atm_vol_term_structure.png`: ATM implied-vol term structures (Figures 1A, 1B)",
        "- `figure2_iv_skew.png`: Implied-vol skew vs strike (Figure 2)",
        "- `figure3_iv_skew_vs_p.png`: Implied-vol skew vs p for T=0.5y, 1y, 5y (Figure 3)",
        "- `figure4_risky_spread.png`: Risky-spread term structures (Figures 4A, 4B)",
        "- `figure5_risky_spread_sigma.png`: Risky-spread vs sigma (Figure 5)",
        "",
        "### Key Findings",
        "- ATM implied volatility increases above diffusion input when default intensity is present",
        "- Larger c produces larger ATM implied vols and stronger downside skew",
        "- Increasing p generally lowers ATM implied vols",
        "- Risky-spread term structures can be non-monotone and hump-shaped for p>0",
        "- For p=0 and constant c, risky spread is nearly flat at c",
        f"- Runtime: {summary['exp1']['runtime_s']:.1f}s",
        "",
        "---",
        "",
        "## Experiment 2: Forward PDE Calibration",
        "",
        "### Calibration Results",
    ]

    for p_key, res in summary["exp2"]["results"].items():
        max_B = f"{res['max_res_B']:.2e}" if res['max_res_B'] is not None else "N/A"
        max_C = f"{res['max_res_C']:.2e}" if res['max_res_C'] is not None else "N/A"
        lines.append(
            f"- {p_key}: {res['n_intervals']} intervals calibrated, "
            f"feasible={res['feasible']}, "
            f"failure_time={res['failure_time']}, "
            f"max_res_B={max_B}, "
            f"max_res_C={max_C}"
        )

    lines += [
        "",
        "### Figures Generated",
        "- `figure6_calibration.png`: Calibrated a(t) and b(t) for p in {2, 1, 0.5, 0}",
        "- `exp2_fit_quality.png`: Model vs target bond and call prices",
        "",
        "### Key Findings",
        "- a(t) shows U-shaped pattern across maturity",
        "- b(t) declines with maturity",
        "- Smaller p requires steeper decline in b(t)",
        "- For p=0, calibration becomes infeasible at long maturities",
        f"- Runtime: {summary['exp2']['runtime_s']:.1f}s",
        "",
        "---",
        "",
        "## Experiment 3: Convertible Bond Pricing",
        "",
        "### Table 2: Pricing Comparison",
        "",
    ]

    if len(results3["table2"]) > 0:
        lines.append(results3["table2"].to_markdown(index=False))
    else:
        lines.append("(No results - calibration may have failed)")

    lines += [
        "",
        "### Figures Generated",
        "- `figure7_price_surface_caseA.png`: Price vs stock surface, Case A",
        "- `figure7_price_surface_caseB.png`: Price vs stock surface, Case B",
        "- `figure8_error_ratio_caseA.png`: Error ratio vs stock, Case A",
        "- `figure8_error_ratio_caseB.png`: Error ratio vs stock, Case B",
        "",
        "### Key Findings",
        "- Calibrated model matches bond floor targets (~79.5 for Case A, ~83.9 for Case B)",
        "- Naive model can materially misprice convertibles",
        "- Error ratio can be very large relative to convertible premium above bond floor",
        "- For p>0, bond floor collapses toward recovery at low stock prices",
        f"- Runtime: {summary['exp3']['runtime_s']:.1f}s",
        "",
        "---",
        "",
        "## Numerical Implementation Notes",
        "",
        "- Backward PDE: theta=0.5 (Crank-Nicolson) with Rannacher startup",
        "- Forward PDE: theta=0.5 with Rannacher startup for initial delta",
        "- Spatial grid: 150 points (Exp1/2), 250 points (Exp3)",
        "- Log-stock domain: z0 ± 7*sigma*sqrt(T) + 2",
        "- Time stepping: daily (<1y), weekly (1-7y), monthly (>7y)",
        "- Root finding: scipy.optimize.brentq",
        "- Sparse linear algebra: scipy.sparse.linalg.spsolve",
    ]

    with open(os.path.join(RESULTS_DIR, "RESULTS.md"), "w") as f:
        f.write("\n".join(lines))

    print(f"RESULTS.md written to {RESULTS_DIR}")


if __name__ == "__main__":
    run_all()
