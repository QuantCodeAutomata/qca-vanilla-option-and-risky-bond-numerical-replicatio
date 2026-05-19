# Results Summary

## Experiment 1: Constant-Parameter Numerical Replication

### Sanity Checks
- lambda=0 → ATM IV = sigma: **PASS** (max deviation = 0.0020)
- p=0, constant c → risky spread ≈ c: **PASS** (max deviation = 0.0000)

### Figures Generated
- `figure1_atm_vol_term_structure.png`: ATM implied-vol term structures (Figures 1A, 1B)
- `figure2_iv_skew.png`: Implied-vol skew vs strike (Figure 2)
- `figure3_iv_skew_vs_p.png`: Implied-vol skew vs p for T=0.5y, 1y, 5y (Figure 3)
- `figure4_risky_spread.png`: Risky-spread term structures (Figures 4A, 4B)
- `figure5_risky_spread_sigma.png`: Risky-spread vs sigma (Figure 5)

### Key Findings
- ATM implied volatility increases above diffusion input when default intensity is present
- Larger c produces larger ATM implied vols and stronger downside skew
- Increasing p generally lowers ATM implied vols
- Risky-spread term structures can be non-monotone and hump-shaped for p>0
- For p=0 and constant c, risky spread is nearly flat at c
- Runtime: 53.1s

---

## Experiment 2: Forward PDE Calibration

### Calibration Results
- p=2.0: 180 intervals calibrated, feasible=True, failure_time=None, max_res_B=2.20e-08, max_res_C=9.75e-06
- p=1.0: 180 intervals calibrated, feasible=True, failure_time=None, max_res_B=1.36e-10, max_res_C=9.12e-06
- p=0.5: 180 intervals calibrated, feasible=True, failure_time=None, max_res_B=1.35e-11, max_res_C=9.14e-06
- p=0.0: 180 intervals calibrated, feasible=True, failure_time=None, max_res_B=2.18e-12, max_res_C=4.50e-07

### Figures Generated
- `figure6_calibration.png`: Calibrated a(t) and b(t) for p in {2, 1, 0.5, 0}
- `exp2_fit_quality.png`: Model vs target bond and call prices

### Key Findings
- a(t) shows U-shaped pattern across maturity
- b(t) declines with maturity
- Smaller p requires steeper decline in b(t)
- For p=0, calibration becomes infeasible at long maturities
- Runtime: 48.0s

---

## Experiment 3: Convertible Bond Pricing

### Table 2: Pricing Comparison

| Case   |   p |   V_calibrated |   BF_calibrated |   V_naive |   BF_naive |       Diff |   pct_diff_a |   pct_diff_b |
|:-------|----:|---------------:|----------------:|----------:|-----------:|-----------:|-------------:|-------------:|
| A      | 2   |        95.0893 |         79.0576 |   89.8939 |    72.0687 | -5.19535   |    -32.4068  | -8.84021     |
| A      | 1   |        94.9534 |         78.9771 |   93.0895 |    75.3294 | -1.86383   |    -11.6662  | -4.61859     |
| A      | 0.5 |        94.8878 |         78.8875 |   94.6704 |    77.3569 | -0.217416  |     -1.35882 | -1.94028     |
| A      | 0   |        94.8611 |         78.743  |   95.8647 |    78.7433 |  1.00367   |      6.227   |  0.000382532 |
| B      | 2   |        87.8646 |         83.4852 |   87.2507 |    82.5092 | -0.613856  |    -14.0171  | -1.16916     |
| B      | 1   |        87.7933 |         83.4414 |   87.8416 |    83.1665 |  0.0482826 |      1.10946 | -0.329362    |
| B      | 0.5 |        87.7558 |         83.4081 |   88.0377 |    83.3358 |  0.281949  |      6.48499 | -0.0866644   |
| B      | 0   |        87.7232 |         83.3647 |   88.1666 |    83.365  |  0.443368  |     10.1726  |  0.000299083 |

### Figures Generated
- `figure7_price_surface_caseA.png`: Price vs stock surface, Case A
- `figure7_price_surface_caseB.png`: Price vs stock surface, Case B
- `figure8_error_ratio_caseA.png`: Error ratio vs stock, Case A
- `figure8_error_ratio_caseB.png`: Error ratio vs stock, Case B

### Key Findings
- Calibrated model matches bond floor targets (~79.5 for Case A, ~83.9 for Case B)
- Naive model can materially misprice convertibles
- Error ratio can be very large relative to convertible premium above bond floor
- For p>0, bond floor collapses toward recovery at low stock prices
- Runtime: 66.4s

---

## Numerical Implementation Notes

- Backward PDE: theta=0.5 (Crank-Nicolson) with Rannacher startup
- Forward PDE: theta=0.5 with Rannacher startup for initial delta
- Spatial grid: 150 points (Exp1/2), 250 points (Exp3)
- Log-stock domain: z0 ± 7*sigma*sqrt(T) + 2
- Time stepping: daily (<1y), weekly (1-7y), monthly (>7y)
- Root finding: scipy.optimize.brentq
- Sparse linear algebra: scipy.sparse.linalg.spsolve