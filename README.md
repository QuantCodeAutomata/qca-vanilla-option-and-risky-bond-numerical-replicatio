# Vanilla Option and Risky Bond Numerical Replication

Numerical replication of a reduced-form defaultable equity model for pricing
vanilla options, risky bonds, and convertible bonds.

## Overview

This repository implements three experiments from the paper on constant-parameter
reduced-form jump-to-default stock models:

1. **Exp 1**: Constant-parameter numerical effects (Figures 1–5)
2. **Exp 2**: Joint calibration via forward Fokker-Planck PDE (Figure 6)
3. **Exp 3**: Convertible bond pricing under calibrated model (Table 2, Figures 7–8)

## Model

Under the risk-neutral measure:
```
dS/S = (r - q + λ) dt + σ dW - dN
```
where N is a Cox process with intensity `λ(t,S) = a(t)·(S₀/S)^p` and the stock
jumps to zero at default.

## Repository Structure

```
├── data/               # Data directory (no external data needed)
├── src/                # Core implementation
│   ├── model.py        # Default intensity and discount functions
│   ├── black_scholes.py# BS pricing and implied-vol inversion
│   ├── pde_backward.py # Backward PDE solver (options, risky bonds)
│   ├── forward_pde.py  # Forward Fokker-Planck PDE solver
│   ├── calibration.py  # Interval-by-interval calibration
│   └── pde_convertible.py # Convertible bond backward PDE
├── exp/                # Experiment scripts
│   ├── exp1_constant_params.py
│   ├── exp2_calibration.py
│   ├── exp3_convertible.py
│   └── run_all.py      # Master runner
├── tests/              # pytest tests
├── results/            # Output figures, CSVs, RESULTS.md
└── README.md
```

## Installation

```bash
pip install -r requirements.txt
```

## Running Experiments

```bash
# Run all experiments
python exp/run_all.py

# Run individual experiments
python exp/exp1_constant_params.py
python exp/exp2_calibration.py
python exp/exp3_convertible.py
```

## Running Tests

```bash
pytest tests/ -v
```

## Key Parameters

| Parameter | Value |
|-----------|-------|
| Risk-free rate r | 4% |
| Dividend yield q | 2% |
| Initial stock S₀ | 50 |
| Diffusion vol σ | 30% (baseline) |
| Intensity λ(S) | c·(S₀/S)^p |

## Numerical Methods

- **Backward PDE**: Crank-Nicolson (θ=0.5) with Rannacher startup
- **Forward PDE**: Crank-Nicolson with Rannacher startup for initial delta
- **Root finding**: `scipy.optimize.brentq`
- **Sparse solvers**: `scipy.sparse.linalg.spsolve`
- **Spatial grid**: 150 points (Exp1/2), 250 points (Exp3)
- **Time stepping**: Daily (<1y), weekly (1–7y), monthly (>7y)

## Results

See [results/RESULTS.md](results/RESULTS.md) for detailed findings.
