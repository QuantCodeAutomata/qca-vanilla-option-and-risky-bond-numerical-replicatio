# Repository Knowledge Base

## Project Overview
Numerical replication of a reduced-form defaultable equity model for pricing
vanilla options, risky bonds, and convertible bonds.

## Key Architecture
- `src/model.py`: Default intensity λ(S) = c*(S0/S)^p and discount utilities
- `src/black_scholes.py`: BS pricing + implied-vol inversion via brentq
- `src/pde_backward.py`: Backward PDE (options, risky bonds) in log-stock space
- `src/forward_pde.py`: Forward Fokker-Planck PDE for state-price density
- `src/calibration.py`: Interval-by-interval alternating root-search calibration
- `src/pde_convertible.py`: Convertible bond backward PDE with event handling

## Numerical Conventions
- Log-stock grid: z = ln(S), uniform, N_z=150 (Exp1/2) or 250 (Exp3)
- Domain: z0 ± 7*sigma*sqrt(T) + 2 (convergence-tested)
- Time stepping: daily (<1y), weekly (1-7y), monthly (>7y) per paper
- Theta scheme: θ=0.5 (Crank-Nicolson) with Rannacher startup (n=2-4 steps)
- Boundary conditions: Dirichlet (0 at low S, asymptotic at high S)

## Model PDE (Backward)
v_t + L v = -λ*R_V
L v = (r-q+λ-0.5σ²)v_z + 0.5σ²v_zz - (r+λ)v

## Model PDE (Forward)
dp/dT = -d/dy[H*p] + 0.5*b²*d²p/dy² - (r+λ)*p
H = r - q + λ - 0.5*b²

## Calibration Algorithm
1. For each monthly interval [T_i, T_{i+1}]:
   a. Fix a_i, solve for b_i to match ATM call price (brentq)
   b. Fix b_i, solve for a_i to match risky bond price (brentq)
   c. Repeat until both residuals < tol (typically 2-3 alternations)

## Known Issues / Notes
- For p=0, calibration becomes infeasible at long maturities (~12y)
- Rannacher startup (n=4) important for forward PDE with initial delta
- Density clipped to ≥0 after each forward step to prevent numerical noise
- Convertible event ordering: coupon → put floor → call cap → conversion max

## Test Coverage
- test_model.py: intensity functions, discount, forward price
- test_black_scholes.py: BS pricing, IV inversion, put-call parity
- test_pde_backward.py: grid, operator, lambda=0 BS check, p=0 spread check
- test_forward_pde.py: density init, mass conservation, bond/call from density
- test_calibration.py: targets, calibration convergence
- test_pde_convertible.py: bond floor, convertible ≥ floor, recovery, callable
