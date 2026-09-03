# Torus XOR experiments

Numerical experiments backing **§11** ("Numerical experiment: torus XOR and
comparison with a trained MLP") of

> **Yang–Mills–Higgs Classification: A Geometric Theory of Binary Labels on
> Non-Contractible Spaces**
> Catalin Vasii — <https://arxiv.org/abs/2607.00999>

Both scripts study a toy XOR-on-the-torus problem and contrast the framework's
closed-form geometric construction against a small MLP trained by gradient
descent. There is no package, no build, and no test suite — each file is run
directly to print results to the console and write figures to the current
directory.

## What the scripts do

- **`torus_experiment.py`** — the clean case: 4 exact data points. Builds the
  closed-form framework prediction
  `φ(α,β) = 2·cos(πα/L)·cos(πβ/L)` (covariantly harmonic on the
  double-Möbius bundle, decision boundary the exact cross `{α=L/2} ∪ {β=L/2}`),
  trains the MLP on the same four points, and numerically integrates the
  covariant Dirichlet energy over `T²` (512² Riemann sum) to verify the
  closed-form `E_min = 2π² ≈ 19.7392`.
  Emits `torus_xor_comparison.{pdf,png}` (Figure 11.1) and `mlp_loss.{pdf,png}`.

- **`torus_perturbation_experiment.py`** — the noisy case: 1000 Gaussian-
  perturbed points (~250 per centre, σ = 0.05·L, wrapped onto the torus),
  trained across 4 random seeds to show the MLP boundary stays seed-dependent
  and never recovers the canonical cross.
  Emits `torus_perturbed.{pdf,png}`.

Two further standalone scripts print supporting tables (console only, no
figures):

- **`t2_capacitance.py`** — Section 10: solves the covariant capacitance system
  `E_min = yᵀ K⁻¹ y` on `T²` for the regularised Matern kernel of
  `(Δ + κ²)^ν` in each of the four flat `Z₂`-bundle sectors, and checks that the
  double-Möbius bundle is strictly lowest-energy across `(ν, κ)` and rectangle
  geometries. Uses `numpy` only.
- **`lambda_scaling.py`** — Remark 8.5: a 1-D constrained matter minimisation
  along the geodesic joining the two labelled points, sweeping the instanton
  scale `λ` to locate the minimiser `λ*` and show `λ*/d ≈ 0.12` with a shallow
  well. Uses `numpy` and `scipy`.

Common setup (identical in both files): torus `T²` with side length `L = 2π`;
the four XOR centres `(L/4,L/4)=+1`, `(3L/4,L/4)=−1`, `(L/4,3L/4)=−1`,
`(3L/4,3L/4)=+1`; an MLP that is always `2-8-8-1` with tanh hidden activations,
linear output, MSE loss, and plain full-batch gradient descent (`lr = 0.05`,
20000 epochs) with hand-written forward/backprop in NumPy (no autograd
framework).

## Requirements

- Python 3.10+
- `numpy`, `matplotlib`, and `scipy` (pinned in `requirements.txt`). The torus
  scripts and `t2_capacitance.py` need only `numpy`/`matplotlib`; `scipy` is used
  solely by `lambda_scaling.py`.

The scripts use the headless `Agg` matplotlib backend (no window is opened) and
reconfigure stdout to UTF-8 so the Unicode in console output (π, σ, ∪, …) prints
correctly on the default Windows console.

## Install

```bash
python -m venv .venv
# Windows (PowerShell):   .\.venv\Scripts\Activate.ps1
# Linux / macOS:          source .venv/bin/activate
pip install -r requirements.txt
```

## Run

```bash
python torus_experiment.py
python torus_perturbation_experiment.py
python t2_capacitance.py
python lambda_scaling.py
```

Each script prints its numerical results to the console and writes its figures
as plain relative filenames into the current working directory.

## Outputs

| File | Produced by | Notes |
|------|-------------|-------|
| `torus_xor_comparison.{pdf,png}` | `torus_experiment.py` | Figure 11.1 |
| `mlp_loss.{pdf,png}` | `torus_experiment.py` | MLP training loss curve |
| `torus_perturbed.{pdf,png}` | `torus_perturbation_experiment.py` | per-seed MLP boundaries |
