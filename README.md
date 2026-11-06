# heat-pinn-vs-numerical

Solving the 1D heat equation with a Physics-Informed Neural Network (PINN), compared against a classical numerical solver and the exact analytical solution.

## Background

This project looks at an alternative to classical numerical methods (finite differences) for solving a partial differential equation (PDE). Instead of discretizing space and time, a neural network learns a continuous function `u(x, t)`. The network is constrained to satisfy the physical equation through a loss built from its own automatic derivatives (autograd).

The goal is not to replace classical solvers on this simple case, where they are far better. The aim is to understand how the method works, where it is strong, where it falls short, and to produce a rigorous comparison.

## Equation solved

1D heat equation:

```
∂u/∂t = α · ∂²u/∂x²,   x ∈ [0, L], t ∈ [0, T]
```

- Initial condition: `u(x, 0) = sin(πx)`
- Boundary conditions: `u(0, t) = u(L, t) = 0`
- Exact analytical solution: `u(x, t) = exp(-α·π²·t) · sin(πx)`

This closed form provides an objective check on the accuracy of both the PINN and the numerical solver.

## Method

- **PINN**: an `MLP` network (PyTorch, `Tanh` activations), trained in two phases (`Adam` followed by `L-BFGS` refinement). The loss combines the PDE residual (computed with automatic differentiation) and the initial/boundary conditions. The boundary conditions are *hard-coded* into the output architecture rather than enforced only through a penalty term.
- **Numerical reference**: method of lines (finite differences in space + `scipy.integrate.solve_ivp` in time).
- **Comparison**: relative L2 error against the exact solution, training time and inference time.

## Results

| Method | Relative L2 error | Time |
|---|---|---|
| PINN | ~4.5e-4 | ~196 s (training) |
| Finite differences (SciPy) | ~2.6e-4 | ~0.02 s |

On this simple case, the classical solver is more accurate and much faster. This is expected and is discussed in the report. The PINN becomes worthwhile mainly for complex geometries, PDEs with no simple classical solver, or cases with many repeated queries after a single training run, since inference is very fast once the PINN is trained.

## Installation

```bash
git clone https://github.com/<your-username>/heat-pinn-vs-numerical.git
cd heat-pinn-vs-numerical
pip install -r requirements.txt
```

## Usage

Open `heat_pinn.ipynb` and run it from top to bottom (Jupyter or Google Colab). The notebook:

1. Trains the PINN on the heat equation.
2. Computes the reference solution with finite differences.
3. Compares both approaches against the exact analytical solution.
4. Plots heat maps (exact solution, PINN prediction, absolute error) and the training convergence curve.

## Repository structure

```
heat-pinn-vs-numerical/
├── heat_pinn.ipynb       # Main notebook
├── requirements.txt      # Python dependencies
└── README.md
```

## Main dependencies

- `torch`
- `numpy`
- `scipy`
- `matplotlib`

## Limitations and future work

- Limited to a simple 1D geometry with a known analytical solution.
- No adaptive sampling of collocation points (a standard improvement is to concentrate points where the PDE residual is largest).
- Could be extended to a 2D case or a geometry without an analytical solution, for a test closer to a real-world use case.
