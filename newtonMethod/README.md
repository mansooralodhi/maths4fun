# Newton's Method

This package contains a teaching implementation of Newton's method for root
finding and one-dimensional optimization. It records each iteration, reports
why it stopped, and optionally plots tangent and convergence information.

## Run

From the repository root:

```powershell
python -m newtonMethod.demo root --example square_root --x0 -20
python -m newtonMethod.demo minimum --x0 -20
python -m newtonMethod.demo compare --example cubic
```

The mode defaults to `root`, so this also runs the root example:

```powershell
python -m newtonMethod.demo --example square_root --x0 -20 --no-plot
```

Use `--no-plot` for a text-only run. Plotting requires Matplotlib and NumPy.

## Modules

- [`core.py`](./core.py) — Reusable root solver and Newton minimization
  implementation; records iteration values and stop reasons.
- [`demo.py`](./demo.py) — Command-line examples for root finding,
  minimization, and comparing starting points.
- [`plotting.py`](./plotting.py) — Tangent-line, residual, step-size, and
  starting-point comparison plots.
