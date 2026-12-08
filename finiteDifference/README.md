# Finite Difference Lessons

This folder contains short Python demonstrations and a theory guide for
understanding finite differences.

Start with [`THEORY.md`](./THEORY.md) for the formulas, error behavior, and
conceptual background. Then use the scripts below to see each idea in action.

## What each file does

- [`core.py`](./core.py) — Dependency-free numerical helpers:
  `finite_difference` computes forward, backward, or centered estimates;
  `newton_trace` runs Newton's method using either an exact derivative or a
  centered finite-difference estimate. It also defines the iteration and
  result data structures.
- [`secant_tangent.py`](./secant_tangent.py) — Plots secant lines for
  \(f(x)=x^3\) at several step sizes alongside the exact tangent, showing how
  the secant slope approaches the derivative.
- [`errorAnalysis.py`](./errorAnalysis.py) — Compares forward and centered
  derivative errors for \(\sin(x)\), then illustrates how a high-frequency
  measurement-noise model is amplified as the step shrinks.
- [`nonsmoothExample.py`](./nonsmoothExample.py) — Evaluates the three
  difference methods at the corner of \(f(x)=|x|\), where no derivative
  exists, and plots the function. The different values are one-sided slopes
  and a symmetric average—not a failure of the formulas.
- [`newtonComparison.py`](./newtonComparison.py) — Compares Newton iteration
  using an exact slope and a centered finite-difference slope; prints the
  iterates and plots the residuals.
- [`exercises.py`](./exercises.py) — Prompts you to predict the results of
  derivative and step-size comparisons, then prints values to check your
  reasoning.
- [`THEORY.md`](./THEORY.md) — Derives the finite-difference formulas and
  explains truncation error, round-off, noise, non-smooth points, and the
  connection to Newton's method.
- [`__init__.py`](./__init__.py) — Lists the intended public helpers and
  result types for the package.

## Running the examples

Run the examples from the repository root as Python modules:

```powershell
cd finiteDifference
python secant_tangent.py
python errorAnalysis.py
python nonsmoothExample.py
python newtonComparison.py
python exercises.py
```

The numerical helpers use only Python's standard library. The plotting
examples require Matplotlib. The exercises script waits for Enter so you can
make predictions before viewing the results.

Run the focused automated tests from the repository root:

```powershell
python -m unittest discover -s tests -p "test_finite_difference_lessons.py" -v
```
