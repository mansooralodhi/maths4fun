# maths4fun

An educational project for exploring mathematical ideas through small,
runnable Python programs. The examples focus on how numerical methods work,
how approximations behave, and why algorithms sometimes fail.

## Topics and modules

| Module | What you can learn |
| --- | --- |
| [`newtonMethod/`](./newtonMethod/README.md) | Newton's method for root finding and one-dimensional optimization, with recorded iterations and visual demonstrations. |
| [`finiteDifference/`](./finiteDifference/README.md) | Forward, backward, and centered difference formulas; truncation error, round-off, noise, and non-smooth examples. |
| [`algDiff/`](./algDiff/README.md) | Algorithmic differentiation with forward mode, reverse-mode graph tracing, and an experimental AST transformer. |
| [`intervalArithmetic/`](./intervalArithmetic) | An experimental NumPy-based interval validation prototype. |
| [`utils/`](./utils) | Shared utility code used by the examples. |
| [`tests/`](./tests) | Automated tests for the teaching examples and numerical helpers. |

## Getting started

Run the Newton root-finding demonstration without plots:

```powershell
python -m newtonMethod.demo root --example square_root --x0 1.5 --no-plot
```

Run the forward-mode differentiation walkthrough:

```powershell
python -m algDiff.operatorOverloading.tangent_mode.main
```

For the finite-difference lessons, theory, and scripts, start with
[`finiteDifference/README.md`](./finiteDifference/README.md). The Newton and
algorithmic-differentiation guides have additional explanations and examples.

## Run the tests

From the repository root:

```powershell
python -m unittest discover -s tests -v
```

Python 3.10 or later is recommended. The core Newton, finite-difference, and
forward-mode examples use the standard library. Plotting examples require
Matplotlib; reverse-mode differentiation and interval arithmetic require
NumPy. Tests that need NumPy are skipped when it is unavailable.

## Suggested learning path

1. Read the finite-difference [theory guide](./finiteDifference/THEORY.md) and
   try its examples.
2. Study the geometric explanation and iterations in
   [Newton's method](./newtonMethod/README.md).
3. Follow the [algorithmic differentiation user guide](./algDiff/USER_GUIDE.md),
   then use its [manual](./algDiff/USER_MANUAL.md) as a reference.
