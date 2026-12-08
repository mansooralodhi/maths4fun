# Algorithmic Differentiation

This package is a learning project for automatic differentiation (AD): computing
derivatives by propagating derivative information through the operations that
evaluate a function.

## Start here

- Read the conceptual [user guide](./USER_GUIDE.md) for the learning sequence
  and worked example.
- Use the [user manual](./USER_MANUAL.md) as a reference for APIs, commands,
  dependencies, and current limitations.

The recommended progression is dual numbers and forward mode, finite-difference
checks, reverse-mode graph tracing, then the experimental AST transformation
work.

## Quick start

From the repository root, run the scalar forward-mode example:

```powershell
python -m algDiff.operatorOverloading.tangent_mode.main
```

It evaluates \(f(x,y)=x^2y+\sin(y)\) at \((2,3)\), displays the forward-mode
gradient, compares it with the analytical gradient, and checks one partial
derivative using a finite difference.

## Main areas

- [`operatorOverloading/tangent_mode/`](./operatorOverloading/tangent_mode)
  — dual numbers and forward-mode differentiation.
- [`operatorOverloading/adjoint_mode/`](./operatorOverloading/adjoint_mode)
  — computation graphs and reverse-mode adjoints.
- [`operatorOverloading/verify_grad.py`](./operatorOverloading/verify_grad.py)
  — finite-difference checks for AD results.
- [`abstractSyntaxTree/`](./abstractSyntaxTree)
  — AST parsing and a limited educational tangent-mode transformer.

Run the focused tests from the repository root:

```powershell
python -m unittest discover -s tests -p "test_algorithmic_differentiation.py" -v
```
