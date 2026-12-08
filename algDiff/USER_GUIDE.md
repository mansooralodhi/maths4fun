# User Guide: Learning Algorithmic Differentiation

## What AD does

Ordinary program execution evaluates a function and returns its value. AD
executes the same operations while carrying derivative information along with
those values. This makes AD different from:

- **Symbolic differentiation**, which manipulates mathematical expressions.
- **Finite differences**, which estimate slopes from nearby function values.

Finite differences are still useful as an independent, approximate check of
an AD result.

## A shared example

The examples use

\[
f(x,y)=x^2y+\sin(y).
\]

By hand, the partial derivatives are

\[
\frac{\partial f}{\partial x}=2xy,
\qquad
\frac{\partial f}{\partial y}=x^2+\cos(y).
\]

At \((x,y)=(2,3)\), the function value is \(12+\sin(3)\), and its gradient is
\((12,\ 4+\cos(3))\). Keeping one function and one point across the examples
makes the different AD strategies easier to compare.

## 1. Forward mode: carry a tangent

A dual number stores a pair:

\[
\text{Dual}(a,\dot a)
\]

where \(a\) is the ordinary value (the **primal**) and \(\dot a\) is its
derivative in a chosen direction (the **tangent**).

For multiplication, the product rule is applied to the pair:

\[
(a,\dot a)(b,\dot b)=(ab,\ \dot a b+a\dot b).
\]

To find \(\partial f/\partial x\), seed \(x\) with tangent 1 and \(y\) with
tangent 0. To find \(\partial f/\partial y\), reverse those seeds. The
implementation is in [`dualNumber.py`](./operatorOverloading/tangent_mode/dualNumber.py);
`sin` and `cos` propagate their derivatives in [`ops.py`](./operatorOverloading/tangent_mode/ops.py).

Run the complete walkthrough:

```powershell
python -m algDiff.operatorOverloading.tangent_mode.main
```

The output compares the AD gradient to the hand-derived one and then checks
\(\partial f/\partial x\) using a finite difference.

### Reading the seed vectors

For input values `[x, y]`:

- `[1, 0]` asks for \(\partial f/\partial x\).
- `[0, 1]` asks for \(\partial f/\partial y\).
- `[1, 1]` asks for the directional derivative in direction \((1,1)\), which
  equals the sum of the two partial derivatives here.

`gradient_vector` runs a separate seeded forward pass for each input.
`total_derivative` is the sum of the gradient components, equivalently the
directional derivative in the all-ones direction; it is not a distinct
general-purpose derivative operator.

## 2. Verify with a finite difference

The helper in [`verify_grad.py`](./operatorOverloading/verify_grad.py)
computes a forward-difference approximation:

\[
\frac{f(\mathbf{x}+h\mathbf{v})-f(\mathbf{x})}{h},
\]

where \(\mathbf{v}\) is the 0/1 seed vector. A single 1 checks one partial
derivative; multiple ones check a combined direction. Because this is a
numerical approximation, the result depends on the step size \(h\) and may
show truncation or floating-point error.

## 3. Reverse mode: record, then propagate backward

Reverse mode first evaluates the function while recording a computation
graph. It then starts with output adjoint 1 and walks backward, applying the
chain rule to accumulate derivatives at input nodes.

Run the graph example:

```powershell
python -m algDiff.operatorOverloading.adjoint_mode.learning_example
```

This example uses the same \(f(x,y)\) and point as the forward-mode example.
Reverse mode is especially useful when a function has many inputs but one
scalar output, as in a loss function. The implementation uses NumPy and
currently supports a subset of graph operations; see the [user manual](./USER_MANUAL.md)
before applying it to other expressions.

## 4. Source transformation: an advanced prototype

The AST experiments parse source expressions into Python syntax trees. The
tangent-mode transformer constructs a primal expression and a tangent
expression for nested additions, subtractions, and multiplications. It is
useful for seeing how a compiler could transform code, but it does not yet
support general Python functions or syntax.

Run its small expression example:

```powershell
python -m algDiff.abstractSyntaxTree.tangentMode
```

Treat this as a constrained experiment, not a general-purpose AD tool.

## Suggested practice

1. Change the point `(2, 3)` and predict both partial derivatives by hand.
2. Try a different seed vector and identify the direction it represents.
3. Compare the finite-difference check at several step sizes.
4. Draw the operations in the reverse-mode example as a graph and annotate
   each backward contribution.
5. In the AST transformer, try an unsupported operation and inspect the
   explicit `NotImplementedError`.
