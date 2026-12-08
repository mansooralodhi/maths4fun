# Finite Differences: Theory and Intuition

## 1. Derivatives from nearby values

The derivative \(f'(x)\) is the instantaneous rate of change of \(f\) at \(x\).
Geometrically, it is the slope of the tangent line. A finite difference
approximates that slope using function values at points separated by a finite
step \(h\).

### Forward difference

\[
D_+ f(x) = \frac{f(x+h)-f(x)}{h}.
\]

This is the slope of the secant joining \((x,f(x))\) and \((x+h,f(x+h))\).

### Backward difference

\[
D_- f(x) = \frac{f(x)-f(x-h)}{h}.
\]

This uses the secant joining \((x-h,f(x-h))\) and \((x,f(x))\).

### Centered difference

\[
D_0 f(x) = \frac{f(x+h)-f(x-h)}{2h}.
\]

This uses values on both sides of \(x\). When the function is smooth, it
usually gives a more accurate estimate for the same \(h\).

As \(h\) shrinks, the secant line approaches the tangent line, provided the
derivative exists. Run `secant_tangent.py` to see this geometrically.

## 2. Why the centered estimate is usually more accurate

Taylor expansion around \(x\) gives

\[
f(x+h) = f(x) + hf'(x) + \frac{h^2}{2}f''(x)
           + \frac{h^3}{6}f'''(x) + \cdots.
\]

Subtracting \(f(x)\) and dividing by \(h\) gives

\[
D_+f(x) = f'(x) + \frac{h}{2}f''(x) + O(h^2).
\]

So the forward difference has first-order truncation error, \(O(h)\). A
similar expansion gives the same order for the backward difference.

For the centered difference, subtract the expansions at \(x+h\) and \(x-h\).
Even powers cancel:

\[
D_0f(x) = f'(x) + \frac{h^2}{6}f'''(x) + O(h^4).
\]

Its truncation error is second order, \(O(h^2)\). On a log-log graph of error
versus \(h\), the expected slopes are approximately 1 for forward difference
and 2 for centered difference while truncation error dominates.

## 3. Choosing a step size

Making \(h\) smaller reduces truncation error only up to a point. For very
small \(h\), the values \(f(x+h)\) and \(f(x-h)\) become nearly equal.
Floating-point subtraction loses significant digits, and round-off error can
grow.

The total error therefore reflects two competing effects:

- **Truncation error:** often decreases as \(h\) decreases.
- **Round-off error:** can increase as \(h\) decreases.

There is no universally best \(h\). It depends on the function, the size of
\(x\), the derivative stencil, and numeric precision. Machine epsilon is not
a general-purpose step size.

## 4. Measurement noise

If measured function values contain errors of size roughly \(\delta\), a
finite-difference quotient divides the difference of those errors by \(h\).
As \(h\) gets very small, the noise contribution can grow roughly like
\(\delta/h\). This is why noisy measurements often call for a larger step,
averaging, or a fitted local model rather than ever-smaller steps.

The error-analysis example adds a small high-frequency perturbation to a
smooth function to illustrate the effect.

## 5. Smoothness matters

Finite-difference formulas approximate derivatives under smoothness
assumptions. At a corner, the derivative may not exist. For \(f(x)=|x|\) at
\(x=0\), the left slope is \(-1\) and the right slope is \(+1\). The centered
difference returns zero because those sides cancel, but zero is not the
derivative: there is no derivative at the corner.

At boundaries where values are available on only one side, a forward or
backward stencil may be necessary. Always check the function's behavior and
the meaning of the approximation.

## 6. Connection to Newton's method

Finite differences estimate a derivative; Newton's method is an iterative
root-finding algorithm that uses one:

\[
x_{k+1}=x_k-\frac{f(x_k)}{f'(x_k)}.
\]

Replacing \(f'(x_k)\) with a finite-difference estimate introduces slope
error, which may change the iterates or slow convergence. The Newton example
compares exact and centered-difference slopes on the same root-finding
problem.

## Exercises

1. Before running `error_analysis.py`, predict which estimate will be more
   accurate for a smooth function at a fixed \(h\): forward or centered.
2. Find the step size that gives the smallest observed error. Does it remain
   the best choice if you change \(x\), the function, or add noise?
3. Explain why the centered difference of \(|x|\) at zero is zero even though
   the derivative does not exist.
4. Compare Newton's iterates using exact and finite-difference derivatives.
   How does changing the derivative step affect the result?
