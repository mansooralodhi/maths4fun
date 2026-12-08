# Newton's Method

This module teaches Newton's method for finding roots and stationary points.
It records each iteration, reports why a run stopped, and can plot tangent
steps and convergence behavior.

## Core concepts

### Finding a root

The root-finding problem is to find an $x$ for which $f(x)=0$. Near the
current estimate $x_k$, approximate $f$ by its tangent line:

$$
f(x) \approx f(x_k) + f'(x_k)(x-x_k).
$$

Set this linear approximation to zero and solve for its $x$-intercept. This
gives Newton's update:

$$
x_{k+1}=x_k-\frac{f(x_k)}{f'(x_k)}.
$$

Repeat the update using each new estimate until the function value is close
enough to zero. Geometrically, each step follows the tangent at the current
point to where it meets the $x$-axis.

For example, finding $\sqrt{2}$ is equivalent to solving $f(x)=x^2-2=0$.
Starting at $x_0=1.5$ gives estimates $1.4167$, $1.4142$, and then
$1.4142\ldots$.

### Finding a minimum or maximum

A differentiable function can have a local extremum where its first
derivative is zero. Apply Newton's method to $f'(x)=0$ to get:

$$
x_{k+1}=x_k-\frac{f'(x_k)}{f''(x_k)}.
$$

This finds a stationary point, which may be a minimum, maximum, or neither.
In one dimension, a positive second derivative at the stationary point
indicates a local minimum; a negative one indicates a local maximum. The
included demo uses this check for its quadratic example.

### Convergence and limitations

Newton's method can converge very quickly when the function is smooth, the
root is simple (with nonzero derivative), and the starting estimate is close
enough. It is not guaranteed to converge from every starting point. A zero
derivative, a poor starting estimate, or a step into a non-finite value can
stop the iteration or send it away from the desired root.

The solver records each estimate, function value, derivative, next step, and
stop reason so you can inspect these behaviors rather than seeing only a
final answer.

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

- [`core.py`](./core.py) — Root solver and Newton minimization implementation,
  including the iteration and result data structures.
- [`demo.py`](./demo.py) — Command-line examples for root finding,
  minimization, and comparing starting points.
- [`plotting.py`](./plotting.py) — Tangent-line, residual, step-size, and
  starting-point comparison plots.

Run the focused tests from the repository root:

```powershell
python -m unittest discover -s tests -p "test_newton_method_interactive.py" -v
```
