from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np

from .core import NewtonResult


def plot_tangent_iteration(
    function,
    derivative,
    result: NewtonResult,
    step_index: int = 0,
):
    """Plot the function and tangent used in one selected Newton step."""
    if not result.steps:
        raise ValueError("The result contains no iteration steps.")

    step = result.steps[step_index]
    x = step.x
    span = max(4.0, abs(x) * 0.5)
    xs = np.linspace(x - span, x + span, 400)
    ys = np.asarray([function(value) for value in xs])

    if step.next_x is None or step.derivative is None:
        raise ValueError("The selected step does not contain an update.")

    tangent = np.asarray([
        step.f_x + step.derivative * (value - x)
        for value in xs
    ])

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(xs, ys, color="green", label="f(x)")
    ax.plot(xs, tangent, color="blue", linestyle="--", label="Tangent")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.axvline(x, color="gray", linestyle=":", label=f"x{k_step_label(step.k)}")
    ax.scatter([step.next_x], [0], color="red", zorder=3,
               label="Next approximation")
    ax.set_title(
        f"Newton iteration k={step.k}: "
        f"x_{step.k} = {x:.6g}, f(x_{step.k}) = {step.f_x:.6g}"
    )
    ax.set_xlabel("x")
    ax.set_ylabel("f(x)")
    ax.grid(True)
    ax.legend()

    formula = (
        f"Tangent: y = f(x_k) + f'(x_k)(x - x_k)\n"
        f"x_(k+1) = x_k - f(x_k)/f'(x_k) = {step.next_x:.6g}"
    )
    ax.text(
        0.02, 0.03, formula, transform=ax.transAxes,
        bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.9},
    )
    return fig


def k_step_label(k: int) -> str:
    return f"_k={k}"


def plot_convergence(result: NewtonResult):
    """Plot residual and step size for one run."""
    with_update = [step for step in result.steps if step.next_x is not None]
    iterations = [step.k for step in with_update]
    residuals = [abs(step.f_x) for step in with_update]
    step_sizes = [step.step_size for step in with_update]

    fig, (residual_ax, step_ax) = plt.subplots(
        2, 1, figsize=(9, 7), sharex=True
    )
    residual_ax.plot(iterations, residuals, marker="o")
    residual_ax.set_yscale("log")
    residual_ax.set_ylabel("|f(x_k)|")
    residual_ax.set_title(
        f"{result.function_name}: convergence from x_0 = {result.initial_x}"
    )
    residual_ax.grid(True)

    step_ax.plot(iterations, step_sizes, marker="o", color="orange")
    step_ax.set_yscale("log")
    step_ax.set_xlabel("Iteration k")
    step_ax.set_ylabel("|x_(k+1) - x_k|")
    step_ax.grid(True)

    fig.tight_layout()
    return fig


def plot_start_comparison(
    function,
    derivative,
    initial_points: Iterable[float],
):
    """Compare Newton convergence for several starting points."""
    from .core import NewtonRootSolver

    solver = NewtonRootSolver(
        function, derivative, tolerance=1e-8, max_iterations=40,
        function_name="f",
    )
    fig, ax = plt.subplots(figsize=(9, 5))

    for initial_x in initial_points:
        result = solver.solve(float(initial_x))
        residuals = [abs(step.f_x) for step in result.steps]
        ax.plot(
            [step.k for step in result.steps],
            residuals,
            marker="o",
            label=f"x0={initial_x:g} -> {result.final_x:.6g}",
        )

    ax.set_yscale("log")
    ax.set_xlabel("Iteration k")
    ax.set_ylabel("|f(x_k)|")
    ax.set_title("Sensitivity to the initial guess")
    ax.grid(True)
    ax.legend()
    fig.tight_layout()
    return fig
