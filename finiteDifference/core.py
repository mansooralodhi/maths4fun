"""Small, dependency-free tools used by the finite-difference lessons."""

import math
from dataclasses import dataclass
from typing import Callable, Optional


ScalarFunction = Callable[[float], float]


@dataclass(frozen=True)
class NewtonIteration:
    k: int
    x: float
    f_x: float
    derivative: float


@dataclass(frozen=True)
class NewtonTrace:
    initial_x: float
    iterations: tuple[NewtonIteration, ...]
    final_x: float
    stop_reason: str


def _validate_step(h: float) -> float:
    step = float(h)
    if not math.isfinite(step) or step <= 0:
        raise ValueError("h must be a positive finite number.")
    return step


def finite_difference(
    function: ScalarFunction,
    x: float,
    h: float,
    method: str = "centered",
) -> float:
    """Estimate the first derivative with a forward, backward, or centered stencil."""
    step = _validate_step(h)
    if method == "forward":
        return (function(x + step) - function(x)) / step
    if method == "backward":
        return (function(x) - function(x - step)) / step
    if method == "centered":
        return (function(x + step) - function(x - step)) / (2 * step)
    raise ValueError("method must be 'forward', 'backward', or 'centered'.")


def newton_trace(
    function: ScalarFunction,
    initial_x: float,
    derivative: Optional[ScalarFunction] = None,
    derivative_step: float = 1e-4,
    tolerance: float = 1e-10,
    max_iterations: int = 50,
) -> NewtonTrace:
    """Run Newton's method with an exact or centered-difference derivative."""
    step = _validate_step(derivative_step)
    if tolerance <= 0 or not math.isfinite(tolerance):
        raise ValueError("tolerance must be a positive finite number.")
    if max_iterations < 0:
        raise ValueError("max_iterations must be non-negative.")

    x = float(initial_x)
    history = []
    for k in range(max_iterations + 1):
        f_x = float(function(x))
        slope = (
            float(derivative(x))
            if derivative is not None
            else finite_difference(function, x, step, method="centered")
        )
        history.append(NewtonIteration(k, x, f_x, slope))

        if not math.isfinite(f_x) or not math.isfinite(slope):
            return NewtonTrace(
                float(initial_x), tuple(history), x, "non_finite_value")
        if abs(f_x) <= tolerance:
            return NewtonTrace(
                float(initial_x), tuple(history), x, "root")
        if slope == 0:
            return NewtonTrace(
                float(initial_x), tuple(history), x, "zero_derivative")
        if k == max_iterations:
            break
        x -= f_x / slope

    return NewtonTrace(
        float(initial_x), tuple(history), x, "maximum_iterations"
    )
