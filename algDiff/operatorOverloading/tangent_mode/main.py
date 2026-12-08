"""Forward-mode differentiation built from dual numbers."""

from functools import wraps
import math
from typing import Callable, Sequence

from algDiff.operatorOverloading.tangent_mode.dualNumber import (
    DualNumber,
)


def directional_derivative(
    function: Callable,
) -> Callable[[Sequence[int], Sequence[float]], float]:
    """Return a function that evaluates a derivative in a 0/1 seed direction."""
    @wraps(function)
    def wrapper(wrt_arg: Sequence[int], args: Sequence[float]) -> float:
        if len(wrt_arg) != len(args):
            raise ValueError("wrt_arg and args must have the same length.")
        if any(seed not in (0, 1) for seed in wrt_arg):
            raise ValueError("Each derivative seed must be 0 or 1.")

        dual_args = [
            DualNumber(value, seed)
            for value, seed in zip(args, wrt_arg)
        ]
        result = function(*dual_args)
        return result.tangent if isinstance(result, DualNumber) else 0

    return wrapper


def gradient_vector(function: Callable) -> Callable[[Sequence[float]], list]:
    """Compute each partial derivative by seeding one input at a time."""
    derivative = directional_derivative(function)

    @wraps(function)
    def wrapper(args: Sequence[float]) -> list:
        gradient = []
        for index in range(len(args)):
            seed = [1 if index == i else 0 for i in range(len(args))]
            gradient.append(derivative(seed, args))
        return gradient

    return wrapper


def total_derivative(function: Callable) -> Callable[[Sequence[float]], float]:
    """Return the all-ones directional derivative (the sum of partials)."""
    gradient = gradient_vector(function)

    @wraps(function)
    def wrapper(args: Sequence[float]) -> float:
        return sum(gradient(args))

    return wrapper


if __name__ == "__main__":
    from algDiff.operatorOverloading.tangent_mode.ops import (
        sin,
    )
    from algDiff.operatorOverloading.verify_grad import (
        forward_difference,
    )

    def example(x, y):
        return x * x * y + sin(y)

    point = [2.0, 3.0]
    exact_gradient = [
        2 * point[0] * point[1],
        point[0] ** 2 + math.cos(point[1]),
    ]
    ad_gradient = gradient_vector(example)(point)
    dual_value = example(
        DualNumber(point[0], 0),
        DualNumber(point[1], 0),
    ).primal

    print("Example: f(x, y) = x^2*y + sin(y), at (2, 3)")
    print(f"Function value: {dual_value:.8f}")
    print(f"Forward-mode gradient: {ad_gradient}")
    print(f"Analytical gradient:   {exact_gradient}")
    print(
        "Finite-difference check for df/dx:",
        forward_difference(example, point, [1, 0])["derivative"],
    )
    print(
        "Directional derivative for direction (1, 1):",
        directional_derivative(example)([1, 1], point),
    )
