from dataclasses import dataclass
from typing import Callable, Optional
import math


ScalarFunction = Callable[[float], float]


@dataclass(frozen=True)
class Step:
    k: int
    x: float
    f_x: float
    derivative: Optional[float] = None
    second_derivative: Optional[float] = None
    next_x: Optional[float] = None
    step_size: Optional[float] = None


@dataclass(frozen=True)
class NewtonResult:
    function_name: str
    initial_x: float
    steps: tuple[Step, ...]
    final_x: float
    stop_reason: str


class NewtonRootSolver:
    """Newton-Raphson solver that records every iteration."""

    def __init__(
        self,
        function: ScalarFunction,
        derivative: ScalarFunction,
        tolerance: float = 1e-8,
        max_iterations: int = 100,
        function_name: str = "f",
    ):
        self.function = function
        self.derivative = derivative
        self.tolerance = tolerance
        self.max_iterations = max_iterations
        self.function_name = function_name

    def solve(self, initial_x: float) -> NewtonResult:
        x = float(initial_x)
        steps: list[Step] = []

        for k in range(self.max_iterations + 1):
            f_x = float(self.function(x))
            derivative = float(self.derivative(x))
            step = Step(k=k, x=x, f_x=f_x, derivative=derivative)

            if not math.isfinite(f_x) or not math.isfinite(derivative):
                steps.append(step)
                return NewtonResult(
                    self.function_name, float(initial_x), tuple(steps),
                    x, "non_finite_value",
                )

            if abs(f_x) <= self.tolerance:
                steps.append(step)
                return NewtonResult(
                    self.function_name, float(initial_x), tuple(steps),
                    x, "root",
                )

            if abs(derivative) <= 2.220446049250313e-16:
                steps.append(step)
                return NewtonResult(
                    self.function_name, float(initial_x), tuple(steps),
                    x, "zero_derivative",
                )

            next_x = x - f_x / derivative
            step_size = abs(next_x - x)
            steps.append(Step(
                k=k,
                x=x,
                f_x=f_x,
                derivative=derivative,
                next_x=float(next_x),
                step_size=step_size,
            ))

            if step_size <= self.tolerance:
                if abs(float(self.function(next_x))) <= self.tolerance:
                    return NewtonResult(
                        self.function_name, float(initial_x),
                        tuple(steps), float(next_x), "root",
                    )

            x = float(next_x)

        return NewtonResult(
            self.function_name, float(initial_x), tuple(steps),
            x, "maximum_iterations",
        )


class NewtonMinimization:
    """Newton's method for an extremum, using f' and f''."""

    def __init__(
        self,
        function: ScalarFunction,
        derivative: ScalarFunction,
        second_derivative: ScalarFunction,
        tolerance: float = 1e-8,
        max_iterations: int = 100,
        function_name: str = "f",
    ):
        self.function = function
        self.derivative = derivative
        self.second_derivative = second_derivative
        self.tolerance = tolerance
        self.max_iterations = max_iterations
        self.function_name = function_name

    def solve(self, initial_x: float) -> NewtonResult:
        x = float(initial_x)
        steps: list[Step] = []

        for k in range(self.max_iterations + 1):
            f_x = float(self.function(x))
            derivative = float(self.derivative(x))
            second_derivative = float(self.second_derivative(x))
            step = Step(
                k=k,
                x=x,
                f_x=f_x,
                derivative=derivative,
                second_derivative=second_derivative,
            )

            if not all(
                math.isfinite(value)
                for value in (f_x, derivative, second_derivative)
            ):
                steps.append(step)
                return NewtonResult(
                    self.function_name, float(initial_x), tuple(steps),
                    x, "non_finite_value",
                )

            if abs(derivative) <= self.tolerance:
                steps.append(step)
                return NewtonResult(
                    self.function_name, float(initial_x), tuple(steps),
                    x, "stationary_point",
                )

            if abs(second_derivative) <= 2.220446049250313e-16:
                steps.append(step)
                return NewtonResult(
                    self.function_name, float(initial_x), tuple(steps),
                    x, "zero_second_derivative",
                )

            next_x = x - derivative / second_derivative
            step_size = abs(next_x - x)
            steps.append(Step(
                k=k,
                x=x,
                f_x=f_x,
                derivative=derivative,
                second_derivative=second_derivative,
                next_x=float(next_x),
                step_size=step_size,
            ))
            x = float(next_x)

            if step_size <= self.tolerance:
                return NewtonResult(
                    self.function_name, float(initial_x), tuple(steps),
                    x, "stationary_point",
                )

        return NewtonResult(
            self.function_name, float(initial_x), tuple(steps),
            x, "maximum_iterations",
        )
