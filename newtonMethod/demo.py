"""Runnable Newton's method demonstrations."""

import argparse

if __package__:
    from .core import NewtonMinimization, NewtonRootSolver
else:
    from core import NewtonMinimization, NewtonRootSolver


EXAMPLES = {
    "square_root": (
        lambda x: x ** 2 - 2,
        lambda x: 2 * x,
    ),
    "cubic": (
        lambda x: x ** 3 - x - 1,
        lambda x: 3 * x ** 2 - 1,
    ),
    "double_root": (
        lambda x: x ** 2,
        lambda x: 2 * x,
    ),
    "zero_derivative": (
        lambda x: x ** 3 - 1,
        lambda x: 3 * x ** 2,
    ),
}


def print_result(result):
    print(
        f"\n{result.function_name}: x0={result.initial_x:g}, "
        f"stop={result.stop_reason}"
    )
    for step in result.steps:
        line = (
            f"k={step.k:2d}  x={step.x:+.8f}  "
            f"|f(x)|={abs(step.f_x):.3e}"
        )
        if step.derivative is not None:
            line += f"  f'={step.derivative:+.8f}"
        if step.next_x is not None:
            line += f"  next={step.next_x:+.8f}"
        if step.second_derivative is not None:
            line += f"  f''={step.second_derivative:+.8f}"
        print(line)
    print(f"Final x = {result.final_x:+.8f}")


def demo_root(example: str, initial_x: float, plot: bool) -> None:
    function, derivative = EXAMPLES[example]
    solver = NewtonRootSolver(
        function,
        derivative,
        tolerance=1e-10,
        max_iterations=30,
        function_name=example,
    )
    result = solver.solve(initial_x)
    print_result(result)

    if plot:
        from .plotting import (
            plot_convergence,
            plot_start_comparison,
            plot_tangent_iteration,
        )
        if len(result.steps) > 1:
            plot_tangent_iteration(function, derivative, result, 0)
        plot_convergence(result)
        plot_start_comparison(function, derivative, [-20, -1, 1, 20])
        import matplotlib.pyplot as plt
        plt.show()


def demo_minimum(initial_x: float, plot: bool) -> None:
    function = lambda x: x ** 2 - 2
    derivative = lambda x: 2 * x
    second_derivative = lambda x: 2.0
    solver = NewtonMinimization(
        function,
        derivative,
        second_derivative,
        tolerance=1e-10,
        max_iterations=30,
        function_name="f(x) = x^2 - 2",
    )
    result = solver.solve(initial_x)
    print_result(result)

    if abs(result.final_x) <= 1e-8:
        if second_derivative(result.final_x) > 0:
            print("The stationary point is a minimum because f''(x) > 0.")
        else:
            print("The stationary point is not a minimum.")

    if plot:
        from .plotting import plot_convergence
        plot_convergence(result)
        import matplotlib.pyplot as plt
        plt.show()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Teach Newton's method with iteration history and plots."
    )
    parser.add_argument(
        "mode",
        choices=["root", "minimum", "compare"],
        nargs="?",
        default="root",
        help="Choose root finding, minimization, or starting-point comparison.",
    )
    parser.add_argument(
        "--example",
        choices=list(EXAMPLES),
        default="square_root",
    )
    parser.add_argument("--x0", type=float, default=-20.0)
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()

    if args.mode == "root":
        demo_root(args.example, args.x0, not args.no_plot)
    elif args.mode == "minimum":
        demo_minimum(args.x0, not args.no_plot)
    else:
        from .plotting import plot_start_comparison
        function, derivative = EXAMPLES[args.example]
        plot_start_comparison(function, derivative, [-20, -1, 1, 20])
        import matplotlib.pyplot as plt
        plt.show()


if __name__ == "__main__":
    main()
