
"""Compare Newton iterations with exact and finite-difference slopes."""

import matplotlib.pyplot as plt
from core import newton_trace


def main() -> None:
    function = lambda x: x ** 3 - x - 1
    derivative = lambda x: 3 * x ** 2 - 1
    initial = 1.5

    exact = newton_trace(function, initial, derivative=derivative)
    estimated = newton_trace(function, initial, derivative_step=1e-2)

    print(" k     exact-derivative x       finite-difference x")
    row_count = max(len(exact.iterations), len(estimated.iterations))
    for k in range(row_count):
        exact_x = (
            exact.iterations[k].x if k < len(exact.iterations) else float("nan")
        )
        estimated_x = (
            estimated.iterations[k].x
            if k < len(estimated.iterations)
            else float("nan")
        )
        print(f"{k:2d}     {exact_x: .10f}             {estimated_x: .10f}")

    for label, trace in (("exact derivative", exact), ("centered difference", estimated)):
        plt.semilogy(
            [item.k for item in trace.iterations],
            [abs(item.f_x) for item in trace.iterations],
            "o-",
            label=label,
        )
    plt.xlabel("Newton iteration k")
    plt.ylabel("Residual |f(x_k)|")
    plt.title("Newton convergence with exact and estimated slopes")
    plt.grid(True, which="both")
    plt.legend()
    plt.show()
    print(
        f"Stop reasons: exact={exact.stop_reason}, "
        f"estimated={estimated.stop_reason}"
    )


if __name__ == "__main__":
    main()
