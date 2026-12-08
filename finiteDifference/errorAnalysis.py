"""Compare truncation, round-off, and measurement-noise effects."""

import math
import matplotlib.pyplot as plt

from core import finite_difference


def main() -> None:
    function = math.sin
    x = 0.7
    exact = math.cos(x)
    steps = [10.0 ** (-power) for power in range(1, 17)]

    forward_errors = [
        abs(finite_difference(function, x, h, "forward") - exact)
        for h in steps
        ]
    
    centered_errors = [
        abs(finite_difference(function, x, h, "centered") - exact)
        for h in steps
        ]

    print("Smooth function: f(x)=sin(x), x=0.7")
    print("h         forward error    centered error")

    for step, forward_error, centered_error in zip(
        steps, forward_errors, centered_errors):
        print(
            f"{step:1.0e}   {forward_error:12.3e}   "
            f"{centered_error:12.3e}"
        )

    plt.figure(figsize=(8, 5))
    plt.loglog(steps, forward_errors, "o-", label="forward, expected O(h)")
    plt.loglog(steps, centered_errors, "o-", label="centered, expected O(h^2)")
    plt.xlabel("Step size h")
    plt.ylabel("Absolute error")
    plt.title("Truncation and round-off error")
    plt.grid(True, which="both")
    plt.legend()
    plt.gca().invert_xaxis()
    plt.show()

    noise_amplitude = 1e-3
    measured_function = lambda value: (
        math.sin(value) + noise_amplitude * math.sin(40 * value)
    )
    clean_errors = [
        abs(finite_difference(math.sin, x, h, "centered") - exact)
        for h in steps
    ]
    noisy_errors = [
        abs(finite_difference(measured_function, x, h, "centered") - exact)
        for h in steps
    ]

    plt.figure(figsize=(8, 5))
    plt.loglog(steps, clean_errors, "o-", label="clean function")
    plt.loglog(
        steps, noisy_errors, "o-",
        label="high-frequency measurement-noise model",
    )
    plt.xlabel("Step size h")
    plt.ylabel("Error from cos(0.7)")
    plt.title("Small steps can amplify measurement noise")
    plt.grid(True, which="both")
    plt.legend()
    plt.gca().invert_xaxis()
    plt.show()


if __name__ == "__main__":
    main()
