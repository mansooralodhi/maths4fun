"""Run checks for the finite-difference lesson exercises."""

import math

from core import finite_difference


def main() -> None:
    print("Before reading the results, predict:")
    print("1. Which is more accurate for sin(x) at h=0.1: forward or centered?")
    print("2. Which step in the sweep gives the smallest centered error?")
    print("3. Why is the centered estimate of |x| at zero not its derivative?")
    input("\nPress Enter after making your predictions...")

    x = 0.7
    exact = math.cos(x)
    forward_error = abs(finite_difference(math.sin, x, 0.1, "forward") - exact)
    centered_error = abs(finite_difference(math.sin, x, 0.1, "centered") - exact)
    steps = [10.0 ** (-power) for power in range(1, 9)]
    errors = [
        abs(finite_difference(math.sin, x, step, "centered") - exact)
        for step in steps
        ]
    best_index = min(range(len(steps)), key=errors.__getitem__)

    print(f"\nForward error at h=0.1:  {forward_error:.3e}")
    print(f"Centered error at h=0.1: {centered_error:.3e}")
    print(
        f"Smallest observed centered error: h={steps[best_index]:g}, "
        f"error={errors[best_index]:.3e}"
    )
    print(
        "For |x| at zero, opposite one-sided slopes cancel in the centered "
        "formula, even though the left and right slopes differ."
    )


if __name__ == "__main__":
    main()
