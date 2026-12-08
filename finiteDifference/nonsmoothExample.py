"""Show why a centered difference can mislead at a non-smooth point."""

import matplotlib.pyplot as plt

from core import finite_difference


def main() -> None:
    function = abs
    print("For f(x)=|x| at x=0, there is no derivative.")
    print("h       backward     centered     forward")
    for step in (0.5, 0.1, 0.01, 0.001):
        backward = finite_difference(function, 0.0, step, "backward")
        centered = finite_difference(function, 0.0, step, "centered")
        forward = finite_difference(function, 0.0, step, "forward")
        print(
            f"{step:<7g} {backward:>10.3f} "
            f"{centered:>12.3f} {forward:>12.3f}"
        )

    points = [-1 + index * 0.01 for index in range(201)]
    plt.plot(points, [function(x) for x in points], label="f(x) = |x|")
    plt.scatter([0], [0], color="red", zorder=3, label="corner at x=0")
    plt.axvline(0, color="gray", linestyle=":")
    plt.xlabel("x")
    plt.ylabel("f(x)")
    plt.title("A corner has different left and right slopes")
    plt.grid(True)
    plt.legend()
    plt.show()


if __name__ == "__main__":
    main()
