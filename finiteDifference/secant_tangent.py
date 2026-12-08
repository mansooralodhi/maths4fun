"""Plot secants approaching the tangent for f(x) = x^3."""

import matplotlib.pyplot as plt


def main() -> None:
    function = lambda x: x ** 3
    derivative = lambda x: 3 * x ** 2
    x0 = 1.0
    points = [0.2 + i * 0.012 for i in range(151)]

    plt.figure(figsize=(9, 5))
    plt.plot(
        points,
        [function(x) for x in points],
        color="black",
        linewidth=2,
        label="f(x) = x^3",
    )
    for step in (0.8, 0.4, 0.2, 0.1, 0.05):
        slope = (function(x0 + step) - function(x0)) / step
        line = [function(x0) + slope * (x - x0) for x in points]
        plt.plot(points, line, label=f"h={step:g}, slope={slope:.3f}")

    tangent = [
        function(x0) + derivative(x0) * (x - x0)
        for x in points
    ]
    plt.plot(
        points, tangent, "--", color="red", linewidth=2,
        label=f"Tangent, slope={derivative(x0):g}",
    )
    plt.scatter([x0], [function(x0)], color="black", zorder=4)
    plt.ylim(-1, 8)
    plt.xlabel("x")
    plt.ylabel("f(x)")
    plt.title("Secant lines approach the tangent as h shrinks")
    plt.grid(True)
    plt.legend()
    plt.show()


if __name__ == "__main__":
    main()
