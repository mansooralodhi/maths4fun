"""A small reverse-mode example for f(x, y) = x^2*y + sin(y)."""

import math

from algDiff.operatorOverloading.adjoint_mode.graphNode import (
    GraphNode,
)
from algDiff.operatorOverloading.adjoint_mode.opsForwardMode import (
    sin,
)
from algDiff.operatorOverloading.adjoint_mode.traceGraph import (
    trace_adjoints,
)


def main() -> None:
    x = GraphNode(2.0, "x")
    y = GraphNode(3.0, "y")
    output = x * x * y + sin(y)
    gradients = trace_adjoints(output)

    print("Forward pass: f(x, y) = x^2*y + sin(y)")
    print(f"At (x, y) = (2, 3), f = {output.value}")
    print("Reverse pass: propagate the output adjoint 1 back through the graph.")
    print(f"df/dx = {gradients['x']} (expected 12)")
    print(f"df/dy = {gradients['y']} (expected {4 + math.cos(3):.8f})")


if __name__ == "__main__":
    main()
