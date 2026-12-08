import ast
from importlib.util import find_spec
import math
import unittest

from algDiff.operatorOverloading.tangent_mode.dualNumber import (
    DualNumber,
)
from algDiff.operatorOverloading.tangent_mode.main import (
    directional_derivative,
    gradient_vector,
)
from algDiff.operatorOverloading.tangent_mode.ops import sin
from algDiff.operatorOverloading.verify_grad import (
    forward_difference,
)
from algDiff.abstractSyntaxTree.tangentMode import (
    TangentModeDerivative,
)


def example_function(x, y):
    return x * x * y + sin(y)


class ForwardModeTests(unittest.TestCase):
    def test_dual_number_propagates_product_rule(self):
        x = DualNumber(2.0, 1)
        y = DualNumber(3.0, 0)

        result = x * x * y

        self.assertEqual(result.primal, 12.0)
        self.assertEqual(result.tangent, 12.0)

    def test_gradient_matches_analytical_values(self):
        gradient = gradient_vector(example_function)([2.0, 3.0])

        self.assertAlmostEqual(gradient[0], 12.0)
        self.assertAlmostEqual(gradient[1], 4.0 + math.cos(3.0))

    def test_forward_difference_checks_one_partial(self):
        result = forward_difference(
            example_function,
            [2.0, 3.0],
            wrt_arg=[1, 0],
            h=1e-6,
        )

        self.assertAlmostEqual(result["derivative"], 12.0, places=4)

    def test_seed_length_is_validated(self):
        with self.assertRaises(ValueError):
            directional_derivative(example_function)([1], [2.0, 3.0])

    def test_logging_decorator_calls_operation_once_when_debugging(self):
        from utils import logger

        calls = []

        @logger.log_fun
        def operation(value):
            calls.append(value)
            return value * 2

        original_debug = logger.DEBUG_Ops
        try:
            logger.DEBUG_Ops = True
            self.assertEqual(operation(3), 6)
        finally:
            logger.DEBUG_Ops = original_debug

        self.assertEqual(calls, [3])


class AstTangentModeTests(unittest.TestCase):
    def test_nested_product_rule_matches_expected_derivative(self):
        expression = ast.parse("x * x * y + y", mode="eval").body
        dual_expression = TangentModeDerivative("x").visit(expression)
        tangent_tree = ast.fix_missing_locations(
            ast.Expression(body=dual_expression.tangentNode)
        )
        derivative = eval(
            compile(tangent_tree, "<test-tangent>", "eval"),
            {"x": 2.0, "y": 3.0},
        )

        self.assertEqual(derivative, 12.0)


@unittest.skipUnless(find_spec("numpy"), "NumPy is required for reverse mode.")
class ReverseModeTests(unittest.TestCase):
    def test_graph_gradient_matches_analytical_values(self):
        from algDiff.operatorOverloading.adjoint_mode.graphNode import (
            GraphNode,
        )
        from algDiff.operatorOverloading.adjoint_mode.opsForwardMode import (
            sin as graph_sin,
        )
        from algDiff.operatorOverloading.adjoint_mode.traceGraph import (
            trace_adjoints,
        )

        x = GraphNode(2.0, "x")
        y = GraphNode(3.0, "y")
        result = x * x * y + graph_sin(y)
        gradient = trace_adjoints(result)

        self.assertAlmostEqual(float(gradient["x"]), 12.0)
        self.assertAlmostEqual(
            float(gradient["y"]),
            4.0 + math.cos(3.0),
        )

    def test_mean_rule_distributes_adjoint_across_values(self):
        import numpy as np
        from algDiff.operatorOverloading.adjoint_mode.graphNode import (
            GraphNode,
        )
        from algDiff.operatorOverloading.adjoint_mode.opsForwardMode import (
            mean,
        )
        from algDiff.operatorOverloading.adjoint_mode.traceGraph import (
            trace_adjoints,
        )

        values = GraphNode(np.array([1.0, 2.0, 3.0]), "values")
        result = mean(values)
        gradient = trace_adjoints(result)

        np.testing.assert_allclose(gradient["values"], [1 / 3, 1 / 3, 1 / 3])


if __name__ == "__main__":
    unittest.main()
