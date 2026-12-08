import math
import unittest

from finiteDifference.core import finite_difference, newton_trace


class FiniteDifferenceTests(unittest.TestCase):
    def test_all_stencils_approximate_sine_derivative(self):
        x = 0.7
        expected = math.cos(x)

        for method in ("forward", "backward", "centered"):
            with self.subTest(method=method):
                estimate = finite_difference(math.sin, x, 1e-5, method)
                self.assertAlmostEqual(estimate, expected, delta=1e-4)

    def test_invalid_steps_are_rejected(self):
        for step in (0, -0.1, float("inf")):
            with self.subTest(step=step):
                with self.assertRaises(ValueError):
                    finite_difference(math.sin, 0.7, step)

    def test_newton_solver_supports_finite_difference_derivative(self):
        result = newton_trace(
            lambda x: x ** 2 - 2,
            1.5,
            derivative_step=1e-5,
        )

        self.assertEqual(result.stop_reason, "root")
        self.assertAlmostEqual(result.final_x, math.sqrt(2), places=8)


if __name__ == "__main__":
    unittest.main()
