import math
import unittest

from finiteDifference.core import finite_difference, newton_trace


class FiniteDifferenceLessonTests(unittest.TestCase):
    def test_centered_estimate_is_more_accurate_for_smooth_function(self):
        x = 0.7
        h = 0.1
        exact = math.cos(x)
        forward_error = abs(
            finite_difference(math.sin, x, h, "forward") - exact
        )
        centered_error = abs(
            finite_difference(math.sin, x, h, "centered") - exact
        )

        self.assertLess(centered_error, forward_error)

    def test_centered_difference_can_hide_cusp(self):
        self.assertEqual(finite_difference(abs, 0.0, 0.01, "centered"), 0.0)
        self.assertEqual(finite_difference(abs, 0.0, 0.01, "forward"), 1.0)
        self.assertEqual(finite_difference(abs, 0.0, 0.01, "backward"), -1.0)

    def test_rejects_invalid_step_and_method(self):
        with self.assertRaises(ValueError):
            finite_difference(math.sin, 1.0, 0.0)
        with self.assertRaises(ValueError):
            finite_difference(math.sin, 1.0, 0.1, "sideways")

    def test_newton_with_estimated_derivative_converges_to_same_root(self):
        function = lambda x: x ** 3 - x - 1
        derivative = lambda x: 3 * x ** 2 - 1
        exact = newton_trace(function, 1.5, derivative=derivative)
        estimated = newton_trace(function, 1.5, derivative_step=1e-2)

        self.assertEqual(exact.stop_reason, "root")
        self.assertEqual(estimated.stop_reason, "root")
        self.assertAlmostEqual(exact.final_x, estimated.final_x, places=7)


if __name__ == "__main__":
    unittest.main()
