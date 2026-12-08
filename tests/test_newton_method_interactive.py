import unittest

from newtonMethod.core import (
    NewtonMinimization,
    NewtonRootSolver,
)


class NewtonRootSolverTests(unittest.TestCase):
    def test_finds_square_root(self):
        solver = NewtonRootSolver(
            lambda x: x ** 2 - 2,
            lambda x: 2 * x,
            tolerance=1e-10,
            max_iterations=30,
        )

        result = solver.solve(-20)

        self.assertEqual(result.stop_reason, "root")
        self.assertAlmostEqual(abs(result.final_x), 2 ** 0.5, places=8)
        self.assertEqual(result.initial_x, -20)
        self.assertEqual(result.steps[0].k, 0)

    def test_records_zero_derivative(self):
        solver = NewtonRootSolver(
            lambda x: x ** 3 - 1,
            lambda x: 3 * x ** 2,
            tolerance=1e-10,
            max_iterations=30,
        )

        result = solver.solve(0)

        self.assertEqual(result.stop_reason, "zero_derivative")
        self.assertEqual(len(result.steps), 1)

    def test_reaches_maximum_iteration_limit(self):
        solver = NewtonRootSolver(
            lambda x: x ** 3,
            lambda x: 3 * x ** 2,
            tolerance=1e-12,
            max_iterations=2,
        )

        result = solver.solve(1)

        self.assertEqual(result.stop_reason, "maximum_iterations")
        self.assertLessEqual(len(result.steps), 3)


class NewtonMinimizationTests(unittest.TestCase):
    def test_finds_minimum_of_quadratic(self):
        solver = NewtonMinimization(
            lambda x: x ** 2 - 2,
            lambda x: 2 * x,
            lambda x: 2,
            tolerance=1e-10,
            max_iterations=30,
        )

        result = solver.solve(-20)

        self.assertEqual(result.stop_reason, "stationary_point")
        self.assertAlmostEqual(result.final_x, 0, places=8)
        self.assertEqual(result.steps[-1].second_derivative, 2)


if __name__ == "__main__":
    unittest.main()
