"""Regression checks for the hand-written solvers and the analysis runner."""
import csv
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from analysis.icio import solvers


ROOT = Path(__file__).resolve().parents[1]


def data(name):
    with (ROOT / "data" / "processed" / "csv" / name).open(encoding="utf-8", newline="") as f:
        rows = csv.reader(f)
        next(rows)
        return np.array([row[1:] for row in rows], dtype=float)


class SolverTests(unittest.TestCase):
    def test_zero_demand_is_solved_at_the_initial_guess(self):
        matrix = np.array([[2., -1.], [-1., 2.]])
        zero = np.zeros(2)
        for solve, args in [(solvers.jacobi, ()), (solvers.gauss_seidel, ()), (solvers.sor, (1.25,))]:
            for ref in (None, zero):
                with self.subTest(method=solve.__name__, reference=ref is not None):
                    with np.errstate(invalid="raise", divide="raise"):
                        x, steps, history = solve(matrix, zero, *args, ref=ref)
                    np.testing.assert_array_equal(x, zero)
                    self.assertEqual((steps, history), (0, []))

    def test_pivoting_and_reusing_lu(self):
        matrix = np.array([[0., 1.], [2., 1.]])
        factors = solvers.lu(matrix)
        for b in (np.array([1., 3.]), np.array([2., -4.])):
            expected = np.linalg.solve(matrix, b)
            np.testing.assert_allclose(solvers.gauss(matrix, b), expected)
            np.testing.assert_allclose(solvers.lu_solve(factors, b), expected)

    def test_singular_matrix(self):
        matrix = np.array([[1., 2.], [2., 4.]])
        with self.assertRaises(ValueError):
            solvers.gauss(matrix, np.ones(2))
        with self.assertRaises(ValueError):
            solvers.lu(matrix)

    def test_2009_iteration_counts(self):
        for name, demand, omega, expected in [
            ("A_2009.csv", data("demand_nominal.csv")[2009 - 2000], 1.05, (18, 10, 9)),
            ("M_2009_closed.csv", data("e_2009_closed.csv").ravel(), 1.25, (99, 49, 18)),
        ]:
            with self.subTest(model=name):
                matrix = np.eye(len(demand)) - data(name)
                ref = np.linalg.solve(matrix, demand)
                runs = (solvers.jacobi(matrix, demand, ref=ref),
                        solvers.gauss_seidel(matrix, demand, ref=ref),
                        solvers.sor(matrix, demand, omega, ref=ref))
                self.assertEqual(tuple(run[1] for run in runs), expected)
                for x, _, _ in runs:
                    self.assertLess(np.linalg.norm(x - ref) / np.linalg.norm(ref), 1e-10)


class RunnerTests(unittest.TestCase):
    def test_failed_job_stops_run_and_preserves_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            runner = Path(tmp) / "run_all.py"
            shutil.copyfile(ROOT / runner.name, runner)
            first = Path(tmp) / "analysis" / "pretests" / "01_nominal_trend.py"
            first.parent.mkdir(parents=True)
            first.write_text("raise RuntimeError('failure for test')", encoding="utf-8")
            result = subprocess.run([sys.executable, str(runner)], capture_output=True)
            self.assertNotEqual(result.returncode, 0)
            outputs = list((Path(tmp) / "results").glob("*.txt"))
            self.assertEqual(len(outputs), 1)
            self.assertIn("failure for test", outputs[0].read_text(encoding="utf-8"))
