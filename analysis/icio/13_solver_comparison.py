"""Solver comparison: accuracy, convergence, SOR tuning and run time of the hand-written solvers.
np.linalg appears only as the reference. Run times are written to results/timing.csv and differ per computer."""
import sys, csv, math, time, runpy
from pathlib import Path
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
S = runpy.run_path(str(HERE / "solvers.py")); ns = runpy.run_path(sys.argv[3], run_name="lib")
gauss, lu, lu_solve, jacobi, gauss_seidel, sor, iteration_matrix = (S[k] for k in
    ["gauss", "lu", "lu_solve", "jacobi", "gauss_seidel", "sor", "iteration_matrix"])
open_model, closed_model, power_method, relax_iter = (ns[k] for k in ["open_model", "closed_model", "power_method", "relax_iter"])
TOL = 1e-10


def systems():
    A, d = open_model(2009); M, e, _ = closed_model(2009)
    return {"Open (10×10)": (A, d), "Closed (15×15)": (M, e)}


def rho(T): return np.max(np.abs(np.linalg.eigvals(T)))


def best_omega(B, b, ref):
    grid = np.round(np.arange(0.8, 1.96, 0.05), 2)
    its = {w: sor(B, b, w, TOL, ref=ref)[1] for w in grid}
    ok = {w: k for w, k in its.items() if k is not None}
    return min(ok, key=ok.get), its


def synthetic(n, rng, colsum=0.8):
    """Random dense Leontief-like matrix: non-negative, every column sums to colsum, so rho = colsum < 1."""
    T = rng.random((n, n)); T *= colsum / T.sum(0)
    return np.eye(n) - T, rng.random(n) + 0.5


def timed(f, repeat=3):
    best = math.inf
    for _ in range(repeat):
        t = time.perf_counter(); f(); best = min(best, time.perf_counter() - t)
    return best


if __name__ == "__main__":
    rng = np.random.default_rng(355)
    print("=== 1) Correctness: relative error against np.linalg.solve ===")
    cases = {k: (np.eye(len(b)) - T, b) for k, (T, b) in systems().items()}
    cases["Random dense (50×50)"] = (rng.normal(size=(50, 50)), rng.normal(size=50))
    cases["Zero pivot (2×2)"] = (np.array([[0., 1.], [2., 1.]]), np.array([1., 3.]))
    for lab, (B, b) in cases.items():
        ref = np.linalg.solve(B, b); err = lambda x: np.linalg.norm(x - ref) / np.linalg.norm(ref)
        F = lu(B)
        print(f"  {lab:22s} Gauss {err(gauss(B, b)):.1e} | LU {err(lu_solve(F, b)):.1e} | row swaps {F[2]}")
    print("  The Leontief matrices need no row swaps: their diagonal dominates every column.")

    print(f"\n=== 2) Convergence of the iterative methods (relative error < {TOL:.0e}) ===")
    for lab, (T, b) in systems().items():
        B = np.eye(len(b)) - T; ref = np.linalg.solve(B, b); off = np.abs(B).sum(0) - np.abs(np.diag(B))
        offr = np.abs(B).sum(1) - np.abs(np.diag(B))
        w, _ = best_omega(B, b, ref)
        rows = [("Round by round", T, relax_iter(T, b, tol=TOL)[0]),
                ("Jacobi", iteration_matrix(B, "jacobi"), jacobi(B, b, TOL, ref=ref)[1]),
                ("Gauss-Seidel", iteration_matrix(B, "sor"), gauss_seidel(B, b, TOL, ref=ref)[1]),
                (f"SOR (ω = {w:.2f})", iteration_matrix(B, "sor", w), sor(B, b, w, TOL, ref=ref)[1])]
        print(f"  {lab}: strictly diagonally dominant by columns: {bool(np.all(np.diag(B) > off))}, by rows: {bool(np.all(np.diag(B) > offr))}")
        for name, Tm, k in rows:
            r = rho(Tm)
            print(f"    {name:18s} ρ(T) = {r:.3f} | {k:3d} iterations | theory log(tol)/log(ρ) ≈ {math.log(TOL)/math.log(r):.0f}")

    print("\n=== 3) SOR: iterations for each ω (step 0.05, – = not converged in 5000) ===")
    for lab, (T, b) in systems().items():
        B = np.eye(len(b)) - T
        w, its = best_omega(B, b, np.linalg.solve(B, b))
        print(f"  {lab}: best ω = {w:.2f} with {its[w]} iterations (Gauss-Seidel {its[1.0]})")
        print("    " + " ".join(f"{q:.2f}:{k if k is not None else '–'}" for q, k in its.items()))

    print("\n=== 4) Run time on synthetic matrices (column sums 0.8, so ρ = 0.8; residual < 1e-10) ===")
    rows = []
    for n in [50, 100, 200, 400, 800]:
        B, b = synthetic(n, rng); F = lu(B); rep = 3 if n < 800 else 1
        t = {"gauss": timed(lambda: gauss(B, b), rep), "lu_factor": timed(lambda: lu(B), rep), "lu_solve": timed(lambda: lu_solve(F, b)),
             "jacobi": timed(lambda: jacobi(B, b)), "gauss_seidel": timed(lambda: gauss_seidel(B, b))}
        kj, kg = jacobi(B, b)[1], gauss_seidel(B, b)[1]
        rows.append([n, kj, kg] + [f"{v:.6f}" for v in t.values()])
        print(f"  n = {n:4d}: Jacobi {kj} and Gauss-Seidel {kg} iterations | operations: elimination {2*n**3/3:.1e}, Jacobi {2*kj*n*n:.1e}, Gauss-Seidel {2*kg*n*n:.1e}")
    print("  Elimination grows like n³. The iteration count does not grow with n, so the iterative methods grow like n².")
    if len(sys.argv) > 4:
        with open(sys.argv[4], "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows([["n", "jacobi_iterations", "gauss_seidel_iterations", "gauss_s", "lu_factor_s", "lu_solve_s", "jacobi_s", "gauss_seidel_s"]] + rows)
        print("  Measured times: results/timing.csv (different on every computer)")

    print("\n=== 5) One matrix, many demands: why LU pays off ===")
    for n in [10, 100, 1000]:
        g, l = 10 * 2 * n**3 / 3, 2 * n**3 / 3 + 10 * 2 * n**2
        print(f"  n = {n:4d}, 10 forecast years with the same A: eliminating every year {g:.1e} operations, one LU + 10 solves {l:.1e} ({g/l:.1f}× fewer)")
