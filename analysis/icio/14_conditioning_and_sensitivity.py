"""How far can the solution be trusted? Condition number, response to errors in the data, rounding error,
and sensitivity to single coefficients with numerical differentiation."""
import sys, runpy
from pathlib import Path
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
S = runpy.run_path(str(HERE / "solvers.py")); ns = runpy.run_path(sys.argv[3], run_name="lib")
lu, lu_solve, inverse, condition_number_1, gauss_seidel = (S[k] for k in ["lu", "lu_solve", "inverse", "condition_number_1", "gauss_seidel"])
open_model, closed_model, forecast, LAB = (ns[k] for k in ["open_model", "closed_model", "forecast", "LAB"])


def multipliers():
    """Extra world output caused by one extra dollar of demand for each of the 10 products."""
    A = open_model(2009)[0]; M = closed_model(2009)[0]
    return inverse(np.eye(10) - A).sum(0), inverse(np.eye(15) - M)[:10, :10].sum(0)


if __name__ == "__main__":
    rng = np.random.default_rng(355)
    A, d = open_model(2009); M, e, _ = closed_model(2009)
    sys2 = {"Open": (np.eye(10) - A, d), "Closed": (np.eye(15) - M, e)}

    print("=== 1) Condition number κ₁ (hand-written LU) ===")
    for lab, (B, b) in sys2.items():
        print(f"  {lab:7s} κ₁ = {condition_number_1(B):.1f} (NumPy check {np.linalg.cond(B, 1):.1f})")
    ks = {y: (condition_number_1(np.eye(10) - open_model(y)[0]), condition_number_1(np.eye(15) - closed_model(y)[0])) for y in range(2000, 2020)}
    print("  2000–2019 range: " + ", ".join(f"{lab} {min(k[i] for k in ks.values()):.1f}–{max(k[i] for k in ks.values()):.1f}" for i, lab in enumerate(sys2)))

    print("\n=== 2) Sensitivity to ±1% changes (relative 1-norm of the full solution) ===")
    print("  Random sign trials per model: 2000 for demand, 500 for coefficients. Closed solutions include household incomes.")
    for lab, (B, b) in sys2.items():
        F = lu(B); x = lu_solve(F, b); nz = b != 0; out = []; outA = []
        for _ in range(2000):
            out.append(np.abs(lu_solve(F, b * (1 + 0.01 * rng.choice([-1, 1], len(b)) * nz)) - x).sum() / np.abs(x).sum())
        T = np.eye(len(b)) - B
        for _ in range(500):
            outA.append(np.abs(lu_solve(lu(np.eye(len(b)) - T * (1 + 0.01 * rng.choice([-1, 1], T.shape))), b) - x).sum() / np.abs(x).sum())
        print(f"  {lab:7s} demand: mean {100*np.mean(out):.2f}%, sample max {100*max(out):.2f}% (bound κ·1% = {condition_number_1(B):.1f}%)"
              f" | coefficients: mean {100*np.mean(outA):.2f}%, sample max {100*max(outA):.2f}%")
        raised = lu_solve(lu(np.eye(len(b)) - 1.01 * T), b)
        change = np.linalg.norm(raised - x, 1) / np.linalg.norm(x, 1)
        production = raised[:10].sum() / x[:10].sum() - 1
        print(f"          All coefficients raised by 1% together: full solution {100*change:.2f}%, gross output {100*production:+.2f}%")

    print("\n=== 3) Sizes of the three errors (open model) ===")
    B, b = sys2["Open"]; ref = np.linalg.solve(B, b)
    x64 = lu_solve(lu(B), b)
    r = b - B @ x64
    print(f"  Numerical: LU in double precision, relative residual {np.linalg.norm(r)/np.linalg.norm(b):.1e}")
    for tol in [1e-2, 1e-4, 1e-6]:
        x, k, _ = gauss_seidel(B, b, tol); print(f"  Numerical: Gauss-Seidel stopped at residual {tol:.0e} after {k} iterations, true relative error {np.linalg.norm(x-ref)/np.linalg.norm(ref):.1e}")
    en, er = (np.mean(np.abs(forecast("open", real)[2019])) for real in (False, True))
    print(f"  Measurement unit: 2019 forecast error {100*en:.0f}% in US dollars, {100*er:.0f}% in real prices")
    print(f"  Model: the remaining {100*er:.0f}%. Even a loosely stopped solver is far more accurate than the forecast.")

    print("\n=== 4) Which coefficients matter most? (numerical derivative of world output) ===")
    x = ref

    def world(i, j, h):
        C = A.copy(); C[i, j] += h
        return lu_solve(lu(np.eye(10) - C), d).sum()
    L = inverse(np.eye(10) - A); exact = L.sum(0)[:, None] * x[None, :]        # d(sum x)/d a_ij = (sum of column i of L) x_j
    num = np.array([[(world(i, j, 1e-5) - world(i, j, -1e-5)) / 2e-5 for j in range(10)] for i in range(10)])
    print(f"  Largest relative difference from the exact derivative: {np.max(np.abs(num/exact-1)):.1e}")
    effect = num * 0.01 * A / x.sum()                                          # effect of raising a_ij by 1% of itself
    for q in np.argsort(-effect, axis=None)[:5]:
        i, j = np.unravel_index(q, effect.shape)
        print(f"    {LAB[i]:15s} used by {LAB[j]:15s} a = {A[i, j]:.3f}: +1% → world output {100*effect[i, j]:+.3f}%")

    i, j = np.unravel_index(np.argmax(effect), effect.shape)
    print(f"\n=== 5) Choosing the step h (derivative for {LAB[i]} used by {LAB[j]}) ===")
    f0 = world(i, j, 0.0)
    for h in [10.0 ** -p for p in range(1, 14)]:
        fw = (world(i, j, h) - f0) / h; ce = (world(i, j, h) - world(i, j, -h)) / (2 * h)
        print(f"  h = {h:.0e}: relative error forward {abs(fw/exact[i, j]-1):.1e}, central {abs(ce/exact[i, j]-1):.1e}")
    print("  Large h: truncation error. Very small h: rounding error. The best h lies in between.")

    print("\n=== 6) Output multipliers: extra world output per extra dollar of demand ===")
    mo, mc = multipliers()
    for k in range(10): print(f"  {LAB[k]:16s} open {mo[k]:.2f} | closed {mc[k]:.2f}")
