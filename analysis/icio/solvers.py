"""Hand-written solvers for A x = b. NumPy is used only for storage and vector arithmetic, never to solve.

Direct:    gauss (Gaussian elimination), lu / lu_solve (PA = LU, reusable for many right-hand sides)
Iterative: jacobi, gauss_seidel, sor
"""
import numpy as np


# ---------- direct methods ----------
def back_substitution(U, y):
    n = len(y); x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        x[i] = (y[i] - U[i, i + 1:] @ x[i + 1:]) / U[i, i]
    return x


def gauss(A, b):
    """Gaussian elimination with partial pivoting. About 2/3 n^3 operations."""
    A, b = A.astype(float).copy(), b.astype(float).copy(); n = len(b)
    for k in range(n - 1):
        p = k + int(np.argmax(np.abs(A[k:, k])))            # largest pivot in the column
        if A[p, k] == 0: raise ValueError("singular matrix")
        if p != k: A[[k, p]] = A[[p, k]]; b[[k, p]] = b[[p, k]]
        for i in range(k + 1, n):
            m = A[i, k] / A[k, k]                            # multiplier that zeroes A[i, k]
            A[i, k:] -= m * A[k, k:]; b[i] -= m * b[k]
    if A[-1, -1] == 0: raise ValueError("singular matrix")
    return back_substitution(A, b)


def lu(A):
    """PA = LU with partial pivoting. L (unit diagonal) and U share one matrix. Returns (LU, perm, swaps)."""
    A = A.astype(float).copy(); n = len(A); perm = np.arange(n); swaps = 0
    for k in range(n - 1):
        p = k + int(np.argmax(np.abs(A[k:, k])))
        if A[p, k] == 0: raise ValueError("singular matrix")
        if p != k: A[[k, p]] = A[[p, k]]; perm[[k, p]] = perm[[p, k]]; swaps += 1
        for i in range(k + 1, n):
            A[i, k] /= A[k, k]                               # store the multiplier in place of the zero
            A[i, k + 1:] -= A[i, k] * A[k, k + 1:]
    if A[-1, -1] == 0: raise ValueError("singular matrix")
    return A, perm, swaps


def lu_solve(factors, b):
    """Solve with existing factors: L y = P b, then U x = y. Only about 2 n^2 operations."""
    LU, perm = factors[0], factors[1]; b = b[perm].astype(float); n = len(b); y = np.zeros(n)
    for i in range(n):
        y[i] = b[i] - LU[i, :i] @ y[:i]
    return back_substitution(LU, y)


def inverse(A):
    """Inverse, column by column, from one LU factorisation."""
    F = lu(A); n = len(A)
    return np.column_stack([lu_solve(F, np.eye(n)[:, j]) for j in range(n)])


def condition_number_1(A):
    """kappa_1 = ||A||_1 ||A^-1||_1 (largest absolute column sums)."""
    return np.abs(A).sum(0).max() * np.abs(inverse(A)).sum(0).max()


# ---------- iterative methods ----------
# All start from zero. They stop on the relative residual ||b - Ax|| / ||b||, or on the true relative
# error when a reference solution is given. Returns (x, iterations, error history);
# iterations is None if the method diverged or reached maxit.
def _iterate(step, A, b, tol, maxit, ref):
    x = np.zeros(len(b)); hist = []
    if not np.any(b):
        return x, 0, hist  # The initial guess already solves Ax = 0.
    scale = np.linalg.norm(b if ref is None else ref)
    for k in range(1, maxit + 1):
        x = step(x)
        err = np.linalg.norm(b - A @ x if ref is None else x - ref) / scale
        hist.append(err)
        if err < tol: return x, k, hist
        if not err < 1e8: break
    return x, None, hist


def jacobi(A, b, tol=1e-10, maxit=5000, ref=None):
    """Every unknown is updated from the previous round only."""
    D = np.diag(A); R = A - np.diag(D)
    return _iterate(lambda x: (b - R @ x) / D, A, b, tol, maxit, ref)


def sor(A, b, omega, tol=1e-10, maxit=5000, ref=None):
    """Gauss-Seidel step scaled by omega: below 1 damps, above 1 accelerates."""
    n = len(b)

    def step(x):
        x = x.copy()
        for i in range(n):
            gs = (b[i] - A[i, :i] @ x[:i] - A[i, i + 1:] @ x[i + 1:]) / A[i, i]   # uses values updated this round
            x[i] += omega * (gs - x[i])
        return x
    return _iterate(step, A, b, tol, maxit, ref)


def gauss_seidel(A, b, tol=1e-10, maxit=5000, ref=None):
    return sor(A, b, 1.0, tol, maxit, ref)


def iteration_matrix(A, method, omega=1.0):
    """T in x <- T x + c; the method converges if and only if rho(T) < 1. For analysis, not for solving."""
    D = np.diag(np.diag(A)); L, U = np.tril(A, -1), np.triu(A, 1)
    if method == "jacobi": return -(L + U) / np.diag(A)[:, None]
    return inverse(D + omega * L) @ ((1 - omega) * D - omega * U)      # SOR; omega = 1 is Gauss-Seidel
