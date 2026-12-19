"""ICIO, 5 blocs x 2 sectors: open and closed Leontief models, stability and forecast tests.
Hand-written tools: power method, round-by-round iteration with relaxation (damping / acceleration).
np.linalg.solve provides reference solutions and solves the forecast systems."""
import sys, json, math
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
AGG, WB = sys.argv[1], sys.argv[2]
BLOCS = ["USA", "EU", "China", "Turkey", "RoW"]; SECTORS = ["Goods", "Services"]
LAB = [f"{b}/{s}" for b in BLOCS for s in SECTORS]
FD = ["HFCE", "NPISH", "GGFC", "GFCF", "INVNT", "DPABR"]
D = {y: dict(np.load(f"{AGG}/agg_{y}.npz")) for y in range(2000, 2020)}
bloc_of_row = np.repeat(np.arange(5), 2)


# ---------- real price factor (World Bank GDP deflator, per bloc) ----------
def wb(p):
    out = {}
    for r in json.load(open(f"{WB}/{p}.json", encoding="utf-8"))[1]:
        if r["value"] is not None:
            out.setdefault(r["countryiso3code"], {})[int(r["date"])] = r["value"]
    return out


gn, gr = wb("NY.GDP.MKTP.CD"), wb("NY.GDP.MKTP.KD")
codes = ["USA", "EUU", "CHN", "TUR"]


def fac(b, y):
    if b < 4: return gr[codes[b]][y] / gn[codes[b]][y]
    return (gr["WLD"][y] - sum(gr[c][y] for c in codes)) / (gn["WLD"][y] - sum(gn[c][y] for c in codes))


FAC = {y: np.array([fac(bloc_of_row[i], y) for i in range(10)]) for y in range(2000, 2020)}


# ---------- hand-written tools ----------
def power_method(M, tol=1e-12, maxit=100000):
    v = np.ones(M.shape[0]) / M.shape[0]; lam = 0.0
    for k in range(maxit):
        w = M @ v; lam_new = np.linalg.norm(w, 1) / np.linalg.norm(v, 1); v = w / np.linalg.norm(w, 1)
        if abs(lam_new - lam) < tol: return lam_new, k + 1
        lam = lam_new
    return lam, maxit


def relax_iter(M, e, omega=1.0, tol=1e-10, maxit=20000, x0=None, keep=False):
    """x <- (1-w) x + w (M x + e).  w=1: the economy round by round; w<1 damping; w>1 acceleration.
    Returns (rounds, error, history); rounds is None if it blew up, maxit if it did not converge."""
    x = np.zeros_like(e) if x0 is None else x0.copy(); hist = []
    ref = np.linalg.solve(np.eye(len(e)) - M, e)
    scale = np.linalg.norm(ref)
    if scale == 0:
        if not np.any(x): return 0, 0.0, hist
        scale = 1.0  # Use absolute error for a nonzero start and a zero solution.
    for k in range(maxit):
        x = (1 - omega) * x + omega * (M @ x + e)
        err = np.linalg.norm(x - ref) / scale
        if keep: hist.append(x.copy())
        if err < tol: return k + 1, err, hist
        if not np.isfinite(err) or err > 1e6: return None, err, hist
    return maxit, err, hist


# ---------- models ----------
def open_model(y):
    d = D[y]; A = d["Z"] / d["OUT"]; f = d["F"].sum((0, 1)); return A, f


def closed_model(y, scale=1.0):
    """Households (one per bloc) join the model: sectors pay value added, households consume."""
    d = D[y]; x = d["OUT"]; A = d["Z"] / x
    VA_b = np.array([d["VA"][bloc_of_row == b].sum() for b in range(5)])
    H = np.zeros((5, 10)); C = np.zeros((10, 5))
    for j in range(10): H[bloc_of_row[j], j] = d["VA"][j] / x[j]
    for b in range(5): C[:, b] = scale * d["F"][b, 0, :] / VA_b[b]  # household consumption / bloc income
    M = np.block([[A, C], [H, np.zeros((5, 5))]])
    exo = d["F"][:, 1:, :].sum((0, 1))                                # non-household final demand
    e = np.concatenate([exo, np.zeros(5)])
    return M, e, C.sum(0)


def real_prices(T, y):
    """Coefficient matrix of year y in real prices: t_ij * f_i / f_j, with f the real/nominal factor of each row.
    Needed whenever the matrix is combined with real demand, because the factor differs between blocs.
    It is a similarity transform, so the eigenvalues (and ρ) do not change."""
    f = FAC[y] if len(T) == 10 else np.concatenate([FAC[y], FAC[y][::2]])  # household rows use their bloc's factor
    return f[:, None] * T / f


def trend(series, yrs):
    t = np.array(yrs, float) - 2000; X = np.column_stack([np.ones_like(t), t])
    a, b = np.linalg.solve(X.T @ X, X.T @ np.log(series))
    return lambda y: math.exp(a + b * (y - 2000))


def forecast(kind, real, rolling=False):
    errs = {}
    for y in range(2010, 2020):
        yrs = list(range(y - 10, y)) if rolling else list(range(2000, 2010))
        base = yrs[-1]
        F = lambda yy: (D[yy]["F"][:, 1:, :].sum((0, 1)) if kind == "closed" else D[yy]["F"].sum((0, 1))) * (FAC[yy] if real else 1)
        dem = np.array([trend([F(v)[i] for v in yrs], yrs)(y) for i in range(10)])
        if kind == "closed":
            Mb, _, _ = closed_model(base)
            if real: Mb = real_prices(Mb, base)
            x = np.linalg.solve(np.eye(15) - Mb, np.concatenate([dem, np.zeros(5)]))[:10]
        else:
            Ab = open_model(base)[0]
            if real: Ab = real_prices(Ab, base)
            x = np.linalg.solve(np.eye(10) - Ab, dem)
        actual = D[y]["OUT"] * (FAC[y] if real else 1)
        errs[y] = x / actual - 1
    return errs


if __name__ == "__main__":
    print("=== 1) Validation (2009) ===")
    A, f = open_model(2009)
    x_hat = np.linalg.solve(np.eye(10) - A, f)
    print(f"  Open model reproduces the table's output: max deviation {np.max(np.abs(x_hat/D[2009]['OUT']-1)):.1e}")
    M, e, cprop = closed_model(2009)
    z = np.linalg.solve(np.eye(15) - M, e)
    print(f"  Closed model, output: max deviation {np.max(np.abs(z[:10]/D[2009]['OUT']-1)):.1e}")
    xr = np.linalg.solve(np.eye(10) - real_prices(A, 2009), f * FAC[2009])
    print(f"  Open model in real prices, output: max deviation {np.max(np.abs(xr/(D[2009]['OUT']*FAC[2009])-1)):.1e}")
    print("  Propensity to consume (household consumption / value added): " + ", ".join(f"{b} {c:.2f}" for b, c in zip(BLOCS, cprop)))

    print("\n=== 2) Settling into equilibrium: open vs closed model (2009) ===")
    for lab, (Mx, ex) in [("Open model (10×10)", (A, f)), ("Closed model (15×15)", (M, e))]:
        rho, it = power_method(Mx)
        n, err, _ = relax_iter(Mx, ex)
        print(f"  {lab:22s} ρ = {rho:.4f} (power method, {it} iterations) | round-by-round iteration: {n} rounds to 1e-10 "
              f"| theory: log(1e-10)/log(ρ) ≈ {math.log(1e-10)/math.log(rho):.0f}")
    radii = {y: power_method(closed_model(y)[0])[0] for y in D}
    print(f"  Closed model ρ, 2000–2019: min {min(radii.values()):.4f} ({min(radii, key=radii.get)}), "
          f"max {max(radii.values()):.4f} ({max(radii, key=radii.get)})")

    print("\n=== 3) Explosion limit: raising the propensity to consume ===")
    for s in [1.0, 1.2, 1.4, 1.5, 1.6, 1.7]:
        Ms, es, cp = closed_model(2009, s)
        rho = power_method(Ms)[0]
        n, err, _ = relax_iter(Ms, es, maxit=5000)
        sol = np.linalg.solve(np.eye(15) - Ms, es)
        state = "blows up" if n is None else ("does NOT settle within 5000 rounds" if n == 5000 else f"settles in {n} rounds")
        print(f"  consumption ×{s:.1f} (mean propensity {cp.mean():.2f}): ρ = {rho:.3f} → {state}"
              + ("" if np.all(sol > 0) else " | linear solution gives negative output: no economic equilibrium"))

    print("\n=== 4) Zigzag: when the adjustment step (ω) is too large ===")
    lam = np.linalg.eigvals(M); lmin = lam.real.min()
    print(f"  Closed model eigenvalues: largest {max(abs(lam)):.3f}, smallest real part {lmin:.3f}")
    print(f"  Theory: the eigenvalues of x ← (1−ω)x + ω(Mx+e) are 1−ω+ωλ\n"
          f"    ω < 1/(1−λ_min) = {1/(1-lmin):.2f}: no oscillating component, whatever the starting point\n"
          f"    above it an oscillating component exists: a shock can cause zigzag. Starting from zero (as below), no series\n"
          f"    zigzags up to ω = 1, because the iteration matrix has no negative entries\n"
          f"    ω > 2/(1−λ_min) = {2/(1-lmin):.2f}: explosion")
    for om in [0.5, 1.0, 1.1, 1.2, 1.3, 2/(1-lmin) + 0.05, 1.6, 1.9]:
        n, err, hist = relax_iter(M, e, omega=om, maxit=3000, keep=True)
        steps = np.diff(np.array(hist[:40]), axis=0)
        flips = (steps[1:] * steps[:-1] < 0).sum(0)  # per series: the total hides zigzags that cancel out
        print(f"  ω = {om:.2f}: " + (f"converged in {n} rounds" if n else "blew up") + f", direction changes in the first 40 rounds: {np.sum(flips > 0)} of 15 series zigzag, at most {flips.max()} times")

    print("\n=== 5) How stable is the production structure? (A_2009 fixed, actual demand given) ===")
    A09 = open_model(2009)[0]
    for y in [2010, 2012, 2015, 2019]:
        fy = D[y]["F"].sum((0, 1)); xp = np.linalg.solve(np.eye(10) - A09, fy)
        er = xp / D[y]["OUT"] - 1
        print(f"  {y}: mean |error| {100*np.mean(np.abs(er)):.1f}%, worst {LAB[int(np.argmax(np.abs(er)))]} {100*er[np.argmax(np.abs(er))]:+.1f}%")

    print("\n=== 6) Forecast 2010–2019: output (x), 10 series ===")
    TY = [2010, 2012, 2015, 2019]
    for kind in ["open", "closed"]:
        for real in [False, True]:
            for rolling in ([False, True] if real else [False]):
                e = forecast(kind, real, rolling)
                lab = f"{'Open' if kind=='open' else 'Closed'} model, {'real' if real else 'nominal USD'}{', refit every year' if rolling else ''}"
                print(f"  {lab:40s} " + " | ".join(f"{y}: mean {100*np.mean(np.abs(e[y])):5.1f}%, {int(np.sum(np.abs(e[y])<.1)):2d}/10" for y in TY))
    e = forecast("closed", True)
    print("\n  Closed model, real, free run, per series:")
    for i in range(10):
        print(f"    {LAB[i]:16s} " + " ".join(f"{y}:{100*e[y][i]:+5.0f}%" for y in TY))
