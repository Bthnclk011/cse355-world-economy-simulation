"""Draw every figure for the report and slides into figures/. Run through run_all.py (needs results/timing.csv)."""
import sys, csv, os, contextlib, runpy
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, NullFormatter

ROOT = Path(__file__).resolve().parent.parent
IC, PRE = ROOT / "analysis" / "icio", ROOT / "analysis" / "pretests"
WB, AGG = ROOT / "data" / "raw" / "world_bank", ROOT / "data" / "processed" / "icio_agg"
OUT = ROOT / "figures"; OUT.mkdir(exist_ok=True)
MODEL = IC / "10_model_and_stability.py"


def load(path, *args):
    """Import a script as a module without printing its report."""
    old_argv, old_out = sys.argv, sys.stdout
    sys.argv = [str(path), *map(str, args)]
    try:
        with open(os.devnull, "w", encoding="utf-8") as dn, contextlib.redirect_stdout(dn):
            return runpy.run_path(str(path), run_name="lib")
    finally:
        sys.argv, sys.stdout = old_argv, old_out


m = load(MODEL, AGG, WB / "wb_blocs")
s = load(IC / "solvers.py")
cmp_ = load(IC / "13_solver_comparison.py", AGG, WB / "wb_blocs", MODEL)
dyn = load(IC / "12_dynamic_model.py", AGG, WB / "wb_blocs", MODEL)
outl = load(PRE / "09_outlier_countries.py", WB / "wb_all")

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True, "lines.linewidth": 2, "lines.solid_capstyle": "round",
                     "legend.frameon": False, "figure.dpi": 100, "savefig.dpi": 200, "xtick.major.size": 0, "ytick.major.size": 0,
                     "xtick.minor.size": 0, "ytick.minor.size": 0})
PCT = FuncFormatter(lambda v, _: f"{v:.0f}%")


def save(fig, name, title, subtitle):
    h = fig.get_size_inches()[1]
    fig.text(0.02, 1 - 0.16 / h, title, fontsize=14, fontweight="bold", va="top")
    fig.text(0.02, 1 - 0.47 / h, subtitle, fontsize=10.5, color=MUTED, va="top")
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.78 / h))
    fig.savefig(OUT / name, facecolor="white"); plt.close(fig); print("  figures/" + name)


def ref_line(ax, value, text, axis="x", y=0.97):
    (ax.axvline if axis == "x" else ax.axhline)(value, color=MUTED, lw=1.5, ls=(0, (4, 2.7)), zorder=1)
    if axis == "x": ax.text(value, y, " " + text, transform=ax.get_xaxis_transform(), color=MUTED, fontsize=9.5, va="top")


YEARS = np.arange(2010, 2020)
A, d = m["open_model"](2009); M, e, _ = m["closed_model"](2009)
print("Figures:")

# 1 ---------- convergence of the iterative methods
B = np.eye(15) - M; ref = np.linalg.solve(B, e); x = np.zeros(15); rr = []
while not rr or rr[-1] > 1e-10:
    x = M @ x + e; rr.append(np.linalg.norm(x - ref) / np.linalg.norm(ref))
w, counts = cmp_["best_omega"](B, e, ref)
fig, ax = plt.subplots(figsize=(8, 4.8))
for lab, h, c in [("Round by round", rr, BLUE), ("Jacobi", s["jacobi"](B, e, ref=ref)[2], ORANGE),
                  ("Gauss-Seidel", s["gauss_seidel"](B, e, ref=ref)[2], AQUA), (f"SOR, ω = {w:.2f}", s["sor"](B, e, w, ref=ref)[2], YELLOW)]:
    ax.semilogy(range(1, len(h) + 1), h, color=c, label=lab)
    ax.plot(len(h), h[-1], "o", color=c, ms=8, mec="white", mew=1.5); ax.text(len(h) + 2, h[-1], str(len(h)), va="center")
ax.set(xlabel="Iteration", ylabel="Relative error", xlim=(0, 138)); ax.legend(loc="upper right")
save(fig, "01_solver_convergence.png", f"SOR takes {counts[w]} iterations versus {len(rr)} for round-by-round updates", "Closed model (15×15), 2009. Each dot marks the first relative error below 1e-10.")

# 2 ---------- SOR tuning
fig, ax = plt.subplots(figsize=(8, 4.8))
for lab, T, b, c in [("Closed model (15×15)", M, e, BLUE), ("Open model (10×10)", A, d, ORANGE)]:
    Bq = np.eye(len(b)) - T
    best, counts = cmp_["best_omega"](Bq, b, np.linalg.solve(Bq, b))
    grid = [q for q in counts if q <= 1.85]
    ax.plot(grid, [counts[q] for q in grid], color=c, label=lab)
    ax.plot(best, counts[best], "o", color=c, ms=8, mec="white", mew=1.5)
    up = c == BLUE
    ax.annotate(f"{counts[best]} at ω = {best:.2f}", (best, counts[best]), xytext=(0, 22) if up else (6, -15), textcoords="offset points", ha="center" if up else "left", fontsize=10)
ref_line(ax, 1.0, "Gauss-Seidel (ω = 1)"); ax.set(xlabel="Relaxation factor ω", ylabel="Iterations to 1e-10", ylim=(-14, 180)); ax.set_yticks(range(0, 181, 40)); ax.legend(loc="upper center", bbox_to_anchor=(0.55, 0.9))
save(fig, "02_sor_omega.png", "SOR saves more iterations in the closed model", "2009 matrices. Tested ω from 0.80 to 1.95 in steps of 0.05. Plot shown through 1.85.")

# 3 ---------- run time
rows = list(csv.DictReader(open(ROOT / "results" / "timing.csv", encoding="utf-8"))); n = [int(r["n"]) for r in rows]
fig, ax = plt.subplots(figsize=(8, 4.8))
for lab, key, c in [("Gaussian elimination", "gauss_s", BLUE), ("Gauss-Seidel", "gauss_seidel_s", ORANGE), ("Jacobi", "jacobi_s", AQUA), ("LU, factors already known", "lu_solve_s", YELLOW)]:
    t = [1000 * float(r[key]) for r in rows]; ax.loglog(n, t, color=c, label=lab, marker="o", ms=7, mec="white", mew=1.2)
ax.set_xticks(n, [str(v) for v in n]); ax.xaxis.set_minor_formatter(NullFormatter()); ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
ax.set(xlabel="Matrix size n", ylabel="Time (ms)"); ax.legend(loc="upper left")
save(fig, "03_run_time.png", "Elimination becomes the slowest method as the matrix grows", "Synthetic matrices, residual 1e-10. Jacobi runs as one array operation, Gauss-Seidel needs a Python loop")

# 4 ---------- zigzag
fig, axs = plt.subplots(1, 3, figsize=(10.5, 4.2)); i = m["LAB"].index("USA/Services")
shock = ref.copy(); shock[i] *= 1.10
for ax, om, note in zip(axs, [0.5, 1.3, 1.43], ["settles smoothly", "zigzags, then settles", "blows up"]):
    h = [10.0] + [100 * (v[i] / ref[i] - 1) for v in m["relax_iter"](M, e, omega=om, x0=shock, maxit=40, keep=True)[2]]
    ax.plot(h, color=BLUE); ax.axhline(0, color=MUTED, lw=1.5, ls=(0, (4, 2.7)), zorder=1); ax.yaxis.set_major_formatter(PCT)
    ax.set_title(f"ω = {om:g}: {note}", fontsize=11, loc="left", color=INK); ax.set(xlabel="Round")
axs[0].set_ylabel("Deviation from equilibrium")
save(fig, "04_zigzag.png", "Correcting too strongly causes zigzag, and beyond ω = 1.38 explosion", "USA/Services in the closed model after its output is pushed 10% above equilibrium")

# 5 ---------- nominal vs real
F = {k: m["forecast"](*k) for k in [("open", False), ("open", True), ("closed", True)]}
mean = lambda k: [100 * np.mean(np.abs(F[k][y])) for y in YEARS]
fig, ax = plt.subplots(figsize=(8, 4.8))
for lab, k, c in [("US dollars (nominal)", ("open", False), ORANGE), ("Real prices", ("open", True), BLUE)]:
    v = mean(k); ax.plot(YEARS, v, color=c, label=lab); ax.plot(2019, v[-1], "o", color=c, ms=8, mec="white", mew=1.5); ax.text(2019.15, v[-1], f"{v[-1]:.0f}%", va="center")
ax.yaxis.set_major_formatter(PCT); ax.set(ylabel="Mean absolute error", ylim=(0, None), xlim=(2009.8, 2019.9)); ax.set_xticks(YEARS); ax.legend(loc="upper left")
save(fig, "05_nominal_vs_real.png", "Most of the forecast error came from the unit of measurement", "Open model, trained on 2000–2009, mean of 10 series")

# 6 ---------- model vs reality
fig, axs = plt.subplots(1, 5, figsize=(13, 3.9)); Yh = np.arange(2000, 2020)
act = {y: m["D"][y]["OUT"] * m["FAC"][y] / 1e6 for y in Yh}
for b, ax in enumerate(axs):
    tot = lambda v: v[2 * b] + v[2 * b + 1]
    ax.plot(Yh, [tot(act[y]) for y in Yh], color=BLUE, label="Actual")
    ax.plot(YEARS, [tot(act[y] * (1 + F[("open", True)][y])) for y in YEARS], color=ORANGE, label="Forecast")
    ax.set_title(m["BLOCS"][b], fontsize=11, loc="left", color=INK); ax.set_ylim(0, None); ax.set_xticks([2000, 2010, 2019])
axs[0].set_ylabel("Output (trillion USD, 2015 prices)"); axs[0].legend(loc="lower right", fontsize=9.5)
save(fig, "06_model_vs_reality.png", "Ten years ahead, every bloc except China is within 10% of reality", "Total real output per bloc. Open model trained on 2000–2009 only. The vertical scales differ")

# 7 ---------- 2019 error per series
err = 100 * F[("open", True)][2019]; order = np.argsort(err)
fig, ax = plt.subplots(figsize=(8, 5)); ax.barh(range(10), err[order], height=0.55, color=BLUE)
for q, v in enumerate(err[order]): ax.text(v + (0.7 if v >= 0 else -0.7), q, f"{v:+.1f}%", va="center", ha="left" if v >= 0 else "right")
ax.axvline(0, color=MUTED, lw=1); ax.set_yticks(range(10), [m["LAB"][q] for q in order]); ax.tick_params(axis="y", labelcolor=INK); ax.grid(axis="y", visible=False)
ax.xaxis.set_major_formatter(PCT); ax.set(xlabel="Forecast error in 2019", xlim=(min(err) - 7, max(err) + 7))
save(fig, "07_error_per_series.png", "Ten years ahead, 8 of 10 series are within 10%", "Open model, real prices. Positive: the model forecast too much")

# 8 ---------- open vs closed
fig, ax = plt.subplots(figsize=(8, 4.8))
for lab, k, c in [("Closed model", ("closed", True), ORANGE), ("Open model", ("open", True), BLUE)]:
    v = mean(k); ax.plot(YEARS, v, color=c, label=lab); ax.plot(2019, v[-1], "o", color=c, ms=8, mec="white", mew=1.5); ax.text(2019.15, v[-1], f"{v[-1]:.0f}%", va="center")
ax.yaxis.set_major_formatter(PCT); ax.set(ylabel="Mean absolute error", ylim=(0, 25), xlim=(2009.8, 2019.9)); ax.set_yticks(range(0, 26, 5)); ax.set_xticks(YEARS); ax.legend(loc="upper left")
save(fig, "08_open_vs_closed.png", "The open model forecasts better than the closed model", "Real prices, trained on 2000–2009, mean of 10 series")

# 9 ---------- dynamic model
fig, axs = plt.subplots(1, 4, figsize=(12.5, 4)); yrs = range(2010, 2030); gi = int(np.argmax(dyn["g"]))
for ax, k, note in zip(axs, [0.65, 1.3, 1.9, 2.2], ["settles", "zigzags, settles", "zigzags for long", "blows up"]):
    base, off = (dyn["simulate"](k, 2009, yrs, dyn["g"], dyn["tgt"], dyn["x_real"][2009] * q) for q in (1.0, 1.1))
    ax.plot([2009, *yrs], [10] + [100 * (off[y][gi] - base[y][gi]) / dyn["tgt"](y)[gi] for y in yrs], color=BLUE); ax.axhline(0, color=MUTED, lw=1.5, ls=(0, (4, 2.7)), zorder=1)
    ax.set_title(f"k = {k:g}: {note}", fontsize=11, loc="left", color=INK); ax.yaxis.set_major_formatter(PCT); ax.set_xticks([2009, 2019, 2029])
axs[0].set_ylabel("Deviation, % of output")
save(fig, "09_dynamic_model.png", "A yearly correction k above 1 causes zigzag", "China/Goods after a 10% shock in 2009, compared with the undisturbed run. The vertical scales differ")

# 10 ---------- outliers
top = outl["big"][:12][::-1]; fig, ax = plt.subplots(figsize=(8, 5.4)); v = [100 * r[2][2019] for r in top]
ax.barh(range(len(top)), v, height=0.55, color=BLUE)
for q, u in enumerate(v): ax.text(u + 5, q, f"{u:+.0f}%", va="center")
ax.set_yticks(range(len(top)), [r[1].replace(", RB", "").replace(" SAR, China", "") for r in top]); ax.tick_params(axis="y", labelcolor=INK); ax.grid(axis="y", visible=False)
ax.xaxis.set_major_formatter(PCT); ax.set(xlabel="Forecast error of real GDP in 2019", xlim=(0, max(v) * 1.12))
save(fig, "10_outlier_countries.png", "Most large misses are oil exporters or countries in crisis", "12 largest errors among economies above 50 billion USD, trend fitted on 2000–2009")

# 11 ---------- step size of the numerical derivative
hs = 10.0 ** -np.arange(1, 13.01, 0.5); L = s["inverse"](np.eye(10) - A); j = m["LAB"].index("RoW/Goods"); xo = np.linalg.solve(np.eye(10) - A, d)
exact = L[:, j].sum() * xo[j]


def world(h):
    C = A.copy(); C[j, j] += h; return s["lu_solve"](s["lu"](np.eye(10) - C), d).sum()


fig, ax = plt.subplots(figsize=(8, 4.8)); f0 = world(0.0)
ax.loglog(hs, [abs((world(h) - f0) / h / exact - 1) for h in hs], color=ORANGE, label="Forward difference")
ax.loglog(hs, [abs((world(h) - world(-h)) / (2 * h) / exact - 1) for h in hs], color=BLUE, label="Central difference")
ax.set(xlabel="Step size h", ylabel="Relative error of the derivative"); ax.legend(loc="upper center")
save(fig, "11_derivative_step.png", "A smaller step is not always better", "Derivative of world output with respect to one coefficient. Left: rounding error, right: truncation error")
