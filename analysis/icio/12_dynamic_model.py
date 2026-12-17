"""Dynamic model: output follows its own trend, and each year a share k of the gap to the output
that demand requires is closed.
    target    x*(t) = (I - A)^-1 f^(t)          f^ : demand trend (least squares)
    forecast  p(t)  = x(t-1) * (1 + g)          g  : output's own trend growth
    x(t)            = p(t) + k * (x*(t) - p(t))  k=0: output trend only, k=1: open model
k is calibrated numerically on 2000-2009 data (Newton with numerical derivatives, checked by golden section)."""
import sys, math, runpy
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
ns = runpy.run_path(sys.argv[3], run_name="lib")  # 10_model_and_stability.py
D, FAC, open_model, real_prices, LAB = (ns[k] for k in ["D", "FAC", "open_model", "real_prices", "LAB"])


def fit_ls(vals, yrs):  # ln v = a + b t, normal equations
    t = np.array(yrs, float) - 2000; X = np.column_stack([np.ones_like(t), t])
    return np.linalg.solve(X.T @ X, X.T @ np.log(vals))


f_real = {y: D[y]["F"].sum((0, 1)) * FAC[y] for y in D}
x_real = {y: D[y]["OUT"] * FAC[y] for y in D}


def setup(fit_yrs, A_year):
    cf = np.array([fit_ls([f_real[v][i] for v in fit_yrs], fit_yrs) for i in range(10)])
    cx = np.array([fit_ls([x_real[v][i] for v in fit_yrs], fit_yrs) for i in range(10)])
    g = np.exp(cx[:, 1]) - 1
    L = np.linalg.inv(np.eye(10) - real_prices(open_model(A_year)[0], A_year))  # demand is real
    target = lambda y: L @ np.exp(cf[:, 0] + cf[:, 1] * (y - 2000))
    return g, target


def simulate(k, start, years, g, target, x0):
    x = x0.copy(); path = {}
    for y in years:
        p = x * (1 + g)
        x = p + k * (target(y) - p)
        path[y] = x
    return path


def loss(k, start, years, g, target):  # sum of squared log errors
    path = simulate(k, start, years, g, target, x_real[start])
    return sum(np.sum(np.log(path[y] / x_real[y]) ** 2) for y in years)


def newton_min(fun, k0=0.5, h=1e-4, tol=1e-8):
    k = k0
    for it in range(50):
        f0, fp, fm = fun(k), fun(k + h), fun(k - h)
        d1, d2 = (fp - fm) / (2 * h), (fp - 2 * f0 + fm) / h ** 2   # numerical derivatives
        step = -d1 / d2 if d2 > 0 else -0.1 * np.sign(d1)
        k = min(max(k + step, 0.0), 1.95)
        if abs(step) < tol: break
    return k, it + 1


def golden(fun, a=0.0, b=1.95, tol=1e-6):
    r = (math.sqrt(5) - 1) / 2; c, d = b - r * (b - a), a + r * (b - a); n = 0
    while b - a > tol:
        if fun(c) < fun(d): b, d = d, c; c = b - r * (b - a)
        else: a, c = c, d; d = a + r * (b - a)
        n += 1
    return (a + b) / 2, n


print("=== 1) Calibrating k (2000–2009 data only) ===")
cal = {}
for lab, fit_yrs, sim_start, sim_years, Ay in [
        ("In-sample: fit 2000–2009, run 2001–2009", list(range(2000, 2010)), 2000, list(range(2001, 2010)), 2000),
        ("Validation: fit 2000–2006, run 2007–2009", list(range(2000, 2007)), 2006, [2007, 2008, 2009], 2006)]:
    g, tgt = setup(fit_yrs, Ay)
    fun = lambda k: loss(k, sim_start, sim_years, g, tgt)
    kn, itn = newton_min(fun); kg, itg = golden(fun)
    grid = min(np.linspace(0, 1.95, 391), key=fun)
    cal[lab] = kn
    print(f"  {lab}\n    Newton (numerical derivative): k = {kn:.3f} ({itn} iterations) | golden section: k = {kg:.3f} ({itg} iterations) | grid: k = {grid:.3f}")
    print(f"    error (sum of squared logs): k=0: {fun(0):.4f}, k=1: {fun(1):.4f}, k*={kn:.2f}: {fun(kn):.4f}")

print("\n=== 2) Stability: zigzag and explosion vs k (start 10% off and compare with the undisturbed run, 20 years) ===")
g, tgt = setup(list(range(2000, 2010)), 2009)
gi = int(np.argmax(g))
print(f"  Theory: the deviation of series i is multiplied each year by (1−k)(1+g_i). Zigzag: k > 1. It grows in dollars when k > 1+1/(1+g_i);")
print(f"  the fastest-growing series sets the limit: {LAB[gi]}, g = {100*g[gi]:.1f}%, k > {1+1/(1+g[gi]):.2f}")
for k in [0.3, 0.7, 1.0, 1.3, 1.7, 1.85, 1.9, 2.0, 2.2]:
    yrs = range(2010, 2030)
    base, off = (simulate(k, 2009, yrs, g, tgt, x_real[2009] * s) for s in (1.0, 1.1))
    dev = np.array([off[y] - base[y] for y in yrs])
    rel = dev / np.array([tgt(y) for y in yrs])
    flips = int((dev[1:] * dev[:-1] < 0).sum(0).max())
    ratio = lambda v: np.max(np.abs(v[-1]) / np.abs(v[0])) if k != 1.0 else 0.0
    ra, rr = ratio(dev), ratio(rel)
    state = "settles" if ra < 1 else ("grows in dollars, shrinks relative to output" if rr < 1 else "blows up")
    print(f"  k = {k:.2f}: worst series, deviation after 20 years vs first year: ×{ra:.2g} in dollars, ×{rr:.2g} relative to output; "
          f"direction changes {flips}/19 → {state}")

print("\n=== 3) Forecast 2010–2019 (trained on 2000–2009, started from 2009) ===")
TY = [2010, 2012, 2015, 2019]


def run(k):
    path = simulate(k, 2009, range(2010, 2020), g, tgt, x_real[2009])
    return {y: path[y] / x_real[y] - 1 for y in range(2010, 2020)}


res = {}
for lab, k in [("k=0 (output trend only)", 0.0), ("k=1 (open model)", 1.0)] + \
              [(f"k*={v:.2f} ({'in-sample' if 'In-sample' in n else 'validation'})", v) for n, v in cal.items()]:
    e = run(k); res[lab] = e
    print(f"  {lab:34s} " + " | ".join(f"{y}: mean {100*np.mean(np.abs(e[y])):5.1f}%, {int(np.sum(np.abs(e[y])<.1)):2d}/10" for y in TY))

print("\n=== 4) Uncertainty band (k=1, by horizon; absolute error of the 10 series) ===")
e = res["k=1 (open model)"]
for h, y in enumerate(range(2010, 2020), 1):
    a = np.sort(np.abs(e[y]))
    print(f"  {h:2d} years ahead: median {100*np.median(a):4.1f}%, 80% of series within {100*np.quantile(a, .8):4.1f}%, worst {100*a[-1]:4.1f}% ({LAB[int(np.argmax(np.abs(e[y])))]})")
