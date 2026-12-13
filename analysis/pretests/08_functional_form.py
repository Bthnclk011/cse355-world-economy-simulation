"""Pretest 08: model selection among 4 functional forms, 5 blocs x 2 sectors (real).
Fit 2000-2009, test 2010-2019. Also a selection rule using only 2000-2009:
fit 2000-2006, validate on 2007-2009, pick the best form, refit on 2000-2009."""
import json, sys, math
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
DEU, DALL = sys.argv[1], sys.argv[2]


def load(d, p):
    out = {}
    for r in json.load(open(f"{d}/{p}.json", encoding="utf-8"))[1]:
        if r["value"] is not None:
            out.setdefault(r["countryiso3code"], {})[int(r["date"])] = r["value"]
    return out


Y = range(2000, 2020)
REG = {"USA": "USA", "EU": "EUU", "China": "CHN", "Turkey": "TUR"}
blocs = list(REG) + ["RoW"]
gn, gr = load(DEU, "NY.GDP.MKTP.CD"), load(DEU, "NY.GDP.MKTP.KD")
agr, ind, srv = (load(DEU, f"NV.{s}.TOTL.CD") for s in ["AGR", "IND", "SRV"])
G, P = load(DALL, "gdpreal_all"), load(DALL, "pop_all")
meta = json.load(open(f"{DALL}/countries.json", encoding="utf-8"))[1]
real_c = {m["id"] for m in meta if m["region"]["value"] != "Aggregates"}


def blk(t, r, y):
    return t["WLD"][y] - sum(t[c][y] for c in REG.values()) if r == "RoW" else t[REG[r]][y]


S = {}
for r in blocs:
    f = {y: blk(gr, r, y) / blk(gn, r, y) for y in Y}
    S[(r, "Goods")] = {y: (blk(agr, r, y) + blk(ind, r, y)) * f[y] for y in Y}
    S[(r, "Services")] = {y: blk(srv, r, y) * f[y] for y in Y}


# ---------- 1) Exponential: ln y = a + b t  (linear least squares) ----------
def fit_exp(s, yrs):
    t = np.array(yrs, float) - 2000
    X = np.column_stack([np.ones_like(t), t])
    a, b = np.linalg.solve(X.T @ X, X.T @ np.log([s[v] for v in yrs]))
    return lambda yr: math.exp(a + b * (yr - 2000))


# ---------- 2) Quadratic: ln y = a + b t + q t^2 ----------
def fit_quad(s, yrs):
    t = np.array(yrs, float) - 2000
    X = np.column_stack([np.ones_like(t), t, t * t])
    c = np.linalg.solve(X.T @ X, X.T @ np.log([s[v] for v in yrs]))
    return lambda yr: math.exp(c[0] + c[1] * (yr - 2000) + c[2] * (yr - 2000) ** 2)


# ---------- 3) Logistic: y = K / (1 + e^{-r (t - t0)}) ----------
# Cannot be linearised -> nonlinear least squares with a hand-written Levenberg-Marquardt (Newton family).
# Unconstrained parameters: K = ymax*(1+e^u), r = e^v, t0 free. Residual: ln y - ln model.
LOG_STATS = []


def fit_logistic(s, yrs):
    t = np.array(yrs, float) - 2000
    y = np.log([s[v] for v in yrs])
    ymax = math.exp(y.max())

    def model(p, tt):
        K = ymax * (1 + math.exp(p[0])); r = math.exp(p[1])
        return math.log(K) - np.log1p(np.exp(-r * (tt - p[2])))

    b = np.polyfit(t, y, 1)[0]
    p = np.array([math.log(1.0), math.log(max(b, 1e-3) * 1.5), t[-1]])  # start: K = 2*ymax
    lam, it = 1e-2, 0
    for it in range(200):
        res = y - model(p, t)
        J = np.empty((len(t), 3)); h = 1e-6
        for j in range(3):  # numerical derivative
            dp = np.zeros(3); dp[j] = h
            J[:, j] = (model(p + dp, t) - model(p - dp, t)) / (2 * h)
        A = J.T @ J; g = J.T @ res
        step = np.linalg.solve(A + lam * np.diag(np.diag(A) + 1e-12), g)
        pn = p + step
        if np.sum((y - model(pn, t)) ** 2) < np.sum(res ** 2):
            p, lam = pn, lam / 3
            if np.linalg.norm(step) < 1e-10: break
        else:
            lam *= 5
    K = ymax * (1 + math.exp(p[0]))
    LOG_STATS.append((it + 1, K / ymax, np.linalg.cond(A)))
    return lambda yr: math.exp(model(p, np.array([yr - 2000.0]))[0])


# ---------- 4) Convergence: per-capita growth = a + b ln(income/US income) ----------
FITC = list(range(2000, 2010))
xs, gs = [], []
for c in real_c:
    if c in G and c in P and all(v in G[c] and v in P[c] for v in FITC):
        pc0, pc1 = G[c][2000] / P[c][2000], G[c][2009] / P[c][2009]
        xs.append(math.log(pc0 / (G["USA"][2000] / P["USA"][2000]))); gs.append((pc1 / pc0) ** (1 / 9) - 1)
X = np.column_stack([np.ones(len(xs)), xs]); ca, cb = np.linalg.solve(X.T @ X, X.T @ np.array(gs))


def bloc_g(r):
    return {y: (G["WLD"][y] - sum(G[c][y] for c in REG.values())) if r == "RoW" else G[REG[r]][y] for y in Y}


def bloc_p(r):
    return {y: (P["WLD"][y] - sum(P[c][y] for c in REG.values())) if r == "RoW" else P[REG[r]][y] for y in Y}


def fit_conv_for(r):
    def fit(s, yrs):
        last = yrs[-1]; g, p = bloc_g(r), bloc_p(r)
        popg = (p[last] / p[yrs[0]]) ** (1 / (last - yrs[0]))
        pc, pcu, pp = g[last] / p[last], G["USA"][last] / P["USA"][last], p[last]
        path = {last: pc * pp}
        for yr in range(last + 1, 2020):
            pc *= 1 + ca + cb * math.log(pc / pcu); pcu *= 1 + ca; pp *= popg
            path[yr] = pc * pp
        return lambda yr: s[last] * path[yr] / path[last]  # the sector follows its bloc's path
    return fit


FORMS = {"Exponential": lambda r: fit_exp, "Quadratic": lambda r: fit_quad,
         "Logistic": lambda r: fit_logistic, "Convergence": fit_conv_for}
TY = [2010, 2012, 2015, 2019]
FIT = list(range(2000, 2010))

print(f"Convergence regression: growth = {ca:.4f} + ({cb:.4f})·ln(income/US)\n")
err = {m: {} for m in FORMS}
for m, mk in FORMS.items():
    for k, s in S.items():
        f = mk(k[0])(s, FIT)
        err[m][k] = {y: f(y) / s[y] - 1 for y in range(2010, 2020)}

print("=== Mean |error| and number of series within 10% (fit 2000–2009) ===")
for m in FORMS:
    e = err[m]
    print(f"  {m:12s} " + " | ".join(
        f"{y}: mean {100*np.mean([abs(v[y]) for v in e.values()]):5.1f}%, {sum(abs(v[y])<.1 for v in e.values()):2d}/10" for y in TY))

print("\n=== 2019 error per series ===")
print(f"  {'Series':18s} " + " ".join(f"{m:>12s}" for m in FORMS))
for k in S:
    print(f"  {k[0]+' / '+k[1]:18s} " + " ".join(f"{100*err[m][k][2019]:+11.0f}%" for m in FORMS))

n = len(S)
its = [a for a, _, _ in LOG_STATS[:n]]; Ks = [b for _, b, _ in LOG_STATS[:n]]; cs = [c for _, _, c in LOG_STATS[:n]]
print(f"\nLogistic (Levenberg–Marquardt): iterations {min(its)}–{max(its)}, "
      f"saturation K / last value = {min(Ks):.1f} – {max(Ks):.3g}, condition number of JᵀJ {min(cs):.1e} – {max(cs):.1e}")

# ---------- Selection rule: uses 2000-2009 data only ----------
VAL = [2007, 2008, 2009]
chosen, sel_err = {}, {}
for k, s in S.items():
    best = None
    for m, mk in FORMS.items():
        if m == "Convergence":
            continue  # the convergence path starts after 2009; not defined on the validation window
        f = mk(k[0])(s, list(range(2000, 2007)))
        v = np.mean([abs(f(y) / s[y] - 1) for y in VAL])
        if best is None or v < best[0]:
            best = (v, m)
    chosen[k] = best[1]
    sel_err[k] = err[best[1]][k]
print("\n=== Selection rule (fit 2000–2006, validate 2007–2009, refit the winner on 2000–2009) ===")
print("  Chosen forms: " + ", ".join(f"{k[0]}/{k[1]}: {m}" for k, m in chosen.items()))
print("  Result       " + " | ".join(
    f"{y}: mean {100*np.mean([abs(v[y]) for v in sel_err.values()]):5.1f}%, {sum(abs(v[y])<.1 for v in sel_err.values()):2d}/10" for y in TY))
