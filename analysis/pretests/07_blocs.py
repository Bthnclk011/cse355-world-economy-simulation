"""Pretest 07: 5 blocs (USA, EU, China, Turkey, RoW) x 2 sectors (Goods = agriculture+industry, Services).
Nominal -> real (bloc GDP deflator), 2000-2009 LS trend, 2010-2019 test."""
import json, sys, math
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
D = sys.argv[1]


def load(p):
    out = {}
    for r in json.load(open(f"{D}/{p}.json", encoding="utf-8"))[1]:
        if r["value"] is not None:
            out.setdefault(r["countryiso3code"], {})[int(r["date"])] = r["value"]
    return out


Y = range(2000, 2020); TY = [2010, 2012, 2015, 2019]
REG = {"USA": "USA", "EU": "EUU", "China": "CHN", "Turkey": "TUR"}
gn, gr = load("NY.GDP.MKTP.CD"), load("NY.GDP.MKTP.KD")
agr, ind, srv = load("NV.AGR.TOTL.CD"), load("NV.IND.TOTL.CD"), load("NV.SRV.TOTL.CD")


def blk(t, r, y):
    return t["WLD"][y] - sum(t[c][y] for c in REG.values()) if r == "RoW" else t[REG[r]][y]


blocs = list(REG) + ["RoW"]
fac = {r: {y: blk(gr, r, y) / blk(gn, r, y) for y in Y} for r in blocs}
S = {}
for r in blocs:
    S[(r, "Goods")] = {"nom": {y: blk(agr, r, y) + blk(ind, r, y) for y in Y}}
    S[(r, "Services")] = {"nom": {y: blk(srv, r, y) for y in Y}}
    for s in ["Goods", "Services"]:
        S[(r, s)]["real"] = {y: S[(r, s)]["nom"][y] * fac[r][y] for y in Y}


def ls(s, yrs, lam=1.0):
    t = np.array(yrs, float) - 2000; w = np.array([lam ** (yrs[-1] - y) for y in yrs])
    X = np.column_stack([np.ones_like(t), t]); W = np.diag(w)
    a, b = np.linalg.solve(X.T @ W @ X, X.T @ W @ np.log([s[v] for v in yrs]))
    return lambda yr: math.exp(a + b * (yr - 2000))


flat = lambda s, yrs: (lambda yr: s[yrs[-1]])


def grow5(s, yrs):
    g = (s[yrs[-1]] / s[yrs[-6]]) ** 0.2
    return lambda yr: s[yrs[-1]] * g ** (yr - yrs[-1])


FIT = list(range(2000, 2010))


def run(kind, model, rolling=False, yrs=FIT, **kw):
    e = {}
    for k, d in S.items():
        e[k] = {}
        for y in range(2010, 2020):
            f = model(d[kind], list(range(y - 10, y)) if rolling else yrs, **kw)
            e[k][y] = f(y) / d[kind][y] - 1
    return e


def line(lab, e):
    n = len(e)
    print(f"  {lab:34s} " + " | ".join(
        f"{y}: {sum(abs(v[y])<.10 for v in e.values()):2d}/{n} within 10%, mean {100*np.mean([abs(v[y]) for v in e.values()]):4.1f}%" for y in TY))


print("=== 1) Nominal vs real (free run) ===")
line("Nominal USD", run("nom", ls)); line("Real", run("real", ls))
print("\n=== 2) Naive benchmarks (real) ===")
line("Our model: LS trend", run("real", ls))
line("2009 value held", run("real", flat))
line("Last 5 years' growth", run("real", grow5))
print("\n=== 3) Free run vs refitting every year (real) ===")
line("Free run", run("real", ls)); line("Refit every year", run("real", ls, rolling=True))
print("\n=== 4) Robustness: fit window (real) ===")
for lab, yrs, lam in [("2000–2009", FIT, 1), ("2000–2008", list(range(2000, 2009)), 1),
                      ("2002–2009", list(range(2002, 2010)), 1), ("2000–2009 weighted λ=0.8", FIT, .8)]:
    line(lab, run("real", ls, yrs=yrs, lam=lam))
print("\n=== 5) Per series (real, free run) ===")
for k, v in run("real", ls).items():
    print(f"  {k[0]+' / '+k[1]:18s} " + " ".join(f"{y}:{100*v[y]:+4.0f}%" for y in TY))
print("\n=== 6) Per series (nominal USD, free run) — exchange rate effect ===")
for k, v in run("nom", ls).items():
    print(f"  {k[0]+' / '+k[1]:18s} " + " ".join(f"{y}:{100*v[y]:+4.0f}%" for y in TY))
