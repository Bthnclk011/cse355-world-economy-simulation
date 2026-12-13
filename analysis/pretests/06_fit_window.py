"""Pretest 06: real GDP of 5 regions with different fit windows and weighted least squares. Test: 2010-2019."""
import json, sys, math
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
D = sys.argv[1]


def load(p):
    out = {}
    for r in json.load(open(f"{D}/{p}", encoding="utf-8"))[1]:
        if r["value"] is not None:
            out.setdefault(r["countryiso3code"], {})[int(r["date"])] = r["value"]
    return out


G = load("NY.GDP.MKTP.KD.json")
REG = {"USA": "USA", "China": "CHN", "Germany": "DEU", "Turkey": "TUR"}
gdp = {r: G[c] for r, c in REG.items()}
gdp["RoW"] = {y: G["WLD"][y] - sum(G[c][y] for c in REG.values()) for y in range(1990, 2020)}


def wls(s, yrs, lam=1.0, last=2009):
    t = np.array(yrs, float) - 2000
    w = np.array([lam ** (last - y) for y in yrs])          # recent years weigh more
    X = np.column_stack([np.ones_like(t), t]); y = np.log([s[v] for v in yrs])
    W = np.diag(w)
    a, b = np.linalg.solve(X.T @ W @ X, X.T @ W @ y)          # weighted normal equations
    return lambda yr: math.exp(a + b * (yr - 2000)), b


models = {
    "A) 2000–2009 (current)":           dict(yrs=list(range(2000, 2010))),
    "B) Slices 90-92, 99-01, 07-09":    dict(yrs=[1990, 1991, 1992, 1999, 2000, 2001, 2007, 2008, 2009]),
    "C) 1990–2009, unweighted":         dict(yrs=list(range(1990, 2010))),
    "D) 1990–2009, weighted λ=0.9":     dict(yrs=list(range(1990, 2010)), lam=0.9),
    "E) 1990–2009, weighted λ=0.8":     dict(yrs=list(range(1990, 2010)), lam=0.8),
}
TY = [2010, 2012, 2015, 2019]
print(f"{'Model':34s} " + " ".join(f"{r:>17s}" for r in gdp) + "   mean|err| " + " ".join(str(y) for y in TY))
for name, kw in models.items():
    cells, avg = [], {y: [] for y in TY}
    for r, s in gdp.items():
        f, b = wls(s, kw["yrs"], kw.get("lam", 1.0))
        e = {y: f(y) / s[y] - 1 for y in TY}
        for y in TY: avg[y].append(abs(e[y]))
        cells.append(f"g{100*(math.exp(b)-1):4.1f}% 19:{100*e[2019]:+4.0f}%")
    print(f"{name:34s} " + " ".join(f"{c:>17s}" for c in cells) + "   " + " ".join(f"{100*np.mean(avg[y]):4.1f}%" for y in TY))
print("\ng = fitted annual growth; 19 = 2019 forecast error")
print("Actual 2010–2019 annual growth: " + ", ".join(f"{r} {100*((s[2019]/s[2010])**(1/9)-1):.1f}%" for r, s in gdp.items()))
