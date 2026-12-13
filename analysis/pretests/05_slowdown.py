"""Pretest 05: can the slowdown be built into the model? (1) linear trend, (2) quadratic trend, (3) convergence model.
Only 2000-2009 data is used for fitting; 2010-2019 is the test."""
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


meta = json.load(open(f"{D}/countries.json", encoding="utf-8"))[1]
real = {m["id"] for m in meta if m["region"]["value"] != "Aggregates"}
G, P = load("gdpreal_all.json"), load("pop_all.json")
Y = range(2000, 2020); FIT = list(range(2000, 2010))
REG = {"USA": "USA", "China": "CHN", "Germany": "DEU", "Turkey": "TUR"}
gdp = {r: G[c] for r, c in REG.items()}; pop = {r: P[c] for r, c in REG.items()}
gdp["RoW"] = {y: G["WLD"][y] - sum(G[c][y] for c in REG.values()) for y in Y}
pop["RoW"] = {y: P["WLD"][y] - sum(P[c][y] for c in REG.values()) for y in Y}


def lsq(X, y):  # normal equations
    return np.linalg.solve(X.T @ X, X.T @ y)


def linear(s):
    t = np.array(FIT) - 2000.; c = lsq(np.column_stack([t**0, t]), np.log([s[y] for y in FIT]))
    return lambda y: math.exp(c[0] + c[1]*(y-2000))


def quad(s):
    t = np.array(FIT) - 2000.; c = lsq(np.column_stack([t**0, t, t**2]), np.log([s[y] for y in FIT]))
    return lambda y: math.exp(c[0] + c[1]*(y-2000) + c[2]*(y-2000)**2)


# Convergence: per-capita growth = a + b*ln(income/US income), fitted across countries on 2000-2009
xs, gs = [], []
for c in real:
    if c in G and c in P and all(y in G[c] and y in P[c] for y in FIT):
        pc0, pc1 = G[c][2000]/P[c][2000], G[c][2009]/P[c][2009]
        xs.append(math.log(pc0 / (G["USA"][2000]/P["USA"][2000]))); gs.append((pc1/pc0)**(1/9) - 1)
xs, gs = np.array(xs), np.array(gs)
a, b = lsq(np.column_stack([xs**0, xs]), gs)
print(f"Convergence regression ({len(xs)} countries, 2000–2009): growth = {a:.4f} + ({b:.4f})·ln(income/US)")
print(f"  → {100*a:.1f}%/yr at US income; {100*(a+b*math.log(.5)):.1f}% at half; {100*(a+b*math.log(.1)):.1f}% at one tenth\n")


def convergence(r):
    popg = (pop[r][2009]/pop[r][2000])**(1/9)
    pcu = G["USA"][2009]/P["USA"][2009]; pc = gdp[r][2009]/pop[r][2009]; pp = pop[r][2009]
    path = {}
    for y in range(2010, 2020):
        g = a + b*math.log(pc/pcu)
        pc *= 1 + g; pcu *= 1 + a; pp *= popg
        path[y] = pc*pp
    return lambda y: path[y]


models = {"Linear trend": lambda r: linear(gdp[r]), "Quadratic trend": lambda r: quad(gdp[r]), "Convergence model": convergence}
print(f"{'Region':9s} {'Model':18s} " + " ".join(f"{y:>6d}" for y in [2010, 2012, 2015, 2019]))
summ = {m: {y: [] for y in [2010, 2012, 2015, 2019]} for m in models}
for r in gdp:
    for m, mk in models.items():
        f = mk(r); e = {y: f(y)/gdp[r][y]-1 for y in [2010, 2012, 2015, 2019]}
        for y in e: summ[m][y].append(abs(e[y]))
        print(f"{r:9s} {m:18s} " + " ".join(f"{100*e[y]:+5.0f}%" for y in e))
    print()
print("Mean |error|:")
for m in models:
    print(f"  {m:18s} " + " ".join(f"{y}: {100*np.mean(v):4.1f}%" for y, v in summ[m].items()))
