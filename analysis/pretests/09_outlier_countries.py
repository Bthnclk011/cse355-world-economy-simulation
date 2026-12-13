"""Pretest 09: outlier countries. Real GDP, 2000-2009 exponential trend, 2010-2019 test."""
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


meta = json.load(open(f"{D}/countries.json", encoding="utf-8"))[1]
name = {m["id"]: m["name"] for m in meta if m["region"]["value"] != "Aggregates"}
G = load("gdpreal_all")
FIT = list(range(2000, 2010))
rows = []
for c in name:
    if c in G and all(y in G[c] for y in range(2000, 2020)):
        t = np.array(FIT) - 2000.; X = np.column_stack([t**0, t])
        a, b = np.linalg.solve(X.T @ X, X.T @ np.log([G[c][y] for y in FIT]))
        e = {y: math.exp(a + b*(y-2000)) / G[c][y] - 1 for y in range(2010, 2020)}
        g_fit = math.exp(b) - 1; g_act = (G[c][2019]/G[c][2009])**0.1 - 1
        rows.append((c, name[c], e, g_fit, g_act, G[c][2019]))
rows.sort(key=lambda r: -abs(r[2][2019]))
big = [r for r in rows if r[5] > 5e10]  # economies above 50 billion USD in 2019
print(f"Countries: {len(rows)}, of which {len(big)} above 50 billion USD\n")
print("Within 10% in 2019:", sum(abs(r[2][2019]) < .1 for r in rows), "/", len(rows),
      "| large economies:", sum(abs(r[2][2019]) < .1 for r in big), "/", len(big))
print("\nTop 20 outliers among large economies (2019 error; + = model over-predicted):")
print(f"  {'Country':28s} {'2012':>6s} {'2015':>6s} {'2019':>6s}  trend growth → actual 2010-19")
for c, n, e, gf, ga, _ in big[:20]:
    print(f"  {n[:28]:28s} {100*e[2012]:+5.0f}% {100*e[2015]:+5.0f}% {100*e[2019]:+5.0f}%   {100*gf:4.1f}% → {100*ga:4.1f}%")
