"""Pretest 01: nominal (current USD) GDP, log-linear trend fitted on 2000-2009, forecast 2010-2019.
Five regions (USA, China, Germany, Turkey, RoW) and all countries."""
import json, sys, math
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
D = sys.argv[1]


def load(path):
    out = {}
    for r in json.load(open(path, encoding="utf-8"))[1]:
        if r["value"] is not None:
            out.setdefault(r["countryiso3code"], {})[int(r["date"])] = r["value"]
    return out


meta = json.load(open(f"{D}/countries.json", encoding="utf-8"))[1]
real = {m["id"] for m in meta if m["region"]["value"] != "Aggregates"}
g = load(f"{D}/gdp_all.json")
fit_years = list(range(2000, 2010))
test_years = list(range(2010, 2020))


def fit(series, years):
    t = np.array(years, float) - 2000
    y = np.log([series[yr] for yr in years])
    M = np.column_stack([np.ones_like(t), t])
    a, b = np.linalg.solve(M.T @ M, M.T @ y)  # normal equations (least squares)
    return a, b


def predict(a, b, yr):
    return math.exp(a + b * (yr - 2000))


W = g["WLD"]
regions = {"USA": "USA", "China": "CHN", "Germany": "DEU", "Turkey": "TUR"}
ser = {k: g[v] for k, v in regions.items()}
ser["RoW"] = {y: W[y] - sum(g[c][y] for c in regions.values()) for y in range(2000, 2020)}

for label, yrs in [("fit 2000–2009", fit_years), ("without 2009 (2000–2008)", list(range(2000, 2009)))]:
    print(f"\n=== 5 regions, {label} ===")
    print(f"{'Region':10s} {'b(%/yr)':>9s} {'actual%':>8s} " + " ".join(f"{y}" for y in [2010, 2012, 2015, 2019]))
    preds = {}
    for k, s in ser.items():
        a, b = fit(s, yrs)
        actual_g = (s[2019] / s[2010]) ** (1 / 9) - 1
        preds[k] = {}
        e = {}
        for y in test_years:
            p = predict(a, b, y); preds[k][y] = p; e[y] = p / s[y] - 1
        print(f"{k:10s} {100*(math.exp(b)-1):9.1f} {100*actual_g:8.1f} " + " ".join(f"{100*e[y]:+5.0f}%" for y in [2010, 2012, 2015, 2019]))
    print("  World share error (percentage points), predicted share - actual share:")
    for k, s in ser.items():
        out = []
        for y in [2010, 2015, 2019]:
            tp = preds[k][y] / sum(preds[j][y] for j in ser)
            rp = s[y] / W[y]
            out.append(f"{y}: {100*rp:5.1f}% -> {100*tp:5.1f}% ({100*(tp-rp):+.1f} pp)")
        print(f"  {k:10s} " + " | ".join(out))

print("\n=== All countries (fit 2000–2009) ===")
ok = [c for c in real if c in g and all(y in g[c] for y in range(2000, 2020))]
print("Countries with complete data:", len(ok))
for y in [2010, 2011, 2012, 2015, 2019]:
    errs = np.array([abs(predict(*fit(g[c], fit_years), y) / g[c][y] - 1) for c in ok])
    print(f"{y}: within 5% {np.sum(errs<0.05):3d}, within 10% {np.sum(errs<0.10):3d}, within 20% {np.sum(errs<0.20):3d}, median error {100*np.median(errs):.0f}%")
