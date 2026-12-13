"""Pretest 02: nominal vs real GDP; free run vs one-year-ahead (refit every year)."""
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


def fit(s, yrs):
    t = np.array(yrs, float) - 2000; y = np.log([s[v] for v in yrs])
    M = np.column_stack([np.ones_like(t), t]); return np.linalg.solve(M.T @ M, M.T @ y)


def pred(ab, yr): return math.exp(ab[0] + ab[1] * (yr - 2000))


for name, f in [("Nominal USD (current)", "gdp_all.json"), ("Real (constant 2015 USD)", "gdpreal_all.json")]:
    g = load(f"{D}/{f}")
    print(f"\n##### {name}")
    regions = {"USA": "USA", "China": "CHN", "Germany": "DEU", "Turkey": "TUR"}
    ser = {k: g[v] for k, v in regions.items()}
    ser["RoW"] = {y: g["WLD"][y] - sum(g[c][y] for c in regions.values()) for y in range(2000, 2020)}
    print("Free run (fit 2000–2009) error:")
    for k, s in ser.items():
        ab = fit(s, list(range(2000, 2010)))
        print(f"  {k:9s} " + " ".join(f"{y}:{100*(pred(ab,y)/s[y]-1):+5.0f}%" for y in [2010, 2012, 2015, 2019]))
    print("One year ahead (refit on the last 10 years every year) error:")
    for k, s in ser.items():
        e = [100 * (pred(fit(s, list(range(y - 10, y))), y) / s[y] - 1) for y in range(2010, 2020)]
        print(f"  {k:9s} mean |error| {np.mean(np.abs(e)):.1f}%, worst {max(e, key=abs):+.0f}%")
    ok = [c for c in real if c in g and all(y in g[c] for y in range(2000, 2020))]
    print(f"All countries ({len(ok)}), free run:")
    for y in [2010, 2012, 2015, 2019]:
        errs = np.array([abs(pred(fit(g[c], list(range(2000, 2010))), y) / g[c][y] - 1) for c in ok])
        print(f"  {y}: within 5% {np.sum(errs<.05):3d}, within 10% {np.sum(errs<.10):3d}, median {100*np.median(errs):.0f}%")
    errs = np.array([abs(pred(fit(g[c], list(range(y - 10, y))), y) / g[c][y] - 1) for c in ok for y in range(2010, 2020)])
    print(f"All countries, one year ahead: {100*np.mean(errs<.05):.0f}% of forecasts within 5%, {100*np.mean(errs<.10):.0f}% within 10%")
