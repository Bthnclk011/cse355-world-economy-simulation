"""Pretest 03: 5 regions x 3 sectors. Convert nominal value added to real with the GDP deflator,
fit a 2000-2009 log-linear trend, forecast 2010-2019, compare with naive benchmarks."""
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


YEARS = range(2000, 2020)
REG = {"USA": "USA", "China": "CHN", "Germany": "DEU", "Turkey": "TUR"}
SEC = {"Agriculture": "AGR", "Industry": "IND", "Services": "SRV"}

gdp_n, gdp_r = load(f"{D}/gdp_all.json"), load(f"{D}/gdpreal_all.json")
sec_n = {s: load(f"{D}/NV.{c}.TOTL.CD.json") for s, c in SEC.items()}


def rest(table, y):
    return table["WLD"][y] - sum(table[c][y] for c in REG.values())


# regional GDP deflator factor: real / nominal
factor = {r: {y: gdp_r[c][y] / gdp_n[c][y] for y in YEARS} for r, c in REG.items()}
factor["RoW"] = {y: rest(gdp_r, y) / rest(gdp_n, y) for y in YEARS}

series = {}  # (region, sector) -> {"nom": {y: v}, "real": {y: v}}
for r in list(REG) + ["RoW"]:
    for s in SEC:
        nom = {y: rest(sec_n[s], y) for y in YEARS} if r == "RoW" else {y: sec_n[s][REG[r]][y] for y in YEARS}
        series[(r, s)] = {"nom": nom, "real": {y: nom[y] * factor[r][y] for y in YEARS}}


def ls_trend(s, yrs):
    t = np.array(yrs, float) - 2000
    y = np.log([s[v] for v in yrs])
    M = np.column_stack([np.ones_like(t), t])
    a, b = np.linalg.solve(M.T @ M, M.T @ y)  # normal equations
    return lambda yr: math.exp(a + b * (yr - 2000))


def naive_flat(s, yrs):
    last = s[yrs[-1]]
    return lambda yr: last


def naive_growth(s, yrs):  # average growth of the last 5 years
    g = (s[yrs[-1]] / s[yrs[-6]]) ** (1 / 5)
    return lambda yr: s[yrs[-1]] * g ** (yr - yrs[-1])


def evaluate(kind, model, fit_yrs):
    errs = {}
    for key, d in series.items():
        f = model(d[kind], fit_yrs)
        errs[key] = {y: f(y) / d[kind][y] - 1 for y in range(2010, 2020)}
    return errs


def summary(errs, label):
    parts = []
    for y in [2010, 2012, 2015, 2019]:
        e = np.array([abs(v[y]) for v in errs.values()])
        parts.append(f"{y}: {np.sum(e<.05):2d}/15 (5%), {np.sum(e<.10):2d}/15 (10%), mean {100*e.mean():4.1f}%")
    print(f"  {label:32s} " + " | ".join(parts))


if __name__ == "__main__":
    FIT = list(range(2000, 2010))
    print("=== A) Nominal vs real, log-linear trend (fit 2000–2009) ===")
    for kind in ["nom", "real"]:
        summary(evaluate(kind, ls_trend, FIT), "nominal USD" if kind == "nom" else "real (deflated)")

    print("\n=== B) Real data vs naive benchmarks ===")
    summary(evaluate("real", ls_trend, FIT), "Our model: LS trend")
    summary(evaluate("real", naive_flat, FIT), "Naive 1: 2009 value held")
    summary(evaluate("real", naive_growth, FIT), "Naive 2: last 5 years' growth")

    print("\n=== C) Robustness: fit window ===")
    for lab, yrs in [("2000–2009", FIT), ("2000–2008 (without 2009)", list(range(2000, 2009))),
                     ("2002–2009", list(range(2002, 2010))), ("2004–2009", list(range(2004, 2010)))]:
        summary(evaluate("real", ls_trend, yrs), lab)

    print("\n=== D) Real, LS trend: error per series ===")
    errs = evaluate("real", ls_trend, FIT)
    print(f"  {'Series':24s} " + " ".join(f"{y:>6d}" for y in [2010, 2012, 2015, 2019]))
    for (r, s), e in errs.items():
        print(f"  {r+' / '+s:24s} " + " ".join(f"{100*e[y]:+5.0f}%" for y in [2010, 2012, 2015, 2019]))
