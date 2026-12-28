"""Build demo/index.html: one self-contained page that works without internet. Run through run_all.py.
Every number on the page comes from the analysis code, so the page follows the model when it changes."""
import json, runpy, sys
from pathlib import Path
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
m = runpy.run_path(sys.argv[3], run_name="lib")                                    # 10_model_and_stability.py
s = runpy.run_path(str(ROOT / "analysis" / "icio" / "solvers.py"))
map_ = runpy.run_path(str(HERE / "make_map.py"), run_name="lib")
WB_ALL = Path(sys.argv[4])
YEARS, TEST = list(range(2000, 2020)), list(range(2010, 2020)); FIT = YEARS[:10]
sig = lambda a, d=5: [float(f"{v:.{d}g}") for v in np.asarray(a).ravel()]


# ---------- 1) solver race ----------
def system(T, b, labels):
    B = np.eye(len(b)) - T; ref = np.linalg.solve(B, b)
    grid = np.round(np.arange(0.8, 1.96, 0.05), 2)
    its = {w: s["sor"](B, b, w, ref=ref)[1] for w in grid}
    best = min((w for w in grid if its[w]), key=lambda w: its[w])
    return {"T": T.tolist(), "b": b.tolist(), "ref": ref.tolist(), "labels": labels, "best": float(best),
            "expect": {"round": m["relax_iter"](T, b)[0], "jacobi": s["jacobi"](B, b, ref=ref)[1],
                       "gs": s["gauss_seidel"](B, b, ref=ref)[1], "sor": its[best]}}


A, d = m["open_model"](2009); M, e, _ = m["closed_model"](2009)
data = {"solver": {"closed": system(M, e, m["LAB"] + [f"{b}/Households" for b in m["BLOCS"]]), "open": system(A, d, m["LAB"])}}

# ---------- 2) five blocs, dollars and real prices ----------
data["blocs"] = {"names": m["BLOCS"]}
for key, real in [("usd", False), ("real", True)]:
    err = m["forecast"]("open", real)
    act = {y: m["D"][y]["OUT"] * (m["FAC"][y] if real else 1) / 1e6 for y in YEARS}      # trillion USD
    tot = lambda v: v.reshape(5, 2).sum(1)
    data["blocs"][key] = {"actual": [sig([tot(act[y])[b] for y in YEARS]) for b in range(5)],
                          "forecast": [sig([tot(act[y] * (1 + err[y]))[b] for y in TEST]) for b in range(5)],
                          "error": sig([100 * np.mean(np.abs(err[y])) for y in TEST])}


# ---------- 3) countries: the same open model with 96 entities x 2 sectors ----------
def world_bank(name):
    out = {}
    for r in json.load(open(WB_ALL / name, encoding="utf-8"))[1]:
        if r["value"] is not None: out.setdefault(r["countryiso3code"], {})[int(r["date"])] = r["value"]
    return out


c = np.load(ROOT / "data" / "processed" / "icio_countries.npz"); E = [str(v) for v in c["entities"]]; n = 2 * len(E)
nominal, real = world_bank("gdp_all.json"), world_bank("gdpreal_all.json")
own = [e for e in E if all(y in nominal.get(e, {}) and y in real.get(e, {}) for y in YEARS)]


def factor(e, y):  # real/nominal; regions without their own series share the factor of the rest of the world
    if e in own: return real[e][y] / nominal[e][y]
    return (real["WLD"][y] - sum(real[q][y] for q in own)) / (nominal["WLD"][y] - sum(nominal[q][y] for q in own))


FAC = np.array([np.repeat([factor(e, y) for e in E], 2) for y in YEARS])
f, x = c["f"] * FAC, c["x"] * FAC; base = YEARS.index(2009)
A9 = FAC[base][:, None] * (c["Z2009"] / c["x"][base]) / FAC[base]
F = s["lu"](np.eye(n) - A9)                                                              # one factorisation, ten forecast years
trends = [m["trend"](f[:10, i], FIT) for i in range(n)]
pred = np.array([s["lu_solve"](F, np.array([t(y) for t in trends])) for y in TEST])
series_err = pred / x[10:] - 1
data["countryError"] = sig([100 * np.mean(np.abs(v)) for v in series_err])

shapes = json.load(open(HERE / "map_paths.json", encoding="utf-8")); names = {q["c"]: q["n"] for q in shapes}
places = {q["id"]: q for q in json.load(open(WB_ALL / "countries.json", encoding="utf-8"))[1]}
reasons = json.load(open(HERE / "reasons.json", encoding="utf-8"))
data["countries"], dots = [], []
for i, q in enumerate(E):
    if q not in names:
        if q not in places: continue                                                     # a region, not a country
        p = places[q]; names[q] = p["name"].split(" SAR")[0]
        px, py = map_["project"](float(p["longitude"]), float(p["latitude"])); dots.append({"c": q, "x": px, "y": py})
    two = slice(2 * i, 2 * i + 2)
    data["countries"].append({"c": q, "n": names[q], "actual": sig(x[:, two].sum(1) / 1e3), "forecast": sig(pred[:, two].sum(1) / 1e3),
                              "goods": sig(100 * series_err[:, 2 * i], 4), "services": sig(100 * series_err[:, 2 * i + 1], 4),
                              **({"reason": reasons[q]} if q in reasons else {})})
data["shapes"], data["dots"] = shapes, dots

page = (HERE / "template.html").read_text(encoding="utf-8")
page = page.replace("/*SOLVERS*/", (HERE / "solvers.js").read_text(encoding="utf-8"))
page = page.replace("/*DATA*/null", json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/"))
(HERE / "index.html").write_text(page, encoding="utf-8", newline="\n")

print(f"demo/index.html, {(HERE / 'index.html').stat().st_size // 1024} KB")
print("  expected rounds: " + " | ".join(f"{k} {v['expect']} at ω = {v['best']}" for k, v in data["solver"].items()))
print(f"  5 blocs, 2019 mean error: {data['blocs']['usd']['error'][-1]:.1f}% in dollars, {data['blocs']['real']['error'][-1]:.1f}% in real prices")
tot = {q["c"]: 100 * (q["forecast"][-1] / q["actual"][-1] - 1) for q in data["countries"]}
print(f"  {len(E)} entities, {len(tot)} shown as countries; 2019 mean error of the {n} series {data['countryError'][-1]:.1f}%")
print("  country totals in 2019: " + ", ".join(f"{q} {tot[q]:+.0f}%" for q in ["TUR", "DEU", "USA", "CHN", "RUS", "GRC", "LVA", "BLR", "UKR"]))
