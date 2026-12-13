"""Export the aggregated ICIO data as CSV files that every team can open.

Output: data/processed/csv/
    labels.csv               10 rows: bloc, sector
    A_2009.csv               open model coefficient matrix (10x10), A = Z / x
    M_2009_closed.csv        closed model matrix (15x15): 10 sectors + 5 households
    e_2009_closed.csv        exogenous demand of the closed model (15)
    demand_nominal.csv       2000-2019, total final demand of each of the 10 rows (million current USD)
    output_nominal.csv       2000-2019, output of each of the 10 rows (million current USD)
    real_factor.csv          2000-2019, real/nominal conversion factor per row (World Bank GDP deflator)
"""
import json, csv
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
AGG = ROOT / "processed" / "icio_agg"
WB = ROOT / "raw" / "world_bank" / "wb_blocs"
OUT = ROOT / "processed" / "csv"
OUT.mkdir(parents=True, exist_ok=True)
BLOCS = ["USA", "EU", "China", "Turkey", "RoW"]
SECTORS = ["Goods", "Services"]
LABELS = [f"{b}_{s}" for b in BLOCS for s in SECTORS]
YEARS = range(2000, 2020)
D = {y: dict(np.load(AGG / f"agg_{y}.npz")) for y in YEARS}
bloc_of = np.repeat(np.arange(5), 2)


def write(name, rows, header):
    with open(OUT / name, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(header); w.writerows(rows)


def write_matrix(name, M, labels):
    write(name, [[labels[i]] + [f"{v:.10g}" for v in M[i]] for i in range(len(labels))], [""] + labels)


write("labels.csv", [[i, b, s] for i, (b, s) in enumerate((b, s) for b in BLOCS for s in SECTORS)], ["index", "bloc", "sector"])
d = D[2009]; x = d["OUT"]
A = d["Z"] / x
write_matrix("A_2009.csv", A, LABELS)

VA_b = np.array([d["VA"][bloc_of == b].sum() for b in range(5)])
H = np.zeros((5, 10)); C = np.zeros((10, 5))
for j in range(10): H[bloc_of[j], j] = d["VA"][j] / x[j]
for b in range(5): C[:, b] = d["F"][b, 0, :] / VA_b[b]
M = np.block([[A, C], [H, np.zeros((5, 5))]])
labels15 = LABELS + [f"{b}_Households" for b in BLOCS]
write_matrix("M_2009_closed.csv", M, labels15)
e = np.concatenate([d["F"][:, 1:, :].sum((0, 1)), np.zeros(5)])
write("e_2009_closed.csv", [[labels15[i], f"{e[i]:.10g}"] for i in range(15)], ["row", "exogenous_demand"])

write("demand_nominal.csv", [[y] + [f"{v:.10g}" for v in D[y]["F"].sum((0, 1))] for y in YEARS], ["year"] + LABELS)
write("output_nominal.csv", [[y] + [f"{v:.10g}" for v in D[y]["OUT"]] for y in YEARS], ["year"] + LABELS)


def wb(p):
    out = {}
    for r in json.load(open(WB / f"{p}.json", encoding="utf-8"))[1]:
        if r["value"] is not None:
            out.setdefault(r["countryiso3code"], {})[int(r["date"])] = r["value"]
    return out


gn, gr = wb("NY.GDP.MKTP.CD"), wb("NY.GDP.MKTP.KD")
codes = ["USA", "EUU", "CHN", "TUR"]


def factor(b, y):
    if b < 4: return gr[codes[b]][y] / gn[codes[b]][y]
    return (gr["WLD"][y] - sum(gr[c][y] for c in codes)) / (gn["WLD"][y] - sum(gn[c][y] for c in codes))


write("real_factor.csv", [[y] + [f"{factor(bloc_of[i], y):.10g}" for i in range(10)] for y in YEARS], ["year"] + LABELS)
print(f"CSV files written to {OUT}")
