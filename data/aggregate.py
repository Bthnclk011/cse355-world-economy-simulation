"""Aggregate OECD ICIO (2026 release, SML) tables into 5 blocs x 2 sectors.

Output per year (data/processed/icio_agg/agg_YYYY.npz):
    Z    10x10 intermediate flows
    F    5 x 6 x 10 final demand (destination bloc x demand category x producing row)
    VA   10 value added, TLS 10 taxes less subsidies, OUT 10 output (row), OUTc 10 output (column)

Usage: python data/aggregate.py <raw icio folder> <output folder>
"""
import sys, zipfile, re, csv, io
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
RAW, OUTDIR = sys.argv[1], sys.argv[2]

EU27 = set("AUT BEL BGR HRV CYP CZE DNK EST FIN FRA DEU GRC HUN IRL ITA LVA LTU LUX MLT NLD POL PRT ROU SVK SVN ESP SWE".split())
BLOCS = ["USA", "EU", "China", "Turkey", "RoW"]
SECTORS = ["Goods", "Services"]
FD = ["HFCE", "NPISH", "GGFC", "GFCF", "INVNT", "DPABR"]


def bloc(entity):
    if entity == "USA": return "USA"
    if entity in EU27: return "EU"
    if entity == "CHN": return "China"
    if entity == "TUR": return "Turkey"
    return "RoW"


def sector(code):  # ISIC letter: A-F goods, G-T services
    return "Goods" if code[0] in "ABCDEF" else "Services"


def split(label):
    """'USA_C10T12' -> ('USA', 'C10T12'); 'A2_X_C10T12' -> ('A2_X', 'C10T12'); 'USA_HFCE' -> ('USA', 'HFCE')."""
    parts = label.split("_")
    for i in range(1, len(parts)):
        ent, code = "_".join(parts[:i]), "_".join(parts[i:])
        if code in FD or re.match(r"^[A-T]\d", code) or code in list("DEFGIKLMNOPQRST"):
            return ent, code
    return ent, code


files = {y: (f"{RAW}/{(y // 5) * 5}-{(y // 5) * 5 + 4}_SML.zip", f"{y}_SML.csv") for y in range(2000, 2020)}
entities_seen = set()
for y, (zp, name) in files.items():
    with zipfile.ZipFile(zp) as z, z.open(name) as fh:
        rd = csv.reader(io.TextIOWrapper(fh, encoding="utf-8"))
        cols = next(rd)[1:]
        ckey = []
        for c in cols:
            if c == "OUT":
                ckey.append("OUT")
            else:
                e, k = split(c)
                ckey.append(f"FD|{bloc(e)}|{k}" if k in FD else f"{bloc(e)}|{sector(k)}")
        cnames = sorted(set(ckey)); cpos = {n: i for i, n in enumerate(cnames)}
        cidx = np.array([cpos[k] for k in ckey])
        acc = {}
        for row in rd:
            r = row[0]
            if r in ("TLS", "VA", "OUT"):
                key = r
            else:
                e, c = split(r); entities_seen.add(e); key = f"{bloc(e)}|{sector(c)}"
            vals = np.array(row[1:], dtype=float)
            acc[key] = acc.get(key, 0) + np.bincount(cidx, weights=vals, minlength=len(cnames))

    def get(rk, ck):
        return acc[rk][cpos[ck]]

    idx = [f"{b}|{s}" for b in BLOCS for s in SECTORS]
    Z = np.array([[get(r, c) for c in idx] for r in idx])
    F = np.stack([[np.array([get(r, f"FD|{b}|{k}") for r in idx]) for k in FD] for b in BLOCS])
    VA = np.array([get("VA", c) for c in idx]); TLS = np.array([get("TLS", c) for c in idx])
    OUT = np.array([get(r, "OUT") for r in idx]); OUTc = np.array([get("OUT", c) for c in idx])
    np.savez(f"{OUTDIR}/agg_{y}.npz", Z=Z, F=F, VA=VA, TLS=TLS, OUT=OUT, OUTc=OUTc)
    rowbal = np.max(np.abs(Z.sum(1) + F.sum((0, 1)) - OUT) / OUT)
    colbal = np.max(np.abs(Z.sum(0) + TLS + VA - OUTc) / OUTc)
    print(f"{y}: max row balance error {rowbal:.1e}, column balance error {colbal:.1e}, "
          f"max column sum of A {(Z / OUT).sum(0).max():.3f}", flush=True)
print("Entities:", " ".join(sorted(entities_seen)))
