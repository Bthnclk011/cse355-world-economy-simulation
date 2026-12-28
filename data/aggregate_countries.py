"""Aggregate OECD ICIO (2026 release, SML) tables to 96 countries and regions x 2 sectors, for the country map.

Output (one file, data/processed/icio_countries.npz):
    entities  96 codes. Row 2i is Goods and row 2i+1 is Services of entity i
    years     2000-2019
    f         20 x 192 total final demand, x 20 x 192 output (million current USD)
    Z2009     192 x 192 intermediate flows of 2009

Usage: python data/aggregate_countries.py <raw icio folder> <output file>     (1 to 2 minutes)
"""
import os, re, sys, zipfile
from concurrent.futures import ProcessPoolExecutor
import numpy as np

FD = ["HFCE", "NPISH", "GGFC", "GFCF", "INVNT", "DPABR"]
YEARS = range(2000, 2020)


def split(label):
    """'USA_C10T12' -> ('USA', 'C10T12'); 'A2_X_C10T12' -> ('A2_X', 'C10T12')."""
    parts = label.split("_")
    for i in range(1, len(parts)):
        ent, code = "_".join(parts[:i]), "_".join(parts[i:])
        if code in FD or re.match(r"^[A-T]\d", code) or code in list("DEFGIKLMNOPQRST"):
            return ent, code
    raise ValueError(label)


def one_year(job):
    raw, y = job; first = y // 5 * 5
    with zipfile.ZipFile(f"{raw}/{first}-{first + 4}_SML.zip") as z, z.open(f"{y}_SML.csv") as fh:
        cols = fh.readline().decode("utf-8-sig").strip().replace('"', "").split(",")[1:]
        entities = sorted({split(c)[0] for c in cols if c != "OUT"})
        pos = {e: i for i, e in enumerate(entities)}; n = 2 * len(entities)

        def group(label):  # ISIC letter: A-F goods, G-T services
            ent, code = split(label); return 2 * pos[ent] + (code[0] > "F")
        key = np.array([n + 1 if c == "OUT" else n if split(c)[1] in FD else group(c) for c in cols])
        R = np.zeros((n, n + 2))                       # n intermediate columns, final demand, output
        for line in fh:
            label, rest = line.decode().split(",", 1); label = label.strip('"')
            if label not in ("TLS", "VA", "OUT"):
                R[group(label)] += np.bincount(key, np.array(rest.split(","), dtype=float), n + 2)
    return entities, R


if __name__ == "__main__":
    raw, target = sys.argv[1], sys.argv[2]
    with ProcessPoolExecutor(max(2, min(6, (os.cpu_count() or 4) - 2))) as pool:
        out = list(pool.map(one_year, [(raw, y) for y in YEARS]))
    entities = out[0][0]; n = 2 * len(entities)
    assert all(e == entities for e, _ in out), "the list of entities changes between years"
    f, x = np.array([R[:, n] for _, R in out]), np.array([R[:, n + 1] for _, R in out])
    Z = out[list(YEARS).index(2009)][1][:, :n]
    worst = max(np.max(np.abs(R[:, :n].sum(1) + R[:, n] - R[:, n + 1]) / R[:, n + 1]) for _, R in out)
    np.savez_compressed(target, entities=np.array(entities), years=np.array(YEARS), f=f, x=x, Z2009=Z)
    print(f"{len(entities)} entities, {len(out)} years, max row balance error {worst:.1e} -> {target}")
