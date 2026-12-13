"""Pretest 04: what if agriculture is merged into industry or removed; free run vs refitting every year."""
import sys, runpy
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
ns = runpy.run_path(sys.argv[2], run_name="lib")  # functions from 03_sectors.py
series, ls_trend = ns["series"], ns["ls_trend"]
YEARS = range(2000, 2020)
regions = ["USA", "China", "Germany", "Turkey", "RoW"]


def build(mode):
    out = {}
    for r in regions:
        if mode == 3:
            for s in ["Agriculture", "Industry", "Services"]:
                out[(r, s)] = series[(r, s)]["real"]
        elif mode == 2:
            out[(r, "Goods")] = {y: series[(r, "Agriculture")]["real"][y] + series[(r, "Industry")]["real"][y] for y in YEARS}
            out[(r, "Services")] = series[(r, "Services")]["real"]
        elif mode == "2drop":
            for s in ["Industry", "Services"]:
                out[(r, s)] = series[(r, s)]["real"]
    return out


def run(data, rolling):
    errs = {y: [] for y in range(2010, 2020)}
    for key, s in data.items():
        for y in range(2010, 2020):
            yrs = list(range(y - 10, y)) if rolling else list(range(2000, 2010))
            errs[y].append(abs(ls_trend(s, yrs)(y) / s[y] - 1))
    return errs


for lab, mode in [("3 sectors (with agriculture)", 3), ("2 sectors: Goods(agr+ind) + Services", 2), ("Agriculture removed", "2drop")]:
    data = build(mode)
    n = len(data)
    for rlab, rolling in [("free run", False), ("refit every year", True)]:
        e = run(data, rolling)
        print(f"{lab:38s} {rlab:18s} " + " | ".join(
            f"{y}: {sum(v<.10 for v in e[y]):2d}/{n} within 10%, mean {100*np.mean(e[y]):4.1f}%" for y in [2010, 2012, 2015, 2019]))
    print()

data = build(2)
print("2 sectors, free run, per series:")
for key, s in data.items():
    f = ls_trend(s, list(range(2000, 2010)))
    print(f"  {key[0]+' / '+key[1]:20s} " + " ".join(f"{y}:{100*(f(y)/s[y]-1):+4.0f}%" for y in [2010, 2012, 2015, 2019]))
