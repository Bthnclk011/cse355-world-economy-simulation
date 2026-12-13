"""Download the raw data.

World Bank JSON files are already in the repository (data/raw/world_bank); this script can re-download them.
OECD ICIO tables are large (about 520 MB) and not in the repository; they go to data/raw/icio.

Usage:
    python data/download.py icio         # OECD ICIO only (2000-2019)
    python data/download.py world_bank   # World Bank only
    python data/download.py all
"""
import sys, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "raw"
WB = "https://api.worldbank.org/v2"
ICIO = "https://webfs-sti.oecd.org/files/STI-PIE/ICIO/2026/{}_SML.zip"
ICIO_PACKAGES = ["2000-2004", "2005-2009", "2010-2014", "2015-2019"]


def fetch(url, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req) as resp, open(target, "wb") as f:
        while block := resp.read(1 << 20):
            f.write(block)
    print(f"  {target.relative_to(ROOT.parent.parent)} ({target.stat().st_size / 1e6:.1f} MB)")


def world_bank():
    d = ROOT / "world_bank"
    five_old = "USA;CHN;DEU;TUR;WLD"   # pretests 01-05 used Germany instead of the EU
    blocs = "USA;EUU;CHN;TUR;WLD"
    jobs = {
        "wb_all/gdp.json": f"country/{five_old}/indicator/NY.GDP.MKTP.CD?date=2000:2019&per_page=500",
        "wb_all/gdp_all.json": "country/all/indicator/NY.GDP.MKTP.CD?date=2000:2019&per_page=20000",
        "wb_all/gdpreal_all.json": "country/all/indicator/NY.GDP.MKTP.KD?date=2000:2019&per_page=20000",
        "wb_all/pop_all.json": "country/all/indicator/SP.POP.TOTL?date=2000:2019&per_page=20000",
        "wb_all/countries.json": "country?per_page=400",
    }
    for s in ["AGR", "IND", "SRV"]:
        for t in ["KD", "CD"]:
            jobs[f"wb_all/NV.{s}.TOTL.{t}.json"] = f"country/{five_old}/indicator/NV.{s}.TOTL.{t}?date=1995:2019&per_page=500"
    for g in ["NY.GDP.MKTP.KD", "NY.GDP.MKTP.CD", "NV.AGR.TOTL.CD", "NV.IND.TOTL.CD", "NV.SRV.TOTL.CD"]:
        jobs[f"wb_1990/{g}.json"] = f"country/{five_old}/indicator/{g}?date=1990:2019&per_page=1000"
        jobs[f"wb_blocs/{g}.json"] = f"country/{blocs}/indicator/{g}?date=2000:2019&per_page=1000"
    for name, path in jobs.items():
        fetch(f"{WB}/{path}&format=json", d / name)


def icio():
    for p in ICIO_PACKAGES:
        fetch(ICIO.format(p), ROOT / "icio" / f"{p}_SML.zip")


if __name__ == "__main__":
    choice = sys.argv[1] if len(sys.argv) > 1 else "all"
    if choice in ("world_bank", "all"):
        print("World Bank:"); world_bank()
    if choice in ("icio", "all"):
        print("OECD ICIO (about 520 MB):"); icio()
