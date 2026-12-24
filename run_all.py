"""Run every analysis, write its output to results/ and draw the figures in figures/ and build demo/index.html.

Usage:
    python run_all.py              # analyses only (aggregated data is already in the repository)
    python run_all.py --aggregate  # first re-aggregate the ICIO tables (needs data/raw/icio)
"""
import sys, subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WB = ROOT / "data" / "raw" / "world_bank"
AGG = ROOT / "data" / "processed" / "icio_agg"
PRE, IC = ROOT / "analysis" / "pretests", ROOT / "analysis" / "icio"
MODEL = IC / "10_model_and_stability.py"

JOBS = [
    (PRE / "01_nominal_trend.py", [WB / "wb_all"]),
    (PRE / "02_nominal_vs_real.py", [WB / "wb_all"]),
    (PRE / "03_sectors.py", [WB / "wb_all"]),
    (PRE / "04_agriculture_and_updating.py", [WB / "wb_all", PRE / "03_sectors.py"]),
    (PRE / "05_slowdown.py", [WB / "wb_all"]),
    (PRE / "06_fit_window.py", [WB / "wb_1990"]),
    (PRE / "07_blocs.py", [WB / "wb_blocs"]),
    (PRE / "08_functional_form.py", [WB / "wb_blocs", WB / "wb_all"]),
    (PRE / "09_outlier_countries.py", [WB / "wb_all"]),
    (MODEL, [AGG, WB / "wb_blocs"]),
    (IC / "11_production_vs_consumption.py", [AGG, WB / "wb_blocs", MODEL]),
    (IC / "12_dynamic_model.py", [AGG, WB / "wb_blocs", MODEL]),
    (IC / "13_solver_comparison.py", [AGG, WB / "wb_blocs", MODEL, ROOT / "results" / "timing.csv"]),
    (IC / "14_conditioning_and_sensitivity.py", [AGG, WB / "wb_blocs", MODEL]),
    (ROOT / "analysis" / "figures.py", []),
    (ROOT / "demo" / "build_demo.py", [AGG, WB / "wb_blocs", MODEL, WB / "wb_all"]),
]

if __name__ == "__main__":
    if "--aggregate" in sys.argv:
        subprocess.run([sys.executable, "-I", str(ROOT / "data" / "aggregate.py"), str(ROOT / "data" / "raw" / "icio"), str(AGG)], check=True)
    (ROOT / "results").mkdir(exist_ok=True)
    for script, args in JOBS:
        target = ROOT / "results" / (script.stem + ".txt")
        r = subprocess.run([sys.executable, "-I", str(script), *map(str, args)], capture_output=True, text=True, encoding="utf-8")
        target.write_text(r.stdout + (("\n[ERROR]\n" + r.stderr) if r.returncode else ""), encoding="utf-8")
        print(f"{'OK   ' if r.returncode == 0 else 'ERROR'} {script.relative_to(ROOT)} -> {target.relative_to(ROOT)}")
        if r.returncode:
            sys.exit(f"Analysis failed. See {target} for details.")
