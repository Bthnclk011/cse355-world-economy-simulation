# Numerical Analysis of a World Economy Simulation

Term project for CSE 355 Numerical Analysis in Computer Engineering.

We build a simple world economy model that learns from real data, settles into equilibrium every year and can be run forward in time. The central question: **in a simulation like this, where does the error come from, and how can it be kept under control?** 

## Model

- **Blocs:** USA, EU (27 members), China, Turkey, Rest of the World (RoW)
- **Sectors:** Goods (agriculture + industry, ISIC A–F) and Services (ISIC G–T)
- **Structure:** Leontief input-output model, `(I − A) x = d`. The matrix A is computed from the OECD ICIO tables (10×10).
- **Closed model:** households join the model (income → consumption → output loop), 15×15.
- **Dynamic model:** output follows its own trend; each year a share `k` of the gap to the output that demand requires is closed.
- **Units:** real forecasts use both demand and A in real prices. A is converted with `a_ij · f_i / f_j`, where `f` is each bloc's real/nominal factor. Goods and Services share one factor per bloc, which is a known limitation.
- **Training:** 2000–2009. **Test:** 2010–2019.

## Results so far

| Finding | Result | Source |
|---|---|---|
| Settling into equilibrium | Closed model ρ ranges from 0.8331 to 0.8371 across all 20 years. In 2009, both the estimate and the measured count are 128 rounds | `results/10_*` |
| Explosion limit | If the propensity to consume rises by ~70%, ρ > 1 and there is no economic equilibrium | `results/10_*` |
| Zigzag and explosion limits, static (ω) | Below ω = 0.69 no oscillation is possible. Above it a shock can cause zigzag that still dies out (starting from zero, none is seen up to ω = 1; at ω = 1.3, 13 of 15 series zigzag). Explosion above ω = 1.38 | `results/10_*` |
| Zigzag and explosion limits, dynamic (k) | Zigzag above k = 1; deviations grow in dollars above k = 1.89 (set by the fastest-growing series, China/Goods) and also relative to output from about k = 2 | `results/12_*` |
| Measurement error | Mean 2019 error is 137% in US dollars and 10% with real (deflated) data | `results/10_*` |
| Forecast (open model) | Ten years ahead (2019): mean error 10.2%, 8 of 10 series within 10%. One year ahead, refitted every year: 3.4% in 2019. The two horizons are not comparable | `results/10_*` |
| Dynamic model | k calibrated with Newton's method, but the data does not pin it down: 0.12 in-sample, 0.65 on the 2007–2009 validation window. With k = 0.65 it beats the open model in the short run (2010: 2.6% vs 3.9%) but not in the long run (2019: 10.5% vs 10.2%) | `results/12_*` |
| Production structure | 2009 matrix + actual demand: 1.7–4.6% error over 10 years | `results/10_*` |
| Consumption vs investment | For products supplied by China in 2019, the model overpredicted household demand by 3%, total non-household demand by 59% and gross fixed capital formation alone by 79.6% | `results/11_*` |
| Functional form | Exponential, quadratic, logistic and convergence forms compared; the simplest (exponential) is the most robust. The logistic parameters cannot be identified from the data (condition number → ∞) | `results/08_*` |
| Solvers | Hand-written Gaussian elimination and LU match NumPy to about 1e-16. On the closed model: round by round 128 iterations, Jacobi 99, Gauss-Seidel 49, SOR 18, all as their spectral radius predicts | `results/13_*` |
| Run time | Elimination grows like n³, the iterative methods like n². One LU factorisation serves all forecast years | `results/13_*` |
| Conditioning | κ₁ = 3.0 (open) and 12.7 (closed). Across 500 random ±1% coefficient trials the largest relative changes in the full solution were 0.87% and 3.11%. Raising all coefficients together by 1% gave 1.05% and 5.25% | `results/14_*` |
| Numerical error | About 1e-16 for LU, against a 10% forecast error: negligible | `results/14_*` |
| Outlier countries | Oil exporters (2014), Venezuela, Libya, Ukraine, Greece, Argentina… | `results/09_*` |

The sensitivity experiment measures the relative 1-norm of the change in the solution. The closed solution includes five household incomes. Counting only the ten production sectors, raising all coefficients together by 1% increased closed-model gross output by 4.90%. The random trial maxima describe those samples only.

Pretests (`analysis/pretests`) use World Bank data; the main tests (`analysis/icio`) use OECD ICIO data.

## Repository layout

```
run_all.py                  runs every analysis, writes results/ and figures/
data/
  download.py               downloads the raw data (ICIO ~520 MB, not in the repository)
  aggregate.py              aggregates the ICIO tables into 5 blocs x 2 sectors
  aggregate_countries.py    aggregates the ICIO tables to 96 countries and regions x 2 sectors, for the demo
  export_csv.py             exports the aggregated data as CSV for the teams
  raw/world_bank/           World Bank data (in the repository)
  raw/icio/                 OECD ICIO zip files (ignored by git)
  processed/icio_agg/       aggregated ICIO data, one file per year (in the repository)
  processed/icio_countries.npz  country level data, 2000–2019 (in the repository)
  processed/csv/            matrices and time series for the teams
analysis/
  pretests/01–09            pretests with World Bank data
  icio/solvers.py           hand-written Gauss, LU, Jacobi, Gauss-Seidel and SOR
  icio/10–12                model, stability, forecast and dynamic model with ICIO data
  icio/13–14                solver comparison, conditioning and sensitivity
  figures.py                draws the figures
results/                    output of each analysis
figures/                    figures for the report and slides
demo/index.html             interactive page for the presentation, one file, works without internet
```

## Running

```
pip install -r requirements.txt
python -m unittest discover -s tests
python run_all.py
```

Tested with Python 3.13.5, NumPy 2.1.0 and Matplotlib 3.11.2. If an analysis fails, the runner stops with a nonzero exit code and saves the error in its results file.

The aggregated data is in the repository, so downloading ICIO is not needed. To re-aggregate from the raw tables:

```
python data/download.py icio
python run_all.py --aggregate
```

## Interactive demo

Open `demo/index.html` in a browser. It has three parts:

1. **Solve:** round by round, Jacobi, Gauss-Seidel and SOR run live in the page. Move ω to see SOR speed up, zigzag and blow up.
2. **Measure:** the same forecast in US dollars and in real prices.
3. **Compare with reality:** a world map with the forecast error of 83 countries for 2010–2019.

`demo/build_demo.py` builds the page from the analysis code and is part of `run_all.py`. Do not edit `index.html` by hand, change `template.html` instead. The page checks on loading that its solvers need the same number of rounds as the Python solvers, and `tests/test_demo.py` tests the same with Node.js if it is installed.

To show why a country went off track, add it to `demo/reasons.json` with a source and run `run_all.py`:

```
{"GRC": {"text": "One sentence with the reason.", "source": "https://..."}}
```

The country forecast uses the same method as the 5-bloc open model. 14 of the 96 entities (13 regions and Taiwan) have no World Bank deflator of their own and share the factor of the rest of the world.

## Data for the teams (`data/processed/csv`)

| File | Content |
|---|---|
| `labels.csv` | Bloc and sector names of the 10 rows |
| `A_2009.csv` | Open model coefficient matrix (10×10) |
| `M_2009_closed.csv`, `e_2009_closed.csv` | Closed model matrix (15×15) and exogenous demand |
| `demand_nominal.csv`, `output_nominal.csv` | Final demand and output, 2000–2019 (million current USD) |
| `real_factor.csv` | Factors that convert to real prices (World Bank GDP deflator) |

Gaussian elimination, LU, Jacobi, Gauss-Seidel and SOR are written by hand in `analysis/icio/solvers.py`, the power method in `analysis/icio/10_model_and_stability.py`. `np.linalg` is used as a reference and in the forecast scripts.

## Team split

| Pair | Topic | Course topics |
|---|---|---|
| 1 | Data, model, forecast, outlier countries; merging the report and slides | Least squares, error analysis |
| 2 | Solvers: Gaussian elimination, LU, Jacobi, Gauss-Seidel and their comparison; condition number and sensitivity | Linear systems, iterative methods, conditioning |
| 3 | Stability: ρ, explosion and zigzag limits, dynamic model; SOR on top of Gauss-Seidel | Eigenvalues, fixed-point iteration |

Each pair writes its own report section, slides and plots.

## Methods beyond the course

- **SOR:** speeds up Gauss-Seidel with a relaxation factor ω (`analysis/icio/solvers.py`).
- **Golden-section search:** cross-checks Newton's method when calibrating k (`analysis/icio/12_dynamic_model.py`).
- **Levenberg-Marquardt:** fits the logistic form, which cannot be linearised (`analysis/pretests/08_functional_form.py`).

## Reference values for the solvers

Iterations on the 2009 matrices, starting from zero, until the relative error (2-norm) against `np.linalg.solve` is below 1e-10:

| Method | Open model (10×10) | Closed model (15×15) |
|---|---|---|
| Round by round, `x ← Ax + d` | 45 | 128 |
| Jacobi | 18 | 99 |
| Gauss-Seidel | 10 | 49 |
| SOR, best ω (step 0.05) | 9 (ω = 1.05) | 18 (ω = 1.25) |

Both SOR figures use the same grid as the comparison script (0.80 to 1.95 in steps of 0.05). The best value depends on the grid. The iteration counts measure work in rounds. Each method has a different cost per round, so a reduction from 128 to 18 rounds alone cannot establish a runtime speedup.

Jacobi also divides by the diagonal `1 − a_ii`, so its speed is set by the spectral radius of its own iteration matrix, not by ρ(A). The same holds for Gauss-Seidel and SOR. Matrices this small are solved almost instantly, so run times are compared on larger synthetic matrices. Measured times (`results/timing.csv`) differ per computer, and Jacobi looks faster than Gauss-Seidel there only because NumPy can update all unknowns at once.

## Out of scope

The model cannot foresee structural changes never seen in the past data: China's slowdown in the 2010s, commodity price shocks (the 2014 oil price collapse), wars and sanctions, currency crises, the pandemic.

## Data sources

- OECD, Inter-Country Input-Output (ICIO) Tables, 2026 release: https://www.oecd.org/en/data/datasets/inter-country-input-output-tables.html
- World Bank, World Development Indicators (NY.GDP.MKTP.CD/KD, NV.*.TOTL.CD, SP.POP.TOTL): https://data.worldbank.org
- Natural Earth, 1:110m country borders (public domain), with Crimea drawn as part of Ukraine: https://www.naturalearthdata.com

The World Bank data is kept as it was on the download date; if re-downloaded, revisions may change the results slightly.
