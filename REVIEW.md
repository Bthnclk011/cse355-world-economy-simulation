# Code review: findings

Reviewed version: `73380fe`. `run_all.py` runs without errors and reproduces the outputs in `results/` exactly. The issues below are not crashes; they are errors in modelling, theory and interpretation. This PR does not change any code, it only reports the findings.

| # | Issue | Location | Priority |
|---|---|---|---|
| 1 | Nominal A matrix is combined with real demand | `10:94-96`, `11:23-24`, `12:28` | High |
| 2 | Zigzag limit and explosion limit are mixed up | `README:22`, `10:133-136` | Medium |
| 3 | Explosion limit of the dynamic model is ≈ 1.89, not 1.95 | `README:22`, `12:82`, `12:90` | Medium |
| 4 | k ≈ 0.40 is not a robust calibration | `README:25` | Medium |
| 5 | 2.5% and 10.5% refer to different forecast horizons | `README:24` | Low |

`10`, `11` and `12` are the files with those numbers in `analysis/icio/`; the part after the colon is the line number.

## 1. Nominal A is combined with real demand

**Problem:** A is computed from current-dollar data (`Z / OUT`), but the real forecasts use it with deflated demand. The blocs have different deflators (2009 factors: China 1.344, EU 0.855), so the units do not match.

**Evidence:** Given the real demand of 2009, the model should return the real output of 2009. It is currently off by 1.16% on average and 2.57% at worst. With the fix, the average deviation drops to 0.003%.

**Fix:** With `f` as the real/nominal factor (`FAC[year]`) of the year A is computed from:

```python
A_real = f[:, None] * A / f[None, :]    # diag(f) · A · diag(1/f)
```

In the closed model (15×15), the same transformation should be applied to M, using each bloc's factor for its household row. Nominal forecasts are not affected.

**Effect** (mean absolute error):

| Model | 2010 | 2012 | 2015 | 2019 |
|---|---|---|---|---|
| Open, current | 3.9% | 3.9% | 6.9% | 10.5% |
| Open, fixed | 3.9% | 3.6% | 6.5% | 10.2% |
| Closed, current | 6.9% | 7.0% | 12.5% | 23.0% |
| Closed, fixed | 6.1% | 5.6% | 10.8% | 21.4% |
| Open, refitted every year, current | 3.9% | 3.0% | 2.0% | 2.5% |
| Open, refitted every year, fixed | 3.9% | 2.3% | 2.1% | 3.4% |

The overall conclusions do not change, but the fix does not lower the error everywhere (see the last row, 2019). After the fix, scripts 10, 11 and 12 should be rerun and the README figures updated.

## 2. The zigzag limit and the explosion limit are different

**Problem:** The README says that zigzag and explosion both start above ω > 1.38. The eigenvalues of the iteration are `1 − ω + ωλ`, with λ_min = −0.445. Therefore:

- An oscillating component appears (eigenvalue < 0) when ω > 1/(1 − λ_min) = **0.69**
- The iteration explodes (eigenvalue < −1) when ω > 2/(1 − λ_min) = **1.38**

**Why it is hidden:** The code only looks at total output over the first 12 rounds. At ω = 1.3 it reports 0 direction changes, but individual components change direction up to 38 times in the first 40 rounds.

**Fix:** State the two limits separately and count direction changes per component.

## 3. Explosion limit of the dynamic model

**Problem:** The limit `1 + 1/(1+g)` is computed with the average growth rate, which gives 1.95. Each series has its own limit, and the fastest-growing series determines when the system explodes: China/Goods, with g ≈ 12.6% and a limit of ≈ **1.89**.

**Consequence:** The output says "settles" for k = 1.9, but the China/Goods deviation grows by a factor of about 1.01 every year. This is hidden because only the total deviation is checked.

**Fix:** Use `g.max()` instead of `g.mean()` and evaluate the state per series.

## 4. k ≈ 0.40 is not robust

The two calibrations in the same script give very different results: k = 0.10 in-sample (2000–2009) and k = 0.40 on the 2007–2009 validation window. That window has only three years, and they are the crisis years. In 2019, the error with k = 0.40 (11.2%) is higher than that of the plain open model (k = 1, 10.5%).

**Fix:** Report both values in the README, and state that the dynamic model is better in the short run (2010: 2.0% vs 3.9%) but has no advantage in the long run.

## 5. 2.5% and 10.5% are not comparable

The 10.5% figure is a forecast made 10 years ahead, from 2009. The 2.5% figure is a one-year-ahead forecast from a model refitted every year. The README puts them side by side without mentioning the different horizons.

**Fix:** Write "2.5% one year ahead, when refitted every year".

## Still missing

The README says that Gaussian elimination, LU, Jacobi and Gauss-Seidel will be implemented by hand, but they are not in the repository yet (the power method is). Reference values for the 2009 matrices, for whoever implements them:

| | Jacobi ρ | Gauss-Seidel ρ | Condition number (2-norm) |
|---|---|---|---|
| Open model, I − A | 0.261 | 0.077 | 2.28 |
| Closed model, I − M | 0.792 | 0.626 | 9.71 |

Both methods converge for both matrices. The closed model is strictly diagonally dominant by columns, not by rows, so the convergence argument in the report should be based on columns.

## Scope

The raw OECD ICIO data was not downloaded, so `data/aggregate.py` was not verified against it.
