"""Combining the open and closed models, and forecasting consumption."""
import sys, runpy
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
ns = runpy.run_path(sys.argv[3], run_name="lib")  # 10_model_and_stability.py
D, FAC, trend, closed_model, open_model, real_prices, BLOCS = (ns[k] for k in
    ["D", "FAC", "trend", "closed_model", "open_model", "real_prices", "BLOCS"])
bor = np.repeat(np.arange(5), 2)
FIT = list(range(2000, 2010)); TY = [2010, 2012, 2015, 2019]


def bloc_fac(b, y): return FAC[y][2 * b]
def fd(y, cats): return D[y]["F"][:, cats, :].sum((0, 1)) * FAC[y]     # per producing row, real
def hfce_bloc(y): return np.array([D[y]["F"][b, 0, :].sum() * bloc_fac(b, y) for b in range(5)])  # bloc consumption, real (approx.)


res = {k: {} for k in ["open", "closed", "avg"]}; cons = {k: {} for k in ["open", "closed"]}
M_nom, _, cprop = closed_model(2009)
M = real_prices(M_nom, 2009); A = real_prices(open_model(2009)[0], 2009)  # demand below is real
for y in range(2010, 2020):
    tot = np.array([trend([fd(v, slice(None))[i] for v in FIT], FIT)(y) for i in range(10)])
    exo = np.array([trend([fd(v, slice(1, 6))[i] for v in FIT], FIT)(y) for i in range(10)])
    xo = np.linalg.solve(np.eye(10) - A, tot)
    z = np.linalg.solve(np.eye(15) - M, np.concatenate([exo, np.zeros(5)])); xc = z[:10]
    act = D[y]["OUT"] * FAC[y]
    res["open"][y], res["closed"][y], res["avg"][y] = xo/act-1, xc/act-1, (xo+xc)/2/act-1
    # consumption: open = trend of bloc consumption; closed = from inside the model (income x propensity)
    co = np.array([trend([hfce_bloc(v)[b] for v in FIT], FIT)(y) for b in range(5)])
    cc = np.array([cprop[b] * z[10 + b] for b in range(5)])  # z is already real
    ac = hfce_bloc(y)
    cons["open"][y], cons["closed"][y] = co/ac-1, cc/ac-1


def show(lab, e, n=10):
    print(f"  {lab:28s} " + " | ".join(f"{y}: mean {100*np.mean(np.abs(e[y])):5.1f}%, {int(np.sum(np.abs(e[y])<.1)):2d}/{n}" for y in TY))


print("=== Output forecast (10 series, real, free run) ===")
show("Open model", res["open"]); show("Closed model", res["closed"]); show("Average (open+closed)/2", res["avg"])
print("\n=== Consumption forecast (5 blocs, real) ===")
show("Open: consumption trend", cons["open"], 5); show("Closed: from inside the model", cons["closed"], 5)
print("\n  2019 consumption error per bloc:")
for b in range(5):
    print(f"    {BLOCS[b]:8s} open {100*cons['open'][2019][b]:+5.0f}%   closed {100*cons['closed'][2019][b]:+5.0f}%")
def demand_error(rows, categories):
    predicted = sum(trend([fd(v, categories)[i] for v in FIT], FIT)(2019) for i in rows)
    actual = fd(2019, categories)[rows].sum()
    return 100 * (predicted / actual - 1)


print("\n=== 2019 demand forecast errors by producing bloc (exogenous = all categories except household consumption) ===")
gfcf = ns["FD"].index("GFCF")
for b in range(5):
    rows = np.where(bor == b)[0]
    print(f"    {BLOCS[b]:8s} exogenous demand {demand_error(rows, slice(1, None)):+5.0f}%"
          f"   household consumption {demand_error(rows, slice(0, 1)):+5.0f}%"
          f"   gross fixed capital formation {demand_error(rows, slice(gfcf, gfcf + 1)):+5.1f}%")
