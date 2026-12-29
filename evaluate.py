"""Score table of the report. usage: python3 evaluate.py [folder with the prediction files, default: predictions]
The realised returns are read from the course data; without the course data only the stored table predictions/metrics.csv is printed."""
import os, sys, pandas as pd
os.chdir(os.path.dirname(os.path.abspath(__file__))); D = sys.argv[1] if len(sys.argv) > 1 else "predictions"
if not (os.path.exists("data_base/data/info.json") and os.path.isdir("data_final/data/market")):
    print("course data not found -> stored results (see README):"); print(pd.read_csv("predictions/metrics.csv", dtype=str).to_string(index=False)); sys.exit()
sys.argv = ["evaluate.py", "data_base", "data_final", "-", "out"]; import evalkit as ek
R = ek.Ctx(with_lr=False).t50.set_index(["date", "id"]).r; rows = []
P = {n: pd.read_csv(f"{D}/{f}.csv", dtype={"id": str}).join(R, on=["date", "id"], validate="1:1") for n, f in (("neural network", "neural_network"), ("two-layer ensemble", "two_layer_ensemble"))}
assert all(g.r.notna().all() for g in P.values())
b = P["neural network"]; P |= {"all 0": b.assign(pred=0), "all 1": b.assign(pred=1), "perfect": b.assign(pred=(b.r > 0).astype(int))}
for period in ("train", "validation", "test"):
    for n, g in P.items():
        g = g[g.period == period]
        if not len(g): continue
        d = ((2 * g.pred - 1) * g.r).groupby(g.date).mean()          # daily score = mean of (2 * pred - 1) * r over the 50 stocks
        rows.append(dict(period=period, model=n, days=len(d), total=f"{d.sum():+.6f}", daily_mean=f"{d.mean():+.6f}", daily_sd=f"{d.std():.6f}", std_error=f"{d.std() / len(d) ** .5:.6f}", accuracy=f"{((g.pred == 1) == (g.r > 0)).mean():.2%}"))
Q = pd.DataFrame(rows); print(Q.to_string(index=False)); print("accuracy counts a flat day (r = 0) as correct for prediction 0")
os.makedirs("out", exist_ok=True); Q.to_csv("out/metrics.csv", index=False)
