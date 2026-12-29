"""Report numbers for the neural network: training size, refit check, feature-group importance, training time vs data size.
usage: python3 analysis/nn_importance_scaling.py data_base data_final - out imp|scale   -> out/nn_importance.csv, nn_scaling.csv"""
import os, sys, time; sys.path.insert(0, os.getcwd())
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, evalkit as ek, nn
MODE = sys.argv.pop()                                     # imp | scale
t0 = time.time(); ctx = ek.Ctx(with_lr=False); print("features", round(time.time() - t0, 1), "s", flush=True)
for c in ("2026-06-01", "2026-11-16", "2026-12-24"):
    a = ctx.lab[ctx.lab.date < c]; print("train before", c, "rows", len(a), "days", a.date.nunique(), "first", a.date.min())
te = ctx.t50[(ctx.t50.date >= "2026-06-01") & (ctx.t50.date <= "2026-09-30")]
t = time.time(); m = nn.BaggedNN().fit(ctx, "2026-06-01"); print("fit 10 nets", round(time.time() - t, 1), "s; parameters per net", sum(w.size for w in m.ms[0].coefs_ + m.ms[0].intercepts_))
t = time.time(); f0 = m.predict(ctx, te)["pred"]; print("predict 4200 rows", round(time.time() - t, 3), "s")
old = pd.read_csv("predictions/neural_network.csv", dtype={"id": str}); old = old[old.period == "validation"].set_index(["date", "id"]).pred
print("cells different from the stored predictions:", int((old.reindex(pd.MultiIndex.from_frame(te[["date", "id"]])).values != f0).sum()))
Z = m.table(ctx, te); r, sg = te.r.values, nn.sig(te, m.med).values
def pred(Z): X = m.s(Z); return (np.mean([k.predict(X) for k in m.ms], axis=0) > 0).astype(int)
S = lambda p: float(((2 * p - 1) * r).mean() * 1e4)
G = {"stock: past returns / momentum": "intra1 intra5 intra20 up20 gap1 ret1 ret5 ret20 ret60 rel_ret1 rel_ret5".split(), "stock: volatility / range": "vol5 vol20 range1 closepos atr".split(),
     "stock: trading activity": "amt_ratio cnt_ratio".split(), "stock: institutional flows": "fi_1 fi_5 it_1 it_5 d1_1 d1_5 d2_1 d2_5 fh_chg5".split(), "stock: technical": "rsi macd sma_dev bb_pos".split()}
G = {k: ["rk_" + x for x in v] for k, v in G.items()}
M = [c for c in Z if c.startswith("M_")]
G |= {"market: US indices": [c for c in M if c.startswith("M_us_")], "market: VIX": [c for c in M if "vix" in c], "market: futures open interest": [c for c in M if c.startswith("M_oi")],
      "market: TAIEX / KOSPI / previous-day mean": [c for c in M if c[2:].startswith(("twii", "ks_", "mkt_"))], "market: cross-sectional averages": [c for c in M if c.startswith("M_avg_")]}
left = set(Z.columns) - set(sum(G.values(), [])); assert not left and sum(map(len, G.values())) == 54, left
G |= {"ALL stock features": [c for c in Z if c not in M], "ALL market features": M}
rng = np.random.default_rng(0); days = te.date.values; ud = np.unique(days); rows = []
for g, cols in (G.items() if MODE == "imp" else ()):
    fl, sc = [], []
    for _ in range(20):
        W = Z.copy()
        if cols[0].startswith("M_"):                       # shuffle whole days
            D = Z[cols].groupby(days).first(); W[cols] = D.iloc[rng.permutation(len(ud))].set_axis(ud).reindex(days).values
        else:                                              # shuffle stocks within each day
            o = np.lexsort((rng.random(len(Z)), days)); b = np.argsort(days, kind="stable"); V = Z[cols].values.copy(); V[b] = Z[cols].values[o]; W[cols] = V
        p = pred(W); fl.append((p != f0).mean()); sc.append(S(p))
    rows.append(dict(group=g, n=len(cols), changed_pct=100 * np.mean(fl), score_after=np.mean(sc), score_before=S(f0)))
if MODE == "imp": I = pd.DataFrame(rows); I.to_csv("out/nn_importance.csv", index=False); print(I.round(1).to_string())
if MODE == "imp": sys.exit()
tr = ctx.lab[ctx.lab.date < "2026-06-01"]; y = (tr.r / nn.sig(tr, m.med)); y = y.clip(*y.quantile([.01, .99])).values; X = m.s(m.table(ctx, tr)); T = []
for q in (.25, .5, 1, 2, 4):
    n = int(len(X) * q); ix = np.random.default_rng(0).permutation(len(X))[:n] if q <= 1 else np.tile(np.arange(len(X)), int(q))
    t = time.time(); nn.fit_net(X[ix], y[ix], 0, 12, alpha=30.); T.append(dict(rows=len(ix), seconds_one_net=round(time.time() - t, 2)))
T = pd.DataFrame(T); T.to_csv("out/nn_scaling.csv", index=False); print(T.to_string())
