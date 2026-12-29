"""Network search for stability + interpretability on yearly folds 2022 .. 2026-05 (nothing after 2026-05-31 is used).
usage: python3 analysis/nn_selection.py data_base data_final - out   -> out/nn_selection.pkl"""
import os, sys, time
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ[k] = "1"
sys.path.insert(0, os.getcwd())
import numpy as np, pandas as pd, multiprocessing as mp, evalkit as ek, nn; from nam import NAM
FOLDS = [("2022-01-01", "2023-01-01"), ("2023-01-01", "2024-01-01"), ("2024-01-01", "2025-01-01"), ("2025-01-01", "2026-01-01"), ("2026-01-01", "2026-06-01")]
ctx = ek.Ctx(with_lr=False); T = nn.PooledNN.table(ctx, ctx.lab); mk = np.array([c.startswith("M_") for c in T]); BIG = (64, 32)
def daybag(tr, k): d = tr.date.unique(); s = np.random.default_rng(1000 + k).choice(d, int(.7 * len(d)), replace=False); return tr.date.isin(s).values
C = {"current (64,32) L2 .01": dict(h=BIG, a=.01, e=12), "L2 30": dict(h=BIG, a=30., e=12), "L2 100": dict(h=BIG, a=100., e=12), "4 epochs": dict(h=BIG, a=.01, e=4),
     "one layer 16": dict(h=(16,), a=.01, e=12), "one layer 16, L2 30": dict(h=(16,), a=30., e=12), "70% of days per net": dict(h=BIG, a=.01, e=12, bag=1), "70% of days, L2 30": dict(h=BIG, a=30., e=12, bag=1),
     "additive, no penalty": dict(nam=(0., 0.)), "additive, penalty .1/1": dict(nam=(.1, 1.)), "additive, penalty .3/3": dict(nam=(.3, 3.)), "additive .1/1, 70% of days": dict(nam=(.1, 1.), bag=1)}
def job(a):
    (c, e), n, k = a; q = C[n]; L = ctx.lab; tr = L[L.date < c]; te = ctx.t50[(ctx.t50.date >= c) & (ctx.t50.date < e)]
    med = tr.isig20.median(); y = tr.r / nn.sig(tr, med); y = y.clip(*y.quantile([.01, .99])).values; Z = T.loc[tr.index]; s = nn.Scale().fit(Z); X = s(Z)
    if q.get("bag"): w = daybag(tr, k); X, y = X[w], y[w]
    t = time.time(); m = NAM(np.where(mk, q["nam"][1], q["nam"][0]), seed=k).fit(X, y) if "nam" in q else nn.fit_net(X, y, k, q["e"], q["h"], q["a"])
    return c, n, k, (np.asarray(m.predict(s(T.loc[te.index]))) * nn.sig(te, med).values).astype(np.float32), time.time() - t
if __name__ == "__main__":
    S = int(os.environ.get("SEEDS", 10)); J = [(f, n, k) for n in C for f in FOLDS[::-1] for k in range(S)]; t0 = time.time()
    with mp.get_context("fork").Pool(int(os.environ.get("NP", 7))) as pool: R = pool.map(job, J, chunksize=1)
    V = pd.concat([ctx.t50[(ctx.t50.date >= c) & (ctx.t50.date < e)][["date", "id", "r"]] for c, e in FOLDS])
    pd.to_pickle(dict(V=V, P={n: np.column_stack([np.concatenate([next(r[3] for r in R if r[:3] == (c, n, k)) for c, _ in FOLDS]) for k in range(S)]) for n in C}, sec={n: np.mean([r[4] for r in R if r[1] == n]) for n in C}), "out/nn_selection.pkl"); print("DONE", round(time.time() - t0), "s")
