"""Report numbers for the two-layer ensemble (class evalkit.GB2v5).
usage: python3 analysis/two_layer_importance_scaling.py data_base data_final - out  main|scale|seeds"""
import os, sys, time; sys.path.insert(0, os.getcwd())
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, evalkit as ek, gb2, stock_eval as se
mode = sys.argv.pop(); t0 = time.time(); ctx = ek.Ctx(with_lr=False); ek.GB2v5.prepare(ctx); print("features", round(time.time() - t0, 1), "s", flush=True)
CUT = "2026-06-01"; te = ctx.t50[(ctx.t50.date >= CUT) & (ctx.t50.date <= "2026-09-30")]; r = te.r.values
S = lambda p: float(((2 * p - 1) * r).mean() * 1e4)

def seeded(k):                                              # shift every random seed of the stock layer by k
    E, M = se.ExtraTreesRegressor, se.MLPRegressor
    se.ExtraTreesRegressor = lambda **a: E(**{**a, "random_state": k}); se.MLPRegressor = lambda **a: M(**{**a, "random_state": k})
    try: return ek.GB2v5(seeds=(3 * k, 3 * k + 1, 3 * k + 2)).fit(ctx, CUT)
    finally: se.ExtraTreesRegressor, se.MLPRegressor = E, M

if mode == "main":
    t = time.time(); m = ek.GB2v5().fit(ctx, CUT); print("fit", round(time.time() - t, 1), "s")
    t = time.time(); P = m.predict(ctx, te); p0, mh, sh = P["pred"], P["m_hat"], P["s_hat"]; print("predict 4200 rows", round(time.time() - t, 2), "s")
    old = pd.read_csv("predictions/two_layer_ensemble.csv", dtype={"id": str}); old = old[old.period == "validation"].set_index(["date", "id"]).pred
    print("cells different from the stored predictions:", int((old.reindex(pd.MultiIndex.from_frame(te[["date", "id"]])).values != p0).sum()))
    tr = ctx.t50[ctx.t50.date < CUT]; R = [("train", tr.date, tr.r, m.predict(ctx, tr)["pred"])]
    O = pd.read_csv("predictions/two_layer_ensemble.csv", dtype={"id": str}).join(ctx.t50.set_index(["date", "id"]).r, on=["date", "id"]); R += [(k, g.date, g.r, g.pred.values) for k, g in O[O.period != "train"].groupby("period")]
    for ph, d, rr, p in R:
        x = pd.Series((2 * p - 1) * rr.values).groupby(d.values).mean()
        print(f"{ph:7s} days {len(x)} total {x.sum():+.6f} daily {x.mean():+.6f} acc {((p == 1) == (rr.values > 0)).mean():.4%} up {p.mean():.3f}")
        if ph != "train": print("   monthly", {k: round(v, 6) for k, v in x.groupby(x.index.str[:7]).mean().items()}, "sd", round(x.std(), 5), "worst", round(x.min(), 5))
    print("sign(total)==sign(market layer)", ((mh > 0) == (p0 == 1)).mean(), "parameters: market features", len(ctx.mfeats) + len(ctx.v5_breadth), "stock features", len(ctx.v5_feats))
    rng = np.random.default_rng(0); days = te.date.values; ud = np.unique(days)
    def market(cols):
        D = ctx.D.copy(); D.loc[ud, cols] = D.loc[ud, cols].values[rng.permutation(len(ud))]; mm = m.mv.predict(D, list(ud))
        return ((pd.Series(np.asarray(mm), index=ud).reindex(days).values + sh) > 0).astype(int)
    def stock(cols):
        W = te.copy(); o = np.lexsort((rng.random(len(te)), days)); b = np.argsort(days, kind="stable"); V = te[cols].values.copy(); V[b] = te[cols].values[o]; W[cols] = V
        s = np.mean([f(W) for f in m.members], axis=0) * m.ratio * m._sig(te).values; return ((mh + gb2.center(te, s)) > 0).astype(int)
    A, F, B = ctx.mfeats, ctx.v5_feats, ctx.v5_breadth
    G = {"M all": (market, A + B), "M us": (market, [c for c in A if c.startswith("us_")]), "M vix": (market, [c for c in A if "vix" in c]), "M oi": (market, [c for c in A if c.startswith("oi")]),
         "M asia+prev mean": (market, [c for c in A if c.startswith(("twii", "ks_", "mkt_"))]), "M averages": (market, [c for c in A if c.startswith("avg_")]), "M breadth": (market, B)}
    g = lambda s: ["rk_" + x for x in s.split()]
    ST = {"S returns": g("intra1 intra5 intra20 up20 gap1 ret1 ret5 ret20 ret60 rel_ret1 rel_ret5"), "S vol": g("vol5 vol20 range1 closepos atr"), "S activity": g("amt_ratio cnt_ratio"),
          "S flows": g("fi_1 fi_5 it_1 it_5 d1_1 d1_5 d2_1 d2_5 fh_chg5"), "S technical": g("rsi macd sma_dev bb_pos"), "S overnight/intraday": g("ovn5 ovn20 ovn60 intra60 ovn_up20 intra_minus_ovn20 intra_minus_ovn60"),
          "S US peers": g("peer_ret peer_rel"), "S industry": g("ind_intra20")}
    assert set(sum(ST.values(), [])) == set(F) and sum(len(G[k][1]) for k in list(G)[1:]) == len(A + B)
    G |= {"S all": (stock, F)} | {k: (stock, v) for k, v in ST.items()}; out = []
    for k, (f, cols) in G.items():
        n = 20 if f is market else 5; q = [f(cols) for _ in range(n)]
        out.append(dict(group=k, n=len(cols), changed_pct=100 * np.mean([(x != p0).mean() for x in q]), score_after=np.mean([S(x) for x in q]), score_before=S(p0)))
    out = pd.DataFrame(out); out.to_csv("out/two_layer_importance.csv", index=False); print(out.round(1).to_string())
if mode == "scale":
    L = ctx.lab; full = L[L.date < CUT]; T = []
    for q in (.25, .5, 1):
        d = full.sample(frac=q, random_state=0) if q <= 1 else pd.concat([full] * int(q), ignore_index=True)
        ctx.lab = d; t = time.time(); ek.GB2v5().fit(ctx, CUT); T.append((len(d), round(time.time() - t, 1))); print(T[-1], flush=True)
    pd.DataFrame(T, columns=["rows", "seconds"]).to_csv("out/two_layer_scaling.csv", index=False)
if mode == "seeds":
    for k in range(1, 5): p = seeded(k).predict(ctx, te)["pred"]; print("seed set", k, round(S(p), 2), flush=True)
