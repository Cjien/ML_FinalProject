"""GB2 v3 (step 6): integrate the revised market layer with the stock layer.

usage: python3 gb2v3.py <fin_pred_data dir> <update data dir> <phase1 sample_submission.csv> <out dir> [--ext]

Decision for stock i on day t:   up  iff  k * beta_i,t * g(m_hat_t) + s_hat_i,t > 0
  m_hat : market layer = ridge (alpha 100, NO intercept) on day-level features   (steps 3 and 5, mkt_layer.py)
          --ext adds the external pre-open features from data_ext/ext_features.csv (step 4)
  g     : gate; g(m) = m if |m| > q-quantile of in-sample |m_hat|, else 0  (q = None means no gate)
  beta  : 1 for every stock, or each stock's rolling 250-day beta to the Top50 mean return (only past days),
          shrunk half-way to 1
  s_hat : stock layer = GB regression on  r_i - beta_i * m_t  (same trees as GB2 v2: 4 leaves, min 10000 rows/leaf,
          720 trees, lr 0.05, max_features 0.5, 3 seeds), centred within the Top50 each day
  k, beta mode and q are chosen by the pooled score of the yearly folds 2022 .. 2026/1-5 (all before 2026-06-01).
"""
import sys, os, itertools
import numpy as np, pandas as pd
import gb2
from mkt_layer import MarketV

OUT = sys.argv[4]
EXT = next((a.split("=", 1)[1] if "=" in a else "data_ext/ext_features.csv" for a in sys.argv if a.startswith("--ext")), None)
YEARS = [("2022", "2022-01-01", "2023-01-01"), ("2023", "2023-01-01", "2024-01-01"), ("2024", "2024-01-01", "2025-01-01"),
         ("2025", "2025-01-01", "2026-01-01"), ("2026/1-5", "2026-01-01", "2026-06-01")]
REF = [("Phase1 6-9", "2026-06-01", "2026-06-01", "2026-10-01"), ("Oct-Nov", "2026-06-01", "2026-10-01", "2099-01-01")]
KS = (0.0, 0.5, 1.0, 2.0)
GATES = (None, 0.3)
LEAVES, MIN_LEAF, N_ITER = 4, 10000, 720
MKT = dict(alpha=100.0, intercept="none")


def betas(X, top50):
    """rolling 250-day beta of each stock's intraday return to the Top50 equal-weight mean, using days < t only"""
    R = X.pivot(index="date", columns="id", values="r").sort_index()
    m = R[top50].mean(axis=1)
    Rs, ms = R.shift(1), m.shift(1)
    b = Rs.rolling(250, min_periods=60).cov(ms).div(ms.rolling(250, min_periods=60).var(), axis=0)
    b = (0.5 * b + 0.5).fillna(1.0)
    return b.stack().rename("beta").reset_index(), m


def build():
    top50, X, D, sfeats, mfeats = gb2.build()
    B, m50 = betas(X, top50)
    X = X.merge(B, on=["date", "id"], how="left")
    X["beta"] = X["beta"].fillna(1.0)
    X["m50"] = X["date"].map(m50)
    ext = []
    if EXT:
        E = pd.read_csv(EXT).set_index("date")
        D = D.join(E, how="left")
        ext = list(E.columns)
    return top50, X, D, sfeats, mfeats, ext


def stock_models(X, sfeats, cut, mode):
    tr = X[(X.date < cut) & X.r.notna()].copy()
    b = tr["beta"] if mode == "beta" else 1.0
    tr["r_rel"] = tr["r"] - b * tr["m50"]
    return [gb2.fit_stock(tr, sfeats, LEAVES, MIN_LEAF, N_ITER, s) for s in gb2.SEEDS]


def decompose(te, pred):
    s = pd.Series(2 * np.asarray(pred) - 1, index=te.index)
    g = te.assign(s=s, sr=s * te["r"]).groupby("date")
    tot, net, mr = g["sr"].mean(), g["s"].mean(), g["r"].mean()
    return tot, net * mr, tot - net * mr


def main():
    os.makedirs(OUT, exist_ok=True)
    top50, X, D, sfeats, mfeats, ext = build()
    lab = X[X.r.notna()]
    t50 = lab[lab.id.isin(top50)]
    Dl = D[D.m.notna()]
    periods = [(y, a, a, b) for y, a, b in YEARS] + [(y, c, a, b) for y, c, a, b in REF]

    # ---- cache predictions per period: market raw + thresholds, stock layer per beta mode
    cache, P = {}, {}
    for name, cut, a, b in periods:
        if cut not in cache:
            mv = MarketV(**MKT, extra=ext).fit(D, Dl.index[Dl.index < cut], mfeats)
            thr = {q: (np.quantile(np.abs(mv.predict(D, Dl.index[Dl.index < cut])), q) if q else 0.0) for q in GATES}
            cache[cut] = (mv, thr, {mode: stock_models(X, sfeats, cut, mode) for mode in ("one", "beta")})
            print(f"fitted models for cut {cut}", flush=True)
        mv, thr, sm = cache[cut]
        te = t50[(t50.date >= a) & (t50.date < b)]
        days = sorted(te.date.unique())
        mh = pd.Series(mv.predict(D, days), index=days)
        P[name] = dict(te=te, mh=te["date"].map(mh).values, thr=thr,
                       sh={mode: gb2.stock_predict(sm[mode], te, sfeats) for mode in sm})

    # ---- evaluate every (k, beta mode, gate) on every period
    rows = []
    for k, mode, q in itertools.product(KS, ("one", "beta"), GATES):
        for name, *_ in periods:
            p = P[name]; te = p["te"]
            g = np.where(np.abs(p["mh"]) > p["thr"][q], p["mh"], 0.0)
            bet = te["beta"].values if mode == "beta" else 1.0
            pred = ((k * bet * g + p["sh"][mode]) > 0).astype(int)
            tot, tim, cs = decompose(te, pred)
            rows.append(dict(k=k, beta=mode, gate=q, period=name, days=len(tot), score=tot.mean() * 1e4,
                             timing=tim.mean() * 1e4, cross=cs.mean() * 1e4, frac_up=pred.mean(),
                             real_up=(te.r > 0).mean(), all1=te.r.mean() * 1e4, all0=-te.r.mean() * 1e4,
                             perfect=te.r.abs().mean() * 1e4, perfect_timing=te.groupby("date").r.mean().abs().mean() * 1e4,
                             acc=((pred == 1) == (te.r.values > 0)).mean()))
    res = pd.DataFrame(rows)
    tag = ("_" + os.path.basename(EXT)[:-4]) if EXT else ""
    res.to_csv(f"{OUT}/gb2v3{tag}_grid.csv", index=False)
    yrs = [y for y, _, _ in YEARS]
    res["gate_s"] = res["gate"].map(lambda q: "none" if q is None or (isinstance(q, float) and np.isnan(q)) else f"{q}")
    val = res[res.period.isin(yrs)]
    w = val.assign(wd=val.score * val.days).groupby(["k", "beta", "gate_s"])
    summ = pd.DataFrame({"pooled": w.wd.sum() / w.days.sum(), "worst_year": w.score.min(), "years>0": w.score.apply(lambda s: (s > 0).sum())})
    piv = val.pivot_table(index=["k", "beta", "gate_s"], columns="period", values="score")[yrs]
    summ = summ.join(piv).sort_values("pooled", ascending=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 200)
    print("\n===== validation (yearly folds, x1e4): pooled score over 2022..2026/5, per-year scores =====")
    print(summ.round(2).to_string())
    # Selection rule (fixed before looking at Phase 1): choose k by pooled score with the simplest setting
    # (beta=one, no gate); then adopt an add-on (beta or gate) only if it beats that base in >= 4 of the 5 years.
    base = summ.xs(("one", "none"), level=("beta", "gate_s")).sort_values("pooled", ascending=False)
    k_best = float(base.index[0])
    ref = piv.loc[(k_best, "one", "none")]
    mode, q = "one", None
    for b_, g_ in (("beta", "none"), ("one", "0.3"), ("beta", "0.3")):
        wins = int((piv.loc[(k_best, b_, g_)] > ref).sum())
        print(f"add-on beta={b_}, gate={g_}: beats base in {wins}/5 years "
              f"(pooled {summ.loc[(k_best, b_, g_), 'pooled']:.2f} vs {summ.loc[(k_best, 'one', 'none'), 'pooled']:.2f})")
        if wins >= 4 and (mode, q) == ("one", None):
            mode, q = b_, (None if g_ == "none" else float(g_))
    best = (k_best, mode, q)
    print(f"\nchosen: k={best[0]}, beta={best[1]}, gate={best[2]}")

    show = ["period", "days", "real_up", "frac_up", "acc", "score", "timing", "cross", "all1", "all0", "perfect_timing", "perfect"]
    for label, key in (("CHOSEN", best), ("k=1 beta=one gate=None (plain sum)", (1.0, "one", None)), ("k=0 (stock layer only)", (0.0, "one", None))):
        r = res[(res.k == key[0]) & (res.beta == key[1]) & (res.gate.isna() if key[2] is None else res.gate == key[2])]
        print(f"\n----- {label}: every period (Phase1 / Oct-Nov are REFERENCE ONLY) -----")
        print(r[show].round(3).to_string(index=False))

    # ---- Phase 1 file and Phase 2 prediction with the chosen configuration
    k, mode, q = best[0], best[1], best[2]
    q = None if (q is None or (isinstance(q, float) and np.isnan(q))) else q
    sub = pd.read_csv(sys.argv[3], dtype={"id": str})
    p = P["Phase1 6-9"]; te = p["te"]
    g = np.where(np.abs(p["mh"]) > p["thr"][q], p["mh"], 0.0)
    pred = ((k * (te["beta"].values if mode == "beta" else 1.0) * g + p["sh"][mode]) > 0).astype(int)
    wide = te.assign(pred=pred).pivot(index="id", columns="date", values="pred").loc[sub["id"], list(sub.columns[1:])].reset_index()
    assert wide.shape == sub.shape and wide.notna().all().all()
    wide.to_csv(f"{OUT}/phase1_gb2v3{tag}.csv", index=False)

    new = X[X.r.isna() & X.id.isin(top50)]
    if len(new):
        day = new.date.max()
        mv = MarketV(**MKT, extra=ext).fit(D, Dl.index, mfeats)
        thr = np.quantile(np.abs(mv.predict(D, Dl.index)), q) if q else 0.0
        sm = stock_models(X, sfeats, "9999", mode)
        new = new[new.date == day].set_index("id").loc[sub["id"]]
        mh = float(mv.predict(D, [day])[0]); g = mh if abs(mh) > thr else 0.0
        sh = gb2.stock_predict(sm, new, sfeats)
        out = pd.DataFrame({"id": new.index, day: ((k * (new["beta"].values if mode == "beta" else 1.0) * g + sh) > 0).astype(int)})
        out.to_csv(f"{OUT}/phase2_{day}_gb2v3{tag}.csv", index=False)
        print(f"\nPhase 2 {day}: m_hat={mh*1e4:.2f}e-4 (gated {g*1e4:.2f}), {int(out[day].sum())} up / 50")


if __name__ == "__main__":
    main()
