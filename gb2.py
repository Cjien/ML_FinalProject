"""Approach 2b: two-layer gradient boosting (market direction + cross-sectional strength).

usage: python3 gb2.py <fin_pred_data dir> <update data dir> <phase1 sample_submission.csv> <out dir>

Changes from gb.py, each motivated by a diagnosis of gb.py:
  1. Stationary market features. TX_OI level, VIX level and raw TX_OI change are replaced by
     deviations from their own 60-day history (the raw TX_OI level in Jun-Nov 2026 lies entirely
     outside its 2020-2026/05 range, so a tree sends every test day into the same edge leaf).
  2. Two layers.  Score_t = (net long fraction) x (market mean return) + cross-sectional part.
       - market layer : one row per day (~1500 rows), ridge regression of the Top50 mean
                        intraday return on market-level features -> m_hat (return units)
       - stock layer  : gradient-boosted regression trees on the target r_i - mean_j r_j
                        (de-meaned by day), with stock features converted to per-day ranks
                        -> s_hat (return units)
       - decision     : predict 1  iff  m_hat + s_hat > 0   (both are estimated expected returns)
  3. Regression target instead of |r|-weighted classification; target clipped at 1% / 99%.
  4. Stronger regularisation (min 10000-30000 rows per leaf = 100-300 days of 100 stocks,
     feature subsampling) and an average over 3 seeds, used identically in validation and final fits.
     The stock-layer prediction is centred within the Top50 each day (v1 trained on r minus the
     100-stock mean, which left the Top50 predictions tilted to "up" 62-65% of the time).
  5. Hyper-parameters chosen by mean rank over the 4 yearly folds (not the mean score, which the
     high-volatility 2026 fold dominates).  Every choice uses data before 2026-06-01 only.
"""
import sys, os, itertools, platform
import numpy as np, pandas as pd, sklearn
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
import lr

OUT = sys.argv[4]
FOLDS = [("2023-01-01", "2024-01-01"), ("2024-01-01", "2025-01-01"),
         ("2025-01-01", "2026-01-01"), ("2026-01-01", "2026-06-01")]
LR_ = 0.05                                   # 0.05 x (240, 480, 720) trees ~ 0.03 x (400, 800, 1200)
ITERS = (240, 480, 720)
LEAVES = (4,)                                # 4 vs 8 leaves differed by < 0.1e-4 in v1
MIN_LEAF = (10000, 20000, 30000)             # v1 picked 10000 = edge of (3000, 10000)
SEEDS = range(3)                             # same seeds in validation and in the final fits
ALPHAS = (1, 10, 100, 1000, 10000)


# ---------------------------------------------------------------- 1. stationary market features
def global_features(g, dates):
    g = g.replace(-1, np.nan).reindex(dates).ffill()
    f = pd.DataFrame(index=dates)
    for k in ("^IXIC", "^GSPC"):
        f[f"us_{k[1:]}_1"] = g[k].pct_change(fill_method=None)
        f[f"us_{k[1:]}_5"] = g[k].pct_change(5, fill_method=None)
    lv = np.log(g["^VIX"])
    f["vix_dev"] = lv - lv.rolling(60).mean()                       # was: log VIX level
    f["vix_chg"] = lv.diff()
    lag = g[lr.TW].shift(1)                                         # same-day Taiwan series -> yesterday
    f["twii_1"] = lag["^TWII"].pct_change(fill_method=None)
    f["twii_5"] = lag["^TWII"].pct_change(5, fill_method=None)
    f["ks_1"] = lag["^KS11"].pct_change(fill_method=None)
    oi, doi = lag["TX_OI"], lag["TX_OI"].diff()
    f["oi_z"] = (oi - oi.rolling(60).mean()) / oi.rolling(60).std()  # was: raw level / 1e5
    f["oi_chg_z"] = doi / doi.rolling(60).std()                      # was: raw change / 1e4
    return f.reset_index(names="date")


lr.global_features = global_features                                # lr.build() now uses the version above


def build():
    top50, X, feats = lr.build()
    X = X[X["date"] >= "2020-06-01"].reset_index(drop=True)          # 60-day warm-up of the rolling z-scores
    nuniq = X.groupby("date")[feats].nunique().max()
    mkt_feats = [f for f in feats if nuniq[f] <= 1]                 # identical for every stock on a day
    stk_feats = [f for f in feats if f not in mkt_feats]
    # per-day cross-sectional rank in [-0.5, 0.5]: removes level drift (e.g. higher 2026 volatility)
    R = X.groupby("date")[stk_feats].rank(pct=True) - 0.5
    X[[f"rk_{f}" for f in stk_feats]] = R.values
    X["r_rel"] = X["r"] - X.groupby("date")["r"].transform("mean")
    # day table for the market layer: market features + cross-sectional means of a few stock features
    agg = ["ret5", "ret20", "intra5", "rsi", "sma_dev", "bb_pos", "fi_5", "it_5", "amt_ratio", "vol20"]
    D = X.groupby("date")[mkt_feats].first().join(X.groupby("date")[agg].mean().add_prefix("avg_"))
    D["m"] = X[X.id.isin(top50)].groupby("date")["r"].mean()        # NaN on the day to predict
    return top50, X, D, [f"rk_{f}" for f in stk_feats], list(D.columns.drop("m"))


# ---------------------------------------------------------------- 2. the two layers
class Market:
    """winsorise -> median fill -> standardise -> ridge, one row per trading day"""
    def __init__(self, alpha):
        self.alpha = alpha

    def fit(self, D, y):
        self.lo, self.hi, self.med = D.quantile(0.01), D.quantile(0.99), D.median()
        self.sc = StandardScaler().fit(self._prep(D))
        self.m = Ridge(alpha=self.alpha).fit(self.sc.transform(self._prep(D)), y.clip(*y.quantile([0.01, 0.99])))
        return self

    def _prep(self, D):
        return D.clip(self.lo, self.hi, axis=1).fillna(self.med)

    def predict(self, D):
        return self.m.predict(self.sc.transform(self._prep(D)))


def fit_stock(X, feats, leaves, min_leaf, n_iter, seed):
    y = X["r_rel"].clip(*X["r_rel"].quantile([0.01, 0.99]))
    m = HistGradientBoostingRegressor(learning_rate=LR_, max_iter=n_iter, max_leaf_nodes=leaves,
                                      min_samples_leaf=min_leaf, l2_regularization=1.0, max_features=0.5,
                                      early_stopping=False, random_state=seed)
    return m.fit(X[feats], y)


def center(Z, s):
    """remove the per-day mean of s over the rows of Z (Top50 only), so the stock layer is market-neutral"""
    s = pd.Series(np.asarray(s), index=Z.index)
    return (s - s.groupby(Z["date"]).transform("mean")).values


def stock_predict(models, Z, feats):
    return center(Z, np.mean([m.predict(Z[feats]) for m in models], axis=0))


# ---------------------------------------------------------------- 3. scoring helpers
def decompose(te, pred):
    """per-day total score, market-timing part and cross-sectional part"""
    s = pd.Series(2 * np.asarray(pred) - 1, index=te.index)
    g = te.assign(s=s, sr=s * te["r"]).groupby("date")
    tot, net, mr = g["sr"].mean(), g["s"].mean(), g["r"].mean()
    return tot, net * mr, tot - net * mr


def boot(x, n=5000, seed=0):
    rng = np.random.default_rng(seed)
    x = np.asarray(x)
    means = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return x.mean(), np.percentile(means, 2.5), np.percentile(means, 97.5)


def mean_rank(cv, keys):
    cols = [f"val{a[:4]}" for a, _ in FOLDS]
    return cv.assign(rank=cv[cols].rank(ascending=False).mean(axis=1)).sort_values(["rank", "mean"], ascending=[True, False])


def main():
    os.makedirs(OUT, exist_ok=True)
    print(f"python {platform.python_version()}, numpy {np.__version__}, pandas {pd.__version__}, scikit-learn {sklearn.__version__}")
    top50, X, D, sfeats, mfeats = build()
    lab = X[X["r"].notna()]
    t50 = lab[lab.id.isin(top50)]
    Dl = D[D["m"].notna()]
    print(f"{len(lab)} labelled rows, {len(Dl)} days; stock layer {len(sfeats)} features, market layer {len(mfeats)} features")

    # ---- market layer: choose ridge alpha by its timing score  mean_t sign(m_hat_t) * m_t
    rows = []
    for alpha in ALPHAS:
        sc = []
        for a, b in FOLDS:
            tr, va = Dl[Dl.index < a], Dl[(Dl.index >= a) & (Dl.index < b)]
            mh = Market(alpha).fit(tr[mfeats], tr["m"]).predict(va[mfeats])
            sc.append(float(np.mean(np.sign(mh) * va["m"])))
        rows.append(dict(alpha=alpha, **{f"val{a[:4]}": s for (a, _), s in zip(FOLDS, sc)}, mean=np.mean(sc)))
    cvm = mean_rank(pd.DataFrame(rows), ["alpha"])
    print("\nmarket layer, timing score x1e4 (Top50 mean return, sign of ridge prediction):")
    print((cvm.set_index("alpha").drop(columns="rank") * 1e4).round(2).assign(rank=cvm.set_index("alpha")["rank"]).to_string())
    alpha = float(cvm.iloc[0].alpha)

    # ---- stock layer: choose trees by its cross-sectional score (score of sign(s_hat) minus its timing part)
    rows = []
    for leaves, min_leaf in itertools.product(LEAVES, MIN_LEAF):
        sc = {n: [] for n in ITERS}
        for a, b in FOLDS:
            tr = lab[lab.date < a]
            va = t50[(t50.date >= a) & (t50.date < b)]
            ms = [fit_stock(tr, sfeats, leaves, min_leaf, max(ITERS), seed=s) for s in SEEDS]
            for i, ps in enumerate(zip(*[m.staged_predict(va[sfeats]) for m in ms]), 1):
                if i in sc:
                    p = center(va, np.mean(ps, axis=0))
                    sc[i].append(decompose(va, (p > 0).astype(int))[2].mean())
        for n in ITERS:
            rows.append(dict(leaves=leaves, min_leaf=min_leaf, n_iter=n,
                             **{f"val{a[:4]}": s for (a, _), s in zip(FOLDS, sc[n])}, mean=np.mean(sc[n])))
    cvs = mean_rank(pd.DataFrame(rows), ["leaves", "min_leaf", "n_iter"])
    pd.concat([cvm.assign(layer="market"), cvs.assign(layer="stock")]).to_csv(f"{OUT}/gb2_cv.csv", index=False)
    print("\nstock layer, cross-sectional score x1e4:")
    t = cvs.set_index(["leaves", "min_leaf", "n_iter"])
    print((t.drop(columns="rank") * 1e4).round(2).assign(rank=t["rank"]).to_string())
    leaves, min_leaf, n_iter = int(cvs.iloc[0].leaves), int(cvs.iloc[0].min_leaf), int(cvs.iloc[0].n_iter)
    print(f"\nchosen: market ridge alpha={alpha}; stock trees leaves={leaves}, min_leaf={min_leaf}, n_iter={n_iter}, "
          f"lr={LR_}, max_features=0.5, {len(SEEDS)} seeds")

    # ---- out-of-sample comparison on every period: all-1, LR (approach 1), GB2 and its two layers
    sub = pd.read_csv(sys.argv[3], dtype={"id": str})
    p1_dates = list(sub.columns[1:])
    periods = [(f"val {a[:4]}", a, a, b) for a, b in FOLDS] + \
              [("Phase1 Jun-Sep", "2026-06-01", "2026-06-01", "2026-10-01"), ("hold-out Oct-Nov", "2026-06-01", "2026-10-01", "2099-01-01")]
    res, cache = [], {}
    for name, cut, a, b in periods:
        if cut not in cache:
            tr, trD = lab[lab.date < cut], Dl[Dl.index < cut]
            cache[cut] = (Market(alpha).fit(trD[mfeats], trD["m"]),
                          [fit_stock(tr, sfeats, leaves, min_leaf, n_iter, s) for s in SEEDS])
        mk, sm = cache[cut]
        te = t50[(t50.date >= a) & (t50.date < b)]
        mh = pd.Series(mk.predict(D.loc[sorted(te.date.unique()), mfeats]), index=sorted(te.date.unique()))
        sh = stock_predict(sm, te, sfeats)
        comb = te["date"].map(mh).values + sh
        preds = {"all-1": np.ones(len(te), int), "GB2": (comb > 0).astype(int),
                 "GB2 market only": (te["date"].map(mh).values > 0).astype(int), "GB2 stock only": (sh > 0).astype(int)}
        for label, p in preds.items():
            tot, tim, cs = decompose(te, p)
            mean, lo, hi = boot(tot.values)
            res.append(dict(period=name, days=len(tot), model=label, score=mean * 1e4, lo=lo * 1e4, hi=hi * 1e4,
                            timing=tim.mean() * 1e4, cross=cs.mean() * 1e4, frac_up=float(np.mean(p)),
                            acc=float(((p == 1) == (te["r"].values > 0)).mean())))
        if name.startswith("Phase1"):
            wide = te.assign(pred=preds["GB2"]).pivot(index="id", columns="date", values="pred").loc[sub["id"], p1_dates].reset_index()
            assert wide.shape == sub.shape and wide.notna().all().all()
            wide.to_csv(f"{OUT}/phase1_gb2.csv", index=False)
    res = pd.DataFrame(res)
    res.to_csv(f"{OUT}/compare_gb2.csv", index=False)
    print("\nscore x1e4, 95% day-bootstrap interval, split into market-timing and cross-sectional parts:")
    print(res.round(2).to_string(index=False))

    # ---- Phase 2: refit on everything labelled, predict the newest placeholder date
    new = X[X["r"].isna() & X.id.isin(top50)]
    if len(new):
        day = new["date"].max()
        mk = Market(alpha).fit(Dl[mfeats], Dl["m"])
        sm = [fit_stock(lab, sfeats, leaves, min_leaf, n_iter, s) for s in SEEDS]
        new = new[new.date == day].set_index("id").loc[sub["id"]]
        m_hat = float(mk.predict(D.loc[[day], mfeats])[0])
        s_hat = stock_predict(sm, new, sfeats)
        out = pd.DataFrame({"id": new.index, day: ((m_hat + s_hat) > 0).astype(int)})
        out.to_csv(f"{OUT}/phase2_{day}_gb2.csv", index=False)
        print(f"\nPhase 2 prediction for {day}: market m_hat={m_hat*1e4:.1f}e-4, {int(out[day].sum())} up / {len(out)}")


if __name__ == "__main__":
    main()
