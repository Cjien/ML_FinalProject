"""Stock-layer experiments (to-dos 2a-2f) on one harness.

usage: python3 stock_eval.py <fin_pred_data dir> <update data dir> <phase1 sample_submission.csv> <out dir> \
           --exp 2a [--scheme yearly|monthly]

Every candidate stock model predicts s for each Top50 stock-day; s is centred within the Top50 each day.
Scored on validation days 2022-01..2026-05 only (refit before every month, or before every year):
  stock layer alone : daily rank IC between s and r; cross-sectional score of sign(s) (net market exposure removed)
  full model        : up iff m_hat + s > 0, with m_hat = GB2 v3's market layer from out/eval/gb2v3_<scheme>_rows.csv.gz
                      (same refit schedule), so only the stock layer differs
Paired day-level comparison with the current stock layer (GB2 v3: GB, 4 leaves, min 10000 rows, 720 trees, 3 seeds).
Acceptance fixed in advance: full-model gain >= 0.5 pooled, better in >= 4 of 5 years, stock IC not worse,
and the mechanism check (for 2a: the members' predictions are not too correlated, so averaging removes noise).
"""
import sys, os, argparse, time
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
import gb2v3
import evalkit as ek

YEARS = ek.YEARS


# ------------------------------------------------------------------ candidate stock models: fit(tr, feats, y) -> predict(te)
def m_gb(seeds=(0, 1, 2), **kw):
    p = dict(max_leaf_nodes=4, min_samples_leaf=10000, max_iter=720, learning_rate=0.05, max_features=0.5,
             l2_regularization=1.0, early_stopping=False); p.update(kw)
    def fit(tr, F, y, w=None):
        ms = [HistGradientBoostingRegressor(random_state=s, **p).fit(tr[F], y, sample_weight=w) for s in seeds]
        return lambda te: np.mean([m.predict(te[F]) for m in ms], axis=0)
    return fit


def m_et():
    def fit(tr, F, y, w=None):
        m = ExtraTreesRegressor(n_estimators=200, min_samples_leaf=2000, max_features=0.3, n_jobs=-1, random_state=0)
        m.fit(tr[F].fillna(0), y, sample_weight=w)
        return lambda te: m.predict(te[F].fillna(0))
    return fit


def m_mlp():
    def fit(tr, F, y, w=None):
        m = MLPRegressor(hidden_layer_sizes=(64, 32), alpha=1e-2, early_stopping=True, validation_fraction=0.15,
                         max_iter=200, random_state=0).fit(tr[F].fillna(0), y * 100)
        return lambda te: m.predict(te[F].fillna(0)) / 100
    return fit


def m_ridge():
    def fit(tr, F, y, w=None):
        m = Ridge(alpha=1000).fit(tr[F].fillna(0), y, sample_weight=w)
        return lambda te: m.predict(te[F].fillna(0))
    return fit


# ------------------------------------------------------------------ running
def blocks(scheme):
    if scheme == "yearly":
        return [(a, a, b) for _, a, b in YEARS]
    return [(a, a, b) for a, b in zip(ek.MONTHS[:-1], ek.MONTHS[1:])]


def run_models(ctx, models, scheme, feats=None, target=None, weight=None, data=None):
    """models: {name: fit}; returns DataFrame of Top50 validation rows with one centred prediction column per model"""
    lab = ctx.lab if data is None else data
    F = feats or ctx.sfeats
    outs = []
    global TR
    TR = {}
    for cut, a, b in blocks(scheme):
        tr = lab[lab.date < cut]
        w = None if weight is None else weight(tr)
        te = ctx.t50[(ctx.t50.date >= a) & (ctx.t50.date < b)] if data is None else lab[(lab.date >= a) & (lab.date < b) & lab.id.isin(ctx.top50)]
        o = te[["date", "id", "r"]].copy()
        sub = tr[tr.id.isin(ctx.top50)]; sub = sub.sample(n=min(20000, len(sub)), random_state=0)   # in-sample rows, for scale only
        for k, spec in models.items():
            spec = spec if isinstance(spec, dict) else {"fit": spec}
            tg = spec.get("target", target)
            y = (tr["r"] - tr["m50"]) if tg is None else tg(tr)
            y = y.clip(*y.quantile([0.01, 0.99]))
            post = spec.get("post", lambda d, p: p)
            wk = spec["weight"](tr, y) if "weight" in spec else w
            f = spec["fit"](tr, spec.get("feats", F), y, wk)
            o[k] = ek.gb2.center(te, post(te, f(te)))
            TR.setdefault(cut, pd.DataFrame(index=sub.index))[k] = ek.gb2.center(sub, post(sub, f(sub)))
        o["block"] = cut
        outs.append(o)
        print(f"  block {a} done", flush=True)
    return pd.concat(outs, ignore_index=True)


def day_metrics(P, col, mh=None):
    """daily IC, daily stock-only cross score, and (if m_hat given) daily full-model score"""
    s = P[col]
    sg = np.sign(s)
    g = P.assign(sg=sg, rr=P.r - P.groupby("date").r.transform("mean"))
    D = pd.DataFrame({"ic": g.groupby("date").apply(lambda d: d[col].rank().corr(d.r.rank()), include_groups=False),
                      "stock_cross": ((sg - sg.groupby(P.date).transform("mean")) * P.r).groupby(P.date).mean()})
    if mh is not None:
        pred = ((mh + s) > 0).astype(int)
        sp = 2 * pred - 1
        D["full"] = (sp * P.r).groupby(P.date).mean()
        net = sp.groupby(P.date).mean(); mr = P.groupby("date").r.mean()
        D["timing"] = net * mr
        D["cross"] = D.full - D.timing
        D["frac_up"] = pred.groupby(P.date).mean()
    return D


def report(P, cols, base_col, mh, title):
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    Ds = {c: day_metrics(P, c, mh) for c in cols}
    yrs = [y for y, _, _ in YEARS]
    rows = []
    for c, D in Ds.items():
        r = dict(model=c, ic=D.ic.mean(), ic_t=D.ic.mean() / D.ic.std() * np.sqrt(len(D)), stock_cross=D.stock_cross.mean() * 1e4,
                 full=D.full.mean() * 1e4, timing=D.timing.mean() * 1e4, cross=D.cross.mean() * 1e4)
        d = D.full - Ds[base_col].full
        lo, hi = ek.boot_ci(d)
        r |= dict(full_diff=d.mean() * 1e4, lo=lo * 1e4, hi=hi * 1e4)
        di = D.ic - Ds[base_col].ic
        r["ic_diff"] = di.mean()
        for y, a, b in YEARS:
            s = (D.index >= a) & (D.index < b)
            r[f"ic {y}"] = D.ic[s].mean()
            r[f"d {y}"] = d[s].mean() * 1e4
        r["years better"] = int(sum(r[f"d {y}"] > 0 for y in yrs))
        rows.append(r)
    res = pd.DataFrame(rows)
    B = Ds[base_col]
    mr = P.groupby("date").r.mean()
    print(f"\n===== {title} =====")
    print(f"real: up share {(P.r > 0).mean():.3f}, all-1 {mr.mean()*1e4:.2f}, all-0 {-mr.mean()*1e4:.2f}, perfect {P.r.abs().mean()*1e4:.2f}, "
          f"perfect cross {(P.r - P.groupby('date').r.transform('mean')).abs().mean()*1e4:.2f} (x1e4, {P.date.nunique()} days)")
    print(res[["model", "ic", "ic_t", "ic_diff", "stock_cross", "full", "timing", "cross", "full_diff", "lo", "hi", "years better"]].round(4).to_string(index=False))
    print("\nper year: IC, and full-model paired difference vs base")
    print(res[["model"] + [f"ic {y}" for y in yrs] + [f"d {y}" for y in yrs]].round(3).to_string(index=False))
    return res, Ds


def market_hat(out, scheme, P):
    R = pd.read_csv(f"{out}/eval/gb2v3_{scheme}_rows.csv.gz", dtype={"id": str})
    R = R[R.kind == "val"].groupby("date").m_hat.first()
    return P.date.map(R).values


def exp_2a(ctx, out, scheme):
    models = {"GB (current)": m_gb(), "ExtraTrees": m_et(), "MLP": m_mlp(), "Ridge": m_ridge()}
    P = run_models(ctx, models, scheme)
    names = list(models)
    P.to_csv(f"{out}/eval/stock_2a_{scheme}.csv.gz", index=False)
    print("\nmechanism: correlation of the members' centred predictions (pooled over validation rows)")
    print(P[names].corr().round(3).to_string())
    print("mean within-day rank correlation between members:")
    rc = {}
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            rc[f"{a} ~ {b}"] = P.groupby("date").apply(lambda d: d[a].rank().corr(d[b].rank()), include_groups=False).mean()
    print(pd.Series(rc).round(3).to_string())
    # ensembles (equal weights; members are regressions on the same target, so their units are comparable)
    # pre-registered fix after the first run: averaging shrinks the spread of s, which silently shifts the balance
    # between the market and stock layers (k).  "rescaled" multiplies the average by sd(GB)/sd(average), both measured
    # on in-sample training rows of the same block, so the stock layer keeps the spread k = 1 was chosen for.
    for nm, mem in (("avg GB+ET+MLP rescaled", ["GB (current)", "ExtraTrees", "MLP"]), ("avg GB+MLP rescaled", ["GB (current)", "MLP"])):
        ratio = {c: T["GB (current)"].std() / T[mem].mean(axis=1).std() for c, T in TR.items()}
        P[nm] = P[mem].mean(axis=1) * P.block.map(ratio)
    P["avg GB+ET+MLP"] = P[["GB (current)", "ExtraTrees", "MLP"]].mean(axis=1)
    P["avg GB+ET+MLP+Ridge"] = P[names].mean(axis=1)
    P["avg GB+ET"] = P[["GB (current)", "ExtraTrees"]].mean(axis=1)
    P["avg GB+MLP"] = P[["GB (current)", "MLP"]].mean(axis=1)
    mh = market_hat(out, scheme, P)
    cols = names + ["avg GB+ET", "avg GB+MLP", "avg GB+ET+MLP", "avg GB+ET+MLP+Ridge", "avg GB+MLP rescaled", "avg GB+ET+MLP rescaled"]
    res, _ = report(P, cols, "GB (current)", mh, f"2a ensembles [{scheme}]")
    res.to_csv(f"{out}/eval/stock_2a_{scheme}_summary.csv", index=False)


def add_overnight_features(ctx):
    """2b: overnight (previous close -> open) vs intraday (open -> close) history, per stock, all lagged.
    X.gap1 / X.intra1 on row t are the gap / intraday return of day t-1, so rolling means over rows <= t use days < t."""
    X = ctx.X.sort_values(["id", "date"])
    g = X.groupby("id")
    new = {}
    for k in (5, 20, 60):
        new[f"ovn{k}"] = g.gap1.transform(lambda s: s.rolling(k, min_periods=k // 2).mean())
    new["intra60"] = g.intra1.transform(lambda s: s.rolling(60, min_periods=30).mean())
    new["ovn_up20"] = g.gap1.transform(lambda s: (s > 0).astype(float).rolling(20, min_periods=10).mean())
    new["intra_minus_ovn20"] = X.intra20 - new["ovn20"]
    new["intra_minus_ovn60"] = new["intra60"] - new["ovn60"]
    new["isig20"] = g.intra1.transform(lambda s: s.rolling(20, min_periods=10).std())      # for 2c
    N = pd.DataFrame(new, index=X.index)
    feats = [c for c in N.columns if c != "isig20"]
    R = pd.concat([X[["date"]], N[feats]], axis=1).groupby("date")[feats].rank(pct=True) - 0.5
    for c in feats:
        ctx.X.loc[X.index, "rk_" + c] = R[c]
    ctx.X.loc[X.index, "isig20"] = N["isig20"]
    ctx.lab = ctx.X[ctx.X.r.notna()]
    ctx.t50 = ctx.lab[ctx.lab.id.isin(ctx.top50)]
    return ["rk_" + c for c in feats]


def exp_2bc(ctx, out, scheme):
    newf = add_overnight_features(ctx)
    F0 = list(ctx.sfeats)
    sig = lambda d: d["isig20"].fillna(d["isig20"].median()).clip(lower=1e-3)
    models = {
        "GB (current)": m_gb(),
        "2b GB +overnight/intraday": {"fit": m_gb(), "feats": F0 + newf},
        "2c GB vol-scaled target": {"fit": m_gb(), "target": lambda tr: (tr["r"] - tr["m50"]) / sig(tr),
                                    "post": lambda d, p: p * sig(d).values},
        "2b+2c": {"fit": m_gb(), "feats": F0 + newf, "target": lambda tr: (tr["r"] - tr["m50"]) / sig(tr),
                  "post": lambda d, p: p * sig(d).values},
    }
    P = run_models(ctx, models, scheme)
    P.to_csv(f"{out}/eval/stock_2bc_{scheme}.csv.gz", index=False)
    mh = market_hat(out, scheme, P)
    res, _ = report(P, list(models), "GB (current)", mh, f"2b / 2c [{scheme}]")
    res.to_csv(f"{out}/eval/stock_2bc_{scheme}_summary.csv", index=False)
    # mechanism for 2b: do the new features carry cross-sectional information of their own?  daily rank IC of each
    # new feature with the stock's de-meaned intraday return, by year (validation days only)
    V = ctx.t50[(ctx.t50.date >= "2022-01-01") & (ctx.t50.date < "2026-06-01")]
    rr = V.r - V.groupby("date").r.transform("mean")
    rows = []
    for c in newf:
        ic = V.assign(rr=rr).groupby("date").apply(lambda d: d[c].corr(d.rr, method="spearman"), include_groups=False)
        rows.append(dict(feature=c, ic=ic.mean(), t=ic.mean() / ic.std() * np.sqrt(len(ic)),
                         **{y: ic[(ic.index >= a) & (ic.index < b)].mean() for y, a, b in YEARS}))
    print("\nmechanism 2b: daily rank IC of each new feature alone with the de-meaned intraday return")
    print(pd.DataFrame(rows).round(4).to_string(index=False))


def m_lgb(rounds=720, seeds=(0, 1, 2), day_bag=None, mono=False, rank=False, custom=False, **extra):
    """LightGBM stock model. Base settings mirror the sklearn GB of GB2 v4 (4 leaves, min 10000 rows, lr 0.05,
    feature fraction 0.5, L2 1).  Options (to-do 2d):
      day_bag : fraction of trading DAYS sampled for each member (whole days, because the 100 stocks of a day share
                one market shock, so whole days are the independent units)
      mono    : monotone constraints, sign = sign of the feature's mean daily rank-IC with the target on the
                TRAINING days, only for features with |t| > 4 (others unconstrained)
      rank    : lambdarank with one query per day; labels = within-day quintile of the target; the score is mapped
                back to target units by an in-sample regression of the target on the within-day z-score
      custom  : objective  -y * tanh(f)  (a smooth version of the competition score sign(f) * y)"""
    import lightgbm as lgb

    def fit(tr, F, y, w=None):
        tr = tr.assign(_y=np.asarray(y)).sort_values("date")
        params = dict(objective="regression", num_leaves=4, min_data_in_leaf=10000, learning_rate=0.05,
                      feature_fraction=0.5, lambda_l2=1.0, verbose=-1, num_threads=16, max_bin=255)
        params.update(extra)
        if mono:
            days = tr.date.drop_duplicates().sample(n=min(400, tr.date.nunique()), random_state=0)
            S = tr[tr.date.isin(days)]
            ic = S.groupby("date").apply(lambda d: d[F].corrwith(d._y, method="spearman"), include_groups=False)
            t = ic.mean() / ic.std() * np.sqrt(len(ic))
            params["monotone_constraints"] = [int(np.sign(t[f])) if abs(t[f]) > 4 else 0 for f in F]
            params["monotone_constraints_method"] = "advanced"
        if rank:
            params.update(objective="lambdarank", lambdarank_truncation_level=100, label_gain=list(range(5)))
        if custom:
            def obj(preds, data):
                yy = data.get_label(); th = np.tanh(preds)
                return -yy * (1 - th ** 2), np.abs(yy) * (1 - th ** 2) ** 2 + 1e-6
            params["objective"] = obj
        models = []
        all_days = tr.date.unique()
        for sd in seeds:
            T = tr
            if day_bag:
                rng = np.random.default_rng(sd)
                T = tr[tr.date.isin(rng.choice(all_days, int(len(all_days) * day_bag), replace=False))]
            label = T._y.values
            kw = {}
            if rank:
                label = T.groupby("date")._y.transform(lambda v: pd.qcut(v.rank(method="first"), 5, labels=False)).values
                kw["group"] = T.groupby("date", sort=False).size().values
            ds = lgb.Dataset(T[F].values.astype(np.float32), label=label, free_raw_data=False, **kw)
            models.append(lgb.train({**params, "seed": sd, "bagging_seed": sd, "feature_fraction_seed": sd}, ds, num_boost_round=rounds))

        def raw(d):
            return np.mean([m.predict(d[F].values.astype(np.float32)) for m in models], axis=0)
        if rank or custom:                             # map the score back to target units (in-sample regression)
            sub = tr.sample(n=min(30000, len(tr)), random_state=0)
            z = pd.Series(raw(sub), index=sub.index).groupby(sub.date).transform(lambda v: (v - v.mean()) / (v.std() + 1e-12))
            slope = float(np.dot(z, sub._y) / np.dot(z, z))
            return lambda d: slope * pd.Series(raw(d), index=d.index).groupby(d.date).transform(lambda v: (v - v.mean()) / (v.std() + 1e-12)).values
        return raw
    return fit


def exp_2d(ctx, out, scheme):
    """to-do 2d on top of GB2 v4: every candidate uses the 2c target (r - Top50 mean) / own 20-day intraday vol"""
    ctx.X = ctx.X.sort_values(["id", "date"])
    ctx.X["isig20"] = ctx.X.groupby("id").intra1.transform(lambda s: s.rolling(20, min_periods=10).std())
    ctx.X = ctx.X.sort_index(); ctx.lab = ctx.X[ctx.X.r.notna()]; ctx.t50 = ctx.lab[ctx.lab.id.isin(ctx.top50)]
    med = ctx.lab.isig20.median()
    sig = lambda d: d["isig20"].fillna(med).clip(lower=1e-3)
    vt = dict(target=lambda tr: (tr["r"] - tr["m50"]) / sig(tr), post=lambda d, p: p * sig(d).values)
    models = {
        "GB v4 (current)": {"fit": m_gb(), **vt},
        "LGB same settings": {"fit": m_lgb(), **vt},
        "LGB row bagging 0.5": {"fit": m_lgb(bagging_fraction=0.5, bagging_freq=1, min_data_in_leaf=5000), **vt},
        "LGB day bagging 5 x 60%": {"fit": m_lgb(seeds=range(5), day_bag=0.6, min_data_in_leaf=6000), **vt},
        "LGB monotone (train-IC signs)": {"fit": m_lgb(mono=True), **vt},
        "LGB lambdarank": {"fit": m_lgb(rank=True), **vt},
        "LGB custom score objective": {"fit": m_lgb(custom=True), **vt},
    }
    P = run_models(ctx, models, scheme)
    P.to_csv(f"{out}/eval/stock_2d_{scheme}.csv.gz", index=False)
    mh = market_hat(out, scheme, P)
    res, _ = report(P, list(models), "GB v4 (current)", mh, f"2d LightGBM on top of GB2 v4 [{scheme}]")
    res.to_csv(f"{out}/eval/stock_2d_{scheme}_summary.csv", index=False)
    names = list(models)
    print("\nwithin-day rank correlation of each candidate with GB v4:")
    print(pd.Series({n: P.groupby("date").apply(lambda d: d[n].rank().corr(d["GB v4 (current)"].rank()), include_groups=False).mean()
                     for n in names[1:]}).round(3).to_string())


# to-do 2b (rest): industry-relative features and stock-level US peer overnight returns.
# Peer basket per official TWSE/TPEx industry (data_peer/top100_industry.csv), fixed BEFORE looking at any result:
PEERS = {"半導體業": ["SMH", "TSM"], "電腦及週邊設備業": ["NVDA", "DELL", "SMCI", "HPQ"], "電子零組件業": ["XLK", "NVDA"],
         "其他電子業": ["AAPL", "XLK"], "光電業": ["XLK", "AAPL"], "通信網路業": ["IYZ", "XLK"], "電子通路業": ["XLK"],
         "金融保險業": ["XLF", "KBE"], "其他業": ["XLF"], "航運業": ["ZIM", "MATX", "DAC", "BDRY"], "鋼鐵工業": ["NUE", "SLX"],
         "塑膠工業": ["LYB", "DOW", "XLB"], "水泥工業": ["XLB"], "油電燃氣業": ["XLE", "XLU"], "食品工業": ["XLP"],
         "貿易百貨業": ["XLP", "XLY"], "汽車工業": ["XLY", "TSLA"], "電機機械": ["XLI"], "紡織纖維": ["XLY"],
         "運動休閒": ["XLY"], "居家生活": ["XLY"], "橡膠工業": ["XLY"], "文化創意業": ["XLY"], "生技醫療業": ["EWT"]}


def add_peer_features(ctx):
    ind = pd.read_csv("data_peer/top100_industry.csv", dtype={"id": str}).set_index("id").industry
    pdly = pd.read_csv("data_peer/peer_daily.csv").set_index("date")
    X = ctx.X
    X["industry"] = X.id.map(ind)
    peer = pd.Series(np.nan, index=X.index)
    for k, tks in PEERS.items():
        sel = X.industry == k
        cols = [f"{t}_ret_since_prev_tw" for t in tks]
        basket = pdly[cols].mean(axis=1)                 # equal-weight basket of the available tickers
        peer[sel] = X.loc[sel, "date"].map(basket).values
    X["peer_ret"] = peer
    X["peer_rel"] = X.peer_ret - X.groupby("date").peer_ret.transform("mean")      # expected relative opening gap
    g = X.groupby(["date", "industry"])
    for c in ("ret5", "ret20", "intra5", "intra20"):
        X[f"ind_{c}"] = g[c].transform("mean")                                     # industry momentum / intraday trend
        X[f"vs_ind_{c}"] = X[c] - X[f"ind_{c}"]                                    # stock relative to its industry
    new = ["peer_ret", "peer_rel", "ind_ret5", "ind_ret20", "ind_intra5", "ind_intra20",
           "vs_ind_ret5", "vs_ind_ret20", "vs_ind_intra5", "vs_ind_intra20"]
    R = X.groupby("date")[new].rank(pct=True) - 0.5
    for c in new:
        X["rk_" + c] = R[c]
    ctx.X = X; ctx.lab = X[X.r.notna()]; ctx.t50 = ctx.lab[ctx.lab.id.isin(ctx.top50)]
    return ["rk_" + c for c in new]


def exp_2b2(ctx, out, scheme):
    newf = add_peer_features(ctx)
    F0 = list(ctx.sfeats)
    med = ctx.lab.isig20.median()
    sig = lambda d: d["isig20"].fillna(med).clip(lower=1e-3)
    vt = dict(target=lambda tr: (tr["r"] - tr["m50"]) / sig(tr), post=lambda d, p: p * sig(d).values)
    # pre-model screen on validation days: IC of each new feature alone, by year, and share explained by existing features
    from sklearn.linear_model import LinearRegression
    V = ctx.t50[(ctx.t50.date >= "2022-01-01") & (ctx.t50.date < "2026-06-01")]
    rr = V.r - V.groupby("date").r.transform("mean")
    L = ctx.lab[(ctx.lab.date >= "2020-09-01") & (ctx.lab.date < "2026-06-01")]
    rows = []
    for c in newf:
        ic = V.assign(rr=rr).groupby("date").apply(lambda d: d[c].corr(d.rr, method="spearman"), include_groups=False)
        Z = L[F0].fillna(0); x = L[c].fillna(0)
        rows.append(dict(feature=c, ic=ic.mean(), t=ic.mean() / ic.std() * np.sqrt(len(ic)),
                         r2_existing=LinearRegression().fit(Z, x).score(Z, x),
                         **{y: ic[(ic.index >= a) & (ic.index < b)].mean() for y, a, b in YEARS}))
    scr = pd.DataFrame(rows)
    scr["same_sign_years"] = scr[[y for y, _, _ in YEARS]].apply(lambda r: max((r > 0).sum(), (r < 0).sum()), axis=1)
    print("screen (validation days): IC of each new feature alone, overlap with existing features")
    print(scr.round(4).to_string(index=False))
    peer = [c for c in newf if "peer" in c]
    ind = [c for c in newf if "ind" in c]
    models = {"GB v4 (current)": {"fit": m_gb(), **vt},
              "+peer (US peer overnight)": {"fit": m_gb(), "feats": F0 + peer, **vt},
              "+industry-relative": {"fit": m_gb(), "feats": F0 + ind, **vt},
              "+peer +industry": {"fit": m_gb(), "feats": F0 + newf, **vt}}
    P = run_models(ctx, models, scheme)
    P.to_csv(f"{out}/eval/stock_2b2_{scheme}.csv.gz", index=False)
    mh = market_hat(out, scheme, P)
    res, _ = report(P, list(models), "GB v4 (current)", mh, f"2b industry / US peers on top of GB2 v4 [{scheme}]")
    res.to_csv(f"{out}/eval/stock_2b2_{scheme}_summary.csv", index=False)


def exp_comb(ctx, out, scheme):
    """pre-registered combination (fixed in CLAUDE.md before running): GB2 v4 stock layer + overnight/intraday features
    + US peer overnight + industry 20-day intraday trend, as an average of GB, ExtraTrees and MLP rescaled to GB's spread.
    "GB all features" (single model) is reported only to show how much comes from features vs averaging."""
    newo = add_overnight_features(ctx)
    newp = add_peer_features(ctx)
    F0 = list(ctx.sfeats)
    Fc = F0 + newo + ["rk_peer_ret", "rk_peer_rel", "rk_ind_intra20"]
    med = ctx.lab.isig20.median()
    sig = lambda d: d["isig20"].fillna(med).clip(lower=1e-3)
    vt = dict(target=lambda tr: (tr["r"] - tr["m50"]) / sig(tr), post=lambda d, p: p * sig(d).values)
    models = {"GB v4 (current)": {"fit": m_gb(), **vt},
              "GB all features": {"fit": m_gb(), "feats": Fc, **vt},
              "ET all features": {"fit": m_et(), "feats": Fc, **vt},
              "MLP all features": {"fit": m_mlp(), "feats": Fc, **vt}}
    P = run_models(ctx, models, scheme)
    mem = ["GB all features", "ET all features", "MLP all features"]
    ratio = {c: T["GB all features"].std() / T[mem].mean(axis=1).std() for c, T in TR.items()}
    P["COMBINED (pre-registered)"] = P[mem].mean(axis=1) * P.block.map(ratio)
    P.to_csv(f"{out}/eval/stock_comb_{scheme}.csv.gz", index=False)
    mh = market_hat(out, scheme, P)
    res, _ = report(P, ["GB v4 (current)", "GB all features", "COMBINED (pre-registered)"], "GB v4 (current)", mh,
                    f"combined stock layer [{scheme}]")
    res.to_csv(f"{out}/eval/stock_comb_{scheme}_summary.csv", index=False)


def exp_course(ctx, out, scheme):
    """ideas from the course slides, on top of GB2 v4's stock layer (fixed before running):
       L16 sampling bias  -> recent training days weigh more: weight = 0.5 ** (age in trading days / half-life)
       L13 data cleaning  -> (a) drop the 20% training rows whose vol-scaled relative return is closest to 0
                             (their up/down label is close to a coin flip), (b) weight rows by |vol-scaled relative return|
                             (the competition score itself weighs each call by |r|)"""
    med = ctx.lab.isig20.median()
    sig = lambda d: d["isig20"].fillna(med).clip(lower=1e-3)
    vt = dict(target=lambda tr: (tr["r"] - tr["m50"]) / sig(tr), post=lambda d, p: p * sig(d).values)

    def recency(hl):
        def w(tr, y):
            days = np.sort(tr.date.unique())
            age = pd.Series(np.arange(len(days))[::-1], index=days)
            return (0.5 ** (tr.date.map(age).values / hl))
        return w

    def drop_ambiguous(tr, y):
        a = np.abs(np.asarray(y))
        return (a >= np.quantile(a, 0.2)).astype(float)       # weight 0 = row left out

    def by_size(tr, y):
        a = np.abs(np.asarray(y))
        return a / a.mean()
    models = {"GB v4 (current)": {"fit": m_gb(), **vt},
              "L16 recency half-life 250d": {"fit": m_gb(), "weight": recency(250), **vt},
              "L16 recency half-life 500d": {"fit": m_gb(), "weight": recency(500), **vt},
              "L13 drop 20% most ambiguous rows": {"fit": m_gb(), "weight": drop_ambiguous, **vt},
              "L13 weight by |relative return|": {"fit": m_gb(), "weight": by_size, **vt}}
    P = run_models(ctx, models, scheme)
    P.to_csv(f"{out}/eval/stock_course_{scheme}.csv.gz", index=False)
    mh = market_hat(out, scheme, P)
    res, _ = report(P, list(models), "GB v4 (current)", mh, f"course ideas, stock layer [{scheme}]")
    res.to_csv(f"{out}/eval/stock_course_{scheme}_summary.csv", index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs=4)
    ap.add_argument("--exp", required=True)
    ap.add_argument("--scheme", default="yearly", choices=["yearly", "monthly"])
    a = ap.parse_args()
    out = a.dirs[3]
    ctx = ek.Ctx(with_lr=False)
    t0 = time.time()
    {"2a": exp_2a, "2bc": exp_2bc, "2d": exp_2d, "2b2": exp_2b2, "comb": exp_comb, "course": exp_course}[a.exp](ctx, out, a.scheme)
    print(f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
