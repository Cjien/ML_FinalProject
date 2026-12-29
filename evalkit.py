"""To-do 0a: one evaluation harness for every system (full model and each layer), so that all experiments are comparable.

usage:
  python3 evalkit.py <fin_pred_data dir> <update data dir> <phase1 sample_submission.csv> <out dir> \
          --system gb2v3|lr [--scheme yearly|monthly|both] [--name NAME] [--param key=value ...]
  python3 evalkit.py <...4 dirs...> --compare NAME_A NAME_B [--scheme yearly|monthly]

Protocol (selection uses days before 2026-06-01 only):
  yearly  : refit before each of 2022, 2023, 2024, 2025, 2026-01 and predict that year (2026: Jan-May)
  monthly : refit before every month 2022-01 .. 2026-05 and predict that month (53 refits)
  REFERENCE ONLY: refit before 2026-06-01, predict Phase 1 (Jun-Sep) and Oct-Nov; printed separately, never used to choose.
Reported for every period and pooled over the validation periods:
  full model : score with day-bootstrap 95% interval, split into market-timing and cross-sectional parts; accuracy;
               share predicted up vs real share up; all-1, all-0, perfect score, perfect timing, perfect cross; captured
  market layer (if the system has one): sign(m_hat) as the day's bet -> hit rate, timing = bias + skill (see mkt_eval.py)
  stock layer  (if the system has one): cross-sectional score of sign(s_hat) alone; daily rank IC (Spearman between
               s_hat and r within the Top50) with its t-statistic; mean de-meaned return by s_hat quintile (monotonicity)
Daily series are written to <out>/eval/<name>_<scheme>_daily.csv so two systems can be compared day by day (--compare).
"""
import sys, os, argparse, time
import numpy as np, pandas as pd
import lr

LR_GLOBAL = lr.global_features
import gb2                                         # noqa: E402  (patches lr.global_features with the stationary version)
import gb2v3                                       # noqa: E402
import mkt_eval as ev                              # noqa: E402
from mkt_layer import MarketV                      # noqa: E402
from sklearn.ensemble import HistGradientBoostingRegressor  # noqa: E402

YEARS = [("2022", "2022-01-01", "2023-01-01"), ("2023", "2023-01-01", "2024-01-01"), ("2024", "2024-01-01", "2025-01-01"),
         ("2025", "2025-01-01", "2026-01-01"), ("2026/1-5", "2026-01-01", "2026-06-01")]
REF = [("Phase1 6-9", "2026-06-01", "2026-06-01", "2026-10-01"), ("Oct-Nov", "2026-06-01", "2026-10-01", "2099-01-01")]
MONTHS = pd.date_range("2022-01-01", "2026-06-01", freq="MS").strftime("%Y-%m-%d").tolist()


# ------------------------------------------------------------------ data context (built once)
class Ctx:
    def __init__(self, with_lr=True):
        if with_lr:
            lr.global_features = LR_GLOBAL
            _, XL, self.featsL = lr.build()
            self.XL = XL.set_index(["date", "id"])
            lr.global_features = gb2.global_features
        self.top50, self.X, self.D, self.sfeats, self.mfeats, _ = gb2v3.build()
        # per-stock volatility of intraday returns over the previous 20 days (X.intra1 is already lagged)
        self.X = self.X.sort_values(["id", "date"])
        self.X["isig20"] = self.X.groupby("id").intra1.transform(lambda s: s.rolling(20, min_periods=10).std())
        self.X = self.X.sort_index()
        self.lab = self.X[self.X.r.notna()]
        self.t50 = self.lab[self.lab.id.isin(self.top50)]
        self.Dl = self.D[self.D.m.notna()]


# ------------------------------------------------------------------ systems: fit(ctx, cut) then predict(ctx, te) -> dict
class GB2v3:
    """market ridge (no intercept) + GB stock layer on r - Top50 mean, centred in the Top50; up iff k*m_hat + s_hat > 0"""
    def __init__(self, k=1.0, alpha=100.0, seeds=(0, 1, 2), leaves=4, min_leaf=10000, n_iter=720, lr_=0.05, max_features=0.5,
                 max_bins=255, vol_target=False):
        self.k, self.alpha, self.seeds = float(k), float(alpha), tuple(seeds)
        self.vol_target = str(vol_target).lower() in ("1", "true", "yes")
        self.gb = dict(max_leaf_nodes=int(leaves), min_samples_leaf=int(min_leaf), max_iter=int(n_iter), learning_rate=float(lr_),
                       max_features=float(max_features), max_bins=int(max_bins), l2_regularization=1.0, early_stopping=False)

    def fit(self, ctx, cut):
        self.mv = MarketV(alpha=self.alpha, intercept="none").fit(ctx.D, ctx.Dl.index[ctx.Dl.index < cut], ctx.mfeats)
        tr = ctx.lab[ctx.lab.date < cut]
        y = tr["r"] - tr["m50"]
        if self.vol_target:                        # to-do 2c: learn (r - Top50 mean) / own 20-day intraday volatility
            self.sig_med = tr["isig20"].median()
            y = y / self._sig(tr)
        y = y.clip(*y.quantile([0.01, 0.99]))
        self.sm = [HistGradientBoostingRegressor(random_state=s, **self.gb).fit(tr[ctx.sfeats], y) for s in self.seeds]
        return self

    def predict(self, ctx, te):
        days = sorted(te.date.unique())
        m = te["date"].map(pd.Series(self.mv.predict(ctx.D, days), index=days)).values
        s = np.mean([g.predict(te[ctx.sfeats]) for g in self.sm], axis=0)
        if self.vol_target:                        # back to return units so it can be added to m_hat
            s = s * self._sig(te).values
        s = gb2.center(te, s)
        return dict(pred=((self.k * m + s) > 0).astype(int), m_hat=m, s_hat=s)

    def _sig(self, d):
        return d["isig20"].fillna(self.sig_med).clip(lower=1e-3)


class LR:
    """approach 1: pooled |r|-weighted logistic regression; no explicit layers (stock score = probability)"""
    def __init__(self, C=1.0):
        self.C = float(C)

    def fit(self, ctx, cut):
        tr = ctx.XL[(ctx.XL.index.get_level_values(0) < cut) & ctx.XL.r.notna()]
        self.m = lr.Model(self.C, True).fit(tr[ctx.featsL], tr["r"])
        return self

    def predict(self, ctx, te):
        Z = ctx.XL.loc[list(zip(te.date, te.id)), ctx.featsL]
        p = self.m.proba(Z)
        return dict(pred=(p > 0.5).astype(int), m_hat=None, s_hat=None)


class GB2v3LR(GB2v3):
    """to-do 1c: GB2 v3 whose market input is the average of its ridge m_hat and LR's implied net position,
    the LR net rescaled to m_hat units with standard deviations measured on the training days (in-sample)"""
    def __init__(self, w_lr=0.5, **kw):
        super().__init__(**kw)
        self.w_lr = float(w_lr)

    def fit(self, ctx, cut):
        super().fit(ctx, cut)
        self.lr = LR().fit(ctx, cut)
        tr = ctx.t50[ctx.t50.date < cut]
        tr = tr[tr.date >= "2020-06-01"]
        net = pd.Series(2 * self.lr.predict(ctx, tr)["pred"] - 1, index=tr.index).groupby(tr.date).mean()
        mh = pd.Series(self.mv.predict(ctx.D, list(net.index)), index=net.index)
        self.ratio = mh.std() / net.std()
        return self

    def predict(self, ctx, te):
        p = super().predict(ctx, te)
        net = pd.Series(2 * self.lr.predict(ctx, te)["pred"] - 1, index=te.index).groupby(te.date).transform("mean").values
        m = (1 - self.w_lr) * p["m_hat"] + self.w_lr * net * self.ratio
        return dict(pred=((self.k * m + p["s_hat"]) > 0).astype(int), m_hat=m, s_hat=p["s_hat"])


class GB2v3Breadth(GB2v3):
    """item 1 (more market information): GB2 v3 with the 12 breadth features of mkt2.py added to the market ridge"""
    def fit(self, ctx, cut):
        if "br_up1" not in ctx.D.columns:
            import mkt2
            ctx.D = ctx.D.join(mkt2.breadth(ctx.X))
            ctx.Dl = ctx.D[ctx.D.m.notna()]
        self.extra = [c for c in ctx.D.columns if c.startswith("br_")]
        super().fit(ctx, cut)
        self.mv = MarketV(alpha=self.alpha, intercept="none", extra=self.extra).fit(ctx.D, ctx.Dl.index[ctx.Dl.index < cut], ctx.mfeats)
        return self


class GB2v5(GB2v3):
    """GB2 v5 = GB2 v4 + the two candidates adopted with the relaxed (+0.4) threshold on 2026-11-13:
       market layer : + 12 breadth features (mkt2.breadth)                         [yearly +0.42, monthly +0.65]
       stock layer  : + overnight/intraday features, US peer overnight return, industry 20-day intraday trend,
                      and the forecast is the average of GB (3 seeds), ExtraTrees and MLP, rescaled to GB's spread
                      measured on in-sample Top50 rows                            [yearly +0.99, monthly +0.48]
       Both use the 2c volatility-scaled stock target (as GB2 v4)."""
    def __init__(self, **kw):
        kw.setdefault("vol_target", True)
        super().__init__(**kw)

    @staticmethod
    def prepare(ctx):
        if getattr(ctx, "v5_ready", False):
            return
        import stock_eval as se, mkt2
        newo = se.add_overnight_features(ctx)
        se.add_peer_features(ctx)
        ctx.v5_feats = list(ctx.sfeats) + newo + ["rk_peer_ret", "rk_peer_rel", "rk_ind_intra20"]
        ctx.D = ctx.D.join(mkt2.breadth(ctx.X))
        ctx.Dl = ctx.D[ctx.D.m.notna()]
        ctx.v5_breadth = [c for c in ctx.D.columns if c.startswith("br_")]
        ctx.v5_ready = True

    def fit(self, ctx, cut):
        import stock_eval as se
        self.prepare(ctx)
        self.mv = MarketV(alpha=self.alpha, intercept="none", extra=ctx.v5_breadth).fit(ctx.D, ctx.Dl.index[ctx.Dl.index < cut], ctx.mfeats)
        tr = ctx.lab[ctx.lab.date < cut]
        self.sig_med = tr["isig20"].median()
        y = (tr["r"] - tr["m50"]) / self._sig(tr)
        y = y.clip(*y.quantile([0.01, 0.99]))
        F = ctx.v5_feats
        self.members = [se.m_gb(seeds=self.seeds)(tr, F, y), se.m_et()(tr, F, y), se.m_mlp()(tr, F, y)]
        sub = tr[tr.id.isin(ctx.top50)]
        sub = sub.sample(n=min(20000, len(sub)), random_state=0)
        g = gb2.center(sub, self.members[0](sub))
        avg = gb2.center(sub, np.mean([f(sub) for f in self.members], axis=0))
        self.ratio = g.std() / avg.std()
        return self

    def predict(self, ctx, te):
        days = sorted(te.date.unique())
        m = te["date"].map(pd.Series(self.mv.predict(ctx.D, days), index=days)).values
        s = np.mean([f(te) for f in self.members], axis=0) * self.ratio * self._sig(te).values
        s = gb2.center(te, s)
        return dict(pred=((self.k * m + s) > 0).astype(int), m_hat=m, s_hat=s)


class GB2v5s(GB2v5):
    """GB2 v5 stock layer only: market layer exactly as GB2 v4 (ridge, alpha 100, no intercept, 23 features, no breadth),
    stock layer as GB2 v5.  Tested on 2026-11-13 to separate the two v5 changes."""
    def fit(self, ctx, cut):
        super().fit(ctx, cut)
        self.mv = MarketV(alpha=self.alpha, intercept="none").fit(ctx.D, ctx.Dl.index[ctx.Dl.index < cut], ctx.mfeats)
        return self


SYSTEMS = {"gb2v3": GB2v3, "lr": LR, "gb2v3lr": GB2v3LR, "gb2v3br": GB2v3Breadth, "gb2v5": GB2v5, "gb2v5s": GB2v5s}


# ------------------------------------------------------------------ running
def run(ctx, system, scheme):
    """returns row-level predictions for every validation block of the scheme plus the reference block"""
    if scheme == "yearly":
        blocks = [(a, a, b, "val") for _, a, b in YEARS]
    else:
        blocks = [(a, a, b, "val") for a, b in zip(MONTHS[:-1], MONTHS[1:])]
    blocks += [("2026-06-01", "2026-06-01", "2099-01-01", "ref")]
    if hasattr(system, "prepare"):                 # build any extra features BEFORE the test rows are taken
        system.prepare(ctx)
    out = []
    for cut, a, b, kind in blocks:
        te = ctx.t50[(ctx.t50.date >= a) & (ctx.t50.date < b)]
        if not len(te):
            continue
        system.fit(ctx, cut)
        p = system.predict(ctx, te)
        o = te[["date", "id", "r"]].copy()
        o["pred"] = p["pred"]
        o["m_hat"] = p["m_hat"] if p["m_hat"] is not None else np.nan
        o["s_hat"] = p["s_hat"] if p["s_hat"] is not None else np.nan
        o["kind"] = kind
        out.append(o)
    return pd.concat(out, ignore_index=True)


def boot_ci(x, n=5000, seed=0):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return np.percentile(means, 2.5), np.percentile(means, 97.5)


def daily(P):
    """per-day series: total score, timing and cross parts, real mean, perfect parts"""
    s = 2 * P["pred"] - 1
    g = P.assign(s=s, sr=s * P.r, ar=P.r.abs()).groupby("date")
    D = pd.DataFrame({"tot": g.sr.mean(), "net": g.s.mean(), "m": g.r.mean(), "perfect": g.ar.mean()})
    D["timing"] = D.net * D.m
    D["cross"] = D.tot - D.timing
    rr = P.r - P.groupby("date").r.transform("mean")
    D["perfect_cross"] = rr.abs().groupby(P.date).mean()
    if P.m_hat.notna().all():
        mh = P.groupby("date").m_hat.first()
        D["mkt_net"] = np.sign(mh)
    if P.s_hat.notna().all():
        sgn = np.sign(P.s_hat)
        D["stock_cross"] = ((sgn - sgn.groupby(P.date).transform("mean")) * P.r).groupby(P.date).mean()
        D["ic"] = P.groupby("date").apply(lambda d: d.s_hat.rank().corr(d.r.rank()), include_groups=False)
    return D


def summarize(P, D, label):
    lo, hi = boot_ci(D.tot)
    row = dict(period=label, days=len(D), score=D.tot.mean() * 1e4, lo=lo * 1e4, hi=hi * 1e4,
               timing=D.timing.mean() * 1e4, cross=D.cross.mean() * 1e4,
               acc=float(((P.pred == 1) == (P.r > 0)).mean()), frac_up=float(P.pred.mean()), real_up=float((P.r > 0).mean()),
               all1=D.m.mean() * 1e4, all0=-D.m.mean() * 1e4, perfect=D.perfect.mean() * 1e4,
               perfect_timing=D.m.abs().mean() * 1e4, perfect_cross=D.perfect_cross.mean() * 1e4)
    row["captured"] = row["score"] / row["perfect"]
    if "mkt_net" in D:
        mm = ev.metrics(D.mkt_net.values, D.m.values)
        row |= {f"mkt_{k}": mm[k] for k in ("hit", "timing", "bias", "skill", "skill_lo", "skill_hi", "captured")}
    if "stock_cross" in D:
        lo2, hi2 = boot_ci(D.stock_cross)
        ic = D.ic.dropna()
        row |= dict(stk_cross=D.stock_cross.mean() * 1e4, stk_cross_lo=lo2 * 1e4, stk_cross_hi=hi2 * 1e4,
                    stk_ic=ic.mean(), stk_ic_t=ic.mean() / ic.std() * np.sqrt(len(ic)))
    return row


def quintiles(P):
    """mean de-meaned return (x1e4) by s_hat quintile within each day, and hit rate by |m_hat| quintile"""
    out = {}
    if P.s_hat.notna().all():
        q = P.groupby("date").s_hat.transform(lambda s: pd.qcut(s.rank(method="first"), 5, labels=False))
        rr = P.r - P.groupby("date").r.transform("mean")
        out["stock: mean (r - day mean) x1e4 by s_hat quintile (0 = lowest)"] = (rr.groupby(q).mean() * 1e4).round(2).tolist()
    if P.m_hat.notna().all():
        d = P.groupby("date").agg(m=("r", "mean"), mh=("m_hat", "first"))
        q = pd.qcut(d.mh.abs().rank(method="first"), 5, labels=False)
        out["market: hit rate by |m_hat| quintile (0 = smallest)"] = ((np.sign(d.mh) == np.sign(d.m)).groupby(q).mean()).round(3).tolist()
    return out


def evaluate(P):
    rows = []
    V = P[P.kind == "val"]
    for y, a, b in YEARS:
        s = V[(V.date >= a) & (V.date < b)]
        rows.append(summarize(s, daily(s), y))
    rows.append(summarize(V, daily(V), "POOLED 2022-2026/5"))
    R = P[P.kind == "ref"]
    for y, _, a, b in REF:
        s = R[(R.date >= a) & (R.date < b)]
        if len(s):
            rows.append(summarize(s, daily(s), "REF " + y))
    return pd.DataFrame(rows)


def show(res, title):
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 50)
    full = ["period", "days", "score", "lo", "hi", "timing", "cross", "acc", "frac_up", "real_up", "all1", "all0",
            "perfect", "perfect_timing", "perfect_cross", "captured"]
    print(f"\n===== {title}: full model (x1e4) =====")
    print(res[full].round(3).to_string(index=False))
    mk = [c for c in res.columns if c.startswith("mkt_")]
    if mk:
        print("\n----- market layer alone (sign of m_hat as the day's bet) -----")
        print(res[["period", "days"] + mk + ["all1", "perfect_timing"]].round(3).to_string(index=False))
    sk = [c for c in res.columns if c.startswith("stk_")]
    if sk:
        print("\n----- stock layer alone (sign of centred s_hat) -----")
        print(res[["period", "days"] + sk + ["perfect_cross"]].round(3).to_string(index=False))


def compare(out, a, b, scheme):
    A = pd.read_csv(f"{out}/eval/{a}_{scheme}_daily.csv", index_col=0)
    B = pd.read_csv(f"{out}/eval/{b}_{scheme}_daily.csv", index_col=0)
    J = A.join(B, lsuffix="_a", rsuffix="_b", how="inner")
    J = J[J.index < "2026-06-01"]
    rows = []
    for y, s, e in YEARS + [("POOLED", "2000", "2026-06-01")]:
        j = J[(J.index >= s) & (J.index < e)]
        for part in ("tot", "timing", "cross"):
            d = j[f"{part}_b"] - j[f"{part}_a"]
            lo, hi = boot_ci(d)
            rows.append(dict(period=y, part=part, a=j[f"{part}_a"].mean() * 1e4, b=j[f"{part}_b"].mean() * 1e4,
                             diff=d.mean() * 1e4, lo=lo * 1e4, hi=hi * 1e4))
    r = pd.DataFrame(rows)
    print(f"paired day-level comparison, {b} minus {a} ({scheme}, validation only, x1e4):")
    print(r.round(2).to_string(index=False))
    t = r[(r.part == "tot") & (r.period != "POOLED")]
    print(f"years where {b} > {a}: {int((t['diff'] > 0).sum())}/5")
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs=4)
    ap.add_argument("--system", default="gb2v3")
    ap.add_argument("--scheme", default="yearly", choices=["yearly", "monthly", "both"])
    ap.add_argument("--name")
    ap.add_argument("--param", nargs="*", default=[])
    ap.add_argument("--compare", nargs=2)
    a = ap.parse_args()
    out = a.dirs[3]
    os.makedirs(f"{out}/eval", exist_ok=True)
    if a.compare:
        for sc in (["yearly", "monthly"] if a.scheme == "both" else [a.scheme]):
            compare(out, a.compare[0], a.compare[1], sc)
        return
    kw = {}
    for p in a.param:
        k, v = p.split("=")
        kw[k] = tuple(int(x) for x in v.split(",")) if k == "seeds" else v
    name = a.name or a.system
    ctx = Ctx(with_lr=(a.system in ("lr", "gb2v3lr")))
    for sc in (["yearly", "monthly"] if a.scheme == "both" else [a.scheme]):
        t0 = time.time()
        P = run(ctx, SYSTEMS[a.system](**kw), sc)
        P.to_csv(f"{out}/eval/{name}_{sc}_rows.csv.gz", index=False)
        daily(P).to_csv(f"{out}/eval/{name}_{sc}_daily.csv")
        res = evaluate(P)
        res.to_csv(f"{out}/eval/{name}_{sc}_summary.csv", index=False)
        show(res, f"{name} [{sc}] ({time.time() - t0:.0f}s)")
        for k, v in quintiles(P[P.kind == "val"]).items():
            print(f"{k}: {v}")


if __name__ == "__main__":
    main()
