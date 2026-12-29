"""To-dos 1b-1e: market-layer candidates, judged against the current market layer by PAIRED day-level comparison.

usage: python3 mkt1.py <fin_pred_data dir> <update data dir> <phase1 sample_submission.csv> <out dir>

Base (current GB2 v3 market layer): ridge alpha 100, no intercept, 23 day-level features.
Candidates (registered before running; validation 2022-01..2026-05, monthly rolling refits, days < 2026-06-01 only):
  1b collinearity / extreme values
     group-PC   : features grouped by economic meaning, first principal component of each group (fit on training days),
                  ridge on the 9 group factors -> overlapping features can no longer take opposite signs inside a group
     sign-con   : ridge whose every coefficient is forced to keep the sign of that feature's own correlation with m
                  on the training days (the 11/11 KOSPI case: univariate +, multivariate -)
     univariate : average of one-feature regressions (ignores overlap entirely; classic robust forecast combination)
     clip 5/95  : base with features winsorised at the 5% / 95% training quantiles instead of 1% / 99%
  1c ensemble with LR: sign( m_hat / sd + LR net position / sd ), sds from previous out-of-sample days only
  1d calendar : base + weekday dummies, first / last 3 trading days of the month, TAIFEX settlement day
                (3rd Wednesday), first day after / last day before a break of >= 4 calendar days
  1e TWD      : base + previous-day USD/TWD return (central bank, data_ext)
Acceptance (fixed in advance): pooled skill gain >= 0.5 (above the 0b noise floor), better in >= 4 of 5 years,
and the mechanism check behaves as intended.  Phase 1 / Oct-Nov are not used.
"""
import sys, os
import numpy as np, pandas as pd
from scipy.optimize import lsq_linear
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import gb2
import mkt_eval as ev
from mkt_layer import MarketV

OUT = sys.argv[4]
GROUPS = {"tw_asia_1d": ["mkt_intra1", "mkt_ret1", "twii_1", "ks_1"],
          "us_1d": ["us_IXIC_1", "us_GSPC_1"], "us_5d": ["us_IXIC_5", "us_GSPC_5"],
          "reversal": ["twii_5", "avg_ret5", "avg_ret20", "avg_intra5"],
          "technical": ["avg_rsi", "avg_sma_dev", "avg_bb_pos"], "vol": ["vix_dev", "vix_chg", "avg_vol20"],
          "futures": ["oi_z", "oi_chg_z"], "flows": ["avg_fi_5", "avg_it_5"], "volume": ["avg_amt_ratio"]}


class Prep:
    """winsorise at training quantiles, median-fill, standardise (training statistics only)"""
    def __init__(self, q=0.01):
        self.q = q

    def fit(self, T):
        self.lo, self.hi, self.med = T.quantile(self.q), T.quantile(1 - self.q), T.median()
        self.sc = StandardScaler().fit(self._c(T))
        return self

    def _c(self, T):
        return T.clip(self.lo, self.hi, axis=1).fillna(self.med)

    def __call__(self, T):
        return self.sc.transform(self._c(T))


class Linear:
    """mode: ridge | signcon | univariate | grouppc ; no intercept (as in GB2 v3)"""
    def __init__(self, mode="ridge", alpha=100.0, q=0.01, extra=()):
        self.mode, self.alpha, self.q, self.extra = mode, alpha, q, list(extra)

    def fit(self, D, tr, feats):
        self.F = list(feats) + self.extra
        T = D.loc[tr]
        y = T["m"].clip(*T["m"].quantile([0.01, 0.99])).values
        self.p = Prep(self.q).fit(T[self.F])
        Z = self.p(T[self.F])
        if self.mode == "grouppc":
            self.pcs = {g: PCA(1).fit(Z[:, [self.F.index(c) for c in cols if c in self.F]]) for g, cols in GROUPS.items()}
            Z = self._groups(Z)
        if self.mode in ("ridge", "grouppc"):
            self.b = Ridge(alpha=self.alpha, fit_intercept=False).fit(Z, y).coef_
        elif self.mode == "signcon":
            s = np.sign([np.corrcoef(Z[:, j], y)[0, 1] for j in range(Z.shape[1])])
            A = np.vstack([Z, np.sqrt(self.alpha) * np.eye(Z.shape[1])])
            lb = np.where(s > 0, 0, -np.inf); ub = np.where(s > 0, np.inf, 0)
            self.b = lsq_linear(A, np.r_[y, np.zeros(Z.shape[1])], bounds=(lb, ub)).x
            self.sign_univ = s
        elif self.mode == "univariate":
            slopes = np.array([Z[:, j] @ y / (Z[:, j] @ Z[:, j]) for j in range(Z.shape[1])])
            comp = Z @ slopes / Z.shape[1]
            c = comp @ y / (comp @ comp)                        # scale the average back to return units
            self.b = slopes / Z.shape[1] * c
        return self

    def _groups(self, Z):
        return np.column_stack([self.pcs[g].transform(Z[:, [self.F.index(c) for c in cols if c in self.F]])[:, 0]
                                for g, cols in GROUPS.items()])

    def predict(self, D, days):
        Z = self.p(D.loc[days, self.F])
        if self.mode == "grouppc":
            Z = self._groups(Z)
        return Z @ self.b


def calendar(index):
    d = pd.to_datetime(pd.Series(index, index=index))
    f = pd.DataFrame(index=index)
    for k in range(5):
        f[f"cal_wd{k}"] = (d.dt.weekday == k).astype(float)
    ym = d.dt.to_period("M")
    pos = d.groupby(ym).cumcount()
    n = d.groupby(ym).transform("size")
    f["cal_month_first3"] = (pos < 3).astype(float)
    f["cal_month_last3"] = (pos >= n - 3).astype(float)
    f["cal_settle"] = ((d.dt.weekday == 2) & d.dt.day.between(15, 21)).astype(float)   # TAIFEX settlement: 3rd Wednesday
    gap_prev = d.diff().dt.days
    gap_next = (-d.diff(-1)).dt.days
    f["cal_after_break"] = (gap_prev >= 4).astype(float)
    f["cal_before_break"] = (gap_next >= 4).astype(float)        # the exchange holiday calendar is published in advance
    return f


def run_monthly(model_factory, D, feats):
    def fn(tr, te):
        return model_factory().fit(D, tr, feats).predict(D, te)
    return ev.run_blocks(fn, D, [(a, a, b) for a, b in zip(ev.MONTHS[:-1], ev.MONTHS[1:])])


def main():
    os.makedirs(f"{OUT}/eval", exist_ok=True)
    _, X, D, sf, mf = gb2.build()
    feats = [c for c in D.columns if c != "m"]
    C = calendar(D.index)
    E = pd.read_csv("data_ext/ext_features.csv").set_index("date")[["ext_twd"]]
    D = D.join(C).join(E)
    m = D["m"]

    cands = {
        "base ridge": lambda: Linear("ridge"),
        "1b group-PC": lambda: Linear("grouppc"),
        "1b sign-con": lambda: Linear("signcon"),
        "1b univariate": lambda: Linear("univariate"),
        "1b clip 5/95": lambda: Linear("ridge", q=0.05),
        "1d +calendar": lambda: Linear("ridge", extra=list(C.columns)),
        "1e +TWD": lambda: Linear("ridge", extra=["ext_twd"]),
    }
    preds = {k: run_monthly(f, D, feats) for k, f in cands.items()}
    # sanity: base must equal the evalkit / GB2 v3 market layer
    chk = pd.read_csv(f"{OUT}/eval/gb2v3_monthly_rows.csv.gz").query("kind == 'val'").groupby("date").m_hat.first()
    print("base vs GB2 v3 market layer, max |diff| of m_hat:", float((preds["base ridge"] - chk.reindex(preds["base ridge"].index)).abs().max()))

    # 1c: ensemble with LR's implied net position (both scaled by the sd of their own previous out-of-sample values)
    L = pd.read_csv(f"{OUT}/eval/lr_monthly_rows.csv.gz").query("kind == 'val'")
    lrnet = (2 * L.pred - 1).groupby(L.date).mean()
    b = preds["base ridge"]
    sd_b = b.expanding().std().shift(1).bfill()
    sd_l = lrnet.reindex(b.index).expanding().std().shift(1).bfill()
    preds["1c +LR ensemble"] = b / sd_b + lrnet.reindex(b.index) / sd_l

    base_gain = np.sign(preds["base ridge"]) * m[preds["base ridge"].index]
    rows = []
    for k, p in preds.items():
        net = np.sign(p)
        mm = m[p.index]
        r = dict(candidate=k, **{c: v for c, v in ev.metrics(net, mm).items()
                                  if c in ("days", "hit", "corr", "timing", "bias", "skill", "skill_lo", "skill_hi", "captured", "long_days")})
        gain = net * mm
        dlt = gain - base_gain
        lo, hi = ev_boot(dlt)
        r |= dict(diff_vs_base=dlt.mean() * 1e4, diff_lo=lo * 1e4, diff_hi=hi * 1e4)
        for y, a, bb in ev.YEARS:
            sel = (p.index >= a) & (p.index < bb)
            r[f"skill {y}"] = ev.metrics(net[sel], mm[sel])["skill"]
            r[f"d {y}"] = dlt[sel].mean() * 1e4
        r["years better"] = int(sum(r[f"d {y}"] > 0 for y, _, _ in ev.YEARS))
        # extreme-input days: any |z| of the base features > 2.5 on that day (z from the full validation sample, analysis only)
        Z = (D.loc[p.index, feats] - D.loc[p.index, feats].mean()) / D.loc[p.index, feats].std()
        ext = (Z.abs() > 2.5).any(axis=1)
        r["hit extreme days"] = float((np.sign(p[ext]) == np.sign(mm[ext])).mean())
        r["gain extreme days"] = float(gain[ext].mean() * 1e4)
        r["n extreme"] = int(ext.sum())
        rows.append(r)
    res = pd.DataFrame(rows)
    res.to_csv(f"{OUT}/eval/mkt1_candidates.csv", index=False)
    pd.set_option("display.width", 260); pd.set_option("display.max_columns", 40)
    print(f"\nreal: up days {float((m[b.index] > 0).mean()):.3f}, all-1 {m[b.index].mean()*1e4:.2f}, all-0 {-m[b.index].mean()*1e4:.2f}, "
          f"perfect timing {m[b.index].abs().mean()*1e4:.2f} (x1e4, 2022-01..2026-05, {len(b)} days)")
    print("\n===== market-layer candidates, monthly rolling (x1e4); diff = paired day-level gain vs base =====")
    print(res[["candidate", "hit", "corr", "timing", "bias", "skill", "skill_lo", "skill_hi", "captured", "long_days",
               "diff_vs_base", "diff_lo", "diff_hi", "years better"]].round(3).to_string(index=False))
    print("\n----- per year: skill, and paired difference vs base -----")
    print(res[["candidate"] + [f"skill {y}" for y, _, _ in ev.YEARS] + [f"d {y}" for y, _, _ in ev.YEARS]].round(2).to_string(index=False))
    print("\n----- extreme-input days (any base feature |z| > 2.5) -----")
    print(res[["candidate", "n extreme", "hit extreme days", "gain extreme days"]].round(3).to_string(index=False))

    # mechanism check for sign-con: how many coefficients of the base ridge disagree with their univariate sign?
    tr = D.index[(D.index < "2026-06-01") & D.m.notna()]
    base = Linear("ridge").fit(D, tr, feats)
    sc = Linear("signcon").fit(D, tr, feats)
    flip = pd.DataFrame({"univariate sign": sc.sign_univ, "base ridge coef": base.b, "sign-con coef": sc.b}, index=feats)
    flip = flip[np.sign(flip["base ridge coef"]) != flip["univariate sign"]]
    print(f"\nbase ridge coefficients whose sign disagrees with the feature's own correlation (fit on all days < 2026-06): {len(flip)}")
    print((flip * [1, 1e4, 1e4]).round(3).to_string())


def ev_boot(x, n=5000, seed=0):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    mm = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return np.percentile(mm, 2.5), np.percentile(mm, 97.5)


if __name__ == "__main__":
    main()
