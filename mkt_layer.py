"""Steps 3-5 of the market-layer work: candidate market layers, evaluated with the step-1 protocol (mkt_eval.py).

usage: python3 mkt_layer.py <fin_pred_data dir> <update data dir> <phase1 sample_submission.csv> <out dir> [step]
       step = 3 (bias handling, default) | 5 (model family) | 4 (external features, needs data_ext/ext_daily.csv)

Every candidate is a MarketV configuration.  It is refit before every month 2022-01..2026-05 (monthly rolling) and
before every year (yearly folds); Phase 1 and Oct-Nov are printed as REFERENCE ONLY and never used to choose.
Besides the score table, mechanism checks are printed so that a candidate is accepted only when the reason it helps
is visible in the data (see analyse()).
"""
import sys, os
import numpy as np, pandas as pd
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
import mkt_eval as ev                      # protocol + metrics; importing it also patches lr with gb2's stationary features
import gb2

OUT = sys.argv[4]
STEP = sys.argv[5] if len(sys.argv) > 5 else "3"
REVERSAL = ["avg_ret5", "avg_ret20", "avg_intra5"]   # cross-sectional means of past returns (short-term reversal family)


class MarketV:
    """Day-level market model.
    alpha     : ridge penalty (standardised features)
    intercept : 'fit'  = constant learnt from the training mean of m (the old behaviour)
                'none' = no constant; with centred features the slope is unchanged, so this removes only the fixed tilt
                'recent' = constant = mean of m over the previous `window` trading days (known before the open)
    drop      : features left out
    model     : 'ridge' | 'logit' (|m|-weighted logistic on sign m) | 'gb' (tiny regression trees)
    halflife  : None or sample-weight half-life in trading days (recent days count more)
    gate      : None or q in (0,1): bet only when |m_hat| exceeds the q-quantile of the in-sample |m_hat|, else net=0
    """
    def __init__(self, alpha=10.0, intercept="fit", drop=(), model="ridge", halflife=None, gate=None, window=60, extra=()):
        self.alpha, self.intercept, self.drop, self.model = alpha, intercept, tuple(drop), model
        self.halflife, self.gate, self.window, self.extra = halflife, gate, window, tuple(extra)

    def feats(self, D, mfeats):
        return [f for f in list(mfeats) + list(self.extra) if f not in self.drop]

    def fit(self, D, tr_days, mfeats):
        F = self.feats(D, mfeats)
        T = D.loc[tr_days]
        self.lo, self.hi, self.med = T[F].quantile(0.01), T[F].quantile(0.99), T[F].median()
        Z0 = self._prep(T[F])
        self.sc = StandardScaler().fit(Z0)
        Z = self.sc.transform(Z0)
        y = T["m"].clip(*T["m"].quantile([0.01, 0.99]))
        base = self._base(D, tr_days)
        if self.intercept == "recent":
            y = y - base
        w = None
        if self.halflife:
            age = np.arange(len(T))[::-1]
            w = 0.5 ** (age / self.halflife)
        fit_int = self.intercept == "fit"
        if self.model == "ridge":
            self.m = Ridge(alpha=self.alpha, fit_intercept=fit_int).fit(Z, y, sample_weight=w)
        elif self.model == "logit":
            sw = np.abs(y) / np.abs(y).mean() * (1 if w is None else w)
            self.m = LogisticRegression(C=1.0 / self.alpha, fit_intercept=fit_int, max_iter=2000).fit(Z, (y > 0).astype(int), sample_weight=sw)
        elif self.model == "gb":
            self.m = HistGradientBoostingRegressor(learning_rate=0.03, max_iter=150, max_leaf_nodes=3, min_samples_leaf=100,
                                                   l2_regularization=1.0, random_state=0).fit(Z, y, sample_weight=w)
            self.gb_center = float(np.average(self.m.predict(Z), weights=w)) if self.intercept != "fit" else 0.0
        self.F = F
        ins = self._raw(Z) + base
        self.thr = np.quantile(np.abs(ins), self.gate) if self.gate else 0.0
        return self

    def _prep(self, X):
        return X.clip(self.lo, self.hi, axis=1).fillna(self.med)

    def _base(self, D, days):
        if self.intercept != "recent":
            return np.zeros(len(days))
        return D["m"].shift(1).rolling(self.window, min_periods=20).mean().reindex(days).fillna(0).values

    def _raw(self, Z):
        if self.model == "logit":                       # decision value, centred at 0 like the others
            return self.m.decision_function(Z)
        if self.model == "gb":
            return self.m.predict(Z) - self.gb_center
        return self.m.predict(Z)

    def predict(self, D, days):
        Z = self.sc.transform(self._prep(D.loc[days, self.F]))
        return self._raw(Z) + self._base(D, days)

    def net(self, D, days):
        p = self.predict(D, days)
        return np.where(np.abs(p) > self.thr, np.sign(p), 0.0)


def candidates(step):
    if step == "3":
        c = {}
        for icpt in ("fit", "none", "recent"):
            for drop in ((), REVERSAL):
                for alpha in (10, 100, 1000):
                    c[f"ridge a={alpha} icpt={icpt}{' -rev' if drop else ''}"] = MarketV(alpha, icpt, drop)
        return c
    if step == "3E":                                    # gate on top of the configurations retained from step 3
        c = {}
        for base in STEP3_KEEP:
            for q in (None, 0.3, 0.5, 0.7):
                kw = dict(base[1]); kw["gate"] = q
                c[f"{base[0]} gate={q}"] = MarketV(**kw)
        return c
    if step == "5":
        c = {}
        for base in STEP3_KEEP:
            kw = dict(base[1])
            c[f"{base[0]}"] = MarketV(**kw)
            c[f"{base[0]} halflife=250"] = MarketV(**{**kw, "halflife": 250})
            c[f"{base[0]} halflife=500"] = MarketV(**{**kw, "halflife": 500})
            c[f"{base[0]} -> logit"] = MarketV(**{**kw, "model": "logit"})
            c[f"{base[0]} -> gb"] = MarketV(**{**kw, "model": "gb"})
        return c
    raise ValueError(step)


STEP3_KEEP = []                                          # filled from the command line in later steps (see main)


def evaluate(name, mv, D, mfeats):
    def fn(tr, te):
        return mv.fit(D, tr, mfeats).net(D, te)
    mon = ev.run_blocks(fn, D, [(a, a, b) for a, b in zip(ev.MONTHS[:-1], ev.MONTHS[1:])])
    yr = ev.run_blocks(fn, D, [(a, a, b) for _, a, b in ev.YEARS])
    rf = ev.run_blocks(fn, D, [(c, a, b) for _, c, a, b in ev.REF])
    # keep the raw prediction too (for mechanism checks)
    def fp(tr, te):
        return mv.fit(D, tr, mfeats).predict(D, te)
    raw = ev.run_blocks(fp, D, [(a, a, b) for a, b in zip(ev.MONTHS[:-1], ev.MONTHS[1:])])
    return mon, yr, rf, raw


def analyse(name, mon, yr, rf, raw, D):
    m = D["m"]
    rows = [dict(candidate=name, scheme="monthly", period="pooled", **ev.metrics(mon, m[mon.index]))]
    for y, a, b in ev.YEARS:
        s = mon[(mon.index >= a) & (mon.index < b)]
        rows.append(dict(candidate=name, scheme="monthly", period=y, **ev.metrics(s, m[s.index])))
        s = yr[(yr.index >= a) & (yr.index < b)]
        rows.append(dict(candidate=name, scheme="yearly", period=y, **ev.metrics(s, m[s.index])))
    for y, _, a, b in ev.REF:
        s = rf[(rf.index >= a) & (rf.index < b)]
        rows.append(dict(candidate=name, scheme="REFERENCE", period=y, **ev.metrics(s, m[s.index])))
    # mechanism: does a larger |prediction| come with a higher hit rate? (quintiles of |raw| within each year)
    q = pd.DataFrame({"raw": raw, "m": m[raw.index]})
    q["year"] = q.index.str[:4]
    q["bucket"] = q.groupby("year")["raw"].transform(lambda x: pd.qcut(x.abs(), 5, labels=False, duplicates="drop"))
    q["hit"] = np.sign(q.raw) == np.sign(q.m)
    q["gain"] = np.sign(q.raw) * q.m * 1e4
    mech = q.groupby("bucket").agg(hit=("hit", "mean"), gain=("gain", "mean"), n=("hit", "size"))
    return rows, mech


def main():
    os.makedirs(OUT, exist_ok=True)
    _, X, D, sfeats, mfeats = gb2.build()
    if STEP == "4":
        E = pd.read_csv("data_ext/ext_features.csv").set_index("date")
        D = D.join(E, how="left")
        ext = list(E.columns)
    for spec in sys.argv[6:]:                           # retained configs from earlier steps: name=key:value,key:value
        nm, kv = spec.split("=", 1)
        kw = {}
        for p in kv.split(","):
            k, v = p.split(":")
            kw[k] = tuple(REVERSAL) if (k == "drop" and v == "rev") else (float(v) if k in ("alpha", "halflife", "gate") else v)
        STEP3_KEEP.append((nm, kw))
    cands = candidates(STEP if STEP != "4" else "5")
    if STEP == "4":
        groups = {"+ext all": ext, "+tx night": ["ext_tx_night", "ext_tx_range"], "+tsm/sox": ["ext_tsm", "ext_sox"],
                  "+es/twd": ["ext_es", "ext_twd"], "+twd": ["ext_twd"]}
        cands = {n: MarketV(**kw) for n, kw in STEP3_KEEP}
        cands |= {f"{n} {g}": MarketV(**{**kw, "extra": cols}) for n, kw in STEP3_KEEP for g, cols in groups.items()}
    allrows, mechs = [], {}
    for name, mv in cands.items():
        mon, yr, rf, raw = evaluate(name, mv, D, mfeats)
        rows, mech = analyse(name, mon, yr, rf, raw, D)
        allrows += rows
        mechs[name] = mech
    res = pd.DataFrame(allrows)
    res.to_csv(f"{OUT}/mkt_step{STEP}.csv", index=False)
    pd.set_option("display.width", 260); pd.set_option("display.max_rows", 500)

    pooled = res[(res.scheme == "monthly") & (res.period == "pooled")].set_index("candidate")
    per_year = res[res.scheme == "monthly"].pivot(index="candidate", columns="period", values="skill")
    yearly = res[res.scheme == "yearly"].pivot(index="candidate", columns="period", values="skill")
    tilt = res[res.scheme == "monthly"].pivot(index="candidate", columns="period", values="avg_net")
    summ = pooled[["days", "real_up_days", "long_days", "short_days", "hit", "corr", "timing", "bias", "skill", "skill_lo", "skill_hi",
                   "all1", "all0", "perfect", "captured"]].copy()
    yrs = [y for y, _, _ in ev.YEARS]
    summ["yrs_skill>0 (monthly)"] = (per_year[yrs] > 0).sum(1)
    summ["worst_yr_skill (monthly)"] = per_year[yrs].min(1)
    summ["yrs_skill>0 (yearly)"] = (yearly[yrs] > 0).sum(1)
    print(f"===== step {STEP}: pooled monthly rolling 2022-01..2026-05 (x1e4), sorted by skill =====")
    print(summ.sort_values("skill", ascending=False).round(3).to_string())
    print("\n----- skill per year (monthly rolling) -----")
    print(per_year[yrs].loc[summ.sort_values("skill", ascending=False).index].round(2).to_string())
    print("\n----- average net position per year (tilt; real all-1 per year below) -----")
    print(tilt[yrs].loc[summ.sort_values("skill", ascending=False).index].round(2).to_string())
    allone = res[(res.scheme == "monthly")].groupby("period")["all1"].first()[yrs]
    print("real all-1 (mean m):", allone.round(2).to_dict())
    print("\n----- mechanism: hit rate and gain (x1e4) by |prediction| quintile (0 = smallest), pooled over years -----")
    for name in summ.sort_values("skill", ascending=False).index[:8]:
        mk = mechs[name]
        print(f"{name:45s} hit " + " ".join(f"{h:.3f}" for h in mk.hit) + " | gain " + " ".join(f"{g:6.2f}" for g in mk.gain))
    print("\n----- REFERENCE ONLY (not used for any choice) -----")
    ref = res[res.scheme == "REFERENCE"][["candidate", "period", "days", "real_up_days", "long_days", "hit", "timing", "bias", "skill",
                                          "all1", "all0", "perfect", "captured"]]
    print(ref.sort_values(["period", "candidate"]).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
