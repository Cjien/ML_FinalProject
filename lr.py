"""Approach 1: pooled, return-weighted logistic regression.

usage: python lr.py <fin_pred_data dir> <update data dir> <phase1 sample_submission.csv> <out dir>
Every feature for trading date t uses only information available before 09:00 of t.
"""
import sys, glob, os, json
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

BASE, UPD, SUB, OUT = (sys.argv[1:5] + [""] * 4)[:4]
P = {"c": "etl:adj_close", "o": "etl:adj_open", "h": "etl:adj_high", "l": "etl:adj_low",
     "amt": "price:成交金額", "vol": "price:成交股數", "cnt": "price:成交筆數",
     "fh": "foreign_investors_shareholding:全體外資及陸資持股比率",
     "fi": "institutional_investors_trading_summary:外陸資買賣超股數(不含外資自營商)",
     "it": "institutional_investors_trading_summary:投信買賣超股數",
     "d1": "institutional_investors_trading_summary:自營商買賣超股數(自行買賣)",
     "d2": "institutional_investors_trading_summary:自營商買賣超股數(避險)"}
US = ["^VIX", "^IXIC", "^GSPC"]          # row t = previous US session, known before the open of t
TW = ["^TWII", "^KS11", "TX_OI"]         # row t = same-day value, must be lagged


def load():
    top50 = json.load(open(f"{BASE}/data/info.json"))["Top50@Y"]
    frames = []
    for f in sorted(glob.glob(f"{BASE}/data/market/*.csv")):
        s = os.path.basename(f)[:-4]
        d = pd.concat([pd.read_csv(f), pd.read_csv(f"{UPD}/data/market/{s}.csv")])
        d = d.drop_duplicates("date", keep="last").sort_values("date")
        # Exchange holidays appear in the update files as all -1 rows (2026-09-25, 09-28, 10-09, 10-23, 10-26, ...).
        # Keeping them would turn the next day's lagged features and every 20-day rolling feature into NaN for weeks,
        # so drop every all -1 row except a placeholder on the LAST date (the day to predict).
        last = d["date"].max()
        d = d[~((d[P["o"]] == -1) & (d["date"] != last))]
        d.insert(0, "id", s)
        frames.append(d)
    g = pd.concat([pd.read_csv(f"{BASE}/data/global/global_data.csv"),
                   pd.read_csv(f"{UPD}/data/global/global_data.csv")])
    g = g.drop_duplicates("date", keep="last").sort_values("date").set_index("date")
    import vixfix                                    # from 2026-10 the website's ^VIX is not the close: use closes
    g = vixfix.apply(g, verbose=os.environ.get("VIXFIX_VERBOSE") == "1")
    return top50, frames, g


def stock_features(d):
    """d: one stock sorted by date; the last row may be the -1 placeholder of the day to predict."""
    d = d.copy()
    ph = d[P["o"]] == -1                       # placeholder row(s): hide every same-day value
    d.loc[ph, d.columns[2:]] = np.nan
    # a row the website is still filling in (prices published, institutional data not yet): the foreign-holding ratio
    # is -1, which never happens in real data -> treat the institutional / holding columns of that row as missing.
    # (Genuine -1 values of dealer / trust net buy exist in history and are left untouched.)
    part = d[P["fh"]] == -1
    d.loc[part, [P[k] for k in ("fh", "fi", "it", "d1", "d2")]] = np.nan
    c, o, h, l = d[P["c"]], d[P["o"]], d[P["h"]], d[P["l"]]
    r = c / o - 1                              # intraday return = the target quantity
    cc = c.pct_change(fill_method=None)
    f = pd.DataFrame(index=d.index)
    f["intra1"] = r
    f["intra5"] = r.rolling(5).mean()
    f["intra20"] = r.rolling(20).mean()
    f["up20"] = (r > 0).rolling(20).mean()
    f["gap1"] = o / c.shift(1) - 1
    for k in (1, 5, 20, 60):
        f[f"ret{k}"] = c / c.shift(k) - 1
    f["vol5"] = cc.rolling(5).std()
    f["vol20"] = cc.rolling(20).std()
    f["range1"] = (h - l) / c
    f["closepos"] = (c - l) / (h - l).replace(0, np.nan) - 0.5
    f["amt_ratio"] = np.log(d[P["amt"]] / d[P["amt"]].rolling(20).mean())
    f["cnt_ratio"] = np.log(d[P["cnt"]] / d[P["cnt"]].rolling(20).mean())
    v20 = d[P["vol"]].rolling(20).mean()
    for k in ("fi", "it", "d1", "d2"):
        f[f"{k}_1"] = d[P[k]] / v20
        f[f"{k}_5"] = d[P[k]].rolling(5).sum() / v20
    f["fh_chg5"] = d[P["fh"]].diff(5)
    f["rsi"] = d["RSI"] / 100 - 0.5
    f["macd"] = d["MACD"] / c
    f["sma_dev"] = c / d["SMA"] - 1
    f["atr"] = d["ATR"] / c
    f["bb_pos"] = (c - d["BBANDS_mid"]) / (d["BBANDS_upper"] - d["BBANDS_lower"]).replace(0, np.nan)
    f = f.replace([np.inf, -np.inf], np.nan).shift(1)        # <- everything above is known only after the close
    f.insert(0, "date", d["date"]); f.insert(0, "id", d["id"])
    f["r"] = r                                               # target (NaN on the placeholder row)
    return f


def global_features(g, dates):
    g = g.replace(-1, np.nan).reindex(dates).ffill()         # dates missing in the global file: carry last value
    f = pd.DataFrame(index=dates)
    for k in ("^IXIC", "^GSPC"):
        f[f"us_{k[1:]}_1"] = g[k].pct_change(fill_method=None)
        f[f"us_{k[1:]}_5"] = g[k].pct_change(5, fill_method=None)
    f["vix"] = np.log(g["^VIX"])
    f["vix_chg"] = np.log(g["^VIX"]).diff()
    lag = g[TW].shift(1)                                      # same-day series -> use yesterday's
    f["twii_1"] = lag["^TWII"].pct_change(fill_method=None)
    f["twii_5"] = lag["^TWII"].pct_change(5, fill_method=None)
    f["ks_1"] = lag["^KS11"].pct_change(fill_method=None)
    f["oi_chg"] = lag["TX_OI"].diff() / 1e4
    f["oi_lvl"] = lag["TX_OI"] / 1e5
    return f.reset_index(names="date")


def build():
    top50, frames, g = load()
    X = pd.concat([stock_features(d) for d in frames], ignore_index=True)
    dates = sorted(X["date"].unique())
    mk = X.groupby("date")[["intra1", "ret1"]].mean().rename(columns={"intra1": "mkt_intra1", "ret1": "mkt_ret1"})
    X = X.merge(mk.reset_index(), on="date").merge(global_features(g, dates), on="date")
    X["rel_ret1"] = X["ret1"] - X["mkt_ret1"]
    X["rel_ret5"] = X["ret5"] - X.groupby("date")["ret5"].transform("mean")
    feats = [c for c in X.columns if c not in ("id", "date", "r")]
    X = X[X["date"] >= "2020-04-08"].reset_index(drop=True)   # drop the 60-day warm-up
    return top50, X, feats


class Model:
    """winsorise -> standardise -> L2 logistic regression weighted by |intraday return|."""
    def __init__(self, C, weighted=True):
        self.C, self.weighted = C, weighted

    def fit(self, X, r):
        self.lo, self.hi = X.quantile(0.005), X.quantile(0.995)
        self.med = X.median()
        Z = self._prep(X)
        self.sc = StandardScaler().fit(Z)
        w = np.abs(r) / np.abs(r).mean() if self.weighted else None
        self.lr = LogisticRegression(C=self.C, max_iter=2000).fit(self.sc.transform(Z), (r > 0).astype(int), sample_weight=w)
        return self

    def _prep(self, X):
        return X.clip(self.lo, self.hi, axis=1).fillna(self.med)

    def proba(self, X):
        return self.lr.predict_proba(self.sc.transform(self._prep(X)))[:, 1]


def score(pred, r):
    return float(np.mean((2 * pred - 1) * r))


def main():
    os.makedirs(OUT, exist_ok=True)
    top50, X, feats = build()
    lab = X[X["r"].notna()]
    print(f"{len(lab)} labelled rows, {len(feats)} features, {lab.date.min()} .. {lab.date.max()}")

    # ---- 1. choose C (and weighting) by expanding-window validation, all before 2026-06-01
    folds = [("2023-01-01", "2024-01-01"), ("2024-01-01", "2025-01-01"),
             ("2025-01-01", "2026-01-01"), ("2026-01-01", "2026-06-01")]
    rows = []
    for weighted in (True, False):
        for C in (1e-4, 1e-3, 1e-2, 1e-1, 1):
            sc = []
            for a, b in folds:
                tr = lab[lab.date < a]
                va = lab[(lab.date >= a) & (lab.date < b) & lab.id.isin(top50)]
                m = Model(C, weighted).fit(tr[feats], tr["r"])
                sc.append(score((m.proba(va[feats]) > 0.5).astype(int), va["r"]))
            rows.append(dict(weighted=weighted, C=C, **{f"val{a[:4]}": s for (a, _), s in zip(folds, sc)}, mean=np.mean(sc)))
    cv = pd.DataFrame(rows)
    print("\nvalidation score x1e4 (top50 only):")
    print((cv.set_index(["weighted", "C"]) * 1e4).round(2).to_string())
    best = cv.loc[cv["mean"].idxmax()]
    C, weighted = float(best.C), bool(best.weighted)
    print(f"\nchosen: C={C}, weighted={weighted}")

    # ---- 2. Phase 1 backtest: train < 2026-06-01, predict Jun-Sep; then Oct-Nov as a second hold-out
    sub = pd.read_csv(SUB, dtype={"id": str})
    p1_dates = list(sub.columns[1:])
    tr = lab[lab.date < "2026-06-01"]
    m = Model(C, weighted).fit(tr[feats], tr["r"])
    t50 = lab[lab.id.isin(top50)]
    for name, te in (("Phase1 2026-06..09", t50[t50.date.isin(p1_dates)]), ("hold-out 2026-10..11", t50[t50.date > p1_dates[-1]])):
        pred = (m.proba(te[feats]) > 0.5).astype(int)
        acc = ((pred == 1) == (te["r"] > 0)).mean()
        print(f"{name}: LR {score(pred, te['r'])*1e4:6.2f} | all-1 {te['r'].mean()*1e4:6.2f} | all-0 {-te['r'].mean()*1e4:6.2f} "
              f"| perfect {te['r'].abs().mean()*1e4:6.2f}  (x1e-4)  acc {acc:.3f}  frac pred up {pred.mean():.2f}")
    p1 = t50[t50.date.isin(p1_dates)].assign(pred=lambda d: (m.proba(d[feats]) > 0.5).astype(int))
    daily = p1.groupby("date").apply(lambda d: score(d.pred.values, d.r.values), include_groups=False)
    print(f"Phase1 daily score: mean {daily.mean()*1e4:.2f}e-4, std {daily.std()*1e4:.2f}e-4, positive days {int((daily > 0).sum())}/{len(daily)}")
    wide = p1.pivot(index="id", columns="date", values="pred").loc[sub["id"], p1_dates].reset_index()
    assert wide.shape == sub.shape and wide.notna().all().all()
    wide.to_csv(f"{OUT}/phase1_lr.csv", index=False)

    coef = pd.Series(m.lr.coef_[0], index=feats).sort_values(key=np.abs, ascending=False)
    coef.to_csv(f"{OUT}/lr_coef.csv", header=["coef"])
    print("\ntop coefficients (standardised features):")
    print(coef.head(12).round(4).to_string())

    # ---- 3. Phase 2: refit on everything labelled, predict the newest (placeholder) date
    new = X[X["r"].isna() & X.id.isin(top50)]
    if len(new):
        day = new["date"].max()
        m2 = Model(C, weighted).fit(lab[feats], lab["r"])
        new = new[new.date == day].set_index("id").loc[sub["id"]]
        out = pd.DataFrame({"id": new.index, day: (m2.proba(new[feats]) > 0.5).astype(int)})
        out.to_csv(f"{OUT}/phase2_{day}_lr.csv", index=False)
        print(f"\nPhase 2 prediction for {day}: {int(out[day].sum())} up / {len(out)}")


if __name__ == "__main__":
    main()
