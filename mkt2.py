"""More information for the market layer, part 1 (no new data):
  item 1  breadth / internal structure of the market, from the 100 stocks' already-lagged features
  item 4  bottom-up market forecast: a stock-level model on RAW (un-demeaned) intraday returns using raw stock
          features only, averaged over the Top50 each day
usage: python3 mkt2.py <fin_pred_data dir> <update data dir> <phase1 sample_submission.csv> <out dir>

Same protocol as mkt1.py: monthly rolling refits 2022-01..2026-05 (days < 2026-06-01 only), paired day-level
comparison with the current market layer (ridge alpha 100, no intercept).  Acceptance fixed in advance:
pooled gain >= 0.5, better in >= 4 of 5 years, and the mechanism check behaves as intended.
Before modelling, each new feature is checked for how much of it the existing features already explain (R^2) and
whether its unexplained part correlates with the Top50 intraday return, year by year.
"""
import sys, os
import numpy as np, pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import HistGradientBoostingRegressor
import gb2
import mkt_eval as ev
import mkt1

OUT = sys.argv[4]


def breadth(X):
    """day-level breadth features; every input column of X is already lagged (known before the open)"""
    g = X.groupby("date")
    f = pd.DataFrame(index=sorted(X.date.unique()))
    f["br_up1"] = g.ret1.apply(lambda s: (s > 0).mean())                    # share of stocks up yesterday (close-to-close)
    f["br_intra_up1"] = g.intra1.apply(lambda s: (s > 0).mean())           # share up yesterday open-to-close
    f["br_disp1"] = g.ret1.std()                                            # cross-sectional dispersion of yesterday's return
    f["br_disp_intra1"] = g.intra1.std()
    f["br_skew1"] = g.ret1.skew()
    f["br_above_sma"] = g.sma_dev.apply(lambda s: (s > 0).mean())          # share above their moving average
    f["br_up20"] = g.ret20.apply(lambda s: (s > 0).mean())
    f["br_up60"] = g.ret60.apply(lambda s: (s > 0).mean())
    f["br_closepos"] = g.closepos.mean()                                    # where stocks closed in yesterday's range
    f["br_limit_up"] = g.ret1.apply(lambda s: (s > 0.095).mean())
    f["br_limit_dn"] = g.ret1.apply(lambda s: (s < -0.095).mean())
    tsmc = X[X.id == "2330"].set_index("date").ret1
    f["br_tsmc_vs_mean"] = tsmc.reindex(f.index) - g.ret1.mean()           # heavyweight vs equal-weight yesterday
    return f


def overlap_check(D, new, base_feats):
    H = D[(D.index < "2026-06-01") & D.m.notna()]
    Z = H[base_feats].fillna(H[base_feats].median())
    rows = []
    for c in new:
        x = H[c].fillna(H[c].median())
        r = x - LinearRegression().fit(Z, x).predict(Z)
        row = dict(feature=c, r2_by_existing=1 - r.var() / x.var(), corr_raw=x.corr(H.m), corr_new_part=r.corr(H.m))
        for y in ("2020", "2021", "2022", "2023", "2024", "2025", "2026"):
            s = H.index.str[:4] == y
            row[y] = r[s].corr(H.m[s])
        row["same sign years"] = int(max((pd.Series([row[y] for y in ("2020", "2021", "2022", "2023", "2024", "2025", "2026")]) > 0).sum(),
                                         (pd.Series([row[y] for y in ("2020", "2021", "2022", "2023", "2024", "2025", "2026")]) < 0).sum()))
        rows.append(row)
    return pd.DataFrame(rows)


def bottom_up(X, top50, raw_feats):
    """monthly rolling: GB on raw intraday returns from raw stock features, averaged over the Top50 per test day"""
    lab = X[X.r.notna()]
    out = []
    for a, b in zip(ev.MONTHS[:-1], ev.MONTHS[1:]):
        tr = lab[lab.date < a]
        y = tr.r.clip(*tr.r.quantile([0.01, 0.99]))
        m = HistGradientBoostingRegressor(max_leaf_nodes=4, min_samples_leaf=10000, max_iter=300, learning_rate=0.05,
                                          max_features=0.5, l2_regularization=1.0, early_stopping=False, random_state=0).fit(tr[raw_feats], y)
        te = lab[(lab.date >= a) & (lab.date < b) & lab.id.isin(top50)]
        if len(te):
            out.append(pd.Series(m.predict(te[raw_feats]), index=te.index).groupby(te.date).mean())
    return pd.concat(out)


def judge(name, p, base, m):
    net, bnet = np.sign(p), np.sign(base)
    mm = m[p.index]
    g, bg = net * mm, bnet * mm
    d = g - bg
    lo, hi = mkt1.ev_boot(d)
    r = dict(candidate=name, **{k: v for k, v in ev.metrics(net, mm).items() if k in ("hit", "corr", "timing", "bias", "skill", "captured", "long_days")},
             diff=d.mean() * 1e4, lo=lo * 1e4, hi=hi * 1e4)
    for y, a, b in ev.YEARS:
        s = (p.index >= a) & (p.index < b)
        r[f"d {y}"] = d[s].mean() * 1e4
    r["years better"] = int(sum(r[f"d {y}"] > 0 for y, _, _ in ev.YEARS))
    return r


def main():
    os.makedirs(f"{OUT}/eval", exist_ok=True)
    top50, X, D, sf, mf = gb2.build()
    base_feats = [c for c in D.columns if c != "m"]
    B = breadth(X)
    D = D.join(B)
    m = D["m"]
    pd.set_option("display.width", 260); pd.set_option("display.max_columns", 40)

    ov = overlap_check(D, list(B.columns), base_feats)
    print("===== item 1: breadth features, overlap with existing market features (days < 2026-06) =====")
    print(ov.round(3).to_string(index=False))

    base = mkt1.run_monthly(lambda: mkt1.Linear("ridge"), D, base_feats)
    rows = [judge("base ridge", base, base, m)]
    allb = mkt1.run_monthly(lambda: mkt1.Linear("ridge", extra=list(B.columns)), D, base_feats)
    rows.append(judge("1 +all breadth", allb, base, m))
    keep = ov[(ov.r2_by_existing < 0.5) & (ov["same sign years"] >= 6)].feature.tolist()     # rule fixed before modelling
    print(f"\nbreadth features passing the pre-model screen (R2 < 0.5 and same-sign new part in >= 6 of 7 years): {keep}")
    if keep:
        sel = mkt1.run_monthly(lambda: mkt1.Linear("ridge", extra=keep), D, base_feats)
        rows.append(judge("1 +screened breadth", sel, base, m))

    raw_feats = [f[3:] for f in sf]
    bu = bottom_up(X, top50, raw_feats).reindex(base.index)
    print(f"\nitem 4: corr(bottom-up forecast, base m_hat) = {np.corrcoef(bu, base)[0, 1]:.3f}, "
          f"sign agreement {(np.sign(bu) == np.sign(base)).mean():.3f}")
    rows.append(judge("4 bottom-up alone", bu - bu.expanding().mean().shift(1).bfill(), base, m))   # remove its own past mean (tilt)
    sb, su = base.expanding().std().shift(1).bfill(), bu.expanding().std().shift(1).bfill()
    bu_c = bu - bu.expanding().mean().shift(1).bfill()
    rows.append(judge("4 ensemble base + bottom-up", base / sb + bu_c / su, base, m))

    res = pd.DataFrame(rows)
    res.to_csv(f"{OUT}/eval/mkt2_candidates.csv", index=False)
    print(f"\nreal 2022-01..2026-05: up days {(m[base.index] > 0).mean():.3f}, all-1 {m[base.index].mean()*1e4:.2f}, "
          f"all-0 {-m[base.index].mean()*1e4:.2f}, perfect timing {m[base.index].abs().mean()*1e4:.2f}")
    print("\n===== candidates vs base (paired day-level gain, x1e4) =====")
    print(res.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
