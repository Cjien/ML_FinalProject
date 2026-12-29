"""Step 1 of the market-layer work: a fixed evaluation protocol for "betting on the market direction".

usage: python3 mkt_eval.py <fin_pred_data dir> <update data dir> <phase1 sample_submission.csv> <out dir>

A market-layer candidate outputs, for each trading day t, a net position  net_t in [-1, 1]
(+1 = all 50 stocks predicted up, -1 = all down, 0 = half / half).  With m_t = Top50 equal-weight
intraday return, its contribution to the competition score is  timing = mean_t(net_t * m_t), which splits into
    bias  = mean(net) * mean(m)            what a constant tilt earns from the period's drift (luck)
    skill = mean(net*m) - mean(net)*mean(m) = covariance(net, m)   day-by-day judgement
Every table also shows the real outcome: share of up days, all-1 (= mean m), all-0, the perfect-timing
ceiling mean|m|, and the share of the ceiling captured.

Protocol (all selection uses days before 2026-06-01 only):
  * yearly folds   : train on days < Y, test on year Y, for Y = 2022, 2023, 2024, 2025, 2026 Jan-May
  * monthly rolling: retrain before every month 2022-01 .. 2026-05, predict that month; pooled ~1070 days
  * selection metric: pooled monthly-rolling skill, with the yearly folds as a consistency check
  * Phase 1 (2026-06..09) and Oct-Nov are printed in a separate "reference only" block and never used to choose.
Candidates are registered in CANDIDATES; later steps add theirs there.
"""
import sys, os
import numpy as np, pandas as pd
import lr

LR_GLOBAL = lr.global_features                     # keep approach-1 features before gb2 patches the module
import gb2                                         # noqa: E402  (patches lr.global_features with stationary ones)

OUT = sys.argv[4]
YEARS = [("2022", "2022-01-01", "2023-01-01"), ("2023", "2023-01-01", "2024-01-01"), ("2024", "2024-01-01", "2025-01-01"),
         ("2025", "2025-01-01", "2026-01-01"), ("2026/1-5", "2026-01-01", "2026-06-01")]
REF = [("Phase1 6-9", "2026-06-01", "2026-06-01", "2026-10-01"), ("Oct-Nov", "2026-06-01", "2026-10-01", "2099-01-01")]
MONTHS = pd.date_range("2022-01-01", "2026-06-01", freq="MS").strftime("%Y-%m-%d").tolist()


# ------------------------------------------------------------------ metrics
def metrics(net, m, n_boot=2000, seed=0):
    net, m = np.asarray(net, float), np.asarray(m, float)
    tim = float(np.mean(net * m))
    bias = float(np.mean(net) * np.mean(m))
    nz = net != 0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(m), (n_boot, len(m)))
    bt = (net[idx] * m[idx]).mean(1)
    bs = bt - net[idx].mean(1) * m[idx].mean(1)
    return dict(days=len(m), real_up_days=float(np.mean(m > 0)), long_days=float(np.mean(net > 0)),
                short_days=float(np.mean(net < 0)), avg_net=float(np.mean(net)),
                hit=float(np.mean(np.sign(net[nz]) == np.sign(m[nz]))) if nz.any() else np.nan,
                corr=float(np.corrcoef(net, m)[0, 1]) if np.std(net) > 0 else np.nan,
                timing=tim * 1e4, timing_lo=np.percentile(bt, 2.5) * 1e4, timing_hi=np.percentile(bt, 97.5) * 1e4,
                bias=bias * 1e4, skill=(tim - bias) * 1e4,
                skill_lo=np.percentile(bs, 2.5) * 1e4, skill_hi=np.percentile(bs, 97.5) * 1e4,
                all1=float(np.mean(m)) * 1e4, all0=-float(np.mean(m)) * 1e4, perfect=float(np.mean(np.abs(m))) * 1e4,
                captured=tim / float(np.mean(np.abs(m))))


# ------------------------------------------------------------------ data
def load():
    lr.global_features = LR_GLOBAL
    top50, XL, featsL = lr.build()                 # approach-1 feature table (for the LR reference)
    lr.global_features = gb2.global_features
    _, X, D, sfeats, mfeats = gb2.build()          # GB2 tables; D = one row per day, D.m = Top50 mean return
    return top50, XL, featsL, D, mfeats


# ------------------------------------------------------------------ candidates: fn(train_days, test_days) -> net per test day
def make_candidates(top50, XL, featsL, D, mfeats):
    Dl = D[D.m.notna()]
    labL = XL[XL.r.notna()]
    t50L = labL[labL.id.isin(top50)]

    def all1(tr, te):
        return np.ones(len(te))

    def all0(tr, te):
        return -np.ones(len(te))

    def gb2_ridge(tr, te):                         # current GB2 market layer: sign of ridge prediction, alpha 10
        return np.sign(gb2.Market(10.0).fit(Dl.loc[tr, mfeats], Dl.loc[tr, "m"]).predict(D.loc[te, mfeats]))

    def lr_implied(tr, te):                        # approach 1: net share of its 50 up/down predictions
        cut = te[0]
        trs = labL[labL.date < cut]
        tes = t50L[t50L.date.isin(te)]
        s = 2 * (lr.Model(1.0, True).fit(trs[featsL], trs["r"]).proba(tes[featsL]) > 0.5) - 1
        return pd.Series(s, index=tes.index).groupby(tes.date).mean().reindex(te).values

    return {"all-1": all1, "all-0": all0, "LR implied": lr_implied, "GB2 ridge a=10": gb2_ridge}


# ------------------------------------------------------------------ runners
def run_blocks(fn, D, blocks):
    """blocks: list of (train_cut, test_start, test_end); returns a Series net indexed by test day"""
    Dl = D[D.m.notna()]
    parts = []
    for cut, a, b in blocks:
        tr = Dl.index[Dl.index < cut]
        te = Dl.index[(Dl.index >= a) & (Dl.index < b)]
        if len(te):
            parts.append(pd.Series(fn(tr, te), index=te))
    return pd.concat(parts)


def main():
    os.makedirs(OUT, exist_ok=True)
    top50, XL, featsL, D, mfeats = load()
    m = D["m"]
    cands = make_candidates(top50, XL, featsL, D, mfeats)
    monthly_blocks = [(a, a, b) for a, b in zip(MONTHS[:-1], MONTHS[1:])]
    yearly_blocks = [(a, a, b) for _, a, b in YEARS]
    rows = []
    for name, fn in cands.items():
        mon = run_blocks(fn, D, monthly_blocks)
        rows.append(dict(candidate=name, scheme="monthly rolling", period="2022-01..2026-05", **metrics(mon, m[mon.index])))
        for y, a, b in YEARS:                      # monthly-rolling predictions, split by year
            s = mon[(mon.index >= a) & (mon.index < b)]
            rows.append(dict(candidate=name, scheme="monthly rolling", period=y, **metrics(s, m[s.index])))
        yr = run_blocks(fn, D, yearly_blocks)
        for y, a, b in YEARS:
            s = yr[(yr.index >= a) & (yr.index < b)]
            rows.append(dict(candidate=name, scheme="yearly fold", period=y, **metrics(s, m[s.index])))
        rf = run_blocks(fn, D, [(c, a, b) for _, c, a, b in REF])
        for y, _, a, b in REF:
            s = rf[(rf.index >= a) & (rf.index < b)]
            rows.append(dict(candidate=name, scheme="REFERENCE ONLY", period=y, **metrics(s, m[s.index])))
        print(f"done: {name}", flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(f"{OUT}/mkt_eval.csv", index=False)

    pd.set_option("display.width", 250)
    cols = ["candidate", "period", "days", "real_up_days", "long_days", "hit", "corr", "timing", "bias", "skill",
            "skill_lo", "skill_hi", "all1", "all0", "perfect", "captured"]
    for scheme in ("monthly rolling", "yearly fold", "REFERENCE ONLY"):
        print(f"\n===== {scheme}  (score x1e4) =====")
        t = res[res.scheme == scheme][cols].sort_values(["period", "candidate"])
        print(t.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
