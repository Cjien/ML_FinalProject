"""Summary of analysis/nn_selection.py. usage: python3 analysis/nn_selection_eval.py"""
import numpy as np, pandas as pd
Z = pd.read_pickle("out/nn_selection.pkl"); V, P = Z["V"], Z["P"]; day = V.date.values; r = V.r.values; yr = pd.Series(V.date.str[:4].values).groupby(day).first(); ix = np.random.default_rng(0).integers(0, len(yr), (3000, len(yr)))
daily = lambda p: pd.Series((2 * p - 1) * r).groupby(day).mean() * 1e4; up = lambda f: (f > 0).astype(int); T = {}; base = None
for n, X in P.items():
    K = X.shape[1]; h = K // 2; g = np.random.default_rng(0); agree, gap = [], []
    for _ in range(10):
        o = g.permutation(K); a, b = up(X[:, o[:h]].mean(1)), up(X[:, o[h:]].mean(1)); agree.append((a == b).mean()); gap.append(abs((daily(a) - daily(b)).groupby(yr).mean()).mean())
    d = daily(up(X.mean(1))); base = d if base is None else base; one = np.array([daily(up(X[:, k])).groupby(yr).mean().values for k in range(K)]); mm = pd.Series(up(X.mean(1)) * 2. - 1).groupby(day).mean(); rm = pd.Series(r).groupby(day).mean() * 1e4
    x = (d - base).values; T[n] = dict(score=d.mean(), min_year=d.groupby(yr).mean().min(), diff=x.mean(), lo=np.percentile(x[ix].mean(1), 2.5), hi=np.percentile(x[ix].mean(1), 97.5), agree_pct=100 * np.mean(agree), gap_year=np.mean(gap), seed_sd_year=one.std(0, ddof=1).mean(), daily_sd=d.std(), market=(mm * rm).mean(), sec=Z["sec"][n], **d.groupby(yr).mean().to_dict())
Q = pd.DataFrame(T).T; Q.to_csv("out/nn_selection_results.csv"); pd.set_option("display.width", 260); print(Q.round(2).to_string())
