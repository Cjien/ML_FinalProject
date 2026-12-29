"""Approach: neural network (multilayer perceptron). No linear/ridge/logistic layer and no boosting anywhere.

Two forms, both built only from features known before 09:00 of day t:
  pooled : ONE network, one row per stock-day, inputs = 31 per-day stock ranks + 23 market features,
           target = r / (own 20-day intraday volatility); predict 1 iff the output > 0
  two    : stock network (31 ranks -> (r - Top50 mean) / volatility, centred in the Top50)
           + market network (23 market features -> Top50 mean return); predict 1 iff m_hat + s_hat > 0
"""
import numpy as np, pandas as pd
from sklearn.neural_network import MLPRegressor


def sig(d, med):
    return d["isig20"].fillna(med).clip(lower=1e-3)


class Scale:
    """clip at the training 1% / 99% quantiles -> training median for missing values -> z-score"""
    def fit(self, Z):
        self.lo, self.hi, self.med = Z.quantile(.01), Z.quantile(.99), Z.median()
        W = self._p(Z); self.mu, self.sd = W.mean(), W.std().replace(0, 1)
        return self

    def _p(self, Z):
        return Z.clip(self.lo, self.hi, axis=1).fillna(self.med)

    def __call__(self, Z):
        return ((self._p(Z) - self.mu) / self.sd).values


def fit_net(X, y, seed, epochs, hidden=(64, 32), alpha=1e-2):
    """big-data network: Adam, batch 1024, lr 0.001, fixed number of epochs (no random-row early stopping,
    because rows of the same day would then sit in both parts)"""
    import warnings; warnings.filterwarnings("ignore")
    return MLPRegressor(hidden_layer_sizes=hidden, activation="relu", solver="adam", alpha=alpha, batch_size=1024, learning_rate_init=1e-3,
                        max_iter=epochs, tol=0, n_iter_no_change=10**6, random_state=seed).fit(X, y)


def fit_market_net(X, y, seed, alpha, hidden=(8,)):
    """one row per day (~1500 rows): tiny tanh network, L-BFGS, strong L2"""
    import warnings; warnings.filterwarnings("ignore")
    return MLPRegressor(hidden_layer_sizes=hidden, activation="tanh", solver="lbfgs", alpha=alpha, max_iter=500, random_state=seed).fit(X, y)


class PooledNN:
    """FINAL configuration: one network, 54 inputs, hidden (64, 32), relu, L2 0.01, 12 epochs, average of 5 seeds"""
    def __init__(self, epochs=12, seeds=(0, 1, 2, 3, 4)):
        self.epochs, self.seeds = epochs, seeds

    @staticmethod
    def table(ctx, d):
        M = ctx.D[ctx.mfeats].add_prefix("M_").reindex(d["date"]); M.index = d.index
        return pd.concat([d[ctx.sfeats], M], axis=1)

    def fit(self, ctx, cut):
        tr = ctx.lab[ctx.lab.date < cut]; self.med = tr.isig20.median()
        y = tr.r / sig(tr, self.med); y = y.clip(*y.quantile([.01, .99])).values
        Z = self.table(ctx, tr); self.s = Scale().fit(Z); X = self.s(Z)
        self.ms = [fit_net(X, y, k, self.epochs) for k in self.seeds]
        return self

    def raw(self, ctx, te):                       # one column per seed, in return units
        X = self.s(self.table(ctx, te))
        return np.column_stack([m.predict(X) for m in self.ms]) * sig(te, self.med).values[:, None]

    def predict(self, ctx, te):
        f = self.raw(ctx, te).mean(1)
        m = pd.Series(f, index=te.index).groupby(te.date).transform("mean").values
        return dict(pred=(f > 0).astype(int), m_hat=m, s_hat=f - m)


class BaggedNN(PooledNN):
    """STABLE configuration (chosen on the 2022 .. 2026-05 yearly folds, analysis/nn_stable.py): 10 networks, each trained on a
    different random 70% of the training DAYS, L2 penalty 30 instead of 0.01; everything else as PooledNN"""
    def __init__(self, epochs=12, seeds=tuple(range(10)), alpha=30.0, frac=.7):
        super().__init__(epochs, seeds); self.alpha, self.frac = alpha, frac

    def fit(self, ctx, cut):
        tr = ctx.lab[ctx.lab.date < cut]; self.med = tr.isig20.median()
        y = tr.r / sig(tr, self.med); y = y.clip(*y.quantile([.01, .99])).values
        Z = self.table(ctx, tr); self.s = Scale().fit(Z); X = self.s(Z); d = tr.date.unique(); self.ms = []
        for k in self.seeds:
            w = tr.date.isin(np.random.default_rng(1000 + k).choice(d, int(self.frac * len(d)), replace=False)).values
            self.ms.append(fit_net(X[w], y[w], k, self.epochs, alpha=self.alpha))
        return self
