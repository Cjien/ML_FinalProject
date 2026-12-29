"""Neural additive model (Agarwal et al., 2021) in plain numpy: one tiny ReLU network per input feature, prediction = sum of
the 54 sub-network outputs + constant, so every prediction splits exactly into per-feature contributions.
Loss = 0.5 * mean squared error + 0.5 * sum_j lam_j * mean(output_j^2)   (lam_j may differ for stock and market features)."""
import numpy as np


class NAM:
    def __init__(self, lam, hidden=16, epochs=12, lr=2e-3, batch=1024, seed=0):
        self.lam, self.H, self.epochs, self.lr, self.batch, self.seed = np.asarray(lam, np.float32), hidden, epochs, lr, batch, seed

    def _h(self, X): return np.maximum(X[:, :, None] * self.W + self.B, 0)

    def fit(self, X, y):
        X, y = X.astype(np.float32), y.astype(np.float32); n, F = X.shape; g = np.random.default_rng(self.seed); H = self.H
        s = g.choice([-1., 1.], (F, H)); k = g.uniform(-2.5, 2.5, (F, H))                 # each unit starts with its kink inside the data range
        self.W = s.astype(np.float32); self.B = (-s * k).astype(np.float32); self.V = (g.normal(0, .02, (F, H))).astype(np.float32); self.b = np.float32(y.mean())
        P = [self.W, self.B, self.V]; M = [np.zeros_like(p) for p in P]; S = [np.zeros_like(p) for p in P]; t = 0
        for _ in range(self.epochs):
            o = g.permutation(n)
            for i in range(0, n - self.batch + 1, self.batch):
                j = o[i:i + self.batch]; x, m = X[j], len(j); h = self._h(x); out = np.einsum("nfh,fh->nf", h, self.V)
                mu = out.mean(0); e = out.sum(1) + self.b - y[j]; d = (e[:, None] + self.lam * (out - mu)) / m            # d loss / d output_j
                a = d[:, :, None] * (h > 0) * self.V; G = [np.einsum("nfh,nf->fh", a, x), a.sum(0), np.einsum("nf,nfh->fh", d, h)]
                self.b -= np.float32(self.lr) * e.mean(); t += 1
                for q in range(3):
                    M[q] = .9 * M[q] + .1 * G[q]; S[q] = .999 * S[q] + .001 * G[q] ** 2
                    P[q] -= (self.lr * (M[q] / (1 - .9 ** t)) / (np.sqrt(S[q] / (1 - .999 ** t)) + 1e-8)).astype(np.float32)
        self.mean = self._raw(X).mean(0); return self

    def _raw(self, X):
        X = X.astype(np.float32); return np.concatenate([np.einsum("nfh,fh->nf", self._h(X[i:i + 8192]), self.V) for i in range(0, len(X), 8192)])

    def contributions(self, X): return self._raw(X) - self.mean                      # centred on the training data
    def predict(self, X): return self._raw(X).sum(1) + self.b
