"""Conditional cell models.

For every column j we learn p(x_j | x_-j) from a reference table. A cell's surprise is
    z_ij = |x_ij - centre_ij| / max(sigma_ij, SIGMA_FLOOR)           (in column-standardised units)
where centre/sigma come from the model's predictive distribution:
  * tabpfn : median and (q84 - q16)/2 of TabPFN's predictive quantiles  (the foundation model)
  * forest : random-forest mean and sqrt(tree variance + OOB noise)     (cheap stand-in for smoke tests)
"""
import numpy as np
from sklearn.model_selection import KFold

SIGMA_FLOOR = 0.1


class _Forest:
    def __init__(self, n_estimators=60, seed=0, **_):
        from sklearn.ensemble import RandomForestRegressor
        self.m = RandomForestRegressor(n_estimators=n_estimators, min_samples_leaf=3,
                                       oob_score=True, n_jobs=-1, random_state=seed)

    def fit(self, X, y):
        self.m.fit(X, y)
        self.noise = float(np.nanmean((y - self.m.oob_prediction_) ** 2))
        return self

    def predict(self, X):
        P = np.stack([t.predict(X) for t in self.m.estimators_])
        return P.mean(0), np.sqrt(P.var(0) + self.noise)


class TabPFNError(RuntimeError):
    """Raised for any TabPFN failure. There is deliberately NO fallback to another model."""


def tabpfn_version():
    from importlib import metadata
    try:
        return metadata.version("tabpfn")
    except metadata.PackageNotFoundError:
        return None


class _TabPFN:
    """Column regressor backed by the official `tabpfn.TabPFNRegressor`.
    centre = median (q50); spread = (q84 - q16) / 2  (= 1 sd for a Gaussian predictive distribution)."""
    QUANTILES = [0.16, 0.5, 0.84]

    def __init__(self, n_estimators=4, device="cpu", seed=0, **_):
        self.kw = dict(n_estimators=n_estimators, device=device, random_state=seed)

    def fit(self, X, y):
        try:
            from tabpfn import TabPFNRegressor
        except Exception as e:  # ImportError, or a broken torch install
            raise TabPFNError(f"cannot import tabpfn.TabPFNRegressor: {type(e).__name__}: {e}") from e
        try:
            self.m = TabPFNRegressor(**self.kw)
            self.m.fit(X, y)  # weights are downloaded/loaded here on first use
        except Exception as e:
            raise TabPFNError(f"TabPFNRegressor(**{self.kw}).fit failed: {type(e).__name__}: {e}") from e
        return self

    def predict(self, X):
        n = len(X)
        try:
            q = self.m.predict(X, output_type="quantiles", quantiles=self.QUANTILES)
        except Exception as e:
            raise TabPFNError(f"TabPFNRegressor.predict(output_type='quantiles') failed: "
                              f"{type(e).__name__}: {e}") from e
        if isinstance(q, (list, tuple)):
            q = np.column_stack(q)
        else:
            q = np.asarray(q)
            if q.shape == (3, n) and n != 3:
                q = q.T
            elif q.shape == (3, 3):
                raise TabPFNError("ambiguous (3,3) quantile output; cannot tell orientation")
        if q.shape != (n, 3) or not np.isfinite(q).all():
            raise TabPFNError(f"unexpected quantile output: shape {q.shape} (expected ({n}, 3)), "
                              f"finite={bool(np.isfinite(q).all())}")
        q = np.sort(q, axis=1)  # repair rare quantile crossings; does not change q50 ordering semantics
        return q[:, 1], np.maximum((q[:, 2] - q[:, 0]) / 2, 1e-6)


BACKENDS = {"tabpfn": _TabPFN, "forest": _Forest}


class CellModel:
    def __init__(self, backend="tabpfn", seed=0, max_ref=1500, **kw):
        self.cls, self.seed, self.max_ref, self.kw = BACKENDS[backend], seed, max_ref, kw

    def fit(self, X_ref):
        X_ref = np.asarray(X_ref, float)
        if len(X_ref) > self.max_ref:
            X_ref = X_ref[np.random.default_rng(self.seed).choice(len(X_ref), self.max_ref, replace=False)]
        self.mu, self.sd = X_ref.mean(0), X_ref.std(0) + 1e-9
        Z = (X_ref - self.mu) / self.sd
        d = Z.shape[1]
        self.models = [self.cls(seed=self.seed, **self.kw).fit(np.delete(Z, j, 1), Z[:, j]) for j in range(d)]
        return self

    def score(self, X):
        """Return dict(z, center, sigma): z in standardised units; center/sigma in original units."""
        Z = (np.asarray(X, float) - self.mu) / self.sd
        z, c, s = (np.zeros_like(Z) for _ in range(3))
        for j, m in enumerate(self.models):
            c[:, j], s[:, j] = m.predict(np.delete(Z, j, 1))
            z[:, j] = np.abs(Z[:, j] - c[:, j]) / np.maximum(s[:, j], SIGMA_FLOOR)
        return dict(z=z, center=c * self.sd + self.mu, sigma=s * self.sd)


def cross_fit(X, backend="tabpfn", n_splits=3, seed=0, **kw):
    """Unsupervised scoring of a single table: each fold is scored by a model fit on the others."""
    X = np.asarray(X, float)
    out = {k: np.zeros_like(X) for k in ("z", "center", "sigma")}
    for tr, te in KFold(n_splits, shuffle=True, random_state=seed).split(X):
        r = CellModel(backend, seed=seed, **kw).fit(X[tr]).score(X[te])
        for k in out:
            out[k][te] = r[k]
    return out


def row_scores(z, agg="top3"):
    if agg == "max":
        return z.max(1)
    if agg == "mean":
        return z.mean(1)
    k = min(3, z.shape[1])
    return np.sort(z, 1)[:, -k:].mean(1)


def table_score(z, agg="top3"):
    return float(row_scores(z, agg).mean())
