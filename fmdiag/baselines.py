"""Conventional detectors. Row scorers take a table and return one score per row (higher = worse)."""
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor


def _std(X, ref=None):
    ref = X if ref is None else ref
    med = np.median(ref, 0)
    mad = np.median(np.abs(ref - med), 0) * 1.4826
    mad = np.where(mad < 1e-9, ref.std(0) + 1e-9, mad)
    return (X - med) / mad


def marginal_cell_z(X, ref=None):
    """Robust per-column z-score: classic 'summary measure' detector, cell level."""
    return np.abs(_std(np.asarray(X, float), None if ref is None else np.asarray(ref, float)))


def row_marginal_z(X, ref=None):
    z = marginal_cell_z(X, ref)
    return np.sort(z, 1)[:, -3:].mean(1)


def row_mahalanobis(X, ref=None):
    X = np.asarray(X, float)
    R = X if ref is None else np.asarray(ref, float)
    mu = R.mean(0)
    P = np.linalg.pinv(np.cov(R, rowvar=False))
    D = X - mu
    return np.sqrt(np.einsum("ij,jk,ik->i", D, P, D))


def row_iforest(X, ref=None, seed=0):
    X = np.asarray(X, float)
    m = IsolationForest(n_estimators=200, random_state=seed).fit(X if ref is None else ref)
    return -m.score_samples(X)


def row_lof(X, ref=None, k=20):
    X = np.asarray(X, float)
    if ref is None:
        s = _std(X)
        return -LocalOutlierFactor(n_neighbors=k).fit(s).negative_outlier_factor_
    m = LocalOutlierFactor(n_neighbors=k, novelty=True).fit(_std(np.asarray(ref, float)))
    return -m.score_samples(_std(X, np.asarray(ref, float)))


ROW_BASELINES = {"IsolationForest": row_iforest, "LOF": row_lof,
                 "Mahalanobis": row_mahalanobis, "RobustZ(marginal)": row_marginal_z}
