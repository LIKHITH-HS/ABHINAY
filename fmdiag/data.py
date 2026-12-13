"""Dataset loading. Only bundled sklearn datasets are used so everything runs offline."""
import numpy as np, pandas as pd
from sklearn import datasets


def load_dataset(name: str, max_features: int | None = None):
    """Return (X: DataFrame of numeric features, y: ndarray, task: 'clf'|'reg')."""
    loaders = {
        "breast_cancer": (datasets.load_breast_cancer, "clf"),
        "wine": (datasets.load_wine, "clf"),
        "diabetes": (datasets.load_diabetes, "reg"),
    }
    if name not in loaders:
        raise ValueError(f"unknown dataset {name}; choose from {list(loaders)} "
                         "or add your own (see load_openml)")
    fn, task = loaders[name]
    b = fn(as_frame=True)
    X = b.data.astype(float).reset_index(drop=True)
    if max_features:
        X = X.iloc[:, :max_features]
    return X, np.asarray(b.target), task


def load_openml(name: str, target: str | None = None):
    """Optional: any numeric OpenML table (needs internet). Non-numeric columns are dropped."""
    from sklearn.datasets import fetch_openml
    b = fetch_openml(name, as_frame=True, parser="auto")
    X = b.data.select_dtypes("number").dropna().reset_index(drop=True)
    y = np.asarray(b.target.loc[X.index]) if b.target is not None else None
    return X, y, "clf"
