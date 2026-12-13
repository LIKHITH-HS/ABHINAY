"""Known-error injection. Every corruption is logged so cell/row ground truth is exact.

Kinds (all 'silent': nothing is marked NA):
  unit       value multiplied by 10^k, k in {-2,-1,1,2,3}   (wrong units)
  wrong_col  value replaced by another column's value in the same row (misaligned column)
  wrong_row  value replaced by the same column's value from another row (misaligned row)
  outlier    value shifted by 4-8 column standard deviations
"""
import numpy as np, pandas as pd

KINDS = ("unit", "wrong_col", "wrong_row", "outlier")


def corrupt(X: pd.DataFrame, row_rate: float, kinds=KINDS, rng=None, cells_per_row=1):
    rng = rng or np.random.default_rng(0)
    orig = X.to_numpy(float)
    A = orig.copy()
    n, d = A.shape
    sd = orig.std(0)
    kind_mat = np.full((n, d), "", dtype=object)
    n_bad = int(round(row_rate * n))
    rows = rng.choice(n, n_bad, replace=False) if n_bad > 0 else []
    for i in rows:
        for j in rng.choice(d, min(cells_per_row, d), replace=False):
            k = kinds[rng.integers(len(kinds))]
            v = orig[i, j]
            if k == "unit":
                new = v * rng.choice([10, 100, 1000, 0.1, 0.01])
            elif k == "wrong_col":
                new = orig[i, rng.choice([c for c in range(d) if c != j])]
            elif k == "wrong_row":
                new = orig[rng.choice([r for r in range(n) if r != i]), j]
            else:
                new = v + rng.choice([-1, 1]) * rng.uniform(4, 8) * sd[j]
            if new != v:
                A[i, j] = new
                kind_mat[i, j] = k
    Xc = pd.DataFrame(A, columns=X.columns, index=X.index)
    cell_mask = kind_mat != ""
    return Xc, cell_mask, cell_mask.any(1), kind_mat
