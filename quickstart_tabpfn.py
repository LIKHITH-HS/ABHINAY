"""Pre-meeting warm-up: TabPFN on a small dataset + its cell-level 'surprise' for one planted error."""
import numpy as np
from fmdiag.data import load_dataset
from fmdiag.models import CellModel
X, y, _ = load_dataset("wine", max_features=8)
A = X.to_numpy().copy()
A[5, 2] *= 100                       # plant a units error: cell (5, col 2)
m = CellModel("tabpfn", device="cpu").fit(np.delete(A, 5, 0))
r = m.score(A[[5]])
j = r["z"][0].argmax()
print(f"most surprising cell in row 5: {X.columns[j]} (z={r['z'][0, j]:.1f}), "
      f"value={A[5, j]:.3g}, TabPFN expected {r['center'][0, j]:.3g} +/- {r['sigma'][0, j]:.3g}")
