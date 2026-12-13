"""Tests the ADAPTER LOGIC only, using a stub `tabpfn` module. These say nothing about TabPFN's accuracy."""
import sys, types, numpy as np, pytest
from fmdiag.models import _TabPFN, CellModel, TabPFNError


def install_stub(predict):
    mod = types.ModuleType("tabpfn")
    class TabPFNRegressor:
        def __init__(self, **kw): self.kw = kw
        def fit(self, X, y): self.n = len(X); return self
        def predict(self, X, output_type=None, quantiles=None): return predict(len(X), quantiles)
    mod.TabPFNRegressor = TabPFNRegressor
    sys.modules["tabpfn"] = mod


def teardown_function(_): sys.modules.pop("tabpfn", None)


def test_list_output_centre_and_spread():
    install_stub(lambda n, q: [np.full(n, -1.0), np.full(n, 2.0), np.full(n, 5.0)])
    c, s = _TabPFN().fit(np.zeros((5, 2)), np.zeros(5)).predict(np.zeros((4, 2)))
    assert np.allclose(c, 2.0) and np.allclose(s, 3.0)          # median, (q84-q16)/2


def test_transposed_array_is_handled():
    install_stub(lambda n, q: np.vstack([np.zeros(n), np.ones(n), 2 * np.ones(n)]))
    c, s = _TabPFN().fit(np.zeros((5, 2)), np.zeros(5)).predict(np.zeros((6, 2)))
    assert c.shape == (6,) and np.allclose(c, 1) and np.allclose(s, 1)


def test_crossed_quantiles_are_sorted():
    install_stub(lambda n, q: [np.full(n, 3.0), np.full(n, 2.0), np.full(n, 1.0)])
    c, s = _TabPFN().fit(np.zeros((5, 2)), np.zeros(5)).predict(np.zeros((4, 2)))
    assert np.allclose(c, 2.0) and np.all(s > 0)


def test_nan_output_raises():
    install_stub(lambda n, q: [np.full(n, np.nan)] * 3)
    with pytest.raises(TabPFNError):
        _TabPFN().fit(np.zeros((5, 2)), np.zeros(5)).predict(np.zeros((4, 2)))


def test_missing_tabpfn_raises_not_falls_back():
    sys.modules["tabpfn"] = None                                # makes `import tabpfn` fail
    with pytest.raises(TabPFNError, match="cannot import"):
        CellModel("tabpfn").fit(np.random.default_rng(0).normal(size=(30, 3)))


def test_cellmodel_end_to_end_shapes_with_stub():
    install_stub(lambda n, q: [np.full(n, -1.0), np.zeros(n), np.full(n, 1.0)])
    m = CellModel("tabpfn").fit(np.random.default_rng(0).normal(size=(40, 3)))
    r = m.score(np.random.default_rng(1).normal(size=(7, 3)))
    assert r["z"].shape == (7, 3) and np.isfinite(r["z"]).all()
