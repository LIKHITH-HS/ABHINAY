"""Preflight: verifies the TabPFN stack end to end and prints exact errors. Never falls back to another model.
Run:  python check_env.py            (exit code 0 = everything below passed)"""
import os, platform, sys, time, traceback
from pathlib import Path

ok = True


def step(name):
    print(f"\n[{name}]")


step("python")
print(sys.version.replace("\n", " "), "|", platform.platform())
if sys.version_info < (3, 9):
    print("FAIL: TabPFN needs Python >= 3.9"); sys.exit(1)

step("packages")
from importlib import metadata
for pkg in ("torch", "tabpfn", "numpy", "pandas", "scikit-learn", "scipy", "matplotlib"):
    try:
        print(f"{pkg:14s}", metadata.version(pkg))
    except metadata.PackageNotFoundError:
        print(f"{pkg:14s} NOT INSTALLED"); ok = False
if not ok:
    print("\nFAIL: install missing packages (see setup_windows.ps1)"); sys.exit(1)

step("torch / device")
try:
    import torch
    print("cuda available:", torch.cuda.is_available(), "| threads:", torch.get_num_threads())
except Exception:
    traceback.print_exc(); print("FAIL: torch import"); sys.exit(1)

step("weights cache (informational)")
print("TABPFN_MODEL_CACHE_DIR =", os.environ.get("TABPFN_MODEL_CACHE_DIR"))
print("HF_HOME =", os.environ.get("HF_HOME"), "| HF_TOKEN set:", bool(os.environ.get("HF_TOKEN")))
cands = [Path.home() / ".cache" / "tabpfn", Path.home() / ".cache" / "huggingface",
         Path(os.environ.get("LOCALAPPDATA", "~")).expanduser() / "tabpfn"]


def big_files():
    out = []
    for c in cands:
        if c.exists():
            out += [(p, p.stat().st_size) for p in c.rglob("*") if p.is_file() and p.stat().st_size > 5e6]
    return out


before = {str(p) for p, _ in big_files()}

step("real TabPFN fit + quantile predict on synthetic data (downloads weights on first run)")
import numpy as np
from fmdiag.models import CellModel, TabPFNError
rng = np.random.default_rng(0)
X = rng.normal(size=(120, 4)); X[:, 3] = X[:, 0] + 0.1 * rng.normal(size=120)
t = time.time()
try:
    m = CellModel("tabpfn", device="cpu", n_estimators=2).fit(X)
    A = X[:5].copy(); A[0, 3] += 5.0
    r = m.score(A)
except TabPFNError as e:
    print("FAIL (exact error):", e); traceback.print_exc(); sys.exit(1)
print(f"ok in {time.time()-t:.1f}s; z shape {r['z'].shape}")
z_bad, z_ok = r["z"][0, 3], np.median(r["z"][1:, 3])
print(f"planted-error cell z={z_bad:.2f}  vs  typical clean z={z_ok:.2f}")
if not np.isfinite(r["z"]).all() or z_bad <= z_ok:
    print("FAIL: scores are non-finite or do not flag the planted error"); sys.exit(1)

step("weights actually on disk")
new = [(p, s) for p, s in big_files() if str(p) not in before]
for p, s in (new or big_files())[:6]:
    print(f"{s/1e6:8.1f} MB  {p}")
if not big_files():
    print("note: no large file found in the usual cache dirs; the run above still succeeded, so weights "
          "were loaded from somewhere (set TABPFN_MODEL_CACHE_DIR to control the location)")
print("\nALL CHECKS PASSED")
