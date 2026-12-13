"""Side-by-side comparison of TabPFN results vs the Random Forest stand-in. Reads CSVs only; never mixes labels.
   python compare_results.py --tabpfn results_tabpfn --forest results"""
import argparse, json, os, sys, numpy as np, pandas as pd
from scipy.stats import spearmanr
from fmdiag.metrics import md_table

p = argparse.ArgumentParser()
p.add_argument("--tabpfn", default="results_tabpfn")
p.add_argument("--forest", default="results")
a = p.parse_args()
meta = json.load(open(f"{a.tabpfn}/meta.json")) if os.path.exists(f"{a.tabpfn}/meta.json") else {}
if meta.get("backend") != "tabpfn":
    sys.exit(f"{a.tabpfn}/meta.json does not say backend=tabpfn - refusing to label these as TabPFN results")

out = ["# TabPFN vs Random Forest stand-in\n",
       f"TabPFN {meta.get('tabpfn')} | torch {meta.get('torch')} | cuda={meta.get('cuda_available')} | "
       f"{meta.get('platform')}\n", f"TabPFN results: `{a.tabpfn}/`   Random Forest stand-in: `{a.forest}/`\n"]

# ---------- Experiment 1 ----------
T, F = (pd.read_csv(f"{d}/anomaly_results.csv") for d in (a.tabpfn, a.forest))
sk = lambda d: (sorted(d.dataset.unique()), sorted(d.kind.unique()), sorted(d.seed.unique()))
if sk(T) != sk(F):
    out.append(f"> WARNING: datasets/kinds/seeds differ between runs (TabPFN {sk(T)} vs forest {sk(F)}); "
               "comparison restricted to the intersection.\n")
    for col in ("dataset", "kind", "seed"):
        common = set(T[col]) & set(F[col]); T, F = T[T[col].isin(common)], F[F[col].isin(common)]
# baseline reproducibility: baselines do not depend on the backend, so they must agree between runs
base = [m for m in T.method.unique() if not m.startswith("FM[")]
key = ["dataset", "kind", "seed", "method"]
mrg = T[T.method.isin(base)].merge(F[F.method.isin(base)], on=key, suffixes=("_t", "_f"))
diff = (mrg.row_auroc_t - mrg.row_auroc_f).abs().max() if len(mrg) else np.nan
out.append(f"Baseline sanity check (should be ~0 if settings/seeds match): max |row AUROC diff| = {diff:.4f}\n")
fm_t, fm_f = "FM[tabpfn]", "FM[forest]"
T = T.copy(); F = F.copy()
both = pd.concat([T, F[F.method == fm_f]])
for metric in ("row_auroc", "row_ap", "cell_auroc"):
    pv = both.groupby(["dataset", "kind", "method"])[metric].mean().unstack()
    cols = [c for c in (fm_t, fm_f) if c in pv] + [c for c in pv if not c.startswith("FM[")]
    pv = pv[cols]; pv.index = [f"{d}/{k}" for d, k in pv.index]; pv.loc["**mean**"] = pv.mean()
    out += [f"\n## Experiment 1 - {metric} (mean over seeds)\n", md_table(pv)]
sd = T[T.method == fm_t].groupby(["dataset", "kind"]).row_auroc.agg(["mean", "std", "count"])
sd.index = [f"{d}/{k}" for d, k in sd.index]
out += ["\n## Experiment 1 - TabPFN row AUROC variability across seeds\n", md_table(sd)]
if os.path.exists(f"{a.tabpfn}/explanations.csv") and os.path.exists(f"{a.forest}/explanations.csv"):
    ex = pd.DataFrame({"tabpfn": pd.read_csv(f"{a.tabpfn}/explanations.csv").groupby("injected").correct.mean(),
                       "forest": pd.read_csv(f"{a.forest}/explanations.csv").groupby("injected").correct.mean()})
    ex.index.name = "injected"
    out += ["\n## Rule-based explanation accuracy (detected corrupted cells)\n", md_table(ex)]

# ---------- Experiment 2 ----------
def rho(x, y):
    return np.nan if np.ptp(x) == 0 else spearmanr(x, y)[0]

S = {"tabpfn": pd.read_csv(f"{a.tabpfn}/sources_results.csv"), "forest": pd.read_csv(f"{a.forest}/sources_results.csv")}
methods = ["FM", "IsolationForest", "LOF", "Mahalanobis", "RobustZ"]
for tgt, f in (("true corruption rate", lambda g: g.true_rate), ("downstream harm (-delta quality)", lambda g: -g.delta_quality)):
    tab = {}
    for lab, d in S.items():
        for m in methods:
            if lab == "forest" and m != "FM":
                continue
            name = f"FM[{lab}]" if m == "FM" else m
            tab[name] = {ds: np.nanmean([rho(g[m], f(g)) for _, g in dd.groupby("seed")]) for ds, dd in d.groupby("dataset")}
    tab = pd.DataFrame(tab); tab.index.name = "dataset"; tab.loc["**mean**"] = tab.mean()
    out += [f"\n## Experiment 2 - Spearman of source score vs {tgt}\n", md_table(tab)]
out.append("\nDelta quality is measured with the same Random Forest downstream model in both runs; "
           "only the *source score* differs between FM[tabpfn] and FM[forest].\n")
open(f"{a.tabpfn}/comparison.md", "w").write("\n".join(out) + "\n")
print("\n".join(out))
