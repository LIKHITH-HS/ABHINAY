"""Experiment 1 - row/cell anomaly detection with injected silent errors (the P3 core task)."""
import argparse, os, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from fmdiag.data import load_dataset
from fmdiag.inject import corrupt, KINDS
from fmdiag.models import cross_fit, row_scores
from fmdiag.baselines import ROW_BASELINES, marginal_cell_z
from fmdiag.metrics import auroc_ap, md_table
from fmdiag.explain import explain_cell, truth_label, pred_label

p = argparse.ArgumentParser()
p.add_argument("--backend", default="tabpfn", choices=["tabpfn", "forest"])
p.add_argument("--datasets", nargs="+", default=["breast_cancer", "wine", "diabetes"])
p.add_argument("--kinds", nargs="+", default=list(KINDS) + ["mixed"])
p.add_argument("--seeds", type=int, default=3)
p.add_argument("--rate", type=float, default=0.10, help="fraction of rows corrupted")
p.add_argument("--max-features", type=int, default=None)
p.add_argument("--splits", type=int, default=3)
p.add_argument("--n-estimators", type=int, default=None, help="ensemble size of the backend")
p.add_argument("--device", default="cpu", help="cpu | cuda | auto (tabpfn only)")
p.add_argument("--out", default=None, help="default: results_tabpfn / results_forest")
a = p.parse_args()
from fmdiag.runmeta import resolve_out, write_meta
import time; T0 = time.time()
a.out = resolve_out(a.backend, a.out)
kw = {"n_estimators": a.n_estimators} if a.n_estimators else {}
if a.backend == "tabpfn":
    kw["device"] = a.device
FM = f"FM[{a.backend}]"
rows, expl = [], []
for ds in a.datasets:
    X, _, _ = load_dataset(ds, a.max_features)
    cols = list(X.columns)
    for kind in a.kinds:
        ks = KINDS if kind == "mixed" else (kind,)
        for seed in range(a.seeds):
            Xc, cm, rm, km = corrupt(X, a.rate, ks, np.random.default_rng(seed))
            A = Xc.to_numpy()
            res = cross_fit(A, a.backend, a.splits, seed, **kw)
            scores = {FM: row_scores(res["z"])}
            for name, f in ROW_BASELINES.items():
                scores[name] = f(A)
            cell = {FM: res["z"], "RobustZ(marginal)": marginal_cell_z(A)}
            for m, s in scores.items():
                ra, rp = auroc_ap(rm, s)
                ca, cp = auroc_ap(cm, cell[m]) if m in cell else (np.nan, np.nan)
                rows.append(dict(dataset=ds, kind=kind, seed=seed, method=m,
                                 row_auroc=ra, row_ap=rp, cell_auroc=ca, cell_ap=cp))
            if kind == "mixed":  # rule-based explanation accuracy on detected corrupted cells
                for i, j in zip(*np.where(cm & (res["z"] > 3))):
                    lbl, txt = explain_cell(A, i, j, res["center"], res["sigma"], cols)
                    expl.append(dict(dataset=ds, seed=seed, row=i, col=cols[j], injected=km[i, j],
                                     correct=pred_label(lbl) == truth_label(km[i, j]), text=txt))
        pd.DataFrame(rows).to_csv(f"{a.out}/anomaly_results.partial.csv", index=False)  # checkpoint
        print(f"done {ds}/{kind}  [{time.time()-T0:.0f}s elapsed]", flush=True)
df = pd.DataFrame(rows)
df.to_csv(f"{a.out}/anomaly_results.csv", index=False)
summ = df.groupby(["dataset", "kind", "method"])[["row_auroc", "row_ap", "cell_auroc", "cell_ap"]].mean().reset_index()
out = ["# Experiment 1 - anomaly detection (mean over seeds)\n",
       f"backend={a.backend}, rate={a.rate}, seeds={a.seeds}, splits={a.splits}\n"]
for metric in ("row_auroc", "row_ap", "cell_auroc"):
    pv = summ.pivot_table(index=["dataset", "kind"], columns="method", values=metric)
    pv.index = [f"{d}/{k}" for d, k in pv.index]
    pv.loc["**mean**"] = pv.mean()
    out += [f"\n## {metric}\n", md_table(pv)]
if expl:
    e = pd.DataFrame(expl)
    e.to_csv(f"{a.out}/explanations.csv", index=False)
    g = e.groupby("injected").correct.agg(["mean", "count"])
    g.index.name = "injected kind"
    out += ["\n## Rule-based explanation accuracy (detected corrupted cells, z>3)\n", md_table(g)]
open(f"{a.out}/anomaly_summary.md", "w").write("\n".join(out) + "\n")
pv = df.groupby(["kind", "method"]).row_auroc.mean().unstack()
pv.plot.bar(figsize=(9, 4)); plt.ylabel("row AUROC (mean over datasets/seeds)"); plt.ylim(0.3, 1)
plt.axhline(0.5, c="gray", ls=":"); plt.tight_layout(); plt.savefig(f"{a.out}/anomaly_auroc.png", dpi=130)
write_meta(a.out, "run_anomaly", a, a.backend)
print("\n".join(out))
