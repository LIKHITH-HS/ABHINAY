"""Experiment 2 - source valuation: can a model-based score predict which candidate data sources
help or hurt a downstream analysis? (the controlled experiment described in the supervisor's email)"""
import argparse, os, warnings, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import log_loss, r2_score
from fmdiag.data import load_dataset
from fmdiag.inject import corrupt, KINDS
from fmdiag.models import CellModel, table_score
from fmdiag.baselines import row_iforest, row_mahalanobis, row_marginal_z, row_lof
from fmdiag.metrics import md_table

p = argparse.ArgumentParser()
p.add_argument("--backend", default="tabpfn", choices=["tabpfn", "forest"])
p.add_argument("--datasets", nargs="+", default=["breast_cancer", "wine", "diabetes"])
p.add_argument("--seeds", type=int, default=5)
p.add_argument("--n-sources", type=int, default=6)
p.add_argument("--max-features", type=int, default=None)
p.add_argument("--n-estimators", type=int, default=None)
p.add_argument("--device", default="cpu", help="cpu | cuda | auto (tabpfn only)")
p.add_argument("--out", default=None, help="default: results_tabpfn / results_forest")
a = p.parse_args()
from fmdiag.runmeta import resolve_out, write_meta
import time; T0 = time.time()
a.out = resolve_out(a.backend, a.out)
warnings.filterwarnings('ignore')
kw = {"n_estimators": a.n_estimators} if a.n_estimators else {}
if a.backend == "tabpfn":
    kw["device"] = a.device
RATES = [0, 0, 0.1, 0.25, 0.5, 0.8]


def quality(task, Xtr, ytr, Xte, yte, seed):
    if task == "clf":
        m = RandomForestClassifier(200, random_state=seed, n_jobs=-1).fit(Xtr, ytr)
        P = np.clip(m.predict_proba(Xte), 1e-3, 1); P = P / P.sum(1, keepdims=True)
        return -log_loss(yte, P, labels=m.classes_)
    return r2_score(yte, RandomForestRegressor(200, random_state=seed, n_jobs=-1).fit(Xtr, ytr).predict(Xte))


rec = []
for ds in a.datasets:
    X, y, task = load_dataset(ds, a.max_features)
    for seed in range(a.seeds):
        rng = np.random.default_rng(seed)
        idx = rng.permutation(len(X))
        nt = len(X) // 4
        tr, te, pool = idx[:nt], idx[nt:2 * nt], np.array_split(idx[2 * nt:], a.n_sources)
        Xtr, ytr, Xte, yte = X.iloc[tr].to_numpy(), y[tr], X.iloc[te].to_numpy(), y[te]
        model = CellModel(a.backend, seed=seed, **kw).fit(Xtr)
        base_q = quality(task, Xtr, ytr, Xte, yte, seed)
        rates = rng.permutation(RATES[:a.n_sources] + [0.3] * max(0, a.n_sources - len(RATES)))
        for s, (ids, rate) in enumerate(zip(pool, rates)):
            Xs, _, _, _ = corrupt(X.iloc[ids], rate, KINDS, rng)
            S = Xs.to_numpy()
            q = quality(task, np.vstack([Xtr, S]), np.r_[ytr, y[ids]], Xte, yte, seed)
            rec.append(dict(dataset=ds, seed=seed, source=s, true_rate=rate, n_rows=len(ids),
                            FM=table_score(model.score(S)["z"]),
                            IsolationForest=row_iforest(S, Xtr).mean(), LOF=row_lof(S, Xtr).mean(),
                            Mahalanobis=row_mahalanobis(S, Xtr).mean(),
                            RobustZ=row_marginal_z(S, Xtr).mean(),
                            missing_count=float(np.isnan(S).sum()), delta_quality=q - base_q))
    pd.DataFrame(rec).to_csv(f"{a.out}/sources_results.partial.csv", index=False)  # checkpoint
    print(f"done {ds}  [{time.time()-T0:.0f}s elapsed]", flush=True)
df = pd.DataFrame(rec)
df.to_csv(f"{a.out}/sources_results.csv", index=False)
methods = ["FM", "IsolationForest", "LOF", "Mahalanobis", "RobustZ", "missing_count"]


def rho(x, y):
    return np.nan if np.ptp(x) == 0 else spearmanr(x, y)[0]


out = [f"# Experiment 2 - source valuation (backend={a.backend})\n",
       "Spearman correlation of a source's score with (a) its true corruption rate and (b) the harm it does "
       "downstream (-delta quality). Mean over dataset x seed groups (each group = one set of sources).\n"]
for tgt, f in (("corruption rate", lambda g: g.true_rate), ("downstream harm", lambda g: -g.delta_quality)):
    tab = pd.DataFrame({m: {ds: np.nanmean([rho(g[m], f(g)) for _, g in d.groupby("seed")])
                            for ds, d in df.groupby("dataset")} for m in methods})
    tab.index.name = "dataset"
    tab.loc["**mean**"] = tab.mean()
    out += [f"\n## vs {tgt}\n", md_table(tab)]
open(f"{a.out}/sources_summary.md", "w").write("\n".join(out) + "\n")
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
for ds, d in df.groupby("dataset"):
    ax[0].scatter(d.true_rate, d.FM, label=ds, alpha=.7)
    ax[1].scatter(d.FM, d.delta_quality, label=ds, alpha=.7)
ax[0].set(xlabel="true corruption rate of source", ylabel="FM source score")
ax[1].set(xlabel="FM source score", ylabel="downstream change in quality vs trusted-only")
ax[0].legend(); plt.tight_layout(); plt.savefig(f"{a.out}/sources_scatter.png", dpi=130)
write_meta(a.out, "run_sources", a, a.backend)
print("\n".join(out))
