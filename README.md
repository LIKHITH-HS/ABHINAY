# P3 - Foundation Models as Data Diagnosticians

Can the *predictive uncertainty* of a pre-trained tabular foundation model (TabPFN) flag subtle, silent
flaws in a table - wrong units, values in the wrong row/column, outliers - and can the same signal tell us
which candidate data **sources** will help or hurt an analysis? This repo implements the P3 task plus the
controlled "source valuation" experiment from the supervisor's description.

> **Status.** `results/` holds **Random Forest stand-in** results (`--backend forest`), *not* TabPFN results.
> Genuine TabPFN results are written to `results_tabpfn/` by the Windows commands below. **Until you have run
> them, this repo contains no TabPFN experimental results.** The TabPFN adapter has been unit-tested against a
> stub only (`tests/`); it has not yet been executed against the real library, which is what `check_env.py` verifies.

## Method

**Cell model.** For every column *j*, learn p(x_j | x_-j) from a reference table (a "column-as-target"
chain of conditionals, the standard way to get unsupervised density-like scores from a supervised model).
TabPFN is used in-context (no training): its predictive quantiles give a centre (median) and spread
sigma = (q84 - q16)/2.

**Scores** (columns standardised first; `fmdiag/models.py`):

| level | definition |
|---|---|
| cell  | z_ij = abs(x_ij - centre_ij) / max(sigma_ij, 0.1) - how surprising a value is *given the rest of its row* |
| row   | mean of the 3 largest cell z in the row |
| column| mean_i z_ij |
| table | mean of row scores |

The sigma floor stops near-deterministic columns from producing huge z on tiny noise.

**Two modes.**
1. *Self-scoring* (`cross_fit`): K-fold; each fold is scored by a model fit on the other folds - no clean
   reference needed. Note the reference folds are themselves contaminated, which is part of what is tested.
2. *Reference scoring* (`CellModel.fit(trusted).score(source)`): used for source valuation.

**Why conditional?** Marginal detectors (z-score, Isolation Forest) cannot see a value that is plausible for
its column but wrong for its row (`wrong_row`). A conditional model can.

**Error injection** (`fmdiag/inject.py`, all silent, exact ground truth logged):
`unit` (x10^k), `wrong_col` (another column's value in the row), `wrong_row` (same column, another row),
`outlier` (+/-4-8 sd), or `mixed`.

**Baselines**: Isolation Forest, LOF, Mahalanobis, robust marginal z-score (`fmdiag/baselines.py`), plus a
missing-value count (trivially 0 here, which is the point: none of these tables has NAs).

**Explanations** (`fmdiag/explain.py`): rule-based text for each flagged cell (factor 10^k -> units error;
equals another column in the row -> column mix-up; otherwise "inconsistent with row"). `llm_prompt()` builds
the prompt for the optional LLM comparison (e.g. Tabula-8B) - not run here.

## Experiments

* **`run_anomaly.py`** - 3 datasets (breast_cancer, wine, diabetes; bundled with scikit-learn), 10% of rows
  get one corrupted cell. Metrics: row- and cell-level AUROC / average precision, averaged over seeds.
  Also: accuracy of the rule-based explanation on detected corrupted cells.
* **`run_sources.py`** - split a clean table into trusted (25%), a clean test set (25%) and 6 "sources" with
  corruption rates drawn from {0, 0, .1, .25, .5, .8}. Score each source against the trusted data, then
  measure the real downstream effect (random forest trained on trusted + source, evaluated on clean test:
  -log-loss for classification, R^2 for regression). Reported: Spearman correlation of each score with the
  true corruption rate and with the downstream harm.

## Layout

```
fmdiag/{data,inject,models,baselines,explain,metrics}.py   library
run_anomaly.py  run_sources.py  compare_results.py  check_env.py  quickstart_tabpfn.py
setup_windows.ps1  run_all.ps1  run_all.sh   tests/ (adapter unit tests, stub-based)
results/   forest-backend outputs (csv, markdown summaries, plots)
```

## Windows setup (PowerShell, from the project folder; CPU first)

```powershell
.\setup_windows.ps1                     # venv in .venv, installs requirements, runs check_env.py
.\.venv\Scripts\Activate.ps1
python check_env.py                     # re-run any time; prints the exact error if TabPFN fails
```

If PowerShell blocks scripts: `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`.
Python 3.9-3.13 is required (`setup_windows.ps1` checks). On Windows the default PyPI PyTorch wheel is CPU-only,
which is what we want first. For an NVIDIA GPU later, install the CUDA build of torch from pytorch.org, then pass
`--device cuda` (or `-Device cuda` to `run_all.ps1`).

`check_env.py` fits a real `TabPFNRegressor` on synthetic data, triggers the weight download on first use, and
verifies that a planted error gets a higher z than clean cells. It exits non-zero on any failure. **There is no
fallback to another model anywhere: a TabPFN failure raises `TabPFNError` with the original exception text.**

## Run the experiments

```powershell
.\run_all.ps1 -Quick     # wine only, 1 seed, 8 features -> results_tabpfn_quick/   (do this first, time it)
.\run_all.ps1            # full study -> results_tabpfn/ and results_tabpfn/comparison.md
```

The full run uses exactly the settings of the Random Forest results (`--max-features 10`, 3 anomaly seeds,
5 source seeds, 3 CV folds, 10% corrupted rows) so the two are comparable; the only intended difference is the
backend (TabPFN `n_estimators=4`). Equivalent manual commands:

```powershell
python quickstart_tabpfn.py
python run_anomaly.py --backend tabpfn --device cpu --seeds 3 --max-features 10 --n-estimators 4 --out results_tabpfn
python run_sources.py --backend tabpfn --device cpu --seeds 5 --max-features 10 --n-estimators 4 --out results_tabpfn
python compare_results.py --tabpfn results_tabpfn --forest results
```

**Runtime.** Not measured yet. Cost is roughly (#columns x #CV folds) TabPFN fits/predicts per corrupted table;
extrapolate from the `-Quick` timing printed in `[...s elapsed]`. Scripts write `*.partial.csv` checkpoints after each
dataset/kind so a crash does not lose everything. Use `--datasets wine` etc. to run pieces into separate `--out` folders.

**Safety.** `results/` is never written by a TabPFN run (the scripts refuse). Each output folder gets a `meta.json`
(backend, TabPFN/torch versions, CUDA flag, Python, platform, arguments); `compare_results.py` refuses to treat a
folder as TabPFN unless `meta.json` says so, and prints a baseline sanity check: the non-FM baselines should be
identical between the two runs if settings match.

**Model weights.** TabPFN downloads weights on first `fit` (needs internet) and caches them locally;
`check_env.py` prints the cache-related environment variables and lists large files it finds in the usual
locations. Depending on the TabPFN version, the download may need a Hugging Face login/licence acceptance
(`HF_TOKEN`) - if so the exact error appears in `check_env.py`. See the docs of your installed version for
`TABPFN_MODEL_CACHE_DIR`. The versions actually used are recorded in `results_tabpfn/meta.json`.

**Code changes vs the first version** (methodology unchanged): `_TabPFN` now raises `TabPFNError` on import/fit/
predict failure, validates the quantile output (shape, finiteness), sorts crossed quantiles, defaults to CPU;
runners gained `--device`, default output folders per backend, output guards, `meta.json` and checkpoints.
`run_all.sh` previously omitted `--max-features 10`; fixed.

## Results

* Random Forest stand-in: see section below and `results/`.
* **TabPFN: pending** - will be in `results_tabpfn/anomaly_summary.md`, `sources_summary.md`, `comparison.md`
  after you run the commands above. Nothing in this README describes TabPFN performance.

## What the Random Forest stand-in results show (hypotheses to test with TabPFN, not findings)

* Conditional scoring beats marginal detectors on `wrong_row` (e.g. breast_cancer row AUROC 0.77 vs 0.48 for
  marginal z) and `wrong_col` on diabetes - the cases summary statistics cannot see.
* It is *worse* than marginal z / LOF on pure `unit` errors on some datasets: an extreme value is easy for
  a marginal test, and a noisy conditional model dilutes the signal. A better predictor (TabPFN) may close this.
* Source scores track corruption rate well (mean Spearman ~0.9) but predict *downstream harm* poorly
  (mean ~0.17; near zero on breast_cancer, where a random forest barely cares about the corruption).
  "Dirty" and "harmful to my analysis" are different things - the central question for the project.
* Rule-based explanation labels were right for ~94% of `wrong_col` and `outlier` cells but only ~69% of `unit` cells (51 detected; the x0.1/x0.01 cases are the likely misses - not yet analysed). See `results/explanations.csv`.

## Limitations

* Numeric columns only; categorical/text columns (where an LLM's world knowledge should help) are not handled.
* Small bundled datasets; diabetes is pre-centred, so "unit" errors are less physically meaningful there.
* Mean row-z is not a calibrated likelihood; a proper version would use TabPFN's full predictive density
  (`output_type="full"`) and the negative log-likelihood.
* One corrupted cell per row, rows chosen uniformly; real errors are correlated (whole source, whole column).
* Only 3-5 seeds; no confidence intervals yet.

## Suggested next steps for the meeting

1. Review `results_tabpfn/comparison.md` once the TabPFN run has finished.
2. Replace z by NLL from the full predictive distribution; add column-level and table-level evaluation.
3. Add the LLM/Tabula-8B arm (`llm_prompt`) and an explanation-quality protocol.
4. Test on the real-error models in Jung et al. and on imperfect-data setups from Papastergios & Gounaris.
5. Check source scores against Data Distribution Valuation (Xu et al. 2024).
