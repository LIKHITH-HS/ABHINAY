#!/usr/bin/env bash
# Linux/macOS equivalent of run_all.ps1 (same settings as the Random Forest results in results/).
set -e
python check_env.py
python quickstart_tabpfn.py
python run_anomaly.py --backend tabpfn --seeds 3 --max-features 10 --n-estimators 4 --out results_tabpfn
python run_sources.py --backend tabpfn --seeds 5 --max-features 10 --n-estimators 4 --out results_tabpfn
python compare_results.py --tabpfn results_tabpfn --forest results
