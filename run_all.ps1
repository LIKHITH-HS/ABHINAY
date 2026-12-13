# Full TabPFN study on Windows (CPU by default). Usage:
#   .\run_all.ps1            full run: same settings as the Random Forest results (10 features, 3/5 seeds)
#   .\run_all.ps1 -Quick     smoke run: wine only, 1 seed, 8 features (minutes) -> results_tabpfn_quick
param([switch]$Quick, [string]$Device = "cpu")
$ErrorActionPreference = "Stop"
$python = ".\.venv\Scripts\python.exe"
& $python check_env.py;            if ($LASTEXITCODE -ne 0) { throw "check_env.py failed" }
& $python quickstart_tabpfn.py;    if ($LASTEXITCODE -ne 0) { throw "quickstart_tabpfn.py failed" }
if ($Quick) {
  $out = "results_tabpfn_quick"
  & $python run_anomaly.py --backend tabpfn --device $Device --datasets wine --seeds 1 --max-features 8 --out $out
  if ($LASTEXITCODE -ne 0) { throw "run_anomaly.py failed" }
  & $python run_sources.py --backend tabpfn --device $Device --datasets wine --seeds 1 --max-features 8 --out $out
  if ($LASTEXITCODE -ne 0) { throw "run_sources.py failed" }
} else {
  $out = "results_tabpfn"
  & $python run_anomaly.py --backend tabpfn --device $Device --seeds 3 --max-features 10 --n-estimators 4 --out $out
  if ($LASTEXITCODE -ne 0) { throw "run_anomaly.py failed" }
  & $python run_sources.py --backend tabpfn --device $Device --seeds 5 --max-features 10 --n-estimators 4 --out $out
  if ($LASTEXITCODE -ne 0) { throw "run_sources.py failed" }
  & $python compare_results.py --tabpfn $out --forest results
}
Write-Host "Done. Results in $out"
