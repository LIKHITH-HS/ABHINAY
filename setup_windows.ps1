# One-time setup on Windows (PowerShell, run from the project folder):  .\setup_windows.ps1
$ErrorActionPreference = "Stop"
$py = if (Get-Command py -ErrorAction SilentlyContinue) { "py -3" } else { "python" }
Write-Host "Python found:"; Invoke-Expression "$py --version"
Invoke-Expression "$py -c `"import sys; assert (3,9) <= sys.version_info[:2] <= (3,13), 'use Python 3.9-3.13 (PyTorch wheels may be missing for newer versions)'`""
if (-not (Test-Path .venv)) { Invoke-Expression "$py -m venv .venv" }
& .\.venv\Scripts\python.exe -m pip install --upgrade pip
# On Windows the default PyPI torch wheel is CPU-only, which is what we want first.
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt
& .\.venv\Scripts\python.exe check_env.py
if ($LASTEXITCODE -ne 0) { Write-Error "check_env.py failed - see the exact error above"; exit 1 }
Write-Host "Setup OK. Activate with:  .\.venv\Scripts\Activate.ps1"
