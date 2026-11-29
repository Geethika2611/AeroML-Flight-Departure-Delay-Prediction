# One-command reproduction for Windows.
#
#   powershell -ExecutionPolicy Bypass -File reproduce.ps1              # full run (many hours)
#   powershell -ExecutionPolicy Bypass -File reproduce.ps1 -CheckOnly   # setup + quick checks only (~10 min)
#
# What it does: creates .venv and installs requirements.txt, keeps the computer awake while this
# window is open (no system settings are changed), deletes all committed results and recomputes
# everything (download -> ... -> final test -> report -> notebooks), and compares the recomputed results
# with the original ones. Everything is logged to run_log.txt.
param([switch]$CheckOnly)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

# ---- 1. find Python (3.12 or newer)
$python = $null
if (Get-Command py -ErrorAction SilentlyContinue) {
    foreach ($v in "3.13", "3.12") { & py "-$v" -c "1" 2>$null; if ($LASTEXITCODE -eq 0) { $python = @("py", "-$v"); break } }
}
if (-not $python -and (Get-Command python -ErrorAction SilentlyContinue)) { $python = @("python") }
if (-not $python) { throw "Python not found. Install Python 3.13 from python.org (tick 'Add python.exe to PATH')." }
$ver = & $python[0] $python[1..9] -c "import sys; print('%d.%d' % sys.version_info[:2])"
if ([version]$ver -lt [version]"3.12") { throw "Python $ver found; 3.12 or newer is required (3.13 recommended)." }
Write-Host "Using Python $ver" -ForegroundColor Cyan

# ---- 2. virtual environment + packages
if (-not (Test-Path .venv\Scripts\python.exe)) {
    Write-Host "Creating virtual environment .venv ..." -ForegroundColor Cyan
    & $python[0] $python[1..9] -m venv .venv
}
$py = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
Write-Host "Installing packages (first time: ~5-10 min) ..." -ForegroundColor Cyan
cmd /c "`"$py`" -m pip install --upgrade pip --quiet 2>&1"
cmd /c "`"$py`" -m pip install -r requirements.txt --quiet 2>&1"
if ($LASTEXITCODE -ne 0) { throw "Package installation failed (see messages above)." }
cmd /c "`"$py`" -c `"import pandas, sklearn, xgboost, lightgbm, catboost, shap; print('all packages OK')`""
if ($LASTEXITCODE -ne 0) { throw "Packages installed but cannot be imported." }

# ---- 3. quick checks
Write-Host "`nQuick checks:" -ForegroundColor Cyan
cmd /c "`"$py`" -m scripts.run_final_test 2>&1"           # expected: refuses (test period already used once)
cmd /c "`"$py`" -m scripts.clean_outputs --dry-run 2>&1" | Select-Object -Last 1
if ($CheckOnly) { Write-Host "`nSetup OK. Run without -CheckOnly for the full reproduction." -ForegroundColor Green; exit 0 }

# ---- 4. keep the computer awake while this process runs (released automatically when it ends)
Add-Type -Namespace Repro -Name Power -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint f);'
[Repro.Power]::SetThreadExecutionState([uint32]"0x80000001") | Out-Null   # ES_CONTINUOUS | ES_SYSTEM_REQUIRED

# ---- 5. the full fresh reproduction
$start = Get-Date
Write-Host "`nStarting full reproduction at $start. This takes many hours; keep this window open and the laptop plugged in." -ForegroundColor Cyan
cmd /c "`"$py`" -m scripts.run_pipeline --fresh 2>&1" | Tee-Object -FilePath run_log.txt
$code = $LASTEXITCODE
[Repro.Power]::SetThreadExecutionState([uint32]"0x80000000") | Out-Null
$hours = [math]::Round(((Get-Date) - $start).TotalHours, 1)

if (Test-Path outputs\tables\reproduction_check.csv) {
    Write-Host "`nFinished after $hours h. Comparison saved to outputs\tables\reproduction_check.csv; full log in run_log.txt." -ForegroundColor Green
} else {
    Write-Host "`nStopped after $hours h before the comparison (exit code $code). See the end of run_log.txt;" -ForegroundColor Red
    Write-Host "resume with:  .venv\Scripts\python.exe -m scripts.run_pipeline --from <stage>   (see INSTRUCTIONS.md, step 6)" -ForegroundColor Red
}
