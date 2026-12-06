# Live-Captions-Free quick start (Windows): first run sets everything up, then it launches.
#
#   .\start.bat                  set up if needed, start the captioning service + caption bar
#   .\start.bat -Cpu | -Gpu      force CPU or GPU (default: GPU if the CUDA build is installed, else CPU)
#   .\start.bat -SetupOnly       only install + download models
#   .\start.bat -NoOverlay       service only (use the browser extension / lcf-ctl)
#   .\start.bat -SkipChecks      skip the system checks (lcf-doctor) during setup
#   .\start.bat -DaemonArgs "--mic"   extra arguments for lcf-daemon
#
# Environment: LCF_VENV (default .venv), LCF_PYTHON (interpreter to use).
param(
    [switch]$Cpu,
    [switch]$Gpu,
    [switch]$SetupOnly,
    [switch]$NoOverlay,
    [switch]$SkipChecks,
    [string]$DaemonArgs = ""
)
$ErrorActionPreference = "Continue"   # native tools report through $LASTEXITCODE
Set-Location $PSScriptRoot

function Say($m) { Write-Host "==> $m" -ForegroundColor Cyan }
function Die($m) { Write-Host "error: $m" -ForegroundColor Red; exit 1 }

# 1. Python 3.11 - 3.14 environment ------------------------------------------------------------
$Venv = if ($env:LCF_VENV) { $env:LCF_VENV } else { ".venv" }
$Py = Join-Path $Venv "Scripts\python.exe"
$Bin = Join-Path $Venv "Scripts"
$check = "import sys; sys.exit(not ((3,11) <= sys.version_info[:2] <= (3,14) and sys.maxsize > 2**32))"
if (-not (Test-Path $Py)) {
    $base = $null
    $cands = @()
    if ($env:LCF_PYTHON) { $cands += , @($env:LCF_PYTHON) }
    $cands += , @("py", "-3.12"); $cands += , @("py", "-3.13"); $cands += , @("py", "-3.14"); $cands += , @("py", "-3.11"); $cands += , @("python"); $cands += , @("python3")
    foreach ($c in $cands) {
        try {
            $exe = $c[0]; $rest = @($c | Select-Object -Skip 1)
            & $exe @rest -c $check 2>$null
            if ($LASTEXITCODE -eq 0) { $base = $c; break }
        } catch { }
    }
    if ($base -and -not $SkipChecks) {        # first run: check the system before installing anything
        $exe = $base[0]; $rest = @($base | Select-Object -Skip 1)
        $pf = @("-m", "lcf.doctor", "--stage", "preflight")
        if ($Gpu) { $pf += "--gpu" }
        & $exe @rest @pf
        if ($LASTEXITCODE -ne 0) { Die "the system check failed (see above). Fix the FAIL items, or run with -SkipChecks." }
    }
    if ($base) {
        $exe = $base[0]; $rest = @($base | Select-Object -Skip 1)
        Say "creating $Venv with $(& $exe @rest --version)"
        & $exe @rest -m venv $Venv
    } elseif (Get-Command uv -ErrorAction SilentlyContinue) {
        Say "creating $Venv with uv (Python 3.12)"
        uv venv --python 3.12 $Venv
        uv pip install --python $Py -q pip
    } else {
        Die "Python 3.11 to 3.14 (64-bit) is needed: https://www.python.org/downloads/ (tick 'Add python.exe to PATH'), or: winget install Python.Python.3.12"
    }
    if ($LASTEXITCODE -ne 0) { Die "could not create $Venv" }
}

# 2. Install / update the package when pyproject.toml changed ----------------------------------
$Stamp = Join-Path $Venv ".lcf-installed"
$Want = (Get-FileHash pyproject.toml -Algorithm SHA256).Hash
if (-not (Test-Path $Stamp) -or (Get-Content $Stamp -Raw).Trim() -ne $Want) {
    Say "installing Live-Captions-Free with the caption bar (first run takes a few minutes)"
    & $Py -m pip install -q --upgrade pip
    $env:PYTHONWARNINGS = "ignore"        # setuptools' notices about editable installs
    & $Py -m pip install -q -e ".[overlay]"
    Remove-Item Env:PYTHONWARNINGS
    if ($LASTEXITCODE -ne 0) { Die "install failed (see above)" }
    Set-Content -Path $Stamp -Value $Want
}

# 3. CPU or GPU ---------------------------------------------------------------------------------
$Mode = if ($Cpu) { "cpu" } elseif ($Gpu) { "gpu" } else { "auto" }
if ($Mode -eq "auto") {
    & $Py -c "import importlib.metadata as m, sys; sys.exit('cuda' not in m.version('sherpa-onnx'))" 2>$null
    $Mode = if ($LASTEXITCODE -eq 0) { "gpu" } else { "cpu" }
}
Say "running on the $Mode"

# 4. Models (downloads once, ~1.1 GB on CPU / ~2 GB with GPU; skipped when present) -------------
if ($Mode -eq "cpu") {
    & "$Bin\lcf-models.exe" fetch --cpu-only
} else {
    # the GPU speech model is converted to fp16 once, which needs onnx
    & $Py -c "import onnx, onnxconverter_common" 2>$null
    if ($LASTEXITCODE -ne 0) { & $Py -m pip install -q "onnx>=1.16" "onnxconverter-common>=1.14" }
    & "$Bin\lcf-models.exe" fetch
}
if ($LASTEXITCODE -ne 0) { Die "model download failed (check your internet connection and re-run)" }
$Checked = Join-Path $Venv ".lcf-checked"
if (-not $SkipChecks -and ($SetupOnly -or -not (Test-Path $Checked))) {
    Say "checking the system"
    & "$Bin\lcf-doctor.exe" --no-network
    if ($LASTEXITCODE -ne 0) { Die "the system check failed (see above). Fix the FAIL items, or run with -SkipChecks." }
    New-Item -ItemType File -Force $Checked | Out-Null
}
if ($SetupOnly) { Say "setup done. Run .\start.bat to launch."; exit 0 }

# 5. Launch: service in its own window (unless one is running), caption bar in front -------------
$running = & $Py -c "from lcf.server import discover; p = discover.read(); print(p or '')"
$daemon = $null
if ($running) {
    Say "captioning service already running on port $running"
} else {
    New-Item -ItemType Directory -Force logs | Out-Null
    $dargs = @()
    if ($Mode -eq "cpu") { $dargs += "--cpu" }
    if ($DaemonArgs) { $dargs += $DaemonArgs.Split(" ", [StringSplitOptions]::RemoveEmptyEntries) }
    Say "starting the captioning service (log: logs\daemon.log)"
    $sp = @{ FilePath = "$Bin\lcf-daemon.exe"; PassThru = $true; WindowStyle = "Hidden";
             RedirectStandardOutput = "logs\daemon.log"; RedirectStandardError = "logs\daemon.err.log" }
    if ($dargs.Count -gt 0) { $sp.ArgumentList = $dargs }
    $daemon = Start-Process @sp
}

try {
    if (-not $NoOverlay) {
        Say "opening the caption bar - click 'Choose what to caption'. Close the bar (or Ctrl+C) to stop."
        Say "shortcuts: Ctrl+Alt+C show/hide, Ctrl+Alt+P pause, Ctrl+Alt+U unlock to move, Ctrl+Alt+T transcript"
        & "$Bin\lcf-overlay.exe"
    } elseif ($daemon) {
        Say "service running. Ctrl+C to stop."
        $daemon.WaitForExit()
    }
} finally {
    if ($daemon -and -not $daemon.HasExited) {
        Say "stopping the captioning service"
        # /T: also the capture helpers and diarizer worker it started
        taskkill /PID $daemon.Id /T /F 2>$null | Out-Null
    }
}
