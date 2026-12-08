param(
    [switch]$DryRun,
    [switch]$SkipExisting,
    [string]$PythonExe = "D:\software\scoop\apps\miniconda3\current\envs\aigc_seg\python.exe",
    [string]$ProjectRoot = "D:\projects\AIGC_Detection_Project"
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

# Win32 API: keep the system awake while the overnight sequence runs.
Add-Type -TypeDefinition @"
using System;
using System.Runtime.InteropServices;
public static class PowerGuard {
    [DllImport("kernel32.dll", SetLastError = true)]
    public static extern uint SetThreadExecutionState(uint esFlags);
}
"@
$ES_CONTINUOUS      = [uint32]2147483648
$ES_SYSTEM_REQUIRED = [uint32]1

$jobs = @(
    @{ Name = "convnext_base_fold1"; Args = @("train.py", "--arch", "convnext_base", "--fold", "1", "--epochs", "15", "--img_size", "768", "--batch_size", "4", "--grad_accum", "4", "--precision", "bf16", "--grad_checkpointing", "auto", "--split_csv", "splits/folds.csv") },
    @{ Name = "segformer_b4_fold0";  Args = @("train.py", "--arch", "segformer_b4",  "--fold", "0", "--epochs", "15", "--img_size", "768", "--batch_size", "4", "--grad_accum", "4", "--precision", "bf16", "--grad_checkpointing", "auto", "--split_csv", "splits/folds.csv") },
    @{ Name = "segformer_b4_fold1";  Args = @("train.py", "--arch", "segformer_b4",  "--fold", "1", "--epochs", "15", "--img_size", "768", "--batch_size", "4", "--grad_accum", "4", "--precision", "bf16", "--grad_checkpointing", "auto", "--split_csv", "splits/folds.csv") }
)

Set-Location $ProjectRoot
$env:PYTHONUNBUFFERED = "1"

# Guardrail: never start a second training process while one is already running.
$existing = Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
    Where-Object { $_.CommandLine -match "train\.py" }
if ($existing -and -not $DryRun) {
    $pids = ($existing | ForEach-Object { $_.ProcessId }) -join ", "
    Write-Error "Active train.py process detected (PID: $pids). Aborting to avoid GPU contention."
    exit 1
}

try {
    [void][PowerGuard]::SetThreadExecutionState($ES_CONTINUOUS -bor $ES_SYSTEM_REQUIRED)
    Write-Host "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] Sleep guard enabled."

    if ($DryRun) {
        Write-Host "[DRY-RUN] Python: $PythonExe"
        Write-Host "[DRY-RUN] ProjectRoot: $ProjectRoot"
        foreach ($job in $jobs) {
            Write-Host "[DRY-RUN] $($job.Name): $PythonExe -u $($job.Args -join ' ')"
        }
        Write-Host "[DRY-RUN] SkipExisting: $SkipExisting"
        Write-Host "[DRY-RUN] pytest gate: $PythonExe -m pytest tests/test_pipeline.py"
        exit 0
    }

    Write-Host "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] Running pytest regression gate..."
    & $PythonExe -m pytest tests/test_pipeline.py
    if ($LASTEXITCODE -ne 0) {
        throw "pytest failed with exit code $LASTEXITCODE. Aborting Phase 2."
    }

    foreach ($job in $jobs) {
        $outDir = Join-Path (Join-Path $ProjectRoot "outputs") $job.Name
        New-Item -ItemType Directory -Force -Path $outDir | Out-Null
        $doneMetrics = Join-Path $outDir "metrics.json"
        $doneOof = Join-Path $outDir "oof"
        $doneOofCount = 0
        if (Test-Path $doneOof) { $doneOofCount = (Get-ChildItem $doneOof -Filter *.npy -File).Count }
        if ($SkipExisting -and (Test-Path $doneMetrics) -and $doneOofCount -ge 1000) {
            Write-Host "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] SKIP $($job.Name) (metrics.json + $doneOofCount OOF files already exist)"
            continue
        }
        $runnerLog = Join-Path $outDir "runner_stdout.log"
        $runnerErr = Join-Path $outDir "runner_stderr.log"

        Write-Host ""
        Write-Host "============================================================"
        Write-Host "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] START $($job.Name)"
        $pyArgs = @("-u") + $job.Args
        Write-Host "CMD: $PythonExe $($pyArgs -join ' ')"
        Write-Host "LOG: $runnerLog"
        Write-Host "============================================================"

        # NOTE: file redirection (Start-Process) is used instead of a
        # "python ... | Tee-Object" pipe. On Windows, a piped stdout can make
        # multiprocessing/DataLoader workers hang while duplicating handles;
        # redirecting to a file preserves the full console log without that risk.
        $proc = Start-Process -FilePath $PythonExe -ArgumentList $pyArgs -WorkingDirectory $ProjectRoot -NoNewWindow -Wait -PassThru -RedirectStandardOutput $runnerLog -RedirectStandardError $runnerErr
        $code = $proc.ExitCode
        if ($code -ne 0) {
            throw "Job $($job.Name) failed with exit code $code. Stopping remaining jobs."
        }
        Write-Host "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] DONE $($job.Name)"
    }

    Write-Host ""
    Write-Host "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] All Phase 2 jobs completed successfully."
}
finally {
    [void][PowerGuard]::SetThreadExecutionState($ES_CONTINUOUS)
    Write-Host "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] Sleep guard released."
}
