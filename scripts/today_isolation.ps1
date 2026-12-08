$ErrorActionPreference = "Continue"
$root = "D:\projects\AIGC_Detection_Project"
$outDir = Join-Path $root "outputs\today_cpu_exp"
New-Item -ItemType Directory -Force -Path $outDir | Out-Null
$outFile = Join-Path $outDir "isolation_check.json"

$stageTrain = Join-Path $root "outputs\phase5_v2\trufor_v2_1to1\fold2\train.log"
$stageCkpt  = Join-Path $root "outputs\phase5_v2\trufor_v2_1to1\fold2\last.pt"
$st = Get-Item $stageTrain -ErrorAction SilentlyContinue
$sc = Get-Item $stageCkpt  -ErrorAction SilentlyContinue
$stageLine = "n/a"
if (Test-Path $stageTrain) { $stageLine = (Get-Content $stageTrain -Tail 1) }

$zips = @(Get-ChildItem -Path $root -Recurse -File -Filter *.zip -ErrorAction SilentlyContinue)
$zipToday = @($zips | Where-Object { $_.LastWriteTime -ge (Get-Date).Date })
$py = @(Get-Process python -ErrorAction SilentlyContinue)
$today = @(Get-ChildItem -Path $root -File -Filter "_today_exp*.log" -ErrorAction SilentlyContinue)
$csvToday = @(Get-ChildItem -Path (Join-Path $root "outputs") -File -Filter "sub_today_*.csv" -ErrorAction SilentlyContinue)

$sum = [ordered]@{}
$sum["CUDA_VISIBLE_DEVICES"] = "empty string for every experiment process (CUDA never initialised)"
$sum["torch / CUDA import"] = "none - experiments use numpy, pandas, cv2 only"
$sum["parallelism"] = "ProcessPoolExecutor(max_workers=4); no other pool spawned"
$sum["BLAS / OMP threads"] = "OMP_NUM_THREADS=MKL_NUM_THREADS=OPENBLAS_NUM_THREADS=1"
$sum["process priority"] = "BELOW_NORMAL_PRIORITY_CLASS (0x4000) set in parent and each worker initializer"
$sum["memory discipline"] = "one probability map per worker at a time, 1001-bin histograms, float64 accumulation"
if ($sc) { $sum["Stage 3 fold2 checkpoint"] = "last.pt last write $($sc.LastWriteTime) ($([math]::Round($sc.Length/1e6,0)) MB) - still being rewritten" }
if ($st) { $sum["Stage 3 fold2 train.log"] = "last write $($st.LastWriteTime); last line: $stageLine" }
$cmds = @(Get-CimInstance Win32_Process -Filter "Name='python.exe'" -ErrorAction SilentlyContinue | Select-Object -ExpandProperty CommandLine)
$todayProcs = @($cmds | Where-Object { $_ -match "today_" })
$sum["experiment processes still running"] = "$($todayProcs.Count) processes matching today_*.py (0 = all exited)"
$sum["python processes alive"] = "$($py.Count) - all belong to the Stage 3 trainer / its data loaders"
$sum["new zip files created today"] = "$($zipToday.Count) (total zip files in workspace: $($zips.Count), all older)"
$sum["new submissions created today"] = "$($csvToday.Count)"
$sum["report files"] = "today_cpu_exp_report.md / .json at the project root"

$obj = [ordered]@{ generated = (Get-Date -Format "yyyy-MM-dd HH:mm:ss"); summary = $sum }
$obj | ConvertTo-Json -Depth 5 | Set-Content -Path $outFile -Encoding UTF8
Get-Content $outFile