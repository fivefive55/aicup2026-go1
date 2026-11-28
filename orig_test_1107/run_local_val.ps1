# 在 Windows 訓練機上，一次跑完「本機驗證」流程：
#   切驗證集 → 抽特徵（排除驗證玩家）→ 訓練 → 對驗證集推論 → 計分 → 比較重排序
#
# 用法（在本資料夾執行，training\ 放在本資料夾底下）：
#   powershell -ExecutionPolicy Bypass -File run_local_val.ps1
#
# 想先花幾分鐘確認流程，再跑完整的：
#   powershell -ExecutionPolicy Bypass -File run_local_val.ps1 -Quick
#
# 其他參數：
#   -Nproc N        抽特徵 / 推論的進程數（預設 8；每個進程吃滿一個核心，電腦不穩時降到 4）
#   -Workers N      訓練時讀資料的 worker 數（預設 4）
#   -SkipGpuCheck   跳過環境檢查
#   -TrainSteps N   覆寫每個 epoch 的步數
#
# 每次執行都會寫一份 logs\run_日期時間.txt，就算電腦當機也能知道停在哪一行。
param(
    [switch]$Quick,
    [switch]$SkipGpuCheck,
    [int]$TrainSteps = 0,
    [string]$Python = ".\.venv\Scripts\python.exe",
    [int]$Nproc = [Math]::Min(4,[Math]::Max(1, [Environment]::ProcessorCount - 1)),
    [int]$Workers = 4
)
$ErrorActionPreference = "Stop"
$env:PYTHONUNBUFFERED = "1"        # 每一行立刻寫出，當機前的最後一行也會留在紀錄檔
$env:PYTHONIOENCODING = "utf-8"
[Console]::OutputEncoding = [Text.Encoding]::UTF8

New-Item -ItemType Directory -Force logs | Out-Null
$log = "logs\run_{0:yyyyMMdd_HHmmss}.txt" -f (Get-Date)

function Log($text, $color = "Gray") {
    Write-Host $text -ForegroundColor $color
    Add-Content -Path $log -Value $text -Encoding UTF8
}

function Step($name, [scriptblock]$cmd) {
    Log "`n=== $name === ($(Get-Date -Format 'HH:mm:ss'))" "Cyan"
    $t = Get-Date
    & $cmd | ForEach-Object { Log $_ }
    if ($LASTEXITCODE -ne 0) { Log "$name 失敗（exit $LASTEXITCODE），完整紀錄：$log" "Red"; exit 1 }
    Log ("    耗時 {0:hh\:mm\:ss}" -f ((Get-Date) - $t))
}

if ($Quick) {
    $val = "small_val"; $feat = "player-features-quick"; $idx = "player_index_quick.json"; $ckpt = "ckpt-quick"
    $valArgs = @("--players", "40", "--gallery-games", "10", "--seed", "7")
    $extArgs = @("--limit-players", "300")
    $trainArgs = @("--epochs", "1", "--steps-per-epoch", "300", "--log-interval", "100")
} else {
    $val = "local_val"; $feat = "player-features"; $idx = "player_index.json"; $ckpt = "player-trained-models"
    $valArgs = @(); $extArgs = @(); $trainArgs = @()
}
if ($TrainSteps -gt 0) { $trainArgs += @("--steps-per-epoch", "$TrainSteps", "--log-interval", "$([Math]::Max(1, [int]($TrainSteps / 3)))") }
$trainArgs += @("--workers", "$Workers", "--resume")  # 當機後重跑會從 last.pt 接著訓練；要從頭訓練就刪掉 $ckpt 資料夾

Log "開始：Quick=$Quick Nproc=$Nproc Workers=$Workers Python=$Python" "Green"
Log "紀錄檔：$log"

if (-not $SkipGpuCheck) { Step "檢查環境" { & $Python tools\check_gpu.py } }
# 已經切過就不要重切：神經網路是排除這批驗證玩家訓練的，換一批玩家整套評估就作廢。
# 萬一要重切，加 --allow-handicap 才會跟 2026/11/02 第一次切的一模一樣（之後 make_local_val 預設排除讓子棋，挑到的玩家會不同）
if (Test-Path "$val\answers_player.csv") { Log "`n本機驗證集 $val 已經存在，沿用（不重切）" "Cyan" }
else { Step "切本機驗證集 → $val" { & $Python tools\make_local_val.py --train training --out $val --allow-handicap @valArgs } }
Step "抽取訓練特徵（排除驗證玩家）" { & $Python pipeline\extract_features.py --train training --out $feat --index $idx --holdout-dir $val --nproc $Nproc @extArgs }
Step "訓練" { & $Python pipeline\train_player.py --features $feat --index $idx --ckpt-dir $ckpt @trainArgs }
Step "對驗證集推論" { & $Python pipeline\predict_player.py --weights "$ckpt\best_model.pth" --tests $val --splits val --out "$ckpt\sub_val.csv" --scores-dir $ckpt --nproc $Nproc }
Step "格式檢查" { & $Python tools\check_submission.py --task player --tests $val --splits val "$ckpt\sub_val.csv" }
Step "本機分數" { & $Python tools\score.py --task player "$ckpt\sub_val.csv" "$val\answers_player.csv" }
Step "重排序比較" { & $Python tools\rerank.py "$ckpt\scores_val.npz" --answers "$val\answers_player.csv" --sweep }
Log "`n完成。本機分數用來比較改動；記下這個數字，11/04 交第一次 Public 時對照。" "Green"
