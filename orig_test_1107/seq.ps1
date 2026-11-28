# SEQ.bat 呼叫：訓練「連續片段神經網路」（PLAN_序列模型.md），再對驗證題庫與正式測試算分數。
#   1. 建索引：黑白都用、排除讓子棋（player_index_nohd.json）
#   2. 訓練（GE2E，固定 3 萬步，用最後一步的模型；log 每 100 步一行，每 2000 步印一次監看分數）
#   3. 推論：local_val、nnval\sets\n1 / n3 / n5（額外的困難驗證題，沒有就跳過）、正式測試 public + private
#   4. 打包 seq\seq_scores.zip（分數 + 訓練紀錄，約 30 MB）
# 中途當機或關掉視窗：再點一次 SEQ.bat，訓練從 last.pt 接著跑（最多損失 1000 步），已經算好的分數會跳過。
param(
    [string]$Python = ".\.venv\Scripts\python.exe",
    [int]$Nproc = [Math]::Min(4, [Math]::Max(1, [Environment]::ProcessorCount - 1)),
    [int]$Workers = 4,
    [string]$Tests = "tests",
    [switch]$Quick             # 測試用：小資料、20 步
)
$log = "logs\seq_{0:yyyyMMdd_HHmmss}.txt" -f (Get-Date)
. "$PSScriptRoot\lib.ps1"

if ($Quick) {
    $feat = "player-features-quick"; $idx = "player_index_quick.json"; $val = "small_val"; $root = "seq-quick"
    $trainArgs = @("--steps", "20", "--n-players", "6", "--m-games", "4", "--log-interval", "5", "--save-every", "10",
                   "--monitor-every", "10", "--monitor-players", "6")
} else {
    $feat = "player-features"; $idx = "player_index.json"; $val = "local_val"; $root = "seq"
    $trainArgs = @()
}
$model = "$root\model"
$nohd = $idx -replace '\.json$', '_nohd.json'

if (-not (Test-Path $idx)) { Fail "找不到 $idx：先點 RUN.bat 抽過特徵" }
if (-not (Test-Path "$val\holdout_players.txt")) { Fail "找不到 $val\holdout_players.txt：先點 RUN.bat 做過本機驗證" }
New-Item -ItemType Directory -Force $root | Out-Null
Log "連續片段神經網路：特徵 $feat、輸出 $root  Nproc=$Nproc Workers=$Workers" "Green"
Log "紀錄檔：$log"

# --- 1. 索引 ---
if (-not (Test-Path $nohd)) {
    Step "建立索引：黑白都用、排除讓子棋" { & $Python tools\filter_index.py --train training --index $idx --color both --no-handicap --out $nohd }
}

# --- 2. 訓練 ---
if (Test-Path "$model\final.pth") {
    Log "已經訓練完成（$model\final.pth），跳過訓練"
} else {
    Step "訓練（3 萬步，預估 8–14 小時；第一個小時就能從 log 看出實際速度）" {
        & $Python pipeline\train_seq.py --features $feat --index $nohd --exclude-players "$val\holdout_players.txt" --ckpt-dir $model --workers $Workers --resume @trainArgs
    }
}

# --- 3. 推論 ---
function Find-TestDir {
    $hit = Get-ChildItem $Tests -Recurse -Filter "player_identification_test_private.csv" -ErrorAction SilentlyContinue |
        Where-Object { $_.Name -notlike "._*" } | Select-Object -First 1
    if ($hit) { return $hit.DirectoryName } else { return $null }
}
$jobs = @(@{ Name = "local_val"; Dir = $val; Splits = @("val") })
foreach ($s in @("n1", "n3", "n5") | Where-Object { -not $Quick }) {
    if (Test-Path "nnval\sets\$s\answers_player.csv") { $jobs += @{ Name = $s; Dir = "nnval\sets\$s"; Splits = @("val") } }
    else { Log "沒有 nnval\sets\$s，跳過這份" "Yellow" }
}
$testDir = if ($Quick) { $null } else { Find-TestDir }
if ($testDir) { $jobs += @{ Name = "test"; Dir = $testDir; Splits = @("public", "private") } }
else { Log "tests\ 裡找不到正式測試資料，跳過正式測試" "Yellow" }

foreach ($j in $jobs) {
    $dst = "$root\scores\$($j.Name)"
    $last = "$dst\scores_$($j.Splits[-1]).npz"
    if (Test-Path $last) { Log "[$($j.Name)] 已經算過，跳過"; continue }
    Step "推論：$($j.Name)（約 15 分鐘）" { & $Python pipeline\predict_seq.py --weights "$model\final.pth" --tests $j.Dir --splits $j.Splits --scores-dir $dst --nproc $Nproc }
}

# --- 4. 打包 ---
Copy-Item "$model\history.csv", "$model\train_args.json" "$root\scores\" -Force
$zip = "$root\seq_scores.zip"
if (Test-Path $zip) { Remove-Item $zip }
Compress-Archive -Path "$root\scores\*" -DestinationPath $zip
Log ("`n完成。結果在 {0}（{1:N1} MB）。" -f (Resolve-Path $zip), ((Get-Item $zip).Length / 1MB)) "Green"
Open-Folder $root
