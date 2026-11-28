# SUBMIT.bat 呼叫：對正式測試集（public + private）產生可以上傳的提交檔 → submissions\日期時間\
#   fused_auto.csv     ★主要：習慣統計 + 神經網路（E5 與序列模型平均）合併，重排方式依題目結構自動選
#                       （每人一題 → hung_sk，跟 2026/11/04 Public 1.0 的做法相同；結構不同時改用對應的推廣版，見 tools/rerank.py）
#   fused_none.csv      同上但不重排
#   habit_auto.csv      只用習慣統計（不需要 GPU），神經網路那步失敗時的備案
#   habit_none.csv / nn_none.csv   各自不重排，對照用
# 順序：先檢查資料（tools/detect.py）→ 習慣統計（CPU）→ 神經網路（GPU）→ 合併 → 重排，神經網路那步當掉也已經有備案檔。
# 測試資料：把官方下載的檔案（zip 或 csv 都可以）放進 tests\ 資料夾，會自動解壓、自動找檔案
param(
    [string]$Python = ".\.venv\Scripts\python.exe",
    [int]$Nproc = [Math]::Min(4,[Math]::Max(1, [Environment]::ProcessorCount - 1)),
    [string]$Weights = "",     # 指定神經網路權重；不指定就用 EXPERIMENT.bat 本機分數最高的那個
    [string]$Tests = "tests",
    [double]$Temp = 0.05,      # Sinkhorn 溫度
    [double]$FuseWeight = 2,   # 神經網路在合併裡的權重（× 題目盤數），交叉驗證挑中的範圍 0.5–4 的中間
    [string]$Rerank = "auto",  # auto / hung_sk / cap1 / k_each / none
    [switch]$Canonical,        # 題目棋譜被旋轉 / 翻轉時加：習慣統計先把每盤轉到統一方向（tools/detect.py 會提示）
    [switch]$NoSeq             # 不用序列模型（只用 E5 那類）
)
$log = "logs\submit_{0:yyyyMMdd_HHmmss}.txt" -f (Get-Date)
. "$PSScriptRoot\lib.ps1"

$need = @("player_identification_test_public.csv", "player_identification_test_private.csv",
          "player_identification_candidates_public.csv", "player_identification_candidates_private.csv")

function Find-TestDir {
    $hit = Get-ChildItem $Tests -Recurse -Filter $need[0] -ErrorAction SilentlyContinue |
        Where-Object { $_.Name -notlike "._*" } | Select-Object -First 1
    if (-not $hit) { return $null }
    foreach ($n in $need) { if (-not (Test-Path (Join-Path $hit.DirectoryName $n))) { return $null } }
    return $hit.DirectoryName
}

# --- 1. 找測試檔（找不到就先解壓 tests\ 裡的壓縮檔） ---
New-Item -ItemType Directory -Force $Tests | Out-Null
$testDir = Find-TestDir
if (-not $testDir) {
    $archives = @(Get-ChildItem $Tests -Recurse -File | Where-Object { $_.Name -match '\.(zip|tar|tar\.gz|tgz|tar\.xz)$' -and $_.Name -notlike "._*" })
    foreach ($a in $archives) {
        Log "[準備] 解壓 $($a.Name)" "Cyan"
        $dest = Join-Path $a.DirectoryName ($a.Name -replace '\.(zip|tar|tar\.gz|tgz|tar\.xz)$', '')
        New-Item -ItemType Directory -Force $dest | Out-Null
        tar -xf $a.FullName -C $dest
        if ($LASTEXITCODE -ne 0) { Fail "解壓 $($a.Name) 失敗。可以自己用檔案總管解壓到 tests\ 再點一次 SUBMIT.bat" }
    }
    $testDir = Find-TestDir
}
if (-not $testDir) {
    $csvs = @(Get-ChildItem $Tests -Recurse -Filter *.csv | Where-Object { $_.Name -notlike "._*" })
    if ($csvs.Count -eq 0) {
        Open-Folder $Tests
        Fail "tests\ 裡沒有測試資料。請把官方下載的測試資料（zip 或 csv）放進剛剛打開的 tests 資料夾，再點一次 SUBMIT.bat"
    }
    Log "tests\ 裡找到的 CSV：" "Yellow"
    $csvs | ForEach-Object { Log ("  {0}  ({1:N0} KB)" -f $_.FullName.Substring((Resolve-Path $Tests).Path.Length + 1), ($_.Length / 1KB)) }
    Fail "找不到預期的 4 個檔案（$($need -join '、')）。檔名可能跟教學不同，請對照上面的清單"
}
Log "測試資料：$testDir" "Green"
# 習慣統計的「全體分布」要用 v1.1 的訓練資料（有 HD[n]，跟測試資料一致）；start.ps1 會先補好
if (-not (Test-Path "training\v1.1.ok")) { Fail "training\ 不是 v1.1 的訓練資料（缺讓子資訊）。再點一次 SUBMIT.bat 會自動更新" }

# --- 2. 選神經網路 ---
$nn = $null
if ($Weights) {
    if (-not (Test-Path $Weights)) { Fail "找不到模型 $Weights" }
    $nn = [pscustomobject]@{ Path = $Weights; What = "手動指定" }
} elseif (Test-Path "experiments\results.csv") {
    $top = @(Import-Csv "experiments\results.csv") | Where-Object { $_.method -eq "l2+sk" -and $_.exp -ne "E0_baseline" } |
        Sort-Object { [double]$_.score } -Descending | Select-Object -First 1
    if ($top -and (Test-Path "experiments\$($top.exp)\epoch_$($top.epoch).pth")) {
        $nn = [pscustomobject]@{ Path = "experiments\$($top.exp)\epoch_$($top.epoch).pth"
            What = "實驗裡本機分數最高：$($top.exp) epoch $($top.epoch)（sinkhorn {0:N4}）" -f [double]$top.score }
    }
}
if (-not $nn -and (Test-Path "player-trained-models\best_model.pth")) {
    $nn = [pscustomobject]@{ Path = "player-trained-models\best_model.pth"; What = "本機驗證的模型（RUN.bat）" }
}
if ($nn) { Log "神經網路：$($nn.Path)（$($nn.What)）" "Green" } else { Log "找不到訓練好的神經網路，這次只產生習慣統計的檔案" "Yellow" }

# --- 3. 習慣統計（CPU）→ 神經網路（GPU）→ 合併 → 重排序 → 格式檢查 ---
$out = "submissions\{0:yyyyMMdd_HHmm}" -f (Get-Date)
New-Item -ItemType Directory -Force $out | Out-Null
Log "輸出：$out"
$files = @()

Step "檢查測試資料（題數、盤數、顏色、讓子、擺子、旋轉）" { & $Python tools\detect.py --tests $testDir --splits public private --json "$out\detect.json" }
$rotated = (Get-Content "$out\detect.json" -Raw | ConvertFrom-Json).rotated
$canonArg = @()
if ($Canonical -or $rotated) {
    $canonArg = @("--canonical")
    $why = if ($Canonical) { "手動指定 -Canonical" } else { "偵測到題目被旋轉 / 翻轉" }
    Log "習慣統計：每盤先轉到統一方向（$why）" "Yellow"
}
Step "習慣統計（CPU，約 1 分鐘）" { & $Python tools\habits.py --train training --tests $testDir --scores-dir "$out\scores_habit" --out "$out\habit_none.csv" @canonArg }
Step "習慣統計：重排序（$Rerank）" { & $Python tools\rerank.py "$out\scores_habit\scores_public.npz" "$out\scores_habit\scores_private.npz" --method $Rerank --temp $Temp --out "$out\habit_auto.csv" }
$files += "habit_auto.csv", "habit_none.csv"

if ($nn) {
    Step "神經網路推論 public + private（約 15 分鐘）" { & $Python pipeline\predict_player.py --weights $nn.Path --tests $testDir --out "$out\nn_none.csv" --scores-dir "$out\scores_nn" --nproc $Nproc }
    $nnDir = "$out\scores_nn"
    if (-not $NoSeq -and (Test-Path "seq\model\final.pth")) {
        Step "序列模型推論 public + private（約 25 分鐘）" { & $Python pipeline\predict_seq.py --weights seq\model\final.pth --tests $testDir --scores-dir "$out\scores_seq" --nproc $Nproc }
        Step "兩個神經網路平均（E5 類 + 序列模型）" { & $Python tools\avg_scores.py --inputs "$out\scores_nn" "$out\scores_seq" --out "$out\scores_nnavg" }
        $nnDir = "$out\scores_nnavg"
    } elseif (-not $NoSeq) {
        Log "找不到 seq\model\final.pth（沒跑過 SEQ.bat），只用 $($nn.Path)" "Yellow"
    }
    Step "合併（神經網路權重 $FuseWeight × 題目盤數）" { & $Python tools\fuse.py --habit "$out\scores_habit" --nn $nnDir --tests $testDir --weight $FuseWeight --scores-dir "$out\scores_fused" --out "$out\fused_none.csv" }
    Step "合併：重排序（$Rerank）" { & $Python tools\rerank.py "$out\scores_fused\scores_public.npz" "$out\scores_fused\scores_private.npz" --method $Rerank --temp $Temp --out "$out\fused_auto.csv" }
    $files = @("fused_auto.csv", "fused_none.csv") + $files + "nn_none.csv"
}
foreach ($f in $files) { Step "格式檢查：$f" { & $Python tools\check_submission.py --task player --tests $testDir "$out\$f" } }

$main = $files[0]
$lines = @("測試資料：$testDir")
if ($nn) { $lines += "神經網路：$($nn.Path)（$($nn.What)）" }
$lines += "fused = 習慣統計 + 神經網路；habit = 只用習慣統計；nn = 只用神經網路"
if ($nnDir -eq "$out\scores_nnavg") { $lines += "序列模型：seq\model\final.pth（跟上面的神經網路逐題 z-score 後平均）" }
$lines += "auto = 依題目結構自動選重排（每人一題 → hung_sk：第一名一對一指派、第 2–5 名照 Sinkhorn）；none = 不重排；重排方式：$Rerank"
if ($canonArg.Count) { $lines += "習慣統計用了 --canonical（每盤先轉到統一方向）：$why" }
$lines += "要上傳的是 $main。排名看『最後一次』上傳：測完別的檔案記得當天再把要保留的那份傳一次。"
$lines | Set-Content -Path "$out\README.txt" -Encoding UTF8

Log "`n完成。$($files.Count) 個檔都通過格式檢查，在 $out" "Green"
Log "要上傳的是：$main" "Green"
Open-Folder $out
