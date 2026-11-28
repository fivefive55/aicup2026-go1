# EXPERIMENT.bat 呼叫：依序跑一串改進實驗，每個都用本機驗證集打分，最後印一張比較表
#   E0_baseline       現有的 player-trained-models（只打分，不訓練）
#   E1_warmup_cosine  學習率先暖身再餘弦下降、峰值 3e-4：想解決前 1–2 個 epoch 卡住不學的問題
#   E2_base_10ep      baseline 從第 5 個 epoch 接著練到第 10 個：看多練有沒有用
#   E3_black_only     只用執黑的棋局訓練：測試題目全部是執黑
#   E4_black_20ep     E3 從第 5 個 epoch 接著練到第 20 個（只用執黑 + 多練，E2 / E3 各自都大幅進步）
#                     邊練邊打分（8、10、12、15、20），中途停掉也已經有分數；SUBMIT.bat 會自動用分數最高的那個
#                     結果：第 10 個 epoch 最好（0.6570 / sinkhorn 0.7294），之後下滑（只用執黑資料少一半，過擬合得快）
#   E5_mixed_20ep     E2（黑白都用）從第 10 個 epoch 接著練到 20，在 12、15、20 打分：E2 到第 10 個 epoch 還在進步，看能不能超過 E4
#                     約 4 小時；第 12 個 epoch 約 1 小時後就有分數
#   E6_black_seed7    跟 E4 同一套設定（只用執黑、固定學習率）但換隨機種子從頭練，在 8、10、12 打分（約 4.5 小時）
#                     目的：多一個神經網路一起合併（不同種子的模型錯的地方不一樣，合併通常比單一模型穩）
#                     排在 E5 前面先跑：合併用的模型比 E5 重要
# E1–E3 每個訓練約 1 小時 40 分、每次打分約 15 分鐘；E4 約 5 小時訓練 + 5 次打分，約 6.5 小時。
# 中途當機或關掉視窗：再點一次 EXPERIMENT.bat，訓練從 last.pt 接著跑，已經打過分的 epoch 會跳過。
param(
    [string]$Python = ".\.venv\Scripts\python.exe",
    [int]$Nproc = [Math]::Min(4,[Math]::Max(1, [Environment]::ProcessorCount - 1)),
    [int]$Workers = 4,
    [switch]$Quick             # 測試用：小資料、每個 epoch 10 步
)
$log = "logs\experiment_{0:yyyyMMdd_HHmmss}.txt" -f (Get-Date)
. "$PSScriptRoot\lib.ps1"

if ($Quick) {
    $val = "small_val"; $feat = "player-features-quick"; $idx = "player_index_quick.json"; $base = "ckpt-quick"
    $root = "experiments-quick"; $steps = 10; $warm = 5; $baseEp = 1
    $exps = @(
        @{ Name = "E1_warmup_cosine"; Args = @("--lr", "3e-4", "--warmup-steps", "$warm", "--schedule", "cosine", "--epochs", "2"); Eval = @(2) },
        @{ Name = "E2_base_10ep"; From = $base; Args = @("--epochs", "2"); Eval = @(2) },
        @{ Name = "E3_black_only"; Black = $true; Args = @("--epochs", "1"); Eval = @(1) },
        @{ Name = "E4_black_20ep"; From = "$root\E3_black_only"; Black = $true; Stepwise = $true; Args = @(); Eval = @(2, 3) },
        @{ Name = "E6_black_seed7"; Black = $true; Stepwise = $true; Args = @("--seed", "7"); Eval = @(1, 2) },
        @{ Name = "E5_mixed_20ep"; From = "$root\E2_base_10ep"; Stepwise = $true; Args = @(); Eval = @(3, 4) }
    )
} else {
    $val = "local_val"; $feat = "player-features"; $idx = "player_index.json"; $base = "player-trained-models"
    $root = "experiments"; $steps = 15000; $warm = 1000; $baseEp = 5
    $exps = @(
        @{ Name = "E1_warmup_cosine"; Args = @("--lr", "3e-4", "--warmup-steps", "$warm", "--schedule", "cosine", "--epochs", "5"); Eval = @(3, 5) },
        @{ Name = "E2_base_10ep"; From = $base; Args = @("--epochs", "10"); Eval = @(7, 10) },
        @{ Name = "E3_black_only"; Black = $true; Args = @("--epochs", "5"); Eval = @(5) },
        @{ Name = "E4_black_20ep"; From = "$root\E3_black_only"; Black = $true; Stepwise = $true; Args = @(); Eval = @(8, 10, 12, 15, 20) },
        @{ Name = "E6_black_seed7"; Black = $true; Stepwise = $true; Args = @("--seed", "7"); Eval = @(8, 10, 12) },
        @{ Name = "E5_mixed_20ep"; From = "$root\E2_base_10ep"; Stepwise = $true; Args = @(); Eval = @(12, 15, 20) }
    )
}
$results = "$root\results.csv"
$answers = "$val\answers_player.csv"
New-Item -ItemType Directory -Force $root | Out-Null

function Test-Scored($expName, $ep) {
    if (-not (Test-Path $results)) { return $false }
    return [bool](@(Import-Csv $results) | Where-Object { $_.exp -eq $expName -and [int]$_.epoch -eq $ep })
}

function Invoke-Eval($evExp, $evCkpt, $evEp) {
    $evDir = "$evCkpt\scores_ep$evEp"
    Step "[$evExp] epoch $evEp 對驗證集推論" { & $Python pipeline\predict_player.py --weights "$evCkpt\epoch_$evEp.pth" --tests $val --splits val --out "$evCkpt\sub_ep$evEp.csv" --scores-dir $evDir --nproc $Nproc }
    Step "[$evExp] epoch $evEp 打分" { & $Python tools\eval_scores.py "$evDir\scores_val.npz" --answers $answers --exp $evExp --epoch $evEp --results $results }
}

Log "開始：$($exps.Count) 個實驗  Nproc=$Nproc Workers=$Workers  結果表：$results" "Green"
Log "紀錄檔：$log"
if (-not (Test-Path "$base\scores_val.npz")) { Fail "找不到 $base\scores_val.npz：先點 RUN.bat 跑完本機驗證" }

if (-not (Test-Scored "E0_baseline" $baseEp)) {
    Step "E0_baseline 打分（現有模型，不用重新推論）" { & $Python tools\eval_scores.py "$base\scores_val.npz" --answers $answers --exp E0_baseline --epoch $baseEp --results $results }
}

foreach ($e in $exps) {
    $exp = $e.Name; $ckpt = "$root\$exp"; $index = $idx
    if ($e.From -and -not (Test-Path "$ckpt\last.pt")) {
        Log "`n[$exp] 複製 $($e.From) 當起點" "Cyan"
        New-Item -ItemType Directory -Force $ckpt | Out-Null
        Copy-Item "$($e.From)\*.pth", "$($e.From)\last.pt", "$($e.From)\history.csv" $ckpt -Force
    }
    if ($e.Black) {
        $index = $idx -replace '\.json$', '_black.json'
        if (-not (Test-Path $index)) { Step "[$exp] 建立只含執黑棋局的索引" { & $Python tools\filter_index.py --train training --index $idx --color black --out $index } }
    }
    $trainArgs = @("--steps-per-epoch", "$steps", "--log-interval", "$([Math]::Max(1, [int]($steps / 15)))", "--workers", "$Workers", "--resume") + $e.Args
    if ($e.Stepwise) {
        # 固定學習率才能這樣分段：每段 --resume 從 last.pt 接著練到下一個要打分的 epoch
        foreach ($ep in $e.Eval) {
            if (Test-Scored $exp $ep) { Log "[$exp] epoch $ep 已經打過分，跳過"; continue }
            Step "[$exp] 訓練到 epoch $ep" { & $Python pipeline\train_player.py --features $feat --index $index --ckpt-dir $ckpt @trainArgs --epochs $ep }
            Invoke-Eval $exp $ckpt $ep
        }
        continue
    }
    Step "[$exp] 訓練" { & $Python pipeline\train_player.py --features $feat --index $index --ckpt-dir $ckpt @trainArgs }
    foreach ($ep in $e.Eval) {
        if (Test-Scored $exp $ep) { Log "[$exp] epoch $ep 已經打過分，跳過"; continue }
        Invoke-Eval $exp $ckpt $ep
    }
}

Step "比較表" { & $Python tools\show_results.py $results }
Log "`n完成。比較表見上方。" "Green"
