# 由參數與檔案時間推回的指令，原始指令未存檔。
# 用途：重建 v2run\v5d_v3_8001 與 v2run\v5dscore_test2（score_v5.py 的輸出），
#       這裡改寫到 $AICUP_DATA\v2run_repro\ 底下，不覆蓋原本的 v2run。
# 用法：先設 $env:AICUP_DATA（資料根目錄，預設 C:\aicup_work\aicup_go），再在這個資料夾執行本腳本。
$ErrorActionPreference = "Stop"
$B = if ($env:AICUP_DATA) { $env:AICUP_DATA } else { "C:\aicup_work\aicup_go" }
$HERE = Split-Path -Parent $MyInvocation.MyCommand.Path
$S5 = Join-Path (Split-Path -Parent $HERE) "tools\score_v5.py"
$PY = if ($env:AICUP_PY) { $env:AICUP_PY } else { "python" }
$OUT = Join-Path $B "v2run_repro"
New-Item -ItemType Directory -Force $OUT | Out-Null

$KT = @("nv15\kata_trainbg.npz", "nv15\kata2_trainbg2.npz", "nv15\kata2_trainbg3.npz", "nv15\kata2_trainbg4.npz") | ForEach-Object { Join-Path $B $_ }

# 1) v3 本機評估池（bench\v3_8001）：v5d_v3_8001
& $PY -I -X utf8 -W ignore $S5 `
    --save-parts `
    --exclude (Join-Path $B "bench\v3_8001\holdout_players.txt") `
    --habit (Join-Path $B "v2run\habitnew2_v3_8001") `
    --seq (Join-Path $B "nv15\seq_v3.npz") `
    --kata (Join-Path $B "nv15\kata2_v3.npz") `
    --kata-train $KT `
    --tests (Join-Path $B "bench\v3_8001") `
    --splits val `
    --out (Join-Path $OUT "v5d_v3_8001")

# 2) 正式題 test2（公開／私有）：v5dscore_test2
& $PY -I -X utf8 -W ignore $S5 `
    --save-parts `
    --exclude (Join-Path $B "bench\v3_8001\holdout_players.txt") `
    --habit (Join-Path $B "v2run\habitnew2_test2") `
    --seq (Join-Path $B "nv15\seq_test2.npz") `
    --kata (Join-Path $B "nv15\kata2_test2.npz") `
    --kata-train $KT `
    --tests (Join-Path $B "tests_v2\x\tests") `
    --splits 2_public 2_private `
    --out (Join-Path $OUT "v5dscore_test2")
