# RUN.bat 呼叫的主程式：缺什麼就補什麼，然後跑本機驗證。重複執行是安全的。
#   1. 建 .venv、裝 PyTorch cu128 與其他套件（已經裝好就跳過）
#   2. 下載並解壓訓練資料（已經有就跳過；會驗證 SHA-256）
#   3. 執行 run_local_val.ps1（抽特徵 → 訓練 → 推論 → 計分）；中斷後再點一次會接著跑
#   4. 執行期間暫時不讓 Windows 睡眠（只在這個視窗開著時有效，不會改系統設定）
#   RUN.bat / EXPERIMENT.bat / SEQ.bat / SUBMIT.bat 都從這裡進來，用 -Task 決定第 3 步要做什麼
param(
    [ValidateSet("local_val", "submit", "experiment", "seq")][string]$Task = "local_val",
    [switch]$Quick,
    [switch]$SkipGpuCheck,
    [int]$TrainSteps,
    [int]$Nproc,
    [int]$Workers,
    [int]$Epochs,
    [int]$LimitPlayers,
    [string]$Weights,
    [string]$Tests,
    [double]$Temp,
    [string]$Rerank,
    [switch]$Canonical,
    [switch]$NoSeq
)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
[Console]::OutputEncoding = [Text.Encoding]::UTF8
$ProgressPreference = "SilentlyContinue"   # 關掉進度條，否則下載會慢很多

# v1.1 只在 sgf_content 補上 HD[n]，棋步與 v1.0 相同，特徵抽取結果也相同；已經有 v1.0 的資料不必重抓
$DataUrl = "https://github.com/AILAB-NDHU/aicup2026-go-dataset/releases/download/v1.1/aicup2026_go_training_v1.1.tar.xz"
$DataSha = "E0880A3E8723F776E931ECCE7FBC09EACE9A0DD42B18A1D8EBAC4A1628D2395E"
$Venv = ".\.venv\Scripts\python.exe"

function Say($text, $color = "Cyan") { Write-Host $text -ForegroundColor $color }
function Fail($text) { Write-Host "`n[錯誤] $text" -ForegroundColor Red; exit 1 }
function Test-Import($modules) {
    # PowerShell 5.1 在 Stop 模式下，原生程式的 stderr 一被導向就會變成例外，所以這裡暫時改成 Continue
    $ErrorActionPreference = "Continue"
    & $Venv -c "import $modules" 2>$null | Out-Null
    return ($LASTEXITCODE -eq 0)
}

# --- 執行期間不睡眠（SetThreadExecutionState；視窗關掉就自動恢復） ---
Add-Type -Namespace Aicup -Name Power -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);'
[void][Aicup.Power]::SetThreadExecutionState([uint32]2147483649)   # ES_CONTINUOUS | ES_SYSTEM_REQUIRED

# --- 1. Python 環境 ---
if (-not (Test-Path $Venv)) {
    $base = @("$env:LOCALAPPDATA\Programs\Python\Python312\python.exe",
              "$env:ProgramFiles\Python312\python.exe") | Where-Object { Test-Path $_ } | Select-Object -First 1
    if (-not $base -and (Get-Command py -ErrorAction SilentlyContinue)) { $base = (& py -3.12 -c "import sys; print(sys.executable)") }
    if (-not $base) { Fail "找不到 Python 3.12。請先到 python.org 安裝 Python 3.12，再點一次 RUN.bat。" }
    Say "[準備] 用 $base 建立 .venv"
    & $base -m venv .venv
    if ($LASTEXITCODE -ne 0) { Fail "建立 .venv 失敗" }
}
if (-not (Test-Import "torch")) {
    Say "[準備] 安裝 PyTorch（CUDA 12.8 版，約 3 GB，第一次需要幾分鐘）"
    & $Venv -m pip install --disable-pip-version-check torch --index-url https://download.pytorch.org/whl/cu128
    if ($LASTEXITCODE -ne 0) { Fail "安裝 PyTorch 失敗，請檢查網路後再點一次 RUN.bat" }
}
if (-not (Test-Import "pandas, numpy, scipy, sgfmill")) {
    Say "[準備] 安裝其他套件"
    & $Venv -m pip install --disable-pip-version-check -r requirements.txt
    if ($LASTEXITCODE -ne 0) { Fail "安裝套件失敗，請檢查網路後再點一次 RUN.bat" }
}

# --- 2. 訓練資料（每個任務都需要：SUBMIT 的習慣統計也要用） ---
$csvs = @(Get-ChildItem training -Filter "train_*.csv" -ErrorAction SilentlyContinue | Where-Object { $_.Name -notlike "._*" })
$okMark = "training\v1.1.ok"   # 解壓完整結束才寫；沒有它代表是 v1.0 或上次解壓到一半
if ($csvs.Count -lt 10 -or -not (Test-Path $okMark)) {   # SUBMIT 也需要：習慣統計的全體分布用訓練資料
    if ($csvs.Count -ge 10) { Say "[準備] 把訓練資料從 v1.0 更新成 v1.1（多了讓子標記 HD[n]，棋步不變，已抽的特徵照用）" }
    $tar = "aicup2026_go_training_v1.1.tar.xz"
    if (-not (Test-Path $tar) -or (Get-FileHash $tar -Algorithm SHA256).Hash -ne $DataSha) {
        Say "[準備] 下載訓練資料 v1.1（210 MB）"
        Invoke-WebRequest -Uri $DataUrl -OutFile $tar
        if ((Get-FileHash $tar -Algorithm SHA256).Hash -ne $DataSha) { Remove-Item $tar; Fail "下載的檔案 SHA-256 不符，已刪除；請再點一次 RUN.bat 重新下載" }
    }
    Say "[準備] 解壓訓練資料（約 1.3 GB）"
    tar -xf $tar
    if ($LASTEXITCODE -ne 0) { Fail "解壓失敗" }
    Remove-Item training\._*, ._training -Force -ErrorAction SilentlyContinue   # 壓縮檔夾帶的 macOS 垃圾檔
    $csvs = @(Get-ChildItem training -Filter "train_*.csv")
    if ($csvs.Count -lt 10) { Fail "training 資料夾裡只有 $($csvs.Count) 個 CSV，應該要有 10 個" }
    if (-not (Select-String -Path "training\train_1D.csv" -Pattern "HD\[" -List -Quiet)) { Fail "解壓後的資料沒有 HD[n]，不是 v1.1" }
    Set-Content $okMark (Get-Date -Format s)
}
Say "[準備] 環境與資料都就緒" "Green"

# --- 3. 本機驗證 / 全部資料重新訓練 / 產生提交檔：只轉交該腳本認得的參數 ---
$scripts = @{ local_val = "run_local_val.ps1"; submit = "submit.ps1"; experiment = "experiments.ps1"; seq = "seq.ps1" }
$script = Join-Path $PSScriptRoot $scripts[$Task]
$known = (Get-Command $script).Parameters.Keys
$fwd = @{}
foreach ($k in $PSBoundParameters.Keys) { if ($k -ne "Task" -and $known -contains $k) { $fwd[$k] = $PSBoundParameters[$k] } }
& $script @fwd
exit $LASTEXITCODE
