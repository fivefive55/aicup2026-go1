# experiments.ps1 / seq.ps1 / submit.ps1 共用：紀錄檔與步驟計時。用法：先設 $log，再 . "$PSScriptRoot\lib.ps1"
$ErrorActionPreference = "Stop"
$env:PYTHONUNBUFFERED = "1"        # 每一行立刻寫出，當機前的最後一行也會留在紀錄檔
$env:PYTHONIOENCODING = "utf-8"
[Console]::OutputEncoding = [Text.Encoding]::UTF8
New-Item -ItemType Directory -Force logs | Out-Null

function Log($text, $color = "Gray") {
    Write-Host $text -ForegroundColor $color
    Add-Content -Path $log -Value $text -Encoding UTF8
}

function Fail($text) { Log "`n[錯誤] $text" "Red"; exit 1 }

# 參數名稱刻意取得很特別：傳進來的 scriptblock 是動態範圍，會看到這裡的變數，取 $name 之類的名字會蓋掉呼叫端的變數
function Step($__stepName, [scriptblock]$__stepCmd) {
    Log "`n=== $__stepName === ($(Get-Date -Format 'HH:mm:ss'))" "Cyan"
    $__stepStart = Get-Date
    & $__stepCmd | ForEach-Object { Log $_ }
    if ($LASTEXITCODE -ne 0) { Fail "$__stepName 失敗（exit $LASTEXITCODE），完整紀錄：$log" }
    Log ("    耗時 {0:hh\:mm\:ss}" -f ((Get-Date) - $__stepStart))
}

# 用檔案總管打開資料夾。不要用 Invoke-Item "<資料夾>"：同一層有同名的 .bat 時，Windows 會把它解析成那個 bat
# 而去執行它（結束時又打開一次 → 無限重開視窗）。這裡一律給 explorer.exe 完整路徑。
function Open-Folder($dir) {
    if ($env:AICUP_NO_OPEN -eq "1") { return }   # 自動測試時不要跳出視窗
    $full = (Resolve-Path -LiteralPath $dir).Path
    if (Test-Path -LiteralPath $full -PathType Container) { Start-Process -FilePath "$env:WINDIR\explorer.exe" -ArgumentList "`"$full`"" }
}

# 訓練是否跑完全部 epoch（history.csv 的列數 = train_args.json 的 epochs）
function Test-TrainDone($dir) {
    $argsFile = Join-Path $dir "train_args.json"; $hist = Join-Path $dir "history.csv"
    if (-not ((Test-Path $argsFile) -and (Test-Path $hist) -and (Test-Path (Join-Path $dir "best_model.pth")))) { return $false }
    $epochs = (Get-Content $argsFile -Raw | ConvertFrom-Json).epochs
    return (@(Import-Csv $hist).Count -ge $epochs)
}
