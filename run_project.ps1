param([string]$PythonExe = '', [int]$Port = 8766)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
try {
    $appCheck = Invoke-RestMethod -Uri "http://127.0.0.1:$Port/api/metrics" -TimeoutSec 2
    if ($appCheck.comparison -and $appCheck.splits) {
        Write-Host "The application is already running: http://127.0.0.1:$Port"
        return
    }
} catch { }
if (-not $PythonExe) {
    if (Test-Path -LiteralPath 'D:\anaconda\python.exe') { $PythonExe = 'D:\anaconda\python.exe' }
    else { $PythonExe = 'python' }
}
$env:PYTHONIOENCODING = 'utf-8'
# The existing Anaconda installation on this PC contains duplicate Intel OpenMP
# runtimes. Keep its workaround scoped to this launcher process. Prefer a clean
# virtual environment on other machines; see README for the installation steps.
if ($PythonExe -like '*anaconda*') { $env:KMP_DUPLICATE_LIB_OK = 'TRUE' }
Write-Host "Open http://127.0.0.1:$Port in your browser. Press Ctrl+C to stop."
& $PythonExe -u app.py --port $Port
if ($LASTEXITCODE -ne 0) { throw "Application exited with code $LASTEXITCODE" }
