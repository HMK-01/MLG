$ErrorActionPreference = "Stop"

# Ensure we run from the repository root
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ProjectRoot

$PythonExe = Join-Path $ProjectRoot "venv\Scripts\python.exe"
if (-not (Test-Path $PythonExe)) {
    Write-Error "Virtual environment not found at $PythonExe. Create it first with: python -m venv venv"
    exit 1
}

Write-Host "Applying database migrations..." -ForegroundColor Cyan
& $PythonExe -m alembic upgrade head

Write-Host "Starting FastAPI backend on http://127.0.0.1:8000 ..." -ForegroundColor Green
$BackendProcess = Start-Process `
    -FilePath $PythonExe `
    -ArgumentList "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", "8000" `
    -WorkingDirectory $ProjectRoot `
    -PassThru `
    -NoNewWindow

# Brief pause so Uvicorn binds port 8000 before Streamlit connects
Start-Sleep -Seconds 2

try {
    Write-Host "Starting Streamlit frontend on http://localhost:8501 (Press Ctrl+C to stop both)..." -ForegroundColor Green
    & $PythonExe -m streamlit run dashboard/app.py
}
finally {
    if ($BackendProcess -and -not $BackendProcess.HasExited) {
        Write-Host "`nStopping FastAPI backend (PID $($BackendProcess.Id))..." -ForegroundColor Yellow
        Stop-Process -Id $BackendProcess.Id -Force -ErrorAction SilentlyContinue
    }
    Write-Host "MLGuard stopped." -ForegroundColor Cyan
}