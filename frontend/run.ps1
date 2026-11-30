$ErrorActionPreference = "Stop"

$frontendPath = Split-Path -Parent $MyInvocation.MyCommand.Path
$repoRoot = Split-Path -Parent $frontendPath
$python = Join-Path $repoRoot ".venv\Scripts\python.exe"

if (-not (Test-Path $python)) {
    $pythonCommand = Get-Command python -ErrorAction SilentlyContinue
    if (-not $pythonCommand) {
        throw "Python was not found. Install Python or create the repository virtual environment first."
    }
    $python = $pythonCommand.Source
}

$databasePath = Join-Path $repoRoot "medications.db"
if (-not (Test-Path $databasePath)) {
    Write-Host "Building medications.db from the repository data..."
    & $python -m ddi_backend.load_data load
    if ($LASTEXITCODE -ne 0) {
        throw "Could not build medications.db."
    }
}

$env:DDI_CORS_ORIGINS = "http://127.0.0.1:8080,http://localhost:8080"
$backendProcess = Start-Process -FilePath $python `
    -ArgumentList @("-m", "ddi_backend", "serve", "--host", "127.0.0.1", "--port", "8000") `
    -WorkingDirectory $repoRoot `
    -PassThru

try {
    $deadline = (Get-Date).AddSeconds(45)
    $connected = $false
    while ((Get-Date) -lt $deadline) {
        $backendProcess.Refresh()
        if ($backendProcess.HasExited) {
            throw "The backend stopped during startup. Check that its dependencies are installed and port 8000 is available."
        }
        try {
            $null = Invoke-RestMethod -Uri "http://127.0.0.1:8000/health" -TimeoutSec 2
            $connected = $true
            break
        } catch {
            Start-Sleep -Milliseconds 500
        }
    }

    if (-not $connected) {
        throw "The backend did not become ready within 45 seconds."
    }

    Write-Host "Backend ready at http://127.0.0.1:8000"
    Write-Host "Frontend ready at http://127.0.0.1:8080"
    Write-Host "Press Ctrl+C to stop the frontend and backend."
    & $python -m http.server 8080 --bind 127.0.0.1 --directory $frontendPath
} finally {
    $backendProcess.Refresh()
    if (-not $backendProcess.HasExited) {
        Stop-Process -Id $backendProcess.Id
    }
}
