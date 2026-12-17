Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "   Starting Legal Document Similarity Engine Web App" -ForegroundColor Green
Write-Host "============================================================" -ForegroundColor Cyan
Set-Location -Path $PSScriptRoot
& ".\.venv\Scripts\python.exe" -m uvicorn app:app --reload --host 127.0.0.1 --port 8000
