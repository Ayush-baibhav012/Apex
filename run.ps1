param()

$ErrorActionPreference = "Stop"

# Run from this script's folder
Set-Location $PSScriptRoot

# Activate venv
& .\venv\Scripts\Activate.ps1

# Load GROQ_API_KEY from .env (app reads env var, it does not auto-load .env)
$envLine = Get-Content .\.env | Where-Object { $_ -match '^\s*GROQ_API_KEY\s*=' } | Select-Object -First 1
if (-not $envLine) {
  Write-Host "GROQ_API_KEY not found in .env. Groq features will be unavailable." -ForegroundColor Yellow
} else {
  $key = (($envLine -split '=', 2)[1]).Trim().Trim('"')
  if ([string]::IsNullOrWhiteSpace($key)) {
    Write-Host "GROQ_API_KEY is empty in .env. Groq features will be unavailable." -ForegroundColor Yellow
  } else {
    $env:GROQ_API_KEY = $key
  }
}

python app.py

