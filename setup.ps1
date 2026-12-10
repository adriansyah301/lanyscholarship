# Setup awal (PowerShell, dari folder proyek). Membutuhkan Python 3.12.
$ErrorActionPreference = "Stop"
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
if (-not (Test-Path .env)) { Copy-Item .env.example .env; Write-Host "File .env dibuat. Isi GROQ_API_KEY di dalamnya." }
Write-Host "Setup selesai. Jalankan: .\run_app.ps1"
