# Menjalankan LANY di Windows (Python 3.12)
$ErrorActionPreference = "Stop"
if (-not (Test-Path ".venv")) { Write-Host "Jalankan .\setup.ps1 terlebih dahulu."; exit 1 }
.\.venv\Scripts\Activate.ps1
python -m streamlit run app.py
