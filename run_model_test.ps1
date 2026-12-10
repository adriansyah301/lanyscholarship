# Menjalankan pengujian model LANY (Windows, PowerShell). Contoh:
#   .\run_model_test.ps1                          # semua suite
#   .\run_model_test.ps1 --suites embedding,retrieval
#   .\run_model_test.ps1 --all-models             # bandingkan semua model Groq
#   .\run_model_test.ps1 --demo                   # uji skrip offline (bukan untuk skripsi)
$ErrorActionPreference = "Stop"
if (-not (Test-Path ".venv")) { Write-Host "Jalankan .\setup.ps1 terlebih dahulu."; exit 1 }
.\.venv\Scripts\Activate.ps1
python model_test.py @args
exit $LASTEXITCODE