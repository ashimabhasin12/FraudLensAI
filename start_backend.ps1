$ErrorActionPreference = "Stop"

Set-Location $PSScriptRoot

$python = ".\.venv\Scripts\python.exe"

if (-not (Test-Path $python)) {
    throw "Virtual environment not found."
}

& $python -m pip check

if ($LASTEXITCODE -ne 0) {
    throw "Dependency validation failed."
}

& $python -c "from backend.services.inference import MODEL_NAMES, load_model; [load_model(m) for m in MODEL_NAMES]; print('All 12 model artifacts loaded successfully')"

if ($LASTEXITCODE -ne 0) {
    throw "Model loading failed."
}

& $python -c "from backend.database.storage import initialize_database; initialize_database(); print('Database initialized')"

if ($LASTEXITCODE -ne 0) {
    throw "Database initialization failed."
}

& $python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
