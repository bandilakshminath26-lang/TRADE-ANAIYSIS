@echo off
setlocal

cd backend

if not exist .venv (
  echo Creating virtual environment...
  python -m venv .venv
)

call .venv\Scripts\activate

echo Installing backend dependencies...
python -m pip install -r requirements.txt

echo Training XGBoost model...
python -m app.train

echo Starting FastAPI server at http://localhost:8000 ...
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000

endlocal

