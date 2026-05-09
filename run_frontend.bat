@echo off
setlocal

cd frontend

echo Installing frontend dependencies...
npm install

echo Starting Vite dev server at http://localhost:5173 ...
npm run dev

endlocal

