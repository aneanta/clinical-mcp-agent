@echo off
setlocal

REM Ir a la carpeta donde esta este archivo
cd /d "%~dp0"

echo ==========================================
echo   TFM Clinical Assistant - Inicio rapido
echo ==========================================
echo.

REM Comprobar backend
if not exist "backend\.venv\Scripts\python.exe" (
    echo ERROR: No se encuentra backend\.venv
    echo Asegurate de colocar este archivo en la raiz de clinical-mcp-agent.
    pause
    exit /b 1
)

REM Comprobar frontend
if not exist "frontend\package.json" (
    echo ERROR: No se encuentra frontend\package.json
    echo Asegurate de colocar este archivo en la raiz de clinical-mcp-agent.
    pause
    exit /b 1
)

echo Iniciando backend en http://127.0.0.1:8000 ...
start "TFM Backend" cmd /k "cd /d ""%~dp0backend"" && call "".venv\Scripts\activate.bat"" && python -m uvicorn api:app --host 127.0.0.1 --port 8000"

echo Iniciando frontend en http://localhost:3000 ...
start "TFM Frontend" cmd /k "cd /d ""%~dp0frontend"" && npm run dev"

echo.
echo Esperando unos segundos antes de abrir el navegador...
timeout /t 4 /nobreak >nul

start "" "http://localhost:3000"

echo.
echo Listo.
echo Backend:  http://127.0.0.1:8000
echo Swagger:  http://127.0.0.1:8000/docs
echo Frontend: http://localhost:3000
echo.
echo Puedes cerrar esta ventana.
timeout /t 2 /nobreak >nul

endlocal
