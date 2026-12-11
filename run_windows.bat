@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo Creating Python virtual environment...
    python -m venv .venv
    if errorlevel 1 goto error
)

if not exist ".venv\Scripts\streamlit.exe" (
    echo Installing project dependencies...
    ".venv\Scripts\python.exe" -m pip install --upgrade pip
    if errorlevel 1 goto error
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt
    if errorlevel 1 goto error
)

if not exist ".env" (
    echo Creating .env from .env.example.
    copy ".env.example" ".env" >nul
    echo.
    echo IMPORTANT: Edit .env and add your NEW Groq API key before chatting.
    echo Then run this launcher again.
    notepad ".env"
    pause
    exit /b 0
)

call ".venv\Scripts\activate.bat"
streamlit run app.py
goto end

:error
echo.
echo Setup failed. Check the Python installation and error messages above.
pause
exit /b 1

:end
endlocal
