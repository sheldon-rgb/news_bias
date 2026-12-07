@echo off
setlocal
cd /d "%~dp0"
title News Compare

rem --- find Python ---
set PY=python
where python >nul 2>nul
if errorlevel 1 set PY=py
where %PY% >nul 2>nul
if errorlevel 1 goto nopython

rem --- skip Streamlit's first-run email prompt ---
if not exist "%USERPROFILE%\.streamlit\credentials.toml" call :creds

rem --- first run: create venv ---
if not exist ".venv\Scripts\activate.bat" (
  echo Creating virtual environment...
  %PY% -m venv .venv
  if errorlevel 1 goto fail
)
call ".venv\Scripts\activate.bat"

rem --- first run: install packages ---
if exist ".venv\.installed" goto start
echo.
echo Installing packages. This only happens once and takes a few minutes...
python -m pip install --upgrade pip
if /i "%~1"=="full" (
  pip install -r requirements.txt
) else (
  pip install -r requirements-light.txt
)
if errorlevel 1 goto fail
echo Downloading the English language model...
python -m spacy download en_core_web_sm
echo ok> ".venv\.installed"

:start
echo.
echo Starting News Compare. Your browser will open at http://localhost:8501
echo Close this window to stop the app.
echo.
python -m streamlit run app.py
pause
exit /b 0

:nopython
echo Python was not found. Install Python 3.10 or newer from python.org
echo and tick "Add Python to PATH" during setup.
pause
exit /b 1

:fail
echo.
echo Something went wrong. Copy the error above and send it to me.
pause
exit /b 1

:creds
mkdir "%USERPROFILE%\.streamlit" 2>nul
> "%USERPROFILE%\.streamlit\credentials.toml" echo [general]
>> "%USERPROFILE%\.streamlit\credentials.toml" echo email = ""
exit /b
