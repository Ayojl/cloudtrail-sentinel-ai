@echo off
REM ===========================================================================
REM Push CloudTrail Sentinel (PROJET 13) to https://github.com/Ayojl/cloudtrail-sentinel.git
REM Works directly in Windows CMD and PowerShell without ExecutionPolicy issues!
REM ===========================================================================
cd /d "%~dp0\.."

where git >nul 2>nul
if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] Git is not installed or not in PATH. Install it from https://git-scm.com/download/win
    pause
    exit /b 1
)

if not exist ".git" (
    git init
)

git config user.name "Ayojl"
git config user.email "ayojl@users.noreply.github.com"
git add .
git commit -m "feat: PROJET 13 CloudTrail Sentinel (Rules + Isolation Forest + Random Forest + FastAPI + Streamlit)" 2>nul
git branch -M main
git remote remove origin 2>nul
git remote add origin https://github.com/Ayojl/cloudtrail-sentinel.git
git push -u origin main --force

echo.
echo [DONE] Check https://github.com/Ayojl/cloudtrail-sentinel
pause
