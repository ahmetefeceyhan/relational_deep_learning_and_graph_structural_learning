@echo off
rem Butun kalan kosulari tek seferde calistirir. Kesilirse yeniden cift tikla: kaldigi yerden surer.
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONUTF8=1
"..\.venv\Scripts\python.exe" scripts\run_chain.py %*
pause
