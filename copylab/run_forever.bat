@echo off
rem CopyLab daemon with a restart loop. Stop it with:  .venv\Scripts\python.exe -m copylab stop
rem (or create data\copylab\STOP). Paper trading only.
cd /d %~dp0..
if not exist data\copylab\logs mkdir data\copylab\logs
:loop
if exist data\copylab\STOP (
    echo %date% %time% STOP file present, not restarting >> data\copylab\logs\watchdog.log
    del data\copylab\STOP
    exit /b 0
)
echo %date% %time% starting copylab >> data\copylab\logs\watchdog.log
.venv\Scripts\python.exe -m copylab run >> data\copylab\logs\stdout.log 2>&1
echo %date% %time% copylab exited %errorlevel% >> data\copylab\logs\watchdog.log
if exist data\copylab\STOP (
    del data\copylab\STOP
    exit /b 0
)
timeout /t 60 /nobreak > nul
goto loop
