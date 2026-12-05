@echo off
chcp 65001 >nul
if defined PYTHON_EXE (
    "%PYTHON_EXE%" "%~dp0..\ros2_ws\src\koda_wakeword\koda_wakeword\test_wakeword.py" %*
) else (
    python "%~dp0..\ros2_ws\src\koda_wakeword\koda_wakeword\test_wakeword.py" %*
)
pause
