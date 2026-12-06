@echo off
chcp 65001 >nul
cd /d "%~dp0"

rem 优先用 PATH 里的 pythonw（无控制台窗口）
where pythonw >nul 2>nul && (
    start "" pythonw "%~dp0wav_slicer.py" %*
    exit /b 0
)

rem 退而求其次用 Python 启动器
where py >nul 2>nul && (
    start "" py -3w "%~dp0wav_slicer.py" %*
    exit /b 0
)

where python >nul 2>nul && (
    start "" python "%~dp0wav_slicer.py" %*
    exit /b 0
)

echo 没找到 Python，请先安装 Python 3.9+ 并加入 PATH。
echo 下载地址: https://www.python.org/downloads/
pause
exit /b 1
