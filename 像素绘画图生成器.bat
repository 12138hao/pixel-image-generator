@echo off
chcp 65001 >nul
title 像素绘画图生成器
cd /d "%~dp0"

set PY=python
if exist "%~dp0python\python.exe" set PY=%~dp0python\python.exe
if exist "%~dp0..\..\..\deepseek-harness\home\dsh-runtimes\dsh-primary-runtime\dependencies\python\python.exe" (
  set PY=%~dp0..\..\..\deepseek-harness\home\dsh-runtimes\dsh-primary-runtime\dependencies\python\python.exe
)

echo [像素绘画图生成器] 检查 ComfyUI（127.0.0.1:8288）…
"%PY%" -c "import urllib.request,sys; urllib.request.urlopen('http://127.0.0.1:8288/system_stats',timeout=3)" 2>nul
if errorlevel 1 (
  echo [提示] ComfyUI 没在 8288 上跑。生成功能需要它；界面仍可正常打开。
  echo         启动命令： D:\ai\venv\Scripts\python.exe main.py --port 8288 --disable-cuda-malloc
)

echo [像素绘画图生成器] 启动界面…
"%PY%" "%~dp0desktop\app.py"
if errorlevel 1 pause
