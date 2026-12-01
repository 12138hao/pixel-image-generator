@echo off
chcp 65001 >nul
setlocal
set ROOT=%~dp0
set COMFY=D:\ai\ComfyUI
set VENVPY=D:\ai\venv\Scripts\python.exe
set PYEXE=E:\python\Python312\python.exe

echo [1/3] 检查 ComfyUI 8288 ...
powershell -NoProfile -Command "try{Invoke-RestMethod -Uri 'http://127.0.0.1:8288/system_stats' -TimeoutSec 3 | Out-Null; exit 0}catch{exit 1}"
if errorlevel 1 (
  echo      没在跑，启动专用实例（--disable-cuda-malloc）...
  start "ComfyUI-8288" /D "%COMFY%" "%VENVPY%" main.py --port 8288 --disable-cuda-malloc --disable-smart-memory
  echo      等待就绪（最多 120 秒）...
  powershell -NoProfile -Command "for($i=0;$i -lt 60;$i++){try{Invoke-RestMethod -Uri 'http://127.0.0.1:8288/system_stats' -TimeoutSec 2 | Out-Null; Write-Host '      ComfyUI 已就绪'; exit 0}catch{Start-Sleep -Seconds 2}}; Write-Host '      超时，请手动检查'; exit 1"
) else (
  echo      已在运行
)

echo [2/3] 启动网页服务 17890 ...
start "PixelImageGenerator" /MIN "%PYEXE%" "%ROOT%server.py" --port 17890
timeout /t 3 >nul

echo [3/3] 打开浏览器 ...
start "" http://127.0.0.1:17890
echo 完成。关闭本窗口不影响服务；要停就关掉 PixelImageGenerator 窗口。
