@echo off
chcp 65001 >nul
cd /d "D:\bishe\uav_restore_project"
echo 正在启动高速公路雾天图像扩散复原与拥堵检测系统...
echo 启动成功后请在浏览器打开：http://127.0.0.1:7860
echo.
start "" cmd /c "timeout /t 4 /nobreak >nul & start http://127.0.0.1:7860"
"D:\bishe\.venv_diffusion\Scripts\python.exe" "D:\bishe\uav_restore_project\system\app.py"
pause
