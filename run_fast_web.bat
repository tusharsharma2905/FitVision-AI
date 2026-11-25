@echo off
title FitVision AI - Unified Server (Port 8000)
echo ============================================================
echo   FITVISION AI - UNIFIED ZERO-LAG HIGH SPEED SERVER
echo ============================================================
echo   Opening: http://localhost:8000
echo   Zero-lag 60 FPS MJPEG Stream + Real-Time Telemetry
echo ============================================================
.\venv\Scripts\python.exe server.py 8000
pause
