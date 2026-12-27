@echo off
rem GözcüAI: bir videoyu bu dosyanın üzerine sürükleyip bırakın (veya çift tıklayıp "Video seç").
rem Python 3.12 ve requirements.txt kurulu olmalı. Kurulumsuz kullanım için GozcuAI.exe.
chcp 65001 >nul
where pyw >nul 2>nul && (start "" pyw -3 "%~dp0gozcu.py" %1) || (start "" pythonw "%~dp0gozcu.py" %1)
