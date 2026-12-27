@echo off
rem GözcüAI web arayüzü: tarayıcıda http://127.0.0.1:8765 açılır. Kapatmak için bu pencereyi kapatın.
rem Python 3.12 ve requirements.txt kurulu olmalı. Kurulumsuz kullanım için GozcuAI.exe.
chcp 65001 >nul
where py >nul 2>nul && (py -3 "%~dp0arayuz\sunucu.py") || (python "%~dp0arayuz\sunucu.py")
