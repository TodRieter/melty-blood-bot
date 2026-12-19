@echo off
title Melty bot windows
cd /d "%~dp0"
echo Opens one square window for each bot. Start the fight first, with Ctrl+9 or "Watch two Melty bots".
py -3.13 -m bot.view --windows 12 --only-open
if errorlevel 1 pause
