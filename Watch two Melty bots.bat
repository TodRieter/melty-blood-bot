@echo off
title Watch two Melty bots
cd /d "%~dp0"
echo Two Melty Blood bots fight each other.
echo In the game: Versus, Vs CPU, and pick both characters.
echo Their level is the Game Difficulty you pick in the game.
echo Ctrl+0 in a fight: take over player 1, or give it back.
echo Each bot gets its own window that shows what its network does. Ctrl+9 opens them again.
echo.
py -3.13 -m bot.play --watch --view %*
pause
