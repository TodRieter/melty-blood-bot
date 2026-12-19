@echo off
title Melty Blood bot
cd /d "%~dp0"
echo Melty Blood bot: you on player 1, the bot on player 2.
echo.
echo The bot's level is the Game Difficulty you pick in the game:
echo 1 easiest ... 5 full strength.
echo In a fight: hold Ctrl and press 1 to 5 to change it.
echo Ctrl+0: a bot plays your side too, or you take it back.
echo.
py -3.13 -m bot.play %*
pause
