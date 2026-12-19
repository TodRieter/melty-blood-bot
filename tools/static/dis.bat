@echo off
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars32.bat"
dumpbin /nologo /disasm:nobytes /section:.text "E:\SteamLibrary\steamapps\common\MELTY BLOOD TYPE LUMINA\MBTL.exe" > mb.asm
