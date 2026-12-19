@echo off
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars32.bat" || exit /b 1
cd /d "%~dp0"
cl /nologo /W3 /LD /O2 /GS- /EHs-c- melty.cpp /Fe:melty.dll /link /MACHINE:X86 || exit /b 1
cl /nologo /W3 /O2 /GS- /EHs-c- start.cpp /Fe:start.exe /link /MACHINE:X86 || exit /b 1
