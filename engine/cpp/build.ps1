# Builds the C++ engine of TG-42 into ..\bin\cppeng.exe with the installed MinGW-w64 g++.
#   .\build.ps1
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
New-Item -ItemType Directory -Force ..\bin | Out-Null
g++ -O2 -march=native -std=c++23 -static -o ..\bin\cppeng.exe engine.cpp -lws2_32
if ($LASTEXITCODE) { exit $LASTEXITCODE }
