# Builds mockex and the engines into engine\bin (TG-42). Rust: install with rustup (x86_64-pc-windows-gnu).
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
go build -o bin\mockex.exe .\cmd\mockex
go build -o bin\goeng.exe .\cmd\goeng
# the GNU linker cannot open object files under the non-ASCII repo path (Masaüstü), so cargo builds elsewhere
$env:Path = "$env:USERPROFILE\.cargo\bin;$env:Path"
$env:CARGO_TARGET_DIR = "$env:USERPROFILE\.cargo-target\rusteng"
cargo build --release --manifest-path rust\Cargo.toml
Copy-Item "$env:CARGO_TARGET_DIR\release\rusteng.exe" bin\rusteng.exe
if (Test-Path cpp\build.ps1) { & .\cpp\build.ps1 }
