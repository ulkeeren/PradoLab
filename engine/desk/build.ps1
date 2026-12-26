# Tests the simulated exchange and builds it into engine\desk\bin\desk.exe (TG-79).
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
# the GNU linker cannot open object files under the non-ASCII repo path (Masaüstü), so cargo builds elsewhere
$env:Path = "$env:USERPROFILE\.cargo\bin;$env:Path"
$env:CARGO_TARGET_DIR = "$env:USERPROFILE\.cargo-target\desk"
cargo test --release
if ($LASTEXITCODE) { exit $LASTEXITCODE }
cargo build --release
if ($LASTEXITCODE) { exit $LASTEXITCODE }
New-Item -ItemType Directory -Force bin | Out-Null
Copy-Item "$env:CARGO_TARGET_DIR\release\desk.exe" bin\desk.exe
