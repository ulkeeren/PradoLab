# Runs every built engine against mockex, -Runs times each, and prints one JSON line per run (TG-42).
#   .\bench.ps1 -N 100000 -Warmup 10000 -Runs 3
param([int]$N = 100000, [int]$Warmup = 10000, [int]$Runs = 3, [string[]]$Only)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$engines = [ordered]@{
    go   = "bin\goeng.exe"
    rust = "bin\rusteng.exe"  # built by build.ps1 (cargo cannot link under the non-ASCII repo path)
    cpp  = "bin\cppeng.exe"
}
foreach ($run in 1..$Runs) {
    foreach ($name in $engines.Keys) {
        if ($Only -and $name -notin $Only) { continue }
        $exe = $engines[$name]
        if (-not (Test-Path $exe)) { Write-Warning "$name not built ($exe)"; continue }
        $m = Start-Process bin\mockex.exe -ArgumentList "-n", $N, "-warmup", $Warmup, "-label", $name `
            -RedirectStandardOutput bin\m.out -RedirectStandardError bin\m.err -PassThru -WindowStyle Hidden
        Start-Sleep -Milliseconds 400  # let the mock listen
        $e = Start-Process $exe -RedirectStandardOutput bin\e.out -RedirectStandardError bin\e.err -PassThru -WindowStyle Hidden
        if (-not $m.WaitForExit(600000)) { $m.Kill(); Write-Warning "$name timed out" }
        $e.WaitForExit(5000) | Out-Null
        if (-not $e.HasExited) { $e.Kill() }
        $res = (Get-Content bin\m.out -Raw).Trim()
        $int = (Get-Content bin\e.out -Raw)
        if (-not $res) { Get-Content bin\m.err, bin\e.err | Select-Object -Last 5 | Write-Warning; continue }
        "{""run"":$run,""tick_to_order"":$res,""engine_internal"":$($int.Trim())}"
    }
}
