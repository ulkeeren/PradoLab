# Burst emulation: one connection carrying N symbols' depth streams; wire Mbit/s per second from the NIC counters.
# Usage: run.ps1 -n 200 -streams '@depth20@100ms' -sec 45 [-nocomp]
param([int]$n = 50, [string[]]$streams = @('@depth20@100ms'), [int]$sec = 30, [switch]$nocomp)
$ErrorActionPreference = 'Stop'
$here = $PSScriptRoot
$meta = Get-ChildItem 'E:\tgdata\meta\exchange=binance_futures' -Filter 'thresholds-*.json' | Sort-Object Name | Select-Object -Last 1
$universe = (Get-Content $meta.FullName -Raw | ConvertFrom-Json).PSObject.Properties.Name  # the live recorder's symbols
$t = Invoke-RestMethod 'https://fapi.binance.com/fapi/v1/ticker/24hr'
$syms = $t | Where-Object { $_.symbol -cmatch '^[A-Z0-9]+USDT$' -and $universe -ccontains $_.symbol } |
    Sort-Object { [double]$_.quoteVolume } -Descending |
    Select-Object -First $n | ForEach-Object { $_.symbol.ToLowerInvariant() }  # ToLower() under tr-TR turns I into dotless i
$parts = foreach ($s in $syms) { foreach ($x in $streams) { "$s$x" } }
"$($parts.Count) streams, $sec s, compression $(-not $nocomp)"
[IO.File]::WriteAllText("$here\url.txt", 'wss://fstream.binance.com/public/stream?streams=' + ($parts -join '/'))

$nic = 'Ethernet'
$a = @('-urlfile', "$here\url.txt", '-for', "${sec}s"); if ($nocomp) { $a += '-nocomp' }
$p = Start-Process -PassThru -NoNewWindow -FilePath "$here\burst.exe" -ArgumentList $a -RedirectStandardError "$here\conn.log"
$prev = (Get-NetAdapterStatistics -Name $nic).ReceivedBytes; $wire = @()
while (-not $p.HasExited) {
    Start-Sleep -Seconds 1
    $r = (Get-NetAdapterStatistics -Name $nic).ReceivedBytes; $wire += [math]::Round(($r - $prev) * 8 / 1e6, 1); $prev = $r
}
"NIC Mbit/s per second (incl. ~1 Mbit/s production): $($wire -join ' ')"
Get-Content "$here\conn.log"
