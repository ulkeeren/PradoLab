# Controlled experiment: a steady Binance load (url.txt, 50 symbols' depth) for 45 s; at 15 s a bulk download
# fills the line for ~10 s. Does the Binance connection fall behind, and how much does latency (ping 1.1.1.1) rise?
# -conns N splits the same streams round-robin over N connections (TG-14: does a balanced split survive?).
# It also squeezes the live recorder (29.11: p99 lag 4.6 s, 0 gaps): run it in a quiet market, never during a burst.
param([int]$conns = 1)
$here = $PSScriptRoot
$nic = 'Ethernet'
$base, $list = (Get-Content "$here\url.txt" -Raw).Trim() -split '\?streams=', 2
$parts = $list -split '/'
$procs = foreach ($k in 0..($conns - 1)) {
    $mine = for ($i = $k; $i -lt $parts.Count; $i += $conns) { $parts[$i] }
    [IO.File]::WriteAllText("$here\url$k.txt", "${base}?streams=" + ($mine -join '/'))
    Start-Process -PassThru -NoNewWindow -FilePath "$here\burst.exe" -ArgumentList '-urlfile', "$here\url$k.txt", '-for', '45s' `
        -RedirectStandardError "$here\conn$k.log"
}
"$($parts.Count) streams over $conns connection(s)"
$ping = Start-Process -PassThru -NoNewWindow -FilePath ping.exe -ArgumentList '-n', '45', '1.1.1.1' -RedirectStandardOutput "$here\ping.txt"
$prev = (Get-NetAdapterStatistics -Name $nic).ReceivedBytes; $wire = @(); $t = 0; $dl = $null
while ($procs | Where-Object { -not $_.HasExited }) {
    Start-Sleep -Seconds 1; $t++
    $r = (Get-NetAdapterStatistics -Name $nic).ReceivedBytes; $wire += [math]::Round(($r - $prev) * 8 / 1e6, 1); $prev = $r
    if ($t -eq 15) {
        $dl = 1..4 | ForEach-Object { Start-Process -PassThru -NoNewWindow -FilePath curl.exe -ArgumentList '-s', '-o', 'NUL', 'https://speed.cloudflare.com/__down?bytes=25000000' }
        "download started at 15 s ($(Get-Date -Format HH:mm:ss))"
    }
}
$ping | Wait-Process
"NIC Mbit/s per second: $($wire -join ' ')"
foreach ($k in 0..($conns - 1)) { "--- connection $k"; Get-Content "$here\conn$k.log" }
"ping 1.1.1.1 ms per second: " + ((Select-String -Path "$here\ping.txt" -Pattern 'time[=<](\d+)ms|timed out' | ForEach-Object { if ($_.Matches[0].Groups[1].Success) { $_.Matches[0].Groups[1].Value } else { 'lost' } }) -join ' ')
