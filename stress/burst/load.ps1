# Controlled experiment: a steady Binance connection (url.txt, 50 symbols' depth) for 45 s; at 15 s a bulk download
# fills the line for ~10 s. Does the Binance connection fall behind, and how much does latency (ping 1.1.1.1) rise?
# It also squeezes the live recorder (29.11: p99 lag 4.6 s, 0 gaps): run it in a quiet market, never during a burst.
$here = $PSScriptRoot
$nic = 'Ethernet'
$p = Start-Process -PassThru -NoNewWindow -FilePath "$here\burst.exe" -ArgumentList '-urlfile', "$here\url.txt", '-for', '45s' `
    -RedirectStandardError "$here\conn.log"
$ping = Start-Process -PassThru -NoNewWindow -FilePath ping.exe -ArgumentList '-n', '45', '1.1.1.1' -RedirectStandardOutput "$here\ping.txt"
$prev = (Get-NetAdapterStatistics -Name $nic).ReceivedBytes; $wire = @(); $t = 0; $dl = $null
while (-not $p.HasExited) {
    Start-Sleep -Seconds 1; $t++
    $r = (Get-NetAdapterStatistics -Name $nic).ReceivedBytes; $wire += [math]::Round(($r - $prev) * 8 / 1e6, 1); $prev = $r
    if ($t -eq 15) {
        $dl = 1..4 | ForEach-Object { Start-Process -PassThru -NoNewWindow -FilePath curl.exe -ArgumentList '-s', '-o', 'NUL', 'https://speed.cloudflare.com/__down?bytes=25000000' }
        "download started at 15 s"
    }
}
$ping | Wait-Process
"NIC Mbit/s per second: $($wire -join ' ')"
Get-Content "$here\conn.log"
"ping 1.1.1.1 ms per second: " + ((Select-String -Path "$here\ping.txt" -Pattern 'time[=<](\d+)ms|timed out' | ForEach-Object { if ($_.Matches[0].Groups[1].Success) { $_.Matches[0].Groups[1].Value } else { 'lost' } }) -join ' ')
