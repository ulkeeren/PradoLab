# Watch the NIC each second; during a spike (> 20 Mbit/s) list the non-recorder TCP connections and their processes.
param([int]$sec = 120)
$nic = 'Ethernet'
$names = @{}; Get-Process | ForEach-Object { $names[$_.Id] = $_.ProcessName }
$prev = (Get-NetAdapterStatistics -Name $nic).ReceivedBytes; $rates = @(); $seen = @{}
foreach ($i in 1..$sec) {
    Start-Sleep -Seconds 1
    $r = (Get-NetAdapterStatistics -Name $nic).ReceivedBytes; $m = [math]::Round(($r - $prev) * 8 / 1e6, 1); $prev = $r; $rates += $m
    if ($m -gt 20) {
        Get-NetTCPConnection -State Established -ErrorAction SilentlyContinue |
            Where-Object { $_.RemoteAddress -notmatch '^(127\.|::1|192\.168\.|10\.|0\.)' } | ForEach-Object {
                $n = $names[[int]$_.OwningProcess]; if (-not $n) { $n = (Get-Process -Id $_.OwningProcess -ErrorAction SilentlyContinue).ProcessName }
                if ($n -ne 'tgfeed') { $k = "$n $($_.RemoteAddress):$($_.RemotePort)"; $seen[$k] = 1 + [int]$seen[$k] }
            }
    }
}
"NIC Mbit/s per second: $($rates -join ' ')"
"spike seconds: $(($rates | Where-Object { $_ -gt 20 }).Count) of $sec"
"connections seen during spikes (process remote:port = spike seconds):"
$seen.GetEnumerator() | Sort-Object Value -Descending | Select-Object -First 25 | ForEach-Object { "  $($_.Key) = $($_.Value)" }
