# Network probe for feed stalls (TG-47). Once a second: ping the router and two public resolvers (1.1.1.1, 8.8.8.8),
# and read this PC's TCP counters. Joined later with the recorder's status lines, it says where a stall sits:
# router lost = home network, 1.1.1.1 and 8.8.8.8 lost = the line or the ISP (ISP hops do not answer ping), nothing lost = past
# the internet we can see (the route to Tokyo or Binance). Binance's servers do not answer ping.
# SegmentsResent counts only what this PC resent; loss on the way in (Binance resending) is not visible here.
#   powershell -File research\netprobe.ps1 -Out E:\tgdata\logs\netprobe.csv -Hours 24
param([string]$Out = "E:\tgdata\logs\netprobe.csv", [double]$Hours = 24,
      [string[]]$Hosts = @("192.168.1.1", "1.1.1.1", "8.8.8.8"))

$ping = New-Object System.Net.NetworkInformation.Ping
$tcp = { [System.Net.NetworkInformation.IPGlobalProperties]::GetIPGlobalProperties().GetTcpIPv4Statistics() }
if (-not (Test-Path $Out)) { "time," + (($Hosts | ForEach-Object { "ms_$_" }) -join ",") + ",resent,received" | Out-File $Out -Encoding ascii }
$end = (Get-Date).AddHours($Hours)
while ((Get-Date) -lt $end) {
    $t0 = Get-Date
    $ms = foreach ($h in $Hosts) {
        try { $r = $ping.Send($h, 900); if ($r.Status -eq 'Success') { $r.RoundtripTime } else { -1 } } catch { -1 }
    }
    $s = & $tcp
    "{0},{1},{2},{3}" -f $t0.ToString("yyyy-MM-dd HH:mm:ss"), ($ms -join ","), $s.SegmentsResent, $s.SegmentsReceived |
        Out-File $Out -Append -Encoding ascii
    $left = 1000 - ((Get-Date) - $t0).TotalMilliseconds
    if ($left -gt 0) { Start-Sleep -Milliseconds $left }
}
