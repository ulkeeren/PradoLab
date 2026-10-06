# Registers the two Windows scheduled tasks for the recorder (no admin needed, runs as the current user).
#   TGBot Recorder: supervisor at logon (30 s delay), unlimited runtime, never two copies
#   TGBot Compact : hourly WAL -> Parquet compaction; verified WALs older than 48 h are deleted
# Usage: powershell -ExecutionPolicy Bypass -File scripts\install_tasks.ps1 [-Root E:\tgdata]
param([string]$Root = 'E:\tgdata')
$ErrorActionPreference = 'Stop'
$proj = Split-Path -Parent $PSScriptRoot
$pyw  = Join-Path (Split-Path -Parent (Get-Command python).Source) 'pythonw.exe'
$user = "$env:USERDOMAIN\$env:USERNAME"
$principal = New-ScheduledTaskPrincipal -UserId $user -LogonType Interactive -RunLevel Limited

$a1 = New-ScheduledTaskAction -Execute $pyw -Argument "-m tgbot.supervisor --root $Root -- --tradfi --quiet-bars" -WorkingDirectory $proj
$t1 = New-ScheduledTaskTrigger -AtLogOn -User $user
$t1.Delay = 'PT30S'
$s1 = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -StartWhenAvailable -MultipleInstances IgnoreNew `
      -ExecutionTimeLimit ([TimeSpan]::Zero) -RestartCount 3 -RestartInterval (New-TimeSpan -Minutes 1)
Register-ScheduledTask -TaskName 'TGBot Recorder' -Action $a1 -Trigger $t1 -Settings $s1 -Principal $principal -Description "Binance aggTrade recorder supervisor ($Root)" -Force | Out-Null

$a2 = New-ScheduledTaskAction -Execute $pyw -Argument "-m tgbot.record compact --root $Root --keep-wal-hours 48 --log-file $Root\logs\compact.log" -WorkingDirectory $proj
$t2 = New-ScheduledTaskTrigger -Once -At (Get-Date).AddMinutes(10) -RepetitionInterval (New-TimeSpan -Hours 1)
$s2 = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -StartWhenAvailable -MultipleInstances IgnoreNew -ExecutionTimeLimit (New-TimeSpan -Hours 1)
Register-ScheduledTask -TaskName 'TGBot Compact' -Action $a2 -Trigger $t2 -Settings $s2 -Principal $principal -Description "Hourly WAL -> Parquet compaction ($Root)" -Force | Out-Null

Get-ScheduledTask -TaskName 'TGBot *' | Format-Table TaskName, State -AutoSize
