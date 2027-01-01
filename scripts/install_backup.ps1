# Registers the daily copy of what cannot be downloaded again (scripts\backup.py, TG-110) as the scheduled task 'PradoLab Backup'.
# It runs at 06:30 as the current user while signed in; missed because the computer was off, it runs as soon as it can. No admin needed.
# The task uses a copy of backup.py in the target folder, so it does not depend on which branch is checked out.
#   powershell -ExecutionPolicy Bypass -File scripts\install_backup.ps1 [-Root E:\tgdata] [-To $env:USERPROFILE\tgdata-yedek] [-At 06:30]
# With a filled-in key file it then sends the copy on to Backblaze B2 (scripts\offsite.py, TG-114): offsite.log in the target folder.
# What it did: backup.log in the target folder. Remove it with `Unregister-ScheduledTask 'PradoLab Backup'`; the copy stays.
param([string]$Root = 'E:\tgdata', [string]$To = "$env:USERPROFILE\tgdata-yedek", [string]$At = '06:30',
      [string]$Key = "$env:USERPROFILE\tgdata-b2.json")
$ErrorActionPreference = 'Stop'
if ((Split-Path -Qualifier $Root) -eq (Split-Path -Qualifier $To)) { throw "$To is on the same disk as $Root" }
New-Item -ItemType Directory -Force $To | Out-Null
$program = Join-Path $To 'backup.py'
Copy-Item (Join-Path $PSScriptRoot 'backup.py') $program -Force
$pyw = Join-Path (Split-Path -Parent (Get-Command python).Source) 'pythonw.exe'
$principal = New-ScheduledTaskPrincipal -UserId "$env:USERDOMAIN\$env:USERNAME" -LogonType Interactive -RunLevel Limited
$settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -StartWhenAvailable -MultipleInstances IgnoreNew `
            -ExecutionTimeLimit (New-TimeSpan -Hours 2)
$action = @(New-ScheduledTaskAction -Execute $pyw -Argument "-I `"$program`" `"$Root`" `"$To`"" -WorkingDirectory $To)
if (Test-Path $Key) {  # one after the other
    $send = Join-Path $To 'offsite.py'
    Copy-Item (Join-Path $PSScriptRoot 'offsite.py') $send -Force
    $action += New-ScheduledTaskAction -Execute $pyw -Argument "-I `"$send`" `"$To`" `"$Key`"" -WorkingDirectory $To
}
Register-ScheduledTask -TaskName 'PradoLab Backup' -Action $action -Trigger (New-ScheduledTaskTrigger -Daily -At $At) -Settings $settings `
    -Principal $principal -Description "Daily copy of $Root to $To, without what can be downloaded again" -Force | Out-Null
Get-ScheduledTask -TaskName 'PradoLab Backup' | Format-Table TaskName, State -AutoSize
