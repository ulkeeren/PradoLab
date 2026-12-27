# Registers the two Windows scheduled tasks for the recorder (and with -Paper, -Book and -News one more each), as the current user.
#   PradoLab Recorder: supervisor at logon (30 s delay), unlimited runtime, never two copies
#   PradoLab Compact : hourly WAL -> Parquet compaction; verified WALs older than 48 h are deleted
#   PradoLab Paper   : (-Paper) the paper books (pradolab.xs books run), started like the recorder, never two copies
#   PradoLab Book    : (-Book) the order books of 20 perps (pradolab.record.book), started like the recorder
#   PradoLab News    : (-News <pythonw.exe of an environment with the news service's packages>) the news service, started like the recorder
# Usage: powershell -ExecutionPolicy Bypass -File scripts\install_tasks.ps1 [-Root E:\tgdata] [-Go] [-AtBoot] [-Paper] [-Book] [-News pythonw.exe]
#   -Go: the supervisor runs the Go listener (gofeed\tgfeed.exe, build it first: cd gofeed; go build -o tgfeed.exe .)
#   -AtBoot: start at boot and run whether or not anyone signs in (S4U: no password stored, no network shares),
#     so a Windows Update restart that waits at the sign-in screen no longer stops the recording (2026-12-10: 18 h
#     lost). Needs an elevated (admin) PowerShell. The project folder must be on this PC, not OneDrive cloud-only.
param([string]$Root = 'E:\tgdata', [switch]$Go, [switch]$AtBoot, [switch]$Paper, [switch]$Book, [string]$News)
$ErrorActionPreference = 'Stop'
$proj = Split-Path -Parent $PSScriptRoot
$pyw  = Join-Path (Split-Path -Parent (Get-Command python).Source) 'pythonw.exe'
$user = "$env:USERDOMAIN\$env:USERNAME"
$principal = New-ScheduledTaskPrincipal -UserId $user -LogonType $(if ($AtBoot) { 'S4U' } else { 'Interactive' }) -RunLevel Limited

$feed = ''
if ($Go) {
    $exe = Join-Path $proj 'gofeed\tgfeed.exe'
    if (-not (Test-Path $exe)) { throw "$exe not found: build it first" }
    $feed = "--feed-exe `"$exe`" "
}
$a1 = New-ScheduledTaskAction -Execute $pyw -Argument "-m pradolab.supervisor --root $Root $feed-- --tradfi --quiet-bars" -WorkingDirectory $proj
$t1 = if ($AtBoot) { New-ScheduledTaskTrigger -AtStartup } else { New-ScheduledTaskTrigger -AtLogOn -User $user }
$t1.Delay = if ($AtBoot) { 'PT60S' } else { 'PT30S' }  # at boot: let the network come up first
# Priority 4 = normal. The default (7, below normal) lets Windows throttle the recorder (EcoQoS, low I/O priority):
# on 2026-11-22 it fell to ~150 msg/s with 5-15 s lag and disconnects while a normal-priority copy kept up.
$s1 = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -StartWhenAvailable -MultipleInstances IgnoreNew `
      -ExecutionTimeLimit ([TimeSpan]::Zero) -RestartCount 3 -RestartInterval (New-TimeSpan -Minutes 1) -Priority 4
Register-ScheduledTask -TaskName 'PradoLab Recorder' -Action $a1 -Trigger $t1 -Settings $s1 -Principal $principal -Description "Binance aggTrade recorder supervisor ($Root)" -Force | Out-Null

$a2 = New-ScheduledTaskAction -Execute $pyw -Argument "-m pradolab.record compact --root $Root --keep-wal-hours 48 --log-file $Root\logs\compact.log" -WorkingDirectory $proj
$t2 = New-ScheduledTaskTrigger -Once -At (Get-Date).AddMinutes(10) -RepetitionInterval (New-TimeSpan -Hours 1)
$s2 = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -StartWhenAvailable -MultipleInstances IgnoreNew -ExecutionTimeLimit (New-TimeSpan -Hours 1)
Register-ScheduledTask -TaskName 'PradoLab Compact' -Action $a2 -Trigger $t2 -Settings $s2 -Principal $principal -Description "Hourly WAL -> Parquet compaction ($Root)" -Force | Out-Null

# Default priority (7, below normal) for the rest: the recorder goes first.
$s3 = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -StartWhenAvailable -MultipleInstances IgnoreNew `
      -ExecutionTimeLimit ([TimeSpan]::Zero) -RestartCount 3 -RestartInterval (New-TimeSpan -Minutes 1)
if ($Paper) {
    $a3 = New-ScheduledTaskAction -Execute $pyw -Argument "-m pradolab.xs books run --root $Root --log-file $Root\logs\paper-books.log" -WorkingDirectory $proj
    Register-ScheduledTask -TaskName 'PradoLab Paper' -Action $a3 -Trigger $t1 -Settings $s3 -Principal $principal -Description "Paper books: daily trend and mean-reversion strategies ($Root)" -Force | Out-Null
}
if ($Book) {
    if (-not (Test-Path (Join-Path $proj 'gofeed\tgbook.exe'))) { throw 'gofeed\tgbook.exe not found: build it first (cd gofeed; go build -o tgbook.exe .)' }
    $a4 = New-ScheduledTaskAction -Execute $pyw -Argument "-m pradolab.record.book --root $Root --log-file $Root\logs\book.log" -WorkingDirectory $proj
    Register-ScheduledTask -TaskName 'PradoLab Book' -Action $a4 -Trigger $t1 -Settings $s3 -Principal $principal -Description "Order books of 20 perps, 20 levels twice a second ($Root)" -Force | Out-Null
}
if ($News) {
    if (-not (Test-Path $News)) { throw "$News not found" }
    $a5 = New-ScheduledTaskAction -Execute $News -Argument "-m pradolab.news serve --root $Root --log-file $Root\logs\news.log" -WorkingDirectory $proj
    Register-ScheduledTask -TaskName 'PradoLab News' -Action $a5 -Trigger $t1 -Settings $s3 -Principal $principal -Description "News service ($Root)" -Force | Out-Null
}

Get-ScheduledTask -TaskName 'PradoLab *' | Format-Table TaskName, State -AutoSize
