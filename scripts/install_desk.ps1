# Registers the live simulation (TG-79, TG-80) as Windows scheduled tasks of the current user, started at logon and
# again within minutes if they ever end (Windows restarts a task only when it could not start, not when its program dies):
#   PradoLab Desk        : the simulated exchange, engine\desk\bin\desk.exe (build it first: engine\desk\build.ps1)
#   PradoLab Desk Daily  : daily signals (pradolab.xs.deskrun)
#   PradoLab Desk Fast   : hourly models, session opens, news and releases (pradolab.xs.deskfast)
#   PradoLab Desk Tradfi : the other markets (pradolab.xs.tradfi)
# Usage: powershell -ExecutionPolicy Bypass -File scripts\install_desk.ps1 -Python <venv>\Scripts\pythonw.exe [-Root E:\tgdata] [-AtBoot]
#   -Python: an environment with xgboost, scikit-learn and pyarrow
#   -AtBoot: at boot, whether or not anyone signs in, as in install_tasks.ps1; needs an elevated (admin) PowerShell
# To stop it all: Get-ScheduledTask 'PradoLab Desk*' | Disable-ScheduledTask, then `desk stop` and Stop-ScheduledTask for the rest.
param([Parameter(Mandatory)][string]$Python, [string]$Root = 'E:\tgdata', [switch]$AtBoot)
$ErrorActionPreference = 'Stop'
$proj = Split-Path -Parent $PSScriptRoot
$desk = Join-Path $proj 'engine\desk\bin\desk.exe'
foreach ($f in $Python, $desk) { if (-not (Test-Path $f)) { throw "$f not found" } }
$user = "$env:USERDOMAIN\$env:USERNAME"
$principal = New-ScheduledTaskPrincipal -UserId $user -LogonType $(if ($AtBoot) { 'S4U' } else { 'Interactive' }) -RunLevel Limited
# Default priority (7, below normal): the recorder goes first.
$settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -StartWhenAvailable -MultipleInstances IgnoreNew `
            -ExecutionTimeLimit ([TimeSpan]::Zero)

function Add-Task([string]$Name, [string]$Arguments, [string]$Delay, [int]$Minutes, [string]$Text) {
    $trigger = if ($AtBoot) { New-ScheduledTaskTrigger -AtStartup } else { New-ScheduledTaskTrigger -AtLogOn -User $user }
    $trigger.Delay = $Delay
    $again = New-ScheduledTaskTrigger -Once -At (Get-Date).AddMinutes($Minutes) -RepetitionInterval (New-TimeSpan -Minutes $Minutes)
    $action = New-ScheduledTaskAction -Execute $Python -Argument $Arguments -WorkingDirectory $proj
    Register-ScheduledTask -TaskName $Name -Action $action -Trigger $trigger, $again -Settings $settings -Principal $principal -Description $Text -Force | Out-Null
}

# desk.exe is a console program: pythonw starts it without a window and ends with its exit code.
Add-Task 'PradoLab Desk' ("-c `"import subprocess,sys;sys.exit(subprocess.call([r'$desk','run','--root',r'$Root'],creationflags=0x08000000," +
    "stdin=-3,stdout=-3,stderr=-3))`"") 'PT45S' 1 "Simulated exchange on live Binance data ($Root)"
Add-Task 'PradoLab Desk Daily' "-m pradolab.xs.deskrun run --root $Root --log-file $Root\logs\desk-daily.log" 'PT1M' 5 'Paper accounts: daily signals'
Add-Task 'PradoLab Desk Fast' "-m pradolab.xs.deskfast run --root $Root --log-file $Root\logs\desk-fast.log" 'PT2M' 5 'Paper accounts: hourly models and events'
# Half an hour later: its day of decisions and that of Desk Daily (4 GB) should not be worked out at the same time.
Add-Task 'PradoLab Desk Tradfi' "-m pradolab.xs.tradfi run --root $Root --log-file $Root\logs\desk-tradfi.log" 'PT30M' 30 'Paper accounts: stocks, metals, energy, currencies'

Get-ScheduledTask -TaskName 'PradoLab Desk*' | Format-Table TaskName, State -AutoSize
