# Registers the training runner (pradolab\xs\trainer.py) as the Windows scheduled task 'PradoLab Train', from a worktree that
# stays at one commit, e.g.:
#   powershell -File scripts\install_train.ps1 -Python <ml-venv>\Scripts\pythonw.exe
# Needs the python of requirements-ml.txt. It starts at 04:30 every day and again every 15 minutes, which only does something if it
# is not running: that brings a dead one back. The program itself keeps the night and the US releases free.
# -AtBoot starts it with Windows, before anyone signs in (S4U, no stored password); that needs an elevated PowerShell.
# Stop it with `Stop-ScheduledTask 'PradoLab Train'`: its job ends with it and goes on from its saved files at the next start.
param(
    [Parameter(Mandatory)][string]$Python,
    [string]$Root = 'E:\tgdata',
    [switch]$AtBoot
)
$ErrorActionPreference = 'Stop'
$repo = Split-Path $PSScriptRoot -Parent
if (-not (Test-Path $Python)) { throw "missing $Python" }
if (git -C $repo status --porcelain -- pradolab) { throw "uncommitted changes in $repo\pradolab: the trainer would wait forever" }

$daily = New-ScheduledTaskTrigger -Daily -At '04:30'
$daily.Repetition = (New-ScheduledTaskTrigger -Once -At '04:30' -RepetitionInterval (New-TimeSpan -Minutes 15) `
    -RepetitionDuration (New-TimeSpan -Days 1)).Repetition
$triggers = @($daily)
$user = "$env:USERDOMAIN\$env:USERNAME"
if ($AtBoot) {
    $triggers += New-ScheduledTaskTrigger -AtStartup
    $principal = New-ScheduledTaskPrincipal -UserId $user -LogonType S4U -RunLevel Limited
} else {
    $principal = New-ScheduledTaskPrincipal -UserId $user -LogonType Interactive -RunLevel Limited
}
$action = New-ScheduledTaskAction -Execute $Python -WorkingDirectory $repo `
    -Argument "-m pradolab.xs.trainer run --root `"$Root`" --log-file `"$Root\logs\train.log`""
$settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -StartWhenAvailable `
    -MultipleInstances IgnoreNew -ExecutionTimeLimit ([TimeSpan]::Zero)
Register-ScheduledTask -TaskName 'PradoLab Train' -Action $action -Trigger $triggers -Settings $settings -Principal $principal -Force | Out-Null
Start-ScheduledTask -TaskName 'PradoLab Train'
Write-Output "'PradoLab Train' runs from $repo"
