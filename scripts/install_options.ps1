# Registers the options recorder (gofeed\options.go, TG-99) as the Windows scheduled task 'PradoLab Options' of the current user.
# It starts at logon and is looked after every five minutes: a second copy never starts, a dead one comes back.
#   cd gofeed; go build -o tgoptions.exe .; cd ..      (once, and after a change: stop the task first)
#   powershell -ExecutionPolicy Bypass -File scripts\install_options.ps1 [-Exe path\tgoptions.exe] [-Root E:\tgdata] [-AtBoot]
#   -AtBoot: at boot, whether or not anyone signs in, as in install_tasks.ps1; needs an elevated (admin) PowerShell
# Stop it with `Disable-ScheduledTask 'PradoLab Options'; Stop-ScheduledTask 'PradoLab Options'`.
param([string]$Exe, [string]$Root = 'E:\tgdata', [switch]$AtBoot)
$ErrorActionPreference = 'Stop'
if (-not $Exe) { $Exe = Join-Path (Split-Path -Parent $PSScriptRoot) 'gofeed\tgoptions.exe' }
if (-not (Test-Path $Exe)) { throw "$Exe not found: build it first" }
$pyw  = Join-Path (Split-Path -Parent (Get-Command python).Source) 'pythonw.exe'
$user = "$env:USERDOMAIN\$env:USERNAME"
$principal = New-ScheduledTaskPrincipal -UserId $user -LogonType $(if ($AtBoot) { 'S4U' } else { 'Interactive' }) -RunLevel Limited
$settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -StartWhenAvailable -MultipleInstances IgnoreNew `
            -ExecutionTimeLimit ([TimeSpan]::Zero)
$start = if ($AtBoot) { New-ScheduledTaskTrigger -AtStartup } else { New-ScheduledTaskTrigger -AtLogOn -User $user }
$start.Delay = 'PT30S'
$again = New-ScheduledTaskTrigger -Once -At (Get-Date).AddMinutes(5) -RepetitionInterval (New-TimeSpan -Minutes 5)
# A console program: pythonw starts it without a window and holds its standard input, so that it ends when the task is stopped.
$run = "-c `"import subprocess,sys;sys.exit(subprocess.Popen([r'$Exe','options','--root',r'$Root','--log-file',r'$Root\logs\options.log','--with-parent']," +
       "stdin=subprocess.PIPE,creationflags=0x08000000).wait())`""
$action = New-ScheduledTaskAction -Execute $pyw -Argument $run -WorkingDirectory (Split-Path -Parent $Exe)
Register-ScheduledTask -TaskName 'PradoLab Options' -Action $action -Trigger $start, $again -Settings $settings -Principal $principal `
    -Description "All Binance options every five minutes ($Root)" -Force | Out-Null
Start-ScheduledTask -TaskName 'PradoLab Options'
Get-ScheduledTask -TaskName 'PradoLab Options' | Format-Table TaskName, State -AutoSize
