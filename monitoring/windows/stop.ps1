# Stops what monitoring\windows\start.ps1 started (TG-48).
& (Join-Path $PSScriptRoot 'start.ps1') -Stop @args
