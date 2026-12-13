# Feed health monitoring (TG-48): log tail (9102), Prometheus (9090), Grafana (3000), all on 127.0.0.1 only.
#   powershell -ExecutionPolicy Bypass -File monitoring\start.ps1         # start (stops a running copy first)
#   powershell -ExecutionPolicy Bypass -File monitoring\start.ps1 -Stop   # stop
# Telegram: put  $env:TELEGRAM_BOT_TOKEN = '...'; $env:TELEGRAM_CHAT_ID = '...'  in E:\monitoring\telegram.ps1.
# Programs live in $Root; their data in $Data on the internal SSD, off the USB disk the recorder writes to.
param(
    [switch]$Stop,
    [string]$Root = 'E:\monitoring',
    [string]$Data = (Join-Path $env:LOCALAPPDATA 'pradolab-monitoring'),
    [string]$Logs = 'E:\tgdata\logs',
    [string]$Python = 'C:\Python314\pythonw.exe'
)
$ErrorActionPreference = 'Stop'
$pids = Join-Path $Data 'pids'
New-Item -ItemType Directory -Force $pids, (Join-Path $Data 'logs') | Out-Null

foreach ($f in Get-ChildItem $pids -Filter *.pid) {
    $p = Get-Content $f.FullName
    taskkill /T /F /PID $p 2>&1 | Out-Null  # /T: Grafana's plugin processes too
    if ($LASTEXITCODE -eq 0) { Write-Output "stopped $($f.BaseName) (pid $p)" }
    Remove-Item $f.FullName
}
if ($Stop) { return }

function Start-Part($name, $exe, $argList, $dir) {
    $p = Start-Process -FilePath $exe -ArgumentList $argList -WorkingDirectory $dir -WindowStyle Hidden -PassThru `
        -RedirectStandardError (Join-Path $Data "logs\$name.log") -RedirectStandardOutput (Join-Path $Data "logs\$name.out")
    Set-Content (Join-Path $pids "$name.pid") $p.Id
    Write-Output "started $name (pid $($p.Id))"
}

$repo = Split-Path $PSScriptRoot
Start-Part 'logtail' $Python @('-m', 'monitoring.logtail', '--logs', $Logs, '--addr', '127.0.0.1:9102') $repo

$prom = Join-Path $Root 'prometheus-3.17.0.windows-amd64'
Start-Part 'prometheus' (Join-Path $prom 'prometheus.exe') @(
    "--config.file=`"$PSScriptRoot\prometheus.yml`"", "--storage.tsdb.path=`"$Data\prometheus-data`"",
    '--storage.tsdb.retention.time=5y', '--web.listen-address=127.0.0.1:9090') $prom

# Grafana's provisioning is rebuilt from the repo on every start; the Telegram file only when its secrets are set.
$prov = Join-Path $Data 'grafana-provisioning'
if (Test-Path $prov) { Remove-Item -Recurse -Force $prov }
Copy-Item -Recurse (Join-Path $PSScriptRoot 'grafana\provisioning') $prov
New-Item -ItemType Directory -Force (Join-Path $prov 'plugins') | Out-Null  # Grafana logs an error without it
$tg = Join-Path $Root 'telegram.ps1'
if (Test-Path $tg) { . $tg }
if ($env:TELEGRAM_BOT_TOKEN -and $env:TELEGRAM_CHAT_ID) {
    Copy-Item (Join-Path $PSScriptRoot 'grafana\telegram.yaml') (Join-Path $prov 'alerting\telegram.yaml')
    Write-Output 'Telegram alerts on'
}
$env:PRADOLAB_MONITORING = $PSScriptRoot
$env:GF_SERVER_HTTP_ADDR = '127.0.0.1'
$env:GF_SERVER_HTTP_PORT = '3000'
$env:GF_PATHS_DATA = Join-Path $Data 'grafana-data'
$env:GF_PATHS_LOGS = Join-Path $Data 'grafana-data\log'
$env:GF_PATHS_PLUGINS = Join-Path $Data 'grafana-data\plugins'
$env:GF_DATABASE_WAL = 'true'                    # SQLite write-ahead log: far fewer fsyncs
$env:GF_PATHS_PROVISIONING = $prov
$env:GF_AUTH_ANONYMOUS_ENABLED = 'true'          # read-only viewing without a login; editing needs the admin login
$env:GF_AUTH_ANONYMOUS_ORG_ROLE = 'Viewer'
$env:GF_DASHBOARDS_DEFAULT_HOME_DASHBOARD_PATH = Join-Path $PSScriptRoot 'grafana\dashboards\feed-health.json'
$env:GF_ANALYTICS_REPORTING_ENABLED = 'false'    # no usage reports or update checks to grafana.com
$env:GF_ANALYTICS_CHECK_FOR_UPDATES = 'false'
$env:GF_ANALYTICS_CHECK_FOR_PLUGIN_UPDATES = 'false'
$env:GF_NEWS_NEWS_FEED_ENABLED = 'false'
$env:GF_PLUGINS_PREINSTALL_DISABLED = 'true'     # else Grafana downloads 7 app plugins from grafana.com on first start
# Only Prometheus is used; each other bundled data source is a ~40 MB process and slows the start by minutes.
$env:GF_PLUGINS_DISABLE_PLUGINS = 'cloudwatch,elasticsearch,grafana-azure-monitor-datasource,grafana-pyroscope-datasource,' +
    'influxdb,jaeger,loki,mssql,mysql,opentsdb,stackdriver,tempo,zipkin,grafana-postgresql-datasource'
$graf = Join-Path $Root 'grafana-13.4.0'
Start-Part 'grafana' (Join-Path $graf 'bin\grafana.exe') @('server', "--homepath=`"$graf`"") $graf

Write-Output 'Grafana: http://127.0.0.1:3000  Prometheus: http://127.0.0.1:9090'
