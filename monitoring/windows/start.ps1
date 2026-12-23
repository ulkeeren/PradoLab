# Feed health dashboard on this PC until the Raspberry Pi takes over (TG-48): log tail (9102), Prometheus (9090) and
# Grafana (3000), all on 127.0.0.1 only. Programs and data in E:\monitoring; prometheus.yml, the dashboard and the
# alert rules are the Pi's. Stops a running copy first. Nothing starts at logon.
#   powershell -ExecutionPolicy Bypass -File monitoring\windows\start.ps1
#   powershell -ExecutionPolicy Bypass -File monitoring\windows\stop.ps1
# The first start loads E:\monitoring\history.om.gz (python -m monitoring.history) into Prometheus: a few minutes.
param(
    [switch]$Stop,
    [string]$Root = 'E:\monitoring',
    [string]$Logs = 'E:\tgdata\logs',
    [string]$Python = 'C:\Python314\pythonw.exe'
)
$ErrorActionPreference = 'Stop'
$mon = Split-Path $PSScriptRoot
$pids = Join-Path $Root 'pids'
New-Item -ItemType Directory -Force $pids, (Join-Path $Root 'logs') | Out-Null

# A pid file holds the pid and the start time: after a reboot the pid may belong to another program, even the recorder.
foreach ($f in Get-ChildItem $pids -Filter *.pid) {
    $id, $started = Get-Content $f.FullName
    $p = Get-Process -Id $id -ErrorAction SilentlyContinue
    if ($p -and $p.StartTime.ToFileTimeUtc() -eq [long]$started) {
        Get-CimInstance Win32_Process -Filter "ParentProcessId = $id" |
            ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }  # Grafana's plugin
        Stop-Process -Id $id -Force
        Write-Output "stopped $($f.BaseName) (pid $id)"
    }
    Remove-Item $f.FullName
}
if ($Stop) { return }

function Start-Part($name, $exe, $argList, $dir) {
    $p = Start-Process -FilePath $exe -ArgumentList $argList -WorkingDirectory $dir -WindowStyle Hidden -PassThru `
        -RedirectStandardError (Join-Path $Root "logs\$name.log") -RedirectStandardOutput (Join-Path $Root "logs\$name.out")
    Set-Content (Join-Path $pids "$name.pid") @($p.Id, $p.StartTime.ToFileTimeUtc())
    Write-Output "started $name (pid $($p.Id))"
}

Start-Part 'logtail' $Python @('-m', 'monitoring.logtail', '--logs', $Logs, '--netprobe', (Join-Path $Logs 'netprobe.csv'),
    '--macro-root', (Split-Path $Logs), '--addr', '127.0.0.1:9102') (Split-Path $mon)

$prom = Join-Path $Root 'prometheus-3.17.0.windows-amd64'
$data = Join-Path $Root 'prometheus-data'
$hist = Join-Path $Root 'history.om.gz'
$marker = Join-Path $data 'pradolab-history-loaded'
if ((Test-Path $hist) -and -not (Test-Path $marker)) {
    Write-Output 'loading the history into Prometheus (a few minutes)'
    $om = Join-Path $env:TEMP 'pradolab-history.om'  # promtool reads plain text; the SSD, not the recorder's disk
    $in = [IO.File]::OpenRead($hist)
    $gz = New-Object IO.Compression.GZipStream($in, [IO.Compression.CompressionMode]::Decompress)
    $out = [IO.File]::Create($om)
    $gz.CopyTo($out); $out.Close(); $gz.Close(); $in.Close()
    New-Item -ItemType Directory -Force $data | Out-Null
    & (Join-Path $prom 'promtool.exe') tsdb create-blocks-from openmetrics --max-block-duration=24h $om $data | Out-Null
    if ($LASTEXITCODE -ne 0) { throw 'promtool could not load the history' }
    Remove-Item $om
    New-Item -ItemType File $marker | Out-Null
}
# Macro announcements (TG-54) since the last start become dashboard markers; the log tail shows new ones live.
$mmark = Join-Path $data 'pradolab-macro-loaded'  # epoch seconds up to which they are loaded
New-Item -ItemType Directory -Force $data | Out-Null
$mom = Join-Path $env:TEMP 'pradolab-macro.om'
$now = [DateTimeOffset]::UtcNow.ToUnixTimeSeconds()
$margs = @('-m', 'monitoring.macro', '--root', "`"$(Split-Path $Logs)`"", '--before', $now, '--out', "`"$mom`"")
if (Test-Path $mmark) { $margs += @('--after', (Get-Content $mmark)) }
if (Test-Path $mom) { Remove-Item $mom }
$p = Start-Process -FilePath $Python -ArgumentList $margs -WorkingDirectory (Split-Path $mon) -Wait -PassThru -WindowStyle Hidden
$ok = $p.ExitCode -eq 0
if ($ok -and (Test-Path $mom)) {
    & (Join-Path $prom 'promtool.exe') tsdb create-blocks-from openmetrics --max-block-duration=24h $mom $data | Out-Null
    $ok = $LASTEXITCODE -eq 0
    Remove-Item $mom
}
if ($ok) { Set-Content $mmark $now } else { Write-Warning 'macro markers not loaded; the next start tries again' }
$cfg = Join-Path $Root 'prometheus.yml'
(Get-Content (Join-Path $mon 'prometheus.yml')) -replace 'PC_IP', '127.0.0.1' | Set-Content -Encoding ascii $cfg
Start-Part 'prometheus' (Join-Path $prom 'prometheus.exe') @(
    "--config.file=`"$cfg`"", "--storage.tsdb.path=`"$data`"",
    '--storage.tsdb.retention.time=5y', '--web.listen-address=127.0.0.1:9090') $prom

$prov = Join-Path $Root 'grafana-provisioning'  # rebuilt from the repo on every start
if (Test-Path $prov) { Remove-Item -Recurse -Force $prov }
Copy-Item -Recurse (Join-Path $mon 'grafana\provisioning') $prov
New-Item -ItemType Directory -Force (Join-Path $prov 'plugins') | Out-Null  # Grafana logs an error without it
$env:PRADOLAB_MONITORING = $mon
$env:GF_SERVER_HTTP_ADDR = '127.0.0.1'
$env:GF_SERVER_HTTP_PORT = '3000'
$env:GF_PATHS_DATA = Join-Path $Root 'grafana-data'
$env:GF_PATHS_LOGS = Join-Path $Root 'grafana-data\log'
$env:GF_PATHS_PLUGINS = Join-Path $Root 'grafana-data\plugins'
$env:GF_PATHS_PROVISIONING = $prov
$env:GF_DATABASE_WAL = 'true'                    # SQLite write-ahead log: far fewer fsyncs on the recorder's disk
$env:GF_AUTH_ANONYMOUS_ENABLED = 'true'          # read-only viewing without a login; editing needs the admin login
$env:GF_AUTH_ANONYMOUS_ORG_ROLE = 'Viewer'
$env:GF_DASHBOARDS_DEFAULT_HOME_DASHBOARD_PATH = Join-Path $mon 'grafana\dashboards\feed-health.json'
$env:GF_ANALYTICS_REPORTING_ENABLED = 'false'    # no usage reports, update checks, news or plugin downloads
$env:GF_ANALYTICS_CHECK_FOR_UPDATES = 'false'
$env:GF_ANALYTICS_CHECK_FOR_PLUGIN_UPDATES = 'false'
$env:GF_NEWS_NEWS_FEED_ENABLED = 'false'
$env:GF_PLUGINS_PREINSTALL_DISABLED = 'true'
# Only Prometheus is used; every other bundled data source is a ~40 MB process and slows the start by minutes.
$env:GF_PLUGINS_DISABLE_PLUGINS = 'cloudwatch,elasticsearch,grafana-azure-monitor-datasource,grafana-pyroscope-datasource,' +
    'influxdb,jaeger,loki,mssql,mysql,opentsdb,stackdriver,tempo,zipkin,grafana-postgresql-datasource'
$graf = Join-Path $Root 'grafana-13.4.0'
Start-Part 'grafana' (Join-Path $graf 'bin\grafana.exe') @('server', "--homepath=`"$graf`"") $graf

Write-Output 'Grafana: http://127.0.0.1:3000'
