#!/usr/bin/env bash
# Feed health monitoring on the Raspberry Pi (Raspberry Pi OS / Debian, arm64), TG-48: Prometheus (127.0.0.1:9090)
# scraping the PC, Grafana (port 3000, home network), the healthchecks.io watchdog, and the history if
# history.om.gz sits next to this script. Safe to run again after changing config.env.
#   cp config.env.example config.env && nano config.env && sudo bash install.sh
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
MON=$(dirname "$HERE")
[ "$(id -u)" = 0 ] || { echo "run it with sudo" >&2; exit 1; }
[ -f "$HERE/config.env" ] || { echo "missing $HERE/config.env: copy config.env.example and fill it in" >&2; exit 1; }

install -d -m 755 /etc/pradolab
tr -d '\r' < "$HERE/config.env" > /etc/pradolab/config.env  # edited on Windows: drop CRLF
chmod 600 /etc/pradolab/config.env
set -a; . /etc/pradolab/config.env; set +a
[[ "${PC_IP:-}" =~ ^[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+$ ]] || { echo "PC_IP must be the PC's LAN IPv4 address" >&2; exit 1; }

rm -rf /opt/pradolab-monitoring
install -d -m 755 /opt/pradolab-monitoring
cp -r "$MON/grafana" "$HERE/watchdog.py" /opt/pradolab-monitoring/

# Prometheus from Debian; 5 years of retention (a few MB a month), reachable from the Pi only
apt-get update
apt-get install -y --no-install-recommends prometheus gpg wget
sed "s/PC_IP/$PC_IP/g" "$MON/prometheus.yml" | tr -d '\r' > /etc/prometheus/prometheus.yml
promtool check config /etc/prometheus/prometheus.yml
echo 'ARGS="--storage.tsdb.path=/var/lib/prometheus/metrics2 --storage.tsdb.retention.time=5y --web.listen-address=127.0.0.1:9090"' \
    > /etc/default/prometheus
if [ -f "$HERE/history.om.gz" ] && [ ! -e /var/lib/prometheus/pradolab-history-loaded ]; then
    echo "loading the history (a few minutes)"
    systemctl stop prometheus
    tmp=$(mktemp -d -p /var/tmp)
    gunzip -c "$HERE/history.om.gz" > "$tmp/history.om"
    promtool tsdb create-blocks-from openmetrics --max-block-duration=24h "$tmp/history.om" /var/lib/prometheus/metrics2
    chown -R prometheus:prometheus /var/lib/prometheus/metrics2
    rm -rf "$tmp"
    touch /var/lib/prometheus/pradolab-history-loaded
fi
systemctl enable prometheus
systemctl restart prometheus

# Grafana from its official apt repository
install -d -m 755 /etc/apt/keyrings
wget -qO- https://apt.grafana.com/gpg.key | gpg --dearmor --yes -o /etc/apt/keyrings/grafana.gpg
echo "deb [signed-by=/etc/apt/keyrings/grafana.gpg] https://apt.grafana.com stable main" > /etc/apt/sources.list.d/grafana.list
apt-get update
apt-get install -y grafana
P=/etc/grafana/provisioning
install -d "$P/datasources" "$P/dashboards" "$P/alerting"
cp "$MON/grafana/provisioning/datasources/prometheus.yaml" "$P/datasources/pradolab.yaml"
cp "$MON/grafana/provisioning/dashboards/pradolab.yaml" "$P/dashboards/pradolab.yaml"
cp "$MON/grafana/provisioning/alerting/rules.yaml" "$P/alerting/pradolab-rules.yaml"
if [ -n "${TELEGRAM_BOT_TOKEN:-}" ] && [ -n "${TELEGRAM_CHAT_ID:-}" ]; then
    cp "$MON/grafana/telegram.yaml" "$P/alerting/pradolab-telegram.yaml"
    echo "Telegram alerts on"
else
    rm -f "$P/alerting/pradolab-telegram.yaml"
fi
install -d /etc/systemd/system/grafana-server.service.d
cat > /etc/systemd/system/grafana-server.service.d/pradolab.conf <<'EOF'
[Service]
# The Telegram token and chat id for telegram.yaml
EnvironmentFile=/etc/pradolab/config.env
Environment=PRADOLAB_MONITORING=/opt/pradolab-monitoring
Environment=GF_DASHBOARDS_DEFAULT_HOME_DASHBOARD_PATH=/opt/pradolab-monitoring/grafana/dashboards/feed-health.json
# Read-only viewing without a login; editing needs the admin login
Environment=GF_AUTH_ANONYMOUS_ENABLED=true
Environment=GF_AUTH_ANONYMOUS_ORG_ROLE=Viewer
# No usage reports, update checks, news or plugin downloads
Environment=GF_ANALYTICS_REPORTING_ENABLED=false
Environment=GF_ANALYTICS_CHECK_FOR_UPDATES=false
Environment=GF_ANALYTICS_CHECK_FOR_PLUGIN_UPDATES=false
Environment=GF_NEWS_NEWS_FEED_ENABLED=false
Environment=GF_PLUGINS_PREINSTALL_DISABLED=true
# Only Prometheus is used; every other bundled data source is a ~40 MB process
Environment=GF_PLUGINS_DISABLE_PLUGINS=cloudwatch,elasticsearch,grafana-azure-monitor-datasource,grafana-pyroscope-datasource,influxdb,jaeger,loki,mssql,mysql,opentsdb,stackdriver,tempo,zipkin,grafana-postgresql-datasource
Environment=GF_DATABASE_WAL=true
EOF
systemctl daemon-reload
systemctl enable grafana-server
systemctl restart grafana-server

# healthchecks.io watchdog, every minute
cat > /etc/systemd/system/pradolab-watchdog.service <<'EOF'
[Unit]
Description=Ping healthchecks.io while the PC's recorder is alive (TG-48)
After=network-online.target prometheus.service
[Service]
Type=oneshot
DynamicUser=yes
EnvironmentFile=/etc/pradolab/config.env
ExecStart=/usr/bin/python3 /opt/pradolab-monitoring/watchdog.py
EOF
cat > /etc/systemd/system/pradolab-watchdog.timer <<'EOF'
[Unit]
Description=Run pradolab-watchdog every minute
[Timer]
OnBootSec=2min
OnUnitActiveSec=1min
AccuracySec=5s
[Install]
WantedBy=timers.target
EOF
systemctl daemon-reload
if [ -n "${HEALTHCHECKS_URL:-}" ]; then
    systemctl enable --now pradolab-watchdog.timer
else
    systemctl disable --now pradolab-watchdog.timer 2>/dev/null || true
    echo "HEALTHCHECKS_URL is empty: watchdog off"
fi

for _ in $(seq 30); do wget -qO /dev/null http://127.0.0.1:9090/-/ready && break; sleep 2; done
sleep 10  # two scrapes
wget -qO- http://127.0.0.1:9090/api/v1/targets | python3 -c '
import json, sys
for t in json.load(sys.stdin)["data"]["activeTargets"]:
    print(t["labels"]["job"], t["scrapeUrl"], t["health"], t.get("lastError", ""))'
echo "Grafana: http://$(hostname -I | awk '{print $1}'):3000  (first login admin/admin: change it)"
