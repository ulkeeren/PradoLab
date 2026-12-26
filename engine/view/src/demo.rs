//! Made-up accounts that answer like desk, as JSON, so that the view can be tried without it. Nothing here is a result.
use std::collections::VecDeque;
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::{Value, json};

use crate::feed::Get;

const HOUR: i64 = 3_600_000;
const COINS: [(&str, f64); 10] = [
    ("BTCUSDT", 97_250.0), ("ETHUSDT", 3_412.5), ("SOLUSDT", 188.4), ("SPYUSDT", 612.3), ("QQQUSDT", 541.8),
    ("XAUUSDT", 2_655.0), ("CLUSDT", 71.2), ("EURUSDUSDT", 1.0425), ("DOGEUSDT", 0.3214), ("1000PEPEUSDT", 0.0189),
];
/// group, target regime of its gated twins, model, strategies
const GROUPS: [(&str, Option<&str>, &str, &[&str]); 9] = [
    ("trend", Some("trend"), "rule", &["supertrend", "tsmom", "turtle", "ewmac", "ichimoku", "parabolic_sar"]),
    ("meanrev", Some("neutral"), "rule", &["connors_rsi2", "bollinger_revert", "residual_mr", "kalman", "halflife"]),
    ("xgboost", Some("trend"), "xgboost", &["ml_horizon", "ml_sector", "pooled_rank", "combo_daily"]),
    ("long_only", Some("bull"), "rule", &["donchian_ensemble", "golden_cross", "faber_sma10"]),
    ("short_only", Some("bear"), "rule", &["young_short", "two_speed_short"]),
    ("factor", None, "rule", &["carry", "momentum", "bab", "value", "ivol"]),
    ("ridge", None, "ridge", &["ml_horizon_r", "ml_sector_r"]),
    ("events", None, "rule", &["news_60m", "news_5m", "opening_range", "london_breakout"]),
    ("tradfi", Some("trend"), "rule", &["trend12", "fastslow", "cusum3"]),
];

struct Rng(u64);

impl Rng {
    fn unit(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }

    /// About normal, standard deviation 1.
    fn normal(&mut self) -> f64 {
        (0..12).map(|_| self.unit()).sum::<f64>() - 6.0
    }

    fn below(&mut self, n: usize) -> usize {
        (self.unit() * n as f64) as usize
    }
}

struct World {
    rng: Rng,
    start: i64,
    now: i64,
    accounts: Vec<Value>,
    curves: Vec<Vec<f64>>,
    fills: VecDeque<Value>,
    events: VecDeque<Value>,
    seq: i64,
}

impl World {
    fn new(n: usize, now: i64) -> World {
        let start = now - now % HOUR - 120 * HOUR;
        let mut w = World { rng: Rng(7), start, now, accounts: vec![], curves: vec![], fills: VecDeque::new(), events: VecDeque::new(), seq: 0 };
        for i in 0.. {
            let (group, gate, model, names) = GROUPS[i % GROUPS.len()];
            let (round, kind) = (i / GROUPS.len(), names.len());
            let name = format!("{}:v={}", names[round % kind], round / kind);
            for regime in [None].into_iter().chain(gate.map(Some)) {
                if w.accounts.len() == n {
                    for _ in 0..40 {
                        w.step();
                    }
                    return w;
                }
                let name = regime.map_or(name.clone(), |r| format!("{name}@{r}"));
                let mut equity = 10_000.0;
                w.curves.push((0..=120).map(|_| { let was = equity; equity *= 1.0 + 0.003 * w.rng.normal(); was }).collect());
                w.accounts.push(json!({
                    "name": name, "group": group, "strategy": names[round % kind], "params": {"v": round / kind}, "model": model,
                    "regime": regime, "active": regime.map(|r| r != "neutral" && r != "bear"), "state": 1, "created": start,
                    "decided_ms": now - now % (24 * HOUR) + HOUR, "error": null, "balance": 10_000.0, "fees": 0.0, "funding": 0.0,
                    "delay": 0.0, "spread": 0.0, "slippage": 0.0, "fills": 0, "orders": 0, "positions": w.rng.below(30), "gross": 0.4 + 0.6 * w.rng.unit(),
                    "net": w.rng.unit() - 0.5,
                }));
            }
        }
        unreachable!()
    }

    /// A second goes by: prices move a little, somebody trades.
    fn step(&mut self) {
        self.now += 1000;
        for i in 0..self.accounts.len() {
            let last = self.curves[i].last_mut().unwrap();
            *last *= 1.0 + 0.00005 * self.rng.normal();
            let (equity, curve) = (*last, &self.curves[i]);
            let mut top = f64::MIN;
            let dd = curve.iter().map(|&e| { top = top.max(e); 1.0 - e / top }).fold(0.0, f64::max);
            let a = &mut self.accounts[i];
            a["equity"] = json!(equity);
            a["pnl"] = json!(equity - 10_000.0);
            a["pnl_day"] = json!(equity - curve[curve.len() - 12]);
            a["ret"] = json!(equity / 10_000.0 - 1.0);
            a["max_dd"] = json!(dd);
        }
        for _ in 0..1 + self.rng.below(5) {
            let i = self.rng.below(self.accounts.len());
            let (symbol, mid) = COINS[self.rng.below(COINS.len())];
            let buy = self.rng.unit() < 0.5;
            let worth = 50.0 + 400.0 * self.rng.unit();
            let price = mid * (1.0 + 0.004 * self.rng.normal());
            let cost = [5.0, 0.4 * self.rng.normal(), 0.2 + 0.8 * self.rng.unit(), 0.3 * self.rng.unit()].map(|bp| bp * worth / 1e4);
            let a = &mut self.accounts[i];
            for (k, c) in ["fees", "delay", "spread", "slippage"].iter().zip(cost) {
                a[*k] = json!(a[*k].as_f64().unwrap() + c);
            }
            self.seq += 1;
            self.fills.push_back(json!({
                "seq": self.seq, "time": self.now, "account": a["name"], "symbol": symbol, "side": if buy { "BUY" } else { "SELL" },
                "qty": worth / price, "price": price, "fee": cost[0], "maker": false, "delay": cost[1], "spread": cost[2],
                "slippage": cost[3], "realized": 0.0, "decided_ms": self.now - 300, "order_id": self.seq,
            }));
        }
        if self.rng.unit() < 0.3 {
            let i = self.rng.below(self.accounts.len());
            let (kind, text) = [("decision", "12 işlem, 3 pozisyon kapandı"), ("funding", "BTCUSDT 0.0100%, 0.42 USDT ödendi"),
                                ("reject", "DOGEUSDT: en küçük emir değerinin altında"), ("expired", "ETHUSDT LIMIT 3390.0")][self.rng.below(4)];
            self.seq += 1;
            self.events.push_back(json!({"seq": self.seq, "time": self.now, "account": self.accounts[i]["name"], "kind": kind, "text": text}));
        }
        for q in [&mut self.fills, &mut self.events] {
            while q.len() > 2000 {
                q.pop_front();
            }
        }
    }

    fn account(&mut self, name: &str) -> Result<String, String> {
        let i = self.accounts.iter().position(|a| a["name"] == name).ok_or("404: böyle bir hesap yok")?;
        let mut rng = Rng(i as u64 + 99);
        let mut a = self.accounts[i].clone();
        let equity = a["equity"].as_f64().unwrap();
        let positions = COINS.iter().take(a["positions"].as_u64().unwrap() as usize).map(|&(symbol, mid)| {
            let (weight, entry) = (0.3 * (rng.unit() - 0.5), mid * (1.0 + 0.03 * rng.normal()));
            let qty = weight * equity / mid;
            json!({"symbol": symbol, "qty": qty, "entry": entry, "mark": mid, "upnl": qty * (mid - entry), "weight": weight,
                   "liquidation": if weight > 0.0 { mid * 0.35 } else { mid * 2.4 }})
        }).collect::<Vec<_>>();
        a["positions"] = json!(positions);
        a["orders"] = json!([{"id": "tp", "symbol": "ETHUSDT", "side": "SELL", "type": "TAKE_PROFIT_MARKET", "quantity": 0.05, "stop_price": 3600.0}]);
        a["recent"] = self.fills.iter().filter(|f| f["account"] == name).cloned().collect();
        a["equity_hourly"] = self.curves[i].iter().enumerate().map(|(h, e)| json!([self.start + h as i64 * HOUR, e])).collect();
        Ok(a.to_string())
    }
}

/// `n` accounts as desk would show them at `now` ms; 0: at a fixed time, for the tests.
pub fn get(n: usize, now: i64) -> Get {
    let mut w = World::new(n, if now == 0 { 1_798_291_800_000 } else { now });
    Box::new(move |path| {
        let (path, query) = path.split_once('?').unwrap_or((path, ""));
        let ask = |key: &str| query.split('&').find_map(|p| p.strip_prefix(key)?.strip_prefix('=')?.parse::<i64>().ok());
        let after = |rows: &VecDeque<Value>| {
            let rows = rows.iter().filter(|r| r["seq"].as_i64() > ask("after"));
            json!(rows.take(ask("limit").unwrap_or(500) as usize).collect::<Vec<_>>()).to_string()
        };
        match path {
            "/health" => {
                w.step();
                Ok(json!({"now": w.now, "started": w.start, "accounts": n, "symbols": COINS.len(), "pending": 0,
                          "feed": {"connected": true, "last_ms": w.now, "lag_p50": 134.0, "lag_p99": 171.0, "reconnects": 0},
                          "latency": {"order_ms": 146.0, "measured": true}}).to_string())
            }
            "/accounts" => Ok(serde_json::to_string(&w.accounts).unwrap()),
            "/fills" => Ok(after(&w.fills)),
            "/events" => Ok(after(&w.events)),
            _ => w.account(path.strip_prefix("/accounts/").ok_or("404: böyle bir adres yok")?),
        }
    })
}

pub fn now() -> i64 {
    SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_millis() as i64
}
