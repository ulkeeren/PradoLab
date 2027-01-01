//! Binance's public USD-M data: three websockets, a little REST, the clock and the latency. It has no key.
//!
//! Marks (`@markPrice`, every 3 s) come for held symbols, books (`@depth20@100ms`) and trades (`@aggTrade`) only while an order
//! or a /ws client needs them: the live recorder shares this line.
use std::collections::{BTreeSet, HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, LazyLock, Mutex, MutexGuard};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use futures_util::{SinkExt, StreamExt};
use serde::Deserialize;
use serde_json::{Value, json};
use std::borrow::Cow;
use tokio::sync::{Notify, broadcast, watch};
use tokio::time::{interval, sleep, timeout};
use tokio_tungstenite::tungstenite::Message;

use crate::core::*;
use crate::engine::{Engine, HOUR_MS};
use crate::store::log;

const REST: &str = "https://fapi.binance.com";
const ORDERS: &str = "ws-fapi.binance.com:443"; // where a real order would go
const STREAMS: [&str; 3] = ["wss://fstream.binance.com/public/stream", "wss://fstream.binance.com/market/stream",
                            "wss://fstream.binance.com/market/stream"];
const KINDS: [&str; 3] = ["depth20@100ms", "aggTrade", "markPrice"];
pub const CHANNELS: [&str; 3] = ["book", "trade", "mark"]; // the same order everywhere
const WEIGHT: u32 = 600; // a minute, of the 2400 this IP address has
const SILENT: Duration = Duration::from_secs(45); // we ping every 15 s
const PUBLISH_MS: i64 = 120_000; // a settlement (on the full hour) can be looked up by then
pub const DEFAULT_ORDER_MS: i64 = 145;

/// A message for /ws clients: channel, symbol, JSON.
pub type Live = Arc<(usize, Sym, String)>;

pub struct Shared {
    engine: Mutex<Engine>,
    pub started: i64,
    offset: AtomicI64, // the exchange's clock minus ours, ms
    pub measured: AtomicBool,
    pub ready: AtomicBool, // the order rules are known
    pub save: Notify,
    pub pump: Notify,
    pub stop: watch::Sender<bool>,
    pub durable: watch::Sender<(u64, u64)>, // version and seq of the last commit
    pub clients: Mutex<HashMap<(usize, Sym), u32>>,
    pub live: broadcast::Sender<Live>,
    pub feed: FeedStats,
    pub rest: Rest,
}

#[derive(Default)]
pub struct FeedStats {
    pub connected: [AtomicBool; 3],
    pub reconnects: AtomicU64,
    pub bytes: AtomicU64,
    pub last_ms: AtomicI64,
    pub lag: Mutex<VecDeque<i64>>,
}

impl Shared {
    pub fn new(engine: Engine) -> Result<Shared, String> {
        Ok(Shared { engine: Mutex::new(engine), started: local_ms(), offset: AtomicI64::new(0), measured: AtomicBool::new(false),
                    ready: AtomicBool::new(false), save: Notify::new(), pump: Notify::new(), stop: watch::Sender::new(false),
                    durable: watch::Sender::new((0, 0)), clients: Default::default(), live: broadcast::Sender::new(8192),
                    feed: Default::default(), rest: Rest::new()? })
    }

    /// Epoch ms on the exchange's clock.
    pub fn now(&self) -> i64 {
        local_ms() + self.offset.load(Relaxed)
    }

    pub fn engine(&self) -> MutexGuard<'_, Engine> {
        self.engine.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Runs `f` on the engine and wakes whoever has work after it.
    pub fn with<T>(&self, f: impl FnOnce(&mut Engine) -> T) -> T {
        let mut e = self.engine();
        let before = e.version;
        let out = f(&mut e);
        if e.version != before {
            self.save.notify_one();
            self.pump.notify_one();
        }
        out
    }
}

/// Epoch ms of this PC, without the steps Windows corrects its clock with: 3.7 s at once every day, and until the next
/// measurement the exchange's clock would be off by that much (TG-107).
pub fn local_ms() -> i64 {
    static START: LazyLock<(i64, Instant)> =
        LazyLock::new(|| (SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_millis() as i64), Instant::now()));
    START.0 + START.1.elapsed().as_millis() as i64
}

// --- REST ----------------------------------------------------------------------------------------------------------------------

pub struct Rest {
    http: reqwest::Client,
    used: Mutex<VecDeque<(Instant, u32)>>,
    blocked: Mutex<Option<Instant>>, // until when the exchange told us to wait
}

impl Rest {
    fn new() -> Result<Rest, String> {
        let http = reqwest::Client::builder().user_agent("rest-client/1.0").timeout(Duration::from_secs(15)).build().map_err(|e| e.to_string())?;
        Ok(Rest { http, used: Default::default(), blocked: Default::default() })
    }

    /// How long this request must wait for our own share of the weight and for the exchange's back-off; zero: go.
    fn wait(&self, weight: u32) -> Duration {
        let now = Instant::now();
        if let Some(t) = *self.blocked.lock().unwrap() && t > now {
            return t - now;
        }
        let mut used = self.used.lock().unwrap();
        while used.front().is_some_and(|u| now - u.0 > Duration::from_secs(60)) {
            used.pop_front();
        }
        if used.iter().map(|u| u.1).sum::<u32>() + weight > WEIGHT {
            return Duration::from_millis(500);
        }
        used.push_back((now, weight));
        Duration::ZERO
    }

    pub async fn get<T: serde::de::DeserializeOwned>(&self, path: &str, weight: u32) -> Result<T, String> {
        let mut resets = 0; // the exchange's front resets a new connection now and then
        let r = loop {
            let w = self.wait(weight);
            if !w.is_zero() {
                sleep(w).await;
                continue;
            }
            match self.http.get(format!("{REST}{path}")).send().await {
                Ok(r) => break r,
                Err(e) if resets == 2 || e.is_timeout() => return Err(why(&e)),
                Err(_) => resets += 1,
            }
            sleep(Duration::from_millis(200 * resets)).await;
        };
        let head = |k: &str| r.headers().get(k).and_then(|v| v.to_str().ok()?.parse::<u64>().ok());
        let (status, used) = (r.status().as_u16(), head("x-mbx-used-weight-1m").unwrap_or(0));
        if status == 429 || status == 418 || used > 1_800 { // the recorder and the paper services use the same address
            let s = if used > 1_800 && status == 200 { 30 } else { head("retry-after").unwrap_or(60) };
            log(&format!("REST answered {status} with weight {used}: waiting {s} s"));
            *self.blocked.lock().unwrap() = Some(Instant::now() + Duration::from_secs(s));
        }
        let body = r.bytes().await.map_err(|e| why(&e))?;
        if status != 200 {
            return Err(format!("{path}: {status} {}", String::from_utf8_lossy(&body[..body.len().min(200)])));
        }
        serde_json::from_slice(&body).map_err(|e| format!("{path}: {e}"))
    }
}

/// The error with its causes: reqwest's own text only says that a request failed.
fn why(e: &dyn std::error::Error) -> String {
    let causes = std::iter::successors(e.source(), |e| e.source()).map(|c| format!(": {c}")).collect::<String>();
    format!("{e}{causes}")
}

#[derive(Deserialize)]
struct Premium {
    symbol: String,
    #[serde(rename = "markPrice")]
    mark: String,
    #[serde(rename = "lastFundingRate")]
    rate: String,
    #[serde(rename = "nextFundingTime")]
    next: i64,
    time: i64,
}

fn float(s: &str) -> f64 {
    s.parse().unwrap_or(0.0)
}

fn quoted(s: Sym) -> String { // some symbols have Chinese names
    s.name().bytes().map(|b| if b.is_ascii_alphanumeric() { (b as char).to_string() } else { format!("%{b:02X}") }).collect()
}

/// Fetches the marks of these symbols: one by one while that is less data than all of them at once.
pub async fn fetch_marks(sh: &Shared, syms: &[Sym]) -> Result<(), String> {
    let rows: Vec<Premium> = if syms.len() > 8 {
        sh.rest.get("/fapi/v1/premiumIndex", 10).await?
    } else {
        let paths: Vec<String> = syms.iter().map(|&s| format!("/fapi/v1/premiumIndex?symbol={}", quoted(s))).collect();
        futures_util::future::try_join_all(paths.iter().map(|p| sh.rest.get(p, 1))).await?
    };
    sh.with(|e| {
        for r in rows {
            if let Some(s) = Sym::find(&r.symbol).filter(|s| syms.contains(s)) {
                e.on_mark(s, Mark { mark: float(&r.mark), rate: float(&r.rate), next_funding: r.next, time: r.time });
            }
        }
    });
    Ok(())
}

async fn fetch_depth(sh: &Shared, s: Sym, limit: u32) -> Result<(), String> {
    let path = format!("/fapi/v1/depth?symbol={}&limit={limit}", quoted(s));
    let raw: Box<serde_json::value::RawValue> = sh.rest.get(&path, if limit > 100 { 10 } else { 5 }).await?;
    let b = serde_json::from_str::<Depth>(raw.get()).map_err(|e| e.to_string())?.book(limit);
    log(&format!("{} REST book of {limit} levels at {}: {:?}/{:?}", s.name(), b.time, b.bids.first(), b.asks.first()));
    sh.with(|e| e.on_depth(s, b));
    Ok(())
}

async fn fetch_rules(sh: &Shared, root: &Path) -> Result<usize, String> {
    let info: Value = sh.rest.get("/fapi/v1/exchangeInfo", 1).await?;
    let mut rules = vec![];
    for s in info["symbols"].as_array().ok_or("exchangeInfo has no symbols")?.iter().filter(|s| s["status"] == "TRADING") {
        let of = |kind: &str, key: &str| s["filters"].as_array()?.iter().find(|f| f["filterType"] == kind)?[key].as_str().map(str::to_owned);
        let rule = || Some(Rule { step: Step::parse(&of("LOT_SIZE", "stepSize")?)?, tick: Step::parse(&of("PRICE_FILTER", "tickSize")?)?,
                                  min_qty: float(&of("LOT_SIZE", "minQty")?), min_notional: float(&of("MIN_NOTIONAL", "notional").unwrap_or_default()) });
        if let (Some(name), Some(r)) = (s["symbol"].as_str(), rule()) {
            rules.push((Sym::new(name), r));
        }
    }
    let n = rules.len();
    if Sym::find("BTCUSDT").is_none_or(|b| !rules.iter().any(|r| r.0 == b)) {
        return Err("exchangeInfo has no trading BTCUSDT".into()); // a broken answer must not look like a mass delisting
    }
    let tiers = brackets(root);
    let now = sh.now();
    sh.with(|e| {
        tiers.into_iter().for_each(|(k, t)| e.coins.at(Sym::new(&k)).tiers = t);
        e.set_rules(rules, now);
    });
    sh.ready.store(true, Relaxed);
    Ok(n)
}

/// The newest snapshot of pradolab.record.futures.
fn brackets(root: &Path) -> HashMap<String, Vec<Tier>> {
    let dir = root.join("futures").join("exchange=binance_futures");
    let mut files: Vec<PathBuf> = std::fs::read_dir(dir).into_iter().flatten().flatten().map(|f| f.path())
        .filter(|p| p.file_name().is_some_and(|n| n.to_string_lossy().starts_with("brackets-"))).collect();
    files.sort();
    let read = files.last().and_then(|p| serde_json::from_slice(&std::fs::read(p).ok()?).ok());
    if read.is_none() {
        log("no margin tiers under ROOT/futures: every symbol gets a maintenance margin of 2.5%");
    }
    read.unwrap_or_default()
}

/// The settlements missed in a gap, at their real rates; until then those symbols do not trade.
async fn catch_up(sh: &Shared) {
    loop {
        let missed = sh.engine().missed();
        if missed.is_empty() {
            return;
        }
        let wait = PUBLISH_MS - sh.now() % HOUR_MS;
        if wait > 0 {
            sleep(Duration::from_millis(wait as u64)).await;
        }
        for (s, from) in missed {
            // shortcut: the first 1000 settlements (41 days at one an hour)
            match sh.rest.get::<Vec<Value>>(&format!("/fapi/v1/fundingRate?symbol={}&startTime={from}&limit=1000", quoted(s)), 1).await {
                Ok(rows) => {
                    let mut rows: Vec<(i64, f64, Option<f64>)> = rows.iter().filter_map(|r| {
                        let mark = float(r["markPrice"].as_str().unwrap_or(""));
                        Some((r["fundingTime"].as_i64()? / 60_000 * 60_000, float(r["fundingRate"].as_str()?), (mark > 0.0).then_some(mark)))
                    }).collect();
                    rows.sort_by_key(|r| r.0);
                    log(&format!("{}: {} settlements since {from}", s.name(), rows.len()));
                    sh.with(|e| e.settled(s, &rows));
                }
                Err(e) => log(&format!("missed funding of {} not available, trying again: {e}", s.name())),
            }
            sleep(Duration::from_millis(700)).await; // 500 of these in 5 minutes are allowed
        }
        sleep(Duration::from_secs(3)).await;
    }
}

// --- clock and latency ------------------------------------------------------------------------------------------------------------

async fn measure(sh: &Shared) -> Result<(), String> {
    let mut best = (i64::MAX, 0);
    for _ in 0..5 {
        let t0 = local_ms();
        let v: Value = sh.rest.get("/fapi/v1/time", 1).await?;
        let rtt = local_ms() - t0;
        best = best.min((rtt, v["serverTime"].as_i64().ok_or("no serverTime")? - t0 - rtt / 2));
    }
    sh.offset.store(best.1, Relaxed);
    let addr = tokio::net::lookup_host(ORDERS).await.map_err(|e| e.to_string())?.find(|a| a.is_ipv4()).ok_or("no address")?;
    let mut rtt = vec![];
    for _ in 0..7 {
        let t = Instant::now();
        if let Ok(Ok(_)) = timeout(Duration::from_secs(5), tokio::net::TcpStream::connect(addr)).await {
            rtt.push(t.elapsed().as_secs_f64() * 1e3);
        }
    }
    rtt.sort_by(f64::total_cmp);
    let ms = *rtt.get(rtt.len() / 2).ok_or("the order host does not answer")? / 2.0;
    sh.engine().order_ms = ms.round() as i64;
    sh.measured.store(true, Relaxed);
    log(&format!("order latency {ms:.1} ms one way ({:.0} to {:.0} ms there and back), our clock is {} ms behind", rtt[0], rtt[rtt.len() - 1], best.1));
    Ok(())
}

// --- websockets --------------------------------------------------------------------------------------------------------------------

#[derive(Deserialize)]
struct Envelope<T> {
    data: T,
}

#[derive(Deserialize)]
struct Depth<'a> {
    #[serde(borrow, default)]
    s: Cow<'a, str>,
    #[serde(rename = "E")]
    time: i64,
    #[serde(borrow, alias = "b")]
    bids: Vec<[Cow<'a, str>; 2]>,
    #[serde(borrow, alias = "a")]
    asks: Vec<[Cow<'a, str>; 2]>,
}

impl Depth<'_> {
    fn book(&self, limit: u32) -> Book {
        let side = |l: &[[Cow<str>; 2]]| l.iter().map(|[p, q]| [float(p), float(q)]).collect();
        Book { time: self.time, limit, bids: side(&self.bids), asks: side(&self.asks) }
    }
}

#[derive(Deserialize)]
struct Trade<'a> {
    #[serde(borrow)]
    s: Cow<'a, str>,
    #[serde(rename = "E")]
    event: i64,
    #[serde(borrow)]
    p: Cow<'a, str>,
    #[serde(borrow)]
    q: Cow<'a, str>,
    #[serde(rename = "T")]
    time: i64,
    m: bool,
}

#[derive(Deserialize)]
struct MarkMsg<'a> {
    #[serde(borrow)]
    s: Cow<'a, str>,
    #[serde(rename = "E")]
    time: i64,
    #[serde(borrow)]
    p: Cow<'a, str>,
    #[serde(borrow)]
    r: Cow<'a, str>,
    #[serde(rename = "T")]
    next: i64,
}

/// One message of connection `k`. Err: not data, but an answer to a subscription.
fn handle(sh: &Shared, k: usize, text: &str) -> Result<(), String> {
    let (local, odd) = (local_ms(), |_| text.chars().take(300).collect::<String>());
    let wanted = |s: Sym| sh.clients.lock().unwrap().contains_key(&(k, s));
    let tell = |s: Sym, time: i64, mut v: Value| {
        (v["channel"], v["symbol"], v["time"], v["local"]) = (CHANNELS[k].into(), s.name().into(), time.into(), local.into());
        let _ = sh.live.send(Arc::new((k, s, v.to_string())));
    };
    let time = match k {
        0 => {
            let d = serde_json::from_str::<Envelope<Depth>>(text).map_err(odd)?.data;
            let (s, b) = (Sym::find(&d.s).ok_or("unknown symbol")?, d.book(20));
            if wanted(s) {
                tell(s, b.time, json!({"bids": b.bids, "asks": b.asks}));
            }
            sh.with(|e| e.on_book(s, b));
            d.time
        }
        1 => {
            let d = serde_json::from_str::<Envelope<Trade>>(text).map_err(odd)?.data;
            let (s, p, q) = (Sym::find(&d.s).ok_or("unknown symbol")?, float(&d.p), float(&d.q));
            if wanted(s) {
                tell(s, d.time, json!({"price": p, "qty": q, "buyer_maker": d.m}));
            }
            if p > 0.0 && q > 0.0 {
                sh.with(|e| e.on_trade(s, p, q, d.time));
            }
            d.event
        }
        _ => {
            let d = serde_json::from_str::<Envelope<MarkMsg>>(text).map_err(odd)?.data;
            let (s, m) = (Sym::find(&d.s).ok_or("unknown symbol")?, Mark { mark: float(&d.p), rate: float(&d.r), next_funding: d.next, time: d.time });
            if wanted(s) {
                tell(s, m.time, json!({"mark": m.mark, "rate": m.rate, "next_funding": m.next_funding}));
            }
            if m.mark > 0.0 {
                sh.with(|e| e.on_mark(s, m));
            }
            d.time
        }
    };
    sh.feed.last_ms.store(sh.now(), Relaxed);
    let mut lag = sh.feed.lag.lock().unwrap();
    if lag.len() >= 1_000 {
        lag.pop_front();
    }
    lag.push_back(local + sh.offset.load(Relaxed) - time);
    Ok(())
}

/// Keeps connection `k` open with the streams of `want`, changed on the live connection.
async fn stream(sh: Arc<Shared>, k: usize, mut want: watch::Receiver<BTreeSet<Sym>>) {
    let mut backoff = 1;
    loop {
        let why = match timeout(Duration::from_secs(15), tokio_tungstenite::connect_async(STREAMS[k])).await {
            Ok(Ok((ws, _))) => {
                sh.feed.connected[k].store(true, Relaxed);
                backoff = 1;
                session(&sh, k, ws, &mut want).await
            }
            Ok(Err(e)) => e.to_string(),
            Err(_) => "no answer in 15 s".into(),
        };
        sh.feed.connected[k].store(false, Relaxed);
        sh.feed.reconnects.fetch_add(1, Relaxed);
        log(&format!("{} stream dropped: {why}; again in {backoff} s", CHANNELS[k]));
        sleep(Duration::from_secs(backoff)).await;
        backoff = (backoff * 2).min(30);
    }
}

type Ws = tokio_tungstenite::WebSocketStream<tokio_tungstenite::MaybeTlsStream<tokio::net::TcpStream>>;

async fn session(sh: &Shared, k: usize, mut ws: Ws, want: &mut watch::Receiver<BTreeSet<Sym>>) -> String {
    let (mut have, mut id) = (BTreeSet::new(), 0);
    let (mut last, mut said) = (Instant::now(), Instant::now());
    let (mut beat, mut sync) = (interval(Duration::from_secs(15)), interval(Duration::from_millis(150)));
    loop {
        tokio::select! {
            m = ws.next() => {
                last = Instant::now();
                match m {
                    Some(Ok(Message::Text(t))) => {
                        sh.feed.bytes.fetch_add(t.len() as u64, Relaxed);
                        if let Err(t) = handle(sh, k, &t) && !t.starts_with("{\"result\":null") {
                            log(&format!("{} stream said {t}", CHANNELS[k]));
                        }
                    }
                    Some(Ok(Message::Close(_))) | None => return "closed by the exchange".into(),
                    Some(Ok(_)) => {}
                    Some(Err(e)) => return e.to_string(),
                }
                continue;
            }
            _ = beat.tick() => {
                if last.elapsed() > SILENT {
                    return "silent".into();
                }
                if let Err(e) = ws.send(Message::Ping(Default::default())).await {
                    return e.to_string();
                }
            }
            _ = want.changed() => {}
            _ = sync.tick() => {}
        }
        if said.elapsed() < Duration::from_millis(120) && id > 0 { // at most 10 messages a second
            continue;
        }
        let target = want.borrow_and_update().clone();
        let add: Vec<Sym> = target.difference(&have).take(200).copied().collect();
        let (method, syms) = if add.is_empty() { ("UNSUBSCRIBE", have.difference(&target).take(200).copied().collect()) } else { ("SUBSCRIBE", add) };
        if syms.is_empty() {
            continue;
        }
        (id, said) = (id + 1, Instant::now());
        let params: Vec<String> = syms.iter().map(|s| format!("{}@{}", s.name().to_lowercase(), KINDS[k])).collect();
        if let Err(e) = ws.send(Message::text(json!({"method": method, "params": params, "id": id}).to_string())).await {
            return e.to_string();
        }
        for s in syms {
            if !have.remove(&s) {
                have.insert(s);
            }
        }
    }
}

// --- the tasks ----------------------------------------------------------------------------------------------------------------------

/// Starts everything that talks to the exchange.
pub fn start(sh: &Arc<Shared>, root: PathBuf) {
    let sets: Vec<watch::Sender<BTreeSet<Sym>>> = (0..3).map(|_| watch::Sender::new(BTreeSet::new())).collect();
    for (k, set) in sets.iter().enumerate() {
        tokio::spawn(stream(sh.clone(), k, set.subscribe()));
    }
    let s = sh.clone();
    tokio::spawn(async move {
        loop {
            let ok = measure(&s).await.map_err(|e| log(&format!("clock and latency not measured: {e}"))).is_ok();
            sleep(Duration::from_secs(if ok { 600 } else { 15 })).await;
        }
    });
    let s = sh.clone();
    tokio::spawn(async move {
        loop {
            let ok = match fetch_rules(&s, &root).await {
                Ok(n) => (log(&format!("order rules of {n} symbols")), true).1,
                Err(e) => (log(&format!("no order rules: {e}")), false).1,
            };
            sleep(Duration::from_secs(if ok { 3_600 } else { 10 })).await;
        }
    });
    tokio::spawn(pump(sh.clone(), sets));
}

/// Tells the streams what is needed and runs the engine's clock.
async fn pump(sh: Arc<Shared>, sets: Vec<watch::Sender<BTreeSet<Sym>>>) {
    let (mut every, mut second, catching) = (interval(Duration::from_millis(100)), 0, Arc::new(AtomicBool::new(false)));
    loop {
        tokio::select! { _ = every.tick() => {}, _ = sh.pump.notified() => {} }
        let now = sh.now();
        let mut e = sh.engine();
        let (before, w) = (e.version, e.wanted(now));
        let mut need = [w.books, w.trades, w.marks];
        let depths = e.depth_wanted(now, &need[0]);
        if now / 1000 != second {
            second = now / 1000;
            e.tick(now);
        }
        let (changed, missed) = (e.version != before, !e.missed().is_empty());
        drop(e);
        if changed {
            sh.save.notify_one();
        }
        need[2].extend(Sym::find("BTCUSDT")); // always one stream: it shows that the feed is alive
        for &(k, s) in sh.clients.lock().unwrap().keys() {
            need[k].insert(s);
        }
        for (set, n) in sets.iter().zip(need) {
            set.send_if_modified(|old| *old != n && { *old = n; true });
        }
        for (s, limit) in depths {
            let sh = sh.clone();
            tokio::spawn(async move {
                if let Err(e) = fetch_depth(&sh, s, limit).await {
                    log(&format!("no REST book: {e}"));
                }
            });
        }
        if missed && !catching.swap(true, Relaxed) {
            let (sh, c) = (sh.clone(), catching.clone());
            tokio::spawn(async move {
                catch_up(&sh).await;
                c.store(false, Relaxed);
            });
        }
    }
}
