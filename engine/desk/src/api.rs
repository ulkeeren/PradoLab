//! The HTTP and WebSocket side of engine/desk/PROTOCOL.md, for programs on this PC only.
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::Ordering::Relaxed;
use std::time::Duration;

use axum::Router;
use axum::body::Bytes;
use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::extract::{DefaultBodyLimit, Path, Query, Request, State};
use axum::http::{HeaderMap, StatusCode, header};
use axum::middleware::{Next, from_fn};
use axum::response::{IntoResponse, Response};
use axum::routing::{delete, get, post, put};
use serde::Deserialize;
use serde::de::DeserializeOwned;
use serde_json::{Value, json};
use tokio::sync::broadcast::error::RecvError;
use tokio::time::timeout;

use crate::core::Sym;
use crate::engine::{Bad, NewAccount, NewOrder, Target};
use crate::net::{CHANNELS, Shared, fetch_marks};
use crate::store;

const BODY: usize = 16 << 20; // 1000 accounts with 500 weights each
const CLIENT_SYMBOLS: usize = 100; // books and trades one /ws client may ask for: the recorder shares the line

#[derive(Clone)]
struct App {
    sh: Arc<Shared>,
    dir: PathBuf,
}

struct Oops(Bad);
type Answer = Result<Response, Oops>;

impl IntoResponse for Oops {
    fn into_response(self) -> Response {
        let code = StatusCode::from_u16(self.0.0).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
        (code, axum::Json(json!({"error": self.0.1}))).into_response()
    }
}

impl From<Bad> for Oops {
    fn from(b: Bad) -> Oops {
        Oops(b)
    }
}

fn raw(body: Vec<u8>) -> Response {
    ([(header::CONTENT_TYPE, "application/json")], body).into_response()
}

fn ok(v: Value) -> Answer {
    Ok(raw(v.to_string().into_bytes()))
}

fn body<T: DeserializeOwned>(b: &[u8]) -> Result<T, Oops> {
    serde_json::from_slice(b).map_err(|e| Oops((400, e.to_string())))
}

pub fn router(sh: Arc<Shared>, dir: PathBuf) -> Router {
    Router::new()
        .route("/health", get(health))
        .route("/accounts", get(accounts))
        .route("/accounts/{name}", put(put_account).get(account))
        .route("/accounts/{name}/orders/{id}", delete(cancel))
        .route("/targets", post(targets))
        .route("/orders", post(order))
        .route("/fills", get(|a, q| rows(a, q, 0)))
        .route("/events", get(|a, q| rows(a, q, 1)))
        .route("/marks", get(marks))
        .route("/ws", get(ws))
        .route("/stop", post(stop))
        .fallback(|| async { Oops((404, "no such call, see engine/desk/PROTOCOL.md".into())) })
        .layer(DefaultBodyLimit::max(BODY))
        .layer(from_fn(local_only))
        .with_state(App { sh, dir })
}

/// A web page can make a browser call 127.0.0.1, also under its own name (DNS rebinding): both show in these headers.
async fn local_only(req: Request, next: Next) -> Response {
    if is_local(req.headers()) { next.run(req).await } else { Oops((403, "for programs on this PC only".into())).into_response() }
}

fn is_local(h: &HeaderMap) -> bool {
    let local = |host: &str| matches!(host.rsplit_once(':').map_or(host, |(name, _)| name), "127.0.0.1" | "localhost");
    let text = |k| h.get(k).map(|v| v.to_str().unwrap_or("?"));
    text(header::HOST).is_some_and(local)
        && text(header::ORIGIN).is_none_or(|o| o.strip_prefix("http://").is_some_and(local))
}

/// Waits until everything up to `version` is on the disk: only then may the caller rely on it.
async fn saved(sh: &Shared, version: u64) -> Result<(), Oops> {
    let mut d = sh.durable.subscribe();
    match timeout(Duration::from_secs(20), d.wait_for(|d| d.0 >= version)).await {
        Ok(Ok(_)) => Ok(()),
        _ => Err(Oops((500, "taken, but not on the disk yet: see desk.log, and send it again with the same id".into()))),
    }
}

fn ready(sh: &Shared) -> Result<(), Oops> {
    if sh.ready.load(Relaxed) { Ok(()) } else { Err(Oops((409, "the exchange's order rules are not loaded yet, try again".into()))) }
}

async fn health(State(a): State<App>) -> Answer {
    let (sh, f) = (&a.sh, &a.sh.feed);
    let mut lag: Vec<i64> = f.lag.lock().unwrap().iter().copied().collect();
    lag.sort();
    let at = |p: usize| lag.get((lag.len() * p / 100).min(lag.len().saturating_sub(1)));
    let mut e = sh.engine();
    let now = sh.now();
    ok(json!({"now": now, "started": sh.started, "accounts": e.accounts.len(), "symbols": e.wanted(now).marks.len(),
              "feed": {"connected": f.connected.iter().all(|c| c.load(Relaxed)), "last_ms": f.last_ms.load(Relaxed), "lag_p50": at(50),
                       "lag_p99": at(99), "reconnects": f.reconnects.load(Relaxed), "bytes": f.bytes.load(Relaxed)},
              "latency": {"order_ms": e.order_ms, "measured": sh.measured.load(Relaxed)}, "pending": e.pending()}))
}

async fn put_account(State(a): State<App>, Path(name): Path<String>, b: Bytes) -> Answer {
    let (new, now) = (body::<NewAccount>(&b)?, a.sh.now());
    let v = a.sh.with(|e| e.put(&name, new, now).map(|_| e.version))?;
    saved(&a.sh, v).await?;
    account(State(a), Path(name)).await
}

async fn accounts(State(a): State<App>) -> Answer {
    Ok(raw(a.sh.engine().list()))
}

async fn account(State(a): State<App>, Path(name): Path<String>) -> Answer {
    let v = a.sh.engine().detail(&name);
    v.map_or(Err(Oops((404, format!("no account {name}")))), ok)
}

async fn targets(State(a): State<App>, b: Bytes) -> Answer {
    #[derive(Deserialize)]
    struct Batch {
        batch: Vec<Target>,
    }
    let (sent, batch) = (a.sh.now(), body::<Batch>(&b)?.batch);
    ready(&a.sh)?;
    let trades = || batch.iter().filter(|t| !t.hold);
    let names = trades().flat_map(|t| t.weights.iter().filter(|w| *w.1 != 0.0).map(|w| w.0.as_str()));
    let need = a.sh.engine().unmarked(names, trades().map(|t| t.account.as_str()), sent);
    if !need.is_empty() && let Err(e) = fetch_marks(&a.sh, &need).await {
        store::log(&format!("marks for a decision not available: {e}")); // it is refused below, account by account
    }
    let now = a.sh.now();
    let (answer, v) = a.sh.with(|e| (e.targets(batch, sent, now), e.version));
    saved(&a.sh, v).await?;
    ok(json!(answer))
}

async fn order(State(a): State<App>, b: Bytes) -> Answer {
    let (sent, r) = (a.sh.now(), body::<NewOrder>(&b)?);
    ready(&a.sh)?;
    let need = a.sh.engine().unmarked([&*r.symbol].into_iter(), [&*r.account].into_iter(), sent);
    if !need.is_empty() {
        fetch_marks(&a.sh, &need).await.map_err(|e| Oops((409, format!("no fresh mark price, send it again: {e}"))))?;
    }
    let (id, now) = (r.id.clone(), a.sh.now());
    let (new, v) = a.sh.with(|e| e.order(r, sent, now).map(|new| (new, e.version)))?;
    saved(&a.sh, v).await?;
    ok(json!({"id": id, "status": if new { "accepted" } else { "duplicate" }}))
}

async fn cancel(State(a): State<App>, Path((name, id)): Path<(String, String)>) -> Answer {
    let now = a.sh.now();
    let (at, v) = a.sh.with(|e| e.cancel(&name, &id, now).map(|at| (at, e.version)))?;
    saved(&a.sh, v).await?;
    ok(json!({"id": id, "cancel_ms": at}))
}

#[derive(Deserialize)]
struct Page {
    after: Option<i64>,
    limit: Option<usize>,
}

async fn rows(State(a): State<App>, Query(p): Query<Page>, log: usize) -> Answer {
    let (path, before) = (a.dir.join(store::LOGS[log]), a.sh.durable.borrow().1);
    let read = move || store::rows(&path, p.after.unwrap_or(-1), before, p.limit.unwrap_or(500).min(10_000));
    match tokio::task::spawn_blocking(read).await {
        Ok(Ok(b)) => Ok(raw(b)),
        e => Err(Oops((500, format!("the log cannot be read: {e:?}")))),
    }
}

async fn marks(State(a): State<App>) -> Answer {
    ok(json!(a.sh.engine().marks()))
}

async fn stop(State(a): State<App>) -> Answer {
    a.sh.stop.send_replace(true);
    ok(json!({"stopping": true}))
}

// --- /ws ----------------------------------------------------------------------------------------------------------------------------

async fn ws(State(a): State<App>, up: WebSocketUpgrade) -> Response {
    up.max_message_size(1 << 16).on_upgrade(move |s| async move {
        let mut subs = vec![];
        client(&a.sh, s, &mut subs).await;
        subscribe(&a.sh, &mut subs, vec![]);
    })
}

/// Replaces what this client listens to.
fn subscribe(sh: &Shared, old: &mut Vec<(usize, Sym)>, new: Vec<(usize, Sym)>) {
    let mut c = sh.clients.lock().unwrap();
    new.iter().for_each(|&k| *c.entry(k).or_default() += 1);
    for k in std::mem::replace(old, new) {
        let n = c.entry(k).or_default();
        *n = n.saturating_sub(1);
        if *n == 0 {
            c.remove(&k);
        }
    }
    drop(c);
    sh.pump.notify_one();
}

fn wish(sh: &Shared, text: &str) -> Result<Vec<(usize, Sym)>, String> {
    #[derive(Deserialize)]
    struct Wish {
        symbols: Vec<String>,
        channels: Vec<String>,
    }
    let w: Wish = serde_json::from_str(text).map_err(|e| e.to_string())?;
    let (e, mut out) = (sh.engine(), std::collections::BTreeSet::new());
    for c in &w.channels {
        let k = CHANNELS.iter().position(|x| x == c).ok_or(format!("channels are {}", CHANNELS.join(", ")))?;
        for s in &w.symbols {
            out.insert((k, e.listed(s).ok_or(format!("{s} does not trade at the exchange now"))?));
        }
    }
    if out.iter().filter(|(k, _)| *k < 2).count() > CLIENT_SYMBOLS {
        return Err(format!("at most {CLIENT_SYMBOLS} books and trade streams for one client"));
    }
    Ok(out.into_iter().collect())
}

async fn client(sh: &Shared, mut ws: WebSocket, subs: &mut Vec<(usize, Sym)>) {
    let mut live = sh.live.subscribe();
    loop {
        let say = tokio::select! {
            m = live.recv() => match m {
                Ok(m) if subs.contains(&(m.0, m.1)) => m.2.clone(),
                Ok(_) => continue,
                Err(RecvError::Lagged(n)) => json!({"error": format!("too slow: {n} messages dropped")}).to_string(),
                Err(RecvError::Closed) => return,
            },
            m = ws.recv() => match m {
                Some(Ok(Message::Text(t))) => match wish(sh, &t) {
                    Ok(new) => {
                        subscribe(sh, subs, new);
                        continue;
                    }
                    Err(e) => json!({"error": e}).to_string(),
                },
                Some(Ok(Message::Close(_)) | Err(_)) | None => return,
                Some(Ok(_)) => continue,
            },
        };
        if !matches!(timeout(Duration::from_secs(5), ws.send(Message::text(say))).await, Ok(Ok(()))) {
            return;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_this_pc_is_served() {
        let h = |host: &str, origin: Option<&str>| {
            let mut m = HeaderMap::new();
            m.insert(header::HOST, host.parse().unwrap());
            origin.map(|o| m.insert(header::ORIGIN, o.parse().unwrap()));
            is_local(&m)
        };
        assert!(h("127.0.0.1:8071", None) && h("localhost:8071", Some("http://localhost:3000")));
        assert!(!h("evil.example:8071", None) && !h("127.0.0.1.evil.example", None) && !is_local(&HeaderMap::new()));
        assert!(!h("127.0.0.1:8071", Some("https://evil.example")) && !h("127.0.0.1:8071", Some("null")));
    }
}
