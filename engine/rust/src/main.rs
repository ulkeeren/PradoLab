//! rusteng: the Rust engine of the TG-42 language comparison; same hot path as cmd/goeng (see its header).
//!     rusteng [md-url] [api-url]
use hmac::{Hmac, Mac};
use sha2::Sha256;
use std::io::Write;
use std::net::TcpStream;
use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::Arc;
use std::time::Instant;
use tungstenite::protocol::Role;
use tungstenite::{client, Message, WebSocket};

const API_KEY: &str = "benchkey"; // the mock's test credentials
const SECRET: &[u8] = b"benchsecret";
const SCALE: i64 = 100_000_000; // prices and quantities in 1e-8 units
const QTY: i64 = 100_000; // 0.001 BTC
const MAX_POS: i64 = 5 * QTY;
const MAX_NOTIONAL: i64 = 1_000 * SCALE;

struct Engine {
    api: WebSocket<TcpStream>,
    mac: Hmac<Sha256>,
    prev_mid: i64,
    reserved: Arc<AtomicI64>,
    next_id: i64,
    order: Vec<u8>,
    query: Vec<u8>,
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let md_url = args.get(1).map_or("ws://127.0.0.1:9100/stream", |s| s.as_str());
    let api_url = args.get(2).map_or("ws://127.0.0.1:9100/ws-api", |s| s.as_str());

    let mut md = dial(md_url);
    let api = dial(api_url);
    // a second handle on the order socket reads the acks on its own thread; the hot path only writes
    let mut ack_ws = WebSocket::from_raw_socket(api.get_ref().try_clone().unwrap(), Role::Client, None);
    let reserved = Arc::new(AtomicI64::new(0));
    let r2 = reserved.clone();
    std::thread::spawn(move || {
        while let Ok(msg) = ack_ws.read() {
            let b = msg.into_data();
            if contains(&b, br#""status":"EXPIRED""#) {
                // an unfilled IOC gives its reservation back; the clientOrderId starts with its side
                if contains(&b, br#""clientOrderId":"B"#) {
                    r2.fetch_sub(QTY, Ordering::SeqCst);
                } else if contains(&b, br#""clientOrderId":"S"#) {
                    r2.fetch_add(QTY, Ordering::SeqCst);
                }
            }
        }
    });

    let mut e = Engine {
        api,
        mac: Hmac::<Sha256>::new_from_slice(SECRET).unwrap(),
        prev_mid: 0,
        reserved,
        next_id: 0,
        order: Vec::with_capacity(512),
        query: Vec::with_capacity(256),
    };
    let mut lat: Vec<u64> = Vec::with_capacity(1 << 20);
    loop {
        let msg = match md.read() {
            Ok(Message::Text(t)) => t,
            Ok(_) => continue,
            Err(_) => break, // the mock closes the stream when it is done
        };
        let t0 = Instant::now();
        if e.on_tick(msg.as_bytes()) {
            lat.push(t0.elapsed().as_nanos() as u64);
        }
    }
    report(&mut lat);
}

impl Engine {
    fn on_tick(&mut self, msg: &[u8]) -> bool {
        let (Some(bid), Some(ask)) = (field(msg, br#""b":""#), field(msg, br#""a":""#)) else { return false };
        let mid = bid + ask; // twice the mid; only its direction matters
        let prev = self.prev_mid;
        self.prev_mid = mid;
        if prev == 0 || mid == prev {
            return false;
        }
        let (side, px, signed) = if mid > prev { ("BUY", ask, QTY) } else { ("SELL", bid, -QTY) };
        let r = self.reserved.load(Ordering::SeqCst) + signed;
        if r > MAX_POS || r < -MAX_POS || px * QTY / SCALE > MAX_NOTIONAL {
            return false; // risk: would breach the position or notional limit
        }
        self.reserved.fetch_add(signed, Ordering::SeqCst);
        self.send(side, px);
        true
    }

    fn send(&mut self, side: &str, px: i64) {
        self.next_id += 1;
        let ts = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_millis() as i64;
        let id = self.next_id;
        let s0 = side.as_bytes()[0] as char;
        // signature payload: every param but the signature, sorted by key, as a query string
        let q = &mut self.query;
        q.clear();
        let _ = write!(q, "apiKey={API_KEY}&newClientOrderId={s0}{id}&price=");
        fixed(q, px);
        q.extend_from_slice(b"&quantity=");
        fixed(q, QTY);
        let _ = write!(q, "&side={side}&symbol=BTCUSDT&timeInForce=IOC&timestamp={ts}&type=LIMIT");
        self.mac.update(q);
        let sum = self.mac.finalize_reset().into_bytes();

        let o = &mut self.order;
        o.clear();
        let _ = write!(o, r#"{{"id":"{id}","method":"order.place","params":{{"apiKey":"{API_KEY}","newClientOrderId":"{s0}{id}","price":""#);
        fixed(o, px);
        o.extend_from_slice(br#"","quantity":""#);
        fixed(o, QTY);
        let _ = write!(o, r#"","side":"{side}","symbol":"BTCUSDT","timeInForce":"IOC","timestamp":{ts},"type":"LIMIT","signature":""#);
        const HEX: &[u8; 16] = b"0123456789abcdef";
        for b in sum.iter() {
            o.push(HEX[(b >> 4) as usize]);
            o.push(HEX[(b & 15) as usize]);
        }
        o.extend_from_slice(br#""}}"#);
        // tungstenite owns the frame payload, so one copy here (Go's gorilla copies into its write buffer too)
        let text = unsafe { std::str::from_utf8_unchecked(o) }.to_owned();
        self.api.send(Message::text(text)).expect("send order");
    }
}

/// The decimal string after `key` (e.g. `"b":"97000.10"`) in 1e-8 units.
fn field(msg: &[u8], key: &[u8]) -> Option<i64> {
    let i = msg.windows(key.len()).position(|w| w == key)? + key.len();
    let (mut v, mut frac, mut dot) = (0i64, 0, false);
    for &c in &msg[i..] {
        match c {
            b'0'..=b'9' => {
                v = v * 10 + (c - b'0') as i64;
                if dot {
                    frac += 1;
                }
            }
            b'.' => dot = true,
            b'"' => {
                for _ in frac..8 {
                    v *= 10;
                }
                return Some(v);
            }
            _ => return None,
        }
    }
    None
}

/// 1e-8 units as a decimal with the trailing zeros cut ("97000.1", "0.001").
fn fixed(b: &mut Vec<u8>, v: i64) {
    let _ = write!(b, "{}", v / SCALE);
    let mut f = v % SCALE;
    if f == 0 {
        return;
    }
    let mut d = [b'0'; 8];
    for k in (0..8).rev() {
        d[k] = b'0' + (f % 10) as u8;
        f /= 10;
    }
    let mut end = 8;
    while d[end - 1] == b'0' {
        end -= 1;
    }
    b.push(b'.');
    b.extend_from_slice(&d[..end]);
}

fn contains(h: &[u8], n: &[u8]) -> bool {
    h.windows(n.len()).any(|w| w == n)
}

fn dial(url: &str) -> WebSocket<TcpStream> {
    let host = url.trim_start_matches("ws://").split('/').next().unwrap();
    let tcp = TcpStream::connect(host).expect("connect");
    tcp.set_nodelay(true).unwrap();
    client(url, tcp).expect("websocket handshake").0
}

/// The engine's own tick-in to order-out time (parse, strategy, risk, sign, write).
fn report(lat: &mut [u64]) {
    if lat.is_empty() {
        println!(r#"{{"internal":true,"n":0}}"#);
        return;
    }
    lat.sort_unstable();
    let q = |p: f64| lat[(p * (lat.len() - 1) as f64) as usize] as f64 / 1e3;
    println!(
        r#"{{"internal":true,"n":{},"p50_us":{:.2},"p99_us":{:.2},"p999_us":{:.2},"max_us":{:.2}}}"#,
        lat.len(), q(0.5), q(0.99), q(0.999), q(1.0)
    );
}
