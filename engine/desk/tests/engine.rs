//! The engine without a network: latency, targets, groups, deep books, gaps, restarts, speed.
use std::collections::BTreeSet;
use std::time::Instant;

use desk::core::*;
use desk::engine::*;
use serde_json::{Value, json};

const T: i64 = 1_798_281_000_000; // 2026-12-26 10:30:00
const HOUR: i64 = 3_600_000;

fn engine(names: &[&str], accounts: usize) -> Engine {
    let mut e = Engine::load(None, 145).unwrap();
    let r = Rule { step: Step::parse("0.001").unwrap(), tick: Step::parse("0.01").unwrap(), min_qty: 0.001, min_notional: 5.0 };
    e.set_rules(names.iter().map(|n| (Sym::new(n), r)).collect(), T);
    names.iter().for_each(|n| e.on_mark(Sym::new(n), mark(100.0, T)));
    for i in 0..accounts {
        e.put(&format!("a{i}"), serde_json::from_value(json!({"group": "g", "strategy": "s"})).unwrap(), T).unwrap();
    }
    e
}

fn mark(m: f64, time: i64) -> Mark {
    Mark { mark: m, rate: 0.0001, next_funding: (time / HOUR + 1) * HOUR, time }
}

fn book(mid: f64, time: i64, size: f64) -> Book {
    let side = |s: f64| (1..=20).map(|i| [mid + s * 0.01 * i as f64, size]).collect();
    Book { time, limit: 20, bids: side(-1.0), asks: side(1.0) }
}

fn target(e: &mut Engine, id: &str, weights: Value, at: i64) -> Answer {
    e.targets(serde_json::from_value(json!([{"account": "a0", "id": id, "weights": weights}])).unwrap(), at, at)
}

fn order(e: &mut Engine, at: i64, o: Value) -> bool {
    let mut full = json!({"account": "a0", "symbol": "XUSDT"});
    o.as_object().unwrap().iter().for_each(|(k, v)| full[k] = v.clone());
    e.order(serde_json::from_value(full).unwrap(), at, at).unwrap()
}

/// (fills, events) logged since the last call.
fn logged(e: &mut Engine) -> (Vec<Value>, Vec<Value>) {
    let c = e.commit(T);
    let rows = |b: &[u8]| b.split(|&c| c == b'\n').filter(|l| !l.is_empty()).map(|l| serde_json::from_slice(l).unwrap()).collect();
    (rows(&c.rows[0]), rows(&c.rows[1]))
}

fn near(v: &Value, x: f64) {
    assert!((v.as_f64().unwrap() - x).abs() < 1e-6, "{v} is not {x}");
}

#[test]
fn an_order_meets_the_first_book_after_its_latency() {
    let mut e = engine(&["XUSDT"], 1);
    let x = Sym::new("XUSDT");
    e.on_book(x, book(100.0, T, 50.0)); // known: the caller saw 100
    order(&mut e, T + 10, json!({"id": "m", "side": "BUY", "type": "MARKET", "quantity": 60}));
    assert!(!order(&mut e, T + 10, json!({"id": "m", "side": "BUY", "type": "MARKET", "quantity": 60})), "the same id");
    e.on_book(x, book(101.0, T + 154, 50.0));
    assert_eq!(e.pending(), 1, "one ms too early");
    e.on_book(x, book(102.0, T + 155, 50.0));
    let f = &logged(&mut e).0[0];
    near(&f["price"], (50.0 * 102.01 + 10.0 * 102.02) / 60.0);
    near(&f["delay"], 120.0);
    near(&f["spread"], 0.6);
    near(&f["slippage"], 0.1);
    assert_eq!((f["time"].as_i64(), f["order_id"].as_str()), (Some(T + 155), Some("m")));
    // cold: what the caller saw is the first book after the order, and the latency counts from there
    let mut e = engine(&["XUSDT"], 1);
    order(&mut e, T, json!({"id": "c", "side": "SELL", "type": "MARKET", "weight": 0.1}));
    e.on_book(x, book(100.0, T + 700, 50.0));
    e.on_book(x, book(99.0, T + 800, 50.0));
    assert_eq!(e.pending(), 1);
    e.on_book(x, book(98.0, T + 845, 50.0));
    let f = &logged(&mut e).0[0];
    near(&f["qty"], 10.0);
    near(&f["delay"], 20.0);
}

#[test]
fn targets_close_what_is_not_named_and_flip_in_two_steps() {
    let mut e = engine(&["AUSDT", "BUSDT", "CUSDT"], 1);
    let all = ["AUSDT", "BUSDT", "CUSDT"].map(Sym::new);
    let books = |e: &mut Engine, t| all.iter().for_each(|&s| {
        e.on_book(s, book(100.0, t, 500.0));
        e.on_book(s, book(100.0, t + 145, 500.0));
    });
    assert_eq!(target(&mut e, "d1", json!({"AUSDT": 1.0, "BUSDT": -1.0, "NOPE": 0.1}), T).accepted, ["a0"]);
    assert_eq!(target(&mut e, "d1", json!({}), T).duplicate, ["a0"]);
    books(&mut e, T + 1);
    let (f, ev) = logged(&mut e);
    assert_eq!((f.len(), e.accounts[0].paper.qty(all[0]), e.accounts[0].paper.qty(all[1])), (2, 100.0, -100.0));
    assert_eq!(ev.iter().map(|x| x["kind"].as_str().unwrap()).collect::<Vec<_>>(), ["reject", "decision"]);
    // leverage 3 with gross 2 held: the new longs only fit after the old legs are closed, whatever book comes first
    target(&mut e, "d2", json!({"AUSDT": -1.0, "CUSDT": 1.9}), T + 1_000);
    assert_eq!(e.wanted(T + 1_000).books.len(), 3);
    all.iter().rev().for_each(|&s| e.on_book(s, book(100.0, T + 1_145, 500.0)));
    all.iter().for_each(|&s| e.on_book(s, book(100.0, T + 1_245, 500.0)));
    assert_eq!(e.pending(), 0);
    let p = &e.accounts[0].paper;
    assert!((p.qty(all[0]) + 99.8).abs() < 0.2 && p.qty(all[1]) == 0.0 && p.qty(all[2]) > 189.0, "{:?}", p.positions);
    let (f, ev) = logged(&mut e);
    assert_eq!((f.len(), ev.len()), (4, 1), "{ev:?}");
    target(&mut e, "d3", json!({"AUSDT": f64::MAX}), T + 2_000).rejected.len().eq(&1).then_some(()).unwrap();
    // hold trades nothing, an empty target closes all
    e.targets(serde_json::from_value(json!([{"account": "a0", "id": "h", "hold": true, "state": 1}, {"account": "zz", "id": "h"}])).unwrap(), T, T);
    assert_eq!(e.pending(), 0);
    target(&mut e, "d4", json!({}), T + 2_000);
    books(&mut e, T + 2_100);
    assert!(e.accounts[0].paper.positions.is_empty());
    assert!(!e.wanted(T + 20_000).marks.contains(&all[0]));
}

#[test]
fn a_group_cancels_its_others_and_cancels_take_time() {
    let mut e = engine(&["XUSDT"], 1);
    let x = Sym::new("XUSDT");
    e.on_book(x, book(100.0, T, 50.0));
    order(&mut e, T, json!({"id": "in", "side": "BUY", "type": "MARKET", "quantity": 1}));
    order(&mut e, T, json!({"id": "tp", "side": "SELL", "type": "LIMIT", "quantity": 1, "price": 101, "reduce_only": true, "group_id": "g"}));
    order(&mut e, T, json!({"id": "sl", "side": "SELL", "type": "STOP_MARKET", "quantity": 1, "stop_price": 99.8, "reduce_only": true, "group_id": "g"}));
    order(&mut e, T, json!({"id": "late", "side": "BUY", "type": "STOP_MARKET", "quantity": 1, "stop_price": 99})); // is above already
    order(&mut e, T, json!({"id": "gtd", "side": "BUY", "type": "LIMIT", "quantity": 1, "price": 90, "expires_ms": T + 5_000}));
    e.on_book(x, book(100.0, T + 145, 50.0));
    assert_eq!(e.accounts[0].paper.orders.len(), 3);
    e.on_trade(x, 99.0, 5.0, T + 100); // printed before they arrived
    assert_eq!(e.accounts[0].paper.orders.len(), 3);
    e.on_trade(x, 100.05, 5.0, T + 200);
    let w = e.wanted(T + 60_000);
    assert!(w.trades.contains(&x) && w.books.contains(&x), "the stop is within 0.3%");
    e.on_trade(x, 99.7, 5.0, T + 300); // the stop; its book is fresh
    let (f, ev) = logged(&mut e);
    assert_eq!(f.len(), 2);
    near(&f[1]["price"], 99.7);
    let texts: Vec<&str> = ev.iter().map(|x| x["text"].as_str().unwrap()).collect();
    assert!(texts[0].contains("would trigger at once") && texts[1].contains("another order of its group"), "{texts:?}");
    e.cancel("a0", "gtd", T + 1_000).unwrap();
    assert_eq!(e.cancel("a0", "nope", T).unwrap_err().0, 404);
    e.on_trade(x, 89.0, 0.4, T + 1_100); // before the cancel arrives
    e.on_trade(x, 89.0, 5.0, T + 1_145);
    let (f, ev) = logged(&mut e);
    assert_eq!((f.len(), f[0]["maker"].as_bool(), f[0]["qty"].as_f64()), (1, Some(true), Some(0.4)));
    assert!(ev[0]["text"].as_str().unwrap().ends_with("cancelled"));
    assert!(e.wanted(T + 60_000).trades.is_empty());
}

#[test]
fn a_thin_book_is_asked_for_deeper_levels() {
    let mut e = engine(&["XUSDT"], 1);
    let (x, open) = (Sym::new("XUSDT"), BTreeSet::from([Sym::new("XUSDT")]));
    order(&mut e, T, json!({"id": "big", "side": "BUY", "type": "MARKET", "quantity": 100}));
    assert!(e.depth_wanted(T + 1_000, &open).is_empty(), "the stream has 1.5 s to begin");
    assert_eq!(e.depth_wanted(T + 1_600, &open), [(x, 100)], "a silent stream");
    e.on_book(x, book(100.0, T + 1_700, 1.0));
    e.on_book(x, book(100.0, T + 1_900, 1.0));
    assert!(logged(&mut e).0.is_empty());
    assert!(e.depth_wanted(T + 1_950, &open).is_empty(), "already asked");
    assert_eq!(e.depth_wanted(T + 3_200, &open), [(x, 100)]);
    e.on_depth(x, Book { limit: 100, ..book(100.0, T + 3_300, 3.0) });
    assert_eq!(e.depth_wanted(T + 3_400, &open), [(x, 500)]);
    e.on_mark(x, mark(100.0, T + 3_400));
    e.on_depth(x, Book { limit: 500, ..book(100.0, T + 3_700, 2.0) });
    let (f, ev) = logged(&mut e);
    assert!(f.is_empty() && ev[0]["text"].as_str().unwrap().contains("too thin"), "{ev:?}");
    assert_eq!(e.pending(), 0);
}

#[test]
fn a_gap_is_charged_at_the_real_rates_before_anything_trades() {
    let mut e = engine(&["XUSDT"], 1);
    let x = Sym::new("XUSDT");
    order(&mut e, T, json!({"id": "in", "side": "BUY", "type": "MARKET", "quantity": 10}));
    e.on_book(x, book(100.0, T + 1, 50.0));
    e.on_book(x, book(100.0, T + 146, 50.0));
    order(&mut e, T + 200, json!({"id": "out", "side": "SELL", "type": "MARKET", "quantity": 10}));
    let state = e.commit(T + 300).state; // the power goes
    let mut e = Engine::load(Some(serde_json::from_slice(&state).unwrap()), 145).unwrap();
    assert_eq!((e.pending(), e.commit(T + 300).state == state), (1, true));
    e.on_mark(x, mark(100.0, T + 400));
    e.on_book(x, book(100.0, T + 400, 50.0));
    e.tick(T + 400);
    assert_eq!(e.pending(), 1, "the order rules are not loaded yet");
    e.set_rules(vec![(x, Rule { step: Step::parse("0.001").unwrap(), tick: Step::parse("0.01").unwrap(), min_qty: 0.001, min_notional: 5.0 })], T);
    let back = T + 3 * HOUR;
    e.on_mark(x, mark(110.0, back));
    e.on_book(x, book(110.0, back + 10, 50.0));
    assert_eq!((e.pending(), e.missed()), (1, vec![(x, (T / HOUR + 1) * HOUR)]), "waits for the funding");
    let h = T / HOUR * HOUR;
    e.settled(x, &[(h + HOUR, 0.001, Some(104.0)), (h + 2 * HOUR, -0.002, None), (h + 3 * HOUR, 0.003, Some(108.0)), (h + 4 * HOUR, 0.5, None)]);
    let paid = 10.0 * (104.0 * 0.001 - 100.0 * 0.002 + 108.0 * 0.003);
    assert!((e.accounts[0].paper.funding - paid).abs() < 1e-9);
    e.on_book(x, book(110.0, back + 100, 50.0));
    let (f, ev) = logged(&mut e);
    near(&f[0]["price"], 109.99);
    near(&f[0]["delay"], -100.0);
    let kinds: Vec<&str> = ev.iter().map(|x| x["kind"].as_str().unwrap()).collect();
    assert_eq!(kinds, ["gap", "gap", "funding"], "{ev:?}");
    // a settlement seen live is charged at the rate published just before it
    order(&mut e, back + 200, json!({"id": "in2", "side": "BUY", "type": "MARKET", "quantity": 10}));
    e.on_book(x, book(110.0, back + 400, 50.0));
    let (before, next) = (e.accounts[0].paper.funding, mark(0.0, back).next_funding);
    e.on_mark(x, Mark { rate: 0.0002, ..mark(110.0, next - 2_000) });
    e.on_mark(x, Mark { rate: 0.0009, ..mark(111.0, next + 1_000) });
    assert!((e.accounts[0].paper.funding - before - 10.0 * 111.0 * 0.0002).abs() < 1e-9);
}

#[test]
fn a_crash_liquidates_and_a_delisted_coin_is_closed() {
    let mut e = engine(&["XUSDT", "YUSDT"], 1);
    let (x, y) = (Sym::new("XUSDT"), Sym::new("YUSDT"));
    target(&mut e, "d", json!({"XUSDT": 2.5, "YUSDT": 0.1}), T);
    for s in [y, x] {
        e.on_book(s, book(100.0, T + 1, 500.0));
        e.on_book(s, book(100.0, T + 146, 500.0));
    }
    logged(&mut e);
    e.on_mark(x, mark(100.0, T + 400_000));
    e.set_rules(vec![(x, e.coins.rule(x).unwrap())], T + 400_000);
    let (f, ev) = logged(&mut e);
    assert_eq!((f.len(), ev[1]["kind"].as_str(), e.accounts[0].paper.qty(y)), (1, Some("gone"), 0.0), "{ev:?}");
    e.on_mark(x, mark(50.0, T + 401_000));
    e.tick(T + 401_000);
    let (f, ev) = logged(&mut e);
    assert!(f[0]["liquidation"].as_f64().unwrap() > 0.0 && ev[0]["kind"] == "liquidation", "{ev:?}");
    let row = e.detail("a0").unwrap();
    near(&row["equity"], 0.0);
    assert!(row["max_dd"].as_f64().unwrap() > 0.99 && row["ret"].as_f64().unwrap() < -0.99);
}

#[test]
fn a_thousand_accounts_are_light() {
    let names: Vec<String> = (0..100).map(|i| format!("S{i:02}USDT")).collect();
    let refs: Vec<&str> = names.iter().map(String::as_str).collect();
    let mut e = engine(&refs, 1000);
    let books = |e: &mut Engine, t: i64| refs.iter().for_each(|n| {
        e.on_book(Sym::new(n), book(100.0, t, 500.0));
        e.on_book(Sym::new(n), book(100.0, t + 145, 500.0));
    });
    let batch = |id: &str, from: usize, n: usize| -> Vec<Target> {
        let w: serde_json::Map<String, Value> = names[from..from + n].iter().map(|s| (s.clone(), json!(0.9 / n as f64))).collect();
        serde_json::from_value((0..1000).map(|i| json!({"account": format!("a{i}"), "id": id, "weights": w})).collect()).unwrap()
    };
    let t = Instant::now();
    e.targets(batch("full", 0, 100), T, T);
    books(&mut e, T + 1);
    let full = t.elapsed();
    assert_eq!(e.accounts[999].paper.positions.len(), 100);
    e.commit(T);
    let b = batch("d", 0, 75); // every account closes 25 of its 100 positions and changes the others
    let t = Instant::now();
    e.targets(b, T + 1_000, T + 1_000);
    books(&mut e, T + 1_001);
    let orders = t.elapsed();
    let t = Instant::now();
    let list = e.list().len();
    let shown = t.elapsed();
    let t = Instant::now();
    e.moved = true;
    e.tick(T + 1_200);
    let tick = t.elapsed();
    let t = Instant::now();
    let c = e.commit(T);
    println!("100,000 orders {full:?}, 100,000 more on 100 positions {orders:?}, {list} bytes of summaries {shown:?}, tick {tick:?}, \
              commit of {} kB state and {} fills {:?}", c.state.len() / 1000, c.rows[0].iter().filter(|&&b| b == b'\n').count(), t.elapsed());
    if !cfg!(debug_assertions) {
        assert!(orders.as_secs_f64() < 4.0 && shown.as_millis() < 50, "slower than the target of 25,000 orders a second");
    }
}
