//! Replays what pradolab/paper/core.py did (tests/test_desk_parity.py) and must get the same money, to 1e-9.
//! `DESK_GOLDEN=file cargo test --test parity` takes another fixture.
use std::collections::BTreeMap;

use desk::core::*;
use serde_json::Value;

fn num(v: &Value) -> f64 {
    v.as_f64().unwrap_or(0.0)
}

fn same(a: f64, b: f64, scale: f64, what: &str) {
    assert!((a - b).abs() <= 1e-9 * a.abs().max(b.abs()).max(scale), "{what}: desk {a}, core.py {b}");
}

fn book(v: &Value) -> Option<Book> {
    serde_json::from_value(v.clone()).ok()
}

fn order(s: &Value, kind: Kind, status: Status) -> Order {
    serde_json::from_value(serde_json::json!({
        "n": s["n"], "id": s["n"].to_string(), "symbol": s["symbol"], "side": s["side"], "type": kind, "qty": s["qty"],
        "price": s["price"], "stop_price": s["stop"], "reduce_only": s["reduce"], "status": status, "time": s["now"], "mid": s["mid"]
    })).unwrap()
}

#[test]
fn trades_like_the_python_core() {
    let path = std::env::var("DESK_GOLDEN").unwrap_or(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/golden.json").into());
    let g: Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    let mut seen = BTreeMap::<String, usize>::new();
    for sc in g["scenarios"].as_array().unwrap() {
        let mut coins = Coins::default();
        for (name, r) in g["symbols"].as_object().unwrap() {
            let step = Step::parse(r[0].as_str().unwrap()).unwrap();
            let c = coins.at(Sym::new(name));
            c.rule = Some(Rule { step, tick: Step::parse(r[1].as_str().unwrap()).unwrap(), min_qty: step.value(), min_notional: num(&r[2]) });
            c.tiers = if name == "DOGEUSDT" { vec![] } else { serde_json::from_value(g["tiers"].clone()).unwrap() };
            let m = &sc["marks"][name];
            c.mark = Some(Mark { mark: num(&m[0]), rate: num(&m[1]), next_funding: m[2].as_i64().unwrap(), time: m[3].as_i64().unwrap() });
        }
        let mut p = Paper::new(num(&sc["balance"]), num(&sc["leverage"]), 5.0, 2.0);
        for (i, s) in sc["steps"].as_array().unwrap().iter().enumerate() {
            let at = format!("seed {} step {i} {}", sc["seed"], s["op"]);
            let (sym, now) = (Sym::new(s["symbol"].as_str().unwrap()), s["now"].as_i64().unwrap());
            let (mut fills, mut gone) = (vec![], vec![]);
            let mut bk = book(&s["book"]);
            match s["op"].as_str().unwrap() {
                "order" => {
                    let kind = if s["price"].is_null() { Kind::Market } else { Kind::Limit };
                    let r = p.place(order(s, kind, Status::Sent), bk.as_mut().unwrap(), &coins, now);
                    let code = s["error"].as_i64();
                    assert_eq!(r.is_err(), code.is_some(), "{at}: {r:?}, core.py {code:?}");
                    match r {
                        Ok(f) => fills.extend(f),
                        Err(e) => {
                            assert_eq!(matches!(e, Reject::Thin(_)), code == Some(-2020), "{at}: {e:?}");
                            assert_eq!(matches!(e, Reject::Margin(_)), code == Some(-2019), "{at}: {e:?}");
                        }
                    }
                }
                "stop" => {
                    let kind = serde_json::from_value(s["kind"].clone()).unwrap();
                    p.orders.insert(i as u64, order(s, kind, Status::Armed));
                }
                "trade" => (fills, gone) = p.on_trade(sym, num(&s["price"]), num(&s["qty"]), now, bk.as_mut(), &coins),
                "book" => {
                    let hot: Vec<u64> = p.orders.values().filter(|o| o.symbol == sym && o.status == Status::Triggered).map(|o| o.n).collect();
                    hot.into_iter().for_each(|n| p.fire(n, bk.as_mut(), now, None, &coins, &mut fills, &mut gone));
                }
                "mark" => {
                    let (m, old) = (&s["mark"], coins.mark(sym).unwrap());
                    let new = Mark { mark: num(&m[0]), rate: num(&m[1]), next_funding: m[2].as_i64().unwrap(), time: now };
                    let pay = if new.next_funding > old.next_funding { p.settle(sym, new.mark, old.rate) } else { 0.0 };
                    same(pay, num(&s["paid"]), 1e-3, &at);
                    coins.at(sym).mark = Some(new);
                    (fills, gone) = p.liquidate(&coins, now);
                }
                "target" => {
                    let w = s["weights"].as_object().unwrap().iter().map(|(k, v)| (Sym::new(k), num(v))).collect();
                    let plan = p.plan(&w, &coins);
                    let key = |s: &str, q: f64, r: bool| (r, s.to_owned(), (q * 1e6).round() as i64);
                    let mut ours: Vec<_> = plan.legs.iter().map(|l| key(l.symbol.name(), l.qty, l.reduce)).collect();
                    let mut theirs: Vec<_> = s["legs"]["legs"].as_array().unwrap().iter()
                        .map(|l| key(l[0].as_str().unwrap(), num(&l[1]), l[2].as_bool().unwrap())).collect();
                    (ours.sort(), theirs.sort());
                    assert_eq!(ours, theirs, "{at}");
                    assert_eq!(plan.small as u64, s["legs"]["small"].as_u64().unwrap(), "{at}");
                }
                _ => unreachable!(),
            }
            let want = s["fills"].as_array().unwrap();
            assert_eq!(fills.len(), want.len(), "{at}: {fills:?}\ncore.py: {want:?}");
            for (f, w) in fills.iter().zip(want) {
                assert_eq!(f.maker, w[4].as_bool().unwrap(), "{at}");
                let ours = [f.qty, f.price, f.fee, f.realized, 0.0, f.delay, f.spread, f.slippage, f.liquidation];
                for (k, name) in ["qty", "price", "fee", "realized", "", "delay", "spread", "slippage", "liquidation"].iter().enumerate() {
                    same(ours[k], num(&w[k]), if k < 2 { 0.0 } else { 1.0 }, &format!("{at} {name}"));
                }
            }
            let t = &s["after"]["totals"];
            let ours = [p.balance, p.fees, p.funding, p.realized, p.delay, p.spread, p.slippage, p.liquidation_fees,
                        p.liquidations as f64, p.available(&coins)];
            for (k, x) in ours.into_iter().enumerate() {
                same(x, num(&t[k]), num(&sc["balance"]), &format!("{at} total {k}"));
            }
            let pos = s["after"]["positions"].as_object().unwrap();
            assert_eq!(p.positions.len(), pos.len(), "{at}: {:?} core.py {pos:?}", p.positions);
            for (&s, q) in &p.positions {
                let w = &pos[s.name()];
                same(q.qty, num(&w[0]), 0.0, &format!("{at} position"));
                same(q.entry, num(&w[1]), 0.0, &format!("{at} entry"));
                let (liq, m) = (p.liquidation(&coins, s).unwrap_or(0.0), coins.mark(s).unwrap().mark);
                same(liq, num(&w[2]), m, &format!("{at} liquidation"));
            }
            let open = s["after"]["orders"].as_object().unwrap();
            assert_eq!(p.orders.len(), open.len(), "{at} orders");
            for o in p.orders.values() {
                same(o.qty, num(&open[&o.id][0]), 0.0, &format!("{at} order"));
                same(o.filled, num(&open[&o.id][1]), 1.0, &format!("{at} filled"));
            }
            *seen.entry(format!("{}{}", s["op"], s["error"])).or_default() += 1;
            *seen.entry("fills".into()).or_default() += fills.len();
            *seen.entry("gone".into()).or_default() += gone.len();
        }
        *seen.entry("liquidations".into()).or_default() += p.liquidations as usize;
    }
    println!("{seen:?}");
}
