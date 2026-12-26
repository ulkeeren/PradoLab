//! All accounts on one exchange: decisions and orders in, books, trades and marks in, log rows and state out. No IO and no
//! clock: callers bring the data and the time. Every time here is the exchange's.
//!
//! An order is `Sent` at the time of the call. If the symbol's book is known then, its mid is the price the caller saw and
//! the order arrives `order_ms` later; if not ("cold"), the first book we get is what the caller saw, and the same latency
//! counts from there. It meets the first book that is not older than its arrival.
use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::core::*;

pub const HOUR_MS: i64 = 3_600_000;
const DAY_MS: i64 = 24 * HOUR_MS;
const FRESH_MS: i64 = 5_000; // nothing is filled or sized on data older than this
const MARK_FRESH_MS: i64 = 10_000; // marks come every 3 s; an order only needs one for its margin
const TRIGGER_FRESH_MS: i64 = 1_000; // a stop fills on a book this fresh, else on the next one
const GAP_MS: i64 = 300_000; // a funding rate seen this long before its settlement is not close to the real one
const QUIET_MS: i64 = 60_000; // no market data for this long is worth an event
const NEAR: f64 = 0.003; // a stop this close to the last trade keeps its book open
const MAX_BOOKS: usize = 100; // order books open at once for orders, about 1 MB/s; the other symbols' orders wait
const BOOK_GRACE_MS: i64 = 3_000; // a book stays open this long after its last use
const ASK_MS: i64 = 1_500; // the stream gave no book for this long: ask REST
const DEPTHS: [u32; 2] = [100, 500]; // REST levels a side for what 20 cannot hold
const KEEP_IDS: usize = 200; // shortcut: the same id is recognised among an account's last 200
const KEEP_FILLS: usize = 50;
pub const KEEP_HOURS: usize = 2_160; // shortcut: 90 days of hourly equity in memory, all of it is in equity.jsonl

/// What an account is about; the only part a second PUT changes.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct About {
    pub group: String,
    pub strategy: String,
    #[serde(default = "no_params")]
    pub params: Value,
    #[serde(default = "rule")]
    pub model: String,
    #[serde(default)]
    pub regime: Option<String>,
    #[serde(default = "crypto")]
    pub market: String,
    #[serde(default = "day")]
    pub every: String,
}

fn no_params() -> Value {
    json!({})
}
fn rule() -> String {
    "rule".into()
}
fn crypto() -> String {
    "crypto".into()
}
fn day() -> String {
    "day".into()
}

#[derive(Debug, Deserialize)]
pub struct NewAccount {
    #[serde(flatten)]
    pub about: About,
    #[serde(default = "ten_thousand")]
    pub balance: f64,
    #[serde(default = "three")]
    pub leverage: f64,
    #[serde(default = "five")]
    pub taker_bps: f64,
    #[serde(default = "two")]
    pub maker_bps: f64,
}

fn ten_thousand() -> f64 {
    10_000.0
}
fn three() -> f64 {
    3.0
}
fn five() -> f64 {
    5.0
}
fn two() -> f64 {
    2.0
}

#[derive(Debug, Deserialize)]
pub struct Target {
    pub account: String,
    pub id: String,
    pub decided_ms: Option<i64>,
    #[serde(default)]
    pub weights: BTreeMap<String, f64>,
    #[serde(default)]
    pub hold: bool,
    pub state: Option<i8>,
    pub active: Option<bool>,
}

#[derive(Debug, Default, Serialize)]
pub struct Answer {
    pub accepted: Vec<String>,
    pub duplicate: Vec<String>,
    pub rejected: Vec<Value>,
}

#[derive(Debug, Deserialize)]
pub struct NewOrder {
    pub account: String,
    pub id: String,
    pub symbol: String,
    pub side: Side,
    #[serde(rename = "type")]
    pub kind: Kind,
    pub quantity: Option<f64>,
    pub weight: Option<f64>,
    pub price: Option<f64>,
    pub stop_price: Option<f64>,
    #[serde(default)]
    pub reduce_only: bool,
    pub expires_ms: Option<i64>,
    pub group_id: Option<String>,
    pub decided_ms: Option<i64>,
}

/// An error for the caller: HTTP status and text.
pub type Bad = (u16, String);

fn bad<T>(text: impl Into<String>) -> Result<T, Bad> {
    Err((400, text.into()))
}

#[derive(Serialize, Deserialize)]
pub struct Account {
    pub name: String,
    pub about: About,
    created: i64,
    start: f64,
    pub paper: Paper,
    decided_ms: Option<i64>,
    state: Option<i8>,
    active: Option<bool>,
    error: Option<String>, // the last refused order since the last decision
    fills: u64,
    peak: f64,
    max_dd: f64,
    day: i64,
    day_equity: f64,
    decisions: VecDeque<String>, // ids already seen
    order_ids: VecDeque<String>,
    #[serde(skip)]
    pub recent: VecDeque<Fill>,
    #[serde(skip)]
    pub hourly: VecDeque<(i64, f64)>,
    #[serde(skip)]
    paid: Vec<(Sym, f64, f64)>, // funding settled since the last event: symbol, rate, USDT
}

/// One line of `GET /accounts`.
#[derive(Serialize)]
struct Row<'a> {
    name: &'a str,
    #[serde(flatten)]
    about: &'a About,
    created: i64,
    leverage: f64,
    equity: f64,
    balance: f64,
    pnl: f64,
    pnl_day: f64,
    ret: f64,
    max_dd: f64,
    gross: f64,
    net: f64,
    fees: f64,
    funding: f64,
    delay: f64,
    spread: f64,
    slippage: f64,
    fills: u64,
    positions: usize,
    orders: usize,
    decided_ms: Option<i64>,
    state: Option<i8>,
    active: Option<bool>,
    error: Option<&'a str>,
}

impl Account {
    fn row(&self, coins: &Coins) -> Row<'_> {
        let (p, (eq, gross, net, _)) = (&self.paper, self.paper.value(coins));
        let part = |x: f64| if eq > 0.0 { x / eq } else { 0.0 };
        Row { name: &self.name, about: &self.about, created: self.created, leverage: p.leverage, equity: eq, balance: p.balance,
              pnl: eq - self.start, pnl_day: eq - self.day_equity, ret: eq / self.start - 1.0,
              max_dd: self.max_dd.max(1.0 - eq / self.peak), gross: part(gross), net: part(net), fees: p.fees, funding: p.funding,
              delay: p.delay, spread: p.spread, slippage: p.slippage, fills: self.fills, positions: p.positions.len(),
              orders: p.orders.len(), decided_ms: self.decided_ms, state: self.state, active: self.active, error: self.error.as_deref() }
    }

    /// Marks the account at `eq`: the drawdown so far and where the day began.
    fn measure(&mut self, eq: f64, now: i64) {
        self.peak = self.peak.max(eq);
        self.max_dd = self.max_dd.max(1.0 - eq / self.peak);
        if now / DAY_MS != self.day {
            (self.day, self.day_equity) = (now / DAY_MS, eq);
        }
    }
}

fn remember(ids: &mut VecDeque<String>, id: &str) {
    if ids.len() >= KEEP_IDS {
        ids.pop_front();
    }
    ids.push_back(id.to_owned());
}

/// Live data of one symbol and the accounts with orders in it.
#[derive(Default)]
struct Feed {
    book: Option<Book>,
    copies: HashMap<usize, Book>, // what is left of this book for an account that took from it
    last: Option<f64>,            // the last trade's price
    accounts: BTreeSet<usize>,
    book_until: i64,
    asked: i64, // when REST was last asked for its book
}

#[derive(Default, PartialEq, Clone, Debug)]
pub struct Wanted {
    pub books: BTreeSet<Sym>,
    pub trades: BTreeSet<Sym>,
    pub marks: BTreeSet<Sym>,
}

#[derive(Serialize)]
struct SavedRef<'a> {
    version: u32,
    time: i64,
    seq: u64,
    next_order: u64,
    hour: i64,
    last_data: i64,
    marks: BTreeMap<Sym, Mark>,
    accounts: &'a [Account],
}

#[derive(Deserialize)]
pub struct Saved {
    version: u32,
    pub seq: u64,
    next_order: u64,
    hour: i64,
    last_data: i64,
    marks: BTreeMap<Sym, Mark>,
    accounts: Vec<Account>,
}

/// What a commit writes: log rows of fills, events and equity, then the whole state.
#[derive(Default)]
pub struct Commit {
    pub version: u64,
    pub seq: u64,
    pub rows: [Vec<u8>; 3],
    pub state: Vec<u8>,
}

#[derive(Default)]
pub struct Engine {
    pub coins: Coins,
    pub accounts: Vec<Account>,
    index: HashMap<String, usize>,
    feeds: BTreeMap<Sym, Feed>,
    parked: BTreeMap<Sym, Mark>, // the newest mark of a symbol whose missed funding is not settled yet
    seq: u64,
    next_order: u64,
    hour: i64,
    last_data: i64,
    pub order_ms: i64,
    rows: [Vec<u8>; 3],
    pub version: u64, // grows with every change that a power cut must not undo
    pub moved: bool,  // marks changed since the last sweep
    ruled: bool,      // order rules and margin tiers are loaded; before that nothing is matched or liquidated
}

impl Engine {
    pub fn load(saved: Option<Saved>, order_ms: i64) -> Result<Engine, String> {
        let mut e = Engine { order_ms, next_order: 1, ..Default::default() };
        let Some(s) = saved else { return Ok(e) };
        if s.version != 1 {
            return Err(format!("state version {} is not known to this desk", s.version));
        }
        (e.seq, e.next_order, e.hour, e.last_data) = (s.seq, s.next_order, s.hour, s.last_data);
        s.marks.into_iter().for_each(|(k, m)| e.coins.at(k).mark = Some(m));
        e.index = s.accounts.iter().enumerate().map(|(i, a)| (a.name.clone(), i)).collect();
        e.accounts = s.accounts;
        for (i, a) in e.accounts.iter().enumerate() {
            a.paper.orders.values().for_each(|o| {
                e.feeds.entry(o.symbol).or_default().accounts.insert(i);
            });
        }
        Ok(e)
    }

    /// A fill or an equity row from the logs, after a restart.
    pub fn remember_fill(&mut self, f: Fill) {
        if let Some(&i) = self.index.get(&f.account) {
            push(&mut self.accounts[i].recent, f, KEEP_FILLS);
        }
    }

    pub fn remember_equity(&mut self, time: i64, name: &str, equity: f64) {
        if let Some(&i) = self.index.get(name) {
            push(&mut self.accounts[i].hourly, (time, equity), KEEP_HOURS);
        }
    }

    pub fn commit(&mut self, now: i64) -> Commit {
        self.log_funding(now);
        let used = self.used();
        let marks = used.iter().filter_map(|&s| Some((s, self.coins.mark(s)?))).collect();
        let s = SavedRef { version: 1, time: now, seq: self.seq, next_order: self.next_order, hour: self.hour,
                           last_data: self.last_data, marks, accounts: &self.accounts };
        let state = serde_json::to_vec(&s).expect("the state is plain data");
        Commit { version: self.version, seq: self.seq, rows: std::mem::take(&mut self.rows), state }
    }

    /// Symbols with a position or an order.
    fn used(&self) -> BTreeSet<Sym> {
        let mut out: BTreeSet<Sym> = self.accounts.iter().flat_map(|a| a.paper.positions.keys().copied()).collect();
        out.extend(self.feeds.iter().filter(|(_, f)| !f.accounts.is_empty()).map(|(&s, _)| s));
        out
    }

    // --- the logs ----------------------------------------------------------------------------------------------------------

    fn event(&mut self, now: i64, account: Option<usize>, kind: &str, text: &str) {
        #[derive(Serialize)]
        struct Event<'a> {
            seq: u64,
            time: i64,
            account: Option<&'a str>,
            kind: &'a str,
            text: &'a str,
        }
        let e = Event { seq: self.seq, time: now, account: account.map(|i| &*self.accounts[i].name), kind, text };
        line(&mut self.rows[1], &e);
        self.seq += 1;
        self.version += 1;
    }

    /// Books what an operation on account `a` gave: fills and orders that left. A fill in a group cancels its others.
    fn book_out(&mut self, a: usize, fills: Vec<Fill>, gone: Vec<Gone>, groups: Vec<String>, now: i64) {
        for mut f in fills {
            (f.seq, f.account) = (self.seq, self.accounts[a].name.clone());
            self.seq += 1;
            line(&mut self.rows[0], &f);
            self.accounts[a].fills += 1;
            if f.liquidation > 0.0 {
                let text = format!("{} {} at {}: {:.2} USDT of maintenance margin lost", f.symbol.name(), f.qty, f.price, f.liquidation);
                self.event(now, Some(a), "liquidation", &text);
            }
            push(&mut self.accounts[a].recent, f, KEEP_FILLS);
            self.version += 1;
        }
        let mut touched = BTreeSet::new();
        for Gone(o, why) in gone {
            touched.insert(o.symbol);
            self.event(now, Some(a), "expired", &format!("{}: {why}", describe(&o)));
        }
        for g in groups {
            let same: Vec<u64> = self.accounts[a].paper.orders.values().filter(|o| o.group_id.as_ref() == Some(&g)).map(|o| o.n).collect();
            for o in same.iter().filter_map(|n| self.accounts[a].paper.orders.remove(n)).collect::<Vec<_>>() {
                touched.insert(o.symbol);
                self.event(now, Some(a), "expired", &format!("{}: cancelled, another order of its group filled", describe(&o)));
            }
        }
        touched.into_iter().for_each(|s| self.reindex(a, s));
    }

    fn refuse(&mut self, a: usize, o: &Order, why: &str, now: i64) {
        let text = format!("{}: {why}", describe(o));
        self.event(now, Some(a), "reject", &text);
        self.accounts[a].error = Some(text);
    }

    /// Does account `a` still have an order in `s`?
    fn reindex(&mut self, a: usize, s: Sym) {
        let any = self.accounts[a].paper.orders.values().any(|o| o.symbol == s);
        let f = self.feeds.entry(s).or_default();
        if any {
            f.accounts.insert(a);
        } else {
            f.accounts.remove(&a);
        }
    }

    // --- requests ----------------------------------------------------------------------------------------------------------

    pub fn put(&mut self, name: &str, new: NewAccount, now: i64) -> Result<(), Bad> {
        let ok = |c: char| c.is_ascii_alphanumeric() || "_.:=,@+-".contains(c);
        if name.is_empty() || name.len() > 80 || !name.chars().all(ok) {
            return bad("an account name is 1 to 80 of A-Za-z0-9_.:=,@+-");
        }
        let a = &new.about;
        if [&a.group, &a.strategy, &a.model].iter().any(|t| t.is_empty() || t.chars().count() > 80) {
            return bad("group, strategy and model are 1 to 80 characters");
        }
        for (what, v, allowed) in [("market", Some(&a.market), &["crypto", "tradfi", "all"][..]), ("every", Some(&a.every), &["day", "hour", "event"]),
                                   ("regime", a.regime.as_ref(), &["trend", "neutral", "bull", "bear"])] {
            if v.is_some_and(|v| !allowed.contains(&v.as_str())) {
                return bad(format!("{what} is one of {}", allowed.join(", ")));
            }
        }
        if !a.params.is_object() || a.params.to_string().len() > 4_000 {
            return bad("params is an object of at most 4000 characters");
        }
        if let Some(&i) = self.index.get(name) {
            self.accounts[i].about = new.about;
        } else {
            if !(new.balance.is_finite() && new.balance > 0.0 && new.balance <= 1e12) {
                return bad("balance is a positive number of USDT");
            }
            if !(1.0..=125.0).contains(&new.leverage) || new.leverage.fract() != 0.0 {
                return bad("leverage is a whole number from 1 to 125");
            }
            if ![new.taker_bps, new.maker_bps].iter().all(|b| (0.0..=100.0).contains(b)) {
                return bad("taker_bps and maker_bps are 0 to 100");
            }
            self.index.insert(name.to_owned(), self.accounts.len());
            self.accounts.push(Account {
                name: name.to_owned(), about: new.about, created: now, start: new.balance,
                paper: Paper::new(new.balance, new.leverage, new.taker_bps, new.maker_bps), decided_ms: None, state: None, active: None,
                error: None, fills: 0, peak: new.balance, max_dd: 0.0, day: now / DAY_MS, day_equity: new.balance,
                decisions: VecDeque::new(), order_ids: VecDeque::new(), recent: VecDeque::new(), hourly: VecDeque::new(), paid: vec![] });
        }
        self.version += 1;
        Ok(())
    }

    /// Does this symbol trade now?
    pub fn listed(&self, name: &str) -> Option<Sym> {
        Sym::find(name).filter(|&s| self.coins.rule(s).is_some())
    }

    fn fresh_mark(&self, s: Sym, now: i64) -> bool {
        self.coins.mark(s).is_some_and(|m| m.time > now - FRESH_MS) || self.parked.contains_key(&s)
    }

    /// Symbols that need a newer mark before these requests can be sized.
    pub fn unmarked<'a>(&self, names: impl Iterator<Item = &'a str>, accounts: impl Iterator<Item = &'a str>, now: i64) -> Vec<Sym> {
        let held = accounts.filter_map(|a| self.index.get(a)).flat_map(|&i| self.accounts[i].paper.positions.keys().copied())
            .filter(|&s| self.coins.rule(s).is_some());
        let all: BTreeSet<Sym> = names.filter_map(|n| self.listed(n)).chain(held).collect();
        all.into_iter().filter(|&s| !self.fresh_mark(s, now)).collect()
    }

    /// Takes decisions made at `sent`; `now`: it may be later, when marks had to be fetched first.
    pub fn targets(&mut self, batch: Vec<Target>, sent: i64, now: i64) -> Answer {
        let mut out = Answer::default();
        for t in batch {
            match self.target(&t, sent, now) {
                Ok(true) => out.accepted.push(t.account),
                Ok(false) => out.duplicate.push(t.account),
                Err(e) => out.rejected.push(json!({"account": t.account, "error": e})),
            }
        }
        out
    }

    fn target(&mut self, t: &Target, sent: i64, now: i64) -> Result<bool, String> {
        let &a = self.index.get(&t.account).ok_or("no such account")?;
        if t.id.is_empty() || t.id.len() > 200 {
            return Err("id is 1 to 200 characters".into());
        }
        if self.accounts[a].decisions.contains(&t.id) {
            return Ok(false);
        }
        if let Some((s, w)) = t.weights.iter().find(|(_, w)| !w.is_finite() || w.abs() > 125.0) {
            return Err(format!("the weight of {s} is {w}"));
        }
        if t.state.is_some_and(|s| !(-1..=1).contains(&s)) {
            return Err("state is -1, 0, 1 or null".into());
        }
        let (mut weights, mut unlisted) = (BTreeMap::new(), vec![]);
        for (name, &w) in &t.weights {
            match self.listed(name) {
                Some(s) => drop(weights.insert(s, w)),
                None if w != 0.0 => unlisted.push(name),
                None => {}
            }
        }
        if !t.hold && let Some(s) = weights.iter().find(|&(&s, &w)| w != 0.0 && !self.fresh_mark(s, now)).map(|x| x.0) {
            return Err(format!("no mark price of {} newer than 5 s, send it again", s.name()));
        }
        let acc = &mut self.accounts[a];
        remember(&mut acc.decisions, &t.id);
        (acc.decided_ms, acc.state, acc.active, acc.error) = (Some(t.decided_ms.unwrap_or(sent)), t.state, t.active, None);
        let id = &t.id;
        if t.hold {
            self.event(now, Some(a), "decision", &format!("{id}: hold"));
            return Ok(true);
        }
        let acc = &mut self.accounts[a];
        let old: Vec<u64> = acc.paper.orders.values().filter(|o| o.target && o.status == Status::Sent).map(|o| o.n).collect();
        let gone = old.iter().filter_map(|n| acc.paper.orders.remove(n)).map(|o| Gone(o, format!("replaced by decision {id}"))).collect();
        let plan = acc.paper.plan(&weights, &self.coins);
        self.book_out(a, vec![], gone, vec![], now);
        for name in unlisted {
            let text = format!("{name}: does not trade at the exchange now");
            self.event(now, Some(a), "reject", &text);
            self.accounts[a].error = Some(text);
        }
        let gross: f64 = weights.values().map(|w| w.abs()).sum();
        self.event(now, Some(a), "decision", &format!("{id}: {} orders for {} symbols, gross {gross:.2}, {} changes too small", plan.legs.len(),
                                                      weights.len(), plan.small));
        for l in plan.legs {
            let mut sent_now = self.accounts[a].paper.orders.values().rev().filter(|o| o.target);
            let close = if l.after { sent_now.find(|o| o.symbol == l.symbol).map(|o| o.n) } else { None };
            let side = if l.qty > 0.0 { Side::Buy } else { Side::Sell };
            self.send(a, Order { n: 0, id: id.clone(), symbol: l.symbol, side, kind: Kind::Market, qty: l.qty.abs(), filled: 0.0, price: None,
                                 stop_price: None, reduce_only: l.reduce, status: Status::Sent, time: sent,
                                 decided_ms: t.decided_ms.unwrap_or(sent), expires_ms: None, group_id: None, arrive: 0, mid: None,
                                 cancel_at: None, depth: 0, after: close, target: true });
        }
        Ok(true)
    }

    fn send(&mut self, a: usize, mut o: Order) {
        o.n = self.next_order;
        self.next_order += 1;
        let f = self.feeds.entry(o.symbol).or_default();
        f.accounts.insert(a);
        if let Some(b) = f.book.as_ref().filter(|b| b.time > o.time - FRESH_MS) {
            (o.mid, o.arrive) = (b.mid(), o.time + self.order_ms);
        } // else cold: see `meet`
        self.accounts[a].paper.orders.insert(o.n, o);
        self.version += 1;
    }

    /// false: this id was sent before.
    pub fn order(&mut self, r: NewOrder, sent: i64, now: i64) -> Result<bool, Bad> {
        let Some(&a) = self.index.get(&r.account) else { return Err((404, format!("no account {}", r.account))) };
        if r.id.is_empty() || r.id.len() > 200 || r.id.contains('/') {
            return bad("id is 1 to 200 characters without a slash");
        }
        let acc = &self.accounts[a];
        if acc.order_ids.contains(&r.id) || acc.paper.orders.values().any(|o| o.id == r.id) {
            return Ok(false);
        }
        let Some(symbol) = self.listed(&r.symbol) else { return bad(format!("{} does not trade at the exchange now", r.symbol)) };
        let positive = |x: Option<f64>| x.is_none_or(|x| x.is_finite() && x > 0.0);
        if !positive(r.quantity) || !positive(r.price) || !positive(r.stop_price) {
            return bad("quantity, price and stop_price are positive numbers");
        }
        let (limit, stop) = (r.kind == Kind::Limit, matches!(r.kind, Kind::StopMarket | Kind::TakeProfitMarket));
        if r.price.is_some() != limit || r.stop_price.is_some() != stop {
            return bad("price goes with LIMIT, stop_price with STOP_MARKET and TAKE_PROFIT_MARKET, and neither with MARKET");
        }
        if r.expires_ms.is_some_and(|t| t <= now) {
            return bad("expires_ms has passed");
        }
        if acc.paper.orders.len() >= 1_000 {
            return bad("the account has 1000 open orders");
        }
        let qty = match (r.quantity, r.weight) {
            (Some(q), None) => q,
            (None, Some(w)) if w.is_finite() && w != 0.0 && w.abs() <= 125.0 => {
                if !self.fresh_mark(symbol, now) {
                    return Err((409, format!("no mark price of {} newer than 5 s, send it again", r.symbol)));
                }
                let (Some(rule), Some(m)) = (self.coins.rule(symbol), self.coins.mark(symbol)) else { return bad("no mark price") };
                rule.step.floor(w.abs() * acc.paper.value(&self.coins).0.max(0.0) / r.price.or(r.stop_price).unwrap_or(m.mark))
            }
            _ => return bad("send either quantity or weight"),
        };
        if qty <= 0.0 {
            return bad("that weight is less than one lot");
        }
        remember(&mut self.accounts[a].order_ids, &r.id);
        self.send(a, Order { n: 0, id: r.id, symbol, side: r.side, kind: r.kind, qty, filled: 0.0, price: r.price, stop_price: r.stop_price,
                             reduce_only: r.reduce_only, status: Status::Sent, time: sent, decided_ms: r.decided_ms.unwrap_or(sent),
                             expires_ms: r.expires_ms, group_id: r.group_id, arrive: 0, mid: None, cancel_at: None, depth: 0, after: None,
                             target: false });
        Ok(true)
    }

    /// The cancel reaches the exchange one latency later; until then the order can still fill.
    pub fn cancel(&mut self, name: &str, id: &str, now: i64) -> Result<i64, Bad> {
        let Some(&a) = self.index.get(name) else { return Err((404, format!("no account {name}"))) };
        let (at, mut any) = (now + self.order_ms, false);
        for o in self.accounts[a].paper.orders.values_mut().filter(|o| o.id == id) {
            (o.cancel_at, any) = (Some(o.cancel_at.unwrap_or(at)), true);
        }
        if !any {
            return Err((404, format!("{name} has no open order {id}")));
        }
        self.version += 1;
        Ok(at)
    }

    // --- views -----------------------------------------------------------------------------------------------------------------

    pub fn list(&self) -> Vec<u8> {
        let rows: Vec<Row> = self.accounts.iter().map(|a| a.row(&self.coins)).collect();
        serde_json::to_vec(&rows).unwrap_or_default()
    }

    pub fn detail(&self, name: &str) -> Option<Value> {
        let a = &self.accounts[*self.index.get(name)?];
        let mut v = serde_json::to_value(a.row(&self.coins)).ok()?;
        let eq = v["equity"].as_f64()?;
        v["positions"] = a.paper.positions.iter().map(|(&s, p)| {
            let mark = self.coins.mark(s).map_or(p.entry, |m| m.mark);
            json!({"symbol": s, "qty": p.qty, "entry": p.entry, "mark": mark, "upnl": p.qty * (mark - p.entry),
                   "weight": if eq > 0.0 { p.qty * mark / eq } else { 0.0 }, "liquidation": a.paper.liquidation(&self.coins, s)})
        }).collect();
        v["orders"] = a.paper.orders.values().map(|o| json!({
            "id": o.id, "symbol": o.symbol, "side": o.side, "type": o.kind, "qty": o.qty, "filled": o.filled, "price": o.price,
            "stop_price": o.stop_price, "reduce_only": o.reduce_only, "status": o.status, "time": o.time, "expires_ms": o.expires_ms,
            "group_id": o.group_id})).collect();
        v["recent"] = serde_json::to_value(&a.recent).ok()?;
        v["equity_hourly"] = serde_json::to_value(&a.hourly).ok()?;
        Some(v)
    }

    pub fn marks(&self) -> BTreeMap<Sym, Mark> {
        self.coins.iter().filter_map(|(s, c)| Some((s, c.mark?))).collect()
    }

    /// Orders on their way.
    pub fn pending(&self) -> usize {
        self.accounts.iter().flat_map(|a| a.paper.orders.values()).filter(|o| o.status == Status::Sent).count()
    }

    // --- market data --------------------------------------------------------------------------------------------------------------

    pub fn on_book(&mut self, s: Sym, book: Book) {
        let f = self.feeds.entry(s).or_default();
        if f.book.as_ref().is_some_and(|b| b.time > book.time) {
            return;
        }
        f.book = Some(book);
        f.copies.clear();
        for a in f.accounts.clone() {
            let f = self.feeds.entry(s).or_default();
            let Some(mut book) = f.copies.remove(&a).or_else(|| f.book.clone()) else { return };
            self.meet(a, s, &mut book);
            self.feeds.entry(s).or_default().copies.insert(a, book);
        }
    }

    /// A deeper book from REST; it does not replace the stream's.
    pub fn on_depth(&mut self, s: Sym, book: Book) {
        let f = self.feeds.entry(s).or_default();
        f.asked = 0;
        f.accounts.clone().into_iter().for_each(|a| self.meet(a, s, &mut book.clone()));
    }

    /// The orders of account `a` that this book can fill, in the order they were sent.
    fn meet(&mut self, a: usize, s: Sym, book: &mut Book) {
        let now = book.time;
        self.lapse(a, s, now);
        if !self.ruled || self.parked.contains_key(&s) {
            return;
        }
        let ids: Vec<u64> = self.accounts[a].paper.orders.values()
            .filter(|o| o.symbol == s && matches!(o.status, Status::Sent | Status::Triggered)).map(|o| o.n).collect();
        let marked = self.coins.mark(s).is_some_and(|m| m.time > now - MARK_FRESH_MS);
        for n in ids {
            let (p, coins) = (&mut self.accounts[a].paper, &self.coins);
            let Some(o) = p.orders.get_mut(&n) else { continue };
            if o.status == Status::Triggered {
                if now >= o.arrive {
                    let (group, mut fills, mut gone) = (o.group_id.clone(), vec![], vec![]);
                    p.fire(n, Some(book), now, None, coins, &mut fills, &mut gone);
                    let groups = group.filter(|_| !fills.is_empty()).into_iter().collect();
                    self.book_out(a, fills, gone, groups, now);
                    self.reindex(a, s);
                }
                continue;
            }
            if o.arrive == 0 && now >= o.time {
                (o.mid, o.arrive) = (book.mid(), now + self.order_ms);
            }
            let (after, ready) = (o.after, o.arrive > 0 && now >= o.arrive && marked && book.limit >= o.depth);
            if !ready || after.is_some_and(|c| p.orders.contains_key(&c)) {
                continue;
            }
            let Some(mut o) = p.orders.remove(&n) else { continue };
            match p.place(o.clone(), book, coins, now) {
                Ok(fill) => {
                    if now - o.time > QUIET_MS {
                        self.event(now, Some(a), "gap", &format!("{}: met its first book {} s after it was sent", describe(&o), (now - o.time) / 1000));
                    }
                    let groups = o.group_id.filter(|_| fill.is_some()).into_iter().collect();
                    self.version += 1;
                    self.book_out(a, fill.into_iter().collect(), vec![], groups, now);
                }
                Err(Reject::Thin(_)) if DEPTHS.iter().any(|&d| d > book.limit.max(o.depth)) => {
                    o.depth = DEPTHS.into_iter().find(|&d| d > book.limit.max(o.depth)).unwrap_or(0);
                    p.orders.insert(n, o);
                }
                // what this decision reduces may still be on its way and free the margin
                Err(Reject::Margin(_)) if o.target && p.orders.values().any(|x| x.target && x.reduce_only && x.status == Status::Sent) => {
                    p.orders.insert(n, o);
                }
                Err(e) => {
                    self.refuse(a, &o, e.text(), now);
                    let next: Vec<u64> = self.accounts[a].paper.orders.values().filter(|x| x.after == Some(n)).map(|x| x.n).collect();
                    for x in next { // a flip whose close was refused must not go on
                        self.accounts[a].paper.orders.remove(&x);
                    }
                }
            }
            self.reindex(a, s);
        }
    }

    pub fn on_trade(&mut self, s: Sym, price: f64, qty: f64, now: i64) {
        let f = self.feeds.entry(s).or_default();
        f.last = Some(price);
        if !self.ruled || self.parked.contains_key(&s) {
            return;
        }
        for a in self.feeds[&s].accounts.clone() {
            self.lapse(a, s, now);
            let p = &mut self.accounts[a].paper;
            if !p.orders.values().any(|o| o.symbol == s && o.status != Status::Sent) {
                continue;
            }
            let groups: HashMap<String, String> = p.orders.values().filter_map(|o| Some((o.id.clone(), o.group_id.clone()?))).collect();
            let Some(Feed { book, copies, .. }) = self.feeds.get_mut(&s) else { continue };
            let book = match book.as_ref().filter(|b| b.time > now - TRIGGER_FRESH_MS) {
                Some(b) => Some(copies.entry(a).or_insert_with(|| b.clone())),
                None => None,
            };
            let armed = |p: &Paper| p.orders.values().filter(|o| o.symbol == s && o.status == Status::Armed).count();
            let before = armed(p);
            let (fills, gone) = p.on_trade(s, price, qty, now, book, &self.coins);
            if armed(p) != before {
                self.version += 1; // a stop that triggered must not be undone
            }
            let hit = fills.iter().filter_map(|f| groups.get(&f.order_id).cloned()).collect::<BTreeSet<_>>().into_iter().collect();
            if !fills.is_empty() || !gone.is_empty() {
                self.book_out(a, fills, gone, hit, now);
                self.reindex(a, s);
            }
        }
    }

    /// Cancels and expiries that have reached the exchange by `now`.
    fn lapse(&mut self, a: usize, s: Sym, now: i64) {
        let p = &mut self.accounts[a].paper;
        let due = |o: &Order| o.symbol == s && (o.cancel_at.is_some_and(|t| t <= now) || o.expires_ms.is_some_and(|t| t <= now));
        let ids: Vec<u64> = p.orders.values().filter(|o| due(o)).map(|o| o.n).collect();
        if ids.is_empty() {
            return;
        }
        let gone = ids.iter().filter_map(|n| p.orders.remove(n)).map(|o| {
            let why = if o.cancel_at.is_some_and(|t| t <= now) { "cancelled" } else { "expired" };
            Gone(o, why.into())
        }).collect();
        self.book_out(a, vec![], gone, vec![], now);
    }

    fn held(&self, s: Sym) -> bool {
        self.accounts.iter().any(|a| a.paper.positions.contains_key(&s))
    }

    /// A mark price. When the next settlement moved on, the last one is charged at the rate published just before it.
    pub fn on_mark(&mut self, s: Sym, m: Mark) {
        if self.last_data > 0 && m.time - self.last_data > QUIET_MS {
            self.event(m.time, None, "gap", &format!("no market data for {:.1} minutes", (m.time - self.last_data) as f64 / 6e4));
        }
        self.last_data = self.last_data.max(m.time);
        if let Some(p) = self.parked.get_mut(&s) {
            *p = m;
            return;
        }
        let old = self.coins.mark(s);
        if old.is_some_and(|o| o.time > m.time) {
            return;
        }
        if let Some(o) = old.filter(|o| o.next_funding > 0 && m.next_funding > o.next_funding && self.held(s)) {
            if m.time - o.time > GAP_MS {
                self.parked.insert(s, m); // nothing trades in it until `settled` has the real rates
                return;
            }
            self.settle(s, m.mark, o.rate);
        }
        self.coins.at(s).mark = Some(m);
        self.moved = true;
    }

    fn settle(&mut self, s: Sym, mark: f64, rate: f64) {
        for a in self.accounts.iter_mut().filter(|a| rate != 0.0 && a.paper.positions.contains_key(&s)) {
            let pay = a.paper.settle(s, mark, rate);
            a.paid.push((s, rate, pay));
            self.version += 1;
        }
    }

    /// Symbols whose missed funding is wanted, from this time on.
    pub fn missed(&self) -> Vec<(Sym, i64)> {
        self.parked.keys().map(|&s| (s, self.coins.mark(s).map_or(0, |m| m.next_funding))).collect()
    }

    /// The settlements missed in a gap: (time, rate, mark if known), oldest first.
    pub fn settled(&mut self, s: Sym, rows: &[(i64, f64, Option<f64>)]) {
        let (Some(new), Some(old)) = (self.parked.remove(&s), self.coins.mark(s)) else { return };
        for &(_, rate, mark) in rows.iter().filter(|r| r.0 >= old.next_funding && r.0 < new.next_funding) {
            self.settle(s, mark.unwrap_or(old.mark), rate);
        }
        self.coins.at(s).mark = Some(new);
        self.moved = true;
    }

    fn log_funding(&mut self, now: i64) {
        for a in 0..self.accounts.len() {
            let mut paid = std::mem::take(&mut self.accounts[a].paid);
            if paid.is_empty() {
                continue;
            }
            paid.sort_by(|x, y| y.2.abs().total_cmp(&x.2.abs()));
            let sum: f64 = paid.iter().map(|p| p.2).sum();
            let most: Vec<String> = paid.iter().take(5).map(|(s, r, x)| format!("{} {:.4}% {x:+.4}", s.name(), r * 100.0)).collect();
            let more = if paid.len() > 5 { ", ..." } else { "" };
            let text = format!("{} {:.4} USDT at {} settlements: {}{more}", if sum >= 0.0 { "paid" } else { "received" }, sum.abs(), paid.len(),
                               most.join(", "));
            self.event(now, Some(a), "funding", &text);
        }
    }

    /// The exchange's order rules, read every hour. A symbol that is gone from them and has no mark any more was delisted:
    /// its positions are closed at the last mark, as pradolab/xs/books.py does.
    pub fn set_rules(&mut self, rules: Vec<(Sym, Rule)>, now: i64) {
        self.ruled = true;
        for i in 0..self.coins.iter().count() {
            self.coins.at(Sym(i as u32)).rule = None;
        }
        rules.into_iter().for_each(|(s, r)| self.coins.at(s).rule = Some(r));
        for s in self.used() {
            let Some(m) = self.coins.mark(s).filter(|m| self.coins.rule(s).is_none() && m.time < now - GAP_MS && now - self.last_data < QUIET_MS)
            else { continue };
            for a in 0..self.accounts.len() {
                let p = &mut self.accounts[a].paper;
                let ids: Vec<u64> = p.orders.values().filter(|o| o.symbol == s).map(|o| o.n).collect();
                let gone = ids.iter().filter_map(|n| p.orders.remove(n)).map(|o| Gone(o, "delisted".into())).collect();
                let (q, bps) = (p.qty(s), p.taker_bps);
                let fill = (q != 0.0).then(|| p.close(s, q, m.mark, bps, now, "delisted"));
                if let Some(f) = &fill {
                    self.event(now, Some(a), "gone", &format!("{} was delisted: {} closed at its last mark {}", s.name(), f.qty, m.mark));
                }
                self.book_out(a, fill.into_iter().collect(), gone, vec![], now);
            }
        }
    }

    // --- time -----------------------------------------------------------------------------------------------------------------------

    /// Once a second: cancels and expiries, liquidations, drawdowns, the hourly equity row.
    pub fn tick(&mut self, now: i64) {
        let waiting: Vec<(usize, Sym)> = self.feeds.iter().flat_map(|(&s, f)| f.accounts.iter().map(move |&a| (a, s))).collect();
        waiting.into_iter().for_each(|(a, s)| self.lapse(a, s, now));
        let hour = now / HOUR_MS != self.hour && now - self.last_data < FRESH_MS;
        if !self.ruled || !self.parked.is_empty() || !(self.moved || hour) {
            return;
        }
        self.moved = false;
        let mut row = serde_json::Map::new();
        for a in 0..self.accounts.len() {
            let (fills, gone) = self.accounts[a].paper.liquidate(&self.coins, now);
            self.book_out(a, fills, gone, vec![], now);
            let eq = self.accounts[a].paper.value(&self.coins).0;
            self.accounts[a].measure(eq, now);
            if hour {
                let eq = (eq * 1e4).round() / 1e4;
                row.insert(self.accounts[a].name.clone(), eq.into());
                push(&mut self.accounts[a].hourly, (now, eq), KEEP_HOURS);
            }
        }
        if hour {
            self.hour = now / HOUR_MS;
            if !row.is_empty() {
                line(&mut self.rows[2], &json!({"seq": self.seq, "time": now, "equity": row}));
                self.seq += 1;
            }
            self.version += 1;
        }
    }

    /// The live data the accounts need now.
    pub fn wanted(&mut self, now: i64) -> Wanted {
        let mut w = Wanted { marks: self.used(), ..Default::default() };
        let mut books = vec![]; // (since when an order waits for it, symbol)
        for (&s, f) in self.feeds.iter_mut() {
            let mut since = None::<i64>;
            for o in f.accounts.iter().flat_map(|&a| self.accounts[a].paper.orders.values()).filter(|o| o.symbol == s) {
                let near = |o: &Order| f.last.zip(o.stop_price).is_some_and(|(l, p)| (l / p - 1.0).abs() < NEAR);
                if o.status != Status::Sent {
                    w.trades.insert(s);
                }
                if matches!(o.status, Status::Sent | Status::Triggered) || o.status == Status::Armed && near(o) {
                    since = Some(since.map_or(o.time, |t| t.min(o.time)));
                }
            }
            if let Some(t) = since {
                books.push((t, s));
                f.book_until = now + BOOK_GRACE_MS;
            }
        }
        books.sort();
        w.books = books.into_iter().take(MAX_BOOKS).map(|b| b.1).collect();
        let warm: Vec<Sym> = self.feeds.iter().filter(|(s, f)| f.book_until > now && !w.books.contains(s)).map(|(&s, _)| s).collect();
        if warm.len() + w.books.len() <= MAX_BOOKS {
            w.books.extend(warm);
        }
        w
    }

    /// Books to ask REST for: (symbol, levels). For orders the stream's 20 levels cannot fill, and when it is silent.
    pub fn depth_wanted(&mut self, now: i64, open: &BTreeSet<Sym>) -> Vec<(Sym, u32)> {
        let mut out = vec![];
        for (&s, f) in self.feeds.iter_mut().filter(|(s, f)| now - f.asked > ASK_MS && open.contains(s)) {
            let waits = f.accounts.iter().flat_map(|&a| self.accounts[a].paper.orders.values())
                .filter(|o| o.symbol == s && matches!(o.status, Status::Sent | Status::Triggered));
            let quiet = f.book.as_ref().is_none_or(|b| now - b.time > ASK_MS);
            let need = waits.map(|o| if quiet && now - o.time.max(o.arrive) > ASK_MS { o.depth.max(DEPTHS[0]) } else { o.depth }).max();
            if let Some(d) = need.filter(|&d| d > 0) {
                f.asked = now;
                out.push((s, d));
            }
        }
        out
    }
}

fn push<T>(q: &mut VecDeque<T>, x: T, keep: usize) {
    if q.len() >= keep {
        q.pop_front();
    }
    q.push_back(x);
}

fn line(out: &mut Vec<u8>, row: &impl Serialize) {
    serde_json::to_writer(&mut *out, row).expect("a log row is plain data");
    out.push(b'\n');
}

fn describe(o: &Order) -> String {
    let kind = serde_json::to_value(o.kind).ok().and_then(|v| v.as_str().map(str::to_owned)).unwrap_or_default();
    let at = o.price.or(o.stop_price).map(|p| format!(" at {p}")).unwrap_or_default();
    format!("{} {} {} {kind}{at} ({})", if o.side == Side::Buy { "BUY" } else { "SELL" }, o.qty, o.symbol.name(), o.id)
}
