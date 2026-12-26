//! One paper account: orders against a book, fees, positions, margin, funding, liquidation. No IO.
//!
//! This is pradolab/paper/core.py in Rust for cross margin; tests/parity.rs replays that module's own results
//! (tests/test_desk_parity.py writes them). Its module doc explains the matching rules; what differs here:
//! - stops are STOP_MARKET and TAKE_PROFIT_MARKET on the last trade price. Once triggered they behave like the triggered
//!   trailing stop there: they take what the book holds, never better than the trade at hand, the rest on the next books;
//! - a book too thin for a market order is `Reject::Thin`, so that the caller can come back with a deeper one.
use std::collections::{BTreeMap, HashMap};
use std::sync::RwLock;

use serde::{Deserialize, Deserializer, Serialize, Serializer};

pub const DUST: f64 = 1e-9; // quantities are rounded to this, so that 0.003 - 0.001 - 0.002 is flat
const EDGE: f64 = 1e-9;
const DEFAULT_MMR: f64 = 0.025; // as pradolab/backtest/engine.py, for a symbol without margin tiers

// --- symbols ---------------------------------------------------------------------------------------------------------

/// A symbol as a small number; its text is kept once, for the life of the process.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct Sym(pub u32);

type Names = (Vec<&'static str>, Option<HashMap<&'static str, u32>>);
static NAMES: RwLock<Names> = RwLock::new((Vec::new(), None));

impl Sym {
    /// Only for names from the exchange or our own files: they are never freed.
    pub fn new(name: &str) -> Sym {
        if let Some(s) = Sym::find(name) {
            return s;
        }
        let mut n = NAMES.write().unwrap();
        if let Some(&i) = n.1.as_ref().and_then(|m| m.get(name)) {
            return Sym(i);
        }
        let (i, name) = (n.0.len() as u32, &*Box::leak(name.to_owned().into_boxed_str()));
        n.0.push(name);
        n.1.get_or_insert_default().insert(name, i);
        Sym(i)
    }

    pub fn find(name: &str) -> Option<Sym> {
        NAMES.read().unwrap().1.as_ref()?.get(name).map(|&i| Sym(i))
    }

    pub fn name(self) -> &'static str {
        NAMES.read().unwrap().0[self.0 as usize]
    }
}

impl Serialize for Sym {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_str(self.name())
    }
}

impl<'de> Deserialize<'de> for Sym {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Sym, D::Error> {
        Ok(Sym::new(&String::deserialize(d)?))
    }
}

// --- what the exchange sets per symbol ---------------------------------------------------------------------------------

/// A margin tier: up to `cap` USDT of notional (pradolab.record.futures.load_brackets), ascending.
#[derive(Clone, Copy, Debug, Deserialize)]
pub struct Tier {
    pub cap: f64,
    pub mmr: f64,
    pub cum: f64,
    pub max_leverage: f64,
}

/// A decimal step such as "0.001", kept exact as k / 10^d.
#[derive(Clone, Copy, Debug)]
pub struct Step {
    k: f64,
    pow: f64,
}

impl Step {
    pub fn parse(text: &str) -> Option<Step> {
        let (int, frac) = text.split_once('.').unwrap_or((text, ""));
        let frac = frac.trim_end_matches('0');
        let k: u64 = format!("{int}{frac}").parse().ok()?;
        (k > 0).then_some(Step { k: k as f64, pow: 10f64.powi(frac.len() as i32) })
    }

    pub fn value(self) -> f64 {
        self.k / self.pow
    }

    /// `x` rounded down to a multiple; within a billionth of a step it counts as the multiple above (0.3 is 3 x 0.1).
    pub fn floor(self, x: f64) -> f64 {
        (x / self.value() + 1e-9).floor() * self.k / self.pow
    }

    fn off(self, x: f64) -> bool {
        let n = x / self.value();
        (n - n.round()).abs() > 1e-6
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Rule {
    pub step: Step,
    pub tick: Step,
    pub min_qty: f64,
    pub min_notional: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Mark {
    pub mark: f64,
    pub rate: f64,
    pub next_funding: i64,
    pub time: i64,
}

#[derive(Clone, Default, Debug)]
pub struct Coin {
    pub tiers: Vec<Tier>,
    pub rule: Option<Rule>, // None: does not trade now
    pub mark: Option<Mark>,
}

/// Every symbol's margin tiers, order rules and last mark, by `Sym`.
#[derive(Default)]
pub struct Coins(Vec<Coin>);

impl Coins {
    pub fn get(&self, s: Sym) -> Option<&Coin> {
        self.0.get(s.0 as usize)
    }

    pub fn at(&mut self, s: Sym) -> &mut Coin {
        let i = s.0 as usize;
        if self.0.len() <= i {
            self.0.resize_with(i + 1, Coin::default);
        }
        &mut self.0[i]
    }

    pub fn iter(&self) -> impl Iterator<Item = (Sym, &Coin)> {
        self.0.iter().enumerate().map(|(i, c)| (Sym(i as u32), c))
    }

    pub fn mark(&self, s: Sym) -> Option<Mark> {
        self.get(s)?.mark
    }

    pub fn rule(&self, s: Sym) -> Option<Rule> {
        self.get(s)?.rule
    }

    fn tiers(&self, s: Sym) -> &[Tier] {
        self.get(s).map_or(&[], |c| &c.tiers)
    }

    /// (maintenance margin rate, amount) at this notional.
    fn bracket(&self, s: Sym, notional: f64) -> (f64, f64) {
        let t = self.tiers(s);
        t.iter().find(|b| notional <= b.cap).or(t.last()).map_or((DEFAULT_MMR, 0.0), |b| (b.mmr, b.cum))
    }

    /// Largest position the exchange accepts at this leverage.
    fn max_notional(&self, s: Sym, leverage: f64) -> f64 {
        let t = self.tiers(s);
        if t.is_empty() {
            return f64::INFINITY;
        }
        t.iter().filter(|b| b.max_leverage >= leverage).map(|b| b.cap).fold(0.0, f64::max)
    }
}

// --- the order book ----------------------------------------------------------------------------------------------------

/// `[price, size]` levels, best first, at the exchange's `time`; `limit`: how many levels a side were asked for.
#[derive(Clone, Default, Debug, Serialize, Deserialize)]
pub struct Book {
    pub time: i64,
    pub limit: u32,
    pub bids: Vec<[f64; 2]>,
    pub asks: Vec<[f64; 2]>,
}

impl Book {
    pub fn mid(&self) -> Option<f64> {
        Some((self.bids.first()?[0] + self.asks.first()?[0]) / 2.0)
    }

    fn side(&mut self, buy: bool) -> &mut Vec<[f64; 2]> {
        if buy { &mut self.asks } else { &mut self.bids }
    }
}

/// Takes up to `qty`, never past `limit`; removes what it took. Returns (quantity, quote).
fn walk(levels: &mut Vec<[f64; 2]>, qty: f64, buy: bool, limit: Option<f64>) -> (f64, f64) {
    let (mut got, mut quote) = (0.0, 0.0);
    for lvl in levels.iter_mut() {
        if got >= qty - DUST || limit.is_some_and(|l| if buy { lvl[0] > l } else { lvl[0] < l }) {
            break;
        }
        let take = lvl[1].min(qty - got);
        got += take;
        quote += take * lvl[0];
        lvl[1] -= take;
    }
    levels.retain(|l| l[1] > DUST);
    (got, quote)
}

/// Python's round(x, digits): the exact decimal value, halves to even.
fn round(x: f64, digits: usize) -> f64 {
    format!("{x:.digits$}").parse::<f64>().unwrap_or(x) + 0.0 // + 0.0: no -0.0
}

// --- orders and fills --------------------------------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub enum Side {
    #[serde(rename = "BUY")]
    Buy,
    #[serde(rename = "SELL")]
    Sell,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum Kind {
    Market,
    Limit,
    StopMarket,
    TakeProfitMarket,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Status {
    Sent,      // on its way: not at the exchange yet
    Open,      // a limit resting in the book
    Armed,     // a stop waiting for its price
    Triggered, // a stop that takes whatever the next books hold
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Order {
    pub n: u64,     // ours, growing
    pub id: String, // the caller's
    pub symbol: Sym,
    pub side: Side,
    #[serde(rename = "type")]
    pub kind: Kind,
    pub qty: f64,
    #[serde(default)]
    pub filled: f64,
    #[serde(default)]
    pub price: Option<f64>,
    #[serde(default)]
    pub stop_price: Option<f64>,
    #[serde(default)]
    pub reduce_only: bool,
    pub status: Status,
    pub time: i64, // when it was sent
    #[serde(default)]
    pub decided_ms: i64,
    #[serde(default)]
    pub expires_ms: Option<i64>,
    #[serde(default)]
    pub group_id: Option<String>,
    #[serde(default)]
    pub arrive: i64, // when it reaches the exchange
    #[serde(default)]
    pub mid: Option<f64>, // the mid when it was sent
    #[serde(default)]
    pub cancel_at: Option<i64>, // when a cancel reaches the exchange
    #[serde(default)]
    pub depth: u32, // levels it needs to see; 0: the stream's 20 will do
    #[serde(default)]
    pub after: Option<u64>, // the closing half of a flip must fill before this one
    #[serde(default)]
    pub target: bool, // from POST /targets
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Fill {
    pub seq: u64,
    pub time: i64,
    pub account: String,
    pub symbol: Sym,
    pub side: Side,
    pub qty: f64,
    pub price: f64,
    pub fee: f64,
    pub maker: bool,
    pub delay: f64,
    pub spread: f64,
    pub slippage: f64,
    pub realized: f64,
    pub decided_ms: i64,
    pub order_id: String,
    #[serde(default, skip_serializing_if = "is_zero")]
    pub liquidation: f64, // the maintenance margin a liquidation took
}

fn is_zero(x: &f64) -> bool {
    *x == 0.0
}

#[derive(Clone, Debug, PartialEq)]
pub enum Reject {
    Thin(String),   // the book shown is not deep enough
    Margin(String), // not enough free margin
    Other(String),
}

impl Reject {
    pub fn text(&self) -> &str {
        let (Reject::Thin(t) | Reject::Margin(t) | Reject::Other(t)) = self;
        t
    }
}

fn no<T>(text: impl Into<String>) -> Result<T, Reject> {
    Err(Reject::Other(text.into()))
}

/// Why an order left without being filled completely.
#[derive(Debug)]
pub struct Gone(pub Order, pub String);

// --- the account ---------------------------------------------------------------------------------------------------------

#[derive(Clone, Copy, Default, Debug, Serialize, Deserialize)]
pub struct Pos {
    pub qty: f64, // signed
    pub entry: f64,
}

#[derive(Clone, Default, Debug, Serialize, Deserialize)]
pub struct Paper {
    pub balance: f64,
    pub leverage: f64, // the setting per symbol is the smaller of this and the symbol's own maximum
    pub taker_bps: f64,
    pub maker_bps: f64,
    pub fees: f64,
    pub funding: f64, // > 0: paid
    pub realized: f64,
    pub delay: f64,
    pub spread: f64,
    pub slippage: f64,
    pub liquidation_fees: f64,
    pub liquidations: u32,
    pub positions: BTreeMap<Sym, Pos>,
    pub orders: BTreeMap<u64, Order>,
}

impl Paper {
    pub fn new(balance: f64, leverage: f64, taker_bps: f64, maker_bps: f64) -> Paper {
        Paper { balance, leverage, taker_bps, maker_bps, ..Default::default() }
    }

    pub fn qty(&self, s: Sym) -> f64 {
        self.positions.get(&s).map_or(0.0, |p| p.qty)
    }

    /// (equity, long plus short notional, long minus short notional, maintenance margin) at the marks.
    pub fn value(&self, coins: &Coins) -> (f64, f64, f64, f64) {
        let (mut eq, mut gross, mut net, mut maint) = (self.balance, 0.0, 0.0, 0.0);
        for (&s, p) in &self.positions {
            let m = price(coins, s, p);
            eq += p.qty * (m - p.entry);
            gross += p.qty.abs() * m;
            net += p.qty * m;
            maint += self.maint(coins, s, p.qty.abs() * m).0;
        }
        (eq, gross, net, maint)
    }

    fn maint(&self, coins: &Coins, s: Sym, notional: f64) -> (f64, f64, f64) {
        let (mmr, cum) = coins.bracket(s, notional);
        ((mmr * notional - cum).max(0.0), mmr, cum)
    }

    /// The mark at which this position is liquidated, the others held at their marks (Binance's cross formula).
    pub fn liquidation(&self, coins: &Coins, s: Sym) -> Option<f64> {
        let p = self.positions.get(&s)?;
        let mut wallet = self.balance;
        for (&o, op) in self.positions.iter().filter(|(o, _)| **o != s) {
            let m = price(coins, o, op);
            wallet += op.qty * (m - op.entry) - self.maint(coins, o, op.qty.abs() * m).0;
        }
        let (_, mmr, cum) = self.maint(coins, s, p.qty.abs() * price(coins, s, p));
        let w = wallet - p.qty * p.entry;
        let px = if p.qty > 0.0 { (-w - cum) / (p.qty * (1.0 - mmr)) } else { (w + cum) / (-p.qty * (1.0 + mmr)) };
        (px > 0.0).then_some(px)
    }

    fn lev(&self, coins: &Coins, s: Sym) -> f64 {
        coins.tiers(s).first().map_or(self.leverage, |t| self.leverage.min(t.max_leverage))
    }

    pub fn available(&self, coins: &Coins) -> f64 {
        let mut free = self.balance;
        for (&s, p) in &self.positions {
            let m = price(coins, s, p);
            free += p.qty * (m - p.entry) - p.qty.abs() * m / self.lev(coins, s);
        }
        // shortcut: every resting limit reserves margin unless it is reduce-only, also one that would reduce a position
        for o in self.orders.values().filter(|o| o.status == Status::Open && !o.reduce_only) {
            free -= (o.qty - o.filled) * o.price.unwrap_or(0.0) / self.lev(coins, o.symbol);
        }
        free
    }

    fn check_margin(&self, coins: &Coins, s: Sym, buy: bool, qty: f64, price: f64) -> Result<(), Reject> {
        let (q, lev) = (self.qty(s), self.lev(coins, s));
        let dq = if buy { qty } else { -qty };
        let opened = qty - if q * dq < 0.0 { qty.min(q.abs()) } else { 0.0 };
        if opened <= DUST {
            return Ok(());
        }
        let (need, avail) = (opened * price / lev, self.available(coins));
        if need > avail {
            return Err(Reject::Margin(format!("margin is insufficient: needs {need:.2} USDT at {lev}x, {avail:.2} is free")));
        }
        let cap = coins.max_notional(s, lev);
        if (q + dq).abs() * price > cap {
            return no(format!("larger than the exchange's {cap} USDT limit at {lev}x"));
        }
        Ok(())
    }

    /// How much a reduce-only order on this side may still trade.
    fn room(&self, s: Sym, buy: bool) -> f64 {
        let q = self.qty(s);
        if q * (if buy { 1.0 } else { -1.0 }) < 0.0 { q.abs() } else { 0.0 }
    }

    fn check_rules(&self, coins: &Coins, o: &Order, qty: f64, touch: f64) -> Result<(), Reject> {
        let Some(r) = coins.rule(o.symbol) else { return no("does not trade at the exchange now") };
        if o.reduce_only && o.stop_price.is_none() && qty >= self.qty(o.symbol).abs() - DUST {
            return Ok(()); // closing all of it is always allowed
        }
        if r.step.off(qty) {
            return no(format!("quantity {qty} is not a multiple of {}", r.step.value()));
        }
        if qty < r.min_qty - DUST {
            return no(format!("quantity {qty} is below the smallest order, {}", r.min_qty));
        }
        if let Some(p) = [o.price, o.stop_price].into_iter().flatten().find(|&p| r.tick.off(p)) {
            return no(format!("price {p} is not a multiple of the tick {}", r.tick.value()));
        }
        let value = qty * o.price.or(o.stop_price).unwrap_or(touch);
        if !o.reduce_only && value < r.min_notional {
            return no(format!("worth {value:.2} USDT, the smallest order is {}", r.min_notional));
        }
        Ok(())
    }

    /// The order reaches the exchange and meets `book`, from which it removes what it takes. A limit's rest stays in
    /// `orders`, and so does a stop; `now`: the exchange's time.
    pub fn place(&mut self, mut o: Order, book: &mut Book, coins: &Coins, now: i64) -> Result<Option<Fill>, Reject> {
        let (s, buy, mid) = (o.symbol, o.side == Side::Buy, book.mid());
        let stop = matches!(o.kind, Kind::StopMarket | Kind::TakeProfitMarket);
        let mut qty = o.qty;
        if o.reduce_only && !stop { // a protective stop may wait for its position
            let room = self.room(s, buy);
            if room <= DUST {
                return no("reduce-only, but there is no position to reduce");
            }
            qty = qty.min(room);
        }
        let levels = book.side(buy);
        let (Some(&[touch, _]), Some(&[last, _])) = (levels.first(), levels.last()) else {
            return Err(Reject::Thin("nobody quotes that side of the book".into()));
        };
        self.check_rules(coins, &o, qty, touch)?;
        if let (true, Some(at)) = (stop, o.stop_price) {
            if triggers(&o, mid.unwrap_or(touch)) {
                return no(format!("would trigger at once: the price is {} already", mid.unwrap_or(touch)));
            }
            if !o.reduce_only {
                self.check_margin(coins, s, buy, qty, at)?;
            }
            (o.status, o.arrive) = (Status::Armed, now);
            self.orders.insert(o.n, o);
            return Ok(None);
        }
        let mut at = o.price.unwrap_or(touch); // a price the order cannot beat, for the margin check
        if o.price.is_none_or(|p| if buy { p > last } else { p < last }) { // a limit's rest would rest past what we see
            let (got, quote) = walk(&mut levels.clone(), qty, buy, None);
            if got < qty - DUST {
                return Err(Reject::Thin(format!("book too thin: {} levels hold {got} of {qty}", levels.len())));
            }
            at = o.price.unwrap_or(quote / got);
        }
        if !o.reduce_only { // a sell fills at bids above its limit
            self.check_margin(coins, s, buy, qty, if buy { at } else { at.max(touch) })?;
        }
        o.qty = qty;
        let (limit, arrival) = (o.price, o.mid);
        let fill = self.take(&mut o, book, qty, now, limit, mid, arrival);
        if o.filled < o.qty - DUST {
            (o.status, o.arrive) = (Status::Open, now);
            self.orders.insert(o.n, o);
        }
        Ok(fill)
    }

    /// `o` takes `qty` as a taker; `mid`: the book's, `arrival`: the one when the order was sent.
    #[allow(clippy::too_many_arguments)]
    fn take(&mut self, o: &mut Order, book: &mut Book, qty: f64, now: i64, limit: Option<f64>, mid: Option<f64>,
            arrival: Option<f64>) -> Option<Fill> {
        let buy = o.side == Side::Buy;
        let levels = book.side(buy);
        let touch = levels.first()?[0];
        let (got, quote) = walk(levels, qty, buy, limit);
        if got <= DUST {
            return None;
        }
        let px = round(quote / got, 8);
        let mut f = self.fill(o.symbol, o.side, got, px, self.taker_bps, now, o.decided_ms, &o.id);
        let (m, dq) = (mid.unwrap_or(touch), if buy { got } else { -got }); // one side is empty: no spread to speak of
        f.spread = round((touch - m) * dq, 8);
        f.slippage = round((px - touch) * dq, 8);
        f.delay = arrival.map_or(0.0, |a| round((m - a) * dq, 8));
        self.spread += f.spread;
        self.slippage += f.slippage;
        self.delay += f.delay;
        o.filled = round(o.filled + got, 9);
        Some(f)
    }

    #[allow(clippy::too_many_arguments)]
    fn fill(&mut self, s: Sym, side: Side, qty: f64, price: f64, bps: f64, now: i64, decided_ms: i64, id: &str) -> Fill {
        let p = self.positions.entry(s).or_default();
        let (q, dq) = (p.qty, if side == Side::Buy { qty } else { -qty });
        let fee = qty * price * (bps / 1e4);
        let closed = if q * dq < 0.0 { qty.min(q.abs()) } else { 0.0 };
        let realized = closed * (price - p.entry) * if q > 0.0 { 1.0 } else { -1.0 } + 0.0;
        let opened = qty - closed;
        if opened > DUST {
            p.entry = if closed > 0.0 || q == 0.0 { price } else { (q.abs() * p.entry + opened * price) / (q.abs() + opened) };
        }
        p.qty = round(q + dq, 9);
        if p.qty == 0.0 {
            self.positions.remove(&s);
        }
        self.balance += realized - fee;
        self.fees += fee;
        self.realized += realized;
        Fill { seq: 0, time: now, account: String::new(), symbol: s, side, qty, price, fee, maker: false, delay: 0.0,
               spread: 0.0, slippage: 0.0, realized, decided_ms, order_id: id.to_owned(), liquidation: 0.0 }
    }

    // --- market data -----------------------------------------------------------------------------------------------------

    /// A public trade: fills the resting limits it printed strictly through (best price first, up to its size), then
    /// triggers stops, which take from `book` (None: none fresh enough).
    pub fn on_trade(&mut self, s: Sym, price: f64, qty: f64, now: i64, mut book: Option<&mut Book>, coins: &Coins)
                    -> (Vec<Fill>, Vec<Gone>) {
        let (mut fills, mut gone, mut left) = (vec![], vec![], qty);
        let mut limits: Vec<(f64, u64)> = self.orders.values()
            .filter(|o| o.symbol == s && o.status == Status::Open && o.arrive <= now) // trades and books come on two connections
            .filter_map(|o| Some((o.price?, o.side == Side::Buy, o.n)))
            .filter(|&(p, buy, _)| if buy { price < p } else { price > p })
            .map(|(p, buy, n)| (if buy { -p } else { p }, n)).collect();
        limits.sort_by(|a, b| a.0.total_cmp(&b.0));
        for (_, n) in limits {
            if left <= DUST {
                break;
            }
            let Some(mut o) = self.orders.remove(&n) else { continue };
            let mut take = (o.qty - o.filled).min(left);
            if o.reduce_only {
                let room = self.room(s, o.side == Side::Buy);
                if room <= DUST {
                    gone.push(Gone(o, "no position left to reduce".into()));
                    continue;
                }
                take = take.min(room);
            }
            left -= take;
            let mut f = self.fill(s, o.side, take, o.price.unwrap_or(price), self.maker_bps, now, o.decided_ms, &o.id);
            f.maker = true;
            fills.push(f);
            o.filled = round(o.filled + take, 9);
            if o.filled < o.qty - DUST {
                self.orders.insert(n, o);
            }
        }
        let stops: Vec<u64> = self.orders.values().filter(|o| o.symbol == s
            && (o.status == Status::Triggered || o.status == Status::Armed && o.arrive <= now && triggers(o, price))).map(|o| o.n).collect();
        for n in stops {
            self.fire(n, book.as_deref_mut(), now, Some(price), coins, &mut fills, &mut gone);
        }
        (fills, gone)
    }

    /// A triggered stop takes what the book holds; the rest stays triggered for the next one. `price`: the trade at hand,
    /// newer than the book, so no level counts as better than it. It expires only when it cannot trade at all.
    #[allow(clippy::too_many_arguments)]
    pub fn fire(&mut self, n: u64, book: Option<&mut Book>, now: i64, price: Option<f64>, coins: &Coins, fills: &mut Vec<Fill>,
                gone: &mut Vec<Gone>) {
        let Some(mut o) = self.orders.remove(&n) else { return };
        let (buy, first, mid) = (o.side == Side::Buy, o.status != Status::Triggered, book.as_ref().and_then(|b| b.mid()));
        if first {
            (o.status, o.arrive) = (Status::Triggered, now);
        }
        let mut none = Book::default();
        let book = book.unwrap_or(&mut none);
        let levels = book.side(buy);
        if let Some(p) = price {
            levels.iter_mut().for_each(|l| l[0] = if buy { l[0].max(p) } else { l[0].min(p) });
        }
        let touch = levels.first().map(|l| l[0]);
        let mut left = o.qty - o.filled;
        if o.reduce_only {
            let room = self.room(o.symbol, buy);
            if room <= DUST {
                return gone.push(Gone(o, "no position left to reduce".into()));
            }
            left = left.min(room);
            o.qty = round(o.filled + left, 9);
        } else if first && let Err(e) = self.check_margin(coins, o.symbol, buy, left, touch.or(price).unwrap_or(0.0)) {
            return gone.push(Gone(o, e.text().to_owned()));
        }
        fills.extend(self.take(&mut o, book, left, now, None, mid, None));
        if o.filled < o.qty - DUST {
            self.orders.insert(n, o);
        }
    }

    /// Pays (> 0) or receives the funding of one settlement.
    pub fn settle(&mut self, s: Sym, mark: f64, rate: f64) -> f64 {
        let pay = self.qty(s) * mark * rate;
        self.balance -= pay;
        self.funding += pay;
        pay
    }

    /// Liquidates what the marks crossed: closed at the liquidation price without a fee, the rest of the maintenance
    /// margin is lost. The symbol's orders at the exchange are cancelled first. After one liquidation the account is worth
    /// exactly the maintenance margin of the others, so they go too: EDGE keeps rounding from deciding that.
    pub fn liquidate(&mut self, coins: &Coins, now: i64) -> (Vec<Fill>, Vec<Gone>) {
        let (mut fills, mut gone) = (vec![], vec![]);
        loop { // one liquidation moves the prices of the others
            let (equity, gross, _, maint) = self.value(coins);
            if equity > maint + EDGE * gross || self.positions.is_empty() { // then no position can be past its price
                break;
            }
            let hit = self.positions.iter().find_map(|(&s, p)| {
                let px = self.liquidation(coins, s)?;
                ((price(coins, s, p) - px) * p.qty <= EDGE * px * p.qty.abs()).then_some((s, p.qty, px))
            });
            let Some((s, q, px)) = hit else { break };
            let dead: Vec<u64> = self.orders.values().filter(|o| o.symbol == s && o.status != Status::Sent).map(|o| o.n).collect();
            gone.extend(dead.iter().filter_map(|n| self.orders.remove(n)).map(|o| Gone(o, "the position was liquidated".into())));
            let lost = self.maint(coins, s, q.abs() * px).0;
            let mut f = self.close(s, q, px, 0.0, now, "liquidation");
            f.liquidation = lost;
            self.balance -= lost;
            self.liquidation_fees += lost;
            self.liquidations += 1;
            fills.push(f);
        }
        (fills, gone)
    }

    /// Closes `q` of `s` at a given price, outside any book.
    pub fn close(&mut self, s: Sym, q: f64, price: f64, bps: f64, now: i64, why: &str) -> Fill {
        self.fill(s, if q > 0.0 { Side::Sell } else { Side::Buy }, q.abs(), price, bps, now, now, why)
    }

    // --- targets ---------------------------------------------------------------------------------------------------------

    /// The market orders that move the account to `weights`, as pradolab/xs/books.py sizes them: weight x equity / mark,
    /// rounded down to the lot step; a change below the symbol's smallest value is left alone, a close never. What
    /// reduces comes first; a flip is a close and, after it, an open.
    pub fn plan(&self, weights: &BTreeMap<Sym, f64>, coins: &Coins) -> Plan {
        let equity = self.value(coins).0.max(0.0);
        let mut plan = Plan::default();
        let mut adds = vec![];
        let held = self.positions.keys().filter(|s| !weights.contains_key(s)).map(|&s| (s, 0.0));
        for (s, w) in weights.iter().map(|(&s, &w)| (s, w)).chain(held) {
            let mut q = self.qty(s);
            let (Some(r), Some(m)) = (coins.rule(s), coins.mark(s)) else {
                if w != 0.0 || q != 0.0 {
                    plan.no_market.push(s);
                }
                continue;
            };
            let target = r.step.floor(w.abs() * equity / m.mark) * if w > 0.0 { 1.0 } else { -1.0 };
            let closes = q != 0.0 && q * target <= 0.0;
            if closes {
                plan.legs.push(Leg { symbol: s, qty: -q, reduce: true, after: false });
                q = 0.0;
            }
            let diff = r.step.floor((target - q).abs());
            if diff > 0.0 && diff >= r.min_qty - DUST && diff * m.mark >= r.min_notional {
                let reduce = target.abs() < q.abs();
                let leg = Leg { symbol: s, qty: if target > q { diff } else { -diff }, reduce, after: closes };
                if reduce { plan.legs.push(leg) } else { adds.push(leg) }
            } else if diff > 0.0 || (w != 0.0 && target == 0.0) {
                plan.small += 1;
            }
        }
        plan.legs.append(&mut adds);
        plan
    }
}

fn price(coins: &Coins, s: Sym, p: &Pos) -> f64 {
    coins.mark(s).map_or(p.entry, |m| m.mark)
}

/// Does a trade at `price` trigger this stop? A stop fires when the price runs away, a take-profit when it comes.
pub fn triggers(o: &Order, price: f64) -> bool {
    let Some(at) = o.stop_price else { return false };
    if (o.side == Side::Buy) == (o.kind == Kind::StopMarket) { price >= at } else { price <= at }
}

#[derive(Default, Debug)]
pub struct Plan {
    pub legs: Vec<Leg>,
    pub small: usize,
    pub no_market: Vec<Sym>,
}

#[derive(Debug, PartialEq)]
pub struct Leg {
    pub symbol: Sym,
    pub qty: f64, // signed
    pub reduce: bool,
    pub after: bool, // the opening half of a flip
}
