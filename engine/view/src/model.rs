//! What desk answers (engine/desk/PROTOCOL.md), read without fuss, and the questions the screens ask of it.
//!
//! A number that is missing or null becomes NaN and shows as "-": desk may leave out what it does not know yet.
use serde_json::Value;

pub const GATES: [&str; 4] = ["trend", "neutral", "bull", "bear"];

fn num(v: &Value, key: &str) -> f64 {
    v[key].as_f64().unwrap_or(f64::NAN)
}

fn text(v: &Value, key: &str) -> String {
    v[key].as_str().unwrap_or_default().to_string()
}

/// Reads a list of rows; anything else is an error to show, not an empty screen.
fn rows<T>(v: &Value, row: impl Fn(&Value) -> Option<T>) -> Result<Vec<T>, String> {
    let list = v.as_array().ok_or("beklenmeyen cevap: liste değil")?;
    list.iter().map(|x| row(x).ok_or_else(|| format!("okunamayan satır: {x:.80}"))).collect()
}

pub fn json(body: &str) -> Result<Value, String> {
    serde_json::from_str(body).map_err(|e| format!("okunamayan cevap: {e}"))
}

#[derive(Clone, Debug, Default)]
pub struct Health {
    pub started: i64,
    pub accounts: i64,
    pub connected: bool,
    pub lag_p50: f64,
    pub lag_p99: f64,
    pub reconnects: i64,
    pub order_ms: f64,
    pub measured: bool,
}

impl Health {
    pub fn read(v: &Value) -> Health {
        let (feed, latency) = (&v["feed"], &v["latency"]);
        Health {
            started: v["started"].as_i64().unwrap_or(0),
            accounts: v["accounts"].as_i64().unwrap_or(0),
            connected: feed["connected"].as_bool().unwrap_or(false),
            lag_p50: num(feed, "lag_p50"),
            lag_p99: num(feed, "lag_p99"),
            reconnects: feed["reconnects"].as_i64().unwrap_or(0),
            order_ms: num(latency, "order_ms"),
            measured: latency["measured"].as_bool().unwrap_or(false),
        }
    }
}

#[derive(Clone, Debug)]
pub struct Account {
    pub name: String,
    pub group: String,
    pub model: String,
    pub regime: Option<String>,
    pub active: Option<bool>,
    pub state: Option<i64>,
    pub error: Option<String>,
    pub created: i64,
    pub decided: Option<i64>,
    pub equity: f64,
    pub pnl: f64,
    pub pnl_day: f64,
    pub ret: f64,
    pub max_dd: f64,
    pub gross: f64,
    pub net: f64,
    pub fees: f64,
    pub funding: f64,
    pub delay: f64,
    pub spread: f64,
    pub slippage: f64,
    pub positions: i64,
}

impl Account {
    fn read(v: &Value) -> Option<Account> {
        Some(Account {
            name: v["name"].as_str()?.to_string(),
            group: text(v, "group"),
            model: text(v, "model"),
            regime: v["regime"].as_str().map(str::to_string),
            active: v["active"].as_bool(),
            state: v["state"].as_i64(),
            error: v["error"].as_str().filter(|e| !e.is_empty()).map(str::to_string),
            created: v["created"].as_i64().unwrap_or(0),
            decided: v["decided_ms"].as_i64().filter(|&t| t > 0),
            equity: num(v, "equity"),
            pnl: num(v, "pnl"),
            pnl_day: num(v, "pnl_day"),
            ret: num(v, "ret"),
            max_dd: num(v, "max_dd").abs(),
            gross: num(v, "gross"),
            net: num(v, "net"),
            fees: num(v, "fees"),
            funding: num(v, "funding"),
            delay: num(v, "delay"),
            spread: num(v, "spread"),
            slippage: num(v, "slippage"),
            // a count in the list, the positions themselves in the answer for one account
            positions: v["positions"].as_i64().or(v["positions"].as_array().map(|p| p.len() as i64)).unwrap_or(0),
        })
    }

    pub fn costs(&self) -> f64 {
        self.fees + self.funding + self.delay + self.spread + self.slippage
    }
}

pub fn accounts(v: &Value) -> Result<Vec<Account>, String> {
    rows(v, Account::read)
}

#[derive(Clone, Debug)]
pub struct Fill {
    pub seq: i64,
    pub time: i64,
    pub account: String,
    pub symbol: String,
    pub side: String,
    pub qty: f64,
    pub price: f64,
    pub fee: f64,
    pub maker: bool,
    pub delay: f64,
    pub spread: f64,
    pub slippage: f64,
}

impl Fill {
    fn read(v: &Value) -> Option<Fill> {
        Some(Fill {
            seq: v["seq"].as_i64()?,
            time: v["time"].as_i64()?,
            account: text(v, "account"),
            symbol: text(v, "symbol"),
            side: text(v, "side"),
            qty: num(v, "qty"),
            price: num(v, "price"),
            fee: num(v, "fee"),
            maker: v["maker"].as_bool().unwrap_or(false),
            delay: num(v, "delay"),
            spread: num(v, "spread"),
            slippage: num(v, "slippage"),
        })
    }

    /// A cost in USDT as basis points of what was traded.
    pub fn bp(&self, cost: f64) -> f64 {
        cost / (self.qty * self.price).abs() * 1e4
    }

    pub fn cost(&self) -> f64 {
        self.fee + self.delay + self.spread + self.slippage
    }
}

pub fn fills(v: &Value) -> Result<Vec<Fill>, String> {
    rows(v, Fill::read)
}

#[derive(Clone, Debug)]
pub struct Event {
    pub seq: i64,
    pub time: i64,
    pub account: String,
    pub kind: String,
    pub text: String,
}

pub fn events(v: &Value) -> Result<Vec<Event>, String> {
    rows(v, |v| {
        let (seq, time) = (v["seq"].as_i64()?, v["time"].as_i64()?);
        Some(Event { seq, time, account: text(v, "account"), kind: text(v, "kind"), text: text(v, "text") })
    })
}

#[derive(Clone, Debug)]
pub struct Position {
    pub symbol: String,
    pub qty: f64,
    pub entry: f64,
    pub mark: f64,
    pub upnl: f64,
    pub weight: f64,
    pub liquidation: f64,
}

#[derive(Clone, Debug)]
pub struct Order {
    pub symbol: String,
    pub side: String,
    pub kind: String,
    pub qty: f64,
    /// Given instead of the quantity, in some orders.
    pub weight: f64,
    pub price: f64,
}

#[derive(Clone, Debug)]
pub struct Detail {
    pub row: Account,
    pub strategy: String,
    pub params: String,
    pub positions: Vec<Position>,
    pub orders: Vec<Order>,
    pub recent: Vec<Fill>,
    pub equity: Vec<(f64, f64)>,
}

pub fn detail(v: &Value) -> Result<Detail, String> {
    let position = |v: &Value| {
        Some(Position {
            symbol: v["symbol"].as_str()?.to_string(),
            qty: num(v, "qty"),
            entry: num(v, "entry"),
            mark: num(v, "mark"),
            upnl: num(v, "upnl"),
            weight: num(v, "weight"),
            liquidation: num(v, "liquidation"),
        })
    };
    let order = |v: &Value| {
        Some(Order {
            symbol: v["symbol"].as_str()?.to_string(),
            side: text(v, "side"),
            kind: text(v, "type"),
            qty: num(v, "quantity"),
            weight: num(v, "weight"),
            price: v["price"].as_f64().or(v["stop_price"].as_f64()).unwrap_or(f64::NAN),
        })
    };
    let mut positions = rows(&v["positions"], position)?;
    positions.sort_by(|a, b| b.weight.abs().total_cmp(&a.weight.abs()));
    let mut recent = fills(&v["recent"])?;
    recent.sort_by_key(|f| std::cmp::Reverse(f.seq));
    Ok(Detail {
        row: Account::read(v).ok_or("hesabın adı yok")?,
        strategy: text(v, "strategy"),
        params: v["params"].as_object().map(|p| p.iter().map(|(k, v)| format!("{k}={v} ")).collect()).unwrap_or_default(),
        positions,
        orders: rows(&v["orders"], order)?,
        recent,
        equity: rows(&v["equity_hourly"], |p| Some((p[0].as_f64()?, p[1].as_f64()?)))?,
    })
}

// ---- questions of the screens ----

/// NaN sorts last whichever way the list is turned.
pub fn descending(a: f64, b: f64) -> std::cmp::Ordering {
    a.is_nan().cmp(&b.is_nan()).then(b.total_cmp(&a))
}

pub const SORTS: [(&str, fn(&Account) -> f64); 7] = [
    ("toplam %", |a| a.ret),
    ("bugün", |a| a.pnl_day),
    ("max DD", |a| a.max_dd),
    ("maliyet", |a| a.costs()),
    ("gross", |a| a.gross),
    ("son karar", |a| a.decided.map_or(f64::NAN, |t| t as f64)),
    ("ad", |_| 0.0),
];

/// The accounts of a group (None: all) whose name, group or model contains `query`, in the order of SORTS[sort].
pub fn chosen<'a>(all: &'a [Account], group: Option<&str>, query: &str, sort: usize, turned: bool) -> Vec<&'a Account> {
    let query = query.to_lowercase();
    let mut out: Vec<&Account> = all
        .iter()
        .filter(|a| group.is_none_or(|g| a.group == g))
        .filter(|a| [&a.name, &a.group, &a.model].iter().any(|s| s.to_lowercase().contains(&query)))
        .collect();
    let key = SORTS[sort].1;
    out.sort_by(|a, b| {
        let (x, y) = (key(a), key(b));
        let order = if turned && !x.is_nan() && !y.is_nan() { descending(y, x) } else { descending(x, y) };
        order.then_with(|| a.name.cmp(&b.name))
    });
    if turned && SORTS[sort].0 == "ad" {
        out.reverse();
    }
    out
}

fn mean(x: &[f64]) -> f64 {
    x.iter().sum::<f64>() / x.len() as f64 // of nothing: NaN, shown as "-"
}

fn median(mut x: Vec<f64>) -> f64 {
    x.sort_by(f64::total_cmp);
    match x.len() {
        0 => f64::NAN,
        n => (x[(n - 1) / 2] + x[n / 2]) / 2.0,
    }
}

#[derive(Debug, PartialEq)]
pub struct Group {
    pub name: String,
    pub accounts: usize,
    pub mean: f64,
    pub median: f64,
    pub up: usize,
    pub day: f64,
    pub costs: f64,
    pub gated: usize,
    pub on: usize,
}

fn total(name: &str, of: &[&Account]) -> Group {
    let known = |f: fn(&Account) -> f64| of.iter().map(|a| f(a)).filter(|x| x.is_finite()).collect::<Vec<_>>();
    let ret = known(|a| a.ret);
    Group {
        name: name.to_string(),
        accounts: of.len(),
        mean: mean(&ret),
        up: ret.iter().filter(|&&x| x > 0.0).count(),
        median: median(ret),
        day: known(|a| a.pnl_day).iter().sum(),
        costs: known(|a| a.costs()).iter().sum(),
        gated: of.iter().filter(|a| a.regime.is_some()).count(),
        on: of.iter().filter(|a| a.regime.is_some() && a.active == Some(true)).count(),
    }
}

/// One line per group, the largest first, and the line of all accounts.
pub fn groups(all: &[Account]) -> (Vec<Group>, Group) {
    let mut by = std::collections::BTreeMap::<&str, Vec<&Account>>::new();
    for a in all {
        by.entry(&a.group).or_default().push(a);
    }
    let mut out: Vec<Group> = by.iter().map(|(name, of)| total(name, of)).collect();
    out.sort_by_key(|g| std::cmp::Reverse(g.accounts)); // stable: the same size stays in the order of the names
    (out, total("hepsi", &all.iter().collect::<Vec<_>>()))
}

pub struct Pair<'a> {
    pub always: &'a Account,
    pub gated: &'a Account,
    pub gate: &'static str,
}

impl Pair<'_> {
    pub fn gain(&self) -> f64 {
        self.gated.ret - self.always.ret
    }

    /// Opened on the same day; otherwise the two returns do not cover the same time.
    pub fn same_start(&self) -> bool {
        (self.always.created - self.gated.created).abs() < 86_400_000
    }
}

/// Every account called `NAME@trend`, `@neutral`, `@bull` or `@bear` next to its `NAME`, the largest gain first.
pub fn pairs<'a>(all: &'a [Account], group: Option<&str>, query: &str) -> Vec<Pair<'a>> {
    let by: std::collections::HashMap<&str, &Account> = all.iter().map(|a| (a.name.as_str(), a)).collect();
    let mut out: Vec<Pair> = chosen(all, group, query, 0, false)
        .into_iter()
        .filter_map(|gated| {
            let (name, gate) = gated.name.rsplit_once('@')?;
            let gate = GATES.into_iter().find(|g| *g == gate)?;
            Some(Pair { always: by.get(name)?, gated, gate })
        })
        .collect();
    out.sort_by(|a, b| descending(a.gain(), b.gain()).then_with(|| a.gated.name.cmp(&b.gated.name)));
    out
}

/// (group, pairs that started together, mean gain, how many gained): the largest groups first, all of them last.
pub fn gains(pairs: &[Pair]) -> Vec<(String, usize, f64, usize)> {
    let mut by = std::collections::BTreeMap::<&str, Vec<f64>>::new();
    for p in pairs.iter().filter(|p| p.same_start() && p.gain().is_finite()) {
        by.entry(&p.gated.group).or_default().push(p.gain());
    }
    let line = |name: &str, x: &[f64]| (name.to_string(), x.len(), mean(x), x.iter().filter(|&&d| d > 0.0).count());
    let mut out: Vec<_> = by.iter().map(|(name, x)| line(name, x)).collect();
    out.sort_by_key(|g| std::cmp::Reverse(g.1));
    out.push(line("hepsi", &by.values().flatten().copied().collect::<Vec<_>>()));
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json as j;

    fn row(name: &str, group: &str, ret: f64) -> Value {
        j!({"name": name, "group": group, "model": "rule", "ret": ret, "pnl_day": ret * 1e4, "fees": 1.0, "funding": -0.5, "delay": 0.25,
            "spread": 0.25, "slippage": 0.0, "created": 0, "regime": name.split_once('@').map(|x| x.1), "active": true})
    }

    fn world() -> Vec<Account> {
        accounts(&j!([
            row("tsmom:lookback=30", "trend", 0.02), row("tsmom:lookback=30@trend", "trend", 0.05), row("rsi", "reversal", 0.01),
            row("rsi@neutral", "reversal", -0.01), row("b@home", "reversal", 0.03), row("lost@bull", "trend", 0.5),
        ])).unwrap()
    }

    #[test]
    fn what_desk_does_not_know_yet_is_a_dash_and_not_a_zero() {
        let a = &accounts(&j!([{"name": "x", "ret": null, "decided_ms": null, "regime": null, "error": ""}])).unwrap()[0];
        assert!(a.ret.is_nan() && a.equity.is_nan() && a.costs().is_nan());
        assert!(a.decided.is_none() && a.regime.is_none() && a.error.is_none() && a.active.is_none());
    }

    #[test]
    fn a_wrong_answer_is_an_error() {
        assert!(json("<html>").is_err());
        assert!(accounts(&j!({"error": "x"})).is_err());
        assert!(accounts(&j!([{"group": "no name"}])).is_err());
        assert!(fills(&j!([{"time": 1}])).is_err());
        assert!(detail(&j!({"name": "x"})).is_err());
    }

    #[test]
    fn costs_of_a_fill_in_basis_points() {
        let f = &fills(&j!([{"seq": 1, "time": 1, "qty": 0.5, "price": 100.0, "fee": 0.025, "delay": -0.01, "spread": 0.005, "slippage": 0.0}])).unwrap()[0];
        assert!((f.bp(f.fee) - 5.0).abs() < 1e-9 && (f.bp(f.cost()) - 4.0).abs() < 1e-9);
    }

    #[test]
    fn sorting_filtering_and_the_unknown_last() {
        let mut all = world();
        all[2].ret = f64::NAN;
        let names = |v: Vec<&Account>| v.iter().map(|a| a.name.clone()).collect::<Vec<_>>();
        assert_eq!(names(chosen(&all, None, "", 0, false)), ["lost@bull", "tsmom:lookback=30@trend", "b@home", "tsmom:lookback=30", "rsi@neutral", "rsi"]);
        assert_eq!(names(chosen(&all, None, "", 0, true)), ["rsi@neutral", "tsmom:lookback=30", "b@home", "tsmom:lookback=30@trend", "lost@bull", "rsi"]);
        assert_eq!(names(chosen(&all, Some("reversal"), "RSI", 6, false)), ["rsi", "rsi@neutral"]);
        assert_eq!(names(chosen(&all, Some("reversal"), "RSI", 6, true)), ["rsi@neutral", "rsi"]);
    }

    #[test]
    fn groups_add_up() {
        let (by, all) = groups(&world());
        assert_eq!(by.iter().map(|g| (g.name.as_str(), g.accounts)).collect::<Vec<_>>(), [("reversal", 3), ("trend", 3)]);
        assert!((by[0].mean - 0.01).abs() < 1e-12 && (by[0].median - 0.01).abs() < 1e-12 && by[0].up == 2);
        assert_eq!((all.accounts, all.costs), (6, 6.0));
        assert_eq!((by[1].gated, by[1].on), (2, 2));
    }

    #[test]
    fn a_pair_is_a_name_and_its_gated_twin() {
        let mut all = world();
        let found = pairs(&all, None, "");
        let seen: Vec<_> = found.iter().map(|p| (p.always.name.as_str(), p.gate, (p.gain() * 100.0).round())).collect();
        assert_eq!(seen, [("tsmom:lookback=30", "trend", 3.0), ("rsi", "neutral", -2.0)]); // no twin: b@home, lost@bull
        let g = gains(&found);
        assert_eq!(g.iter().map(|x| (x.0.as_str(), x.1, x.3)).collect::<Vec<_>>(), [("reversal", 1, 0), ("trend", 1, 1), ("hepsi", 2, 1)]);
        assert!((g[2].2 - 0.005).abs() < 1e-12);
        all[1].created = 2 * 86_400_000; // opened two days later: shown, not averaged
        let found = pairs(&all, None, "");
        assert!(found.len() == 2 && !found[0].same_start());
        assert_eq!(gains(&found).last().unwrap().1, 1);
    }
}
