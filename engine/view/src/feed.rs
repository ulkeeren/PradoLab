//! Asks desk once a second, on a thread of its own, and hands what came back to the screen.
use std::sync::mpsc::{Receiver, RecvTimeoutError, SyncSender};
use std::time::Duration;

use crate::model::{self, Account, Detail, Event, Fill, Health};

/// The answer to `GET path`: from desk, or from the demo.
pub type Get = Box<dyn FnMut(&str) -> Result<String, String> + Send>;

pub struct Tick {
    pub health: Health,
    pub accounts: Vec<Account>,
    pub detail: Option<Result<Detail, String>>,
    pub fills: Vec<Fill>,
    pub events: Vec<Event>,
}

pub fn http(url: &str) -> Get {
    let config = ureq::Agent::config_builder()
        .timeout_global(Some(Duration::from_secs(5)))
        .proxy(None) // desk is on this machine
        .http_status_as_error(false)
        .build();
    let (agent, url) = (ureq::Agent::new_with_config(config), url.trim_end_matches('/').to_string());
    Box::new(move |path| {
        let mut answer = agent.get(format!("{url}{path}")).call().map_err(|e| e.to_string())?;
        let status = answer.status().as_u16();
        let body = answer.body_mut().with_config().limit(64 << 20).read_to_string().map_err(|e| e.to_string())?;
        if status == 200 { Ok(body) } else { Err(format!("{status}: {body:.200}")) }
    })
}

const LATEST: i64 = 200; // rows of the past to begin with

/// Where the rows of `path` end, less LATEST. Numbers only grow, so desk is asked for one row after a guess, and
/// 40 guesses find the end of a file of any length without reading it.
fn near_end(get: &mut Get, path: &str) -> Result<i64, String> {
    let mut any_after = |seq: i64| -> Result<bool, String> {
        let v = model::json(&get(&format!("{path}?after={seq}&limit=1"))?)?;
        Ok(!v.as_array().ok_or("beklenmeyen cevap: liste değil")?.is_empty())
    };
    let (mut low, mut high) = (0, 1024);
    while any_after(high)? {
        (low, high) = (high, high * 2);
    }
    while low < high {
        let middle = (low + high) / 2;
        if any_after(middle)? { low = middle + 1 } else { high = middle }
    }
    Ok((low - LATEST).max(0))
}

#[derive(Default)]
pub struct Poller {
    started: Option<i64>,
    fills: i64,
    events: i64,
}

impl Poller {
    pub fn ask(&mut self, get: &mut Get, open: Option<&str>) -> Result<Tick, String> {
        let health = Health::read(&model::json(&get("/health")?)?);
        if self.started != Some(health.started) {
            (self.fills, self.events) = (near_end(get, "/fills")?, near_end(get, "/events")?);
            self.started = Some(health.started);
        }
        let fills = model::fills(&model::json(&get(&format!("/fills?after={}&limit=500", self.fills))?)?)?;
        let events = model::events(&model::json(&get(&format!("/events?after={}&limit=500", self.events))?)?)?;
        let accounts = model::accounts(&model::json(&get("/accounts")?)?)?;
        let detail = open.map(|name| model::detail(&model::json(&get(&format!("/accounts/{name}"))?)?));
        // after the last question that can fail: an answer that never reached the screen is asked for again
        self.fills = fills.iter().map(|f| f.seq).max().unwrap_or(self.fills);
        self.events = events.iter().map(|e| e.seq).max().unwrap_or(self.events);
        Ok(Tick { health, accounts, detail, fills, events })
    }
}

/// `open` brings the account to follow (None: none), and an answer at once. Ends when the screen is gone.
pub fn run(mut get: Get, open: Receiver<Option<String>>, out: SyncSender<Result<Tick, String>>) {
    let (mut poller, mut name) = (Poller::default(), None::<String>);
    loop {
        if out.send(poller.ask(&mut get, name.as_deref())).is_err() {
            return;
        }
        match open.recv_timeout(Duration::from_secs(1)) {
            Ok(first) => name = open.try_iter().last().unwrap_or(first),
            Err(RecvTimeoutError::Timeout) => {}
            Err(RecvTimeoutError::Disconnected) => return,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::demo;
    use std::io::{BufRead, BufReader, Write};

    fn rows(n: i64) -> Get {
        Box::new(move |path| {
            let after: i64 = path.split("after=").nth(1).unwrap().split('&').next().unwrap().parse().unwrap();
            Ok(if after < n { r#"[{"seq":1}]"#.into() } else { "[]".into() })
        })
    }

    #[test]
    fn finds_the_end_of_a_long_list() {
        for n in [0, 1, 150, 1024, 1025, 3_000_001] {
            assert_eq!(near_end(&mut rows(n), "/fills").unwrap(), (n - LATEST).max(0), "{n}");
        }
    }

    #[test]
    fn each_row_arrives_once_and_a_restarted_desk_is_read_anew() {
        let mut demo = demo::get(20, 0);
        let mut poller = Poller::default();
        let first = poller.ask(&mut demo, None).unwrap();
        let next = poller.ask(&mut demo, Some("supertrend:v=0")).unwrap();
        let last = first.fills.iter().map(|f| f.seq).max().unwrap();
        assert!(!next.fills.is_empty() && next.fills.iter().all(|f| f.seq > last));
        assert_eq!(next.detail.unwrap().unwrap().row.name, "supertrend:v=0");
        poller.started = Some(-1);
        assert!(poller.ask(&mut demo, Some("nobody")).unwrap().fills.len() > 100);
        assert!(poller.ask(&mut demo, Some("nobody")).unwrap().detail.unwrap().is_err());
    }

    #[test]
    fn over_http_and_with_desk_gone() {
        let server = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/", server.local_addr().unwrap());
        std::thread::spawn(move || {
            let mut demo = demo::get(20, 0);
            for stream in server.incoming().take(3) {
                let mut stream = stream.unwrap();
                let mut head = String::new();
                let mut lines = BufReader::new(stream.try_clone().unwrap());
                while lines.read_line(&mut head).unwrap() > 2 {}
                let (status, body) = match demo(head.split(' ').nth(1).unwrap()) {
                    Ok(body) => (200, body),
                    Err(e) => (404, e),
                };
                write!(stream, "HTTP/1.1 {status} x\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len()).unwrap();
            }
        });
        let mut get = http(&url);
        assert!(get("/accounts").unwrap().starts_with('['));
        assert!(get("/accounts/supertrend:v=0@trend").unwrap().contains("equity_hourly")); // the characters of a name survive
        assert!(get("/accounts/nobody").unwrap_err().starts_with("404"));
        std::thread::sleep(Duration::from_millis(50));
        assert!(get("/health").is_err());
    }
}
