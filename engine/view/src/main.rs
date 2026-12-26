//! view: a live terminal view of desk (TG-79). It only reads.
//!
//!     view [--url http://127.0.0.1:8071]
//!     view --demo [500]        made-up accounts, without desk
mod app;
mod demo;
mod feed;
mod model;
mod ui;

use std::sync::mpsc::{self, TryRecvError};
use std::time::Duration;

use ratatui::crossterm::event::{self, Event, KeyEventKind};

use app::{Action, App};

fn main() -> std::io::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let get = match args.iter().map(String::as_str).collect::<Vec<_>>()[..] {
        [] => feed::http("http://127.0.0.1:8071"),
        ["--url", url] => feed::http(url),
        ["--demo"] => demo::get(500, demo::now()),
        ["--demo", n] if n.parse::<usize>().is_ok_and(|n| n > 0) => demo::get(n.parse().unwrap(), demo::now()),
        _ => {
            eprintln!("view [--url http://127.0.0.1:8071] | view --demo [500]");
            std::process::exit(2);
        }
    };
    let (follow, open) = mpsc::channel();
    let (out, ticks) = mpsc::sync_channel(1);
    std::thread::spawn(move || feed::run(get, open, out));

    let mut terminal = ratatui::init(); // also gives the terminal back when we panic
    let mut app = App::new();
    let (mut second, mut stale) = (0, true);
    let done = loop {
        let now = demo::now();
        match ticks.try_recv() {
            Ok(tick) => {
                app.take(tick, now);
                stale = true;
            }
            Err(TryRecvError::Empty) => {}
            Err(TryRecvError::Disconnected) => break Err(std::io::Error::other("veri okuyan thread durdu")),
        }
        if stale || now / 1000 != second {
            (second, stale) = (now / 1000, false);
            if let Err(e) = terminal.draw(|frame| ui::draw(frame, &mut app, now)) {
                break Err(e);
            }
        }
        match event::poll(Duration::from_millis(200)).and_then(|ready| if ready { event::read().map(Some) } else { Ok(None) }) {
            Ok(Some(Event::Key(key))) if key.kind != KeyEventKind::Release => match app.key(key) {
                Action::Quit => break Ok(()),
                Action::Follow(name) => drop(follow.send(name)),
                Action::Stay => {}
            },
            Ok(None) => continue,
            Ok(_) => {}
            Err(e) => break Err(e),
        }
        stale = true;
    };
    ratatui::restore();
    done
}
