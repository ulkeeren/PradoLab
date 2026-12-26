//! What is on the screen, and what the keys do to it.
use std::collections::VecDeque;

use ratatui::crossterm::event::{KeyCode, KeyEvent, KeyModifiers};

use crate::feed::Tick;
use crate::model::{self, Account, Detail, Event, Fill, Health, Pair, SORTS};

const TAPE: usize = 1000;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Screen {
    Accounts,
    One,
    Tape,
    Pairs,
}

pub enum Line {
    Fill(Fill),
    Event(Event),
}

impl Line {
    pub fn time(&self) -> (i64, i64) {
        match self {
            Line::Fill(f) => (f.time, f.seq),
            Line::Event(e) => (e.time, e.seq),
        }
    }

    fn contains(&self, query: &str) -> bool {
        let parts = match self {
            Line::Fill(f) => [&f.account, &f.symbol, &f.side],
            Line::Event(e) => [&e.account, &e.text, &e.kind],
        };
        parts.iter().any(|s| s.to_lowercase().contains(query))
    }
}

pub enum Action {
    Stay,
    Quit,
    Follow(Option<String>),
}

pub struct App {
    pub screen: Screen,
    back: Screen,
    pub health: Option<Health>,
    /// Why the last question failed; None while desk answers.
    pub trouble: Option<String>,
    pub seen: i64,
    pub accounts: Vec<Account>,
    pub open: Option<String>,
    pub detail: Option<Result<Detail, String>>,
    pub tape: VecDeque<Line>,
    pub group: Option<String>,
    pub query: String,
    pub typing: bool,
    pub sort: usize,
    pub turned: bool,
    pub help: bool,
    /// The marked account by name: rows change places every second.
    pub cursor: Option<String>,
    /// Rows scrolled away: in the tape, or the positions and the fills of one account.
    pub scroll: [usize; 2],
    /// Rows that fit, as last drawn.
    pub page: usize,
}

impl App {
    pub fn new() -> App {
        App {
            screen: Screen::Accounts, back: Screen::Accounts, health: None, trouble: None, seen: 0, accounts: vec![], open: None,
            detail: None, tape: VecDeque::new(), group: None, query: String::new(), typing: false, sort: 0, turned: false, help: false,
            cursor: None, scroll: [0, 0], page: 10,
        }
    }

    pub fn take(&mut self, answer: Result<Tick, String>, now: i64) {
        let tick = match answer {
            Ok(tick) => tick,
            Err(e) => return self.trouble = Some(e),
        };
        if self.health.as_ref().is_some_and(|h| h.started != tick.health.started) {
            self.tape.clear(); // desk was restarted, its rows are read anew
        }
        let mut lines: Vec<Line> = tick.fills.into_iter().map(Line::Fill).chain(tick.events.into_iter().map(Line::Event)).collect();
        lines.sort_by_key(Line::time);
        if self.screen == Screen::Tape && self.scroll[0] > 0 {
            self.scroll[0] += lines.iter().filter(|l| l.contains(&self.query.to_lowercase())).count(); // what is being read stays put
        }
        for line in lines {
            self.tape.push_front(line);
        }
        self.tape.truncate(TAPE);
        (self.health, self.accounts, self.trouble, self.seen) = (Some(tick.health), tick.accounts, None, now);
        // an answer about the account that was open before this one is of no use
        if let Some(d) = tick.detail.filter(|d| d.as_ref().map_or(true, |d| self.open.as_ref() == Some(&d.row.name))) {
            self.detail = Some(d);
        }
    }

    pub fn listed(&self) -> Vec<&Account> {
        model::chosen(&self.accounts, self.group.as_deref(), &self.query, self.sort, self.turned)
    }

    pub fn paired(&self) -> Vec<Pair<'_>> {
        model::pairs(&self.accounts, self.group.as_deref(), &self.query)
    }

    pub fn lines(&self) -> Vec<&Line> {
        let query = self.query.to_lowercase();
        self.tape.iter().filter(|l| l.contains(&query)).collect()
    }

    fn names(&self) -> Vec<String> {
        match self.screen {
            Screen::Pairs => self.paired().iter().map(|p| p.gated.name.clone()).collect(),
            _ => self.listed().iter().map(|a| a.name.clone()).collect(),
        }
    }

    fn go(&mut self, to: Screen) -> Action {
        (self.screen, self.scroll) = (to, [0, 0]);
        if to != Screen::One && self.open.take().is_some() {
            self.detail = None;
            return Action::Follow(None);
        }
        Action::Stay
    }

    /// `by` rows down (up when negative), in whatever the screen shows.
    fn step(&mut self, by: isize, second: bool) {
        match self.screen {
            Screen::Accounts | Screen::Pairs => {
                let names = self.names();
                let at = names.iter().position(|n| Some(n) == self.cursor.as_ref()).unwrap_or(0);
                self.cursor = names.get(at.saturating_add_signed(by).min(names.len().saturating_sub(1))).cloned();
            }
            Screen::Tape => self.scroll[0] = self.scroll[0].saturating_add_signed(by).min(self.lines().len().saturating_sub(1)),
            Screen::One => {
                let Some(Ok(d)) = &self.detail else { return };
                let rows = if second { d.recent.len() } else { d.positions.len() };
                let at = &mut self.scroll[second as usize];
                *at = at.saturating_add_signed(by).min(rows.saturating_sub(1));
            }
        }
    }

    pub fn key(&mut self, key: KeyEvent) -> Action {
        if key.modifiers.contains(KeyModifiers::CONTROL) && key.code == KeyCode::Char('c') {
            return Action::Quit;
        }
        if self.typing {
            match key.code {
                KeyCode::Char(c) => self.query.push(c),
                KeyCode::Backspace => drop(self.query.pop()),
                KeyCode::Enter => self.typing = false,
                KeyCode::Esc => (self.typing, self.query) = (false, String::new()),
                _ => {}
            }
            self.scroll = [0, 0];
            return Action::Stay;
        }
        if self.help {
            self.help = false;
            return Action::Stay;
        }
        let page = self.page.max(1) as isize;
        match key.code {
            KeyCode::Char('q') => return Action::Quit,
            KeyCode::Char('?') => self.help = true,
            KeyCode::Char('h') => return self.go(Screen::Accounts),
            KeyCode::Char('a') => return self.go(Screen::Tape),
            KeyCode::Char('e') => return self.go(Screen::Pairs),
            KeyCode::Tab => {
                return self.go(match self.screen {
                    Screen::Accounts => Screen::Tape,
                    Screen::Tape => Screen::Pairs,
                    _ => Screen::Accounts,
                });
            }
            KeyCode::Esc if self.screen == Screen::One => return self.go(self.back),
            KeyCode::Esc => (self.group, self.query) = (None, String::new()),
            KeyCode::Char('/') if self.screen != Screen::One => self.typing = true,
            KeyCode::Char('0') => self.group = None,
            KeyCode::Char(c @ '1'..='9') => {
                if let Some(g) = model::groups(&self.accounts).0.get(c as usize - '1' as usize) {
                    self.group = Some(g.name.clone());
                }
            }
            KeyCode::Char('s') => self.sort = (self.sort + 1) % SORTS.len(),
            KeyCode::Char('S') => self.turned = !self.turned,
            KeyCode::Up | KeyCode::Char('k') => self.step(-1, false),
            KeyCode::Down | KeyCode::Char('j') => self.step(1, false),
            KeyCode::PageUp => self.step(if self.screen == Screen::One { -1 } else { -page }, true),
            KeyCode::PageDown => self.step(if self.screen == Screen::One { 1 } else { page }, true),
            KeyCode::Home => self.step(isize::MIN / 2, false),
            KeyCode::End => self.step(isize::MAX / 2, false),
            KeyCode::Enter if matches!(self.screen, Screen::Accounts | Screen::Pairs) => {
                let names = self.names();
                let name = self.cursor.clone().filter(|c| names.contains(c)).or(names.first().cloned());
                if let Some(name) = name {
                    (self.back, self.screen, self.scroll, self.detail) = (self.screen, Screen::One, [0, 0], None);
                    (self.cursor, self.open) = (Some(name.clone()), Some(name.clone()));
                    return Action::Follow(Some(name));
                }
            }
            _ => {}
        }
        Action::Stay
    }
}
