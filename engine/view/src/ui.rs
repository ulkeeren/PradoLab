//! Draws the screens. Labels are Turkish, trading terms stay English.
use ratatui::Frame;
use ratatui::layout::{Alignment, Constraint, Flex, Layout, Rect};
use ratatui::style::{Color, Modifier, Style, Stylize};
use ratatui::symbols::Marker;
use ratatui::text::{Line, Span};
use ratatui::widgets::{Axis, Block, Borders, Cell, Chart, Clear, Dataset, GraphType, Paragraph, Row, Table, Wrap};

use crate::app::{self, App, Screen};
use crate::model::{self, Account, Detail, Fill, SORTS};

const DAY: i64 = 86_400_000;
const TR: i64 = 3 * 3_600_000; // no summer time since 2016

const HELP: &str = "\
h  hesaplar     a  akış     e  eşler     Tab  sıradaki ekran
↑ ↓  gez        PgUp PgDn  sayfa         Home End  baş, son
Enter  hesabı aç                         Esc  geri, filtreyi sil
/  ara (ad, grup, model)                 1-9  grup seç, 0 hepsi
s  sıralamayı değiştir                   S  ters çevir
hesap ekranında: ↑ ↓ pozisyonlar, PgUp PgDn işlemler
q  çıkış

!        hesap hata veriyor, Enter ile bak
hedef    (hdf) sinyalin çalışması beklenen rejim
● ○      rejim şimdi hedefte / değil: ○ iken hesap boş durur
gross    pozisyonların toplamı / equity (1.00 = kaldıraçsız)
max DD   equity'nin en yüksek yerinden en büyük düşüş
delay    emir yoldayken fiyatın kayması (eksi: lehimize)
spread   alış ile satış arasının yarısı
slippage emir ilk kademeye sığmayınca ödenen fark
maliyet  fee + funding + delay + spread + slippage
bp       on binde bir: 5 bp = %0.05";

// ---- numbers as text ----

fn thousands(x: f64, decimals: usize) -> String {
    let s = format!("{:.*}", decimals, x.abs());
    let whole = s.find('.').unwrap_or(s.len());
    let mut out = String::new();
    for (i, c) in s.char_indices() {
        if i > 0 && i < whole && (whole - i) % 3 == 0 {
            out.push(',');
        }
        out.push(c);
    }
    out
}

fn plain(x: f64, decimals: usize) -> String {
    match x {
        x if !x.is_finite() => "-".into(),
        x if x < 0.0 && thousands(x, decimals).bytes().any(|b| (b'1'..=b'9').contains(&b)) => format!("-{}", thousands(x, decimals)),
        x => thousands(x, decimals),
    }
}

fn signed(x: f64, decimals: usize) -> String {
    let s = plain(x, decimals);
    if x > 0.0 && x.is_finite() { format!("+{s}") } else { s }
}

fn percent(x: f64) -> String {
    let decimals = if x.abs() < 1.0 { 2 } else { 0 };
    if x.is_finite() { signed(x * 100.0, decimals) + "%" } else { "-".into() }
}

/// A price, with six digits that count.
fn price(x: f64) -> String {
    digits(x, 6)
}

/// A quantity.
fn amount(x: f64) -> String {
    digits(x, 4)
}

fn digits(x: f64, count: i64) -> String {
    let decimals = if x == 0.0 || !x.is_finite() { 0 } else { (count - 1 - x.abs().log10().floor() as i64).clamp(0, 9) as usize };
    let s = plain(x, decimals);
    if s.contains('.') { s.trim_end_matches('0').trim_end_matches('.').to_string() } else { s }
}

fn clock(ms: i64) -> String {
    let s = ms.rem_euclid(DAY) / 1000;
    format!("{:02}:{:02}:{:02}", s / 3600, s / 60 % 60, s % 60)
}

/// "26.12" (Howard Hinnant's days to civil date).
fn date(ms: i64) -> String {
    let z = ms.div_euclid(DAY) + 719_468;
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    format!("{:02}.{:02}", doy - (153 * mp + 2) / 5 + 1, if mp < 10 { mp + 3 } else { mp - 9 })
}

/// The time in Türkiye if it was today, else the date.
fn when(ms: Option<i64>, now: i64) -> String {
    match ms.map(|ms| ms + TR) {
        None => "-".into(),
        Some(ms) if ms.div_euclid(DAY) == (now + TR).div_euclid(DAY) => clock(ms)[..5].into(),
        Some(ms) => date(ms),
    }
}

/// A name in `width` characters: the middle goes, because twins and parameters differ at the end.
fn fit(name: &str, width: usize) -> String {
    let c: Vec<char> = name.chars().collect();
    if c.len() <= width || width < 4 {
        return c.into_iter().take(width).collect();
    }
    let tail = c.iter().rposition(|&x| x == '@').map(|i| c.len() - i).filter(|&t| t < width / 2).unwrap_or((width / 3).min(8));
    c[..width - tail - 1].iter().chain(['…'].iter()).chain(&c[c.len() - tail..]).collect()
}

// ---- pieces ----

fn color(x: f64) -> Style {
    match x {
        x if x > 0.0 => Style::new().fg(Color::Green),
        x if x < 0.0 => Style::new().fg(Color::Red),
        _ => Style::new(),
    }
}

fn right(s: impl Into<String>) -> Cell<'static> {
    Cell::new(Line::from(s.into()).alignment(Alignment::Right))
}

fn gain(s: String, x: f64) -> Cell<'static> {
    right(s).style(color(x))
}

fn gate(regime: Option<&str>, active: Option<bool>) -> String {
    match (regime, active) {
        (None, _) => "-".into(),
        (Some(r), Some(true)) => format!("{r} ●"),
        (Some(r), Some(false)) => format!("{r} ○"),
        (Some(r), None) => format!("{r} ?"),
    }
}

/// A table under a titled line. A label that begins with ">" stands on the right, like its numbers.
fn table<'a>(frame: &mut Frame, area: Rect, title: String, labels: &[&'static str], widths: Vec<Constraint>, rows: impl Iterator<Item = Row<'a>>) {
    let head = labels.iter().map(|l| l.strip_prefix('>').map_or(Cell::new(*l), right));
    let table = Table::new(rows.take(area.height.saturating_sub(2) as usize), widths)
        .header(Row::new(head).style(Style::new().fg(Color::DarkGray)))
        .block(titled(title));
    frame.render_widget(table, area);
}

fn titled(title: String) -> Block<'static> {
    Block::new().borders(Borders::TOP).border_style(Color::DarkGray).title(Span::from(title).fg(Color::Cyan))
}

/// The first row to show so that row `at` of `rows` is in sight, somewhere near the middle.
fn first(at: usize, rows: usize, page: usize) -> usize {
    at.saturating_sub(page / 2).min(rows.saturating_sub(page))
}

fn mark(row: Row, marked: bool) -> Row {
    if marked { row.style(Style::new().add_modifier(Modifier::REVERSED)) } else { row }
}

use Constraint::{Fill as Rest, Length, Min};

// ---- screens ----

pub fn draw(frame: &mut Frame, app: &mut App, now: i64) {
    let area = frame.area();
    if area.width < 60 || area.height < 15 {
        return frame.render_widget(Paragraph::new("Pencere küçük, büyüt."), area);
    }
    let [head, tabs, body] = Layout::vertical([Length(1), Length(1), Min(0)]).areas(area);
    header(frame, head, app, now);
    menu(frame, tabs, app);
    match app.screen {
        _ if app.health.is_none() => {
            let why = app.trouble.as_deref().unwrap_or("ilk cevap bekleniyor");
            let text = format!("\nMotordan (desk) henüz cevap yok: {why}\n\nHer saniye yeniden deneniyor. Motor olmadan denemek için: view --demo");
            frame.render_widget(Paragraph::new(text).centered().wrap(Wrap { trim: true }), body);
        }
        Screen::Accounts => accounts(frame, body, app, now),
        Screen::One => one(frame, body, app, now),
        Screen::Tape => tape(frame, body, app),
        Screen::Pairs => pairs(frame, body, app),
    }
    if app.help {
        let [area] = Layout::vertical([Length(HELP.lines().count() as u16 + 2)]).flex(Flex::Center).areas(area);
        let [area] = Layout::horizontal([Length(66)]).flex(Flex::Center).areas(area);
        frame.render_widget(Clear, area);
        frame.render_widget(Paragraph::new(HELP).block(Block::bordered().title(" yardım (bir tuşa bas) ")), area);
    }
}

fn header(frame: &mut Frame, area: Rect, app: &App, now: i64) {
    let clocks = format!("UTC {}  TR {}", clock(now), clock(now + TR));
    let [left, time] = Layout::horizontal([Min(0), Length(clocks.len() as u16)]).spacing(1).areas(area);
    let line = match (&app.trouble, &app.health) {
        (Some(_), None) => Line::from("○ motor kapalı").red(),
        (Some(why), _) => Line::from(format!("○ motor cevap vermiyor, ekrandaki veri {} sn önceki ({why:.60})", (now - app.seen) / 1000)).red(),
        (None, None) => Line::from("… bağlanıyor"),
        (None, Some(h)) => {
            let link = if h.connected { "● Binance bağlı".green() } else { "○ Binance verisi kesik".red() };
            let about = if h.measured { "" } else { "~" };
            let more = format!("  veri {} ms (p99 {})  emir {about}{} ms  {} hesap", plain(h.lag_p50, 0), plain(h.lag_p99, 0), plain(h.order_ms, 0), h.accounts);
            let again = if h.reconnects > 0 { format!("  {} kopma", h.reconnects) } else { String::new() };
            Line::from(vec![link, more.into(), again.yellow()])
        }
    };
    frame.render_widget(line, left);
    frame.render_widget(clocks, time);
}

fn menu(frame: &mut Frame, area: Rect, app: &App) {
    let mut out = vec![];
    for (screen, label) in [(Screen::Accounts, " h Hesaplar "), (Screen::Tape, " a Akış "), (Screen::Pairs, " e Eşler ")] {
        out.push(if screen == app.screen { label.reversed() } else { label.into() });
        out.push(" ".into());
    }
    if app.screen == Screen::One {
        out.extend([" hesap ".reversed(), " Esc geri ".into()]);
    }
    out.push(" ? yardım  q çıkış".fg(Color::DarkGray));
    if app.typing || !app.query.is_empty() {
        out.push(format!("   ara: {}{}", app.query, if app.typing { "_" } else { "" }).yellow());
    }
    if let Some(g) = &app.group {
        out.push(format!("   grup: {g}").yellow());
    }
    frame.render_widget(Line::from(out), area);
}

fn accounts(frame: &mut Frame, area: Rect, app: &mut App, now: i64) {
    let (by, all) = model::groups(&app.accounts);
    let shown = by.len().min(9).min((area.height / 3) as usize);
    let [top, rest] = Layout::vertical([Length(shown as u16 + 3), Min(0)]).areas(area);
    let line = |(key, g): (String, &model::Group)| {
        mark(Row::new([
            key.into(), Cell::new(g.name.clone()), right(g.accounts.to_string()), gain(percent(g.mean), g.mean), gain(percent(g.median), g.median),
            right(format!("{}/{}", g.up, g.accounts)), gain(signed(g.day, 0), g.day), right(plain(g.costs, 0)),
            right(if g.gated > 0 { format!("{}/{}", g.on, g.gated) } else { "-".into() }),
        ]), app.group.as_ref() == Some(&g.name))
    };
    let keyed = by.iter().take(shown).enumerate().map(|(i, g)| ((i + 1).to_string(), g)).chain([("0".to_string(), &all)]);
    let title = if by.len() > shown { format!("Gruplar (en büyük {shown}/{}, ötekiler / ile aranır) ", by.len()) } else { "Gruplar (sayı tuşu seçer) ".into() };
    table(frame, top, title, &["", "grup", ">hesap", ">ortalama", ">medyan", ">artıda", ">bugün", ">maliyet", ">hedefte"],
          vec![Length(1), Min(12), Length(6), Length(9), Length(8), Length(9), Length(9), Length(8), Length(8)], keyed.map(line));

    let list = app.listed();
    let page = rest.height.saturating_sub(2) as usize;
    let at = list.iter().position(|a| Some(&a.name) == app.cursor.as_ref()).unwrap_or(0);
    let from = first(at, list.len(), page);
    let target = if rest.width < 110 { 3 } else { 9 }; // narrow: only the dot, the name of a twin ends with its regime
    let name = rest.width.saturating_sub(61 + target + 11) as usize;
    let rows = list.iter().enumerate().skip(from).map(|(i, a)| mark(account(a, name, target < 9, now), i == at));
    let title = format!("{} hesap, sıra: {} {} ", list.len(), SORTS[app.sort].0, if app.turned { "▲" } else { "▼" });
    table(frame, rest, title, &["hesap", "grup", "model", if target < 9 { "hdf" } else { "hedef" }, ">equity", ">bugün", ">toplam", ">max DD", ">gross", ">maliyet", ">poz", ">karar"],
          vec![Length(name as u16), Length(7), Length(7), Length(target), Length(7), Length(7), Length(7), Length(6), Length(5), Length(7), Length(3), Length(5)], rows);
    app.page = page;
}

fn account(a: &Account, width: usize, narrow: bool, now: i64) -> Row<'static> {
    let name = if a.error.is_some() { Cell::new(fit(&format!("! {}", a.name), width)).red() } else { Cell::new(fit(&a.name, width)) };
    let target = gate(a.regime.as_deref(), a.active);
    let target = if narrow { target.rsplit(' ').next().unwrap_or_default().to_string() } else { target };
    Row::new([
        name, fit(&a.group, 7).into(), fit(&a.model, 7).into(),
        Cell::new(target).style(if a.active == Some(false) { Style::new().fg(Color::DarkGray) } else { Style::new() }),
        right(plain(a.equity, 0)), gain(signed(a.pnl_day, 0), a.pnl_day), gain(percent(a.ret), a.ret), right(percent(a.max_dd).replace('+', "")),
        right(plain(a.gross, 2)), right(plain(a.costs(), 1)), right(a.positions.to_string()), right(when(a.decided, now)),
    ])
}

fn one(frame: &mut Frame, area: Rect, app: &mut App, now: i64) {
    let d = match &app.detail {
        Some(Ok(d)) => d,
        Some(Err(e)) => return frame.render_widget(Paragraph::new(format!("\nBu hesap okunamadı: {e}")).red(), area),
        None => return frame.render_widget("\nYükleniyor…", area),
    };
    let a = &d.row;
    let [head, middle, held, done] = Layout::vertical([Length(3 + a.error.is_some() as u16), Length((area.height / 3).max(11)), Rest(2), Rest(3)]).areas(area);
    let regime = match (&a.regime, a.active) {
        (None, _) => "hedef rejim yok, hep açık".to_string(),
        (Some(r), Some(true)) => format!("hedef rejim {r}: şimdi AÇIK"),
        (Some(r), Some(false)) => format!("hedef rejim {r}: şimdi KAPALI"),
        (Some(r), None) => format!("hedef rejim {r}: henüz bilinmiyor"),
    };
    let state = match a.state {
        Some(1) => ", piyasa bullish",
        Some(0) => ", piyasa neutral",
        Some(-1) => ", piyasa bearish",
        _ => "",
    };
    let text = vec![
        Line::from(vec![
            "equity ".into(), plain(a.equity, 2).bold(), "  toplam ".into(), Span::styled(format!("{} ({})", percent(a.ret), signed(a.pnl, 0)), color(a.ret)),
            "  bugün ".into(), Span::styled(signed(a.pnl_day, 1), color(a.pnl_day)), "  max DD ".into(), percent(a.max_dd).replace('+', "").into(),
            format!("  gross {}  net {}", plain(a.gross, 2), signed(a.net, 2)).into(),
        ]),
        Line::from(format!("{regime}{state}  |  son karar {}  |  {} {}", when(a.decided, now), d.strategy, d.params)),
        Line::from(a.error.clone().map(|e| format!("hata: {e}")).unwrap_or_default()).red(),
    ];
    frame.render_widget(Paragraph::new(text).block(titled(format!("{} ({}, {}) ", a.name, a.group, a.model))), head);

    let [left, side] = Layout::horizontal([Min(0), Length(34)]).spacing(2).areas(middle);
    curve(frame, left, d);
    costs(frame, side, d);

    let from = app.scroll[0];
    let rows = d.positions.iter().skip(from).map(|p| {
        Row::new([
            Cell::new(p.symbol.clone()), Cell::new(if p.qty < 0.0 { "short" } else { "long" }), right(amount(p.qty.abs())), right(price(p.entry)), right(price(p.mark)),
            gain(signed(p.upnl, 2), p.upnl), right(percent(p.weight)), right(price(p.liquidation)), right(percent(p.liquidation / p.mark - 1.0)),
        ])
    });
    table(frame, held, format!("{} pozisyon ", d.positions.len()), &["sembol", "yön", ">miktar", ">giriş", ">mark", ">P&L", ">ağırlık", ">liquidation", ">uzaklığı"],
          vec![Min(12), Length(5), Length(11), Length(10), Length(10), Length(9), Length(8), Length(11), Length(8)], rows);

    let cost = |f: &Fill, c: f64| right(format!("{} {:>4}", plain(c, 3), plain(f.bp(c), 1)));
    let rows = d.recent.iter().skip(app.scroll[1]).map(|f| {
        Row::new([
            Cell::new(clock(f.time + TR)), f.side.clone().into(), f.symbol.clone().into(), right(amount(f.qty)), right(price(f.price)),
            cost(f, f.fee), cost(f, f.delay), cost(f, f.spread), cost(f, f.slippage),
        ])
    });
    table(frame, done, format!("Son {} işlem, maliyetler USDT ve bp ", d.recent.len()), &["saat TR", "yön", "sembol", ">miktar", ">fiyat", ">fee", ">delay", ">spread", ">slippage"],
          vec![Length(8), Length(4), Min(12), Length(9), Length(10), Length(11), Length(11), Length(11), Length(11)], rows);
}

fn curve(frame: &mut Frame, area: Rect, d: &Detail) {
    let block = titled("Equity, saatlik ".into());
    let points: Vec<(f64, f64)> = d.equity.iter().copied().filter(|p| p.1.is_finite()).collect();
    if points.len() < 2 {
        return frame.render_widget(Paragraph::new("Çizgi için en az iki saat gerek.").block(block), area);
    }
    let (low, high) = points.iter().fold((f64::MAX, f64::MIN), |(l, h), p| (l.min(p.1), h.max(p.1)));
    let edge = ((high - low) * 0.05).max(0.5);
    let (y, x) = ([low - edge, high + edge], [points[0].0, points[points.len() - 1].0]);
    let start = [(x[0], points[0].1), (x[1], points[0].1)];
    let name = |ms: f64| format!("{} {}", date(ms as i64 + TR), &clock(ms as i64 + TR)[..5]);
    let line = |data, color| Dataset::default().data(data).marker(Marker::Braille).graph_type(GraphType::Line).style(color);
    let chart = Chart::new(vec![line(&start, Color::DarkGray), line(&points, Color::Cyan)])
        .block(block)
        .x_axis(Axis::default().bounds(x).labels([name(x[0]), name((x[0] + x[1]) / 2.0), name(x[1])]).style(Color::DarkGray))
        .y_axis(Axis::default().bounds(y).labels([y[0], (y[0] + y[1]) / 2.0, y[1]].map(|v| plain(v, 0))).style(Color::DarkGray));
    frame.render_widget(chart, area);
}

fn costs(frame: &mut Frame, area: Rect, d: &Detail) {
    let a = &d.row;
    let traded: f64 = d.recent.iter().map(|f| (f.qty * f.price).abs()).sum();
    let bp = |of: fn(&Fill) -> f64| plain(d.recent.iter().map(of).sum::<f64>() / traded * 1e4, 1);
    let rows = [
        ("fee", a.fees, bp(|f| f.fee)), ("delay", a.delay, bp(|f| f.delay)), ("spread", a.spread, bp(|f| f.spread)),
        ("slippage", a.slippage, bp(|f| f.slippage)), ("funding", a.funding, "-".into()), ("toplam", a.costs(), bp(Fill::cost)),
    ];
    let [top, orders] = Layout::vertical([Length(8), Min(0)]).areas(area);
    table(frame, top, "Maliyet ".into(), &["", ">USDT", ">son işlemler bp"], vec![Min(8), Length(9), Length(16)],
          rows.into_iter().map(|(name, usdt, bp)| Row::new([Cell::new(name), right(plain(usdt, 2)), right(bp)])));
    if orders.height > 1 {
        let lines = d.orders.iter().map(|o| {
            let kind = o.kind.trim_end_matches("_MARKET").replace("TAKE_PROFIT", "TP");
            let size = if o.qty.is_finite() { amount(o.qty) } else { percent(o.weight) };
            Line::from(format!("{kind} {} {size} {} @ {}", o.side, o.symbol, price(o.price)))
        });
        frame.render_widget(Paragraph::new(lines.collect::<Vec<_>>()).block(titled(format!("{} bekleyen emir ", d.orders.len()))), orders);
    }
}

fn tape(frame: &mut Frame, area: Rect, app: &mut App) {
    let lines = app.lines();
    let page = area.height.saturating_sub(2) as usize;
    let width = (area.width as usize).saturating_sub(67).min(50);
    let rows = lines.iter().skip(app.scroll[0]).map(|line| match line {
        app::Line::Fill(f) => Row::new([
            Cell::new(clock(f.time + TR)), fit(&f.account, width).into(),
            Cell::new(if f.maker { format!("{} maker", f.side) } else { f.side.clone() }).style(color(if f.side == "BUY" { 1.0 } else { -1.0 })),
            f.symbol.clone().into(), right(plain(f.qty * f.price, 0)), right(price(f.price)), right(plain(f.cost(), 3)), right(plain(f.bp(f.cost()), 1)),
        ]),
        app::Line::Event(e) => {
            let style = match e.kind.as_str() {
                "liquidation" | "error" | "reject" => Style::new().fg(Color::Red),
                "gap" => Style::new().fg(Color::Yellow),
                _ => Style::new().fg(Color::DarkGray),
            };
            Row::new([Cell::new(clock(e.time + TR)), fit(&e.account, width).into(), Cell::new(e.kind.clone()), Cell::new(e.text.clone()).column_span(5)]).style(style)
        }
    });
    let title = format!("Bütün hesaplar, en yeni üstte ({} satır{}) ", lines.len(), if app.scroll[0] > 0 { ", Home ile en yeniye dön" } else { "" });
    table(frame, area, title, &["saat TR", "hesap", "tür", "sembol", ">USDT", ">fiyat", ">maliyet", ">bp"],
          vec![Length(8), Length(width as u16), Length(11), Min(12), Length(7), Length(10), Length(7), Length(5)], rows);
    app.page = page;
}

fn pairs(frame: &mut Frame, area: Rect, app: &mut App) {
    let list = app.paired();
    let by = model::gains(&list);
    let shown = by.len().min((area.height / 3) as usize);
    let [note, top, rest] = Layout::vertical([Length(3), Length(shown as u16 + 2), Min(0)]).areas(area);
    let best = model::chosen(&app.accounts, None, "", 0, false).first().map(|a| format!("{} ({})", a.name, percent(a.ret))).unwrap_or_default();
    let text = format!("Şu an {} hesap var. Bu kadar hesabın en iyisi yalnızca şansla da iyi görünür. Şimdiki en iyi: {best}. Bu yüzden tek bir eşe değil, \
                        grubun ortalama farkına bak.", app.accounts.len());
    frame.render_widget(Paragraph::new(text).yellow().wrap(Wrap { trim: true }), note);

    let rows = by.iter().take(shown.saturating_sub(1)).chain(by.last()).map(|(g, n, mean, up)| {
        Row::new([Cell::new(g.clone()), right(n.to_string()), gain(points(*mean), *mean), right(format!("{up}/{n}"))])
    });
    table(frame, top, format!("Hedef rejimde açık olan − hep açık olan, ortalama ({} grup) ", by.len() - 1), &["grup", ">eş", ">ortalama fark", ">fark artı"],
          vec![Min(12), Length(5), Length(14), Length(10)], rows);

    let page = rest.height.saturating_sub(2) as usize;
    let at = list.iter().position(|p| Some(&p.gated.name) == app.cursor.as_ref()).unwrap_or(0);
    let rows = list.iter().enumerate().skip(first(at, list.len(), page)).map(|(i, p)| {
        let star = if p.same_start() { "" } else { " *" };
        mark(Row::new([
            Cell::new(p.always.name.clone() + star), Cell::new(fit(&p.gated.group, 10)), Cell::new(gate(Some(p.gate), p.gated.active)),
            gain(percent(p.always.ret), p.always.ret), gain(percent(p.gated.ret), p.gated.ret), gain(points(p.gain()), p.gain()),
            right(percent(p.always.max_dd).replace('+', "")), right(percent(p.gated.max_dd).replace('+', "")),
        ]), i == at)
    });
    let note = if list.iter().all(|p| p.same_start()) { "" } else { "(* farklı günlerde açıldı, ortalamaya girmez) " };
    table(frame, rest, format!("{} eş, en büyük fark üstte {note}", list.len()), &["sinyal", "grup", "hedef", ">hep açık", ">hedefte", ">fark", ">DD hep", ">DD hedef"],
          vec![Min(20), Length(10), Length(9), Length(9), Length(9), Length(12), Length(8), Length(8)], rows);
    app.page = page;
}

/// A difference of two percentages, in percentage points.
fn points(x: f64) -> String {
    if x.is_finite() { signed(x * 100.0, 2) + " puan" } else { "-".into() }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::feed::Poller;
    use crate::{app::Action, demo};
    use ratatui::Terminal;
    use ratatui::backend::TestBackend;
    use ratatui::crossterm::event::{KeyCode, KeyEvent};

    const NOW: i64 = 1_798_291_840_000;

    #[test]
    fn numbers_as_text() {
        assert_eq!((plain(1234567.891, 1), plain(-0.004, 2), plain(-1234.5, 0), plain(f64::NAN, 2)), ("1,234,567.9".into(), "0.00".into(), "-1,234".into(), "-".into()));
        assert_eq!((signed(12.0, 0), signed(-12.0, 0), signed(0.0, 0), percent(0.0512), percent(-1.5)), ("+12".into(), "-12".into(), "0".into(), "+5.12%".into(), "-150%".into()));
        assert_eq!((price(97250.0), price(0.0189), price(100.0), price(0.0), amount(0.00376011)), ("97,250".into(), "0.0189".into(), "100".into(), "0".into(), "0.00376".into()));
        assert_eq!((clock(NOW), date(NOW), when(Some(NOW), NOW), when(Some(NOW - DAY), NOW)), ("13:30:40".into(), "26.12".into(), "16:30".into(), "25.12".into()));
        assert_eq!((date(951_782_400_000), date(0)), ("29.02".into(), "01.01".into()));
        assert_eq!((fit("supertrend:n=10,k=3.0@trend", 18), fit("short", 18)), ("supertrend:…@trend".into(), "short".into()));
        assert_eq!((first(0, 100, 10), first(50, 100, 10), first(99, 100, 10), first(3, 5, 10)), (0, 45, 90, 0));
    }

    fn screen(app: &mut App, width: u16, height: u16) -> String {
        let mut terminal = Terminal::new(TestBackend::new(width, height)).unwrap();
        terminal.draw(|f| draw(f, app, NOW)).unwrap();
        let b = terminal.backend().buffer();
        (0..height).map(|y| (0..width).map(|x| b[(x, y)].symbol()).collect::<String>().trim_end().to_string() + "\n").collect()
    }

    fn press(app: &mut App, keys: &str) -> Action {
        let mut last = Action::Stay;
        for c in keys.chars() {
            last = app.key(KeyEvent::from(match c {
                '\n' => KeyCode::Enter,
                '\x1b' => KeyCode::Esc,
                '\t' => KeyCode::Tab,
                '↓' => KeyCode::Down,
                '⇓' => KeyCode::PageDown,
                c => KeyCode::Char(c),
            }));
        }
        last
    }

    /// Set VIEW_SNAPSHOTS to a folder to keep the screens as text files.
    fn keep(name: &str, text: &str) {
        if let Ok(dir) = std::env::var("VIEW_SNAPSHOTS") {
            std::fs::write(format!("{dir}/view-{name}.txt"), text).unwrap();
        }
    }

    #[test]
    fn every_screen_with_five_hundred_accounts() {
        let (mut get, mut poller, mut app) = (demo::get(500, 0), Poller::default(), App::new());
        let first = screen(&mut app, 100, 30);
        assert!(first.contains("ilk cevap bekleniyor"));
        app.take(poller.ask(&mut get, None), NOW);

        let text = screen(&mut app, 100, 30);
        keep("1-hesaplar", &text);
        for part in ["Binance bağlı", "UTC 13:30:40  TR 16:30:40", "500 hesap, sıra: toplam % ▼", "Gruplar", "hepsi", "emir 146 ms"] {
            assert!(text.contains(part), "{part}\n{text}");
        }
        let best = app.listed()[0].name.clone();
        press(&mut app, "↓↓");
        assert_eq!(app.cursor, Some(app.listed()[2].name.clone()));
        press(&mut app, "1/rsi2");
        assert!(app.typing && screen(&mut app, 100, 30).contains("ara: rsi2_"));
        let group = app.group.clone().unwrap();
        press(&mut app, "\n");
        assert!(app.listed().iter().all(|a| a.group == group && a.name.contains("rsi2")) && group == "meanrev" && !app.listed().is_empty());
        press(&mut app, "\x1bs");
        assert!(screen(&mut app, 100, 30).contains("sıra: bugün ▼"));

        press(&mut app, "ssssss");
        app.cursor = None;
        let Action::Follow(Some(name)) = press(&mut app, "\n") else { panic!("Enter opens an account") };
        assert_eq!(name, best);
        assert!(screen(&mut app, 100, 30).contains("Yükleniyor"));
        app.take(poller.ask(&mut get, Some(&name)), NOW);
        app.trouble = None;
        for size in [(100, 30), (160, 50)] {
            let text = screen(&mut app, size.0, size.1);
            keep(if size.0 == 100 { "2-hesap" } else { "2-hesap-genis" }, &text);
            for part in [name.as_str(), "Equity, saatlik", "liquidation", "slippage", "bekleyen emir", "TP SELL 0.05 ETHUSDT @ 3,600", "delay"] {
                assert!(text.contains(part), "{part}\n{text}");
            }
        }
        press(&mut app, "↓⇓");
        assert!(app.scroll[0] <= 1 && app.scroll[1] <= 1);
        assert!(matches!(press(&mut app, "\x1b"), Action::Follow(None)) && app.screen == Screen::Accounts && app.detail.is_none());

        press(&mut app, "a");
        let text = screen(&mut app, 100, 30);
        keep("3-akis", &text);
        assert!(text.contains("maliyet") && text.contains("ödendi") && text.contains("BUY") && text.contains("SELL"));
        press(&mut app, "↓");
        let seen = screen(&mut app, 100, 30).lines().nth(4).unwrap().to_string();
        app.take(poller.ask(&mut get, None), NOW);
        assert_eq!(screen(&mut app, 100, 30).lines().nth(4).unwrap(), seen); // new rows do not push away what is being read

        press(&mut app, "\t");
        let text = screen(&mut app, 100, 30);
        keep("4-esler", &text);
        for part in ["Şu an 500 hesap var", "yalnızca şansla", "hepsi", "puan", "en büyük fark üstte"] {
            assert!(text.contains(part), "{part}\n{text}");
        }
        press(&mut app, "?");
        assert!(screen(&mut app, 100, 30).contains("on binde bir"));
        press(&mut app, "?");
        assert!(!app.help && matches!(press(&mut app, "q"), Action::Quit));
        for (w, h) in [(60, 15), (59, 14), (1, 1), (300, 90)] {
            for keys in ["h", "a", "e"] {
                press(&mut app, keys);
                screen(&mut app, w, h); // no size breaks it
            }
        }
    }

    #[test]
    fn desk_gone_and_nothing_there() {
        let (mut get, mut poller, mut app) = (demo::get(1, 0), Poller::default(), App::new());
        app.take(Err("connection refused".into()), NOW);
        assert!(screen(&mut app, 100, 30).contains("connection refused"));
        app.take(poller.ask(&mut get, None), NOW - 12_000);
        app.take(Err("connection refused".into()), NOW);
        let text = screen(&mut app, 100, 30);
        assert!(text.contains("ekrandaki veri 12 sn önceki") && text.contains("1 hesap, sıra"), "{text}");
        app.accounts.clear();
        for keys in ["h↓\n", "a↓", "e↓\n"] {
            press(&mut app, keys);
            screen(&mut app, 100, 30);
        }
        assert!(app.open.is_none());
    }
}
