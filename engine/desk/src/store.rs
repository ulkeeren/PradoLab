//! The files of one desk: state.json and three logs, one desk at a time.
//!
//! A commit appends the log rows, then replaces the state. Rows carry `seq`, the state the next one: after a power cut in
//! between, `open` drops the rows the state does not know, and what they told happens again from the older state. So a fill is
//! in the log exactly if it is in the account. Callers get an answer, and /fills shows a row, only after its commit.
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufRead, BufReader, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use crate::engine::{Commit, Saved};

pub const LOGS: [&str; 3] = ["fills.jsonl", "events.jsonl", "equity.jsonl"];

pub struct Store {
    dir: PathBuf,
    logs: Vec<(File, u64)>, // the length its last commit left
    owed: [Vec<u8>; 3],     // rows of commits that failed
    _lock: File,            // Windows frees it when the process ends, however it ends
}

impl Store {
    pub fn open(dir: &Path) -> Result<(Store, Option<Saved>), String> {
        let at = |p: &Path, e: io::Error| format!("{}: {e}", p.display());
        fs::create_dir_all(dir).map_err(|e| at(dir, e))?;
        let lock = File::create(dir.join("desk.lock")).map_err(|e| at(dir, e))?;
        lock.try_lock().map_err(|_| format!("another desk runs on {}", dir.display()))?;
        let path = dir.join("state.json");
        let saved: Option<Saved> = match fs::read(&path) {
            Ok(b) => Some(serde_json::from_slice(&b).map_err(|e| format!("{} is damaged ({e}); restore it, or move the folder away to start over",
                                                                          path.display()))?),
            Err(e) if e.kind() == io::ErrorKind::NotFound => None,
            Err(e) => return Err(at(&path, e)),
        };
        let mut logs = vec![];
        for name in LOGS {
            let p = dir.join(name);
            let mut f = OpenOptions::new().read(true).write(true).create(true).truncate(false).open(&p).map_err(|e| at(&p, e))?;
            let len = f.metadata().map_err(|e| at(&p, e))?.len();
            if saved.is_none() && len > 0 {
                return Err(format!("{} is gone but {name} is there; restore it, or move the folder away to start over", path.display()));
            }
            let keep = known(&mut f, len, saved.as_ref().map_or(0, |s| s.seq)).map_err(|e| at(&p, e))?;
            if keep < len {
                log(&format!("{name}: dropped {} bytes the saved state does not know", len - keep));
                f.set_len(keep).and_then(|_| f.sync_all()).map_err(|e| at(&p, e))?;
            }
            logs.push((f, keep));
        }
        Ok((Store { dir: dir.to_owned(), logs, owed: Default::default(), _lock: lock }, saved))
    }

    /// After an error nothing is lost: the rows go with the next commit, whose state is newer.
    pub fn commit(&mut self, c: Commit) -> io::Result<()> {
        for (owed, rows) in self.owed.iter_mut().zip(c.rows) {
            owed.extend(rows);
        }
        for ((f, len), rows) in self.logs.iter_mut().zip(&self.owed).filter(|(_, r)| !r.is_empty()) {
            f.set_len(*len)?; // what a failed commit left
            f.seek(SeekFrom::Start(*len))?;
            f.write_all(rows)?;
            f.sync_data()?;
        }
        let tmp = self.dir.join("state.json.tmp");
        let mut f = File::create(&tmp)?;
        f.write_all(&c.state)?;
        f.sync_all()?;
        drop(f);
        fs::rename(&tmp, self.dir.join("state.json"))?;
        for ((_, len), rows) in self.logs.iter_mut().zip(self.owed.iter_mut()) {
            *len += rows.len() as u64;
            rows.clear();
        }
        Ok(())
    }
}

fn seq_of(line: &[u8]) -> Option<u64> {
    let digits = line.strip_prefix(b"{\"seq\":")?;
    if !line.ends_with(b"}") {
        return None; // torn
    }
    std::str::from_utf8(&digits[..digits.iter().position(|c| !c.is_ascii_digit())?]).ok()?.parse().ok()
}

/// How much of the log the state knows: up to the end of its last row before `seq`.
fn known(f: &mut File, len: u64, seq: u64) -> io::Result<u64> {
    let start = len.saturating_sub(64 << 20); // far more than one commit
    f.seek(SeekFrom::Start(start))?;
    let mut tail = vec![];
    f.read_to_end(&mut tail)?;
    let (mut at, mut keep) = (start, start);
    for l in tail.split_inclusive(|&c| c == b'\n') {
        at += l.len() as u64;
        if l.strip_suffix(b"\n").and_then(seq_of).is_some_and(|s| s < seq) {
            keep = at;
        }
    }
    Ok(keep)
}

/// Up to `limit` rows with `after` < seq < `before`, as a JSON list. Rows are in order, so it searches by halves.
pub fn rows(path: &Path, after: i64, before: u64, limit: usize) -> io::Result<Vec<u8>> {
    let mut f = BufReader::new(File::open(path)?);
    let (mut lo, mut hi, mut line) = (0, f.get_ref().metadata()?.len(), vec![]);
    while hi - lo > 1 << 16 {
        let mid = lo + (hi - lo) / 2;
        f.seek(SeekFrom::Start(mid))?;
        line.clear();
        let skipped = f.read_until(b'\n', &mut line)? as u64;
        line.clear();
        f.read_until(b'\n', &mut line)?;
        match seq_of(line.trim_ascii_end()) {
            Some(s) if s as i64 <= after => lo = mid + skipped,
            _ => hi = mid,
        }
    }
    f.seek(SeekFrom::Start(lo))?;
    let (mut out, mut n) = (vec![b'['], 0);
    loop {
        line.clear();
        if n == limit || f.read_until(b'\n', &mut line)? == 0 {
            break;
        }
        match seq_of(line.trim_ascii_end()) {
            Some(s) if s >= before => break,
            Some(s) if s as i64 > after => {
                if n > 0 {
                    out.push(b',');
                }
                out.extend(line.trim_ascii_end());
                n += 1;
            }
            _ => {}
        }
    }
    out.push(b']');
    Ok(out)
}

/// The last lines of a log, for what is shown from memory.
pub fn tail(path: &Path, bytes: u64) -> Vec<String> {
    let read = || -> io::Result<Vec<u8>> {
        let mut f = File::open(path)?;
        let len = f.metadata()?.len();
        f.seek(SeekFrom::Start(len.saturating_sub(bytes)))?;
        let mut b = vec![];
        f.read_to_end(&mut b)?;
        Ok(b)
    };
    String::from_utf8_lossy(&read().unwrap_or_default()).lines().map(str::to_owned).collect()
}

// --- desk.log ------------------------------------------------------------------------------------------------------------

static LOG: Mutex<Option<(PathBuf, File, u64)>> = Mutex::new(None);
const LOG_BYTES: u64 = 5_000_000;

pub fn log_to(path: PathBuf) -> io::Result<()> {
    if let Some(d) = path.parent() {
        fs::create_dir_all(d)?;
    }
    let f = OpenOptions::new().append(true).create(true).open(&path)?;
    let len = f.metadata()?.len();
    *LOG.lock().unwrap() = Some((path, f, len));
    Ok(())
}

/// One line in desk.log (kept: this file and the three before it) and on the console.
pub fn log(text: &str) {
    let ms = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_millis() as i64);
    let row = format!("{} {text}\n", stamp(ms));
    eprint!("{row}");
    let mut l = LOG.lock().unwrap();
    let Some((path, f, len)) = l.as_mut() else { return };
    if *len > LOG_BYTES {
        let old = |i: u32| path.with_extension(format!("log.{i}"));
        let _ = (fs::rename(old(2), old(3)), fs::rename(old(1), old(2)), fs::copy(&*path, old(1)));
        if f.set_len(0).is_ok() {
            *len = 0;
        }
    }
    let _ = f.write_all(row.as_bytes());
    *len += row.len() as u64;
}

/// 2026-12-26 10:42:22 UTC from epoch ms (days to date: Howard Hinnant's civil_from_days).
pub fn stamp(ms: i64) -> String {
    let (days, s) = (ms.div_euclid(86_400_000), ms.rem_euclid(86_400_000) / 1000);
    let z = days + 719_468;
    let (era, doe) = (z.div_euclid(146_097), z.rem_euclid(146_097));
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let (d, m) = (doy - (153 * mp + 2) / 5 + 1, if mp < 10 { mp + 3 } else { mp - 9 });
    let y = yoe + era * 400 + i64::from(m <= 2);
    format!("{y}-{m:02}-{d:02} {:02}:{:02}:{:02}", s / 3600, s / 60 % 60, s % 60)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn commit(seq: u64, rows: &str) -> Commit {
        let state = format!(r#"{{"version":1,"time":0,"seq":{seq},"next_order":1,"hour":0,"last_data":0,"marks":{{}},"accounts":[]}}"#);
        Commit { version: 0, seq, rows: [rows.as_bytes().to_vec(), vec![], vec![]], state: state.into_bytes() }
    }

    #[test]
    fn a_power_cut_neither_loses_nor_doubles_rows() {
        let dir = std::env::temp_dir().join(format!("desk-store-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let row = |i: u64| format!("{{\"seq\":{i},\"x\":\"{}\"}}\n", "y".repeat(40));
        let (mut s, none) = Store::open(&dir).unwrap();
        assert!(none.is_none());
        assert!(Store::open(&dir).is_err(), "one desk at a time");
        s.commit(commit(5_000, &(0..5_000).map(row).collect::<String>())).unwrap();
        drop(s);
        // the log got two more rows and half a third, the state did not
        let p = dir.join(LOGS[0]);
        let good = fs::read(&p).unwrap();
        OpenOptions::new().append(true).open(&p).unwrap().write_all(format!("{}{}{{\"seq\":5002,\"x", row(5000), row(5001)).as_bytes()).unwrap();
        let (s, saved) = Store::open(&dir).unwrap();
        assert_eq!((saved.unwrap().seq, fs::read(&p).unwrap() == good), (5_000, true));
        let got: Vec<serde_json::Value> = serde_json::from_slice(&rows(&p, 4_321, 4_324, 500).unwrap()).unwrap();
        assert_eq!(got.iter().map(|r| r["seq"].as_u64().unwrap()).collect::<Vec<_>>(), [4_322, 4_323]);
        assert_eq!(serde_json::from_slice::<Vec<serde_json::Value>>(&rows(&p, -1, 5_000, 3).unwrap()).unwrap().len(), 3);
        drop(s);
        fs::remove_file(dir.join("state.json")).unwrap();
        assert!(Store::open(&dir).is_err(), "logs without a state");
        fs::remove_dir_all(&dir).unwrap();
        assert_eq!(stamp(1_798_281_742_842), "2026-12-26 10:42:22");
    }
}
