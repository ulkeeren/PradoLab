//! `desk run --root E:/tgdata [--port 8071] [--dir DIR]` and `desk stop [--port 8071]`; see engine/desk/PROTOCOL.md.
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use desk::engine::Engine;
use desk::net::{self, Shared, local_ms};
use desk::store::{self, Store, log};
use desk::{api, core::Fill};
use tokio::time::{sleep, timeout};

const SAVE_MARKS: Duration = Duration::from_secs(300); // marks alone are saved this often, everything else at once
const USAGE: &str = "desk run --root ROOT [--port 8071] [--dir DIR]   (DIR: ROOT/desk)\ndesk stop [--port 8071]";

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let opt = |name: &str| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned();
    let port = opt("--port").map_or(Ok(8071), |p| p.parse::<u16>());
    let rt = tokio::runtime::Builder::new_multi_thread().worker_threads(3).enable_all().build();
    let out = match (args.first().map(String::as_str), port, rt) {
        (Some("run"), Ok(port), Ok(rt)) => match opt("--root") {
            Some(root) => rt.block_on(run(root.into(), port, opt("--dir").map(PathBuf::from))),
            None => Err(USAGE.into()),
        },
        (Some("stop"), Ok(port), Ok(rt)) => rt.block_on(stop(port)),
        _ => Err(USAGE.into()),
    };
    if let Err(e) = out {
        log(&e);
        std::process::exit(1);
    }
}

async fn stop(port: u16) -> Result<(), String> {
    let (http, url) = (reqwest::Client::new(), format!("http://127.0.0.1:{port}"));
    http.post(format!("{url}/stop")).send().await.and_then(|r| r.error_for_status()).map_err(|e| format!("no desk on port {port}: {e}"))?;
    let until = Instant::now() + Duration::from_secs(20);
    while http.get(format!("{url}/health")).send().await.is_ok() {
        if Instant::now() > until {
            return Err("still running after 20 s".into());
        }
        sleep(Duration::from_millis(200)).await;
    }
    println!("stopped");
    Ok(())
}

/// Below normal: the recorder on this PC goes first.
fn step_back() {
    #[cfg(windows)]
    {
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GetCurrentProcess() -> isize;
            fn SetPriorityClass(process: isize, class: u32) -> i32;
        }
        unsafe { SetPriorityClass(GetCurrentProcess(), 0x4000) };
    }
}

async fn run(root: PathBuf, port: u16, dir: Option<PathBuf>) -> Result<(), String> {
    step_back();
    let logs = dir.as_ref().map_or(root.join("logs"), PathBuf::clone);
    let dir = dir.unwrap_or(root.join("desk"));
    store::log_to(logs.join("desk.log")).map_err(|e| format!("{}: {e}", logs.display()))?;
    let (store, saved) = Store::open(&dir)?;
    let mut engine = Engine::load(saved, net::DEFAULT_ORDER_MS)?;
    for l in store::tail(&dir.join(store::LOGS[0]), 32 << 20) {
        if let Ok(f) = serde_json::from_str::<Fill>(&l) {
            engine.remember_fill(f);
        }
    }
    for l in store::tail(&dir.join(store::LOGS[2]), 64 << 20) {
        let Ok(r) = serde_json::from_str::<serde_json::Value>(&l) else { continue };
        for (name, eq) in r["equity"].as_object().into_iter().flatten() {
            engine.remember_equity(r["time"].as_i64().unwrap_or(0), name, eq.as_f64().unwrap_or(0.0));
        }
    }
    let listener = tokio::net::TcpListener::bind(("127.0.0.1", port)).await.map_err(|e| format!("port {port}: {e}"))?;
    log(&format!("desk on 127.0.0.1:{port}, {} with {} accounts, {} orders on their way", dir.display(), engine.accounts.len(), engine.pending()));
    let sh = Arc::new(Shared::new(engine)?);
    net::start(&sh, root);
    let keeper = tokio::spawn(keep(sh.clone(), store));
    let mut stopping = sh.stop.subscribe();
    let quit = async move {
        tokio::select! { _ = stopping.wait_for(|s| *s) => {}, _ = tokio::signal::ctrl_c() => {} }
    };
    let served = axum::serve(listener, api::router(sh.clone(), dir)).with_graceful_shutdown(quit);
    let mut stopped = sh.stop.subscribe();
    tokio::select! { // open /ws clients would hold a graceful end forever
        r = served => r.map_err(|e| e.to_string())?,
        _ = async { let _ = stopped.wait_for(|s| *s).await; sleep(Duration::from_secs(2)).await } => {}
    }
    sh.stop.send_replace(true);
    sh.save.notify_one();
    timeout(Duration::from_secs(20), keeper).await.map_err(|_| "the last commit did not end")?.map_err(|e| e.to_string())?;
    log("desk stopped");
    Ok(())
}

/// Writes every change to the disk, several at once when they come fast.
async fn keep(sh: Arc<Shared>, mut store: Store) {
    let (mut at, mut last) = (0, None::<Instant>);
    loop {
        let _ = timeout(Duration::from_secs(1), sh.save.notified()).await;
        let end = *sh.stop.borrow();
        let due = end || last.is_none_or(|t| t.elapsed() > SAVE_MARKS) || sh.engine().version != at;
        if !due {
            continue;
        }
        let (t, now) = (Instant::now(), sh.now());
        let commit = sh.engine().commit(now);
        let done = (commit.version, commit.seq);
        let r = tokio::task::spawn_blocking(move || {
            let r = store.commit(commit);
            (store, r)
        }).await;
        let Ok((s, r)) = r else {
            log("the disk writer broke, stopping: nothing after the last commit was confirmed");
            std::process::exit(1);
        };
        store = s;
        match r {
            Ok(()) => {
                (at, last) = (done.0, Some(Instant::now()));
                sh.durable.send_replace(done);
            }
            Err(e) => log(&format!("not saved, trying again: {e}")),
        }
        if end {
            return log(&format!("saved at {}", store::stamp(local_ms())));
        }
        sleep((t.elapsed() * 4).clamp(Duration::from_millis(50), Duration::from_secs(2))).await;
    }
}
