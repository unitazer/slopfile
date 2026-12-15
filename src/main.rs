use clap::{Parser, Subcommand};
use slopfile::control::{Cmd, Req};
use slopfile::{api::LlamaClient, control, daemon, load_app_config, scan_transcripts, transcript};
use std::collections::{HashMap, HashSet};
use std::fs::OpenOptions;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime};
use tokio::sync::Mutex;
use tokio::time::sleep;
use tracing::{error, info, warn};

async fn record_park(
  path: &Path,
  name: &str,
  token: u64,
  parked: &Mutex<HashMap<PathBuf, Option<SystemTime>>>,
  parked_at_token: &Mutex<HashMap<PathBuf, u64>>,
) {
  let parked_at = transcript::fingerprint(path).map(|(t, _)| t);
  parked.lock().await.insert(path.to_path_buf(), parked_at);
  parked_at_token
    .lock()
    .await
    .insert(path.to_path_buf(), token);
  control::update(name, |s| s.parked = true);
}

const THROTTLE_SECS: u64 = 5;
const PARK_AFTER_FAILURES: u32 = 5;

#[derive(Parser)]
#[command(
  name = "slopfile",
  about = "file-as-UI coding agent daemon: streams model responses into session .md files"
)]
struct Cli {
  #[command(subcommand)]
  command: Option<Command>,
}

#[derive(Subcommand)]
enum Command {
  /// Write a new session file (local, no daemon needed)
  Init {
    path: String,
  },
  /// Create a new session file (alias for init)
  Create {
    path: String,
  },
  /// Arm and generate; same commands as the host `sf` CLI, for use inside the container
  Send {
    session: String,
  },
  Abort {
    session: String,
  },
  Stop {
    session: String,
  },
  /// Abort and disarm (non-resumable until resume/send)
  Kill {
    session: String,
  },
  /// Arm/unpark an existing session
  Resume {
    session: String,
  },
  Status {
    session: String,
  },
  /// List sessions in transcripts directory
  List,
}

fn acquire_daemon_lock(transcripts_dir: &str) -> std::fs::File {
  let lock_path = Path::new(transcripts_dir).join(".slopfile.lock");
  let file = OpenOptions::new()
    .create(true)
    .write(true)
    .truncate(false)
    .open(&lock_path)
    .unwrap_or_else(|e| {
      eprintln!("slopfile: cannot open {}: {e}", lock_path.display());
      std::process::exit(1);
    });
  if let Err(e) = file.try_lock() {
    eprintln!(
      "slopfile: another daemon already holds {} ({e}); refusing to run two instances",
      lock_path.display()
    );
    std::process::exit(1);
  }
  file
}

#[tokio::main]
async fn main() {
  tracing_subscriber::fmt()
    .with_env_filter(
      tracing_subscriber::EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| "slopfile=info,warn".into()),
    )
    .init();

  let app_cfg = load_app_config();
  let addr = control::addr_from_env();
  let cli = Cli::parse();
  if let Some(command) = cli.command {
    return dispatch(command, &app_cfg, &addr).await;
  }

  info!(
    "slopfile: workdir={} transcripts={} model={} api={} providers=[{}] sweep={}ms confirmations={:?} control={addr}",
    app_cfg.workdir,
    app_cfg.transcripts_dir,
    app_cfg.default_session_model,
    app_cfg.endpoint_or_api_base().base,
    app_cfg
      .providers
      .keys()
      .cloned()
      .collect::<Vec<_>>()
      .join(", "),
    app_cfg.sweep_interval_ms,
    app_cfg.confirmations
  );
  std::fs::create_dir_all(&app_cfg.transcripts_dir).ok();

  let _daemon_lock = acquire_daemon_lock(&app_cfg.transcripts_dir);

  {
    let cfg = app_cfg.clone();
    let bind = addr.clone();
    tokio::spawn(async move {
      if let Err(e) = control::serve(&bind, cfg).await {
        error!("control channel is down: {e}");
      }
    });
  }

  // Constructing a `reqwest::Client` parses the system CA bundle, which costs ~10ms. The sweep
  // spawns a task per transcript every tick, so building one per task pinned a couple of cores on
  // cert decoding even when every session was idle and no request was ever sent. The client is
  // `Arc`-backed; build it once and hand each task a clone.
  let base_client = LlamaClient::new(&app_cfg);
  let busy: Arc<Mutex<HashSet<PathBuf>>> = Arc::new(Mutex::new(HashSet::new()));
  let throttled: Arc<Mutex<HashMap<PathBuf, Instant>>> = Arc::new(Mutex::new(HashMap::new()));
  let failures: Arc<Mutex<HashMap<PathBuf, u32>>> = Arc::new(Mutex::new(HashMap::new()));
  // A park records the arm token it happened at, so the sweep can tell "the user has sent since
  // we parked" from "the user sent once, long ago, and the flag was never cleared". `armed` alone
  // cannot make that distinction: it is only reset on the paths that return `Ok`, so after any
  // error it latches true forever and the session unpark-loops instead of parking at all.
  let parked: Arc<Mutex<HashMap<PathBuf, Option<SystemTime>>>> =
    Arc::new(Mutex::new(HashMap::new()));
  let parked_at_token: Arc<Mutex<HashMap<PathBuf, u64>>> = Arc::new(Mutex::new(HashMap::new()));

  loop {
    // A sweep that cannot list the directory drives nothing, and must say so rather than looking
    // identical to "no sessions exist".
    let files = match scan_transcripts(&app_cfg.transcripts_dir) {
      Ok(files) => files,
      Err(e) => {
        error!(
          "cannot scan {}: {e}; no session will be driven this sweep",
          app_cfg.transcripts_dir
        );
        sleep(Duration::from_millis(app_cfg.sweep_interval_ms.max(50))).await;
        continue;
      }
    };
    // Entries for files that no longer exist are never revisited, so they would accumulate forever.
    {
      let live: HashSet<&Path> = files.iter().map(PathBuf::as_path).collect();
      let mut throttled = throttled.lock().await;
      throttled.retain(|p, _| live.contains(p.as_path()));
      drop(throttled);
      parked
        .lock()
        .await
        .retain(|p, _| live.contains(p.as_path()));
      failures
        .lock()
        .await
        .retain(|p, _| live.contains(p.as_path()));
      // Same for the arm tokens recorded alongside each park. Subagent transcripts are created and
      // removed constantly, so without this one entry per deleted file would sit here for the
      // daemon's whole life.
      parked_at_token
        .lock()
        .await
        .retain(|p, _| live.contains(p.as_path()));
    }
    for path in files {
      let name = control::session_name(&path, &app_cfg.transcripts_dir);
      if control::snapshot(&name).delivered {
        continue;
      }
      let parked_at = parked.lock().await.get(&path).copied();
      if let Some(at) = parked_at {
        // Two ways out of a park: the file changed, or the user sent again. `sf send` does not
        // touch the file, so the fingerprint alone would swallow the only command the warning
        // told the user to run. The arm token is what distinguishes a fresh send from a flag that
        // merely latched: `arm()` bumps it, and nothing else does.
        let token_at_park = parked_at_token.lock().await.get(&path).copied();
        let user_asked = match token_at_park {
          Some(t) => control::snapshot(&name).arm_token() > t,
          None => true,
        };
        if at.is_some() && !user_asked && transcript::fingerprint(&path).map(|(t, _)| t) == at {
          continue;
        }
        parked.lock().await.remove(&path);
        parked_at_token.lock().await.remove(&path);
        failures.lock().await.remove(&path);
        // Re-arm on un-park. The park exists to stop the sweep retrying on its own, and the two
        // documented ways out are an edit and `sf send` -- but in `ask` mode the sweep only drives
        // an armed session, so un-parking without arming left an edit doing nothing at all while
        // the warning told the user to try it.
        //
        // Except when the user stopped it. A session they explicitly stopped should stay stopped
        // until they say otherwise, not come back because they edited a file for some other reason.
        control::update(&name, |s| {
          if !s.stopped {
            s.arm();
          } else {
            s.parked = false;
            s.blocked = false;
          }
        });
        info!(
          "session {}: unparked ({})",
          path.display(),
          if user_asked { "sent" } else { "file changed" }
        );
      }
      let mut guard = busy.lock().await;
      if guard.contains(&path) {
        continue;
      }
      if guard.len() >= app_cfg.max_concurrent_sessions.max(1) {
        continue;
      }
      if let Some(at) = throttled.lock().await.get(&path)
        && at.elapsed() < Duration::from_secs(THROTTLE_SECS)
      {
        continue;
      }
      guard.insert(path.clone());
      drop(guard);

      let cfg = app_cfg.clone();
      let client = base_client.clone();
      let busy = busy.clone();
      let throttled = throttled.clone();
      let failures = failures.clone();
      let parked = parked.clone();
      let parked_at_token = parked_at_token.clone();
      tokio::spawn(async move {
        match daemon::drive_file(&path, &cfg, &client).await {
          Ok(()) => {
            failures.lock().await.remove(&path);
            // The provider refused and said so in the transcript. Park it now rather than letting
            // the next sweep try again -- `armed` cannot do this, because yolo mode re-drives
            // every session with work outstanding regardless.
            //
            // Test and take in one step, under one lock. Split across two acquisitions a `sf send`
            // can land in between: `arm()` bumps the token and clears `blocked`, this records the
            // *new* token as the park-time one, and the next sweep sees "no send since we parked"
            // -- so the command reports success and does nothing. Re-reading `blocked` inside the
            // closure closes the window in the other direction too.
            let token = control::update(&name, |s| {
              if !s.blocked {
                return None;
              }
              s.blocked = false;
              Some(s.arm_token())
            });
            if let Some(token) = token {
              record_park(&path, &name, token, &parked, &parked_at_token).await;
              warn!(
                "session {}: parked; the provider refused this one (noted in the transcript). Edit \
                 the file or `sf send` to try again.",
                path.display()
              );
            }
          }
          Err(e) => {
            error!("session {}: {e}", path.display());
            throttled.lock().await.insert(path.clone(), Instant::now());
            let count = {
              let mut f = failures.lock().await;
              let c = f.entry(path.clone()).or_insert(0);
              *c += 1;
              *c
            };
            if count >= PARK_AFTER_FAILURES {
              failures.lock().await.remove(&path);
              let token = control::snapshot(&name).arm_token();
              record_park(&path, &name, token, &parked, &parked_at_token).await;
              warn!(
                "session {}: parked after {PARK_AFTER_FAILURES} consecutive failures; edit the file to retry",
                path.display()
              );
            }
          }
        }
        busy.lock().await.remove(&path);
      });
    }
    sleep(Duration::from_millis(app_cfg.sweep_interval_ms)).await;
  }
}

async fn dispatch(command: Command, cfg: &slopfile::types::AppConfig, addr: &str) {
  let (cmd, session, answers) = match command {
    Command::Init { path } | Command::Create { path } => match slopfile::cmd_init(&path, cfg) {
      Ok(()) => return,
      Err(e) => {
        eprintln!("{e}");
        std::process::exit(1);
      }
    },
    Command::Send { session } => (Cmd::Send, session, vec![]),
    Command::Abort { session } => (Cmd::Abort, session, vec![]),
    Command::Stop { session } => (Cmd::Stop, session, vec![]),
    Command::Kill { session } => (Cmd::Kill, session, vec![]),
    Command::Resume { session } => (Cmd::Resume, session, vec![]),
    Command::Status { session } => (Cmd::Status, session, vec![]),
    Command::List => (Cmd::List, String::new(), vec![]),
  };
  let req = Req {
    cmd,
    session,
    answers,
  };
  match control::send_command(addr, &req).await {
    Ok(resp) if resp.ok => {
      if cmd == Cmd::Status {
        if let Some(status) = resp.status {
          println!("{status}");
        }
      } else if cmd == Cmd::List {
        if resp.sessions.is_empty() {
          println!("(no sessions)");
        } else {
          for st in &resp.sessions {
            println!("{st}");
          }
        }
      } else if let Some(status) = resp.status {
        println!("{status}");
      }
    }
    Ok(resp) => {
      eprintln!("{}", resp.error.unwrap_or_else(|| "command failed".into()));
      std::process::exit(1);
    }
    Err(e) => {
      eprintln!("{e}");
      std::process::exit(1);
    }
  }
}
