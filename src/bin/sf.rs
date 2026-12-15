use clap::{Parser, Subcommand};
use env_logger::Env;
use log::info;
use slopfile::api::LlamaClient;
use slopfile::control::{self, Cmd, Req};
use slopfile::tokens;
use slopfile::transcript;
use slopfile::types::AppConfig;
use std::path::{Path, PathBuf};
use std::process::exit;

#[derive(Parser)]
#[command(name = "sf", about = "talk to a running slopfile daemon", version)]
struct Cli {
  #[arg(long, global = true)]
  addr: Option<String>,
  #[arg(long, global = true)]
  transcripts: Option<PathBuf>,
  #[command(subcommand)]
  command: Command,
}

#[derive(Subcommand)]
enum Command {
  /// Create a new session file
  Init { session: String },
  /// Create a new session file (alias for init)
  Create { session: String },
  /// Arm the session and start generating
  Send { session: String },
  /// Let the current turn finish, then go idle
  Stop { session: String },
  /// Kill the in-flight stream right now
  Abort { session: String },
  /// Abort and disarm a session (non-resumable until resume/send)
  Kill { session: String },
  /// Arm/unpark an existing session so the daemon picks it up
  Resume { session: String },
  /// Show what the daemon is doing with the session
  Status { session: String },
  /// List sessions known in the transcripts directory
  List,
  /// Answer the questions the model asked
  Question {
    session: String,
    answers: Vec<String>,
  },
  /// Report the token budget for a session
  Tokens { session: String },
  /// Show LLM/API status including effective max context window/budget
  #[command(name = "llm-status", alias = "api-status")]
  LlmStatus { session: String },
}

#[tokio::main]
async fn main() {
  env_logger::Builder::from_env(Env::default().default_filter_or("info")).init();
  let cli = Cli::parse();
  let cfg = slopfile::load_app_config();
  let addr = cli
    .addr
    .or_else(|| std::env::var("SF_ADDR").ok())
    .unwrap_or_else(|| control::DEFAULT_ADDR.to_string());
  let transcripts = cli
    .transcripts
    .map(|p| p.to_string_lossy().into_owned())
    .or_else(|| std::env::var("SLOPFILE_TRANSCRIPTS").ok())
    .unwrap_or(cfg.transcripts_dir.clone());

  match run(cli.command, &addr, &transcripts, &cfg).await {
    Ok(()) => {}
    Err(why) => {
      eprintln!("{why}");
      exit(1);
    }
  }
}

async fn run(
  command: Command,
  addr: &str,
  transcripts: &str,
  cfg: &AppConfig,
) -> Result<(), String> {
  match command {
    Command::Init { session } | Command::Create { session } => init(&session, transcripts, cfg),
    Command::Tokens { session } => tokens(&session, transcripts, cfg).await,
    Command::LlmStatus { session } => llm_status(&session, transcripts, cfg),
    Command::Send { session } => remote(addr, Cmd::Send, &session, vec![]).await,
    Command::Stop { session } => remote(addr, Cmd::Stop, &session, vec![]).await,
    Command::Abort { session } => remote(addr, Cmd::Abort, &session, vec![]).await,
    Command::Kill { session } => remote(addr, Cmd::Kill, &session, vec![]).await,
    Command::Resume { session } => remote(addr, Cmd::Resume, &session, vec![]).await,
    Command::Status { session } => remote(addr, Cmd::Status, &session, vec![]).await,
    Command::List => remote(addr, Cmd::List, "", vec![]).await,
    Command::Question { session, answers } => remote(addr, Cmd::Question, &session, answers).await,
  }
}

async fn remote(addr: &str, cmd: Cmd, session: &str, answers: Vec<String>) -> Result<(), String> {
  with_timeout(remote_inner(addr, cmd, session, answers)).await
}

async fn with_timeout<F: std::future::Future<Output = Result<(), String>>>(
  f: F,
) -> Result<(), String> {
  match tokio::time::timeout(std::time::Duration::from_secs(10), f).await {
    Ok(r) => r,
    Err(_) => Err("control: the daemon did not reply within 10s (is it running?)".to_string()),
  }
}

async fn remote_inner(
  addr: &str,
  cmd: Cmd,
  session: &str,
  answers: Vec<String>,
) -> Result<(), String> {
  let req = Req {
    cmd,
    session: session.to_string(),
    answers,
  };
  let resp = control::send_command(addr, &req)
    .await
    .map_err(|e| e.to_string())?;
  if !resp.ok {
    return Err(resp.error.unwrap_or_else(|| "command failed".to_string()));
  }
  if cmd == Cmd::Status {
    if let Some(status) = &resp.status {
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
  } else if let Some(status) = &resp.status {
    // For kill/resume/send/stop/abort show resulting status to be explicit.
    println!("{status}");
  }
  if session.is_empty() {
    info!("command `{}` sent", cmd.as_str());
  } else {
    info!("command `{}` sent to task `{}`", cmd.as_str(), session);
  }
  Ok(())
}

/// Creating a session is pure local file work, and must work with no daemon running. The only hard
/// part is finding the transcripts directory, which `load_app_config` now resolves for the host.
fn init(session: &str, transcripts: &str, cfg: &AppConfig) -> Result<(), String> {
  if is_explicit_path(session) {
    let path = Path::new(session).to_path_buf();
    if let Some(dir) = path.parent()
      && !dir.as_os_str().is_empty()
    {
      std::fs::create_dir_all(dir).map_err(|e| format!("cannot create {}: {e}", dir.display()))?;
    }
    control::create_session(&path, cfg, &[])?;
    info!("initialized task `{}`", path.display());
    return Ok(());
  }

  // Session-id mode: normalize + containment checks, then create with safe parent-dir creation.
  let path = control::create_session_by_name_in(cfg, transcripts, session)?;
  info!("initialized task `{}`", path.display());
  Ok(())
}

fn is_explicit_path(session: &str) -> bool {
  let asked = Path::new(session);
  asked.is_absolute() || session.starts_with("./") || session.starts_with("../") || asked.exists()
}

fn local_path(session: &str, transcripts: &str) -> Result<PathBuf, String> {
  if is_explicit_path(session) {
    return Ok(Path::new(session).to_path_buf());
  }
  // Session-id mode: route through normalize + containment checks.
  control::resolve_path_in(transcripts, session)
}

fn llm_status(session: &str, transcripts: &str, cfg: &AppConfig) -> Result<(), String> {
  let path = local_path(session, transcripts)?;
  if !path.exists() {
    return Err(format!("no such task `{}`", path.display()));
  }
  let parsed = transcript::load(&path)?;
  let client = LlamaClient::new(cfg).for_provider(cfg, parsed.provider(), parsed.headers())?;
  let endpoint = client.endpoint().clone();
  let model = parsed
    .model()
    .map(str::to_owned)
    .unwrap_or_else(|| cfg.default_session_model.clone());
  let model_source = if parsed.model().is_some() {
    "session config"
  } else {
    "app config default"
  };
  let (provider, provider_source) = match parsed.provider() {
    Some(p) => (p.to_string(), "session config"),
    None => match cfg.provider.as_deref() {
      Some(p) => (p.to_string(), "app config default"),
      None => (
        "(default endpoint)".to_string(),
        "app config api_base/default",
      ),
    },
  };
  let (max_context_tokens, max_context_tokens_source) = match parsed.config.max_context_tokens {
    Some(n) => (n, "session config override"),
    None => (cfg.max_context_tokens, "app config"),
  };
  let budget = slopfile::tokens::context_budget(&parsed.config, cfg);
  let allowance = slopfile::tokens::output_allowance(budget);
  let prompt_budget = slopfile::tokens::prompt_budget(budget);

  println!("llm status: {}", path.display());
  println!("  provider:          {} ({})", provider, provider_source);
  println!("  endpoint:          {}", endpoint.base);
  println!("  model:             {} ({})", model, model_source);
  println!(
    "  max context:       {} tokens ({}, effective/configured budget; provider may not expose true model window)",
    max_context_tokens, max_context_tokens_source
  );
  println!("  prompt budget:     {} tokens", prompt_budget);
  println!("  output allowance:  {} tokens", allowance);
  println!(
    "  token measurement: no measured prompt ratio available from CLI (daemon tracks last sample in memory); ratio-based estimate used when available"
  );
  println!(
    "  last prompt sample: unknown from CLI (use in-session llm_status tool / daemon for live sample)"
  );
  println!(
    "  note: configured/effective context window budget (not a provider-reported model maximum)"
  );
  info!(
    "command `llm-status` reported for task `{}`",
    path.display()
  );
  Ok(())
}

async fn tokens(session: &str, transcripts: &str, cfg: &AppConfig) -> Result<(), String> {
  let path = local_path(session, transcripts)?;
  if !path.exists() {
    return Err(format!("no such task `{}`", path.display()));
  }
  let parsed = transcript::load(&path)?;
  let endpoint = LlamaClient::new(cfg)
    .for_provider(cfg, parsed.provider(), parsed.headers())?
    .endpoint()
    .clone();
  let model = parsed
    .model()
    .map(str::to_owned)
    .unwrap_or_else(|| cfg.default_session_model.clone());
  let messages = parsed.request_messages();
  let tool_defs = slopfile::tools::advertised(&parsed.config);
  let tools_chars = serde_json::to_string(&tool_defs).map_or(0, |s| s.len() as u64);
  let budget = slopfile::tokens::context_budget(&parsed.config, cfg);
  let allowance = slopfile::tokens::output_allowance(budget);
  println!("tokens: {}", path.display());
  // No anchor here: the measured sample lives in the daemon's memory for the session it belongs
  // to. Without it we report payload size and budget honestly instead of guessing.
  let plan = match slopfile::tokens::build_request_messages(
    &parsed,
    &messages,
    cfg,
    &endpoint.base,
    &model,
    &slopfile::tokens::Counting {
      anchor: None,
      tools_chars,
    },
  ) {
    Ok(plan) => plan,
    Err(e) => {
      // The breakdown is most useful on the transcript that cannot be sent, so print it before
      // returning the refusal instead of making the caller run a second command.
      println!(
        "  context budget: {budget}  output allowance: {allowance}  prompt budget: {}",
        budget.saturating_sub(allowance)
      );
      return Err(format!("tokens: {e}"));
    }
  };
  println!("  messages:     {} sent", messages.len());
  match plan.token_count {
    Some(n) => {
      let headroom = tokens::prompt_budget(budget).saturating_sub(n as u32);
      println!("  model tokens: {n}  (estimated from measured prompt ratio)");
      println!("  headroom:     {headroom} tokens");
    }
    None => println!(
      "  model tokens: unknown (no measured prompt ratio available; payload {} bytes)",
      plan.payload_chars
    ),
  }
  println!(
    "  context budget: {budget}  output allowance: {allowance}  prompt budget: {}",
    budget.saturating_sub(allowance)
  );
  info!("command `tokens` reported for task `{}`", path.display());
  Ok(())
}
