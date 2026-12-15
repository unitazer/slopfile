use crate::flow;
use crate::questions;

use crate::transcript;
use crate::types::{AppConfig, PromptSample};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::{TcpListener, TcpStream};

pub const DEFAULT_ADDR: &str = "127.0.0.1:8787";
/// The control port has no authentication, so a request has to be small and a client has to
/// actually send one: neither bound is reachable through the session commands themselves.
const MAX_REQUEST_BYTES: usize = 64 * 1024;
const MAX_SESSION_NAME: usize = 128;
const CONTROL_READ_TIMEOUT_SECS: u64 = 10;

#[derive(Debug, Clone)]
pub struct SessionState {
  pub armed: bool,
  pub abort: bool,
  pub parked: bool,
  pub running: bool,
  pub context_full: bool,
  pub delivered: bool,
  pub phase: Phase,
  pub pending_questions: usize,
  pub model: String,
  /// The endpoint this session is talking to, so `sf status` can answer "which one is this?"
  pub endpoint: String,
  /// The last request as the provider counted it. In-memory on purpose: it is a cache of an
  /// observation, and a daemon restart costs exactly one uncalibrated turn.
  pub last_prompt: Option<PromptSample>,
  /// The provider refused the request and retrying will not help. Unlike a failure this is
  /// terminal on its own: the session stops immediately instead of being re-driven every sweep
  /// until the park threshold, which against a spent quota is the difference between one wasted
  /// request and several hundred.
  pub blocked: bool,
  /// The user ran `sf stop`. An edit to the file un-parks a session, and without this that edit
  /// would quietly restart something they had deliberately stopped.
  pub stopped: bool,
  arm_token: u64,
}

impl Default for SessionState {
  fn default() -> Self {
    Self {
      armed: false,
      abort: false,
      parked: false,
      running: false,
      context_full: false,
      delivered: false,
      phase: Phase::Idle,
      pending_questions: 0,
      model: String::new(),
      endpoint: String::new(),
      last_prompt: None,
      blocked: false,
      stopped: false,
      arm_token: 0,
    }
  }
}

impl SessionState {
  pub fn arm(&mut self) {
    self.armed = true;
    self.parked = false;
    // An explicit stop is the user saying "not this one". Re-arming it because the file happened
    // to change is how a stopped session comes back to life on its own.
    self.stopped = false;
    // A send is the user saying "try again", which is also how a provider refusal gets cleared.
    self.blocked = false;
    // The previous burst may have hit the ceiling; a fresh send is a fresh measurement.
    self.context_full = false;
    self.arm_token += 1;
  }

  pub fn disarm(&mut self) {
    self.armed = false;
    self.stopped = true;
  }

  pub fn request_abort(&mut self) {
    self.abort = true;
  }

  pub fn take_abort(&mut self) -> bool {
    std::mem::take(&mut self.abort)
  }

  pub fn clear_abort(&mut self) {
    self.abort = false;
  }

  pub fn kill(&mut self) {
    // Cooperative stop: abort in-flight stream and disarm so sweep won't restart it.
    // "Stopped" means non-resumable until explicit resume/send (which arm() clears).
    self.abort = true;
    self.armed = false;
    self.stopped = true;
    self.parked = false;
    self.context_full = false;
  }

  pub fn resume(&mut self) {
    self.arm();
  }

  pub fn arm_token(&self) -> u64 {
    self.arm_token
  }

  /// Called when the daemon goes idle: disarms unless a `send` landed after this burst started.
  pub fn settle(&mut self, token_at_entry: u64) {
    if self.arm_token == token_at_entry {
      self.armed = false;
    }
  }

  pub fn status(&self, name: &str) -> Status {
    Status {
      session: name.to_string(),
      phase: self.phase,
      running: self.running,
      armed: self.armed,
      abort: self.abort,
      parked: self.parked,
      blocked: self.blocked,
      stopped: self.stopped,
      context_full: self.context_full,
      pending_questions: self.pending_questions,
      model: self.model.clone(),
      endpoint: self.endpoint.clone(),
    }
  }
}

pub type Registry = Arc<Mutex<HashMap<String, SessionState>>>;

fn registry() -> &'static Registry {
  static REGISTRY: OnceLock<Registry> = OnceLock::new();
  REGISTRY.get_or_init(|| Arc::new(Mutex::new(HashMap::new())))
}

pub fn update<R>(name: &str, f: impl FnOnce(&mut SessionState) -> R) -> R {
  let mut guard = registry().lock().unwrap_or_else(|e| e.into_inner());
  f(guard.entry(name.to_string()).or_default())
}

pub fn snapshot(name: &str) -> SessionState {
  let guard = registry().lock().unwrap_or_else(|e| e.into_inner());
  guard.get(name).cloned().unwrap_or_default()
}

/// Session identity: relative path from transcripts root without `.md`, using `/` separators.
/// Falls back to file stem when the path is outside the root.
pub fn session_name(path: &Path, transcripts_dir: &str) -> String {
  let root = Path::new(transcripts_dir);
  if let Some(id) = relative_session_id(path, root) {
    return id;
  }
  if let (Ok(root_c), Ok(path_c)) = (root.canonicalize(), path.canonicalize()) {
    if let Some(id) = relative_session_id(&path_c, &root_c) {
      return id;
    }
  }
  path
    .file_stem()
    .map(|s| s.to_string_lossy().into_owned())
    .unwrap_or_else(|| path.to_string_lossy().into_owned())
}

fn relative_session_id(path: &Path, root: &Path) -> Option<String> {
  let rel = path.strip_prefix(root).ok()?;
  let s = rel.to_string_lossy().replace('\\', "/");
  let s = s.strip_suffix(".md").unwrap_or(&s);
  if s.is_empty() {
    return None;
  }
  Some(s.to_string())
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Cmd {
  Send,
  Abort,
  Stop,
  Status,
  Question,
  List,
  Create,
  Kill,
  Resume,
  LlmStatus,
}

impl Cmd {
  pub fn as_str(self) -> &'static str {
    match self {
      Cmd::Send => "send",
      Cmd::Stop => "stop",
      Cmd::Abort => "abort",
      Cmd::Status => "status",
      Cmd::Question => "question",
      Cmd::List => "list",
      Cmd::Create => "create",
      Cmd::Kill => "kill",
      Cmd::Resume => "resume",
      Cmd::LlmStatus => "llm_status",
    }
  }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Req {
  pub cmd: Cmd,
  pub session: String,
  #[serde(default)]
  pub answers: Vec<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum Phase {
  #[default]
  Idle,
  Generating,
  RunningTools,
  WaitingAnswer,
  WaitingSubagents,
}

impl Phase {
  pub fn label(self) -> &'static str {
    match self {
      Self::Idle => "idle",
      Self::Generating => "generating",
      Self::RunningTools => "running_tools",
      Self::WaitingAnswer => "waiting_answer",
      Self::WaitingSubagents => "waiting_subagents",
    }
  }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Status {
  pub session: String,
  pub phase: Phase,
  pub running: bool,
  pub armed: bool,
  pub abort: bool,
  pub parked: bool,
  /// The provider refused this session outright, so it is parked for a different reason than the
  /// retry threshold. Worth its own field: a user reading `parked=true` cannot otherwise tell a
  /// five-failure blip from a rate limit that will not clear on its own.
  pub blocked: bool,
  /// The user asked for this session to stop. Un-parking must not quietly undo that.
  pub stopped: bool,
  pub context_full: bool,
  pub pending_questions: usize,
  pub model: String,
  pub endpoint: String,
}

impl std::fmt::Display for Status {
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    write!(
      f,
      "task {} phase={} running={} armed={} abort={} parked={} blocked={} stopped={} context_full={} pending_questions={} model={} endpoint={}",
      self.session,
      self.phase.label(),
      self.running,
      self.armed,
      self.abort,
      self.parked,
      self.blocked,
      self.stopped,
      self.context_full,
      self.pending_questions,
      self.model,
      self.endpoint
    )
  }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LlmStatus {
  pub session: String,
  pub provider: String,
  pub provider_source: String,
  pub endpoint: String,
  pub model: String,
  pub model_source: String,
  pub max_context_tokens: u32,
  pub max_context_tokens_source: String,
  pub prompt_budget_tokens: u32,
  pub output_allowance_tokens: u32,
  pub context_window_note: String,
  pub token_measurement: String,
  #[serde(default, skip_serializing_if = "Option::is_none")]
  pub last_prompt_chars: Option<u64>,
  #[serde(default, skip_serializing_if = "Option::is_none")]
  pub last_prompt_tokens: Option<u32>,
  #[serde(default, skip_serializing_if = "Option::is_none")]
  pub last_prompt_ratio: Option<f64>,
}

impl std::fmt::Display for LlmStatus {
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    writeln!(f, "llm status: {}", self.session)?;
    writeln!(
      f,
      "  provider:        {} ({})",
      self.provider, self.provider_source
    )?;
    writeln!(f, "  endpoint:        {}", self.endpoint)?;
    writeln!(
      f,
      "  model:           {} ({})",
      self.model, self.model_source
    )?;
    writeln!(
      f,
      "  max context:     {} tokens ({}, effective/configured budget; provider may not expose true model window)",
      self.max_context_tokens, self.max_context_tokens_source
    )?;
    writeln!(f, "  prompt budget:   {} tokens", self.prompt_budget_tokens)?;
    writeln!(
      f,
      "  output allowance: {} tokens",
      self.output_allowance_tokens
    )?;
    writeln!(f, "  token measurement: {}", self.token_measurement)?;
    match (
      self.last_prompt_chars,
      self.last_prompt_tokens,
      self.last_prompt_ratio,
    ) {
      (Some(chars), Some(tokens), Some(ratio)) => {
        writeln!(
          f,
          "  last prompt sample: {} chars / {} tokens (~{:.2} chars/token)",
          chars, tokens, ratio
        )?;
      }
      _ => {
        writeln!(f, "  last prompt sample: none")?;
      }
    }
    write!(f, "  note: {}", self.context_window_note)
  }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Resp {
  pub ok: bool,
  #[serde(default)]
  pub error: Option<String>,
  #[serde(default)]
  pub status: Option<Status>,
  #[serde(default, skip_serializing_if = "Vec::is_empty")]
  pub sessions: Vec<Status>,
  #[serde(default, skip_serializing_if = "Option::is_none")]
  pub llm_status: Option<LlmStatus>,
}

impl Resp {
  pub fn done(status: Status) -> Self {
    Self {
      ok: true,
      error: None,
      status: Some(status),
      sessions: Vec::new(),
      llm_status: None,
    }
  }

  pub fn listed(sessions: Vec<Status>) -> Self {
    Self {
      ok: true,
      error: None,
      status: None,
      sessions,
      llm_status: None,
    }
  }

  pub fn llm(status: LlmStatus) -> Self {
    Self {
      ok: true,
      error: None,
      status: None,
      sessions: Vec::new(),
      llm_status: Some(status),
    }
  }

  pub fn failed(error: impl Into<String>) -> Self {
    Self {
      ok: false,
      error: Some(error.into()),
      status: None,
      sessions: Vec::new(),
      llm_status: None,
    }
  }
}

#[derive(Debug)]
pub enum ControlError {
  Connect(String),
  Protocol(String),
  Failed(String),
}

impl std::fmt::Display for ControlError {
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    match self {
      Self::Connect(_) => write!(
        f,
        "unable to establish tcp connection, is the daemon running?"
      ),
      Self::Protocol(m) => write!(f, "{m}"),
      Self::Failed(m) => write!(f, "{m}"),
    }
  }
}

pub async fn send_command(addr: &str, req: &Req) -> Result<Resp, ControlError> {
  let mut stream = TcpStream::connect(addr)
    .await
    .map_err(|_| ControlError::Connect(addr.to_string()))?;
  let mut line = serde_json::to_string(req).unwrap_or_default();
  line.push('\n');
  stream
    .write_all(line.as_bytes())
    .await
    .map_err(|_| ControlError::Connect(addr.to_string()))?;
  let mut reply = String::new();
  BufReader::new(stream)
    .read_line(&mut reply)
    .await
    .map_err(|_| ControlError::Connect(addr.to_string()))?;
  if reply.trim().is_empty() {
    return Err(ControlError::Protocol(
      "daemon closed the connection without replying".into(),
    ));
  }
  serde_json::from_str(&reply).map_err(|e| ControlError::Protocol(format!("bad reply: {e}")))
}

pub fn addr_from_env() -> String {
  std::env::var("SF_ADDR")
    .or_else(|_| std::env::var("SLOPFILE_ADDR"))
    .unwrap_or_else(|_| DEFAULT_ADDR.to_string())
}

pub fn resolve_path(cfg: &AppConfig, session: &str) -> Result<PathBuf, String> {
  resolve_path_in(&cfg.transcripts_dir, session)
}

/// Resolve a session id under an explicit transcripts root.
///
/// Same safety rules as `resolve_path`: normalize id, reject subagent suffixes, and enforce
/// containment within the transcripts root (lexical + symlink-aware).
pub fn resolve_path_in(transcripts_dir: &str, session: &str) -> Result<PathBuf, String> {
  resolve_path_in_mode(transcripts_dir, session, false)
}

fn resolve_path_for_create_in(transcripts_dir: &str, session: &str) -> Result<PathBuf, String> {
  resolve_path_in_mode(transcripts_dir, session, true)
}

fn resolve_path_in_mode(
  transcripts_dir: &str,
  session: &str,
  allow_missing_root: bool,
) -> Result<PathBuf, String> {
  let id = normalize(session)?;
  // Subagent transcripts are internal; direct driving by control is blocked.
  if id.split('/').any(|seg| seg.contains(flow::SUBAGENT_SUFFIX)) {
    return Err(format!("no such task `{session}`"));
  }
  let root = Path::new(transcripts_dir);
  let path = root.join(format!("{id}.md"));
  ensure_within_transcripts_root(root, &path, session, allow_missing_root)?;
  Ok(path)
}

fn lexical_normalize(path: &Path) -> PathBuf {
  use std::path::Component;
  let mut out = PathBuf::new();
  for c in path.components() {
    match c {
      Component::CurDir => {}
      Component::ParentDir => {
        out.pop();
      }
      other => out.push(other.as_os_str()),
    }
  }
  out
}

fn ensure_within_transcripts_root(
  root: &Path,
  path: &Path,
  session: &str,
  allow_missing_root: bool,
) -> Result<(), String> {
  let root_norm = lexical_normalize(root);
  let path_norm = lexical_normalize(path);
  if !path_norm.starts_with(&root_norm) {
    return Err(format!("no such task `{session}`"));
  }
  reject_symlink_components(&root_norm, &path_norm, session)?;

  let root_c = root.canonicalize().unwrap_or_else(|_| root_norm.clone());
  if let Ok(path_c) = path_norm.canonicalize() {
    if !path_c.starts_with(&root_c) {
      return Err(format!("no such task `{session}`"));
    }
  } else {
    // Candidate may not exist yet (create). The nearest existing ancestor must still resolve
    // inside the transcripts root so a symlinked parent cannot redirect creation.
    let mut ancestor = path_norm.clone();
    while !ancestor.exists() {
      if !ancestor.pop() {
        return Err(format!("no such task `{session}`"));
      }
    }
    let anc_c = ancestor
      .canonicalize()
      .map_err(|_| format!("no such task `{session}`"))?;
    if !anc_c.starts_with(&root_c) {
      // Allow creation when the transcripts root itself does not exist yet (fresh root).
      // This only applies to create-mode resolution; read/dispatch stays strict.
      // Safety: lexical containment is already proven, reject_symlink_components() checked
      // existing path components under root, and safe_create_dir_all() will create the root
      // with symlink-aware checks.
      if allow_missing_root && !root.exists() {
        match std::fs::symlink_metadata(root) {
          Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            // Missing root boundary: acceptable for creation.
          }
          Ok(meta) if meta.file_type().is_symlink() => {
            return Err(format!("no such task `{session}`"));
          }
          _ => return Err(format!("no such task `{session}`")),
        }
      } else {
        return Err(format!("no such task `{session}`"));
      }
    }
  }
  Ok(())
}

fn reject_symlink_components(
  root_norm: &Path,
  path_norm: &Path,
  session: &str,
) -> Result<(), String> {
  use std::path::Component;
  let rel = path_norm
    .strip_prefix(root_norm)
    .map_err(|_| format!("no such task `{session}`"))?;
  let mut cur = root_norm.to_path_buf();
  for comp in rel.components() {
    let seg = match comp {
      Component::Normal(s) => s,
      Component::CurDir => continue,
      _ => return Err(format!("no such task `{session}`")),
    };
    cur.push(seg);
    match std::fs::symlink_metadata(&cur) {
      Ok(meta) => {
        if meta.file_type().is_symlink() {
          return Err(format!("no such task `{session}`"));
        }
      }
      Err(e) if e.kind() == std::io::ErrorKind::NotFound => break,
      Err(_) => return Err(format!("no such task `{session}`")),
    }
  }
  Ok(())
}

pub async fn serve(addr: &str, cfg: AppConfig) -> Result<(), String> {
  let listener = TcpListener::bind(addr)
    .await
    .map_err(|e| format!("cannot listen on {addr}: {e}"))?;
  serve_listener(listener, cfg).await
}

pub async fn serve_listener(listener: TcpListener, cfg: AppConfig) -> Result<(), String> {
  match listener.local_addr() {
    Ok(a) => tracing::info!("control channel listening on {a}"),
    Err(e) => tracing::warn!("control channel address unknown: {e}"),
  }
  loop {
    let (stream, _) = match listener.accept().await {
      Ok(pair) => pair,
      Err(e) => {
        tracing::warn!("control accept failed: {e}");
        continue;
      }
    };
    let cfg = cfg.clone();
    tokio::spawn(async move {
      if let Err(e) = serve_conn(stream, &cfg).await {
        tracing::warn!("control request failed: {e}");
      }
    });
  }
}

async fn serve_conn(stream: TcpStream, cfg: &AppConfig) -> Result<(), String> {
  let reader = BufReader::new(stream);
  // Read through a bounded reader so a peer cannot force unbounded allocation by withholding a
  // newline. One extra byte distinguishes "fits" from "too large".
  let mut limited = reader.take((MAX_REQUEST_BYTES as u64) + 1);
  let mut line = Vec::new();
  let read = tokio::time::timeout(
    std::time::Duration::from_secs(CONTROL_READ_TIMEOUT_SECS),
    limited.read_until(b'\n', &mut line),
  )
  .await
  .map_err(|_| "control: timed out waiting for a request".to_string())?
  .map_err(|e| format!("read: {e}"))?;
  let mut reader = limited.into_inner();
  if read == 0 {
    return Ok(());
  }
  if line.len() > MAX_REQUEST_BYTES {
    // Oversized request: reject without reading more or allocating further.
    return Ok(());
  }
  let line = String::from_utf8_lossy(&line).into_owned();
  let resp = match serde_json::from_str::<Req>(line.trim()) {
    Ok(req) => dispatch(cfg, &req),
    Err(e) => Resp::failed(format!("bad request: {e}")),
  };
  let mut out = serde_json::to_string(&resp)
    .unwrap_or_else(|_| "{\"ok\":false,\"message\":\"reply did not serialize\"}".into());
  out.push('\n');
  let mut stream = reader.into_inner();
  stream
    .write_all(out.as_bytes())
    .await
    .map_err(|e| format!("write: {e}"))?;
  Ok(())
}

pub fn llm_status(cfg: &AppConfig, session: &str) -> Result<LlmStatus, String> {
  let name = normalize(session)?;
  let path = resolve_path(cfg, session)?;
  if !path.exists() {
    return Err(format!("no such task `{session}`"));
  }
  let parsed = transcript::load(&path)?;
  let client =
    crate::api::LlamaClient::new(cfg).for_provider(cfg, parsed.provider(), parsed.headers())?;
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
    Some(n) => (n, "session config override".to_string()),
    None => (cfg.max_context_tokens, "app config".to_string()),
  };
  let budget = crate::tokens::context_budget(&parsed.config, cfg);
  let output_allowance = crate::tokens::output_allowance(budget);
  let prompt_budget = crate::tokens::prompt_budget(budget);

  let snap = snapshot(&name);
  let sample = snap.last_prompt.as_ref().and_then(|s| {
    if s.endpoint == endpoint.base && s.model == model {
      Some(s.clone())
    } else {
      None
    }
  });
  let (token_measurement, last_prompt_chars, last_prompt_tokens, last_prompt_ratio) = match sample {
    Some(s) => (
      "measured prompt ratio from provider usage (chars/token); used for estimates".to_string(),
      Some(s.chars),
      Some(s.tokens),
      s.chars_per_token(),
    ),
    None => (
      "no measured prompt ratio for this endpoint+model yet; token count unknown until a successful request reports usage".to_string(),
      None,
      None,
      None,
    ),
  };

  Ok(LlmStatus {
    session: name,
    provider,
    provider_source: provider_source.to_string(),
    endpoint: endpoint.base,
    model,
    model_source: model_source.to_string(),
    max_context_tokens,
    max_context_tokens_source,
    prompt_budget_tokens: prompt_budget,
    output_allowance_tokens: output_allowance,
    context_window_note:
      "configured/effective context window budget (not a provider-reported model maximum)"
        .to_string(),
    token_measurement,
    last_prompt_chars,
    last_prompt_tokens,
    last_prompt_ratio,
  })
}

fn dispatch(cfg: &AppConfig, req: &Req) -> Resp {
  if req.cmd == Cmd::List {
    return match list_sessions(cfg) {
      Ok(sessions) => Resp::listed(sessions),
      Err(e) => Resp::failed(e),
    };
  }

  let name = match normalize(&req.session) {
    Ok(name) => name.to_string(),
    Err(e) => return Resp::failed(e),
  };

  if req.cmd == Cmd::Question {
    return match answer(cfg, req) {
      Ok(()) => {
        update(&name, |s| s.arm());
        Resp::done(snapshot(&name).status(&name))
      }
      Err(e) => Resp::failed(e),
    };
  }

  if req.cmd == Cmd::Create {
    return match create_session_by_name(cfg, &req.session) {
      Ok(path) => {
        let status = snapshot(&name).status(&name);
        let _ = path;
        Resp::done(status)
      }
      Err(e) => Resp::failed(e),
    };
  }

  // Arming or inspecting a file that does not exist can never be swept, so `sf send typo`
  // would report success while doing nothing.
  let path = match resolve_path(cfg, &req.session) {
    Ok(p) => p,
    Err(e) => return Resp::failed(e),
  };
  if !path.exists() {
    return Resp::failed(format!("no such task `{}`", req.session));
  }

  if req.cmd == Cmd::LlmStatus {
    return match llm_status(cfg, &req.session) {
      Ok(st) => Resp::llm(st),
      Err(e) => Resp::failed(e),
    };
  }

  match req.cmd {
    Cmd::Send => update(&name, |s| s.arm()),
    Cmd::Stop => update(&name, |s| s.disarm()),
    Cmd::Abort => update(&name, |s| s.request_abort()),
    Cmd::Kill => update(&name, |s| s.kill()),
    Cmd::Resume => update(&name, |s| s.resume()),
    Cmd::Status => {}
    Cmd::List | Cmd::Create | Cmd::Question | Cmd::LlmStatus => unreachable!(),
  }
  Resp::done(snapshot(&name).status(&name))
}

pub fn list_sessions(cfg: &AppConfig) -> Result<Vec<Status>, String> {
  let mut files = crate::scan_transcripts(&cfg.transcripts_dir)?;
  files.sort();
  let mut out = Vec::with_capacity(files.len());
  for path in files {
    let name = session_name(&path, &cfg.transcripts_dir);
    let mut st = snapshot(&name);
    // Best-effort enrich from transcript when registry has not seen it yet.
    if st.model.is_empty() || st.endpoint.is_empty() {
      if let Ok(parsed) = transcript::load(&path) {
        if st.model.is_empty() {
          st.model = parsed
            .model()
            .map(str::to_owned)
            .unwrap_or_else(|| cfg.default_session_model.clone());
        }
        if st.endpoint.is_empty() {
          if let Ok(client) =
            crate::api::LlamaClient::new(cfg).for_provider(cfg, parsed.provider(), parsed.headers())
          {
            st.endpoint = client.endpoint().base.clone();
          }
        }
      }
    }
    out.push(st.status(&name));
  }
  Ok(out)
}

pub fn create_session_by_name(cfg: &AppConfig, session: &str) -> Result<PathBuf, String> {
  create_session_by_name_in(cfg, &cfg.transcripts_dir, session)
}

/// Create a session by id under an explicit transcripts root.
///
/// This is used by the local CLI when `--transcripts` overrides config.
pub fn create_session_by_name_in(
  cfg: &AppConfig,
  transcripts_dir: &str,
  session: &str,
) -> Result<PathBuf, String> {
  let path = resolve_path_for_create_in(transcripts_dir, session)?;
  let root = Path::new(transcripts_dir);
  if let Some(dir) = path.parent() {
    safe_create_dir_all(root, dir, session)?;
  }
  create_session(&path, cfg, &[])?;
  Ok(path)
}

fn safe_create_dir_all(root: &Path, dir: &Path, session: &str) -> Result<(), String> {
  let root_norm = lexical_normalize(root);
  let dir_norm = lexical_normalize(dir);
  let rel = dir_norm
    .strip_prefix(&root_norm)
    .map_err(|_| format!("no such task `{session}`"))?;
  let mut cur = root_norm.clone();
  std::fs::create_dir_all(&cur).map_err(|e| format!("cannot create {}: {e}", cur.display()))?;
  // Root must not be a symlinked path to somewhere else.
  let root_c = root
    .canonicalize()
    .map_err(|e| format!("cannot resolve transcripts root: {e}"))?;
  for comp in rel.components() {
    use std::path::Component;
    let seg = match comp {
      Component::Normal(s) => s,
      Component::CurDir => continue,
      _ => return Err(format!("no such task `{session}`")),
    };
    cur.push(seg);
    match std::fs::symlink_metadata(&cur) {
      Ok(meta) => {
        if meta.file_type().is_symlink() {
          return Err(format!("no such task `{session}`"));
        }
        if !meta.is_dir() {
          return Err(format!("cannot create {}: not a directory", cur.display()));
        }
      }
      Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
        std::fs::create_dir(&cur).map_err(|e| format!("cannot create {}: {e}", cur.display()))?;
        // Re-check: if someone raced a symlink in, refuse.
        let meta = std::fs::symlink_metadata(&cur)
          .map_err(|e| format!("cannot inspect {}: {e}", cur.display()))?;
        if meta.file_type().is_symlink() || !meta.is_dir() {
          return Err(format!("no such task `{session}`"));
        }
      }
      Err(e) => return Err(format!("cannot inspect {}: {e}", cur.display())),
    }
    let cur_c = cur
      .canonicalize()
      .map_err(|e| format!("cannot resolve {}: {e}", cur.display()))?;
    if !cur_c.starts_with(&root_c) {
      return Err(format!("no such task `{session}`"));
    }
  }
  Ok(())
}

/// Normalize a user-supplied session id into a safe relative session id (no `.md`).
///
/// Allowed: bare names (`1`, `foo.md`) and nested relative ids (`project/bugfix/1`).
/// Rejected: empty/NUL/backslash/absolute/traversal (`..`), empty segments, hidden segments
/// (leading `.`), and overly long names. The returned id uses `/` separators.
pub fn normalize(session: &str) -> Result<String, String> {
  let raw = session.trim();
  if raw.is_empty() || raw.len() > MAX_SESSION_NAME || raw.contains('\0') || raw.contains('\\') {
    return Err(format!("no such task `{session}`"));
  }
  if Path::new(raw).is_absolute() {
    return Err(format!("no such task `{session}`"));
  }
  let mut s = raw.to_string();
  if s.ends_with(".md") {
    s.truncate(s.len() - 3);
  }
  let mut parts: Vec<String> = Vec::new();
  for seg in s.split('/') {
    if seg.is_empty() || seg == "." || seg == ".." || seg.starts_with('.') {
      return Err(format!("no such task `{session}`"));
    }
    if seg.contains('\0') {
      return Err(format!("no such task `{session}`"));
    }
    parts.push(seg.to_string());
  }
  if parts.is_empty() {
    return Err(format!("no such task `{session}`"));
  }
  Ok(parts.join("/"))
}

fn answer(cfg: &AppConfig, req: &Req) -> Result<(), String> {
  let path = resolve_path(cfg, &req.session)?;
  if !path.exists() {
    return Err(format!("no such task `{}`", req.session));
  }
  let session = transcript::load(&path)?;
  let pending = session
    .pending_question()
    .ok_or_else(|| format!("no pending questions for task `{}`", req.session))?;
  let answers = questions::resolve_positional(&pending.questions, &req.answers)?;
  let mut session = session;
  session.answer_question(answers)?;
  transcript::save(&path, &session)
}

pub fn create_session(path: &Path, cfg: &AppConfig, excluded: &[String]) -> Result<(), String> {
  if path
    .file_stem()
    .is_some_and(|s| s.to_string_lossy().contains(flow::SUBAGENT_SUFFIX))
  {
    return Err(format!(
      "{}: transcript names must not contain '{}' (reserved for subagents)",
      path.display(),
      flow::SUBAGENT_SUFFIX
    ));
  }

  match std::fs::symlink_metadata(path) {
    Ok(meta) => {
      if meta.file_type().is_symlink() {
        return Err(format!(
          "{}: refusing to write through symlink",
          path.display()
        ));
      }
      if !meta.is_file() {
        return Err(format!(
          "{} exists and is not a regular file",
          path.display()
        ));
      }
      let existing = transcript::read_file(path).unwrap_or_default();
      if !existing.trim().is_empty() {
        return Err(format!(
          "{} exists and is not empty; refusing to overwrite",
          path.display()
        ));
      }
      let session = flow::session_template(path, cfg, excluded);
      transcript::save(path, &session)
    }
    Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
      let session = flow::session_template(path, cfg, excluded);
      let content = session.render();
      use std::io::Write;
      let mut f = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .map_err(|e| format!("write {}: {e}", path.display()))?;
      f.write_all(content.as_bytes())
        .map_err(|e| format!("write {}: {e}", path.display()))?;
      Ok(())
    }
    Err(e) => Err(format!("cannot inspect {}: {e}", path.display())),
  }
}
