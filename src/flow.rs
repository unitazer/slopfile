use crate::control;
use crate::prompt;
use crate::questions::{self, Question};
use crate::session::{self, PendingQuestion, Session, ToolOutcome, Turn};
use crate::tools;
use crate::transcript;
use crate::types::{AppConfig, Confirmations, ToolCall, ToolResult};
use std::path::{Path, PathBuf};
use tracing::{info, warn};

pub const SUBAGENT_SUFFIX: &str = ".sub-";

pub const DEFAULT_TOOLS: &[&str] = &[
  "read",
  "write",
  "edit",
  "bash",
  "job",
  "grep",
  "find",
  "ls",
  "question",
  "subagent",
  "session",
  "llm_status",
];

pub fn subagent_depth(stem: &str) -> u32 {
  stem.matches(SUBAGENT_SUFFIX).count() as u32
}

pub fn is_subagent_path(path: &Path) -> bool {
  path
    .file_stem()
    .is_some_and(|s| subagent_depth(&s.to_string_lossy()) > 0)
}

pub fn session_template(path: &Path, cfg: &AppConfig, excluded: &[String]) -> Session {
  let config = session::SessionConfig {
    provider: cfg.provider.clone(),
    model: Some(cfg.default_session_model.clone()),
    tools: Some(DEFAULT_TOOLS.iter().map(|t| t.to_string()).collect()),
    tools_excluded: excluded.to_vec(),
    ..Default::default()
  };
  let system = prompt::system_prompt(cfg, &config, path);
  Session::new(config, system)
}

pub fn subagent_task_template(
  path: &Path,
  cfg: &AppConfig,
  excluded: &[String],
  task: &str,
) -> Session {
  let mut session = session_template(path, cfg, excluded);
  session.input = format!("{}\n", task.trim_end());
  session
}

pub fn spawn_subagent(parent: &Path, task: &str, cfg: &AppConfig) -> Result<PathBuf, String> {
  let dir = parent
    .parent()
    .ok_or("parent transcript has no directory")?;
  let stem = parent
    .file_stem()
    .ok_or("parent transcript has no file stem")?
    .to_string_lossy()
    .into_owned();
  let depth = subagent_depth(&stem);
  if depth >= cfg.subagent_max_depth {
    return Err(format!(
      "subagent depth limit reached (max {}, this transcript is at depth {depth})",
      cfg.subagent_max_depth
    ));
  }
  let prefix = format!("{stem}{SUBAGENT_SUFFIX}");
  let mut nn = 1u32;
  let child = loop {
    let candidate = dir.join(format!("{prefix}{nn:02}.md"));
    if !candidate.exists() {
      break candidate;
    }
    nn += 1;
  };
  let child_depth = depth + 1;
  let mut excluded = vec!["question".to_string()];
  if child_depth >= cfg.subagent_max_depth {
    excluded.push("subagent".to_string());
  }
  let session = subagent_task_template(&child, cfg, &excluded, task);
  transcript::save(&child, &session)?;
  Ok(child)
}

pub fn report_header(name: &str, ok: bool) -> String {
  format!(
    "[system] Subagent '{}' {}. Its complete final response follows.",
    name,
    if ok { "finished" } else { "failed" }
  )
}

pub fn report_body(header: &str, report: &str) -> String {
  format!("{header}\n---\n{report}\n---")
}

pub fn has_report(session: &Session, name: &str) -> bool {
  let needle = format!("[system] Subagent '{name}' ");
  session
    .turns
    .iter()
    .filter_map(|t| t.user.as_deref())
    .any(|u| u.starts_with(&needle))
}

pub fn inject_subagent_report(session: &mut Session, name: &str, report: &str, ok: bool) -> bool {
  if has_report(session, name) {
    return false;
  }
  let header = report_header(name, ok);
  session.turns.push(Turn {
    user: Some(report_body(&header, report)),
    ..Turn::default()
  });
  true
}

pub async fn execute_tool_calls(
  calls: &[ToolCall],
  session: &Session,
  cfg: &AppConfig,
  path: &Path,
) -> Result<Vec<ToolOutcome>, String> {
  let jobs = crate::tools::job_registry_for_session(path);
  execute_tool_calls_with_jobs(calls, session, cfg, path, &jobs).await
}

pub async fn execute_tool_calls_with_jobs(
  calls: &[ToolCall],
  session: &Session,
  cfg: &AppConfig,
  path: &Path,
  jobs: &crate::tools::JobRegistry,
) -> Result<Vec<ToolOutcome>, String> {
  let mut outcomes = Vec::new();
  for call in calls {
    let started = std::time::Instant::now();
    let timeout = session
      .config
      .tool_timeout_ms
      .unwrap_or(cfg.tool_timeout_ms);
    let result = if !session.config.allows_tool(&call.name) {
      ToolResult::err(format!("{}: tool is disabled in this session", call.name))
    } else if call.name == "subagent" {
      handle_subagent_call(path, call, cfg)
    } else if call.name == "session" {
      handle_session_call(path, call, cfg)
    } else if call.name == "llm_status" {
      handle_llm_status_call(path, call, cfg)
    } else {
      tools::run_with_jobs(
        &call.name,
        &call.arguments,
        PathBuf::from(&cfg.workdir),
        timeout,
        &[PathBuf::from(&cfg.skills_dir)],
        Some(path),
        jobs,
      )
      .await
    };
    let ms = started.elapsed().as_millis();
    outcomes.push(ToolOutcome {
      id: call.id.clone(),
      name: call.name.clone(),
      ok: result.ok,
      ms: ms as u64,
      output: result.output,
    });
  }
  Ok(outcomes)
}

fn handle_subagent_call(parent: &Path, call: &ToolCall, cfg: &AppConfig) -> ToolResult {
  let args: serde_json::Value = match serde_json::from_str(&call.arguments) {
    Ok(v) => v,
    Err(e) => return ToolResult::err(format!("subagent: bad arguments json: {e}")),
  };
  let name = args
    .get("name")
    .and_then(serde_json::Value::as_str)
    .unwrap_or("subagent");
  let Some(task) = args.get("task").and_then(serde_json::Value::as_str) else {
    return ToolResult::err("subagent: missing string argument \"task\"");
  };
  if task.trim().is_empty() {
    return ToolResult::err("subagent: task must not be empty");
  }
  match spawn_subagent(parent, task, cfg) {
    Ok(child) => ToolResult::ok(format!(
      "subagent '{name}' spawned at {}. It runs autonomously and cannot see this conversation; \
       do not read its transcript unless asked. Its complete final response will be appended \
       here automatically when it finishes; wait for it instead of redoing its work.",
      child.display()
    )),
    Err(e) => ToolResult::err(e),
  }
}

fn handle_session_call(_parent: &Path, call: &ToolCall, cfg: &AppConfig) -> ToolResult {
  let args: serde_json::Value = match serde_json::from_str(&call.arguments) {
    Ok(v) => v,
    Err(e) => return ToolResult::err(format!("session: bad arguments json: {e}")),
  };
  let action = args
    .get("action")
    .and_then(serde_json::Value::as_str)
    .unwrap_or("")
    .trim()
    .to_ascii_lowercase();
  let session = args
    .get("session")
    .or_else(|| args.get("name"))
    .and_then(serde_json::Value::as_str)
    .unwrap_or("")
    .trim()
    .to_string();

  match action.as_str() {
    "list" => match control::list_sessions(cfg) {
      Ok(sessions) => {
        if sessions.is_empty() {
          return ToolResult::ok("(no sessions)".to_string());
        }
        let mut out = String::new();
        for (i, st) in sessions.iter().enumerate() {
          if i > 0 {
            out.push('\n');
          }
          out.push_str(&st.to_string());
        }
        ToolResult::ok(out)
      }
      Err(e) => ToolResult::err(format!("session list: {e}")),
    },
    "create" => {
      if session.is_empty() {
        return ToolResult::err("session create: missing string argument \"session\"");
      }
      match control::create_session_by_name(cfg, &session) {
        Ok(path) => {
          let name = control::normalize(&session)
            .unwrap_or_else(|_| session.trim().trim_end_matches(".md").to_string());
          let status = control::snapshot(&name).status(&name);
          ToolResult::ok(format!("created {}\n{}", path.display(), status))
        }
        Err(e) => ToolResult::err(format!("session create: {e}")),
      }
    }
    "status" => {
      if session.is_empty() {
        return ToolResult::err("session status: missing string argument \"session\"");
      }
      let name = match control::normalize(&session) {
        Ok(n) => n,
        Err(e) => return ToolResult::err(format!("session status: {e}")),
      };
      let path = match control::resolve_path(cfg, &session) {
        Ok(p) => p,
        Err(e) => return ToolResult::err(format!("session status: {e}")),
      };
      if !path.exists() {
        return ToolResult::err(format!("session status: no such task `{session}`"));
      }
      let mut st = control::snapshot(&name);
      let parsed = crate::transcript::load(&path).ok();
      if let Some(ref parsed) = parsed {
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
      let budget = parsed
        .as_ref()
        .map(|p| crate::tokens::context_budget(&p.config, cfg))
        .unwrap_or(cfg.max_context_tokens);
      ToolResult::ok(format!(
        "{}\npath={} max_context_tokens={}",
        st.status(&name),
        path.display(),
        budget
      ))
    }
    "kill" => {
      if session.is_empty() {
        return ToolResult::err("session kill: missing string argument \"session\"");
      }
      let name = match control::normalize(&session) {
        Ok(n) => n,
        Err(e) => return ToolResult::err(format!("session kill: {e}")),
      };
      let path = match control::resolve_path(cfg, &session) {
        Ok(p) => p,
        Err(e) => return ToolResult::err(format!("session kill: {e}")),
      };
      if !path.exists() {
        return ToolResult::err(format!("session kill: no such task `{session}`"));
      }
      let status = control::update(&name, |s| {
        s.kill();
        s.status(&name)
      });
      ToolResult::ok(format!("killed {}\n{}", path.display(), status))
    }
    "resume" | "send" => {
      if session.is_empty() {
        return ToolResult::err(format!(
          "session {action}: missing string argument \"session\""
        ));
      }
      let name = match control::normalize(&session) {
        Ok(n) => n,
        Err(e) => return ToolResult::err(format!("session {action}: {e}")),
      };
      let path = match control::resolve_path(cfg, &session) {
        Ok(p) => p,
        Err(e) => return ToolResult::err(format!("session {action}: {e}")),
      };
      if !path.exists() {
        return ToolResult::err(format!("session {action}: no such task `{session}`"));
      }
      let status = control::update(&name, |s| {
        s.resume();
        s.status(&name)
      });
      ToolResult::ok(format!("resumed {}\n{}", path.display(), status))
    }
    _ => ToolResult::err(format!(
      "session: unknown action `{action}` (expected list|status|create|kill|resume|send)"
    )),
  }
}

fn handle_llm_status_call(parent: &Path, call: &ToolCall, cfg: &AppConfig) -> ToolResult {
  let args: serde_json::Value = match serde_json::from_str(&call.arguments) {
    Ok(v) => v,
    Err(e) => return ToolResult::err(format!("llm_status: bad arguments json: {e}")),
  };
  let requested = args
    .get("session")
    .and_then(serde_json::Value::as_str)
    .unwrap_or("")
    .trim();
  if requested.is_empty() {
    return match llm_status_for_path(parent, cfg) {
      Ok(st) => ToolResult::ok(st),
      Err(e) => ToolResult::err(format!("llm_status: {e}")),
    };
  }
  let session = requested.trim_end_matches(".md").to_string();
  match control::llm_status(cfg, &session) {
    Ok(st) => ToolResult::ok(st.to_string()),
    Err(e) => ToolResult::err(format!("llm_status: {e}")),
  }
}

fn llm_status_for_path(path: &Path, cfg: &AppConfig) -> Result<String, String> {
  let name = control::session_name(path, &cfg.transcripts_dir);
  // Use control::llm_status when possible (includes in-memory sample); fall back for subagents.
  if !name.split('/').any(|seg| seg.contains(SUBAGENT_SUFFIX)) {
    if let Ok(st) = control::llm_status(cfg, &name) {
      return Ok(st.to_string());
    }
  }
  let parsed = transcript::load(path)?;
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
    Some(n) => (n, "session config override"),
    None => (cfg.max_context_tokens, "app config"),
  };
  let budget = crate::tokens::context_budget(&parsed.config, cfg);
  let allowance = crate::tokens::output_allowance(budget);
  let prompt_budget = crate::tokens::prompt_budget(budget);
  let snap = control::snapshot(&name);
  let (token_measurement, sample_line) = match snap
    .last_prompt
    .as_ref()
    .filter(|s| s.endpoint == endpoint.base && s.model == model)
  {
    Some(s) => (
      "measured prompt ratio from provider usage (chars/token); used for estimates".to_string(),
      format!(
        "{} chars / {} tokens (~{:.2} chars/token)",
        s.chars,
        s.tokens,
        s.chars_per_token().unwrap_or(0.0)
      ),
    ),
    None => (
      "no measured prompt ratio for this endpoint+model yet; token count unknown until a successful request reports usage".to_string(),
      "none".to_string(),
    ),
  };
  Ok(format!(
    "llm status: {name}\n  provider:          {provider} ({provider_source})\n  endpoint:          {}\n  model:             {model} ({model_source})\n  max context:       {max_context_tokens} tokens ({max_context_tokens_source}, effective/configured budget; provider may not expose true model window)\n  prompt budget:     {prompt_budget} tokens\n  output allowance:  {allowance} tokens\n  token measurement: {token_measurement}\n  last prompt sample: {sample_line}\n  note: configured/effective context window budget (not a provider-reported model maximum)",
    endpoint.base
  ))
}

pub fn render_question(session: &mut Session, call: &ToolCall) -> Result<(), String> {
  let args: serde_json::Value =
    serde_json::from_str(&call.arguments).map_err(|e| format!("bad question args json: {e}"))?;
  let data = args
    .get("data")
    .and_then(|d| d.as_array())
    .ok_or("question tool needs a data array")?;
  let questions: Vec<Question> = data
    .iter()
    .enumerate()
    .map(|(i, item)| questions::question_from_tool_item((i + 1) as u32, item))
    .collect();
  if !session.input.trim().is_empty() {
    warn!("question call arrived with unpromoted input; replacing it with the answer block");
  }
  session.input = questions::render_block(&questions);
  // The round's ids are already the short ones the file will keep, so the waiting result and the
  // recorded question have to agree with them. Using the caller's original id leaves an orphan that
  // pairing then invents a second placeholder for.
  let current_id = session
    .last_round()
    .assistant
    .calls
    .iter()
    .find(|c| c.name == "question" && c.arguments == call.arguments)
    .map(|c| c.id.clone())
    .unwrap_or_else(|| call.id.clone());
  session.set_question(PendingQuestion {
    call: session::Call {
      id: current_id.clone(),
      name: call.name.clone(),
      arguments: call.arguments.clone(),
    },
    questions,
  });
  Ok(())
}

pub fn questions_resolvable(session: &Session, cfg: &AppConfig) -> bool {
  if cfg.confirmations == Confirmations::Yolo {
    return true;
  }
  questions::answer_text(&session.input).is_some()
}

pub fn resolve_questions(session: &mut Session, cfg: &AppConfig) -> Result<bool, String> {
  let Some(pending) = session.pending_question().cloned() else {
    return Ok(false);
  };
  let skipping = questions::is_skip(&session.input);
  let raw = questions::answer_text(&session.input);
  let answers = match (&raw, skipping) {
    (_, true) => default_answers(&pending.questions),
    (Some(text), false) => questions::parse_answers(&pending.questions, text)?,
    (None, false) if cfg.confirmations == Confirmations::Yolo => {
      default_answers(&pending.questions)
    }
    (None, false) => return Ok(false),
  };
  session.answer_question(answers)?;
  Ok(true)
}

fn default_answers(questions: &[Question]) -> Vec<(u32, String)> {
  questions
    .iter()
    .map(|q| {
      let ans = q
        .default
        .clone()
        .or_else(|| q.answers.first().cloned())
        .unwrap_or_default();
      (q.id, ans)
    })
    .collect()
}

/// The output allowance ran out because the model spent it thinking, not because the transcript
/// grew. The advice is therefore the opposite of `CONTEXT_FULL_NOTE`: leave the file alone.
pub const REASONING_EXHAUSTED_NOTE: &str = "the model used its entire output allowance on \
   thinking and wrote nothing back; nothing is wrong with this transcript, so do not prune it. \
   Lower `thinking` in the fence above, or raise `max_context_tokens` so the allowance is bigger";

pub const CONTEXT_FULL_NOTE: &str = "the model hit the token cap mid-response; this session file is your context, so edit it now to \
   drop or compress the useless old turns above, then write your next message below this note";

pub fn adopt_model_edit(current: &Session, path: &Path) -> Result<Option<Session>, String> {
  let text = transcript::read_file(path)?;
  if text == current.render() {
    return Ok(None);
  }
  let edited = session::adopt(&text)?;
  info!(
    "context file edited by the model, synced: {}",
    path.display()
  );
  Ok(Some(edited))
}

pub fn annotate_context_size(outcomes: &mut [ToolOutcome], tokens: Option<usize>, cfg: &AppConfig) {
  let Some(n) = tokens else {
    return;
  };
  // The reminder rides inside the tag the model already reads for its size, so it arrives exactly
  // when the number it refers to does. `None` keeps the tag bare, as if the feature were absent.
  let note = match cfg.compaction_reminder_threshold {
    Some(threshold) if n > threshold as usize => {
      cfg.what_to_tell_when_above_reminder_threshold.as_str()
    }
    _ => "",
  };
  for outcome in outcomes.iter_mut() {
    if !outcome.output.trim().is_empty() && !outcome.output.ends_with('\n') {
      outcome.output.push('\n');
    }
    outcome.output.push_str(&format!("[ctx:{n}{note}]"));
  }
}

pub fn note_rollback(outcomes: &mut [ToolOutcome], why: &str) {
  if let Some(last) = outcomes.last_mut() {
    if !last.output.is_empty() && !last.output.ends_with('\n') {
      last.output.push('\n');
    }
    last
      .output
      .push_str(&format!("context edit rolled back: {why}"));
    last.ok = false;
  }
}
