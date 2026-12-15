use crate::api::{ApiError, LlamaClient};
use crate::control::{self, Phase};
use crate::flow;
use crate::session::{self, Session, ToolOutcome};
use crate::stream::StreamWriter;
use crate::tokens;
use crate::transcript;
use crate::types::{AppConfig, Confirmations, PromptSample, SchedulingMode};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
use tokio::sync::{Mutex as AsyncMutex, Notify, OwnedSemaphorePermit, Semaphore};
use tracing::{info, warn};

#[derive(Debug)]
struct ApiGateState {
  /// In sequential mode, the session that should get the next API turn after a tool round.
  preferred: Option<String>,
}

pub(crate) struct ApiGate {
  sem: Arc<Semaphore>,
  mode: SchedulingMode,
  state: Mutex<ApiGateState>,
  notify: Notify,
}

impl ApiGate {
  fn new(max_concurrent_api_requests: usize, mode: SchedulingMode) -> Self {
    let permits = max_concurrent_api_requests.max(1);
    Self {
      sem: Arc::new(Semaphore::new(permits)),
      mode,
      state: Mutex::new(ApiGateState { preferred: None }),
      notify: Notify::new(),
    }
  }

  fn note_continuation(&self, session: &str) {
    if self.mode != SchedulingMode::Sequential {
      return;
    }
    let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
    // Do not steal affinity from another session that is already mid-continuation.
    // Sequential mode keeps the current hot session going; first continuation wins.
    if st.preferred.is_none() {
      st.preferred = Some(session.to_string());
    }
    drop(st);
    self.notify.notify_waiters();
  }

  fn clear_preferred(&self, session: &str) {
    let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
    if st.preferred.as_deref() == Some(session) {
      st.preferred = None;
      drop(st);
      self.notify.notify_waiters();
    }
  }

  async fn acquire(&self, session: &str) -> OwnedSemaphorePermit {
    loop {
      // Sequential affinity: if another session is marked as continuation-preferred,
      // let it take the next API turn first.
      if self.mode == SchedulingMode::Sequential {
        let notified = self.notify.notified();
        tokio::pin!(notified);
        notified.as_mut().enable();
        let dominated = {
          let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
          matches!(st.preferred.as_deref(), Some(p) if p != session)
        };
        if dominated {
          notified.await;
          continue;
        }
        // not dominated; drop notified without awaiting
      }

      let permit = self
        .sem
        .clone()
        .acquire_owned()
        .await
        .expect("api semaphore closed");

      // Re-check affinity after waiting on the semaphore so we don't overtake a
      // just-marked preferred continuation.
      if self.mode == SchedulingMode::Sequential {
        let (dominated, consumed) = {
          let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
          match st.preferred.as_deref() {
            Some(p) if p != session => (true, false),
            Some(p) if p == session => {
              st.preferred = None;
              (false, true)
            }
            _ => (false, false),
          }
        };
        if consumed {
          self.notify.notify_waiters();
        }
        if dominated {
          drop(permit);
          let notified = self.notify.notified();
          tokio::pin!(notified);
          notified.as_mut().enable();
          let still_dominated = {
            let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            matches!(st.preferred.as_deref(), Some(p) if p != session)
          };
          if still_dominated {
            notified.await;
          }
          continue;
        }
      }
      return permit;
    }
  }
}

fn api_gate(cfg: &AppConfig) -> &'static ApiGate {
  static GATE: OnceLock<ApiGate> = OnceLock::new();
  GATE.get_or_init(|| ApiGate::new(cfg.max_concurrent_api_requests, cfg.session_scheduling))
}

pub(crate) fn api_gate_for_test(max: usize, mode: SchedulingMode) -> ApiGate {
  ApiGate::new(max, mode)
}

struct ClearPreferredOnDrop<'a>(&'a ApiGate, &'a str);
impl Drop for ClearPreferredOnDrop<'_> {
  fn drop(&mut self) {
    self.0.clear_preferred(self.1);
  }
}

fn delivery_lock() -> &'static AsyncMutex<()> {
  static LOCK: OnceLock<AsyncMutex<()>> = OnceLock::new();
  LOCK.get_or_init(|| AsyncMutex::new(()))
}

/// Write why a request did not happen into the transcript itself.
///
/// The failure used to exist only in the daemon log, which left the file looking exactly like a
/// session that simply finished -- same trailing empty input region, same silence -- so the only
/// way to find out was `docker logs` after the fact. A provider refusal is the one failure a user
/// is most likely to hit and least likely to have any other way of diagnosing.
pub(crate) fn record_provider_failure(
  path: &Path,
  mut s: Session,
  e: &ApiError,
) -> Result<(), String> {
  // This runs on a transcript that may be mid-stream, with `text` still open so a later run can
  // resume mid-sentence. Notes render inside the open region, and the parser then reads the note
  // *and the whole input region* as part of the model's partial answer -- after which the file
  // no longer parses at all and every later run dies on load. Close the dangling section first;
  // the turn stays open, so the partial answer is still there and still resumable.
  s.close_section();
  // The session we were handed is the snapshot taken before the request went out, but the human
  // has had the whole generation to edit the file -- pruning turns, fixing a typo, typing the
  // next message. Saving the snapshot wholesale silently reverts all of it, which is worst for the
  // overflow case: the note tells them to shrink this transcript, they do it mid-request, and it
  // comes straight back.
  //
  // So the file wins, and only the one thing it cannot know about is put back: whatever the model
  // streamed into the turn that is still in flight.
  match transcript::load(path) {
    Ok(on_disk) => {
      let in_flight = s
        .turns
        .last()
        .and_then(|t| t.rounds.last())
        .map(|r| r.assistant.clone());
      s = on_disk;
      if let Some(partial) = in_flight
        && let Some(round) = s.turns.last_mut().and_then(|t| t.rounds.last_mut())
      {
        // Only graft onto the round this fragment actually belongs to. Matching by position is not
        // enough: if the user prunes the dangling assistant region mid-generation, the last round
        // on disk is some earlier one, and writing a fragment of the aborted reply over its text
        // would leave the transcript claiming the model said something it never said.
        //
        // Two things identify the real target. An unanswered round has no calls and no results --
        // though a plain prose answer satisfies that too, so it is not enough on its own. The text
        // is the real tell: the in-flight round on disk holds what has flushed so far, which is a
        // prefix of what we hold. A completed round's text is something else entirely.
        let unanswered = round.assistant.calls.is_empty() && round.results.is_empty();
        let same_round = match (round.assistant.text.as_deref(), partial.text.as_deref()) {
          (Some(on_disk), Some(streamed)) => on_disk.is_empty() || streamed.starts_with(on_disk),
          _ => true,
        };
        if unanswered && same_round {
          if partial.reasoning.is_some() {
            round.assistant.reasoning = partial.reasoning;
          }
          if partial.text.is_some() {
            round.assistant.text = partial.text;
          }
        }
      }
    }
    // Falling back to the pre-request snapshot here would quietly undo every edit the human made
    // while the request was running -- the one thing this function exists to prevent -- so it is
    // worth saying out loud rather than losing their words without a word.
    Err(e) => tracing::warn!(
      "{path:?}: could not re-read the transcript to preserve your edits ({e});      writing the in-flight state over it"
    ),
  }
  // Only a refusal is the provider saying no. A timeout or a dropped connection is a different
  // thing entirely, and promising "it will come back on the next send" there is advice that can be
  // wrong -- a stream that died mid-generation may have lost the turn it was writing. A 408, a
  // 425, or anything with `Retry-After` is a refusal that expires, not a dropped connection;
  // describing it as the latter sends the user looking at their network instead of at the rate
  // limit that just hit them.
  let is_refusal = matches!(e, ApiError::NonOkStatus(..));
  let note = if e.is_context_overflow() {
    // The single most likely first-turn failure on a hosted endpoint, and the one case where
    // "re-sending is safe" is exactly wrong: the request is too big, so it fails identically until
    // the transcript shrinks.
    format!(
      "[harness] {e}\n   The provider rejected this because the request was too large for the \
       model's context window, not because of anything in it. Re-sending will fail the same way \
       until the transcript shrinks: delete or compress older turns in this file, or raise \
       `max_context_tokens` if the model really does have a bigger window."
    )
  } else if e.is_terminal() {
    format!(
      "[harness] {e}\n   The provider refused the request, so this turn was never answered. \
       Nothing in the transcript was lost and re-sending is safe."
    )
  } else {
    if is_refusal {
      format!(
        "[harness] {e}\n   The provider turned this one down but said it is temporary, so it will \
         clear on its own. Re-sending later is safe; check whether the turn above was left \
         half-written."
      )
    } else {
      format!(
        "[harness] {e}\n   The connection failed rather than being refused, so this is likely \
         transient. Re-sending is safe, but check whether the turn above was left half-written."
      )
    }
  };
  // A send against the same dead endpoint fails the same way, and a note per attempt would bury the
  // transcript it is trying to explain. Replace the previous one instead of stacking.
  if let Some(note_slot) = s.last_note_mut()
    && note_slot.by == session::NoteBy::Harness
    && (note_slot.text.contains("this turn was never answered")
      || note_slot.text.contains("left half-written")
      || note_slot.text.contains("too large for the"))
  {
    note_slot.text = note;
  } else {
    s.add_note(session::NoteBy::Harness, &note);
  }
  transcript::save(path, &s)
}

/// The text a burst writes when it hits a ceiling. Kept as one function so the test asserts on
/// what is actually emitted rather than on a copy that can drift.
pub(crate) fn burst_ceiling_note(burst_cap: u32) -> String {
  format!(
    "[harness] this burst hit its turn ceiling ({burst_cap}). There is no ceiling by default — \
     set `burst_max_turns = 0` in the fence above (or in `shared/slopfile.toml`) to make that \
     explicit and unlimited; without a fence value, the app-wide setting applies. The work is all \
     above and continues from there."
  )
}

/// The answer the model actually showed, with inline think tags removed -- the same split the
/// transcript writer makes, so "did it say anything visible?" is asked about the same text the user
/// would see.
pub(crate) fn visible_text(content: &str) -> String {
  // Alternates on both tags, like the transcript writer does. A single `<think>` pass loses a
  // second think block, and a truncated reply is exactly the shape with more than one -- which
  // would report visible output that was only thinking and misdiagnose the turn as context-full.
  let mut out = String::new();
  let mut rest = content;
  let mut in_think = false;
  while let Some(i) = rest
    .find("<think>")
    .into_iter()
    .chain(rest.find("</think>"))
    .min()
  {
    if !in_think {
      out.push_str(&rest[..i]);
    }
    if rest[i..].starts_with("<think>") {
      rest = &rest[i + "<think>".len()..];
      in_think = true;
    } else {
      rest = &rest[i + "</think>".len()..];
      in_think = false;
    }
  }
  if !in_think {
    out.push_str(rest);
  }
  out
}

/// A turn that never left the building -- a misspelled provider, unusable headers -- rather than
/// one the provider turned down. Same job as `record_provider_failure`: the reason belongs in the
/// file, because the file otherwise just stops for no visible reason.
pub(crate) fn record_config_failure(path: &Path, e: &str) -> Result<(), String> {
  let mut s = transcript::load(path)?;
  s.close_section();
  let note = format!(
    "[harness] {e}\n   Nothing was sent. If the provider is named in this file's fence, fix it \
     there; otherwise it is the app-wide `provider` in `shared/slopfile.toml`, or a \
     `SLOPFILE_*` environment variable. Re-sending alone will fail the same way."
  );
  if let Some(note_slot) = s.last_note_mut()
    && note_slot.by == session::NoteBy::Harness
    && note_slot.text.contains("Nothing was sent")
  {
    note_slot.text = note;
  } else {
    s.add_note(session::NoteBy::Harness, &note);
  }
  transcript::save(path, &s)
}

/// The transcript is over the prompt budget, so the request never left the building. Unlike a
/// provider failure this happens before `StreamWriter` exists, which means the daemon would
/// otherwise park the session with the reason only in its log. The file has to carry the reason
/// and the way out: the model cannot edit a context it never gets to see, and the user cannot
/// guess why every sweep is failing.
pub(crate) fn record_budget_failure(path: &Path, e: &str) -> Result<(), String> {
  let mut s = transcript::load(path)?;
  s.close_section();
  let note = format!(
    "[harness] {e}\n   Nothing was sent: the transcript is larger than the prompt budget, so \
     re-sending will fail the same way until it shrinks. Compact it with the `session-edit` skill \
     (drop or compress old turns), or raise `max_context_tokens` if the model really has a bigger \
     window. The daemon does not trim it for you."
  );
  if let Some(note_slot) = s.last_note_mut()
    && note_slot.by == session::NoteBy::Harness
    && note_slot.text.contains("larger than the prompt budget")
  {
    note_slot.text = note;
  } else {
    s.add_note(session::NoteBy::Harness, &note);
  }
  transcript::save(path, &s)
}

/// One `sf send` opens a burst that runs until the model stops calling tools.
///
/// There is deliberately no turn limit. There used to be one at 20, and it was a band-aid: a bug
/// in `bash` made a correctly-backgrounded job inherit the pipe, so the call hung to timeout and
/// then killed the job it had just launched, and the model responded the only way it could -- by
/// polling in 28-second sleeps. Every poll was a turn, so a 23-call session spent its whole budget
/// watching a job that had already finished. The bug is long fixed; the scar was not, and by
/// then a turn was worth ~5s on a hosted model, so the cap was stopping legitimate work.
///
/// `AppConfig::burst_max_turns` is still there for anyone who wants a ceiling -- it defaults to
/// 0, meaning none -- and `sf abort` / `sf stop` remain the real control.
pub async fn drive_file(path: &Path, cfg: &AppConfig, client: &LlamaClient) -> Result<(), String> {
  let name = control::session_name(path, &cfg.transcripts_dir);
  let is_sub = flow::is_subagent_path(path);
  let mut turns = 0;
  let token_at_entry = control::update(&name, |s| s.arm_token());
  let gate = api_gate(cfg);
  let _affinity = ClearPreferredOnDrop(gate, &name);
  let jobs = crate::tools::job_registry_for_session(path);
  loop {
    turns += 1;

    let mut session = transcript::load(path)?;
    if transcript::read_file(path)?.trim().is_empty() {
      transcript::save(path, &flow::session_template(path, cfg, &[]))?;
      info!("{path:?}: initialized empty session");
      return Ok(());
    }
    // Opt-in ceiling, off unless asked for. Checked here rather than at the top of the loop so a
    // session can set its own -- the fence is the per-session dial for everything else.
    let burst_cap = session
      .config
      .burst_max_turns
      .unwrap_or(cfg.burst_max_turns);
    if burst_cap > 0 && turns as u32 > burst_cap {
      // Say so in the file. Going quiet looks identical to "the model decided it was done", so
      // the user is left sending `sf send` to find out whether anything is actually wrong.
      session.add_note(session::NoteBy::Harness, burst_ceiling_note(burst_cap));
      let _ = transcript::save(path, &session);
      warn!("{path:?}: giving up after {turns} turns (noted in the transcript)");
      if is_sub {
        deliver_subagent_result(path, SubagentReport::TurnCap, &cfg.transcripts_dir).await?;
      }
      control::update(&name, |s| {
        s.running = false;
        s.settle(token_at_entry);
      });
      return Ok(());
    }
    // While a question is pending the input region belongs to the answer UI, not to a new turn.
    if session.has_input() && session.pending_question().is_none() {
      session.promote_input();
      transcript::save(path, &session)?;
    }

    let pending_subagents = unfinished_subagents(path, &session, &cfg.transcripts_dir)?;
    if !pending_subagents.is_empty() {
      info!(
        "{path:?}: waiting on {} subagent(s)",
        pending_subagents.len()
      );
      control::update(&name, |s| s.phase = Phase::WaitingSubagents);
      return Ok(());
    }

    let armed = control::update(&name, |s| {
      s.running = false;
      s.phase = Phase::Idle;
      if s.model.is_empty() {
        s.model = session
          .model()
          .map(str::to_string)
          .unwrap_or_else(|| cfg.default_session_model.clone());
      }
      s.pending_questions = session.pending_question().map_or(0, |q| q.questions.len());
      s.armed
      // A subagent is autonomous: nobody is watching it and nobody will ever run `sf send` on it,
      // so waiting for an armed flag would wedge it after one round and hang the parent that is
      // blocked on its report. This is about liveness, not about answering questions for it.
    }) || is_sub
      || cfg.confirmations == Confirmations::Yolo;

    match next_action(&session, cfg, armed) {
      Action::Idle => {
        control::update(&name, |s| {
          s.phase = Phase::Idle;
          s.clear_abort();
          s.settle(token_at_entry);
        });
        if is_sub {
          deliver_subagent_result(path, SubagentReport::FromTranscript, &cfg.transcripts_dir)
            .await?;
        }
        return Ok(());
      }
      Action::ResolveQuestions => {
        if flow::resolve_questions(&mut session, cfg)? {
          transcript::save(path, &session)?;
          continue;
        }
        control::update(&name, |s| s.phase = Phase::WaitingAnswer);
        return Ok(());
      }
      Action::WaitForAnswer => {
        control::update(&name, |s| s.phase = Phase::WaitingAnswer);
        return Ok(());
      }
      Action::Generate => {}
    }

    match run_generation_turn(path, session, cfg, client, &name, &jobs).await? {
      TurnOutcome::Done => {
        control::update(&name, |s| s.settle(token_at_entry));
        return Ok(());
      }
      TurnOutcome::AwaitsNextTurn => {
        // F7: an abort that lands while the tools are running still ends the burst.
        if control::snapshot(&name).abort {
          control::update(&name, |s| {
            s.phase = Phase::Idle;
            s.clear_abort();
            s.settle(token_at_entry);
          });
          return Ok(());
        }
        // Sequential mode: keep this session hot for the next API turn after tool execution.
        gate.note_continuation(&name);
        continue;
      }
    }
  }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Action {
  ResolveQuestions,
  Generate,
  WaitForAnswer,
  Idle,
}

pub(crate) fn next_action(session: &Session, cfg: &AppConfig, armed: bool) -> Action {
  if session.pending_question().is_some() {
    return match (armed, flow::questions_resolvable(session, cfg)) {
      (true, true) => Action::ResolveQuestions,
      (true, false) => Action::WaitForAnswer,
      (false, _) => Action::Idle,
    };
  }
  if !armed {
    return Action::Idle;
  }
  if session.needs_generation() {
    return Action::Generate;
  }
  Action::Idle
}

enum TurnOutcome {
  Done,
  AwaitsNextTurn,
}

async fn run_generation_turn(
  path: &Path,
  session: Session,
  cfg: &AppConfig,
  client: &LlamaClient,
  name: &str,
  jobs: &crate::tools::JobRegistry,
) -> Result<TurnOutcome, String> {
  let mut work = session.clone();
  if work.turn_in_progress() {
    let (reasoning, text) = work.rewind_open_round();
    if let Some(r) = reasoning.as_deref() {
      work.push_reasoning(r);
    }
    if let Some(t) = text.as_deref() {
      work.push_text(t);
    }
  } else {
    work.begin_round();
  }
  let resuming = session.turn_in_progress();
  if resuming {
    transcript::save(path, &work)?;
    info!("{path:?}: resuming a turn left open by an earlier run");
  }

  let model = work
    .model()
    .map(str::to_string)
    .unwrap_or_else(|| cfg.default_session_model.clone());

  let thinking = work.thinking();

  // Re-resolved every turn, not once at startup: the fence is the user's dial and they can turn it
  // between turns. `Err` here is a typo'd provider name, and it must stop the turn rather than
  // quietly falling back to some other endpoint's model.
  //
  // It also gets written into the transcript. A misspelled provider leaves the file ending in an
  // empty input region, which is exactly the silence the failure note exists to end -- and this
  // one is entirely the user's typo, so it is the case they are most likely to hit and least
  // likely to guess at.
  let client = match client.for_provider(cfg, work.provider(), work.headers()) {
    Ok(c) => c,
    Err(e) => {
      record_config_failure(path, &e)?;
      return Err(e);
    }
  };
  let client = &client;
  let endpoint = client.endpoint().base.clone();

  // Build the request first, then measure it. The context paragraph is part of the file, so it is
  // already in `messages` and does not need to be attached here.
  let messages = work.request_messages();
  let tool_defs = crate::tools::advertised(&work.config);
  let tools_chars = serde_json::to_string(&tool_defs).map_or(0, |s| s.len() as u64);
  let anchor = control::update(name, |s| s.last_prompt.clone());
  let plan = match tokens::build_request_messages(
    &work,
    &messages,
    cfg,
    &client.endpoint().base,
    &model,
    &tokens::Counting {
      anchor,
      tools_chars,
    },
  ) {
    Ok(plan) => plan,
    Err(e) => {
      // This returns before `StreamWriter` exists, so the provider-failure path cannot record it.
      // Without a note the session just parks after repeated sweeps, and the model never sees the
      // one instruction it would need to fix the file itself.
      record_budget_failure(path, &e)?;
      control::update(name, |s| s.context_full = true);
      return Err(e);
    }
  };
  // The size of the context this request was built from -- i.e. before the calls it makes. That is
  // the reading the model can act on, and it is the only one that exists: `usage` for this request
  // has not come back yet. `None` on the first turn against a new endpoint, where there is nothing
  // measured to report, and then the results carry no tag at all.
  let tell_ctx = cfg.tell_context_size(&work.config);
  let ctx_tokens = plan.token_count;

  let max_tokens = tokens::output_allowance(tokens::context_budget(&work.config, cfg));

  let mut active = StreamWriter::new(path, work, cfg.dont_kill_my_ssd);
  info!(
    "→ {path:?}: generating (provider={}, model={model}, thinking={thinking}, messages={}, tokens={})",
    endpoint,
    messages.len(),
    plan.token_count.map_or("?".to_string(), |n| n.to_string()),
  );
  // The lock serializes the model, not the tools: holding it across a 30s bash would stall every
  // other session behind it.
  let result = {
    let _api = api_gate(cfg).acquire(name).await;
    control::update(name, |s| {
      s.running = true;
      s.phase = Phase::Generating;
      s.model = model.clone();
      s.endpoint = endpoint.clone();
      s.clear_abort();
    });
    client
      .chat_stream(
        &model,
        &messages,
        (!tool_defs.is_empty()).then_some(tool_defs.as_slice()),
        max_tokens,
        thinking,
        |ev| active.handle(&ev),
        || !control::update(name, |s| s.take_abort()),
      )
      .await
  };
  let result = match result {
    Ok(result) => result,
    Err(e) => {
      control::update(name, |s| {
        s.running = false;
        s.phase = Phase::Idle;
      });
      // Leave it in the file. A provider that refuses the request and a model that has finished
      // look identical from the outside -- both leave the transcript ending in an empty input
      // region -- so without this the only place the reason existed was a log nobody reads.
      record_provider_failure(path, active.into_session(), &e)?;
      if e.is_terminal() {
        // Retrying a refusal just spends more of whatever the provider is limiting. A daily quota
        // does not come back in five seconds, and a turn that still owes a reply means every
        // sweep would otherwise try again -- forty requests in three seconds, measured.
        control::update(name, |s| s.blocked = true);
        warn!("{path:?}: {e}; parked until you send again");
        if flow::is_subagent_path(path) {
          deliver_subagent_result(
            path,
            SubagentReport::ProviderRefusal(e.to_string()),
            &cfg.transcripts_dir,
          )
          .await?;
        }
        return Ok(TurnOutcome::Done);
      }
      return Err(format!("chat_stream: {e}"));
    }
  };

  // Pair what we sent with what the provider counted, so the next turn has a measured density
  // instead of an assumed one. Recorded from the list that actually went out.
  if let Some(usage) = &result.usage
    && usage.prompt_tokens > 0
  {
    let sample = PromptSample {
      chars: plan.payload_chars,
      tokens: usage.prompt_tokens,
      endpoint: client.endpoint().base.clone(),
      model: model.clone(),
    };
    control::update(name, |s| s.last_prompt = Some(sample));
  }

  active.finish_section();
  let mut streamed = active.into_session();
  control::update(name, |s| {
    s.running = false;
    s.phase = Phase::RunningTools;
  });

  if result.aborted {
    streamed.close_turn();
    transcript::save(path, &streamed)?;
    control::update(name, |s| s.phase = Phase::Idle);
    info!("✗ {path:?}: aborted");
    return Ok(TurnOutcome::Done);
  }

  if result.finish_reason.as_deref() == Some("length") {
    // `length` means the output allowance ran out, which is not the same as the context window
    // filling up. When reasoning tokens are billed out of that same allowance, a turn can stop
    // with nothing visible written at all -- and telling the model to prune its transcript would
    // be advice that cannot possibly help. `context_full` stays false here for the same reason:
    // the output allowance ran out, not the context window.
    let by_reasoning = result
      .usage
      .as_ref()
      // The visible text, not `result.content`: that is the raw stream including any inline
      // `<think>...</think>` markup, which the writer splits out into the reasoning region. Ask it
      // about text that was really only thinking and the turn gets blamed on context that was
      // never full.
      .is_some_and(|u| u.truncated_by_reasoning(&visible_text(&result.content)))
      // Tool-call arguments never reach `result.content` -- they are accumulated separately. A turn
      // that thought for 25k tokens and then ran out mid-tool-call would otherwise look identical
      // to one that said nothing at all, and be told the transcript is fine when the allowance was
      // the problem.
      && result.tool_calls.is_empty();
    if by_reasoning {
      streamed.add_note(session::NoteBy::Harness, flow::REASONING_EXHAUSTED_NOTE);
      streamed.close_turn();
      transcript::save(path, &streamed)?;
      control::update(name, |s| s.phase = Phase::Idle);
      warn!(
        "⚠ {path:?}: thinking consumed the whole output allowance (finish_reason=length); the \
         transcript was not the problem"
      );
      return Ok(TurnOutcome::Done);
    }
    streamed.add_note(session::NoteBy::Harness, flow::CONTEXT_FULL_NOTE);
    streamed.close_turn();
    transcript::save(path, &streamed)?;
    control::update(name, |s| {
      s.phase = Phase::Idle;
      s.context_full = true;
    });
    warn!("⚠ {path:?}: context exhausted mid-turn (finish_reason=length)");
    return Ok(TurnOutcome::Done);
  }

  if result.finish_reason.is_none() {
    transcript::save(path, &streamed)?;
    control::update(name, |s| {
      s.running = false;
      s.phase = Phase::Idle;
    });
    warn!("⚠ {path:?}: turn interrupted mid-stream (no finish_reason); left open for resume");
    return Ok(TurnOutcome::Done);
  }

  if !result.tool_calls.is_empty() {
    let calls: Vec<session::Call> = result
      .tool_calls
      .iter()
      .map(|c| session::Call {
        id: c.id.clone(),
        name: c.name.clone(),
        arguments: c.arguments.clone(),
      })
      .collect();
    if let Some(at) = result.tool_calls.iter().position(|c| c.name == "question") {
      let question = &result.tool_calls[at];
      // `question` is not advertised to subagents, so reaching here means the model invented it.
      // Recording a default answer would put a decision in the report that nobody ever made.
      if flow::is_subagent_path(path) {
        let mut outcomes =
          run_calls_with_jobs(&streamed, &result.tool_calls[..at], cfg, path, jobs).await?;
        outcomes.push(ToolOutcome {
          id: question.id.clone(),
          name: "question".to_string(),
          ok: false,
          ms: 0,
          output: "refused: you cannot ask the user a question. This is a subagent and nobody is \
                   watching it, so there is no one to answer. State the assumption in your final \
                   report instead, or pick a concrete option and say which one and why."
            .to_string(),
        });
        if tell_ctx {
          flow::annotate_context_size(&mut outcomes, ctx_tokens, cfg);
        }
        streamed = settle_tool_round(streamed, calls, &mut outcomes, path);
        transcript::save(path, &streamed)?;
        return Ok(TurnOutcome::Done);
      }
      // Calls that shared the message with the question still run; the question itself is recorded
      // as a result that says it is waiting, and any call left over gets an honest placeholder.
      let before = &result.tool_calls[..at];
      let mut outcomes = run_calls_with_jobs(&streamed, before, cfg, path, jobs).await?;
      if tell_ctx {
        flow::annotate_context_size(&mut outcomes, ctx_tokens, cfg);
      }
      streamed = settle_tool_round(streamed, calls, &mut outcomes, path);
      flow::render_question(&mut streamed, question)?;
      transcript::save(path, &streamed)?;
      return Ok(TurnOutcome::AwaitsNextTurn);
    }
    let mut outcomes = run_calls_with_jobs(&streamed, &result.tool_calls, cfg, path, jobs).await?;
    if tell_ctx {
      flow::annotate_context_size(&mut outcomes, ctx_tokens, cfg);
    }
    streamed = settle_tool_round(streamed, calls, &mut outcomes, path);
    transcript::save(path, &streamed)?;
    info!("→ {path:?}: {} tool call(s) executed", outcomes.len());
    return Ok(TurnOutcome::AwaitsNextTurn);
  }

  streamed.close_turn();
  transcript::save(path, &streamed)?;
  control::update(name, |s| s.phase = Phase::Idle);
  info!("✓ {path:?}: turn complete");
  Ok(TurnOutcome::Done)
}

pub(crate) async fn run_calls(
  session: &Session,
  calls: &[crate::types::ToolCall],
  cfg: &AppConfig,
  path: &Path,
) -> Result<Vec<session::ToolOutcome>, String> {
  let jobs = crate::tools::job_registry_for_session(path);
  run_calls_with_jobs(session, calls, cfg, path, &jobs).await
}

pub(crate) async fn run_calls_with_jobs(
  session: &Session,
  calls: &[crate::types::ToolCall],
  cfg: &AppConfig,
  path: &Path,
  jobs: &crate::tools::JobRegistry,
) -> Result<Vec<session::ToolOutcome>, String> {
  if calls.is_empty() {
    return Ok(Vec::new());
  }
  flow::execute_tool_calls_with_jobs(calls, session, cfg, path, jobs).await
}

pub(crate) fn settle_tool_round(
  mut streamed: Session,
  calls: Vec<crate::session::Call>,
  outcomes: &mut [ToolOutcome],
  path: &Path,
) -> Session {
  match flow::adopt_model_edit(&streamed, path) {
    Ok(Some(mut edited)) => {
      if edited.turns.last().and_then(|t| t.rounds.last()).is_none() {
        edited.begin_round();
      }
      edited.finish_round(calls, outcomes.to_owned());
      edited
    }
    Ok(None) => {
      streamed.finish_round(calls, outcomes.to_owned());
      streamed
    }
    Err(why) => {
      warn!("⚠ {}: context edit rolled back: {why}", path.display());
      flow::note_rollback(outcomes, &why);
      streamed.finish_round(calls, outcomes.to_owned());
      streamed
    }
  }
}

fn final_assistant_text(session: &Session) -> Option<String> {
  session
    .turns
    .iter()
    .rev()
    .flat_map(|t| t.rounds.iter().rev())
    .find_map(|r| {
      r.assistant
        .text
        .as_deref()
        .map(str::trim)
        .filter(|t| !t.is_empty())
        .map(str::to_string)
    })
}

fn subagent_parent_path(child: &Path) -> Result<PathBuf, String> {
  let dir = child
    .parent()
    .ok_or("subagent transcript has no directory")?;
  let stem = child
    .file_stem()
    .ok_or("subagent transcript has no file stem")?
    .to_string_lossy()
    .into_owned();
  let ix = stem
    .rfind(flow::SUBAGENT_SUFFIX)
    .ok_or("not a subagent transcript")?;
  Ok(dir.join(format!("{}.md", &stem[..ix])))
}

pub fn child_paths(parent: &Path) -> Result<Vec<PathBuf>, String> {
  let dir = parent
    .parent()
    .ok_or("parent transcript has no directory")?;
  let stem = parent
    .file_stem()
    .ok_or("parent transcript has no file stem")?
    .to_string_lossy()
    .into_owned();
  let prefix = format!("{stem}{}", flow::SUBAGENT_SUFFIX);
  let mut out = Vec::new();
  for entry in std::fs::read_dir(dir).map_err(|e| format!("{}: {e}", dir.display()))? {
    let p = match entry {
      Ok(e) => e.path(),
      Err(_) => continue,
    };
    let Some(name) = p.file_name().and_then(|n| n.to_str()) else {
      continue;
    };
    if !name.starts_with(&prefix) || !name.ends_with(".md") {
      continue;
    }
    let suffix = name
      .trim_end_matches(".md")
      .strip_prefix(&prefix)
      .expect("name starts with prefix");
    if suffix.len() != 2 || !suffix.bytes().all(|b| b.is_ascii_digit()) {
      continue;
    }
    out.push(p);
  }
  out.sort();
  Ok(out)
}

pub(crate) fn unfinished_subagents(
  parent: &Path,
  parent_session: &Session,
  transcripts_dir: &str,
) -> Result<Vec<PathBuf>, String> {
  Ok(
    child_paths(parent)?
      .into_iter()
      .filter(|child| {
        let stem = child.file_stem().unwrap_or_default().to_string_lossy();
        let short = stem
          .rsplit(flow::SUBAGENT_SUFFIX)
          .next()
          .unwrap_or_default()
          .to_string();
        // Either proof counts: the report is in the parent, or we already delivered it. Trusting
        // only the file would wedge the parent forever if the model prunes the report turn, which
        // the context prompt explicitly invites it to do.
        !(flow::has_report(parent_session, &short)
          || control::snapshot(&control::session_name(child, transcripts_dir)).delivered)
      })
      .collect(),
  )
}

pub(crate) enum SubagentReport {
  FromTranscript,
  TurnCap,
  /// The provider refused this subagent's turn. Without a report the parent waits on a child that
  /// will never report, so it parks in WaitingSubagents until someone intervenes by hand.
  ProviderRefusal(String),
}

pub(crate) async fn deliver_subagent_result(
  path: &Path,
  outcome: SubagentReport,
  transcripts_dir: &str,
) -> Result<(), String> {
  let name = control::session_name(path, transcripts_dir);
  if control::snapshot(&name).delivered {
    return Ok(());
  }
  // The parent is read-modify-written, so two children finishing at the same moment would lose one
  // of the reports. Delivery is rare, so one lock for all of it is enough.
  let _delivery = delivery_lock().lock().await;
  if control::snapshot(&name).delivered {
    return Ok(());
  }
  let parent_path = subagent_parent_path(path)?;
  let mut parent = transcript::load(&parent_path)?;
  let session = transcript::load(path).unwrap_or_default();
  let short = path
    .file_stem()
    .map(|s| s.to_string_lossy().into_owned())
    .unwrap_or_else(|| "subagent".to_string());
  let short = short
    .rsplit(flow::SUBAGENT_SUFFIX)
    .next()
    .unwrap_or_default()
    .to_string();
  let (report, ok) = match outcome {
    SubagentReport::FromTranscript => (
      final_assistant_text(&session)
        .unwrap_or_else(|| "(subagent produced no text output)".to_string()),
      true,
    ),
    SubagentReport::TurnCap => {
      let body = final_assistant_text(&session)
        .unwrap_or_else(|| "(subagent produced no text output)".to_string());
      (
        format!(
          "(the subagent hit a per-burst turn ceiling and was cut off mid-work; the report below may be incomplete)\n\n{body}"
        ),
        true,
      )
    }
    SubagentReport::ProviderRefusal(why) => (
      format!(
        "(this subagent could not finish: the provider refused its request, so nothing was \
         gathered. {why}\n\nEither retry it or do the work here.)"
      ),
      false,
    ),
  };
  let injected = flow::inject_subagent_report(&mut parent, &short, &report, ok);
  transcript::save(&parent_path, &parent)?;
  // The parent may be mid-generation in another task, and that task's next save would drop this
  // turn. Read back before latching `delivered`, so a lost report is retried instead of forgotten.
  let survived = transcript::load(&parent_path)
    .map(|after| flow::has_report(&after, &short))
    .unwrap_or(false);
  control::update(&name, |s| s.delivered = survived);
  if injected && !survived {
    return Err(format!(
      "the report for {short} was written to {} but did not stick; it will be retried",
      parent_path.display()
    ));
  }
  if !injected {
    warn!(
      "→ {:?}: report for {short} was already in the parent, not injecting again",
      path
    );
    return Ok(());
  }
  info!("→ {:?}: report delivered to parent", path);
  Ok(())
}

#[cfg(test)]
mod tests {
  use super::*;
  use std::sync::Arc;
  use std::time::Duration;

  #[tokio::test]
  async fn sequential_gate_prefers_continuation_session() {
    let gate = Arc::new(api_gate_for_test(1, SchedulingMode::Sequential));
    let p1 = gate.acquire("a").await; // a takes permit
    gate.note_continuation("a");
    // b tries to acquire while a has continuation preference; it should not overtake.
    let gate_b = gate.clone();
    let b = tokio::spawn(async move { gate_b.acquire("b").await });
    tokio::time::sleep(Duration::from_millis(30)).await;
    assert!(
      !b.is_finished(),
      "b should wait while a has sequential continuation affinity"
    );
    drop(p1); // release API permit; a can reacquire as continuation
    let p1b = gate.acquire("a").await;
    // a consumed its affinity; now b can proceed once a releases
    drop(p1b);
    let _pb = tokio::time::timeout(Duration::from_millis(200), b)
      .await
      .expect("b should eventually acquire")
      .expect("join");
  }

  #[tokio::test]
  async fn round_robin_gate_does_not_block_on_continuation_note() {
    let gate = Arc::new(api_gate_for_test(1, SchedulingMode::RoundRobin));
    let p1 = gate.acquire("a").await;
    gate.note_continuation("a"); // no-op in round robin
    drop(p1);
    let _p2 = tokio::time::timeout(Duration::from_millis(200), gate.acquire("b"))
      .await
      .expect("round robin should not enforce sequential affinity");
  }
}
