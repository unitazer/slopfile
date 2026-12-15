use crate::session::Session;
use crate::types::{AppConfig, ChatMessage, PromptSample, SessionConfig};

#[derive(Debug)]
pub struct RequestPlan {
  pub token_count: Option<usize>,
  pub payload_chars: u64,
}

pub fn prompt_budget(budget: u32) -> u32 {
  budget.saturating_sub(output_allowance(budget))
}

pub fn output_allowance(budget: u32) -> u32 {
  (budget / 6).clamp(8000, 32000)
}

#[derive(Debug, Clone, Default)]
pub struct Counting {
  pub anchor: Option<PromptSample>,
  pub tools_chars: u64,
}

fn message_chars(m: &ChatMessage) -> u64 {
  crate::api::sanitize_messages(std::slice::from_ref(m))
    .first()
    .map_or(0, |m| {
      serde_json::to_string(m).map_or(0, |s| s.len() as u64)
    })
}

pub(crate) fn payload_chars(messages: &[ChatMessage], tools_chars: u64) -> u64 {
  messages.iter().map(message_chars).sum::<u64>() + tools_chars
}

fn estimate_counts(
  messages: &[ChatMessage],
  counting: &Counting,
  endpoint: &str,
  model: &str,
) -> Option<Vec<usize>> {
  let ratio = counting
    .anchor
    .as_ref()
    .and_then(|a| a.ratio_for(endpoint, model))?;
  let mut counts: Vec<usize> = messages
    .iter()
    .map(|m| (message_chars(m) as f64 / ratio).round() as usize)
    .collect();

  if let Some(first) = counts.first_mut() {
    *first += (counting.tools_chars as f64 / ratio).round() as usize;
  }
  Some(counts)
}

/// Provider-agnostic request sizing. Token counts come from a measured prompt ratio (usage vs
/// serialized payload chars) when available for the same endpoint+model; otherwise unknown.
pub fn build_request_messages(
  session: &Session,
  messages: &[ChatMessage],
  cfg: &AppConfig,
  endpoint_base: &str,
  model: &str,
  counting: &Counting,
) -> Result<RequestPlan, String> {
  if messages.is_empty() {
    return Ok(RequestPlan {
      token_count: None,
      payload_chars: 0,
    });
  }

  let counts = estimate_counts(messages, counting, endpoint_base, model);
  let payload = payload_chars(messages, counting.tools_chars);
  let Some(counts) = counts else {
    return Ok(RequestPlan {
      token_count: None,
      payload_chars: payload,
    });
  };
  let cap = prompt_budget(context_budget(&session.config, cfg));
  let total: usize = counts.iter().sum();
  if total > cap as usize {
    return Err(format!(
      "request exceeds the context budget: {total} > {cap} tokens; compact the transcript"
    ));
  }
  Ok(RequestPlan {
    token_count: Some(total),
    payload_chars: payload,
  })
}
///
pub fn context_bands(budget: u32) -> (u32, u32) {
  let usable = prompt_budget(budget);

  let hi = (usable / 2).max(20_000).min(usable);
  let lo = (usable / 4).clamp(8_000, 80_000).min(hi / 2);
  (lo, hi)
}
pub fn context_budget(session_config: &SessionConfig, cfg: &AppConfig) -> u32 {
  session_config
    .max_context_tokens
    .unwrap_or(cfg.max_context_tokens)
}
#[cfg(test)]
mod tests {
  use super::*;

  fn hosted(budget: u32) -> AppConfig {
    AppConfig {
      max_context_tokens: budget,
      ..Default::default()
    }
  }

  fn plan_for(msgs: &[ChatMessage], cfg: &AppConfig, counting: &Counting) -> RequestPlan {
    let model = cfg.default_session_model.clone();
    build_request_messages(
      &Session::default(),
      msgs,
      cfg,
      "http://127.0.0.1:1",
      &model,
      counting,
    )
    .expect("a plan")
  }

  fn fat_transcript() -> Vec<ChatMessage> {
    let mut msgs = vec![ChatMessage::system("you are an assistant")];
    for _ in 1..=5 {
      msgs.push(ChatMessage::user("q".repeat(100_000)));
      msgs.push(ChatMessage::assistant("a".repeat(100_000)));
    }
    msgs
  }

  #[test]
  fn with_no_sample_the_first_turn_enforces_nothing_and_reports_nothing() {
    let msgs = fat_transcript();
    let plan = plan_for(
      &msgs,
      &hosted(200_000),
      &Counting {
        anchor: None,
        tools_chars: 0,
      },
    );
    assert_eq!(plan.token_count, None, "no basis, no number");
    assert!(
      plan.payload_chars > 900_000,
      "but its size is known exactly"
    );
  }

  #[test]
  fn a_sample_turns_the_same_transcript_into_an_over_budget_refusal() {
    let msgs = fat_transcript();
    let chars = payload_chars(&msgs, 0);
    let cfg = hosted(200_000);
    let err = build_request_messages(
      &Session::default(),
      &msgs,
      &cfg,
      "http://127.0.0.1:1",
      &cfg.default_session_model,
      &Counting {
        anchor: Some(PromptSample {
          chars,
          tokens: (chars / 4) as u32,
          endpoint: "http://127.0.0.1:1".into(),
          model: cfg.default_session_model.clone(),
        }),
        tools_chars: 0,
      },
    )
    .unwrap_err();
    assert!(err.contains("exceeds the context budget"), "{err}");
    assert!(
      err.contains("compact the transcript"),
      "the model is told what to do instead: {err}"
    );
  }

  #[test]
  fn the_estimate_is_exactly_the_payload_over_the_measured_ratio() {
    let msgs = fat_transcript();
    let chars = payload_chars(&msgs, 0);
    let at = |tokens: u32| {
      estimate_counts(
        &msgs,
        &Counting {
          anchor: Some(PromptSample {
            chars,
            tokens,
            endpoint: "http://x".into(),
            model: "m".into(),
          }),
          tools_chars: 0,
        },
        "http://x",
        "m",
      )
      .unwrap()
      .iter()
      .sum::<usize>()
    };
    let at_four = at((chars / 4) as u32);
    let at_two = at((chars / 2) as u32);
    assert!(at_four.abs_diff(chars as usize / 4) < 10, "{at_four}");
    assert!(at_two.abs_diff(chars as usize / 2) < 10, "{at_two}");
    assert!(
      at_two > at_four * 3 / 2,
      "half the bytes per token must mean far more tokens: {at_four} -> {at_two}"
    );
  }

  #[test]
  fn the_payload_measured_is_the_payload_sent() {
    let mut m = ChatMessage::user("what is the answer?");
    m.reasoning_content = Some("x".repeat(4000));
    let msgs = vec![ChatMessage::system("sys"), m.clone()];
    let measured = payload_chars(&msgs, 0);
    let sent = payload_chars(&crate::api::sanitize_messages(&msgs), 0);
    // sanitize_messages is what gets sent; our payload_chars uses it too.
    assert_eq!(measured, sent, "measuring {measured} against {sent} sent");
    assert!(
      measured < 500,
      "reasoning_content must be excluded from generic payload: {measured}"
    );
  }

  #[test]
  fn a_reasoning_heavy_sample_cannot_under_report() {
    let mut m = ChatMessage::assistant("the answer is 42");
    m.reasoning_content = Some("thinking".repeat(1000));
    let msgs = vec![ChatMessage::system("sys"), m];
    let chars = payload_chars(&msgs, 0);
    let counts = estimate_counts(
      &msgs,
      &Counting {
        anchor: Some(PromptSample {
          chars,
          tokens: (chars / 4) as u32,
          endpoint: "http://x".into(),
          model: "m".into(),
        }),
        tools_chars: 0,
      },
      "http://x",
      "m",
    )
    .unwrap();
    let total: usize = counts.iter().sum();
    assert!(
      (total as u64).abs_diff(chars / 4) < 10,
      "measured {chars} bytes, counted {total} tokens, expected ~{}",
      chars / 4
    );
  }

  #[test]
  fn tool_definitions_are_counted_as_prompt() {
    let msgs = vec![ChatMessage::system("sys"), ChatMessage::user("hello")];
    let anchor = || {
      Some(PromptSample {
        chars: 4000,
        tokens: 1000,
        endpoint: "http://127.0.0.1:1".into(),
        model: hosted(200_000).default_session_model,
      })
    };
    let without = plan_for(
      &msgs,
      &hosted(200_000),
      &Counting {
        anchor: anchor(),
        tools_chars: 0,
      },
    );
    let with = plan_for(
      &msgs,
      &hosted(200_000),
      &Counting {
        anchor: anchor(),
        tools_chars: 4000,
      },
    );
    assert_eq!(
      with.token_count.unwrap() - without.token_count.unwrap(),
      1000,
      "4000 bytes of tool schemas at 4 bytes/token is 1000 tokens of prompt"
    );
  }

  #[test]
  fn a_small_budget_still_leaves_room_for_a_prompt() {
    for budget in [8_192u32, 40_000, 65_536, 200_000] {
      let allowance = output_allowance(budget);
      assert!(
        allowance < budget,
        "a {budget}-token window cannot spend {allowance} on the reply alone"
      );
      assert!(
        prompt_budget(budget) > 0,
        "and must leave something to send at {budget}"
      );
    }
    assert_eq!(output_allowance(65_536), 10_922);
    assert_eq!(prompt_budget(65_536), 54_614);
  }
}
