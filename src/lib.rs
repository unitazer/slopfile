pub mod api;
pub mod control;
pub mod daemon;
pub mod flow;
pub mod prompt;
pub mod questions;
pub mod session;
mod sse;
pub mod stream;
pub mod tokens;
pub mod tools;
pub mod transcript;
pub mod types;

use std::path::{Path, PathBuf};

pub fn discover_repo_root() -> Option<PathBuf> {
  let mut candidates = Vec::new();
  if let Ok(exe) = std::env::current_exe() {
    candidates.extend(exe.ancestors().skip(1).map(Path::to_path_buf));
  }
  if let Ok(cwd) = std::env::current_dir() {
    candidates.extend(cwd.ancestors().map(Path::to_path_buf));
  }
  candidates
    .into_iter()
    .find(|d| d.join("shared").is_dir() && d.join("Cargo.toml").is_file())
}

/// Re-point a `shared/...` config value at the repo we were launched from. `/shared/transcripts`
/// (what the container wants) and `shared/transcripts` (what the host wants) are the same directory
/// bind-mounted, so the leading slash is the only difference. Anything else is left untouched.
pub fn repo_relative(value: &str, root: &std::path::Path) -> String {
  let trimmed = value.trim_start_matches('/');
  if trimmed != value && !trimmed.starts_with("shared/") {
    return value.to_string();
  }
  if trimmed == value && !value.starts_with("shared/") {
    return value.to_string();
  }
  root.join(trimmed).to_string_lossy().into()
}

pub fn load_app_config() -> types::AppConfig {
  use std::env::var;

  let fallback = discover_repo_root()
    .map(|root| root.join("shared").join("slopfile.toml"))
    .unwrap_or_else(|| PathBuf::from("shared/slopfile.toml"));
  // An empty value is how an unset shell variable often arrives; treat it as unset rather than
  // trying to open the empty path.
  let path = var("SLOPFILE_CONFIG")
    .ok()
    .filter(|p| !p.trim().is_empty())
    .unwrap_or_else(|| fallback.to_string_lossy().into());
  // A bad config is fatal. Falling back to built-in defaults here would start a daemon that
  // looks healthy while every value the user wrote is missing -- the failure they most need to
  // see, hidden behind a warning.
  let mut cfg = types::AppConfig::load_from_file(&path).unwrap_or_else(|e| {
    eprintln!("slopfile: cannot load config {path}: {e}");
    std::process::exit(1);
  });
  if let Some(root) = discover_repo_root() {
    if cfg.workdir == "workspace" && root.join("workspace").is_dir() {
      cfg.workdir = root.join("workspace").to_string_lossy().into();
    }
    // The one config file serves both sides: the daemon sees it as `/shared/transcripts` inside the
    // container, while `sf` runs on the host where that path does not exist (and is not writable).
    // Re-point any `shared/...` value at the repo we were actually run from, leading slash or not.
    cfg.transcripts_dir = repo_relative(&cfg.transcripts_dir, &root);
    cfg.skills_dir = repo_relative(&cfg.skills_dir, &root);
  }
  if let Ok(v) = var("SLOPFILE_API_BASE") {
    cfg.api_base = v;
  }
  // Set-but-empty is the shape an unset shell variable takes in a compose file or a `.env`, and
  // `Some("")` would then fail every session with `unknown provider `` ` written into its
  // transcript. The rest of the env handling already refuses an empty value; match that.
  if let Ok(v) = var("SLOPFILE_PROVIDER")
    && !v.trim().is_empty()
  {
    cfg.provider = Some(v);
  }
  if let Ok(v) = var("SLOPFILE_TRANSCRIPTS") {
    cfg.transcripts_dir = v;
  }
  if let Ok(v) = var("SLOPFILE_SKILLS_DIR") {
    cfg.skills_dir = v;
  }
  if let Ok(v) = var("SLOPFILE_WORKDIR") {
    cfg.workdir = v;
  }
  if let Ok(v) = var("SLOPFILE_BURST_MAX_TURNS") {
    cfg.burst_max_turns = v.parse().unwrap_or(cfg.burst_max_turns);
  }
  cfg
}

pub fn scan_transcripts(dir: &str) -> Result<Vec<PathBuf>, String> {
  let root = Path::new(dir);
  let mut out = Vec::new();
  scan_transcripts_recursive(root, &mut out)?;
  out.sort();
  Ok(out)
}

fn scan_transcripts_recursive(dir: &Path, out: &mut Vec<PathBuf>) -> Result<(), String> {
  let entries = match std::fs::read_dir(dir) {
    Ok(e) => e,
    Err(e) => return Err(format!("{}: {e}", dir.display())),
  };
  for entry in entries {
    let entry = entry.map_err(|e| e.to_string())?;
    let p = entry.path();
    let name = entry.file_name();
    let name = name.to_string_lossy();
    // Skip hidden/temp-ish dirs and files (., .., .git, .tmp, etc.)
    if name.starts_with('.') {
      continue;
    }
    // Skip common temp/backup noise.
    if name.ends_with('~') || name.ends_with(".tmp") || name.ends_with(".swp") {
      continue;
    }
    let ft = entry.file_type().map_err(|e| e.to_string())?;
    if ft.is_symlink() {
      // Do not follow symlinks; avoids escaping transcripts root.
      continue;
    }
    if ft.is_dir() {
      scan_transcripts_recursive(&p, out)?;
      continue;
    }
    if ft.is_file() && p.extension().is_some_and(|e| e == "md") {
      out.push(p);
    }
  }
  Ok(())
}

pub fn cmd_init(path: &str, cfg: &types::AppConfig) -> Result<(), String> {
  control::create_session(Path::new(path), cfg, &[])?;
  println!("initialized {path}");
  Ok(())
}

#[cfg(test)]
mod main_tests;

#[cfg(test)]
mod duplicate_key_tests {
  use super::*;

  #[test]
  fn a_config_with_both_model_keys_keeps_the_rest_of_the_file() {
    let dir = std::env::temp_dir().join("slopfile-dupe-key-test");
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("slopfile.toml");
    std::fs::write(
      &path,
      r#"confirmations = "ask"
api_base = "http://127.0.0.1:8080"
workdir = "/custom/workdir"
transcripts_dir = "/tmp/transcripts"
skills_dir = "/tmp/skills"
sweep_interval_ms = 250
model = "old-name"
default_session_model = "new-name"
tool_timeout_ms = 30000
max_context_tokens = 131072
burst_max_turns = 0
tell_model_context_size = true
what_to_tell_when_above_reminder_threshold = ", please compact!"
subagent_max_depth = 2
[providers]
"#,
    )
    .unwrap();
    let cfg = types::AppConfig::load_from_file(path.to_str().unwrap());
    assert!(
      cfg.is_ok(),
      "both names present must not discard the file: {:?}",
      cfg.err()
    );
    let cfg = cfg.unwrap();
    assert_eq!(cfg.workdir, "/custom/workdir", "workdir must survive");
    assert_eq!(cfg.max_context_tokens, 131_072, "context must survive");
  }
}
