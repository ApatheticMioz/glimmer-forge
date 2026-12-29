//! Doc-recipe tests: every `glimmer-forge` invocation fenced in
//! `README.md` and `docs/SERVING_PROFILES.md` must parse with
//! `Cli::try_parse_from`. This is the parse-only counterpart to the
//! release-surface checks in `scripts/check_hygiene.py`: a renamed flag,
//! a flag placed before `serve`, or a bad value type in a recipe fails
//! here instead of only being noticed by a reader.

use crate::Cli;
use clap::Parser;

const README: &str = include_str!("../../README.md");
const SERVING_PROFILES: &str = include_str!("../../docs/SERVING_PROFILES.md");

/// Strip a trailing ` # ...` comment outside quotes. `#` inside quotes
/// (e.g. a quoted path or prompt) is preserved.
fn strip_inline_comment(line: &str) -> &str {
    let mut in_single = false;
    let mut in_double = false;
    for (idx, ch) in line.char_indices() {
        match ch {
            '\'' if !in_double => in_single = !in_single,
            '"' if !in_single => in_double = !in_double,
            '#' if !in_single && !in_double && idx > 0 && line[..idx].ends_with(' ') => {
                return line[..idx].trim_end();
            }
            _ => {}
        }
    }
    line
}

fn is_env_assignment(token: &str) -> bool {
    let Some((name, _value)) = token.split_once('=') else {
        return false;
    };
    let mut chars = name.chars();
    match chars.next() {
        Some(first) if first.is_ascii_alphabetic() || first == '_' => {}
        _ => return false,
    }
    chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

/// Split a logical (continuation-joined) command into shell-like tokens.
/// Quotes group whitespace; backslashes inside double quotes are preserved
/// except for an escaped quote or backslash, so Windows paths such as
/// `"path\to\model.gguf"` survive verbatim for `PathBuf` parsing.
fn tokenize_shell_like(input: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut current = String::new();
    let mut in_single = false;
    let mut in_double = false;
    let mut chars = input.chars().peekable();
    while let Some(ch) = chars.next() {
        if in_single {
            if ch == '\'' {
                in_single = false;
            } else {
                current.push(ch);
            }
            continue;
        }
        if in_double {
            match ch {
                '"' => in_double = false,
                '\\' => match chars.peek() {
                    Some('"') | Some('\\') => {
                        if let Some(next) = chars.next() {
                            current.push(next);
                        }
                    }
                    _ => current.push(ch),
                },
                _ => current.push(ch),
            }
            continue;
        }
        match ch {
            '\'' => in_single = true,
            '"' => in_double = true,
            c if c.is_whitespace() => {
                if !current.is_empty() {
                    tokens.push(std::mem::take(&mut current));
                }
            }
            _ => current.push(ch),
        }
    }
    if !current.is_empty() {
        tokens.push(current);
    }
    tokens
}

fn is_glimmer_binary(token: &str) -> bool {
    let base = token.rsplit(['/', '\\']).next().unwrap_or(token);
    let name = base.strip_suffix(".exe").unwrap_or(base);
    name.eq_ignore_ascii_case("glimmer-forge")
}

/// Join PowerShell backtick and bash backslash continuations into logical
/// lines, dropping standalone comment lines and inline comments.
fn logical_lines(fence_body: &[&str]) -> Vec<String> {
    let mut logical: Vec<String> = Vec::new();
    let mut buffer = String::new();
    for raw in fence_body {
        let trimmed = raw.trim_end();
        if buffer.is_empty() && (trimmed.trim().is_empty() || trimmed.trim_start().starts_with('#'))
        {
            continue;
        }
        let (content, continues) = trimmed
            .strip_suffix('`')
            .or_else(|| trimmed.strip_suffix('\\'))
            .map_or((trimmed, false), |stripped| (stripped, true));
        let content = strip_inline_comment(content).trim();
        if !content.is_empty() {
            if !buffer.is_empty() {
                buffer.push(' ');
            }
            buffer.push_str(content);
        }
        if !continues && !buffer.is_empty() {
            logical.push(std::mem::take(&mut buffer));
        }
    }
    if !buffer.is_empty() {
        logical.push(buffer);
    }
    logical
}

/// Extract argv vectors (program name first) for every fenced
/// `glimmer-forge` invocation in `text`.
fn extract_glimmer_argv(text: &str) -> Vec<Vec<String>> {
    let mut argv_list = Vec::new();
    let mut fence: Vec<&str> = Vec::new();
    let mut in_fence = false;
    for line in text.lines() {
        if line.trim_start().starts_with("```") {
            if in_fence {
                for logical in logical_lines(&fence) {
                    let mut tokens = tokenize_shell_like(&logical);
                    while tokens.last().is_some_and(|t| t == "%*") {
                        tokens.pop();
                    }
                    while tokens.len() > 1 && is_env_assignment(&tokens[0]) {
                        tokens.remove(0);
                    }
                    if tokens.first().is_some_and(|first| is_glimmer_binary(first)) {
                        let mut argv = vec!["glimmer-forge".to_string()];
                        argv.extend_from_slice(&tokens[1..]);
                        argv_list.push(argv);
                    }
                }
                fence.clear();
                in_fence = false;
            } else {
                in_fence = true;
            }
            continue;
        }
        if in_fence {
            fence.push(line);
        }
    }
    argv_list
}

fn clear_clap_env_vars() {
    // `try_parse_from` honours `env = "..."` on CLI fields, so a stray
    // GLIMMER_* value in the test environment must not leak into parses.
    for name in [
        "GLIMMER_MODEL",
        "GLIMMER_DRAFT",
        "GLIMMER_MMPROJ",
        "GLIMMER_LORA",
        "GLIMMER_DRAFT_MIN_JOINT_P",
        "GLIMMER_KV_RAM_MIB",
        "GLIMMER_KV_CACHE_DIR",
        "GLIMMER_KV_CACHE_DISK_GIB",
        "GLIMMER_API_KEY",
        "GLIMMER_VIDEO_FFMPEG_DIR",
    ] {
        std::env::remove_var(name);
    }
}

#[test]
fn test_readme_and_serving_profiles_cli_examples_parse() {
    clear_clap_env_vars();
    let cases: [(&str, &str); 2] = [("README.md", README), ("docs/SERVING_PROFILES.md", SERVING_PROFILES)];
    let mut total = 0usize;
    let mut failures: Vec<String> = Vec::new();
    for (doc, text) in cases {
        let argvs = extract_glimmer_argv(text);
        assert!(
            !argvs.is_empty(),
            "{doc}: expected at least one fenced glimmer-forge invocation"
        );
        total += argvs.len();
        for argv in argvs {
            if let Err(err) = Cli::try_parse_from(argv.clone()) {
                failures.push(format!("{doc}: {argv:?}: {err}"));
            }
        }
    }
    assert_ne!(total, 0, "no glimmer-forge invocations extracted from docs");
    assert!(
        failures.is_empty(),
        "documented CLI examples failed to parse:\n{}",
        failures.join("\n")
    );
}

#[test]
fn test_serve_only_flags_before_serve_are_rejected() {
    clear_clap_env_vars();
    // Positive controls: the same flags after `serve` parse cleanly, so a
    // rejection below proves flag ordering, not a bad value.
    for argv in [
        vec!["glimmer-forge", "--model", "model.gguf", "serve", "--kv-ram-mib", "16"],
        vec!["glimmer-forge", "--model", "model.gguf", "serve", "--vision-mode", "parked"],
    ] {
        assert!(
            Cli::try_parse_from(argv.clone()).is_ok(),
            "valid serve flags should parse: {argv:?}"
        );
    }
    for argv in [
        vec!["glimmer-forge", "--model", "model.gguf", "--kv-ram-mib", "16", "serve"],
        vec!["glimmer-forge", "--model", "model.gguf", "--vision-mode", "parked", "serve"],
    ] {
        assert!(
            Cli::try_parse_from(argv.clone()).is_err(),
            "serve-only flags before `serve` must be rejected: {argv:?}"
        );
    }
}
