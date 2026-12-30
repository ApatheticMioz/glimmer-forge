//! Live startup progress (TTY-only) and per-request summary lines.

use super::{caps, clamp_terminal_width, clean, terminal_width, AMBER, DIM_GRAY, MUTED, RED, RESET, TermCaps};
use std::io::Write;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

static START: OnceLock<Mutex<Option<Instant>>> = OnceLock::new();
static STARTUP_ACTIVE: AtomicBool = AtomicBool::new(false);

fn start_lock() -> &'static Mutex<Option<Instant>> {
    START.get_or_init(|| Mutex::new(None))
}

fn lock_start() -> std::sync::MutexGuard<'static, Option<Instant>> {
    start_lock().lock().unwrap_or_else(|e| e.into_inner())
}

/// Reset the startup-progress clock and arm progress emissions until
/// [`startup_clear`] is called. Runtime weight swaps (e.g. parked/on-demand
/// vision encoding) run while disarmed and emit zero progress bytes.
pub fn startup_begin() {
    *lock_start() = Some(Instant::now());
    STARTUP_ACTIVE.store(true, Ordering::Release);
}

fn elapsed_since_start() -> Duration {
    let mut guard = lock_start();
    if guard.is_none() {
        *guard = Some(Instant::now());
    }
    guard.expect("just initialized").elapsed()
}

pub(crate) fn visible_len(s: &str) -> usize {
    let mut n = 0;
    let mut in_escape = false;
    for ch in s.chars() {
        if in_escape {
            if ch == 'm' {
                in_escape = false;
            }
            continue;
        }
        if ch == '\x1b' {
            in_escape = true;
            continue;
        }
        n += 1;
    }
    n
}

fn build_bar(pct: u8, width: usize, color: bool, unicode: bool) -> String {
    let filled = (pct as usize * width + 50) / 100;
    let filled = filled.min(width);
    if unicode {
        if color {
            format!(
                "{AMBER}{}{RESET}{DIM_GRAY}{}{RESET}",
                "█".repeat(filled),
                "░".repeat(width - filled)
            )
        } else {
            format!("{}{}", "█".repeat(filled), "░".repeat(width - filled))
        }
    } else {
        format!("[{}{}]", "#".repeat(filled), "-".repeat(width - filled))
    }
}

/// Render one startup-progress line (without the `\r\x1b[2K` prefix).
/// The bar is 20 cells when the budget allows, shrinking to 8 cells and
/// then truncating `detail` so the visible width never exceeds `width`.
pub(crate) fn startup_progress_line(
    phase: &str,
    pct: u8,
    detail: &str,
    elapsed_secs: f64,
    color: bool,
    unicode: bool,
    width: usize,
) -> String {
    let width = clamp_terminal_width(width);
    let pct = pct.min(100);
    let phase: String = phase.chars().take(16).collect();
    let elapsed = format!("({elapsed_secs:.1}s)");
    let render = |bar_width: usize, detail: &str| -> String {
        let bar = build_bar(pct, bar_width, color, unicode);
        if detail.is_empty() {
            format!("  {phase:<16} {bar} {pct:>3}%  {elapsed}")
        } else {
            format!("  {phase:<16} {bar} {pct:>3}%  {detail}  {elapsed}")
        }
    };
    for bar_width in [20usize, 16, 12, 8] {
        let line = render(bar_width, detail);
        if visible_len(&line) <= width {
            return line;
        }
    }
    // Minimal bar still overflows: truncate the detail to fit.
    let empty = render(8, "");
    let budget = width.saturating_sub(visible_len(&empty)).saturating_sub(2);
    let short: String = detail.chars().take(budget).collect();
    render(8, &short)
}

/// Emit a single overwriting startup-progress line to stderr.
/// Emits zero bytes when stderr is not a TTY, `RUST_LOG` is set, or
/// startup has already finished via [`startup_clear`].
pub fn startup_progress(phase: &str, pct: u8, detail: &str) {
    if !STARTUP_ACTIVE.load(Ordering::Acquire) {
        return;
    }
    let c = caps();
    if !c.stderr_tty || c.rust_log_set {
        return;
    }
    let elapsed = elapsed_since_start().as_secs_f64();
    let line = startup_progress_line(
        phase,
        pct,
        detail,
        elapsed,
        c.stderr_color,
        c.unicode,
        terminal_width(),
    );
    let mut err = std::io::stderr();
    let _ = err.write_all(format!("\r\x1b[2K{line}").as_bytes());
    let _ = err.flush();
}

/// Clear the current startup-progress line and disarm future progress
/// emissions (idempotent). No-op on stderr when piped or `RUST_LOG` is set.
pub fn startup_clear() {
    if !STARTUP_ACTIVE.swap(false, Ordering::AcqRel) {
        return;
    }
    let c = caps();
    if !c.stderr_tty || c.rust_log_set {
        return;
    }
    let mut err = std::io::stderr();
    let _ = err.write_all(b"\r\x1b[2K");
    let _ = err.flush();
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RequestLog {
    pub status: u16,
    pub prompt_tokens: usize,
    pub cached_tokens: usize,
    pub completion_tokens: usize,
    pub ttft_ms: f64,
    pub decode_tps: Option<f64>,
    pub wall_ms: f64,
    pub finish_reason: &'static str,
    pub cancelled: bool,
}

fn hhmmss_now() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let day = secs % 86_400;
    format!("{:02}:{:02}:{:02}", day / 3600, (day % 3600) / 60, day % 60)
}

/// Render a single request-summary line. Colour is driven by
/// `caps.stderr_color`; the arrow is `→` for unicode caps, `->` otherwise.
pub fn render_request_line(req: &RequestLog, caps: &TermCaps, hhmmss: &str) -> String {
    let color = caps.stderr_color;
    let arrow = if caps.unicode { "→" } else { "->" };
    let status = if color && req.status >= 400 {
        format!("{RED}{}{RESET}", req.status)
    } else {
        req.status.to_string()
    };
    let hit = if req.cached_tokens == 0 {
        "(cold)".to_string()
    } else {
        let pct = req
            .cached_tokens
            .min(req.prompt_tokens)
            .saturating_mul(100)
            .checked_div(req.prompt_tokens)
            .unwrap_or(0);
        format!("({pct}% hit)")
    };
    let hit = if color {
        format!("{MUTED}{hit}{RESET}")
    } else {
        hit
    };
    let ttft_ms = clean(req.ttft_ms);
    let wall_ms = clean(req.wall_ms);
    let ttft = if ttft_ms < 1000.0 {
        format!("{:.0}ms", ttft_ms)
    } else {
        format!("{:.1}s", ttft_ms / 1000.0)
    };
    let mut out = format!(
        "{hhmmss}  req  {status}  in {} {hit} {arrow} out {}  ttft {ttft}  {:.2}s",
        req.prompt_tokens,
        req.completion_tokens,
        wall_ms / 1000.0
    );
    if let Some(tps) = req.decode_tps.map(clean).filter(|&v| v > 0.0) {
        if req.completion_tokens > 0 {
            // Rebuild so decode lands before the wall time, per the
            // canonical example: `... decode 737 tok/s  0.27s`.
            let base = format!(
                "{hhmmss}  req  {status}  in {} {hit} {arrow} out {}  ttft {ttft}",
                req.prompt_tokens, req.completion_tokens
            );
            out = format!("{base}  decode {tps:.0} tok/s  {:.2}s", wall_ms / 1000.0);
        }
    }
    if req.cancelled {
        let cancel = if color {
            format!("{AMBER}cancel{RESET}")
        } else {
            "cancel".to_string()
        };
        out.push_str(&format!("  {cancel}"));
    }
    out
}

/// Log a request summary: a human line on a TTY (unless `RUST_LOG` is
/// set), otherwise a machine-parseable `tracing` event.
pub fn log_request_summary(req: &RequestLog) {
    let c = caps();
    if c.stderr_tty && !c.rust_log_set {
        eprintln!("{}", render_request_line(req, &c, &hhmmss_now()));
    } else {
        tracing::info!(
            target: "glimmer_forge::req",
            status = req.status,
            in_tok = req.prompt_tokens,
            cached = req.cached_tokens,
            out_tok = req.completion_tokens,
            ttft_ms = req.ttft_ms,
            decode_tps = ?req.decode_tps,
            wall_ms = req.wall_ms,
            reason = req.finish_reason,
            "request"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cli::ui::TermCaps;

    fn strip_ansi(s: &str) -> String {
        let mut out = String::new();
        for part in s.split('\x1b') {
            match part.strip_prefix('[').and_then(|r| r.split_once('m')) {
                Some((_, after)) => out.push_str(after),
                None => out.push_str(part),
            }
        }
        out
    }

    fn caps_for(color: bool, unicode: bool) -> TermCaps {
        TermCaps {
            stderr_tty: true,
            stdout_tty: false,
            stderr_color: color,
            stdout_color: color,
            unicode,
            rust_log_set: false,
        }
    }

    fn req() -> RequestLog {
        RequestLog {
            status: 200,
            prompt_tokens: 414,
            cached_tokens: 352,
            completion_tokens: 160,
            ttft_ms: 55.0,
            decode_tps: Some(737.0),
            wall_ms: 270.0,
            finish_reason: "stop",
            cancelled: false,
        }
    }

    #[test]
    fn startup_progress_unicode_0_50_100() {
        let zero = strip_ansi(&startup_progress_line(
            "loading", 0, "weights", 1.2, false, true, 78,
        ));
        assert!(zero.contains(&"░".repeat(20)), "{zero}");
        assert!(zero.contains("  0%"), "{zero}");
        assert!(zero.contains("loading"));
        assert!(zero.contains("(1.2s)"), "{zero}");

        let half = strip_ansi(&startup_progress_line(
            "loading", 50, "weights", 2.0, false, true, 78,
        ));
        assert!(half.contains(&format!("{}{}", "█".repeat(10), "░".repeat(10))), "{half}");
        assert!(half.contains(" 50%"), "{half}");

        let full = strip_ansi(&startup_progress_line(
            "loading", 100, "weights", 3.0, false, true, 78,
        ));
        assert!(full.contains(&"█".repeat(20)), "{full}");
        assert!(!full.contains('░'), "{full}");
        assert!(full.contains("100%"), "{full}");
    }

    #[test]
    fn startup_progress_ascii_and_color() {
        let half = strip_ansi(&startup_progress_line(
            "loading", 50, "weights", 2.0, false, false, 78,
        ));
        assert!(half.contains(&format!("[{}{}]", "#".repeat(10), "-".repeat(10))), "{half}");
        let zero = strip_ansi(&startup_progress_line(
            "loading", 0, "weights", 0.0, false, false, 78,
        ));
        assert!(zero.contains(&format!("[{}]", "-".repeat(20))), "{zero}");
        let full = strip_ansi(&startup_progress_line(
            "loading", 100, "weights", 0.0, false, false, 78,
        ));
        assert!(full.contains(&format!("[{}]", "#".repeat(20))), "{full}");

        let colored = startup_progress_line("loading", 50, "weights", 2.0, true, true, 78);
        assert!(colored.contains(AMBER) && colored.contains(DIM_GRAY), "{colored:?}");
        assert_eq!(strip_ansi(&colored), half.replace("[##########----------]", &format!("{}{}", "█".repeat(10), "░".repeat(10))));
        // pct clamps above 100.
        let over = startup_progress_line("loading", 255, "weights", 0.0, false, true, 78);
        assert!(over.contains("100%") && !over.contains("255%"));
    }

    #[test]
    fn startup_progress_clamps_to_width() {
        let long_detail = "a-very-long-detail-that-should-not-push-the-line-past-the-terminal-edge";
        for width in [68usize, 78, 100, 200, 10] {
            let line = startup_progress_line(
                "loading-weights",
                42,
                long_detail,
                12.34,
                true,
                true,
                width,
            );
            let effective = width.clamp(68, 104);
            assert!(visible_len(&line) <= effective, "width {width}: {line}");
            assert!(line.contains(" 42%"), "{line}");
        }
        // Empty detail still renders phase, bar, pct and elapsed.
        let line = strip_ansi(&startup_progress_line("ready", 10, "", 0.5, false, true, 78));
        assert!(line.contains("ready") && line.contains(" 10%") && line.contains("(0.5s)"), "{line}");
    }

    #[test]
    fn startup_begin_and_progress_do_not_panic() {
        startup_begin();
        assert!(STARTUP_ACTIVE.load(Ordering::Acquire));
        // In tests stderr is piped, so this must be a no-op (zero bytes).
        startup_progress("loading", 50, "weights");
        startup_clear();
        assert!(!STARTUP_ACTIVE.load(Ordering::Acquire));
        // Repeated clear stays disarmed and never panics.
        startup_clear();
        assert!(!STARTUP_ACTIVE.load(Ordering::Acquire));
    }

    #[test]
    fn request_line_warm_hit_exact() {
        let line = render_request_line(&req(), &caps_for(false, true), "00:10:42");
        assert_eq!(
            line,
            "00:10:42  req  200  in 414 (85% hit) → out 160  ttft 55ms  decode 737 tok/s  0.27s"
        );
    }

    #[test]
    fn request_line_cold_and_ascii() {
        let mut r = req();
        r.cached_tokens = 0;
        let unicode = render_request_line(&r, &caps_for(false, true), "00:10:42");
        assert!(unicode.contains("(cold)"), "{unicode}");
        assert!(!unicode.contains("% hit"), "{unicode}");
        let ascii = render_request_line(&r, &caps_for(false, false), "00:10:42");
        assert!(ascii.contains(" -> out 160"), "{ascii}");
        assert!(!ascii.contains('→'), "{ascii}");
        assert!(ascii.bytes().all(|b| b < 128), "{ascii}");
    }

    #[test]
    fn request_line_cancelled_error_slow_ttft_and_zero_output() {
        let mut r = req();
        r.cancelled = true;
        let colored = render_request_line(&r, &caps_for(true, true), "00:10:42");
        assert!(colored.contains(AMBER), "{colored:?}");
        assert!(strip_ansi(&colored).ends_with("cancel"), "{colored:?}");

        let mut err = req();
        err.status = 500;
        let err_line = render_request_line(&err, &caps_for(true, true), "00:10:42");
        assert!(err_line.contains(RED), "{err_line:?}");
        assert!(strip_ansi(&err_line).contains("  500  "), "{err_line}");

        let mut slow = req();
        slow.ttft_ms = 1800.0;
        assert!(
            render_request_line(&slow, &caps_for(false, true), "00:10:42").contains("ttft 1.8s")
        );

        let mut zero = req();
        zero.completion_tokens = 0;
        let zero_line = render_request_line(&zero, &caps_for(false, true), "00:10:42");
        assert!(!zero_line.contains("decode"), "{zero_line}");
        assert!(zero_line.contains("out 0"), "{zero_line}");

        let mut none_tps = req();
        none_tps.decode_tps = None;
        assert!(!render_request_line(&none_tps, &caps_for(false, true), "00:10:42").contains("decode"));
    }

    #[test]
    fn request_line_color_strips_to_plain() {
        let plain = render_request_line(&req(), &caps_for(false, true), "00:10:42");
        let colored = render_request_line(&req(), &caps_for(true, true), "00:10:42");
        assert_eq!(strip_ansi(&colored), plain);
    }

    #[test]
    fn log_request_summary_does_not_panic() {
        // Piped in tests: takes the tracing path (no subscriber => no-op).
        log_request_summary(&req());
    }
}
