//! Live startup progress (TTY-only) and per-request summary lines.

use super::{caps, clamp_terminal_width, clean, local_hhmmss_now, terminal_width, truncate_visible, AMBER, DIM_GRAY, MUTED, RED, RESET, SAGE, TermCaps};
use std::io::Write;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

static START: OnceLock<Mutex<Option<Instant>>> = OnceLock::new();
static STARTUP_ACTIVE: AtomicBool = AtomicBool::new(false);
/// True only while a progress line is actually on the cursor row (no
/// trailing newline). Log/UI emitters must clear it first or their
/// output appends to the progress line.
static PROGRESS_VISIBLE: AtomicBool = AtomicBool::new(false);

/// Last-known slot/KV occupancy published by the scheduler loop and
/// rendered on request-completion lines. All fields are `None` until
/// the scheduler publishes its first snapshot.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SlotKvSnapshot {
    pub active_slots: Option<usize>,
    pub max_slots: Option<usize>,
    pub waiting: Option<usize>,
    pub kv_pct: Option<u32>,
}

impl SlotKvSnapshot {
    pub(crate) fn is_empty(&self) -> bool {
        self.active_slots.is_none() && self.max_slots.is_none() && self.waiting.is_none() && self.kv_pct.is_none()
    }
}

static UI_SNAPSHOT: OnceLock<Mutex<SlotKvSnapshot>> = OnceLock::new();

fn ui_snapshot_lock() -> &'static Mutex<SlotKvSnapshot> {
    UI_SNAPSHOT.get_or_init(|| Mutex::new(SlotKvSnapshot::default()))
}

pub fn set_ui_snapshot(active_slots: Option<usize>, max_slots: Option<usize>, waiting: Option<usize>, kv_pct: Option<u32>) {
    *ui_snapshot_lock().lock().unwrap_or_else(|e| e.into_inner()) = SlotKvSnapshot {
        active_slots,
        max_slots,
        waiting,
        kv_pct: kv_pct.map(|v| v.min(100)),
    };
}

pub fn set_ui_snapshot_from_frac(active_slots: usize, max_slots: usize, waiting: usize, kv_frac: f64) {
    let kv_pct = if kv_frac.is_finite() {
        Some((kv_frac.clamp(0.0, 1.0) * 100.0).round() as u32)
    } else {
        None
    };
    set_ui_snapshot(Some(active_slots), Some(max_slots), Some(waiting), kv_pct);
}

pub fn ui_snapshot() -> SlotKvSnapshot {
    *ui_snapshot_lock().lock().unwrap_or_else(|e| e.into_inner())
}

#[cfg(test)]
pub(crate) fn progress_visible() -> bool {
    PROGRESS_VISIBLE.load(Ordering::Acquire)
}

/// Byte sequence that erases the progress line. The final clear also
/// moves to a fresh row (card / error / next log), while the
/// log-interception clear reuses the row for the incoming log line.
pub(crate) fn clear_line_sequence(final_clear: bool) -> &'static [u8] {
    if final_clear {
        b"\r\x1b[2K\n"
    } else {
        b"\r\x1b[2K"
    }
}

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
    PROGRESS_VISIBLE.store(false, Ordering::Release);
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
    if err.write_all(format!("\r\x1b[2K{line}").as_bytes()).is_ok() {
        let _ = err.flush();
        PROGRESS_VISIBLE.store(true, Ordering::Release);
    }
}

/// Erase a displayed progress line without disarming future progress
/// emissions. Used by log/UI emitters so their first byte lands on a
/// clean row instead of appending to the progress line. No-op when no
/// progress line is visible.
pub(crate) fn startup_terminate_line() {
    if !PROGRESS_VISIBLE.swap(false, Ordering::AcqRel) {
        return;
    }
    let mut err = std::io::stderr();
    let _ = err.write_all(clear_line_sequence(false));
    let _ = err.flush();
}

/// Clear the current startup-progress line and disarm future progress
/// emissions (idempotent). When a line is visible it is erased and the
/// cursor moves to a fresh row; otherwise this writes nothing.
pub fn startup_clear() {
    if !STARTUP_ACTIVE.swap(false, Ordering::AcqRel) {
        return;
    }
    if !PROGRESS_VISIBLE.swap(false, Ordering::AcqRel) {
        return;
    }
    let c = caps();
    if !c.stderr_tty || c.rust_log_set {
        return;
    }
    let mut err = std::io::stderr();
    let _ = err.write_all(clear_line_sequence(true));
    let _ = err.flush();
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RequestLog {
    pub status: u16,
    pub prompt_tokens: usize,
    pub cached_tokens: usize,
    pub completion_tokens: usize,
    pub ttft_ms: Option<f64>,
    pub decode_tps: Option<f64>,
    pub wall_ms: f64,
    pub finish_reason: &'static str,
    pub cancelled: bool,
    /// Scheduler request sequence number; `0` means unknown.
    pub req_id: u64,
    /// Slot/KV occupancy at completion; all-`None` means unknown.
    pub context: SlotKvSnapshot,
}

/// Short request id: `#` plus the last six hex chars (zero-padded),
/// or `#------` when the sequence number is unknown (`0`).
pub fn short_request_id(req_id: u64) -> String {
    if req_id == 0 {
        "#------".to_string()
    } else {
        format!("#{:06x}", req_id & 0xFF_FFFF)
    }
}

/// Short id for opaque correlation ids: `#` plus the last six chars
/// (zero-padded numerics like `req_reject_000001` read as `#000001`).
pub(crate) fn short_text_id(id: &str) -> String {
    let tail: String = id.chars().rev().take(6).collect::<String>().chars().rev().collect();
    if tail.is_empty() {
        "#------".to_string()
    } else {
        format!("#{tail}")
    }
}

/// One shared duration format for every request line: seconds with
/// exactly two decimals, fixed width 7 (`  0.07s`, `  1.61s`,
/// `123.40s`), or `     --` when the phase was not measured. TTFT
/// and wall time use this so their units/decimals never drift.
pub(crate) fn fmt_duration_2dp(ms: Option<f64>) -> String {
    match ms.filter(|v| v.is_finite() && *v > 0.0) {
        Some(ms) => format!("{:>6.2}s", clean(ms) / 1000.0),
        None => "     --".to_string(),
    }
}

/// Decode speed, fixed width 10 (` 737 tok/s` or `      --  `).
pub(crate) fn fmt_speed(decode_tps: Option<f64>, completion_tokens: usize) -> String {
    match decode_tps.map(clean).filter(|&v| v > 0.0) {
        Some(tps) if completion_tokens > 0 => format!("{tps:>4.0} tok/s"),
        _ => "      --  ".to_string(),
    }
}

/// Slot/KV context segment, fixed width 23 when values fit two/three
/// digits (`act= 2/ 8 q=  0 kv= 42%`); `waiting` is width 3 so values
/// >= 100 never shift the segment. Unknown fields render as `--`.
pub(crate) fn fmt_context(context: SlotKvSnapshot) -> String {
    let num2 = |v: Option<usize>| match v {
        Some(n) => format!("{n:>2}"),
        None => "--".to_string(),
    };
    let num3 = |v: Option<usize>| match v {
        Some(n) => format!("{n:>3}"),
        None => " --".to_string(),
    };
    let kv = match context.kv_pct {
        Some(p) => format!("{p:>3}"),
        None => " --".to_string(),
    };
    format!(
        "act={}/{} q={} kv={}%",
        num2(context.active_slots),
        num2(context.max_slots),
        num3(context.waiting),
        kv
    )
}

struct OptOneDec(Option<f64>);

impl std::fmt::Display for OptOneDec {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.0.filter(|v| v.is_finite()) {
            Some(v) => write!(f, "{:.1}", v.max(0.0)),
            None => f.write_str("none"),
        }
    }
}

/// Render a single fixed-width tabular request-summary line.
/// Colour is driven by `caps.stderr_color`; the arrow is `→` for unicode, `->` otherwise.
pub fn render_request_line(req: &RequestLog, caps: &TermCaps, hhmmss: &str) -> String {
    let color = caps.stderr_color;
    let arrow = if caps.unicode { "→" } else { "->" };
    let ts = if color {
        format!("{MUTED}{hhmmss}{RESET}")
    } else {
        hhmmss.to_string()
    };
    let status_raw = format!("{:>3}", req.status);
    let status = if color {
        let col = if req.status >= 400 { RED } else { SAGE };
        format!("{col}{status_raw}{RESET}")
    } else {
        status_raw
    };
    let (hit_raw, hit_col) = if req.cached_tokens == 0 {
        ("(    cold)".to_string(), MUTED)
    } else {
        let pct = req
            .cached_tokens
            .min(req.prompt_tokens)
            .saturating_mul(100)
            .checked_div(req.prompt_tokens)
            .unwrap_or(0);
        (format!("({pct:>3}% hit)"), SAGE)
    };
    let hit = if color {
        format!("{hit_col}{hit_raw}{RESET}")
    } else {
        hit_raw
    };
    let short_id = short_request_id(req.req_id);
    let short_id_str = if color {
        format!("{MUTED}{short_id}{RESET}")
    } else {
        short_id
    };
    let ttft_str = fmt_duration_2dp(req.ttft_ms);
    let speed_str = fmt_speed(req.decode_tps, req.completion_tokens);
    let wall_str = fmt_duration_2dp(Some(req.wall_ms));
    let context_raw = fmt_context(req.context);
    let context_str = if color {
        format!("{MUTED}{context_raw}{RESET}")
    } else {
        context_raw
    };
    let suffix = if req.cancelled {
        if color {
            format!("  {AMBER}cancel{RESET}")
        } else {
            "  cancel".to_string()
        }
    } else if req.status >= 400 {
        if color {
            format!("  {RED}err{RESET}")
        } else {
            "  err".to_string()
        }
    } else {
        String::new()
    };
    let ttft_lbl = if color {
        format!("{MUTED}ttft{RESET}")
    } else {
        "ttft".to_string()
    };
    let in_lbl = if color {
        format!("{MUTED}in{RESET}")
    } else {
        "in".to_string()
    };
    let out_lbl = if color {
        format!("{MUTED}out{RESET}")
    } else {
        "out".to_string()
    };
    let wall_lbl = if color {
        format!("{MUTED}wall{RESET}")
    } else {
        "wall".to_string()
    };
    let arrow_str = if color {
        format!("{MUTED}{arrow}{RESET}")
    } else {
        arrow.to_string()
    };
    format!(
        "{ts}  {status}  {short_id_str}  {:>6} {in_lbl} {hit} {arrow_str} {:>5} {out_lbl}  {ttft_lbl} {ttft_str}  {speed_str}  {wall_lbl} {wall_str}  {context_str}{suffix}",
        req.prompt_tokens, req.completion_tokens
    )
}

/// Render one concise, aligned rejection line for a pre-enqueue
/// rejection (single row; never the wrapped multi-field log body).
pub fn render_rejection_line(status: u16, reason: &str, endpoint: &str, request_id: &str, caps: &TermCaps, hhmmss: &str) -> String {
    let color = caps.stderr_color;
    let ts = if color { format!("{MUTED}{hhmmss}{RESET}") } else { hhmmss.to_string() };
    let status_raw = format!("{status:>3}");
    let status = if color { format!("{RED}{status_raw}{RESET}") } else { status_raw };
    let rejected = if color { format!("{AMBER}rejected{RESET}") } else { "rejected".to_string() };
    // Both columns are exactly 22 wide: truncate (with `...`) before
    // padding so long labels such as `unsupported_media_type` or
    // `anthropic_count_tokens` never push the trailing id column.
    let reason = truncate_visible(reason, 22);
    let endpoint = truncate_visible(endpoint, 22);
    format!(
        "{ts}  {status}  {rejected}  {reason:<22} {endpoint:<22} #{}",
        short_text_id(request_id).trim_start_matches('#')
    )
}

/// Print a rejection through the terminal UI when on a TTY (unless
/// `RUST_LOG` is set). Returns true when the UI line was printed, but
/// the caller must STILL emit the structured tracing event: the
/// `CompactFormat` subscriber suppresses only its own stderr duplicate
/// of events marked `ui_rendered = true`, while capture/diagnostics
/// subscribers still receive the event. Swallowing the event here
/// would hide rejections from `tests_observability` on a TTY.
pub fn log_rejection_line(status: u16, reason: &str, endpoint: &str, request_id: &str) -> bool {
    let c = caps();
    if !c.stderr_tty || c.rust_log_set {
        return false;
    }
    startup_terminate_line();
    eprintln!("{}", render_rejection_line(status, reason, endpoint, request_id, &c, &local_hhmmss_now()));
    true
}

/// Log a request summary: a human line on a TTY (unless `RUST_LOG` is
/// set), otherwise a machine-parseable `tracing` event.
pub fn log_request_summary(req: &RequestLog) {
    let c = caps();
    if c.stderr_tty && !c.rust_log_set {
        let merged = if req.context.is_empty() {
            RequestLog { context: ui_snapshot(), ..*req }
        } else {
            *req
        };
        startup_terminate_line();
        eprintln!("{}", render_request_line(&merged, &c, &local_hhmmss_now()));
    } else {
        tracing::info!(
            target: "glimmer_forge::req",
            status = req.status,
            req_id = req.req_id,
            short_id = %short_request_id(req.req_id),
            in_tok = req.prompt_tokens,
            cached = req.cached_tokens,
            out_tok = req.completion_tokens,
            ttft_ms = %OptOneDec(req.ttft_ms),
            decode_tps = %OptOneDec(req.decode_tps),
            wall_ms = %format_args!("{:.1}", clean(req.wall_ms)),
            active_slots = %req.context.active_slots.map_or_else(|| "--".to_string(), |v| v.to_string()),
            max_slots = %req.context.max_slots.map_or_else(|| "--".to_string(), |v| v.to_string()),
            waiting_slots = %req.context.waiting.map_or_else(|| "--".to_string(), |v| v.to_string()),
            kv_pct = %req.context.kv_pct.map_or_else(|| "--".to_string(), |v| v.to_string()),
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
            ttft_ms: Some(55.0),
            decode_tps: Some(737.0),
            wall_ms: 270.0,
            finish_reason: "stop",
            cancelled: false,
            req_id: 0x1a2b3c4d,
            context: SlotKvSnapshot { active_slots: Some(2), max_slots: Some(8), waiting: Some(0), kv_pct: Some(42) },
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
            "00:10:42  200  #2b3c4d     414 in ( 85% hit) →   160 out  ttft   0.06s   737 tok/s  wall   0.27s  act= 2/ 8 q=  0 kv= 42%"
        );
    }

    #[test]
    fn request_line_cold_and_ascii() {
        let mut r = req();
        r.cached_tokens = 0;
        let unicode = render_request_line(&r, &caps_for(false, true), "00:10:42");
        assert!(unicode.contains("(    cold)"), "{unicode}");
        assert!(!unicode.contains("% hit"), "{unicode}");
        let ascii = render_request_line(&r, &caps_for(false, false), "00:10:42");
        assert!(ascii.contains(" ->   160 out"), "{ascii}");
        assert!(!ascii.contains('→'), "{ascii}");
        assert!(ascii.bytes().all(|b| b < 128), "{ascii}");
    }

    #[test]
    fn request_line_cancelled_error_slow_ttft_and_zero_output() {
        let mut r = req();
        r.cancelled = true;
        let colored = render_request_line(&r, &caps_for(true, true), "00:10:42");
        assert!(colored.contains(AMBER), "{colored:?}");
        assert!(strip_ansi(&colored).ends_with("  cancel"), "{colored:?}");

        let mut err = req();
        err.status = 500;
        let err_line = render_request_line(&err, &caps_for(true, true), "00:10:42");
        assert!(err_line.contains(RED), "{err_line:?}");
        assert!(strip_ansi(&err_line).contains("  500  "), "{err_line}");
        assert!(strip_ansi(&err_line).ends_with("  err"), "{err_line}");

        let mut slow = req();
        slow.ttft_ms = Some(1800.0);
        slow.wall_ms = 123_400.0;
        let slow_line = render_request_line(&slow, &caps_for(false, true), "00:10:42");
        assert!(slow_line.contains("1.80s"), "{slow_line}");
        assert!(slow_line.contains("wall 123.40s"), "{slow_line}");

        let mut zero = req();
        zero.completion_tokens = 0;
        zero.ttft_ms = None;
        let zero_line = render_request_line(&zero, &caps_for(false, true), "00:10:42");
        assert!(zero_line.contains("ttft      --"), "{zero_line}");
        assert!(zero_line.contains("      --  "), "{zero_line}");
        assert!(zero_line.contains("    0 out"), "{zero_line}");

        let mut none_tps = req();
        none_tps.decode_tps = None;
        let none_line = render_request_line(&none_tps, &caps_for(false, true), "00:10:42");
        assert!(none_line.contains("      --  "), "{none_line}");
        assert!(!none_line.contains("tok/s"), "{none_line}");
    }

    #[test]
    fn request_line_columns_align_across_variants() {
        let mut r_cold = req();
        r_cold.prompt_tokens = 62;
        r_cold.cached_tokens = 0;
        r_cold.completion_tokens = 29;
        r_cold.ttft_ms = Some(390.0);
        r_cold.decode_tps = Some(174.0);
        let mut r_long = req();
        r_long.prompt_tokens = 12_480;
        r_long.cached_tokens = 12_480;
        r_long.completion_tokens = 520;
        r_long.ttft_ms = Some(1400.0);
        r_long.decode_tps = Some(662.0);
        let mut r_pre = req();
        r_pre.prompt_tokens = 800;
        r_pre.cached_tokens = 0;
        r_pre.completion_tokens = 0;
        r_pre.ttft_ms = None;
        r_pre.decode_tps = None;
        let lines: Vec<String> = [r_cold, r_long, r_pre]
            .iter()
            .map(|r| render_request_line(r, &caps_for(false, true), "12:34:56"))
            .collect();
        let arrow_cols: Vec<_> = lines.iter().map(|l| l.find('→').unwrap()).collect();
        let ttft_cols: Vec<_> = lines.iter().map(|l| l.find("ttft").unwrap()).collect();
        assert_eq!(arrow_cols[0], arrow_cols[1]);
        assert_eq!(arrow_cols[1], arrow_cols[2]);
        assert_eq!(ttft_cols[0], ttft_cols[1]);
        assert_eq!(ttft_cols[1], ttft_cols[2]);
        assert_eq!(lines[0].chars().count(), lines[1].chars().count());
        assert_eq!(lines[1].chars().count(), lines[2].chars().count());
    }

    #[test]
    fn piped_request_log_formats_clean_one_decimal_fields() {
        let (buf, _guard) = crate::test_capture::capture_info();
        log_request_summary(&RequestLog {
            status: 200,
            prompt_tokens: 414,
            cached_tokens: 352,
            completion_tokens: 160,
            ttft_ms: Some(52.309599999999996),
            decode_tps: Some(40.51420630644136),
            wall_ms: 912.3456,
            finish_reason: "stop",
            cancelled: false,
            req_id: 42,
            context: SlotKvSnapshot { active_slots: Some(1), max_slots: Some(8), waiting: Some(0), kv_pct: Some(7) },
        });
        log_request_summary(&RequestLog {
            status: 200,
            prompt_tokens: 100,
            cached_tokens: 0,
            completion_tokens: 0,
            ttft_ms: None,
            decode_tps: None,
            wall_ms: 12.34,
            finish_reason: "cancel",
            cancelled: true,
            req_id: 43,
            context: SlotKvSnapshot::default(),
        });
        let text = buf.text();
        assert!(text.contains("ttft_ms=52.3"), "{text}");
        assert!(text.contains("decode_tps=40.5"), "{text}");
        assert!(text.contains("wall_ms=912.3"), "{text}");
        assert!(text.contains("ttft_ms=none"), "{text}");
        assert!(text.contains("decode_tps=none"), "{text}");
        assert!(!text.contains("Some("), "{text}");
        assert!(!text.contains("52.3095"), "{text}");
        assert!(!text.contains("40.5142"), "{text}");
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

    #[test]
    fn duration_2dp_short_id_and_context_are_fixed_width() {
        assert_eq!(fmt_duration_2dp(Some(70.0)), "  0.07s");
        assert_eq!(fmt_duration_2dp(Some(1000.0)), "  1.00s");
        assert_eq!(fmt_duration_2dp(Some(1610.0)), "  1.61s");
        assert_eq!(fmt_duration_2dp(Some(123_400.0)), "123.40s");
        assert_eq!(fmt_duration_2dp(None), "     --");
        assert_eq!(fmt_duration_2dp(Some(0.0)), "     --");
        assert_eq!(fmt_duration_2dp(Some(-5.0)), "     --");
        assert_eq!(fmt_duration_2dp(Some(f64::NAN)), "     --");
        assert_eq!(short_request_id(0), "#------");
        assert_eq!(short_request_id(1), "#000001");
        assert_eq!(short_request_id(0x1a2b3c4d), "#2b3c4d");
        // Low 24 bits only: last six hex digits.
        assert_eq!(short_request_id(0xabcd_ef12_3456), "#123456");
        let ctx = SlotKvSnapshot { active_slots: Some(2), max_slots: Some(8), waiting: Some(0), kv_pct: Some(42) };
        assert_eq!(fmt_context(ctx), "act= 2/ 8 q=  0 kv= 42%");
        assert_eq!(fmt_context(ctx).chars().count(), 23);
        assert_eq!(fmt_context(SlotKvSnapshot::default()), "act=--/-- q= -- kv= --%");
        assert_eq!(fmt_context(SlotKvSnapshot::default()).chars().count(), 23);
        assert_eq!(
            fmt_context(SlotKvSnapshot { active_slots: Some(2), max_slots: None, waiting: None, kv_pct: None }),
            "act= 2/-- q= -- kv= --%"
        );
        // Waiting >= 100 fits the width-3 `q=` column without shifting.
        assert_eq!(
            fmt_context(SlotKvSnapshot { active_slots: Some(2), max_slots: Some(8), waiting: Some(100), kv_pct: Some(42) }),
            "act= 2/ 8 q=100 kv= 42%"
        );
        assert_eq!(
            fmt_context(SlotKvSnapshot { active_slots: Some(2), max_slots: Some(8), waiting: Some(123), kv_pct: Some(42) }).chars().count(),
            23
        );
        assert_eq!(fmt_speed(Some(737.0), 160), " 737 tok/s");
        assert_eq!(fmt_speed(None, 160), "      --  ");
        assert_eq!(fmt_speed(Some(737.0), 0), "      --  ");
    }

    #[test]
    fn rejection_line_is_single_aligned_row() {
        let plain = render_rejection_line(404, "route_not_found", "unknown", "obs-rej-404", &caps_for(false, true), "19:24:34");
        assert!(!plain.contains('\n'), "{plain:?}");
        assert!(plain.starts_with("19:24:34  404  rejected"), "{plain}");
        assert!(plain.contains("route_not_found"), "{plain}");
        assert!(plain.contains("unknown"), "{plain}");
        assert!(plain.ends_with("#ej-404"), "{plain}");
        let other = render_rejection_line(401, "invalid_api_key", "openai_chat", "req_reject_000001", &caps_for(false, true), "19:24:35");
        assert!(other.ends_with("#000001"), "{other}");
        // Short id column aligns across reasons/endpoints.
        assert_eq!(plain.find('#'), other.find('#'));
        // Labels exactly 22 wide fit the columns untouched and do not
        // shift the trailing id; labels over 22 truncate to the 22-wide
        // columns (with `...`) instead of shifting it either.
        let exact = render_rejection_line(415, "unsupported_media_type", "anthropic_count_tokens", "req_reject_000002", &caps_for(false, true), "19:24:36");
        assert_eq!(exact.find('#'), plain.find('#'), "exact-width labels must not shift #: {exact}");
        assert!(exact.contains("unsupported_media_type"), "{exact}");
        assert!(exact.contains("anthropic_count_tokens"), "{exact}");
        assert!(exact.ends_with("#000002"), "{exact}");
        let long = render_rejection_line(415, "unsupported_media_type_extra", "anthropic_count_tokens_extra", "req_reject_000003", &caps_for(false, true), "19:24:37");
        assert_eq!(long.find('#'), plain.find('#'), "long labels must not shift #: {long}");
        assert!(long.contains("unsupported_media_t..."), "{long}");
        assert!(long.contains("anthropic_count_tok..."), "{long}");
        assert!(!long.contains("unsupported_media_type_extra"), "{long}");
        assert!(!long.contains("anthropic_count_tokens_extra"), "{long}");
        assert!(long.ends_with("#000003"), "{long}");
        let colored = render_rejection_line(404, "route_not_found", "unknown", "obs-rej-404", &caps_for(true, true), "19:24:34");
        assert_eq!(strip_ansi(&colored), plain);
    }

    #[test]
    fn progress_clear_sequences_and_visible_flag() {
        assert_eq!(clear_line_sequence(false), b"\r\x1b[2K");
        assert_eq!(clear_line_sequence(true), b"\r\x1b[2K\n");
        startup_begin();
        assert!(STARTUP_ACTIVE.load(Ordering::Acquire));
        // Piped in tests: no bytes, so no visible line to terminate.
        startup_progress("loading", 50, "weights");
        assert!(!progress_visible());
        startup_terminate_line();
        assert!(!progress_visible());
        startup_clear();
        assert!(!STARTUP_ACTIVE.load(Ordering::Acquire));
        assert!(!progress_visible());
    }

    #[test]
    fn ui_snapshot_roundtrip_and_frac_clamp() {
        set_ui_snapshot(Some(2), Some(8), Some(0), Some(42));
        assert_eq!(ui_snapshot(), SlotKvSnapshot { active_slots: Some(2), max_slots: Some(8), waiting: Some(0), kv_pct: Some(42) });
        set_ui_snapshot_from_frac(3, 8, 1, 0.425);
        assert_eq!(ui_snapshot().kv_pct, Some(43)); // 42.5 rounds to 43
        set_ui_snapshot_from_frac(0, 8, 0, 1.7);
        assert_eq!(ui_snapshot().kv_pct, Some(100));
        set_ui_snapshot(None, None, None, None);
    }

    #[test]
    fn ansi_visual_dump() {
        use crate::cli::ui::card::{render_ready_card_width, StartupCard};
        let c = caps_for(true, true);
        let card = |total: f64, w: f64, k: f64, o: f64, ram_mib: usize, disk: Option<u64>| StartupCard {
            version: "0.3.10",
            ready_secs: 7.8,
            model_label: "muse-glimmer-1.5-UD-Q4_K_XL.gguf".into(),
            profile_tag: "P2".into(),
            n_layers: 52,
            lora_label: String::new(),
            kv_ctx: 524_288,
            max_slots: 8,
            swa_kv_type: "q4_1".into(),
            drafter_label: "dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf (8 slots)".into(),
            vision_label: "parked (1.5 GiB RAM)".into(),
            snap_mib: 4096,
            ram_kv_mib: ram_mib,
            disk_kv_gib: disk,
            vram_weights_gib: w,
            vram_kv_gib: k,
            vram_other_gib: o,
            vram_used_gib: w + k + o,
            vram_total_gib: total,
            listen_addr: "127.0.0.1:18020".into(),
            alias: "muse-glimmer-1.5-30b".into(),
            auth_enabled: false,
        };
        let reqs = [
            ("14:32:05", RequestLog { status: 200, prompt_tokens: 414, cached_tokens: 0, completion_tokens: 160, ttft_ms: Some(56.0), decode_tps: Some(662.0), wall_ms: 300.0, finish_reason: "stop", cancelled: false, req_id: 0x1a2b3c01, context: SlotKvSnapshot { active_slots: Some(1), max_slots: Some(8), waiting: Some(0), kv_pct: Some(12) } }),
            ("14:32:09", RequestLog { status: 200, prompt_tokens: 1842, cached_tokens: 1437, completion_tokens: 412, ttft_ms: Some(390.0), decode_tps: Some(174.0), wall_ms: 2760.0, finish_reason: "stop", cancelled: false, req_id: 0x1a2b3c02, context: SlotKvSnapshot { active_slots: Some(2), max_slots: Some(8), waiting: Some(1), kv_pct: Some(42) } }),
            ("14:32:14", RequestLog { status: 200, prompt_tokens: 4096, cached_tokens: 4096, completion_tokens: 88, ttft_ms: Some(42.0), decode_tps: Some(737.0), wall_ms: 160.0, finish_reason: "stop", cancelled: false, req_id: 0x1a2b3c03, context: SlotKvSnapshot { active_slots: Some(1), max_slots: Some(8), waiting: Some(0), kv_pct: Some(38) } }),
            ("14:32:21", RequestLog { status: 200, prompt_tokens: 12480, cached_tokens: 1500, completion_tokens: 520, ttft_ms: Some(1400.0), decode_tps: Some(148.0), wall_ms: 4910.0, finish_reason: "stop", cancelled: false, req_id: 0x1a2b3c04, context: SlotKvSnapshot { active_slots: Some(3), max_slots: Some(8), waiting: Some(0), kv_pct: Some(61) } }),
            ("14:32:28", RequestLog { status: 200, prompt_tokens: 820, cached_tokens: 410, completion_tokens: 29, ttft_ms: Some(128.0), decode_tps: Some(161.0), wall_ms: 310.0, finish_reason: "cancel", cancelled: true, req_id: 0x1a2b3c05, context: SlotKvSnapshot { active_slots: Some(1), max_slots: Some(8), waiting: Some(0), kv_pct: Some(19) } }),
            ("14:32:31", RequestLog { status: 200, prompt_tokens: 820, cached_tokens: 0, completion_tokens: 0, ttft_ms: None, decode_tps: None, wall_ms: 40.0, finish_reason: "cancel", cancelled: true, req_id: 0x1a2b3c06, context: SlotKvSnapshot { active_slots: Some(1), max_slots: Some(8), waiting: Some(0), kv_pct: Some(19) } }),
        ];
        println!("@@SECTION:PREFLIGHT@@");
        println!("{MUTED}14:31:57{RESET} {MUTED}INFO {RESET} {MUTED}cli   {RESET} preflight OK  cuda=12.4  gpu=RTX 3090  vram=24.0 GiB");
        println!("@@SECTION:PROGRESS@@");
        println!("{}", startup_progress_line("loading", 62, "weights 11.2/14.3 GiB", 4.7, true, true, 78));
        println!("@@SECTION:CARD24@@");
        println!("{}", render_ready_card_width(&card(24.0, 14.3, 4.4, 3.0, 0, None), &c, 78));
        println!("@@SECTION:REQS@@");
        for (ts, r) in &reqs {
            println!("{}", render_request_line(r, &c, ts));
        }
        println!("@@SECTION:CARD8@@");
        println!("{}", render_ready_card_width(&card(8.0, 5.2, 1.0, 0.9, 4096, Some(16)), &c, 78));
        println!("@@SECTION:CARD96@@");
        println!("{}", render_ready_card_width(&card(96.0, 68.0, 12.0, 8.5, 16384, Some(64)), &c, 78));
        println!("@@END@@");
    }
}
