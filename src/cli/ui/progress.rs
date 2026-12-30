//! Live startup progress (TTY-only) and per-request summary lines.

use super::{caps, clamp_terminal_width, clean, local_hhmmss_now, terminal_width, AMBER, DIM_GRAY, MUTED, RED, RESET, SAGE, TermCaps};
use std::io::Write;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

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
    pub ttft_ms: Option<f64>,
    pub decode_tps: Option<f64>,
    pub wall_ms: f64,
    pub finish_reason: &'static str,
    pub cancelled: bool,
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
    let ttft_str = match req.ttft_ms.filter(|v| v.is_finite() && *v > 0.0) {
        Some(ms) if ms < 999.5 => format!("{ms:>4.0}ms"),
        Some(ms) => format!("{:>5.1}s", ms / 1000.0),
        None => "    --".to_string(),
    };
    let speed_str = match req.decode_tps.map(clean).filter(|&v| v > 0.0) {
        Some(tps) if req.completion_tokens > 0 => format!("{tps:>4.0} tok/s"),
        _ => "      --  ".to_string(),
    };
    let wall_s = clean(req.wall_ms) / 1000.0;
    let wall_str = if wall_s < 99.995 {
        format!("{wall_s:>5.2}s")
    } else {
        format!("{wall_s:>5.1}s")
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
    let arrow_str = if color {
        format!("{MUTED}{arrow}{RESET}")
    } else {
        arrow.to_string()
    };
    format!(
        "{ts}  {status}  {:>6} {in_lbl} {hit} {arrow_str} {:>5} {out_lbl}  {ttft_lbl} {ttft_str}  {speed_str}  {wall_str}{suffix}",
        req.prompt_tokens, req.completion_tokens
    )
}

/// Log a request summary: a human line on a TTY (unless `RUST_LOG` is
/// set), otherwise a machine-parseable `tracing` event.
pub fn log_request_summary(req: &RequestLog) {
    let c = caps();
    if c.stderr_tty && !c.rust_log_set {
        eprintln!("{}", render_request_line(req, &c, &local_hhmmss_now()));
    } else {
        tracing::info!(
            target: "glimmer_forge::req",
            status = req.status,
            in_tok = req.prompt_tokens,
            cached = req.cached_tokens,
            out_tok = req.completion_tokens,
            ttft_ms = %OptOneDec(req.ttft_ms),
            decode_tps = %OptOneDec(req.decode_tps),
            wall_ms = %format_args!("{:.1}", clean(req.wall_ms)),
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
            "00:10:42  200     414 in ( 85% hit) →   160 out  ttft   55ms   737 tok/s   0.27s"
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
        assert!(slow_line.contains("ttft   1.8s"), "{slow_line}");
        assert!(slow_line.contains("123.4s"), "{slow_line}");

        let mut zero = req();
        zero.completion_tokens = 0;
        zero.ttft_ms = None;
        let zero_line = render_request_line(&zero, &caps_for(false, true), "00:10:42");
        assert!(zero_line.contains("ttft     --"), "{zero_line}");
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
        use std::sync::{Arc, Mutex};
        #[derive(Clone, Default)]
        struct Buf(Arc<Mutex<Vec<u8>>>);
        impl std::io::Write for Buf {
            fn write(&mut self, data: &[u8]) -> std::io::Result<usize> {
                self.0.lock().unwrap().extend_from_slice(data);
                Ok(data.len())
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }
        let buf = Buf::default();
        let make = {
            let buf = buf.clone();
            move || buf.clone()
        };
        let sub = tracing_subscriber::fmt()
            .with_writer(make)
            .with_ansi(false)
            .finish();
        tracing::subscriber::with_default(sub, || {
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
            });
        });
        let text = String::from_utf8(buf.0.lock().unwrap().clone()).unwrap();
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
            ("14:32:05", RequestLog { status: 200, prompt_tokens: 414, cached_tokens: 0, completion_tokens: 160, ttft_ms: Some(56.0), decode_tps: Some(662.0), wall_ms: 300.0, finish_reason: "stop", cancelled: false }),
            ("14:32:09", RequestLog { status: 200, prompt_tokens: 1842, cached_tokens: 1437, completion_tokens: 412, ttft_ms: Some(390.0), decode_tps: Some(174.0), wall_ms: 2760.0, finish_reason: "stop", cancelled: false }),
            ("14:32:14", RequestLog { status: 200, prompt_tokens: 4096, cached_tokens: 4096, completion_tokens: 88, ttft_ms: Some(42.0), decode_tps: Some(737.0), wall_ms: 160.0, finish_reason: "stop", cancelled: false }),
            ("14:32:21", RequestLog { status: 200, prompt_tokens: 12480, cached_tokens: 1500, completion_tokens: 520, ttft_ms: Some(1400.0), decode_tps: Some(148.0), wall_ms: 4910.0, finish_reason: "stop", cancelled: false }),
            ("14:32:28", RequestLog { status: 200, prompt_tokens: 820, cached_tokens: 410, completion_tokens: 29, ttft_ms: Some(128.0), decode_tps: Some(161.0), wall_ms: 310.0, finish_reason: "cancel", cancelled: true }),
            ("14:32:31", RequestLog { status: 200, prompt_tokens: 820, cached_tokens: 0, completion_tokens: 0, ttft_ms: None, decode_tps: None, wall_ms: 40.0, finish_reason: "cancel", cancelled: true }),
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
