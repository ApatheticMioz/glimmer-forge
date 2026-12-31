//! Terminal UI: capability detection, compact tracing, and the Ready Card.
//!
//! Rendering helpers live in [`card`]; live startup progress and
//! per-request summaries live in [`progress`]. Both are re-exported here
//! so existing `crate::cli::ui::*` callers keep working unchanged.

// `card` / `progress` expose ready-to-wire public API (startup progress,
// request summaries, `render_ready_card`) whose callers land in later
// slices; suppress dead-code / unused-import noise for that surface.
#[allow(dead_code)]
pub mod card;
pub mod progress;

#[allow(unused_imports)]
pub use card::{format_mib_compact, print_ready_card, render_ready_card, render_ready_card_width, ReadyCard, StartupCard};
#[allow(unused_imports)]
pub use progress::{
    log_rejection_line, log_request_summary, render_rejection_line, render_request_line, set_ui_snapshot,
    set_ui_snapshot_from_frac, short_request_id, startup_begin, startup_clear, startup_progress, ui_snapshot,
    RequestLog, SlotKvSnapshot,
};

use std::io::IsTerminal;
#[cfg(not(windows))]
use std::time::{SystemTime, UNIX_EPOCH};
use tracing::{Event, Level, Subscriber};
use tracing_subscriber::{fmt, registry::LookupSpan};

pub(crate) const RESET: &str = "\x1b[0m";
pub(crate) const WHITE_GOLD: &str = "\x1b[38;2;254;243;199m";
pub(crate) const GOLD: &str = "\x1b[38;2;251;191;36m";
pub(crate) const AMBER: &str = "\x1b[38;2;245;158;11m";
pub(crate) const EMBER: &str = "\x1b[38;2;234;88;12m";
pub(crate) const MUTED: &str = "\x1b[38;2;156;163;175m";
pub(crate) const DIM_GRAY: &str = "\x1b[38;2;107;114;128m";
pub(crate) const RED: &str = "\x1b[38;2;248;113;113m";
pub(crate) const KV_BLUE: &str = "\x1b[38;2;96;165;250m";
pub(crate) const OTHER_ORANGE: &str = "\x1b[38;2;251;146;60m";
pub(crate) const FREE_DARK: &str = "\x1b[38;2;55;65;81m";
pub(crate) const BOLD_WHITE_GOLD: &str = "\x1b[1;38;2;254;243;199m";
pub(crate) const SAGE: &str = "\x1b[38;2;134;239;172m";

pub(crate) const GLYPHS: [[&str; 4]; 2] = [["#", "=", "+", "."], ["█", "▓", "▒", "·"]];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TermCaps {
    pub stderr_tty: bool,
    pub stdout_tty: bool,
    pub stderr_color: bool,
    pub stdout_color: bool,
    pub unicode: bool,
    pub rust_log_set: bool,
}

pub(crate) fn detect_caps(
    stderr_tty: bool,
    stdout_tty: bool,
    no_color: bool,
    force_color: bool,
    term: Option<&str>,
    rust_log_set: bool,
    stderr_vt: bool,
    stdout_vt: bool,
) -> TermCaps {
    let color = |tty: bool, vt: bool| !no_color && term != Some("dumb") && (force_color || (tty && vt));
    TermCaps {
        stderr_tty,
        stdout_tty,
        stderr_color: color(stderr_tty, stderr_vt),
        stdout_color: color(stdout_tty, stdout_vt),
        // Ready Card and tracing logs both go to stderr, so drive unicode
        // from stderr_tty rather than stdout_tty (piping stdout must not
        // degrade the stderr Ready Card). Block/chevron glyphs do not
        // need VT sequences: they only need a UTF-8 console code page
        // (set to 65001 on Windows by `enable_virtual_terminal`), so
        // unicode must not be gated on the VT `SetConsoleMode` result.
        // Gating it on VT turned every Windows Terminal launch whose
        // `SetConsoleMode` call raced/failed into plain `#=+:.` art.
        unicode: stderr_tty && term != Some("dumb"),
        rust_log_set,
    }
}

pub fn caps() -> TermCaps {
    let stderr_tty = std::io::stderr().is_terminal();
    let stdout_tty = std::io::stdout().is_terminal();
    let (stderr_vt, stdout_vt) = enable_virtual_terminal(stderr_tty, stdout_tty);
    detect_caps(
        stderr_tty,
        stdout_tty,
        std::env::var_os("NO_COLOR").is_some_and(|v| !v.is_empty()),
        matches!(std::env::var("FORCE_COLOR"), Ok(v) if !v.is_empty() && v != "0"),
        std::env::var("TERM").ok().as_deref(),
        std::env::var_os("RUST_LOG").is_some_and(|v| !v.is_empty()),
        stderr_vt,
        stdout_vt,
    )
}

#[cfg(windows)]
#[repr(C)]
struct SystemTimeWin {
    w_year: u16,
    w_month: u16,
    w_day_of_week: u16,
    w_day: u16,
    w_hour: u16,
    w_minute: u16,
    w_second: u16,
    w_milliseconds: u16,
}

#[cfg(windows)]
extern "system" {
    fn GetStdHandle(n_std_handle: i32) -> *mut std::ffi::c_void;
    fn GetConsoleMode(handle: *mut std::ffi::c_void, mode: *mut u32) -> i32;
    fn SetConsoleMode(handle: *mut std::ffi::c_void, mode: u32) -> i32;
    fn SetConsoleOutputCP(code_page: u32) -> i32;
    fn GetConsoleScreenBufferInfo(
        handle: *mut std::ffi::c_void,
        info: *mut ConsoleScreenBufferInfo,
    ) -> i32;
    fn GetLocalTime(lp_system_time: *mut SystemTimeWin);
}

#[cfg(windows)]
#[repr(C)]
struct Coord {
    x: i16,
    y: i16,
}

#[cfg(windows)]
#[repr(C)]
struct SmallRect {
    left: i16,
    top: i16,
    right: i16,
    bottom: i16,
}

#[cfg(windows)]
#[repr(C)]
struct ConsoleScreenBufferInfo {
    dw_size: Coord,
    dw_cursor_position: Coord,
    w_attributes: u16,
    sr_window: SmallRect,
    dw_maximum_window_size: Coord,
}

#[cfg(any(windows, test))]
const ENABLE_VIRTUAL_TERMINAL_PROCESSING: u32 = 0x0004;
#[cfg(windows)]
const STD_OUTPUT_HANDLE: i32 = -11;
#[cfg(windows)]
const STD_ERROR_HANDLE: i32 = -12;
#[cfg(windows)]
const CP_UTF8: u32 = 65001;

/// Pure per-handle VT outcome: VT counts when `GetConsoleMode` succeeded
/// and either the mode already carried the VT bit (terminal pre-enabled
/// it, e.g. Windows Terminal) or the `SetConsoleMode` OR-in succeeded.
#[cfg(any(windows, test))]
pub(crate) fn vt_handle_outcome(get_ok: bool, before_mode: u32, set_ok: bool) -> bool {
    get_ok && (before_mode & ENABLE_VIRTUAL_TERMINAL_PROCESSING != 0 || set_ok)
}

/// Whether the host terminal declares VT support via its environment
/// (Windows Terminal / VS Code / ConEmu / ANSICON). Such terminals
/// process VT sequences by default, so a failed `SetConsoleMode` on a
/// pseudo-console handle must not downgrade the UI to ASCII/monochrome.
#[cfg(any(windows, test))]
pub(crate) fn vt_supported_from_env(get: impl Fn(&str) -> Option<String>) -> bool {
    get("WT_SESSION").is_some_and(|v| !v.is_empty())
        || get("WT_PROFILE_ID").is_some_and(|v| !v.is_empty())
        || matches!(
            get("TERM_PROGRAM").as_deref(),
            Some("Windows-Terminal" | "vscode" | "iTerm.app" | "WezTerm")
        )
        || get("ConEmuANSI").is_some_and(|v| v.eq_ignore_ascii_case("ON"))
        || get("ANSICON").is_some_and(|v| !v.is_empty())
}

#[cfg(windows)]
fn enable_virtual_terminal(stderr_tty: bool, stdout_tty: bool) -> (bool, bool) {
    if !stderr_tty && !stdout_tty {
        return (false, false);
    }
    let env_vt = vt_supported_from_env(|k| std::env::var(k).ok());
    unsafe {
        let _ = SetConsoleOutputCP(CP_UTF8);
        let attempt = |tty: bool, handle_id: i32| -> bool {
            if !tty {
                return false;
            }
            if env_vt {
                // Still try to enable it explicitly; the env flag alone
                // is enough if the Set call is rejected by the host.
                let handle = GetStdHandle(handle_id);
                if !handle.is_null() {
                    let mut mode = 0u32;
                    if GetConsoleMode(handle, &mut mode) != 0 {
                        let _ = SetConsoleMode(handle, mode | ENABLE_VIRTUAL_TERMINAL_PROCESSING);
                    }
                }
                return true;
            }
            let handle = GetStdHandle(handle_id);
            if handle.is_null() {
                return false;
            }
            let mut mode = 0u32;
            let get_ok = GetConsoleMode(handle, &mut mode) != 0;
            let set_ok = get_ok && SetConsoleMode(handle, mode | ENABLE_VIRTUAL_TERMINAL_PROCESSING) != 0;
            vt_handle_outcome(get_ok, mode, set_ok)
        };
        (attempt(stderr_tty, STD_ERROR_HANDLE), attempt(stdout_tty, STD_OUTPUT_HANDLE))
    }
}

#[cfg(windows)]
fn console_width_windows() -> Option<usize> {
    unsafe {
        // Query stderr first (where the card and progress bar print), falling back to stdout.
        for handle_id in [-12, -11] {
            let handle = GetStdHandle(handle_id);
            if handle.is_null() {
                continue;
            }
            let mut info: ConsoleScreenBufferInfo = std::mem::zeroed();
            if GetConsoleScreenBufferInfo(handle, &mut info) != 0 {
                let width = i32::from(info.sr_window.right) - i32::from(info.sr_window.left) + 1;
                if width > 0 {
                    return Some(width as usize);
                }
            }
        }
        None
    }
}

#[cfg(not(windows))]
fn enable_virtual_terminal(_stderr_tty: bool, _stdout_tty: bool) -> (bool, bool) {
    (true, true)
}

#[cfg(not(windows))]
#[repr(C)]
struct WinSize {
    ws_row: u16,
    ws_col: u16,
    ws_xpixel: u16,
    ws_ypixel: u16,
}

#[cfg(not(windows))]
#[cfg(target_os = "macos")]
const TIOCGWINSZ: u64 = 0x4008_7467;

#[cfg(not(windows))]
#[cfg(not(target_os = "macos"))]
const TIOCGWINSZ: u64 = 0x5413;

#[cfg(not(windows))]
#[repr(C)]
struct Tm {
    tm_sec: i32,
    tm_min: i32,
    tm_hour: i32,
    _rest: [u64; 8],
}

#[cfg(not(windows))]
extern "C" {
    fn ioctl(fd: i32, request: u64, arg: *mut WinSize) -> i32;
    fn localtime_r(timep: *const i64, result: *mut Tm) -> *mut Tm;
}

/// Format the current local wall-clock time as `HH:MM:SS` (UTC fallback).
pub(crate) fn local_hhmmss_now() -> String {
    #[cfg(windows)]
    unsafe {
        let mut st: SystemTimeWin = std::mem::zeroed();
        GetLocalTime(&mut st);
        format!("{:02}:{:02}:{:02}", st.w_hour, st.w_minute, st.w_second)
    }
    #[cfg(not(windows))]
    {
        if let Ok(d) = SystemTime::now().duration_since(UNIX_EPOCH) {
            let t = d.as_secs() as i64;
            let mut tm: Tm = unsafe { std::mem::zeroed() };
            let ptr = unsafe { localtime_r(&t, &mut tm) };
            if !ptr.is_null() {
                return format!("{:02}:{:02}:{:02}", tm.tm_hour, tm.tm_min, tm.tm_sec);
            }
        }
        let secs = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let day = secs % 86_400;
        format!("{:02}:{:02}:{:02}", day / 3600, (day % 3600) / 60, day % 60)
    }
}

#[cfg(not(windows))]
fn console_width_unix() -> Option<usize> {
    if !std::io::stderr().is_terminal() {
        return None;
    }
    let mut ws: WinSize = unsafe { std::mem::zeroed() };
    let ok = unsafe { ioctl(2, TIOCGWINSZ, &mut ws) } == 0;
    ok.then_some(ws.ws_col as usize).filter(|w| *w > 0)
}

pub(crate) const MIN_TERM_WIDTH: usize = 68;
pub(crate) const MAX_TERM_WIDTH: usize = 104;
pub(crate) const DEFAULT_TERM_WIDTH: usize = 78;

/// Clamp a raw terminal width into the supported `68..=104` range.
pub(crate) fn clamp_terminal_width(raw: usize) -> usize {
    raw.clamp(MIN_TERM_WIDTH, MAX_TERM_WIDTH)
}

/// Detect the terminal width: `COLUMNS` first (deterministic override),
/// then the OS console query when stderr is a TTY, else the `78` default.
/// The result is always clamped to `68..=104`.
pub(crate) fn terminal_width() -> usize {
    if let Ok(raw) = std::env::var("COLUMNS") {
        if let Ok(n) = raw.trim().parse::<usize>() {
            if n > 0 {
                return clamp_terminal_width(n);
            }
        }
    }
    #[cfg(windows)]
    if let Some(n) = console_width_windows() {
        return clamp_terminal_width(n);
    }
    #[cfg(not(windows))]
    if let Some(n) = console_width_unix() {
        return clamp_terminal_width(n);
    }
    DEFAULT_TERM_WIDTH
}

pub(crate) fn short_target(target: &str) -> &str {
    for seg in target.split("::") {
        match seg {
            "engine" => return "engine",
            "radix" => return "radix",
            "server" => return "server",
            "scheduler" => return "sched",
            "dflash" => return "dflash",
            "vision" => return "vision",
            "lora" => return "lora",
            "diagnostics" => return "diag",
            "cli" => return "cli",
            "tokenizer" => return "tok",
            "req" => return "req",
            _ => {}
        }
    }
    // Fallback: the last segment (the emitting module), truncated to 6.
    // Truncating the *first* segment turned every
    // `glimmer_forge::...` target into the useless `glimme`.
    let last = target.rsplit("::").next().unwrap_or("");
    let end = last
        .char_indices()
        .nth(6)
        .map_or(last.len(), |(idx, _)| idx);
    &last[..end]
}

#[derive(Default)]
struct FieldPrinter {
    message: String,
    fields: Vec<String>,
    /// Set when the event carries `ui_rendered = true`: a human UI line
    /// for it was already printed by `progress::log_rejection_line`, so
    /// this subscriber must not duplicate it on stderr. Other
    /// subscribers (e.g. a test/capture subscriber) still receive the
    /// event; only this `CompactFormat` rendering is suppressed.
    ui_rendered: bool,
}

impl tracing::field::Visit for FieldPrinter {
    fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn std::fmt::Debug) {
        match field.name() {
            "message" => self.message = format!("{value:?}").trim_matches('"').to_string(),
            "ui_rendered" => {
                self.ui_rendered = format!("{value:?}") == "true";
                self.fields.push(format!("{}={value:?}", field.name()));
            }
            _ => self.fields.push(format!("{}={value:?}", field.name())),
        }
    }
}

pub(crate) fn plain_body(message: &str, fields: &[String]) -> String {
    let mut out = message.to_string();
    for f in fields {
        let sep = if out.is_empty() { "" } else { " " };
        out.push_str(sep);
        out.push_str(f);
    }
    out
}

struct CompactFormat {
    color: bool,
}

impl<S, N> fmt::FormatEvent<S, N> for CompactFormat
where
    S: Subscriber + for<'a> LookupSpan<'a>,
    N: for<'a> fmt::FormatFields<'a> + 'static,
{
    fn format_event(
        &self,
        _ctx: &fmt::FmtContext<'_, S, N>,
        mut writer: fmt::format::Writer<'_>,
        event: &Event<'_>,
    ) -> std::fmt::Result {
        // A live startup-progress line sits on the cursor row with no
        // trailing newline; clear it before this log so the event never
        // appends to the progress line (`...97% scheduler19:24:34 INFO`).
        progress::startup_terminate_line();
        let mut printer = FieldPrinter::default();
        event.record(&mut printer);
        // The human UI line was already printed; suppress only this
        // CompactFormat duplicate. Other layers/subscribers format the
        // same event independently, so they still receive it.
        if printer.ui_rendered {
            return Ok(());
        }
        let level = *event.metadata().level();
        let level_padded = format!("{level:<5}");
        let target = format!("{:<6}", short_target(event.metadata().target()));
        let time_raw = local_hhmmss_now();
        let (time, level_str, target_str) = if self.color {
            let level_col = match level {
                Level::ERROR => RED,
                Level::WARN => AMBER,
                Level::INFO => MUTED,
                Level::DEBUG | Level::TRACE => "\x1b[2m",
            };
            (
                format!("{MUTED}{time_raw}{RESET}"),
                format!("{level_col}{level_padded}{RESET}"),
                format!("{MUTED}{target}{RESET}"),
            )
        } else {
            (time_raw, level_padded, target)
        };
        let body = plain_body(&printer.message, &printer.fields);
        writeln!(writer, "{time} {level_str} {target_str} {body}")
    }
}

pub fn init_tracing() -> TermCaps {
    let c = caps();
    let filter_env = tracing_subscriber::EnvFilter::try_from_default_env();
    let filter = filter_env.unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info"));
    let fmt_layer = tracing_subscriber::fmt().with_writer(std::io::stderr);
    let filter_layer = fmt_layer.with_env_filter(filter);
    if c.stderr_tty && !c.rust_log_set {
        let layer = filter_layer.event_format(CompactFormat {
            color: c.stderr_color,
        });
        let _ = layer.try_init();
    } else {
        let _ = filter_layer.with_ansi(false).try_init();
    }
    c
}

pub(crate) fn clean(v: f64) -> f64 {
    if v.is_finite() {
        v.clamp(0.0, f64::MAX)
    } else {
        0.0
    }
}

pub(crate) fn fmt_int(n: usize) -> String {
    let digits = n.to_string();
    let mut out = String::with_capacity(digits.len() + digits.len() / 3);
    for (i, ch) in digits.chars().rev().enumerate() {
        if i > 0 && i % 3 == 0 {
            out.push(',');
        }
        out.push(ch);
    }
    out.chars().rev().collect()
}

pub(crate) fn truncate_visible(s: &str, max: usize) -> String {
    match (s.chars().count() > max, max > 3) {
        (true, true) => format!("{}...", s.chars().take(max - 3).collect::<String>()),
        (true, false) => s.chars().take(max).collect(),
        _ => s.to_string(),
    }
}

pub fn print_error(err: &anyhow::Error) {
    let color = caps().stderr_color;
    let (pre, post) = if color { (RED, RESET) } else { ("", "") };
    eprintln!("{pre}error{post}: {err:#}");
}

pub fn print_section_header(title: &str) {
    let color = caps().stdout_color;
    let (pre, post) = if color { (BOLD_WHITE_GOLD, RESET) } else { ("", "") };
    println!("{pre}{title}{post}");
}

pub fn print_selftest_summary(elapsed_secs: f64, passed: bool) {
    let color = caps().stdout_color;
    let label = if passed { "PASS" } else { "FAIL" };
    let pre = match (color, passed) {
        (true, true) => SAGE,
        (true, false) => RED,
        _ => "",
    };
    let post = if color { RESET } else { "" };
    println!("{pre}selftest: {label}{post} in {elapsed_secs:.1}s");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn term_caps_precedence() {
        assert!(!detect_caps(true, true, true, true, Some("xterm"), false, true, true).stderr_color);
        let c = detect_caps(false, false, false, true, Some("xterm"), false, true, true);
        assert!(c.stderr_color && c.stdout_color && !c.unicode);
        let c = detect_caps(true, true, false, true, Some("dumb"), false, true, true);
        assert!(!c.stderr_color && !c.stdout_color && !c.unicode);
        // stderr TTY with piped stdout MUST keep unicode + stderr_color true!
        let c = detect_caps(true, false, false, false, Some("xterm-256color"), true, true, false);
        assert!(c.stderr_color && !c.stdout_color && c.unicode && c.rust_log_set);
        // piped stderr with stdout TTY MUST keep unicode false!
        let c = detect_caps(false, true, false, false, Some("xterm-256color"), false, false, true);
        assert!(!c.stderr_color && c.stdout_color && !c.unicode);
        let c = detect_caps(true, true, false, false, Some("xterm"), false, false, false);
        assert!(!c.stderr_color && !c.stdout_color && c.unicode);
        // VT failure degrades color only: unicode glyphs need a UTF-8
        // code page, not VT sequences, so the card keeps its art.
        let c = detect_caps(true, false, false, false, Some("xterm"), false, false, false);
        assert!(!c.stderr_color && c.unicode);
        // Per-stream VT: stderr VT failure must not take stdout color down.
        let c = detect_caps(true, true, false, false, Some("xterm"), false, false, true);
        assert!(!c.stderr_color && c.stdout_color);
    }

    #[test]
    fn vt_env_and_handle_outcome() {
        let from = |vars: &[(&str, &str)]| {
            let map: std::collections::HashMap<&str, &str> = vars.iter().copied().collect();
            vt_supported_from_env(|k| map.get(k).map(|v| v.to_string()))
        };
        assert!(from(&[("WT_SESSION", "abc")]));
        assert!(from(&[("WT_PROFILE_ID", "abc")]));
        assert!(from(&[("TERM_PROGRAM", "Windows-Terminal")]));
        assert!(from(&[("TERM_PROGRAM", "vscode")]));
        assert!(from(&[("ConEmuANSI", "ON")]));
        assert!(from(&[("ANSICON", "1")]));
        assert!(!from(&[]));
        assert!(!from(&[("TERM_PROGRAM", "other")]));
        assert!(!from(&[("ConEmuANSI", "OFF")]));
        assert!(!from(&[("WT_SESSION", "")]));
        assert!(vt_handle_outcome(true, ENABLE_VIRTUAL_TERMINAL_PROCESSING, false));
        assert!(vt_handle_outcome(true, 0, true));
        assert!(!vt_handle_outcome(true, 0, false));
        assert!(!vt_handle_outcome(false, ENABLE_VIRTUAL_TERMINAL_PROCESSING, true));
    }

    #[cfg(windows)]
    #[test]
    fn win32_csbi_layout_matches_abi() {
        assert_eq!(std::mem::size_of::<ConsoleScreenBufferInfo>(), 22);
        assert_eq!(std::mem::size_of::<SystemTimeWin>(), 16);
        let dummy = ConsoleScreenBufferInfo {
            dw_size: Coord { x: 0, y: 0 },
            dw_cursor_position: Coord { x: 0, y: 0 },
            w_attributes: 0,
            sr_window: SmallRect { left: 0, top: 0, right: 0, bottom: 0 },
            dw_maximum_window_size: Coord { x: 0, y: 0 },
        };
        let base = &dummy as *const _ as usize;
        let win_off = &dummy.sr_window as *const _ as usize - base;
        assert_eq!(win_off, 10);
        let ts = local_hhmmss_now();
        assert_eq!(ts.len(), 8, "bad local_hhmmss_now: {ts}");
        assert_eq!(&ts[2..3], ":");
        assert_eq!(&ts[5..6], ":");
    }

    #[test]
    fn terminal_width_clamp() {
        assert_eq!(clamp_terminal_width(0), MIN_TERM_WIDTH);
        assert_eq!(clamp_terminal_width(10), MIN_TERM_WIDTH);
        assert_eq!(clamp_terminal_width(67), MIN_TERM_WIDTH);
        assert_eq!(clamp_terminal_width(68), 68);
        assert_eq!(clamp_terminal_width(78), 78);
        assert_eq!(clamp_terminal_width(104), 104);
        assert_eq!(clamp_terminal_width(105), MAX_TERM_WIDTH);
        assert_eq!(clamp_terminal_width(200), MAX_TERM_WIDTH);
        let w = terminal_width();
        assert!((MIN_TERM_WIDTH..=MAX_TERM_WIDTH).contains(&w), "width {w}");
    }

    #[test]
    fn short_target_mapping() {
        for (input, want) in [
            ("engine::mod", "engine"),
            ("radix::restore", "radix"),
            ("server::openai", "server"),
            ("scheduler::spec_single", "sched"),
            ("dflash::draft", "dflash"),
            ("vision", "vision"),
            ("weights::lora", "lora"),
            ("diagnostics::writer", "diag"),
            ("cli::serve", "cli"),
            ("tokenizer", "tok"),
            ("glimmer_forge::engine::mod", "engine"),
            ("glimmer_forge::req", "req"),
            ("glimmer_forge::unknown", "unknow"),
            ("glimmer_forge::some_long_module", "some_l"),
        ] {
            assert_eq!(short_target(input), want, "{input}");
        }
        assert!(short_target("unknown_module::x").len() <= 6);
        assert!(short_target("").is_empty());
        assert_ne!(short_target("glimmer_forge::req"), "glimme");
    }

    #[test]
    fn format_event_preserves_plain_kv_for_parsers() {
        let fields = [
            "prompt_len=123".to_string(),
            "restored_tokens=456".to_string(),
        ];
        let body = plain_body("radix prefix restore", &fields);
        assert_eq!(
            body,
            "radix prefix restore prompt_len=123 restored_tokens=456"
        );
        assert!(!body.contains('\x1b'));
        assert_eq!(plain_body("", &["a=1".to_string()]), "a=1");
        assert_eq!(plain_body("msg", &[]), "msg");
    }

    #[test]
    fn compact_format_no_color_has_zero_ansi() {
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
            .event_format(CompactFormat { color: false })
            .finish();
        tracing::subscriber::with_default(sub, || {
            tracing::warn!(
                prompt_len = 12000,
                restored_tokens = 0,
                reject_reason = "no_snap_match",
                "radix prefix restore"
            );
        });
        let text = String::from_utf8(buf.0.lock().unwrap().clone()).unwrap();
        assert!(!text.contains('\x1b'), "no-color emitted ANSI: {text:?}");
        assert!(text.contains("radix prefix restore prompt_len=12000 restored_tokens=0 reject_reason=\"no_snap_match\""), "got: {text:?}");
    }

    #[test]
    fn compact_format_suppresses_only_ui_rendered_events() {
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
            .event_format(CompactFormat { color: false })
            .finish();
        tracing::subscriber::with_default(sub, || {
            tracing::info!(ui_rendered = true, "request rejected");
            tracing::info!(ui_rendered = false, "request rejected");
            tracing::info!("plain event");
        });
        let text = String::from_utf8(buf.0.lock().unwrap().clone()).unwrap();
        // Only the ui_rendered=true event is suppressed by this format;
        // the others render normally. Other subscribers still saw all
        // three because suppression happens only in format_event.
        assert_eq!(text.matches("request rejected").count(), 1, "got: {text:?}");
        assert!(text.contains("ui_rendered=false"), "got: {text:?}");
        assert!(text.contains("plain event"), "got: {text:?}");
    }
}
