use std::io::IsTerminal;
use std::time::{SystemTime, UNIX_EPOCH};
use tracing::{Event, Level, Subscriber};
use tracing_subscriber::{fmt, registry::LookupSpan};

const RESET: &str = "\x1b[0m";
const WHITE_GOLD: &str = "\x1b[38;2;254;243;199m";
const GOLD: &str = "\x1b[38;2;251;191;36m";
const AMBER: &str = "\x1b[38;2;245;158;11m";
const EMBER: &str = "\x1b[38;2;234;88;12m";
const MUTED: &str = "\x1b[38;2;156;163;175m";
const DIM_GRAY: &str = "\x1b[38;2;107;114;128m";
const RED: &str = "\x1b[38;2;248;113;113m";
const KV_BLUE: &str = "\x1b[38;2;96;165;250m";
const OTHER_ORANGE: &str = "\x1b[38;2;251;146;60m";
const FREE_DARK: &str = "\x1b[38;2;55;65;81m";
const BOLD_WHITE_GOLD: &str = "\x1b[1;38;2;254;243;199m";
const SAGE: &str = "\x1b[38;2;134;239;172m";

const GLYPHS: [[&str; 4]; 2] = [["#", "=", "+", "."], ["█", "▓", "▒", "·"]];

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
    vt_ok: bool,
) -> TermCaps {
    let color = |tty: bool| !no_color && term != Some("dumb") && (force_color || (tty && vt_ok));
    TermCaps {
        stderr_tty,
        stdout_tty,
        stderr_color: color(stderr_tty),
        stdout_color: color(stdout_tty),
        // Ready Card and tracing logs both go to stderr, so drive unicode
        // from stderr_tty rather than stdout_tty (piping stdout must not
        // degrade the stderr Ready Card).
        unicode: stderr_tty && vt_ok && term != Some("dumb"),
        rust_log_set,
    }
}

pub fn caps() -> TermCaps {
    let stderr_tty = std::io::stderr().is_terminal();
    let stdout_tty = std::io::stdout().is_terminal();
    detect_caps(
        stderr_tty,
        stdout_tty,
        std::env::var_os("NO_COLOR").is_some_and(|v| !v.is_empty()),
        matches!(std::env::var("FORCE_COLOR"), Ok(v) if !v.is_empty() && v != "0"),
        std::env::var("TERM").ok().as_deref(),
        std::env::var_os("RUST_LOG").is_some_and(|v| !v.is_empty()),
        enable_virtual_terminal(stderr_tty, stdout_tty),
    )
}

#[cfg(windows)]
extern "system" {
    fn GetStdHandle(n_std_handle: i32) -> *mut std::ffi::c_void;
    fn GetConsoleMode(handle: *mut std::ffi::c_void, mode: *mut u32) -> i32;
    fn SetConsoleMode(handle: *mut std::ffi::c_void, mode: u32) -> i32;
    fn SetConsoleOutputCP(code_page: u32) -> i32;
}

#[cfg(windows)]
fn enable_virtual_terminal(stderr_tty: bool, stdout_tty: bool) -> bool {
    if !stderr_tty && !stdout_tty {
        return false;
    }
    unsafe {
        let _ = SetConsoleOutputCP(65001);
        let mut any = false;
        let handles = [(stderr_tty, -12), (stdout_tty, -11)];
        handles
            .into_iter()
            .filter(|(tty, _)| *tty)
            .for_each(|(_, handle_id)| {
                let handle = GetStdHandle(handle_id);
                if !handle.is_null() {
                    let mut mode = 0u32;
                    let ok = GetConsoleMode(handle, &mut mode) != 0;
                    any |= ok && SetConsoleMode(handle, mode | 0x0004) != 0;
                }
            });
        any
    }
}

#[cfg(not(windows))]
fn enable_virtual_terminal(_stderr_tty: bool, _stdout_tty: bool) -> bool {
    true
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
            _ => {}
        }
    }
    let first = target.split("::").next().unwrap_or("");
    let end = first
        .char_indices()
        .nth(6)
        .map_or(first.len(), |(idx, _)| idx);
    &first[..end]
}

#[derive(Default)]
struct FieldPrinter {
    message: String,
    fields: Vec<String>,
}

impl tracing::field::Visit for FieldPrinter {
    fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn std::fmt::Debug) {
        match field.name() {
            "message" => self.message = format!("{value:?}").trim_matches('"').to_string(),
            _ => self.fields.push(format!("{}={value:?}", field.name())),
        }
    }
}

fn plain_body(message: &str, fields: &[String]) -> String {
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
        let mut printer = FieldPrinter::default();
        event.record(&mut printer);
        let level = *event.metadata().level();
        let level_padded = format!("{level:<5}");
        let target = format!("{:<6}", short_target(event.metadata().target()));
        let secs = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let day = secs % 86_400;
        let time_raw = format!("{:02}:{:02}:{:02}", day / 3600, (day % 3600) / 60, day % 60);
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

#[derive(Debug, Clone)]
pub struct StartupCard {
    pub version: &'static str,
    pub ready_secs: f64,
    pub model_label: String,
    pub profile_tag: String,
    pub n_layers: usize,
    pub lora_label: String,
    pub kv_ctx: usize,
    pub max_slots: usize,
    pub swa_kv_type: String,
    pub drafter_label: String,
    pub vision_label: String,
    pub snap_mib: usize,
    pub ram_kv_mib: usize,
    pub disk_kv_gib: Option<u64>,
    pub vram_weights_gib: f64,
    pub vram_kv_gib: f64,
    pub vram_other_gib: f64,
    pub vram_used_gib: f64,
    pub vram_total_gib: f64,
    pub listen_addr: String,
    pub alias: String,
    pub auth_enabled: bool,
}

fn clean(v: f64) -> f64 {
    if v.is_finite() {
        v.clamp(0.0, f64::MAX)
    } else {
        0.0
    }
}

fn fmt_int(n: usize) -> String {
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

fn truncate_visible(s: &str, max: usize) -> String {
    match (s.chars().count() > max, max > 3) {
        (true, true) => format!("{}...", s.chars().take(max - 3).collect::<String>()),
        (true, false) => s.chars().take(max).collect(),
        _ => s.to_string(),
    }
}

pub(crate) fn vram_bar_cells(weights: f64, kv: f64, other: f64, total: f64) -> [usize; 4] {
    let total = clean(total);
    if total <= 0.0 {
        return [0, 0, 0, 24];
    }
    let segs_in = [clean(weights), clean(kv), clean(other)];
    let sum: f64 = segs_in.iter().sum();
    let segs = [segs_in[0], segs_in[1], segs_in[2], (total - sum).max(0.0)];
    let mut cells = [0usize; 4];
    for (c, &seg) in cells.iter_mut().zip(segs.iter()) {
        *c = usize::from(seg > 0.0);
    }
    let remaining = 24usize.saturating_sub(cells.iter().sum());
    let denom = total.max(sum);
    let exact: Vec<f64> = segs
        .iter()
        .map(|v| v / denom * remaining as f64)
        .collect();
    let mut extra: Vec<usize> = exact.iter().map(|v| v.floor() as usize).collect();
    // Only distribute rounding remainders to active (seg > 0.0) segments so a
    // zero-sized segment never gets a phantom cell.
    let mut order: Vec<usize> = (0..4).filter(|&i| segs[i] > 0.0).collect();
    order.sort_by_key(|&i| (exact[i].fract() * 1_000_000.0) as i64);
    let left = remaining.saturating_sub(extra.iter().sum());
    for &idx in order.iter().rev().take(left) {
        extra[idx] += 1;
    }
    for (c, &e) in cells.iter_mut().zip(extra.iter()) {
        *c += e;
    }
    cells
}

#[rustfmt::skip]
const CHEVRONS: [[&str; 5]; 2] = [
    ["#=+: .", "##=+: .", "###=+: .", "##=+: .", "#=+: ."],
    ["█▓▒░ ·", "██▓▒░ ·", "███▓▒░ ·", "██▓▒░ ·", "█▓▒░ ·"],
];

fn paint_chevron(s: &str, color: bool) -> String {
    if !color {
        return s.to_string();
    }
    s.chars()
        .map(|ch| match ch {
            '█' | '#' => format!("{WHITE_GOLD}{ch}{RESET}"),
            '▓' | '=' => format!("{GOLD}{ch}{RESET}"),
            '▒' | '+' => format!("{AMBER}{ch}{RESET}"),
            '░' | ':' => format!("{EMBER}{ch}{RESET}"),
            '·' | '.' => format!("{DIM_GRAY}{ch}{RESET}"),
            _ => ch.to_string(),
        })
        .collect()
}

fn chevron_left(idx: usize, unicode: bool, color: bool) -> String {
    let row = CHEVRONS[unicode as usize][idx.min(4)];
    let mut out = paint_chevron(row, color);
    out.push_str(&" ".repeat(11usize.saturating_sub(row.chars().count())));
    out
}

fn render_bar(cells: [usize; 4], glyphs: [&str; 4], color: bool) -> String {
    let cols = [AMBER, KV_BLUE, OTHER_ORANGE, FREE_DARK];
    let mut out = String::new();
    for ((col, n), glyph) in cols.iter().zip(cells).zip(glyphs) {
        if n == 0 {
            continue;
        }
        let (pre, post) = if color { (*col, RESET) } else { ("", "") };
        out.push_str(pre);
        out.push_str(&glyph.repeat(n));
        out.push_str(post);
    }
    out
}

fn render_legend(
    w: f64,
    k: f64,
    o: f64,
    free: f64,
    glyphs: [&str; 4],
    color: bool,
) -> String {
    let [g0, g1, g2, g3] = glyphs;
    let plain = format!("{g0} wt {w:.1}  {g1} kv {k:.1}  {g2} other {o:.1}  {g3} free {free:.1} GiB");
    if !color || plain.chars().count() > 58 {
        return truncate_visible(&plain, 58);
    }
    format!(
        "{AMBER}{g0}{RESET} {MUTED}wt {w:.1}{RESET}  {KV_BLUE}{g1}{RESET} {MUTED}kv {k:.1}{RESET}  {OTHER_ORANGE}{g2}{RESET} {MUTED}other {o:.1}{RESET}  {FREE_DARK}{g3}{RESET} {MUTED}free {free:.1} GiB{RESET}"
    )
}

pub(crate) fn render_ready_card(card: &StartupCard, color: bool, unicode: bool) -> String {
    let sep = if unicode { " · " } else { " | " };
    let glyphs = GLYPHS[unicode as usize];
    let (version, ready_secs) = (card.version, clean(card.ready_secs));
    let (drafter_label, vision_label) = (&card.drafter_label, &card.vision_label);
    let (kv_ctx, max_slots, swa_kv_type) = (card.kv_ctx, card.max_slots, &card.swa_kv_type);
    let (snap_mib, ram_kv_mib) = (card.snap_mib, card.ram_kv_mib);
    let (listen_addr, alias) = (&card.listen_addr, &card.alias);
    let w = clean(card.vram_weights_gib);
    let k = clean(card.vram_kv_gib);
    let o = clean(card.vram_other_gib);
    let used = clean(card.vram_used_gib);
    let total = clean(card.vram_total_gib);
    let free = (total - used).max(0.0);

    let header_plain = format!("glimmer-forge v{version}   ready in {ready_secs:.1}s");
    let header = if color && header_plain.chars().count() <= 66 {
        format!(
            "\x1b[1;38;2;249;250;251mglimmer{RESET}\x1b[1;38;2;251;191;36m-forge{RESET} {AMBER}v{version}{RESET}{MUTED}   ready in {ready_secs:.1}s{RESET}"
        )
    } else {
        truncate_visible(&header_plain, 66)
    };
    let mut lines = vec![format!("{}{}", chevron_left(0, unicode, color), header)];

    let push_row = |lines: &mut Vec<String>,
                    left: String,
                    key: &str,
                    value: String,
                    already_bounded_ansi: bool| {
        let (pre, post) = if color { (MUTED, RESET) } else { ("", "") };
        let val = if already_bounded_ansi {
            value
        } else {
            truncate_visible(&value, 58)
        };
        lines.push(format!("{left}{pre}{key:<8}{post} {val}"));
    };

    let lora = if card.lora_label.is_empty() || card.lora_label == "none" {
        String::new()
    } else {
        format!("{sep}lora {}", card.lora_label)
    };
    let model = format!(
        "{}{sep}{}{sep}{}L{lora}",
        card.model_label, card.profile_tag, card.n_layers
    );
    push_row(&mut lines, chevron_left(1, unicode, color), "model", model, false);

    let kv = format!("{} tok{sep}{max_slots} slots{sep}swa {swa_kv_type}", fmt_int(kv_ctx));
    push_row(&mut lines, chevron_left(2, unicode, color), "kv pool", kv, false);

    let drafter = format!("{drafter_label}{sep}vision {vision_label}");
    push_row(&mut lines, chevron_left(3, unicode, color), "drafter", drafter, false);

    let disk = card
        .disk_kv_gib
        .map_or("none".to_string(), |g| format!("{g} GiB"));
    let cache = format!("snap {snap_mib} MiB{sep}ram {ram_kv_mib} MiB{sep}disk {disk}");
    push_row(&mut lines, chevron_left(4, unicode, color), "cache", cache, false);

    // `bar` is always 24 visible chars; bound only the plain suffix (33 chars).
    let suffix = truncate_visible(&format!("{used:.1}/{total:.1} GiB ({free:.1} free)"), 33);
    let bar = render_bar(vram_bar_cells(w, k, o, total), glyphs, color);
    push_row(&mut lines, " ".repeat(11), "vram", format!("{bar} {suffix}"), true);

    lines.push(format!(
        "{}{}",
        " ".repeat(20),
        render_legend(w, k, o, free, glyphs, color)
    ));

    let mut listen = format!("http://{listen_addr}{sep}{alias}");
    if card.auth_enabled {
        listen.push_str(&format!("{sep}auth"));
    }
    push_row(&mut lines, " ".repeat(11), "listen", listen, false);

    lines.join("\n")
}

pub fn print_ready_card(card: &StartupCard) {
    let c = caps();
    eprintln!("{}", render_ready_card(card, c.stderr_color, c.unicode));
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

    macro_rules! card {
        ($($field:ident: $value:expr),* $(,)?) => { StartupCard { $($field: $value),* } };
    }

    fn sample_card() -> StartupCard {
        card! {
            version: "0.3.10",
            ready_secs: 1.2,
            model_label: "Glimmer-1.5-30B-InQ4TC-very-long-model-name".into(),
            profile_tag: "Profile 2 MixedIq".into(),
            n_layers: 32,
            lora_label: "my-lora-adapter".into(),
            kv_ctx: 1_048_576,
            max_slots: 8,
            swa_kv_type: "q8_0".into(),
            drafter_label: "DFlash-2".into(),
            vision_label: "ViT-G/14".into(),
            snap_mib: 512,
            ram_kv_mib: 4096,
            disk_kv_gib: Some(42),
            vram_weights_gib: 18.5,
            vram_kv_gib: 4.2,
            vram_other_gib: 1.3,
            vram_used_gib: 24.0,
            vram_total_gib: 24.0,
            listen_addr: "127.0.0.1:8080".into(),
            alias: "a-very-long-alias-that-should-be-truncated-gracefully-without-breaking".into(),
            auth_enabled: true,
        }
    }

    fn realistic_card() -> StartupCard {
        card! {
            version: "0.3.10",
            ready_secs: 8.4,
            model_label: "muse-glimmer-1.5-UD-Q4_K_XL.gguf".into(),
            profile_tag: "P2".into(),
            n_layers: 52,
            lora_label: String::new(),
            kv_ctx: 524_288,
            max_slots: 2,
            swa_kv_type: "q4_1".into(),
            drafter_label: "DFlash-2 (2 slots)".into(),
            vision_label: "parked (842 MiB RAM)".into(),
            snap_mib: 6144,
            ram_kv_mib: 16384,
            disk_kv_gib: Some(64),
            vram_weights_gib: 18.1,
            vram_kv_gib: 2.3,
            vram_other_gib: 2.5,
            vram_used_gib: 22.9,
            vram_total_gib: 24.0,
            listen_addr: "127.0.0.1:18020".into(),
            alias: "muse-glimmer-1.5".into(),
            auth_enabled: false,
        }
    }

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

    #[test]
    fn term_caps_precedence() {
        assert!(!detect_caps(true, true, true, true, Some("xterm"), false, true).stderr_color);
        let c = detect_caps(false, false, false, true, Some("xterm"), false, true);
        assert!(c.stderr_color && c.stdout_color && !c.unicode);
        let c = detect_caps(true, true, false, true, Some("dumb"), false, true);
        assert!(!c.stderr_color && !c.stdout_color && !c.unicode);
        // stderr TTY with piped stdout MUST keep unicode + stderr_color true!
        let c = detect_caps(true, false, false, false, Some("xterm-256color"), true, true);
        assert!(c.stderr_color && !c.stdout_color && c.unicode && c.rust_log_set);
        // piped stderr with stdout TTY MUST keep unicode false!
        let c = detect_caps(false, true, false, false, Some("xterm-256color"), false, true);
        assert!(!c.stderr_color && c.stdout_color && !c.unicode);
        let c = detect_caps(true, true, false, false, Some("xterm"), false, false);
        assert!(!c.stderr_color && !c.stdout_color && !c.unicode);
    }

    #[test]
    fn vram_bar_exact_width_and_rounding() {
        for (w, k, o, t) in [
            (24.0, 0.0, 0.0, 24.0),
            (18.5, 4.2, 1.3, 24.0),
            (0.0, 0.0, 0.0, 24.0),
            (0.0, 0.0, 0.0, 0.0),
            (0.01, 0.0, 0.0, 24.0),
            (30.0, 30.0, 30.0, 24.0),
        ] {
            let cells = vram_bar_cells(w, k, o, t);
            assert_eq!(cells.iter().sum::<usize>(), 24, "case {w} {k} {o} {t}");
            if t > 0.0 {
                let segs = [w, k, o, (t - w - k - o).max(0.0)];
                for (&seg, &n) in segs.iter().zip(cells.iter()) {
                    assert!(seg == 0.0 || n >= 1, "case {w} {k} {o} {t}");
                    assert!(seg > 0.0 || n == 0, "case {w} {k} {o} {t}");
                }
            }
        }
        assert_eq!(vram_bar_cells(24.0, 0.0, 0.0, 24.0), [24, 0, 0, 0]);
        assert_eq!(vram_bar_cells(0.0, 0.0, 0.0, 24.0), [0, 0, 0, 24]);
        assert_eq!(vram_bar_cells(0.0, 0.0, 0.0, 0.0), [0, 0, 0, 24]);
        assert_eq!(vram_bar_cells(30.0, 30.0, 30.0, 24.0)[3], 0);
    }

    #[test]
    fn ready_card_max_width_78_and_ascii_clean() {
        let card = sample_card();
        for (color, unicode) in [(true, true), (false, false), (true, false), (false, true)] {
            let rendered = render_ready_card(&card, color, unicode);
            assert_eq!(rendered.lines().count(), 8);
            for line in rendered.lines() {
                assert!(strip_ansi(line).chars().count() <= 78, "line >78: {line}");
                if color {
                    assert!(
                        !line.contains("\x1b[") || line.ends_with(RESET) || line.contains(RESET),
                        "unclosed ANSI escape: {line}"
                    );
                }
            }
        }
        let ascii = render_ready_card(&card, false, false);
        assert!(!ascii.contains("\x1b["));
        assert!(ascii.bytes().all(|b| b < 128), "non-ASCII in ASCII card");
        assert!(ascii.lines().next().unwrap().contains("#=+: ."));
        let ascii_color = render_ready_card(&card, true, false);
        assert!(ascii_color.contains("wt 18.5"), "legend must not color decimal dots");
        let uni_color = render_ready_card(&card, true, true);
        let first = uni_color.lines().next().unwrap();
        assert!(strip_ansi(first).contains("█▓▒░ ·"));
        // Verify bar line keeps RESET intact and never slices ANSI mid-escape.
        let vram_line = uni_color.lines().nth(5).unwrap();
        assert!(vram_line.contains("24.0/24.0 GiB (0.0 free)"));
        assert!(vram_line.matches(RESET).count() >= 4);
    }

    #[test]
    fn ready_card_omits_empty_or_none_lora() {
        let mut card = realistic_card();
        let model_row = |c: &StartupCard| {
            render_ready_card(c, false, true)
                .lines()
                .nth(1)
                .unwrap()
                .to_string()
        };
        assert!(!model_row(&card).contains("lora"));
        card.lora_label = "none".into();
        let row = model_row(&card);
        assert!(!row.contains("lora"));
        assert!(!row.split("model").nth(1).unwrap().contains("·  "));
    }

    #[test]
    fn ready_card_preview() {
        let card = realistic_card();
        let uni_plain = render_ready_card(&card, false, true);
        let ascii_plain = render_ready_card(&card, false, false);
        let uni_color = render_ready_card(&card, true, true);
        assert_eq!(strip_ansi(&uni_color), uni_plain);
        println!("--- UNICODE (ANSI-stripped) ---\n{uni_plain}\n--- ASCII (plain) ---\n{ascii_plain}");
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
        ] {
            assert_eq!(short_target(input), want, "{input}");
        }
        assert!(short_target("unknown_module::x").len() <= 6);
        assert!(short_target("").is_empty());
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
}
