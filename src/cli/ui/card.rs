//! Ready Card rendering: dynamic terminal width, split vision row,
//! and a VRAM bar sized from the remaining column budget.

use super::{
    caps, clean, clamp_terminal_width, fmt_int, startup_clear, terminal_width, truncate_visible,
    AMBER, DIM_GRAY, EMBER, FREE_DARK, GLYPHS, GOLD, KV_BLUE, MUTED, OTHER_ORANGE, RESET, TermCaps,
    WHITE_GOLD,
};

/// Format a MiB count compactly: `< 1024` stays in MiB, else one-decimal GiB.
pub fn format_mib_compact(mib: u64) -> String {
    if mib < 1024 {
        format!("{mib} MiB")
    } else {
        format!("{:.1} GiB", mib as f64 / 1024.0)
    }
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

/// Alias for [`StartupCard`]; the `vision_label: String` field is the
/// single source of truth shared with `serve.rs`'s struct literal.
pub type ReadyCard = StartupCard;

/// Chevron gutter: glyph (7 cells) + one space. Keys are padded to 7
/// (`drafter`, `kv pool`), so a row prefix is 8 + 7 + 1 = 16 columns and
/// the value budget at the 68-column floor is 52 — enough for the longest
/// typical drafter label without clipping.
const GUTTER: usize = 8;
const KEY_WIDTH: usize = 7;

pub(crate) fn vram_bar_cells(weights: f64, kv: f64, other: f64, total: f64) -> [usize; 4] {
    vram_bar_cells_width(weights, kv, other, total, 24)
}

pub(crate) fn vram_bar_cells_width(
    weights: f64,
    kv: f64,
    other: f64,
    total: f64,
    width: usize,
) -> [usize; 4] {
    let total = clean(total);
    if width == 0 {
        return [0, 0, 0, 0];
    }
    if total <= 0.0 {
        return [0, 0, 0, width];
    }
    let segs_in = [clean(weights), clean(kv), clean(other)];
    let sum: f64 = segs_in.iter().sum();
    let segs = [segs_in[0], segs_in[1], segs_in[2], (total - sum).max(0.0)];
    let active: Vec<usize> = (0..4).filter(|&i| segs[i] > 0.0).collect();
    if width <= active.len() {
        let mut cells = [0usize; 4];
        for &idx in active.iter().take(width) {
            cells[idx] = 1;
        }
        return cells;
    }
    let mut cells = [0usize; 4];
    for &idx in &active {
        cells[idx] = 1;
    }
    let remaining = width.saturating_sub(cells.iter().sum());
    let denom = total.max(sum);
    let exact: Vec<f64> = segs.iter().map(|v| v / denom * remaining as f64).collect();
    let mut extra: Vec<usize> = exact.iter().map(|v| v.floor() as usize).collect();
    let mut order = active;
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
    ["#=+: .", "##=+: .", "###=+:.", "##=+: .", "#=+: ."],
    ["█▓▒░ ·", "██▓▒░ ·", "███▓▒░·", "██▓▒░ ·", "█▓▒░ ·"],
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
    let Some(row) = CHEVRONS[unicode as usize].get(idx) else {
        return " ".repeat(GUTTER);
    };
    let mut out = paint_chevron(row, color);
    out.push_str(&" ".repeat(GUTTER.saturating_sub(row.chars().count())));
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
    budget: usize,
) -> String {
    let [g0, g1, g2, g3] = glyphs;
    let wide = format!("{g0} wt {w:.1}   {g1} kv {k:.1}   {g2} other {o:.1}   {g3} free {free:.1} GiB");
    let (gap, plain) = if wide.chars().count() <= budget {
        ("   ", wide)
    } else {
        ("  ", format!("{g0} wt {w:.1}  {g1} kv {k:.1}  {g2} other {o:.1}  {g3} free {free:.1} GiB"))
    };
    if !color || plain.chars().count() > budget {
        return truncate_visible(&plain, budget);
    }
    format!(
        "{AMBER}{g0}{RESET} {MUTED}wt {w:.1}{RESET}{gap}{KV_BLUE}{g1}{RESET} {MUTED}kv {k:.1}{RESET}{gap}{OTHER_ORANGE}{g2}{RESET} {MUTED}other {o:.1}{RESET}{gap}{FREE_DARK}{g3}{RESET} {MUTED}free {free:.1} GiB{RESET}"
    )
}

fn render_ready_card_flags(card: &StartupCard, color: bool, unicode: bool, width: usize) -> String {
    let width = clamp_terminal_width(width);
    let value_budget = width.saturating_sub(GUTTER + KEY_WIDTH + 1);
    let sep = if unicode { " · " } else { " | " };
    let glyphs = GLYPHS[unicode as usize];
    let (version, ready_secs) = (card.version, clean(card.ready_secs));
    let (drafter_label, vision_label) = (&card.drafter_label, &card.vision_label);
    let (kv_ctx, max_slots, swa_kv_type) = (card.kv_ctx, card.max_slots, &card.swa_kv_type);
    let (listen_addr, alias) = (&card.listen_addr, &card.alias);
    let w = clean(card.vram_weights_gib);
    let k = clean(card.vram_kv_gib);
    let o = clean(card.vram_other_gib);
    let used = clean(card.vram_used_gib);
    let total = clean(card.vram_total_gib);
    let free = (total - used).max(0.0);

    let header_budget = width.saturating_sub(GUTTER);
    let header_plain = format!("glimmer-forge v{version}   ready in {ready_secs:.1}s");
    let header = if color && header_plain.chars().count() <= header_budget {
        format!(
            "\x1b[1;38;2;249;250;251mglimmer{RESET}\x1b[1;38;2;251;191;36m-forge{RESET} {AMBER}v{version}{RESET}{MUTED}   ready in {ready_secs:.1}s{RESET}"
        )
    } else {
        truncate_visible(&header_plain, header_budget)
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
            truncate_visible(&value, value_budget)
        };
        lines.push(format!("{left}{pre}{key:<KEY_WIDTH$}{post} {val}", KEY_WIDTH = KEY_WIDTH));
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

    // Drafter alone: the vision label gets its own row below, so a long
    // drafter filename can never crowd vision off the card.
    push_row(
        &mut lines,
        chevron_left(3, unicode, color),
        "drafter",
        drafter_label.clone(),
        false,
    );

    if !vision_label.trim().is_empty() {
        push_row(
            &mut lines,
            chevron_left(4, unicode, color),
            "vision",
            vision_label.clone(),
            false,
        );
    }

    let tier = |mib: u64| if mib == 0 { "off".to_string() } else { format_mib_compact(mib) };
    let disk = card.disk_kv_gib.filter(|&g| g > 0).map_or_else(|| "off".into(), |g| format_mib_compact(g * 1024));
    let cache = format!("snap {}{sep}ram {}{sep}disk {disk}", tier(card.snap_mib as u64), tier(card.ram_kv_mib as u64));
    push_row(&mut lines, " ".repeat(GUTTER), "cache", cache, false);

    // VRAM: the bar takes whatever column budget remains after the numeric
    // suffix, so 8 GiB and 192 GiB suffixes both fit at every width.
    let suffix_plain = format!("{used:.1}/{total:.1} GiB ({free:.1} free)");
    let mut bar_width = value_budget
        .saturating_sub(1 + suffix_plain.chars().count())
        .max(8);
    let suffix = if bar_width > value_budget.saturating_sub(9) {
        // Suffix was too long to leave even a minimal bar: shrink it.
        truncate_visible(&suffix_plain, value_budget.saturating_sub(9))
    } else {
        suffix_plain
    };
    if suffix.chars().count() + 1 + bar_width > value_budget {
        bar_width = value_budget.saturating_sub(1 + suffix.chars().count()).max(1);
    }
    let bar = render_bar(
        vram_bar_cells_width(w, k, o, total, bar_width),
        glyphs,
        color,
    );
    push_row(
        &mut lines,
        " ".repeat(GUTTER),
        "vram",
        format!("{bar} {suffix}"),
        true,
    );

    lines.push(format!(
        "{}{}",
        " ".repeat(GUTTER + KEY_WIDTH + 1),
        render_legend(w, k, o, free, glyphs, color, value_budget)
    ));

    let mut listen = format!("http://{listen_addr}{sep}{alias}");
    if card.auth_enabled {
        listen.push_str(&format!("{sep}auth"));
    }
    push_row(&mut lines, " ".repeat(GUTTER), "listen", listen, false);

    lines.join("\n")
}

pub fn render_ready_card(card: &StartupCard, color: bool, unicode: bool) -> String {
    render_ready_card_flags(card, color, unicode, super::DEFAULT_TERM_WIDTH)
}

pub fn render_ready_card_width(card: &StartupCard, caps: &TermCaps, width: usize) -> String {
    render_ready_card_flags(card, caps.stderr_color, caps.unicode, width)
}

pub fn print_ready_card(card: &StartupCard) {
    // `startup_clear` already ends a displayed progress line with a
    // newline; do not add a second leading one (double blank line).
    startup_clear();
    let c = caps();
    let width = terminal_width();
    eprintln!("{}\n", render_ready_card_width(card, &c, width));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cli::ui::TermCaps;

    macro_rules! card {
        ($($field:ident: $value:expr),* $(,)?) => { StartupCard { $($field: $value),* } };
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

    fn sample_card() -> StartupCard {
        card! {
            version: "0.3.10", ready_secs: 1.2,
            model_label: "Glimmer-1.5-30B-InQ4TC-very-long-model-name".into(),
            profile_tag: "Profile 2 MixedIq".into(), n_layers: 32, lora_label: "my-lora-adapter".into(),
            kv_ctx: 1_048_576, max_slots: 8, swa_kv_type: "q8_0".into(),
            drafter_label: "DFlash-2".into(), vision_label: "ViT-G/14".into(),
            snap_mib: 512, ram_kv_mib: 4096, disk_kv_gib: Some(42),
            vram_weights_gib: 18.5, vram_kv_gib: 4.2, vram_other_gib: 1.3, vram_used_gib: 24.0, vram_total_gib: 24.0,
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

    /// Typical P1/P2/P3 card with a long drafter name and parked vision.
    fn gpu_card(total: f64, weights: f64, kv: f64, other: f64, used: f64) -> StartupCard {
        card! {
            version: "0.3.10",
            ready_secs: 8.4,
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
            ram_kv_mib: 16384,
            disk_kv_gib: Some(64),
            vram_weights_gib: weights,
            vram_kv_gib: kv,
            vram_other_gib: other,
            vram_used_gib: used,
            vram_total_gib: total,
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

    fn visible_width(s: &str) -> usize {
        strip_ansi(s).chars().count()
    }

    #[test]
    fn format_mib_compact_cases() {
        assert_eq!(format_mib_compact(0), "0 MiB");
        assert_eq!(format_mib_compact(512), "512 MiB");
        assert_eq!(format_mib_compact(1023), "1023 MiB");
        assert_eq!(format_mib_compact(1024), "1.0 GiB");
        assert_eq!(format_mib_compact(1536), "1.5 GiB");
        assert_eq!(format_mib_compact(4096), "4.0 GiB");
        assert_eq!(format_mib_compact(16384), "16.0 GiB");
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
        for width in [8usize, 20, 24, 37, 56, 84] {
            let cells = vram_bar_cells_width(18.5, 4.2, 1.3, 24.0, width);
            assert_eq!(cells.iter().sum::<usize>(), width, "width {width}");
            assert_eq!(vram_bar_cells_width(0.0, 0.0, 0.0, 24.0, width), [0, 0, 0, width]);
        }
        assert_eq!(vram_bar_cells_width(24.0, 0.0, 0.0, 24.0, 0), [0, 0, 0, 0]);
    }

    #[test]
    fn ready_card_max_width_78_and_ascii_clean() {
        let card = sample_card();
        for (color, unicode) in [(true, true), (false, false), (true, false), (false, true)] {
            let rendered = render_ready_card(&card, color, unicode);
            assert_eq!(rendered.lines().count(), 9, "header..listen + vision row");
            for line in rendered.lines() {
                assert!(visible_width(line) <= 78, "line >78: {line}");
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
        // VRAM row is index 6 after the split vision row.
        let vram_line = uni_color.lines().nth(6).unwrap();
        assert!(vram_line.contains("24.0/24.0 GiB (0.0 free)"));
        assert!(vram_line.matches(RESET).count() >= 4);
        // Cache sizes use the compact helper.
        let cache_row = strip_ansi(uni_color.lines().nth(5).unwrap());
        assert!(cache_row.contains("snap 512 MiB"), "{cache_row}");
        assert!(cache_row.contains("ram 4.0 GiB"), "{cache_row}");
        assert!(cache_row.contains("disk 42.0 GiB"), "{cache_row}");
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
    fn vision_row_is_dedicated_and_unclipped() {
        let mut card = realistic_card();
        card.drafter_label = "dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf (8 slots)".into();
        card.vision_label = "parked (1.5 GiB RAM)".into();
        for width in [68, 78, 100] {
            for (color, unicode) in [(true, true), (false, false)] {
                let rendered = render_ready_card_width(&card, &caps_for(color, unicode), width);
                let plain: Vec<String> =
                    rendered.lines().map(strip_ansi).collect();
                let drafter = plain.iter().find(|l| l.contains("drafter")).unwrap();
                let vision = plain.iter().find(|l| l.contains("vision")).unwrap();
                assert!(!drafter.contains("parked"), "vision leaked into drafter: {drafter}");
                assert!(!drafter.contains("vision"), "{drafter}");
                assert!(vision.contains("parked (1.5 GiB RAM)"), "{vision}");
                assert!(!vision.contains("..."), "{vision}");
                assert_eq!(plain.iter().position(|l| l == drafter).unwrap() + 1, plain.iter().position(|l| l == vision).unwrap(), "vision must directly follow drafter");
            }
        }
        // Empty vision label omits the row entirely.
        card.vision_label = String::new();
        assert_eq!(render_ready_card(&card, false, true).lines().count(), 8);
    }

    #[test]
    fn gpu_width_matrix_no_clip_and_exact_bar_sum() {
        let gpus: [(f64, f64, f64, f64, f64); 10] = [
            (8.0, 5.2, 1.0, 0.9, 7.1),
            (12.0, 8.4, 1.6, 1.0, 11.0),
            (16.0, 10.5, 2.0, 1.2, 13.7),
            (24.0, 18.1, 2.3, 2.5, 22.9),
            (32.0, 24.0, 3.2, 1.8, 29.0),
            (48.0, 35.0, 5.0, 3.0, 43.0),
            (80.0, 58.0, 8.0, 4.0, 70.0),
            (96.0, 68.0, 12.0, 8.5, 88.5),
            (141.0, 102.0, 18.0, 10.0, 130.0),
            (192.0, 122.0, 12.0, 8.3, 142.3),
        ];
        for (total, w, k, o, used) in gpus {
            let card = gpu_card(total, w, k, o, used);
            let free = total - used;
            let suffix = format!("{used:.1}/{total:.1} GiB ({free:.1} free)");
            for width in [68usize, 78, 100] {
                for (color, unicode) in [(true, true), (false, false), (true, false), (false, true)] {
                    let rendered = render_ready_card_width(&card, &caps_for(color, unicode), width);
                    for line in rendered.lines() {
                        assert!(visible_width(line) <= width, "GPU {total} width {width} color={color} unicode={unicode}: {line}");
                        // The ASCII free-segment glyph is '.', so the bar
                        // itself may legitimately contain runs of '.'.
                        if !strip_ansi(line).contains("vram") {
                            assert!(!line.contains("..."), "clip GPU {total} width {width}: {line}");
                        }
                    }
                    let plain: Vec<String> = rendered.lines().map(strip_ansi).collect();
                    let vram_line = plain.iter().find(|l| l.contains(&suffix)).unwrap_or_else(|| panic!("missing suffix {suffix} in {plain:?}"));
                    assert!(vram_line.contains("vram"), "{vram_line}");
                    let tokens: Vec<&str> = vram_line.split_whitespace().collect();
                    let bar_token = tokens[1];
                    let expected_bar = width - 16 - 1 - suffix.chars().count();
                    assert_eq!(bar_token.chars().count(), expected_bar, "bar width GPU {total} width {width}");
                    let cells = vram_bar_cells_width(w, k, o, total, expected_bar);
                    assert_eq!(cells.iter().sum::<usize>(), expected_bar);
                    let glyphs = GLYPHS[unicode as usize];
                    for (&g, &n) in glyphs.iter().zip(cells.iter()) {
                        assert_eq!(bar_token.chars().filter(|c| *c == g.chars().next().unwrap()).count(), n, "glyph {g} GPU {total} width {width}");
                    }
                    let cache = plain.iter().find(|l| l.contains("cache")).unwrap();
                    assert!(cache.contains("snap 4.0 GiB"), "{cache}");
                    assert!(cache.contains("ram 16.0 GiB"), "{cache}");
                }
            }
        }
    }

    #[test]
    fn profile_tags_p1_p2_p3_do_not_clip() {
        for profile in ["P1", "P2", "P3"] {
            let mut card = gpu_card(24.0, 18.1, 2.3, 2.5, 22.9);
            card.profile_tag = profile.into();
            for width in [68usize, 78, 100] {
                let rendered = render_ready_card_width(&card, &caps_for(false, true), width);
                let model = strip_ansi(rendered.lines().nth(1).unwrap());
                assert!(model.contains(profile), "{model}");
                assert!(!model.contains("..."), "{model}");
            }
        }
    }

    #[test]
    fn render_ready_card_width_clamps_out_of_range() {
        let card = gpu_card(24.0, 18.1, 2.3, 2.5, 22.9);
        for (given, effective) in [(10usize, 68), (200, 104), (78, 78)] {
            let rendered = render_ready_card_width(&card, &caps_for(false, true), given);
            for line in rendered.lines() {
                assert!(visible_width(line) <= effective, "given {given}: {line}");
            }
        }
    }

    #[test]
    fn chevron_symmetry_cache_off_and_legend_spacing() {
        let mut card = gpu_card(24.0, 14.3, 4.4, 3.0, 21.7);
        card.ram_kv_mib = 0;
        card.disk_kv_gib = None;
        let plain: Vec<String> = render_ready_card_width(&card, &caps_for(false, true), 78)
            .lines().map(strip_ansi).collect();
        let widths = [1, 2, 3, 2, 1];
        for (i, &n) in widths.iter().enumerate() {
            assert_eq!(plain[i].chars().take_while(|&c| c == '█').count(), n, "row {i}: {}", plain[i]);
        }
        assert!(plain[5].starts_with("        cache"), "row 5 gutter: {}", plain[5]);
        assert!(plain[5].contains("snap 4.0 GiB · ram off · disk off"), "{}", plain[5]);
        assert!(plain[7].contains("█ wt 14.3   ▓ kv 4.4   ▒ other 3.0   · free 2.3 GiB"), "{}", plain[7]);
        card.snap_mib = 0;
        let off_line = strip_ansi(render_ready_card(&card, false, true).lines().nth(5).unwrap());
        assert!(off_line.contains("snap off · ram off · disk off"), "{off_line}");
    }

    #[test]
    fn ready_card_color_paints_chevrons_not_monochrome() {
        let card = realistic_card();
        // Colored unicode: first row carries per-char ANSI paint and the
        // block chevron, stripping back to the plain unicode row.
        let uni_color = render_ready_card(&card, true, true);
        let first = uni_color.lines().next().unwrap();
        assert!(first.contains(WHITE_GOLD) && first.contains(GOLD) && first.contains(RESET), "{first:?}");
        assert_eq!(strip_ansi(first), render_ready_card(&card, false, true).lines().next().unwrap());
        assert!(strip_ansi(first).contains("█▓▒░ ·"), "{first:?}");
        // Colored ASCII: same paint, ASCII chevron glyphs.
        let ascii_color = render_ready_card(&card, true, false);
        let first_ascii = ascii_color.lines().next().unwrap();
        assert!(first_ascii.contains(WHITE_GOLD), "{first_ascii:?}");
        assert!(strip_ansi(first_ascii).contains("#=+: ."), "{first_ascii:?}");
        assert!(!strip_ansi(first_ascii).contains('█'));
        // Plain: zero ANSI, ASCII glyphs.
        let plain = render_ready_card(&card, false, false);
        assert!(!plain.contains('\x1b'), "{plain:?}");
    }

    #[test]
    fn ready_card_preview() {
        let card = realistic_card();
        let uni_plain = render_ready_card(&card, false, true);
        let uni_color = render_ready_card(&card, true, true);
        assert_eq!(strip_ansi(&uni_color), uni_plain);
    }
}
