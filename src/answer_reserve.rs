//! Thinking answer-reserve policy, validation, and forced-close planning.

use crate::chat::MuseControlIds;
use crate::tokenizer::Tokenizer;

/// Canonical Muse close for a reasoning segment that hit its token budget:
/// close `to=self`, then open the `to=user` answer segment.
pub const MUSE_REASONING_CLOSE: &str = "<|eom|><|start|>assistant to=user<|message|>";

/// Floor for the `auto` reserve formula.
pub const AUTO_RESERVE_FLOOR: usize = 512;

/// Minimum output cap for `auto` reserve. Below this cap, the reserve leaves
/// at most `cap/2` reasoning tokens, which is inside the speculative
/// forced-close window (`SPEC_MAX_BURST` = 64): routing the whole short
/// request to plain decode from token 0 costs ~2.4x single-stream decode
/// throughput (e.g. the 64-token gate ladder). Long-thinking requests at
/// cap >= 256 keep the reserve; explicit `Fixed(N)` is still honored at any cap.
pub const AUTO_RESERVE_MIN_CAP: usize = 256;

/// Parsed `--thinking-answer-reserve` / `GLIMMER_THINKING_ANSWER_RESERVE`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ReservePolicy {
    /// `min(max(512, cap / 4), cap / 2)` for `cap >= 256`; disabled below
    /// `AUTO_RESERVE_MIN_CAP` or when the reserve cannot fit.
    #[default]
    Auto,
    /// Exact output-token reserve; `0` disables the reserve.
    Fixed(usize),
}

/// Parse `--thinking-answer-reserve`: `auto`, `0` (disabled), or a token count.
pub fn parse_thinking_answer_reserve(raw: &str) -> Result<ReservePolicy, String> {
    let raw = raw.trim();
    if raw.eq_ignore_ascii_case("auto") {
        return Ok(ReservePolicy::Auto);
    }
    raw.parse::<usize>().map(ReservePolicy::Fixed).map_err(|_| {
        format!(
            "invalid thinking_answer_reserve '{}': expected 'auto' or a non-negative integer",
            raw
        )
    })
}

/// `auto` reserve: `min(max(512, cap / 4), cap / 2)` counted output tokens
/// for `cap >= AUTO_RESERVE_MIN_CAP`; `0` (disabled) below that threshold.
pub fn auto_answer_reserve(cap: usize) -> usize {
    if cap < AUTO_RESERVE_MIN_CAP {
        return 0;
    }
    (cap / 4).max(AUTO_RESERVE_FLOOR).min(cap / 2)
}

/// Target reserve for `policy` at output cap `cap` (before feasibility check).
pub fn desired_answer_reserve(policy: ReservePolicy, cap: usize) -> usize {
    match policy {
        ReservePolicy::Auto => auto_answer_reserve(cap),
        ReservePolicy::Fixed(n) => n,
    }
}

/// Result of checking whether a reserve fits an output cap.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReservePlanError {
    /// Client-request-facing infeasible fixed reserve (HTTP 400).
    InvalidRequest(String),
    /// Server/model incompatibility such as missing Muse control tokens.
    Model(String),
}

impl std::fmt::Display for ReservePlanError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidRequest(s) | Self::Model(s) => f.write_str(s),
        }
    }
}

/// Validated reasoning-budget plan for one request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReasoningBudgetPlan {
    pub reserve_tokens: usize,
    pub counted_close_tokens: usize,
    pub reasoning_limit: usize,
    pub close_tokens: Vec<u32>,
}

impl ReasoningBudgetPlan {
    pub fn disabled() -> Self {
        Self {
            reserve_tokens: 0,
            counted_close_tokens: 0,
            reasoning_limit: 0,
            close_tokens: Vec::new(),
        }
    }

    #[cfg(test)]
    pub fn is_enabled(&self) -> bool {
        self.reasoning_limit > 0 && !self.close_tokens.is_empty()
    }
}

/// Validate that all required Muse control pieces exist, are marked special,
/// and decode to their canonical tag spellings.
pub fn validate_muse_control_ids(tok: &Tokenizer, ctrl: MuseControlIds) -> Result<(), String> {
    let checks = [
        ("start", ctrl.start, "<|start|>"),
        ("message", ctrl.message, "<|message|>"),
        ("eom", ctrl.eom, "<|eom|>"),
        ("eot", ctrl.eot, "<|eot|>"),
    ];
    for (name, id_opt, tag) in checks {
        let id = id_opt.ok_or_else(|| {
            format!(
                "tokenizer is missing required Muse control token {} ({}); answer reserve requires all four Muse control tokens as special tokens",
                name, tag
            )
        })?;
        let idx = id as usize;
        if idx >= tok.is_special.len() {
            return Err(format!(
                "Muse control token {} id {} ({}) is out of vocabulary range (vocab {})",
                name,
                id,
                tag,
                tok.is_special.len()
            ));
        }
        if !tok.is_special[idx] {
            return Err(format!(
                "Muse control token {} id {} ({}) is not a special/control token in this tokenizer",
                name, id, tag
            ));
        }
        if tok.piece_id(tag) != Some(id) || tok.decode_one(id) != tag {
            return Err(format!(
                "Muse control token {} id {} does not match piece {} in this tokenizer",
                name, id, tag
            ));
        }
    }
    Ok(())
}

/// Pure reserve fit check. Returns `Ok(Some(reasoning_limit))` when enabled,
/// `Ok(None)` when disabled (`Fixed(0)` or an infeasible `Auto`), or `Err`
/// when an explicit fixed reserve cannot fit `cap`.
///
/// `counted_close_tokens` is the number of injected close tokens that count
/// toward `completion_tokens` (`close.len() - 1`: the leading `<|eom|>` follows
/// the existing uncounted-eom convention). The plan requires at least one
/// reasoning token, so `cap >= reserve + counted_close_tokens + 1`.
pub fn plan_limit_from_close(
    cap: usize,
    policy: ReservePolicy,
    counted_close_tokens: usize,
) -> Result<Option<usize>, String> {
    let reserve = desired_answer_reserve(policy, cap);
    if reserve == 0 {
        return Ok(None);
    }
    let min_needed = reserve
        .checked_add(counted_close_tokens)
        .and_then(|v| v.checked_add(1));
    if min_needed.is_none_or(|needed| needed > cap) {
        return match policy {
            ReservePolicy::Auto => Ok(None),
            ReservePolicy::Fixed(r) => Err(format!(
                "thinking_answer_reserve {} is too large for output cap {}: needs at least {} tokens ({} reserve + {} close-header tokens + 1 reasoning token)",
                r,
                cap,
                reserve
                    .saturating_add(counted_close_tokens)
                    .saturating_add(1),
                reserve,
                counted_close_tokens
            )),
        };
    }
    let limit = cap
        .checked_sub(reserve)
        .and_then(|v| v.checked_sub(counted_close_tokens))
        .ok_or_else(|| {
            format!(
                "thinking_answer_reserve {} underflowed output cap {}",
                reserve, cap
            )
        })?;
    debug_assert!(limit >= 1);
    Ok(Some(limit))
}

/// Re-evaluate a request's planned close against the effective output cap
/// (`min(max_tokens, max_ctx - prompt_len)`) at admission time. Returns the
/// `(reasoning_limit, close_tokens)` pair to install on the active sequence.
pub fn effective_plan_for_request(
    max_tokens: usize,
    prompt_len: usize,
    max_ctx: usize,
    policy: ReservePolicy,
    planned_limit: usize,
    close_tokens: &[u32],
) -> Result<(usize, Vec<u32>), String> {
    if close_tokens.is_empty() {
        return Ok((0, Vec::new()));
    }
    let effective_cap = max_tokens.min(max_ctx.saturating_sub(prompt_len));
    if effective_cap == max_tokens {
        return Ok((planned_limit, close_tokens.to_vec()));
    }
    let counted_close = close_tokens.len().saturating_sub(1);
    match plan_limit_from_close(effective_cap, policy, counted_close) {
        Ok(Some(limit)) => Ok((limit, close_tokens.to_vec())),
        Ok(None) => Ok((0, Vec::new())),
        Err(msg) => Err(format!(
            "{} (effective output budget {} = min(max_tokens {}, remaining_ctx {}), request exceeds max_ctx {})",
            msg,
            effective_cap,
            max_tokens,
            max_ctx.saturating_sub(prompt_len),
            max_ctx
        )),
    }
}

/// Validate Muse control tokens + encoded close text and build the request's
/// reasoning budget plan for `cap` output tokens.
pub fn plan_reasoning_budget(
    tok: &Tokenizer,
    ctrl: MuseControlIds,
    cap: usize,
    policy: ReservePolicy,
) -> Result<ReasoningBudgetPlan, ReservePlanError> {
    validate_muse_control_ids(tok, ctrl).map_err(ReservePlanError::Model)?;
    if matches!(policy, ReservePolicy::Fixed(0)) {
        return Ok(ReasoningBudgetPlan::disabled());
    }
    let eom = ctrl.eom.ok_or_else(|| ReservePlanError::Model("missing eom id".into()))?;
    let start = ctrl.start.ok_or_else(|| ReservePlanError::Model("missing start id".into()))?;
    let message = ctrl.message.ok_or_else(|| ReservePlanError::Model("missing message id".into()))?;
    let close = tok.encode(MUSE_REASONING_CLOSE, false);
    if close.is_empty() {
        return Err(ReservePlanError::Model(
            "tokenizer encoded an empty reasoning close header".into(),
        ));
    }
    if close[0] != eom {
        return Err(ReservePlanError::Model(format!(
            "reasoning close header must start with <|eom|> id {}, got token id {}",
            eom, close[0]
        )));
    }
    let decoded = tok.decode(&close, false);
    if decoded != MUSE_REASONING_CLOSE {
        return Err(ReservePlanError::Model(format!(
            "tokenizer round-trip mismatch for reasoning close header: expected {:?}, got {:?}",
            MUSE_REASONING_CLOSE, decoded
        )));
    }
    let specials: Vec<u32> = close
        .iter()
        .copied()
        .filter(|&id| tok.is_special.get(id as usize).copied().unwrap_or(false))
        .collect();
    if specials != vec![eom, start, message] {
        return Err(ReservePlanError::Model(format!(
            "reasoning close header must contain special control tokens [eom={}, start={}, message={}] in order, got {:?}",
            eom, start, message, specials
        )));
    }
    // Only the leading <|eom|> is excluded from completion_tokens; header
    // BPE/start/message tokens count like ordinary generated tokens.
    let counted_close_tokens = close.len() - 1;
    let limit = plan_limit_from_close(cap, policy, counted_close_tokens)
        .map_err(ReservePlanError::InvalidRequest)?;
    match limit {
        Some(reasoning_limit) => Ok(ReasoningBudgetPlan {
            reserve_tokens: desired_answer_reserve(policy, cap),
            counted_close_tokens,
            reasoning_limit,
            close_tokens: close,
        }),
        None => Ok(ReasoningBudgetPlan::disabled()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chat::MuseControlIds;

    fn muse_like_tokenizer() -> (Tokenizer, MuseControlIds) {
        let tok = Tokenizer::from_test_pieces(&[
            ("<|eom|>", true),
            ("<|start|>", true),
            ("<|message|>", true),
            ("<|eot|>", true),
            ("assistantĠto=user", false),
            ("hello", false),
        ]);
        let ctrl = MuseControlIds::from_tokenizer(&tok);
        (tok, ctrl)
    }

    #[test]
    fn parser_transitions_and_boundaries() {
        assert_eq!(parse_thinking_answer_reserve("auto"), Ok(ReservePolicy::Auto));
        assert_eq!(parse_thinking_answer_reserve(" AUTO "), Ok(ReservePolicy::Auto));
        assert_eq!(parse_thinking_answer_reserve("0"), Ok(ReservePolicy::Fixed(0)));
        assert_eq!(parse_thinking_answer_reserve(" 4096 "), Ok(ReservePolicy::Fixed(4096)));
        assert_eq!(
            parse_thinking_answer_reserve("18446744073709551615"),
            Ok(ReservePolicy::Fixed(usize::MAX))
        );
        assert!(parse_thinking_answer_reserve("").is_err());
        assert!(parse_thinking_answer_reserve("-1").is_err());
        assert!(parse_thinking_answer_reserve("4096.0").is_err());
        assert!(parse_thinking_answer_reserve("18446744073709551616").is_err());
        assert!(parse_thinking_answer_reserve("bogus").is_err());
    }

    #[test]
    fn auto_formula_and_small_cap_rules() {
        assert_eq!(auto_answer_reserve(0), 0);
        assert_eq!(auto_answer_reserve(1), 0);
        assert_eq!(auto_answer_reserve(2), 0);
        // Auto is disabled below AUTO_RESERVE_MIN_CAP (256).
        for cap in [8, 32, 64, 91, 128, 255] {
            assert_eq!(auto_answer_reserve(cap), 0, "cap {cap}");
            assert_eq!(plan_limit_from_close(cap, ReservePolicy::Auto, 3), Ok(None));
        }
        assert_eq!(auto_answer_reserve(256), 128);
        assert_eq!(auto_answer_reserve(257), 128);
        assert_eq!(auto_answer_reserve(512), 256);
        assert_eq!(auto_answer_reserve(1023), 511);
        assert_eq!(auto_answer_reserve(1024), 512);
        assert_eq!(auto_answer_reserve(8192), 2048);
        assert_eq!(auto_answer_reserve(16384), 4096);
        // Live cap-256 auto case: reserve 128 + 5 counted close tokens leaves 123 reasoning tokens.
        assert_eq!(plan_limit_from_close(256, ReservePolicy::Auto, 5), Ok(Some(123)));
        assert_eq!(plan_limit_from_close(512, ReservePolicy::Auto, 5), Ok(Some(251)));
        assert_eq!(plan_limit_from_close(1024, ReservePolicy::Auto, 5), Ok(Some(507)));
        // Auto disables when the formula reserve + close + 1 reasoning token cannot fit.
        assert_eq!(plan_limit_from_close(256, ReservePolicy::Auto, 200), Ok(None));
    }

    #[test]
    fn fixed_reserve_is_exact_and_rejects_infeasible() {
        assert_eq!(plan_limit_from_close(8192, ReservePolicy::Fixed(4096), 3), Ok(Some(4093)));
        assert_eq!(plan_limit_from_close(8192, ReservePolicy::Fixed(0), 3), Ok(None));
        assert_eq!(plan_limit_from_close(100, ReservePolicy::Fixed(50), 3), Ok(Some(47)));
        assert!(plan_limit_from_close(100, ReservePolicy::Fixed(97), 3).is_err());
        assert!(plan_limit_from_close(100, ReservePolicy::Fixed(98), 3).is_err());
        assert!(plan_limit_from_close(100, ReservePolicy::Fixed(usize::MAX), 3).is_err());
    }

    #[test]
    fn plan_validates_close_token_ids_and_accounting() {
        let (tok, ctrl) = muse_like_tokenizer();
        let plan = plan_reasoning_budget(&tok, ctrl, 100, ReservePolicy::Fixed(50)).unwrap();
        assert_eq!(plan.close_tokens, vec![0, 1, 4, 2]);
        assert_eq!(plan.counted_close_tokens, 3);
        assert_eq!(plan.reasoning_limit, 47);
        // Reasoning limit + counted close leaves exactly the configured reserve.
        assert_eq!(plan.reasoning_limit + plan.counted_close_tokens, 50);
        assert_eq!(plan.reasoning_limit + plan.counted_close_tokens + plan.reserve_tokens, 100);
    }

    #[test]
    fn plan_rejects_missing_or_non_special_controls() {
        let (tok, ctrl) = muse_like_tokenizer();
        let mut missing = ctrl;
        missing.eom = None;
        assert!(matches!(
            plan_reasoning_budget(&tok, missing, 100, ReservePolicy::Fixed(10)),
            Err(ReservePlanError::Model(_))
        ));
        // Non-special control id.
        let bad_tok = Tokenizer::from_test_pieces(&[
            ("<|eom|>", false),
            ("<|start|>", true),
            ("<|message|>", true),
            ("<|eot|>", true),
        ]);
        let bad_ctrl = MuseControlIds::from_tokenizer(&bad_tok);
        assert!(matches!(
            plan_reasoning_budget(&bad_tok, bad_ctrl, 100, ReservePolicy::Fixed(10)),
            Err(ReservePlanError::Model(_))
        ));
        // Out-of-vocab fallback id.
        let ctrl_fallback = MuseControlIds::fallback();
        assert!(matches!(
            plan_reasoning_budget(&tok, ctrl_fallback, 100, ReservePolicy::Fixed(10)),
            Err(ReservePlanError::Model(_))
        ));
    }

    #[test]
    fn plan_rejects_close_order_and_text_mismatch() {
        // Missing header-piece vocabulary: encoded close cannot round-trip to
        // the canonical text.
        let tok = Tokenizer::from_test_pieces(&[
            ("<|eom|>", true),
            ("<|start|>", true),
            ("<|message|>", true),
            ("<|eot|>", true),
        ]);
        let ctrl = MuseControlIds::from_tokenizer(&tok);
        assert!(matches!(
            plan_reasoning_budget(&tok, ctrl, 100, ReservePolicy::Fixed(10)),
            Err(ReservePlanError::Model(_))
        ));
        let tok2 = Tokenizer::from_test_pieces(&[
            ("<|eom|>", true),
            ("<|start|>", true),
            ("<|message|>", true),
            ("<|eot|>", true),
            ("assistant\u{0120}to=other", false),
        ]);
        let ctrl2 = MuseControlIds::from_tokenizer(&tok2);
        assert!(matches!(
            plan_reasoning_budget(&tok2, ctrl2, 100, ReservePolicy::Fixed(10)),
            Err(ReservePlanError::Model(_))
        ));
        // A longer special token that swallows <|eom|><|start|> breaks the
        // required [eom, start, message] control order / first-token check.
        let tok3 = Tokenizer::from_test_pieces(&[
            ("<|eom|>", true),
            ("<|start|>", true),
            ("<|message|>", true),
            ("<|eot|>", true),
            ("<|eom|><|start|>", true),
            ("assistant\u{0120}to=user", false),
        ]);
        let ctrl3 = MuseControlIds::from_tokenizer(&tok3);
        assert!(matches!(
            plan_reasoning_budget(&tok3, ctrl3, 100, ReservePolicy::Fixed(10)),
            Err(ReservePlanError::Model(_))
        ));
    }

    #[test]
    fn fixed_zero_and_disabled_auto_return_no_plan() {
        let (tok, ctrl) = muse_like_tokenizer();
        assert_eq!(
            plan_reasoning_budget(&tok, ctrl, 8192, ReservePolicy::Fixed(0)).unwrap(),
            ReasoningBudgetPlan::disabled()
        );
        assert_eq!(
            plan_reasoning_budget(&tok, ctrl, 5, ReservePolicy::Auto).unwrap(),
            ReasoningBudgetPlan::disabled()
        );
        assert_eq!(
            plan_reasoning_budget(&tok, ctrl, 255, ReservePolicy::Auto).unwrap(),
            ReasoningBudgetPlan::disabled()
        );
    }

    #[test]
    fn extreme_caps_and_close_lengths_are_overflow_safe() {
        for cap in [0usize, 1, 2, usize::MAX - 1, usize::MAX] {
            for policy in [
                ReservePolicy::Auto,
                ReservePolicy::Fixed(0),
                ReservePolicy::Fixed(1),
                ReservePolicy::Fixed(usize::MAX - 1),
                ReservePolicy::Fixed(usize::MAX),
            ] {
                for counted in [0usize, 1, 3, usize::MAX] {
                    let _ = plan_limit_from_close(cap, policy, counted);
                }
            }
        }
        assert_eq!(plan_limit_from_close(0, ReservePolicy::Auto, 0), Ok(None));
        assert_eq!(plan_limit_from_close(1, ReservePolicy::Auto, 0), Ok(None));
        assert_eq!(plan_limit_from_close(0, ReservePolicy::Fixed(0), 99), Ok(None));
        assert_eq!(plan_limit_from_close(1, ReservePolicy::Fixed(1), 0), Err("thinking_answer_reserve 1 is too large for output cap 1: needs at least 2 tokens (1 reserve + 0 close-header tokens + 1 reasoning token)".into()));
        assert_eq!(plan_limit_from_close(2, ReservePolicy::Fixed(1), 0), Ok(Some(1)));
        assert_eq!(plan_limit_from_close(3, ReservePolicy::Fixed(1), 1), Ok(Some(1)));
        let reserve = auto_answer_reserve(usize::MAX);
        assert_eq!(
            plan_limit_from_close(usize::MAX, ReservePolicy::Auto, 0),
            Ok(Some(usize::MAX - reserve))
        );
        assert_eq!(
            plan_limit_from_close(usize::MAX, ReservePolicy::Auto, 3),
            Ok(Some(usize::MAX - reserve - 3))
        );
        assert_eq!(
            plan_limit_from_close(usize::MAX, ReservePolicy::Auto, usize::MAX),
            Ok(None)
        );
        assert_eq!(
            plan_limit_from_close(usize::MAX, ReservePolicy::Fixed(usize::MAX - 1), 0),
            Ok(Some(1))
        );
        assert!(plan_limit_from_close(usize::MAX, ReservePolicy::Fixed(usize::MAX - 1), 1).is_err());
        assert_eq!(
            plan_limit_from_close(usize::MAX, ReservePolicy::Fixed(usize::MAX), 0),
            Err("thinking_answer_reserve 18446744073709551615 is too large for output cap 18446744073709551615: needs at least 18446744073709551615 tokens (18446744073709551615 reserve + 0 close-header tokens + 1 reasoning token)".into())
        );
    }

    #[test]
    fn effective_plan_recomputes_against_remaining_context() {
        let close = vec![0u32, 1, 4, 2];
        assert_eq!(
            effective_plan_for_request(8192, 0, 131_072, ReservePolicy::Fixed(50), 8139, &close),
            Ok((8139, close.clone()))
        );
        assert_eq!(
            effective_plan_for_request(100, 0, 131_072, ReservePolicy::Fixed(50), 47, &[]),
            Ok((0, Vec::new()))
        );
        // Context-shrunk auto cap: min(8192, 2000 - 1000) = 1000 -> reserve 500.
        let (limit, tokens) = effective_plan_for_request(
            8192,
            1000,
            2000,
            ReservePolicy::Auto,
            6141,
            &close,
        )
        .unwrap();
        assert_eq!(limit, 1000 - auto_answer_reserve(1000) - 3);
        assert_eq!(tokens, close);
        // Context-shrunk auto cap too small -> deterministic disable.
        assert_eq!(
            effective_plan_for_request(8192, 1000, 1006, ReservePolicy::Auto, 6141, &close),
            Ok((0, Vec::new()))
        );
        // Explicit fixed reserve that no longer fits remaining context is an
        // error (mapped to HTTP 400 via exceeds max_ctx), never truncated.
        let err = effective_plan_for_request(
            8192,
            1000,
            1050,
            ReservePolicy::Fixed(100),
            8090,
            &close,
        )
        .unwrap_err();
        assert!(err.contains("thinking_answer_reserve 100"), "{err}");
        assert!(err.contains("exceeds max_ctx"), "{err}");
        assert!(effective_plan_for_request(
            8192,
            2000,
            2000,
            ReservePolicy::Fixed(100),
            8090,
            &close
        )
        .is_err());
        assert_eq!(
            effective_plan_for_request(8192, 2000, 2000, ReservePolicy::Auto, 6141, &close),
            Ok((0, Vec::new()))
        );
    }
}
