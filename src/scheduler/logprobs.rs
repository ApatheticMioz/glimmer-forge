//! Per-token logprobs computation, control-token alignment, and isolated emission.

use super::{ActiveSeq, StreamEvent};
use crate::tokenizer::Tokenizer;
use anyhow::Result;
use std::time::Instant;

#[derive(Debug, Clone, serde::Serialize)]
pub struct TopLogprobItem {
    pub token: String,
    pub logprob: f32,
    pub bytes: Vec<u8>,
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct TokenLogprob {
    pub token: String,
    pub logprob: f32,
    pub bytes: Vec<u8>,
    pub top_logprobs: Vec<TopLogprobItem>,
}

/// One logit row for logprob emission: the pre-mask, full-vocab `row_lse`
/// and unmasked top-`k` `ids`/`vals`, plus the exact full-vocab logit of
/// the emitted token when it came from the JSON-guard fallback outside
/// the raw top-`k` row. `emitted_logit` is `Some` only in that fallback
/// case; the top-`k` `ids`/`vals` are never rewritten to include it.
pub(super) struct LogitRow<'a> {
    pub ids: &'a [i32],
    pub vals: &'a [f32],
    pub row_lse: f32,
    pub emitted_logit: Option<f32>,
}

pub(super) fn compute_emitted_and_top_logprobs(
    emitted_id: u32,
    row: &LogitRow<'_>,
    top_n: usize,
) -> Result<(f32, Vec<(u32, f32)>)> {
    let ids = row.ids;
    let vals = row.vals;
    let row_lse = row.row_lse;
    let emitted_logit = row.emitted_logit;
    if !row_lse.is_finite() || row_lse <= -1e20 || row_lse >= 1e20 {
        anyhow::bail!("invalid full-vocab row_lse ({}) for token id {}", row_lse, emitted_id);
    }
    let lse = row_lse as f64;
    let mut emitted_lp: Option<f32> = None;
    let mut top_items = Vec::with_capacity(top_n.min(ids.len()));
    for (&id, &v) in ids.iter().zip(vals.iter()) {
        if id < 0 || !v.is_finite() || v <= -1e29 {
            continue;
        }
        let uid = id as u32;
        let mut lp = ((v as f64) - lse) as f32;
        if !lp.is_finite() {
            anyhow::bail!("non-finite logprob for token id {} (v={}, lse={})", uid, v, lse);
        }
        if lp > 1e-4 {
            anyhow::bail!("logprob {} > 1e-4 for token id {} (v={}, lse={})", lp, uid, v, lse);
        }
        if lp > 0.0 {
            lp = 0.0;
        }
        if uid == emitted_id && emitted_lp.is_none() {
            emitted_lp = Some(lp);
        }
        if top_items.len() < top_n {
            top_items.push((uid, lp));
        }
    }
    if emitted_lp.is_none() {
        if let Some(v) = emitted_logit {
            if !v.is_finite() || v <= -1e29 {
                anyhow::bail!("invalid emitted_logit ({}) for token id {}", v, emitted_id);
            }
            let mut lp = ((v as f64) - lse) as f32;
            if !lp.is_finite() {
                anyhow::bail!("non-finite logprob for token id {} (v={}, lse={})", emitted_id, v, lse);
            }
            if lp > 1e-4 {
                anyhow::bail!("logprob {} > 1e-4 for token id {} (v={}, lse={})", lp, emitted_id, v, lse);
            }
            if lp > 0.0 {
                lp = 0.0;
            }
            emitted_lp = Some(lp);
        }
    }
    let logprob = emitted_lp.ok_or_else(|| {
        anyhow::anyhow!(
            "emitted token id {} missing from top-{} logits (no silent logprob fallback)",
            emitted_id,
            ids.len()
        )
    })?;
    Ok((logprob, top_items))
}

fn compute_token_logprob(
    tok: &Tokenizer,
    emitted_id: u32,
    row: &LogitRow<'_>,
    top_n: usize,
) -> Result<TokenLogprob> {
    let (logprob, top_pairs) = compute_emitted_and_top_logprobs(emitted_id, row, top_n)?;
    let top_items = top_pairs
        .into_iter()
        .map(|(uid, lp)| TopLogprobItem {
            token: tok.decode_one(uid).to_string(),
            logprob: lp,
            bytes: tok.decode_token_bytes(uid).to_vec(),
        })
        .collect();
    Ok(TokenLogprob {
        token: tok.decode_one(emitted_id).to_string(),
        logprob,
        bytes: tok.decode_token_bytes(emitted_id).to_vec(),
        top_logprobs: top_items,
    })
}

impl ActiveSeq {
    pub(super) fn decode_utf8_incremental(&mut self, bytes: &[u8]) -> String {
        if bytes.is_empty() && self.utf8_pending.is_empty() {
            return String::new();
        }
        self.utf8_pending.extend_from_slice(bytes);
        let mut out = String::new();
        loop {
            match std::str::from_utf8(&self.utf8_pending) {
                Ok(valid) => {
                    out.push_str(valid);
                    self.utf8_pending.clear();
                    break;
                }
                Err(e) => {
                    let valid_len = e.valid_up_to();
                    if valid_len > 0 {
                        // SAFETY: std::str::from_utf8 guarantees [..valid_len] is valid UTF-8.
                        out.push_str(unsafe {
                            std::str::from_utf8_unchecked(&self.utf8_pending[..valid_len])
                        });
                    }
                    match e.error_len() {
                        None => {
                            // Incomplete trailing multibyte UTF-8 sequence; hold for next token.
                            self.utf8_pending.drain(..valid_len);
                            break;
                        }
                        Some(bad_len) => {
                            out.push('\u{FFFD}');
                            self.utf8_pending.drain(..valid_len + bad_len);
                        }
                    }
                }
            }
        }
        out
    }

    pub(super) fn flush_utf8_pending(&mut self) -> Option<String> {
        if self.utf8_pending.is_empty() {
            return None;
        }
        let rem = std::mem::take(&mut self.utf8_pending);
        Some(String::from_utf8_lossy(&rem).into_owned())
    }

    /// Flush any held trailing multibyte bytes as a synthetic non-control token event
    /// (`id: u32::MAX`) so `MuseStreamParser::push_token` and `parse_assistant_tokens_ex`
    /// do not drop the flushed text as a control token.
    pub(super) fn emit_utf8_tail(&mut self) {
        if let Some(tail) = self.flush_utf8_pending() {
            self.gen_text.push_str(&tail);
            let _ = self.tx.send(StreamEvent::Token {
                id: u32::MAX,
                text: tail,
                logprob: None,
            });
        }
    }

    fn emit_token<'a>(
        &mut self,
        tok: &Tokenizer,
        id: u32,
        eos: u32,
        eot: u32,
        eom: u32,
        logit_row: Option<LogitRow<'a>>,
        forced: bool,
    ) -> Result<bool> {
        let now = Instant::now();
        if self.t_first_tok.is_none() {
            self.t_first_tok = Some(now);
        }
        self.t_last_tok = Some(now);
        if forced {
            // Injected protocol tokens bypass sampling/logprobs/grammar/stop
            // handling. The leading `<|eom|>` is not counted in gen_tokens
            // (existing control-token convention); the rest of the header is.
            if id == eom {
                self.emit_utf8_tail();
                if self.started_in_thinking && !self.seen_thinking_switch {
                    self.seen_thinking_switch = true;
                }
                let piece = tok.decode_one(id);
                self.gen_text.push_str(piece);
                let _ = self.tx.send(StreamEvent::Token {
                    id,
                    text: piece.to_string(),
                    logprob: None,
                });
                self.after_forced_token_emitted();
                return Ok(false);
            }
            self.gen_tokens.push(id);
            let bytes = tok.decode_token_bytes(id);
            let piece = self.decode_utf8_incremental(bytes);
            if !piece.is_empty() {
                self.gen_text.push_str(&piece);
            }
            if self.started_in_thinking
                && !self.seen_thinking_switch
                && self.gen_text.contains("<|start|>assistant to=")
            {
                self.seen_thinking_switch = true;
            }
            let _ = self.tx.send(StreamEvent::Token {
                id,
                text: piece,
                logprob: None,
            });
            self.after_forced_token_emitted();
            return Ok(false);
        }
        if (id == eos && !self.ignore_eos) || self.max_tokens == 0 {
            self.emit_utf8_tail();
            self.stopped_by_emit = true;
            return Ok(true);
        }
        if id == eom {
            self.emit_utf8_tail();
            if self.started_in_thinking && !self.seen_thinking_switch {
                self.seen_thinking_switch = true;
            }
            let piece = tok.decode_one(id);
            self.gen_text.push_str(piece);
            let _ = self.tx.send(StreamEvent::Token {
                id,
                text: piece.to_string(),
                logprob: None,
            });
            return Ok(false);
        }
        if id == eot {
            if self.started_in_thinking && !self.seen_thinking_switch && !self.gen_text.contains("<|start|>assistant to=") {
                self.emit_utf8_tail();
                self.seen_thinking_switch = true;
                // First `<|eot|>` ends thinking; feed parser transition without logging control token in logprobs/gen_tokens
                let piece = tok.decode_one(id);
                self.gen_text.push_str(piece);
                let _ = self.tx.send(StreamEvent::Token {
                    id,
                    text: piece.to_string(),
                    logprob: None,
                });
                return Ok(false);
            }
            if !self.ignore_eos {
                self.emit_utf8_tail();
                self.stopped_by_emit = true;
                return Ok(true);
            }
        }
        let lp_opt = if let Some(top_n) = self.logprobs_top_n {
            let row = logit_row.ok_or_else(|| {
                anyhow::anyhow!("logprobs requested for seq {} but logit_row missing", self.req_id)
            })?;
            let lp = compute_token_logprob(tok, id, &row, top_n)?;
            Some(lp)
        } else {
            None
        };
        if let Some(ref lp) = lp_opt {
            self.logprobs.push(lp.clone());
        }
        self.gen_tokens.push(id);
        if self.reasoning_budget_finished {
            self.forced_answer_tokens += 1;
        }
        let bytes = tok.decode_token_bytes(id);
        if !self.json_guard.try_advance_token(id) {
            anyhow::bail!("grammar guard rejected emitted token id {}", id);
        }
        let prev_len = self.gen_text.len();
        let piece = self.decode_utf8_incremental(bytes);
        if !piece.is_empty() {
            self.gen_text.push_str(&piece);
        }
        if self.started_in_thinking && !self.seen_thinking_switch && self.gen_text.contains("<|start|>assistant to=") {
            self.seen_thinking_switch = true;
        }
        let stop_match_pos = find_stop_match(
            &self.gen_text,
            prev_len,
            &self.stop_strings,
            self.stop_floor.unwrap_or(0),
        );
        let emit_piece = match stop_match_pos {
            Some(pos) => {
                self.gen_text.truncate(pos);
                let keep = pos.saturating_sub(prev_len).min(piece.len());
                &piece[..keep]
            }
            None => piece.as_str(),
        };
        if !emit_piece.is_empty() || lp_opt.is_some() {
            let _ = self.tx.send(StreamEvent::Token {
                id,
                text: emit_piece.to_string(),
                logprob: lp_opt,
            });
        }

        if stop_match_pos.is_some() {
            self.stopped_by_emit = true;
            return Ok(true);
        }
        if self.gen_tokens.len() >= self.max_tokens {
            self.stopped_by_emit = true;
            return Ok(true);
        }
        if self.json_guard.enabled && self.json_guard.finished {
            self.stopped_by_emit = true;
            return Ok(true);
        }
        Ok(false)
    }
}

/// Find the earliest match position of any non-empty stop string introduced
/// by appending bytes starting at `prev_len` (catches both trailing and mid-token stops).
fn find_stop_match(
    gen_text: &str,
    prev_len: usize,
    stop_strings: &[String],
    floor: usize,
) -> Option<usize> {
    let floor = floor.min(gen_text.len());
    let mut earliest: Option<usize> = None;
    for stop in stop_strings {
        if stop.is_empty() {
            continue;
        }
        let mut start = prev_len
            .saturating_sub(stop.len().saturating_sub(1))
            .max(floor);
        while start < gen_text.len() && !gen_text.is_char_boundary(start) {
            start += 1;
        }
        if let Some(rel) = gen_text[start..].find(stop.as_str()) {
            let pos = start + rel;
            if pos >= floor {
                earliest = Some(earliest.map_or(pos, |e| e.min(pos)));
            }
        }
    }
    earliest
}

pub(super) fn emit_seq_token_isolated(
    seq: &mut ActiveSeq,
    tok: &Tokenizer,
    id: u32,
    eos: u32,
    eot: u32,
    eom: u32,
    logit_row: Option<LogitRow<'_>>,
    forced: bool,
) -> bool {
    match seq.emit_token(tok, id, eos, eot, eom, logit_row, forced) {
        Ok(stopped) => stopped,
        Err(e) => {
            tracing::error!("seq {} logprob/emit error (isolated): {}", seq.req_id, e);
            let _ = seq.tx.send(StreamEvent::Error(format!("logprob error: {}", e)));
            seq.errored = true;
            seq.stopped_by_emit = true;
            seq.anchor = eos;
            true
        }
    }
}

#[cfg(test)]
mod stop_tests {
    use super::find_stop_match;

    #[test]
    fn finds_trailing_mid_token_cross_token_and_earliest_stop() {
        // Trailing stop
        let s = "hello\n";
        assert_eq!(find_stop_match(s, 5, &["\n".into()], 0), Some(5));
        // Mid-token stop (token added "bar\nbaz")
        let s = "foobar\nbaz";
        assert_eq!(find_stop_match(s, 3, &["\n".into()], 0), Some(6));
        // Cross-token stop ("ST" then "OP")
        let s = "abcSTOP!";
        assert_eq!(find_stop_match(s, 5, &["STOP".into()], 0), Some(3));
        // Earliest stop wins across multiple candidates
        let s = "x END y STOP";
        assert_eq!(find_stop_match(s, 0, &["STOP".into(), "END".into()], 0), Some(2));
        // Multibyte UTF-8 boundary safe
        let s = "héllo🚀STOP";
        assert_eq!(find_stop_match(s, "héllo🚀".len(), &["STOP".into()], 0), Some("héllo🚀".len()));
        assert_eq!(find_stop_match("héllo", 2, &["STOP".into()], 0), None);
        // Floor suppresses matches inside an injected forced-close header.
        let s = "<|eom|><|start|>assistant to=user<|message|>user";
        let floor = "<|eom|><|start|>assistant to=user<|message|>".len();
        assert_eq!(find_stop_match(s, s.len() - 4, &["user".into()], floor), Some(floor));
        assert_eq!(find_stop_match(s, s.len() - 4, &["assistant".into()], floor), None);
    }
}

#[cfg(test)]
mod logprob_tests {
    use super::{compute_emitted_and_top_logprobs, LogitRow};

    #[test]
    fn normal_top_k_token_uses_row_lse() {
        let ids = [10i32, 20, 30];
        let vals = [4.0f32, 2.0, 1.0];
        let row = LogitRow { ids: &ids, vals: &vals, row_lse: 4.5, emitted_logit: None };
        let (lp, tops) = compute_emitted_and_top_logprobs(20, &row, 2).unwrap();
        assert_eq!(lp, (2.0f64 - 4.5f64) as f32);
        assert_eq!(tops, vec![(10, (4.0f64 - 4.5f64) as f32), (20, (2.0f64 - 4.5f64) as f32)]);
    }

    #[test]
    fn missing_token_without_emitted_logit_errors() {
        let ids = [10i32, 20, 30];
        let vals = [4.0f32, 2.0, 1.0];
        let row = LogitRow { ids: &ids, vals: &vals, row_lse: 4.5, emitted_logit: None };
        let err = compute_emitted_and_top_logprobs(999, &row, 3).unwrap_err();
        assert!(
            err.to_string()
                .contains("emitted token id 999 missing from top-3 logits (no silent logprob fallback)"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn fallback_token_outside_top_64_uses_exact_emitted_logit() {
        // Raw top-64 row: ids 0..64, all logits 0.0 against a full-vocab lse of 10.0.
        let ids: Vec<i32> = (0..64).collect();
        let vals: Vec<f32> = vec![0.0; 64];
        let row = LogitRow { ids: &ids, vals: &vals, row_lse: 10.0, emitted_logit: Some(-5.0) };
        let (lp, tops) = compute_emitted_and_top_logprobs(9999, &row, 64).unwrap();
        assert_eq!(lp, (-5.0f64 - 10.0f64) as f32);
        // top_logprobs stay the unmasked raw top-64, untouched by the fallback.
        assert_eq!(tops.len(), 64);
        assert_eq!(tops[0], (0, (0.0f64 - 10.0f64) as f32));
        assert_eq!(tops[63], (63, (0.0f64 - 10.0f64) as f32));
    }

    #[test]
    fn fallback_emitted_logit_is_validated_like_top_k_logits() {
        let ids = [10i32];
        let vals = [4.0f32];
        for bad in [f32::NAN, f32::INFINITY, -1e30f32] {
            let row = LogitRow { ids: &ids, vals: &vals, row_lse: 4.5, emitted_logit: Some(bad) };
            assert!(compute_emitted_and_top_logprobs(999, &row, 1).is_err(), "bad={bad}");
        }
        // lp > 1e-4 and clamp-to-0 behave as for top-k logits.
        let row = LogitRow { ids: &ids, vals: &vals, row_lse: 4.5, emitted_logit: Some(4.6) };
        assert!(compute_emitted_and_top_logprobs(999, &row, 1).is_err());
        let row = LogitRow { ids: &ids, vals: &vals, row_lse: 4.5, emitted_logit: Some(4.50005) };
        assert_eq!(compute_emitted_and_top_logprobs(999, &row, 1).unwrap().0, 0.0);
    }
}
