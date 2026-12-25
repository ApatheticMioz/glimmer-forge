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

pub(super) fn compute_emitted_and_top_logprobs(
    emitted_id: u32,
    ids: &[i32],
    vals: &[f32],
    row_lse: f32,
    top_n: usize,
) -> Result<(f32, Vec<(u32, f32)>)> {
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
    ids: &[i32],
    vals: &[f32],
    row_lse: f32,
    top_n: usize,
) -> Result<TokenLogprob> {
    let (logprob, top_pairs) = compute_emitted_and_top_logprobs(emitted_id, ids, vals, row_lse, top_n)?;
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
    fn emit_token(
        &mut self,
        tok: &Tokenizer,
        id: u32,
        eos: u32,
        eot: u32,
        eom: u32,
        logit_row: Option<(&[i32], &[f32], f32)>,
    ) -> Result<bool> {
        if self.t_first_tok.is_none() {
            self.t_first_tok = Some(Instant::now());
        }
        if id == eos || self.max_tokens == 0 {
            self.stopped_by_emit = true;
            return Ok(true);
        }
        if id == eom {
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
            self.stopped_by_emit = true;
            return Ok(true);
        }
        let lp_opt = if let Some(top_n) = self.logprobs_top_n {
            let (rids, rvals, row_lse) = logit_row.ok_or_else(|| {
                anyhow::anyhow!("logprobs requested for seq {} but logit_row missing", self.req_id)
            })?;
            let lp = compute_token_logprob(tok, id, rids, rvals, row_lse, top_n)?;
            Some(lp)
        } else {
            None
        };
        if let Some(ref lp) = lp_opt {
            self.logprobs.push(lp.clone());
        }
        self.gen_tokens.push(id);
        let bytes = tok.decode_token_bytes(id);
        self.json_guard.advance(bytes);
        let piece = tok.decode_one(id);
        self.gen_text.push_str(piece);
        if self.started_in_thinking && !self.seen_thinking_switch && self.gen_text.contains("<|start|>assistant to=") {
            self.seen_thinking_switch = true;
        }
        let _ = self.tx.send(StreamEvent::Token {
            id,
            text: piece.to_string(),
            logprob: lp_opt,
        });

        if self.gen_tokens.len() >= self.max_tokens {
            self.stopped_by_emit = true;
            return Ok(true);
        }
        if self.json_guard.enabled && self.json_guard.finished {
            self.stopped_by_emit = true;
            return Ok(true);
        }
        for stop in &self.stop_strings {
            if !stop.is_empty() && self.gen_text.ends_with(stop) {
                self.stopped_by_emit = true;
                return Ok(true);
            }
        }
        Ok(false)
    }
}

pub(super) fn emit_seq_token_isolated(
    seq: &mut ActiveSeq,
    tok: &Tokenizer,
    id: u32,
    eos: u32,
    eot: u32,
    eom: u32,
    logit_row: Option<(&[i32], &[f32], f32)>,
) -> bool {
    match seq.emit_token(tok, id, eos, eot, eom, logit_row) {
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
