//! SSE streaming adapters for OpenAI and Anthropic handlers.

use super::telemetry::{
    diag_outcome_from_finish_reason, record_request_summary, sanitize_log_text, RequestLogMeta,
    SseCancelGuard,
};
use super::types::{is_context_length_error, openai_error_json};
use super::{joined_token_text, record_raw_turn, HttpState};
use crate::chat::{parse_assistant_tokens_ex, MuseStreamParser, StreamDelta};
use crate::scheduler::StreamEvent;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::IntoResponse;
use serde_json::{json, Value};
use std::convert::Infallible;
use std::sync::Arc;
use std::time::Instant;
use tokio::sync::mpsc;

pub(crate) fn format_prompt_progress_chunk(
    cid: &str,
    created: u64,
    model_id: &str,
    total: usize,
    cache: usize,
    processed: usize,
    time_ms: u64,
) -> String {
    json!({
        "id": cid,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model_id,
        "choices": [{ "index": 0, "delta": {}, "finish_reason": null }],
        "prompt_progress": {
            "total": total,
            "cache": cache,
            "processed": processed,
            "time_ms": time_ms
        }
    })
    .to_string()
}

pub(crate) fn format_openai_usage_chunk(
    cid: &str,
    created: u64,
    model_id: &str,
    prompt_tokens: usize,
    cached_tokens: usize,
    completion_tokens: usize,
    reasoning_tokens: usize,
    ttft_ms: f64,
    gen_ms: f64,
    draft_n_accepted: usize,
) -> Value {
    json!({
        "id": cid,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model_id,
        "choices": [],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
            "prompt_tokens_details": { "cached_tokens": cached_tokens },
            "completion_tokens_details": { "reasoning_tokens": reasoning_tokens }
        },
        "timings": {
            "prompt_n": prompt_tokens.saturating_sub(cached_tokens),
            "cache_n": cached_tokens,
            "prompt_ms": (ttft_ms * 10.0).round() / 10.0,
            "predicted_n": completion_tokens,
            "draft_n_accepted": draft_n_accepted,
            "predicted_ms": (gen_ms * 10.0).round() / 10.0,
            "ttft_ms": (ttft_ms * 10.0).round() / 10.0,
            "gen_ms": (gen_ms * 10.0).round() / 10.0,
            "predicted_per_second": if gen_ms > 0.1 { ((completion_tokens as f64 * 1000.0 / gen_ms) * 10.0).round() / 10.0 } else { 0.0 }
        }
    })
}

pub(crate) fn format_openai_sse_prefix(cid: &str, created: u64, model_id: &str) -> String {
    let cid_json = serde_json::to_string(cid).unwrap_or_else(|_| "\"\"".to_string());
    let model_json = serde_json::to_string(model_id).unwrap_or_else(|_| "\"\"".to_string());
    format!(
        "{{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":{},\"choices\":[{{\"index\":0,\"delta\":{{",
        cid_json, created, model_json
    )
}

pub(crate) fn openai_sse(
    st: &Arc<HttpState>,
    mut rx: mpsc::UnboundedReceiver<StreamEvent>,
    req_id: u64,
    request_id: String,
    cid: String,
    created: u64,
    model_id: String,
    start_thinking: bool,
    has_tools: bool,
    want_logprobs: bool,
    include_usage: bool,
    tools_owned: Option<Vec<Value>>,
    t_http_recv: Instant,
) -> axum::response::Response {
    let (sse_tx, sse_rx) = mpsc::unbounded_channel::<Result<Event, Infallible>>();
    let st_bg = st.clone();
    let sse_prefix = format_openai_sse_prefix(&cid, created, &model_id);
    let ctrl_ids = st.app.control_ids;
    tokio::spawn(async move {
        let mut tokens: Vec<(u32, String)> = Vec::new();
        let mut streamed_rc = String::new();
        let mut streamed_content = String::new();
        let mut parser =
            MuseStreamParser::new_with_control_ids(start_thinking, has_tools, ctrl_ids);
        let mut pending_lps: Vec<crate::scheduler::TokenLogprob> = Vec::new();
        let mut last_tok_at: Option<Instant> = None;
        let cancel_guard = SseCancelGuard::new(st_bg.diagnostics.clone(), req_id, "openai_chat", t_http_recv)
            .with_context(request_id.clone(), &model_id);

        let send_delta =
            |key: &str, val: &str, lps: Option<Vec<crate::scheduler::TokenLogprob>>| -> bool {
                if let Ok(esc) = serde_json::to_string(val) {
                    let lp_str = match lps {
                        Some(items) => match serde_json::to_string(&items) {
                            Ok(j) => format!(",\"logprobs\":{{\"content\":{}}}", j),
                            Err(_) => ",\"logprobs\":null".to_string(),
                        },
                        None => ",\"logprobs\":null".to_string(),
                    };
                    let mut s = String::with_capacity(
                        sse_prefix.len() + key.len() + esc.len() + lp_str.len() + 32,
                    );
                    s.push_str(&sse_prefix);
                    s.push('"');
                    s.push_str(key);
                    s.push_str("\":");
                    s.push_str(&esc);
                    s.push('}');
                    s.push_str(&lp_str);
                    s.push_str(",\"finish_reason\":null}]}");
                    return sse_tx.send(Ok(Event::default().data(s))).is_ok();
                }
                true
            };

        loop {
            let ev = tokio::select! {
                biased;
                _ = sse_tx.closed() => break,
                maybe_ev = rx.recv() => match maybe_ev {
                    Some(ev) => ev,
                    None => {
                        cancel_guard.disarm();
                        let (pt, ct, gt, t) = cancel_guard.snapshot();
                        let err_text = "request stream closed unexpectedly";
                        record_request_summary(
                            &st_bg.diagnostics,
                            req_id,
                            "openai_chat",
                            true,
                            "error",
                            pt,
                            ct,
                            gt,
                            Some(&t),
                            RequestLogMeta {
                                correlation_id: Some(&request_id),
                                model: &model_id,
                                finish_reason: Some("error"),
                                error: Some(err_text),
                                status: Some(500),
                            },
                        );
                        tracing::error!(
                            request_id = %super::telemetry::summary_request_id(&st_bg.diagnostics, req_id),
                            correlation_id = %request_id,
                            req_id = req_id,
                            endpoint = "openai_chat",
                            "SSE request stream closed without a terminal event (req {})",
                            req_id
                        );
                        let err = openai_error_json(err_text, "server_error", None, None);
                        let _ = sse_tx.send(Ok(Event::default().data(err.to_string())));
                        let _ = sse_tx.send(Ok(Event::default().data("[DONE]")));
                        break;
                    }
                }
            };
            match ev {
                StreamEvent::PromptInfo { total, cache } => {
                    cancel_guard.note_prompt(total, cache);
                }
                StreamEvent::PromptProgress {
                    total,
                    cache,
                    processed,
                    time_ms,
                } => {
                    cancel_guard.note_prompt(total, cache);
                    let data = format_prompt_progress_chunk(
                        &cid, created, &model_id, total, cache, processed, time_ms,
                    );
                    if sse_tx.send(Ok(Event::default().data(data))).is_err() {
                        return;
                    }
                }
                StreamEvent::Token { id, text, logprob } => {
                    let now = Instant::now();
                    if let Some(prev) = last_tok_at {
                        st_bg
                            .telemetry
                            .itl_seconds
                            .observe_seconds(now.duration_since(prev).as_secs_f64());
                    }
                    last_tok_at = Some(now);
                    cancel_guard.note_token(now);
                    tokens.push((id, text.clone()));
                    if let Some(lp) = logprob {
                        pending_lps.push(lp);
                    }
                    let deltas = parser.push_token(id, &text);
                    for d in deltas {
                        let lps = if want_logprobs {
                            Some(std::mem::take(&mut pending_lps))
                        } else {
                            None
                        };
                        let ok = match d {
                            StreamDelta::Reasoning(s) => {
                                streamed_rc.push_str(&s);
                                send_delta("reasoning_content", &s, lps)
                            }
                            StreamDelta::Content(s) => {
                                streamed_content.push_str(&s);
                                send_delta("content", &s, lps)
                            }
                        };
                        if !ok {
                            return;
                        }
                    }
                }
                StreamEvent::Done {
                    prompt_tokens,
                    cached_tokens,
                    completion_tokens,
                    ttft_ms,
                    gen_ms,
                    draft_n_accepted,
                    finish_reason,
                    logprobs: _,
                    timings,
                } => {
                    cancel_guard.disarm();
                    st_bg.telemetry.observe_request_phase_timings(&timings);
                    record_request_summary(
                        &st_bg.diagnostics,
                        req_id,
                        "openai_chat",
                        true,
                        diag_outcome_from_finish_reason(&finish_reason),
                        prompt_tokens,
                        cached_tokens,
                        completion_tokens,
                        Some(&timings),
                        RequestLogMeta {
                            correlation_id: Some(&request_id),
                            model: &model_id,
                            finish_reason: Some(&finish_reason),
                            error: None,
                            status: None,
                        },
                    );

                    for d in parser.finish() {
                        let lps = if want_logprobs {
                            Some(std::mem::take(&mut pending_lps))
                        } else {
                            None
                        };
                        let ok = match d {
                            StreamDelta::Reasoning(s) => {
                                streamed_rc.push_str(&s);
                                send_delta("reasoning_content", &s, lps)
                            }
                            StreamDelta::Content(s) => {
                                streamed_content.push_str(&s);
                                send_delta("content", &s, lps)
                            }
                        };
                        if !ok {
                            return;
                        }
                    }
                    let raw_buf = joined_token_text(&tokens);
                    let parsed = parse_assistant_tokens_ex(
                        &tokens,
                        ctrl_ids,
                        start_thinking,
                        tools_owned.as_deref(),
                        req_id,
                    );
                    if finish_reason != "length" {
                        record_raw_turn(
                            &st_bg.app.raw_turn_cache,
                            start_thinking,
                            &raw_buf,
                            Some(&streamed_rc),
                            Some(&streamed_content),
                            &parsed,
                            tools_owned.as_deref(),
                        );
                    }
                    let mut fin = finish_reason;
                    if !parsed.tool_calls.is_empty() {
                        // Tool calls are emitted complete after the turn ends:
                        // the streaming parser does not decode parameters or
                        // validate declared names incrementally, and tool-call
                        // chunks must carry complete args with final ids.
                        fin = "tool_calls".to_string();
                        for (i, tc) in parsed.tool_calls.iter().enumerate() {
                            let lp_val = if want_logprobs {
                                json!({ "content": std::mem::take(&mut pending_lps) })
                            } else {
                                Value::Null
                            };
                            let tc_chunk = json!({
                                "id": cid,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model_id,
                                "choices": [{
                                    "index": 0,
                                    "delta": {
                                        "tool_calls": [{
                                            "index": i,
                                            "id": tc.id,
                                            "type": "function",
                                            "function": { "name": tc.name, "arguments": tc.arguments }
                                        }]
                                    },
                                    "logprobs": lp_val,
                                    "finish_reason": null
                                }]
                            });
                            if sse_tx
                                .send(Ok(Event::default().data(tc_chunk.to_string())))
                                .is_err()
                            {
                                return;
                            }
                        }
                    }
                    if want_logprobs && !pending_lps.is_empty() {
                        let flush_chunk = json!({
                            "id": cid,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_id,
                            "choices": [{
                                "index": 0,
                                "delta": {},
                                "logprobs": { "content": std::mem::take(&mut pending_lps) },
                                "finish_reason": null
                            }]
                        });
                        if sse_tx
                            .send(Ok(Event::default().data(flush_chunk.to_string())))
                            .is_err()
                        {
                            return;
                        }
                    }
                    let reasoning_toks = parser.reasoning_tokens.min(completion_tokens);
                    let choice0 = json!({"index": 0, "delta": {}, "logprobs": Value::Null, "finish_reason": fin});
                    if include_usage {
                        let fin_choice_chunk = json!({
                            "id": cid,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_id,
                            "choices": [choice0],
                            "usage": Value::Null,
                        });
                        if sse_tx
                            .send(Ok(Event::default().data(fin_choice_chunk.to_string())))
                            .is_err()
                        {
                            return;
                        }
                        let usage_chunk = format_openai_usage_chunk(
                            &cid,
                            created,
                            &model_id,
                            prompt_tokens,
                            cached_tokens,
                            completion_tokens,
                            reasoning_toks,
                            ttft_ms,
                            gen_ms,
                            draft_n_accepted,
                        );
                        let _ = sse_tx.send(Ok(Event::default().data(usage_chunk.to_string())));
                    } else {
                        let mut final_chunk = format_openai_usage_chunk(
                            &cid,
                            created,
                            &model_id,
                            prompt_tokens,
                            cached_tokens,
                            completion_tokens,
                            reasoning_toks,
                            ttft_ms,
                            gen_ms,
                            draft_n_accepted,
                        );
                        final_chunk["choices"] = json!([choice0]);
                        let _ = sse_tx.send(Ok(Event::default().data(final_chunk.to_string())));
                    }
                    let _ = sse_tx.send(Ok(Event::default().data("[DONE]")));
                    break;
                }
                StreamEvent::Error(e) => {
                    cancel_guard.disarm();
                    let (pt, ct, gt, t) = cancel_guard.snapshot();
                    record_request_summary(
                        &st_bg.diagnostics,
                        req_id,
                        "openai_chat",
                        true,
                        "error",
                        pt,
                        ct,
                        gt,
                        Some(&t),
                        RequestLogMeta {
                            correlation_id: Some(&request_id),
                            model: &model_id,
                            finish_reason: Some("error"),
                            error: Some(&e),
                            status: None,
                        },
                    );
                    tracing::error!(
                        request_id = %super::telemetry::summary_request_id(&st_bg.diagnostics, req_id),
                        correlation_id = %request_id,
                        req_id = req_id,
                        endpoint = "openai_chat",
                        error = %sanitize_log_text(&e, 240),
                        "SSE request error"
                    );
                    let err = if is_context_length_error(&e) {
                        openai_error_json(
                            &e,
                            "invalid_request_error",
                            Some("messages"),
                            Some("context_length_exceeded"),
                        )
                    } else {
                        openai_error_json(&e, "server_error", None, None)
                    };
                    let _ = sse_tx.send(Ok(Event::default().data(err.to_string())));
                    let _ = sse_tx.send(Ok(Event::default().data("[DONE]")));
                    break;
                }
            }
        }
    });
    let stream = tokio_stream::wrappers::UnboundedReceiverStream::new(sse_rx);
    Sse::new(stream)
        .keep_alive(KeepAlive::default())
        .into_response()
}

pub(crate) fn anthropic_sse(
    st: &Arc<HttpState>,
    mut rx: mpsc::UnboundedReceiver<StreamEvent>,
    req_id: u64,
    request_id: String,
    msg_id: String,
    model_id: String,
    anth_thinking: bool,
    has_tools: bool,
    tools_owned: Option<Vec<Value>>,
    t_http_recv: Instant,
) -> axum::response::Response {
    let (sse_tx, sse_rx) = mpsc::unbounded_channel::<Result<Event, Infallible>>();
    let st_bg = st.clone();
    let ctrl_ids = st.app.control_ids;
    tokio::spawn(async move {
        let cancel_guard = SseCancelGuard::new(st_bg.diagnostics.clone(), req_id, "anthropic_messages", t_http_recv)
            .with_context(request_id.clone(), &model_id);
        let start_ev = json!({
            "type": "message_start",
            "message": {
                "id": msg_id, "type": "message", "role": "assistant", "model": model_id,
                "content": [], "stop_reason": null, "stop_sequence": null,
                "usage": {"input_tokens": 0, "cache_creation_input_tokens": 0, "output_tokens": 0}
            }
        });
        if sse_tx
            .send(Ok(Event::default()
                .event("message_start")
                .data(start_ev.to_string())))
            .is_err()
        {
            return;
        }

        let mut tokens: Vec<(u32, String)> = Vec::new();
        let mut parser =
            MuseStreamParser::new_with_control_ids(anth_thinking, has_tools, ctrl_ids);
        let mut streamed_rc = String::new();
        let mut streamed_content = String::new();
        let mut block_idx: usize = 0;
        let mut open_block: Option<&'static str> = None;
        let mut last_tok_at: Option<Instant> = None;

        let emit_deltas = |deltas: Vec<StreamDelta>,
                           open_block: &mut Option<&'static str>,
                           block_idx: &mut usize,
                           streamed_rc: &mut String,
                           streamed_content: &mut String|
         -> bool {
            for d in deltas {
                match d {
                    StreamDelta::Reasoning(s) => {
                        streamed_rc.push_str(&s);
                        if *open_block != Some("thinking") {
                            if open_block.is_some() {
                                let bstop = json!({"type":"content_block_stop","index":*block_idx});
                                if sse_tx
                                    .send(Ok(Event::default()
                                        .event("content_block_stop")
                                        .data(bstop.to_string())))
                                    .is_err()
                                {
                                    return false;
                                }
                                *block_idx += 1;
                            }
                            *open_block = Some("thinking");
                            let bstart = json!({"type":"content_block_start","index":*block_idx,"content_block":{"type":"thinking","thinking":""}});
                            if sse_tx
                                .send(Ok(Event::default()
                                    .event("content_block_start")
                                    .data(bstart.to_string())))
                                .is_err()
                            {
                                return false;
                            }
                        }
                        let delta = json!({"type":"content_block_delta","index":*block_idx,"delta":{"type":"thinking_delta","thinking":s}});
                        if sse_tx
                            .send(Ok(Event::default()
                                .event("content_block_delta")
                                .data(delta.to_string())))
                            .is_err()
                        {
                            return false;
                        }
                    }
                    StreamDelta::Content(s) => {
                        streamed_content.push_str(&s);
                        if *open_block != Some("text") {
                            if open_block.is_some() {
                                let bstop = json!({"type":"content_block_stop","index":*block_idx});
                                if sse_tx
                                    .send(Ok(Event::default()
                                        .event("content_block_stop")
                                        .data(bstop.to_string())))
                                    .is_err()
                                {
                                    return false;
                                }
                                *block_idx += 1;
                            }
                            *open_block = Some("text");
                            let bstart = json!({"type":"content_block_start","index":*block_idx,"content_block":{"type":"text","text":""}});
                            if sse_tx
                                .send(Ok(Event::default()
                                    .event("content_block_start")
                                    .data(bstart.to_string())))
                                .is_err()
                            {
                                return false;
                            }
                        }
                        let delta = json!({"type":"content_block_delta","index":*block_idx,"delta":{"type":"text_delta","text":s}});
                        if sse_tx
                            .send(Ok(Event::default()
                                .event("content_block_delta")
                                .data(delta.to_string())))
                            .is_err()
                        {
                            return false;
                        }
                    }
                }
            }
            true
        };

        loop {
            let ev = tokio::select! {
                biased;
                _ = sse_tx.closed() => break,
                maybe_ev = rx.recv() => match maybe_ev {
                    Some(ev) => ev,
                    None => {
                        cancel_guard.disarm();
                        let (pt, ct, gt, t) = cancel_guard.snapshot();
                        let err_text = "request stream closed unexpectedly";
                        record_request_summary(
                            &st_bg.diagnostics,
                            req_id,
                            "anthropic_messages",
                            true,
                            "error",
                            pt,
                            ct,
                            gt,
                            Some(&t),
                            RequestLogMeta {
                                correlation_id: Some(&request_id),
                                model: &model_id,
                                finish_reason: Some("error"),
                                error: Some(err_text),
                                status: Some(500),
                            },
                        );
                        tracing::error!(
                            request_id = %super::telemetry::summary_request_id(&st_bg.diagnostics, req_id),
                            correlation_id = %request_id,
                            req_id = req_id,
                            endpoint = "anthropic_messages",
                            "Anthropic SSE stream closed without a terminal event (req {})",
                            req_id
                        );
                        let err = json!({"type":"error","error":{"type":"api_error","message":err_text}});
                        let _ = sse_tx.send(Ok(Event::default().event("error").data(err.to_string())));
                        break;
                    }
                }
            };
            match ev {
                StreamEvent::PromptInfo { total, cache }
                | StreamEvent::PromptProgress { total, cache, .. } => {
                    cancel_guard.note_prompt(total, cache);
                }
                StreamEvent::Token { id, text, .. } => {
                    let now = Instant::now();
                    if let Some(prev) = last_tok_at {
                        st_bg
                            .telemetry
                            .itl_seconds
                            .observe_seconds(now.duration_since(prev).as_secs_f64());
                    }
                    last_tok_at = Some(now);
                    cancel_guard.note_token(now);
                    tokens.push((id, text.clone()));
                    if !emit_deltas(
                        parser.push_token(id, &text),
                        &mut open_block,
                        &mut block_idx,
                        &mut streamed_rc,
                        &mut streamed_content,
                    ) {
                        return;
                    }
                }
                StreamEvent::Done {
                    prompt_tokens,
                    cached_tokens,
                    completion_tokens,
                    ttft_ms: _,
                    gen_ms: _,
                    finish_reason,
                    timings,
                    ..
                } => {
                    cancel_guard.disarm();
                    st_bg.telemetry.observe_request_phase_timings(&timings);
                    record_request_summary(
                        &st_bg.diagnostics,
                        req_id,
                        "anthropic_messages",
                        true,
                        diag_outcome_from_finish_reason(&finish_reason),
                        prompt_tokens,
                        cached_tokens,
                        completion_tokens,
                        Some(&timings),
                        RequestLogMeta {
                            correlation_id: Some(&request_id),
                            model: &model_id,
                            finish_reason: Some(&finish_reason),
                            error: None,
                            status: None,
                        },
                    );

                    if !emit_deltas(
                        parser.finish(),
                        &mut open_block,
                        &mut block_idx,
                        &mut streamed_rc,
                        &mut streamed_content,
                    ) {
                        return;
                    }
                    if open_block.is_some() {
                        let bstop = json!({"type":"content_block_stop","index":block_idx});
                        let _ = sse_tx.send(Ok(Event::default()
                            .event("content_block_stop")
                            .data(bstop.to_string())));
                        block_idx += 1;
                    }
                    let raw = joined_token_text(&tokens);
                    let parsed = parse_assistant_tokens_ex(
                        &tokens,
                        ctrl_ids,
                        anth_thinking,
                        tools_owned.as_deref(),
                        req_id,
                    );
                    if finish_reason != "length" {
                        record_raw_turn(
                            &st_bg.app.raw_turn_cache,
                            anth_thinking,
                            &raw,
                            Some(&streamed_rc),
                            Some(&streamed_content),
                            &parsed,
                            tools_owned.as_deref(),
                        );
                    }
                    let mut stop_reason = if finish_reason == "length" {
                        "max_tokens"
                    } else {
                        "end_turn"
                    };
                    if !parsed.tool_calls.is_empty() {
                        // Complete tool_use blocks are emitted after the turn:
                        // the streaming parser suppresses ATEM blocks and
                        // does not decode schema-aware parameters or validate
                        // declared names incrementally.
                        stop_reason = "tool_use";
                        for tc in parsed.tool_calls {
                            let bstart = json!({"type":"content_block_start","index":block_idx,"content_block":{"type":"tool_use","id":tc.id,"name":tc.name,"input":{}}});
                            let _ = sse_tx.send(Ok(Event::default()
                                .event("content_block_start")
                                .data(bstart.to_string())));
                            let d = json!({"type":"content_block_delta","index":block_idx,"delta":{"type":"input_json_delta","partial_json":tc.arguments}});
                            let _ = sse_tx.send(Ok(Event::default()
                                .event("content_block_delta")
                                .data(d.to_string())));
                            let bstop = json!({"type":"content_block_stop","index":block_idx});
                            let _ = sse_tx.send(Ok(Event::default()
                                .event("content_block_stop")
                                .data(bstop.to_string())));
                            block_idx += 1;
                        }
                    }
                    let mdelta = json!({
                        "type": "message_delta",
                        "delta": {"stop_reason": stop_reason, "stop_sequence": null},
                        "usage": {
                            "input_tokens": prompt_tokens.saturating_sub(cached_tokens),
                            "cache_creation_input_tokens": 0,
                            "cache_read_input_tokens": cached_tokens,
                            "output_tokens": completion_tokens
                        }
                    });
                    let _ = sse_tx.send(Ok(Event::default()
                        .event("message_delta")
                        .data(mdelta.to_string())));
                    let _ = sse_tx.send(Ok(Event::default()
                        .event("message_stop")
                        .data(json!({"type":"message_stop"}).to_string())));
                    break;
                }
                StreamEvent::Error(e) => {
                    cancel_guard.disarm();
                    let (pt, ct, gt, t) = cancel_guard.snapshot();
                    record_request_summary(
                        &st_bg.diagnostics,
                        req_id,
                        "anthropic_messages",
                        true,
                        "error",
                        pt,
                        ct,
                        gt,
                        Some(&t),
                        RequestLogMeta {
                            correlation_id: Some(&request_id),
                            model: &model_id,
                            finish_reason: Some("error"),
                            error: Some(&e),
                            status: None,
                        },
                    );
                    tracing::error!(
                        request_id = %super::telemetry::summary_request_id(&st_bg.diagnostics, req_id),
                        correlation_id = %request_id,
                        req_id = req_id,
                        endpoint = "anthropic_messages",
                        error = %sanitize_log_text(&e, 240),
                        "SSE request error"
                    );
                    let etype = if is_context_length_error(&e) {
                        "invalid_request_error"
                    } else {
                        "api_error"
                    };
                    let err = json!({"type":"error","error":{"type":etype,"message":e}});
                    let _ = sse_tx.send(Ok(Event::default().event("error").data(err.to_string())));
                    break;
                }
            }
        }
    });
    let stream = tokio_stream::wrappers::UnboundedReceiverStream::new(sse_rx);
    Sse::new(stream)
        .keep_alive(KeepAlive::default())
        .into_response()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::diagnostics::{DiagnosticsConfig, DiagnosticsMode, DiagnosticsSink};
    use std::time::Duration;

    fn read_single_diag_rec(path: &std::path::Path) -> Value {
        let text = std::fs::read_to_string(path).unwrap();
        serde_json::from_str(text.trim()).unwrap()
    }

    #[test]
    fn cancel_guard_preserves_real_metrics_after_tokens() {
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("diag.jsonl");
        let sink = DiagnosticsSink::new(DiagnosticsConfig {
            mode: DiagnosticsMode::Summary,
            file: Some(path.clone()),
            sanitize: true,
            ..DiagnosticsConfig::default()
        })
        .unwrap()
        .unwrap();
        {
            let guard = SseCancelGuard::new(Some(sink.clone()), 7, "openai_chat", Instant::now());
            guard.note_prompt(414, 352);
            std::thread::sleep(Duration::from_millis(5));
            guard.note_token(Instant::now());
            std::thread::sleep(Duration::from_millis(5));
            guard.note_token(Instant::now());
            std::thread::sleep(Duration::from_millis(5));
        }
        sink.flush_and_shutdown();
        let rec = read_single_diag_rec(&path);
        assert_eq!(rec["outcome"], "cancelled");
        assert_eq!(rec["prompt_tokens"], 414);
        assert_eq!(rec["cached_tokens"], 352);
        assert_eq!(rec["completion_tokens"], 2);
        let ttft = rec["ttft_ms"].as_f64().expect("ttft_ms must be present after first token");
        assert!(ttft > 0.0, "ttft_ms={ttft}");
        assert!(rec["total_ms"].as_u64().unwrap() > 0, "total_ms={rec}");
        assert!(rec["decode_ms"].as_u64().unwrap() > 0, "decode_ms={rec}");
    }

    #[test]
    fn cancel_guard_pre_ttft_has_null_ttft_and_real_wall() {
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("diag.jsonl");
        let sink = DiagnosticsSink::new(DiagnosticsConfig {
            mode: DiagnosticsMode::Summary,
            file: Some(path.clone()),
            sanitize: true,
            ..DiagnosticsConfig::default()
        })
        .unwrap()
        .unwrap();
        {
            let guard = SseCancelGuard::new(Some(sink.clone()), 8, "anthropic_messages", Instant::now());
            guard.note_prompt(256, 0);
            std::thread::sleep(Duration::from_millis(5));
        }
        sink.flush_and_shutdown();
        let rec = read_single_diag_rec(&path);
        assert_eq!(rec["outcome"], "cancelled");
        assert_eq!(rec["prompt_tokens"], 256);
        assert_eq!(rec["cached_tokens"], 0);
        assert_eq!(rec["completion_tokens"], 0);
        assert!(rec["ttft_ms"].is_null(), "pre-TTFT cancel must have null ttft_ms: {rec}");
        assert!(rec["total_ms"].as_u64().unwrap() > 0, "total_ms={rec}");
    }
}
