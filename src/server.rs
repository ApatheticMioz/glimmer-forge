//! Production Zero-Stall OpenAI (`/v1/chat/completions`, `/v1/models`)
//! + Anthropic (`/v1/messages`) HTTP/SSE + `/health` (`/v1/health`) + `/metrics` Server (Axum)!

use crate::chat::{
    assistant_turn_fingerprint, canonical_assistant_turn_fingerprint, declared_tool_names,
    parse_assistant_tokens_ex, render_muse_chat_chunks_with_replay, ChatMessage, MuseControlIds,
    MuseStreamParser, RawTurnCache, RawTurnEntry, StreamDelta,
};
use crate::cuda::vram_info;
use crate::scheduler::{EngineSchedulerHandle, GenRequest, StreamEvent};
use crate::spec::SampleParams;
use axum::extract::rejection::JsonRejection;
use axum::extract::{DefaultBodyLimit, State};
use axum::http::StatusCode;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::Deserialize;
use serde_json::{json, Value};
use std::convert::Infallible;
use std::net::SocketAddr;
use std::sync::atomic::Ordering;
use std::sync::{Arc, RwLock};
use tokio::sync::mpsc;

pub struct AppState {
    pub sched: EngineSchedulerHandle,
    pub aliases: Vec<String>,
    pub raw_turn_cache: RwLock<RawTurnCache>,
    /// Muse control token IDs resolved once from the tokenizer vocab.
    pub control_ids: MuseControlIds,
}

fn joined_token_text(tokens: &[(u32, String)]) -> String {
    tokens.iter().map(|(_, text)| text.as_str()).collect()
}

fn record_raw_turn(
    cache: &RwLock<RawTurnCache>,
    started_in_thinking: bool,
    raw: &str,
    streamed_rc: Option<&str>,
    streamed_content: Option<&str>,
    parsed: &crate::chat::ParsedAssistantOutput,
    tools: Option<&[Value]>,
) {
    let raw_clean = raw
        .trim_end_matches("<|eot|>")
        .trim_end_matches("<|eom|>")
        .trim_end_matches("<|end_of_text|>");
    if raw_clean.is_empty() || raw_clean.len() > crate::chat::RAW_TURN_CACHE_MAX_ENTRY_BYTES {
        return;
    }
    let fp_calls: Vec<(String, String)> = parsed
        .tool_calls
        .iter()
        .map(|tc| (tc.name.clone(), tc.arguments.clone()))
        .collect();
    let entry = RawTurnEntry {
        started_in_thinking,
        raw: raw_clean.to_string(),
    };
    let declared = declared_tool_names(tools);
    // Insert BOTH exact and canonical fingerprints (shared canonicalization
    // with the lookup in `render_muse_chat_chunks_with_replay`), plus the
    // streamed variant's exact + canonical forms when available.
    let mut keys: Vec<u64> = Vec::new();
    let push_key = |keys: &mut Vec<u64>, k: u64| {
        if !keys.contains(&k) {
            keys.push(k);
        }
    };
    push_key(
        &mut keys,
        assistant_turn_fingerprint(
            parsed.reasoning.as_deref().unwrap_or(""),
            &parsed.content,
            &fp_calls,
        ),
    );
    push_key(
        &mut keys,
        canonical_assistant_turn_fingerprint(
            parsed.reasoning.as_deref().unwrap_or(""),
            &parsed.content,
            &fp_calls,
            &declared,
        ),
    );
    if let (Some(src), Some(sc)) = (streamed_rc, streamed_content) {
        push_key(&mut keys, assistant_turn_fingerprint(src, sc, &fp_calls));
        push_key(
            &mut keys,
            canonical_assistant_turn_fingerprint(src, sc, &fp_calls, &declared),
        );
    }
    if let Ok(mut guard) = cache.write() {
        for k in keys {
            guard.insert(k, entry.clone());
        }
    }
}

#[derive(Debug, Deserialize)]
pub struct ChatCompletionReq {
    #[serde(default)]
    pub model: String,
    pub messages: Vec<ChatMessage>,
    #[serde(default)]
    pub max_tokens: Option<usize>,
    #[serde(default)]
    pub max_completion_tokens: Option<usize>,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub top_k: Option<usize>,
    #[serde(default)]
    pub min_p: Option<f32>,
    #[serde(default)]
    pub seed: Option<u64>,
    #[serde(default)]
    pub stream: Option<bool>,
    #[serde(default)]
    pub stop: Option<Value>,
    #[serde(default)]
    pub tools: Option<Vec<Value>>,
    #[serde(default)]
    pub response_format: Option<Value>,
    #[serde(default)]
    pub enable_thinking: Option<bool>,
    #[serde(default)]
    pub chat_template_kwargs: Option<Value>,
    #[serde(default)]
    pub reasoning_effort: Option<String>,
    #[serde(default)]
    pub logprobs: Option<Value>,
    #[serde(default)]
    pub top_logprobs: Option<Value>,
}

pub fn parse_openai_logprobs_params(
    logprobs: Option<&Value>,
    top_logprobs: Option<&Value>,
) -> Result<Option<usize>, (String, &'static str)> {
    let want_lp = match logprobs {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(_) => return Err(("'logprobs' must be a boolean".to_string(), "logprobs")),
    };
    let top_n = match top_logprobs {
        None | Some(Value::Null) => None,
        Some(Value::Number(n)) => {
            if let Some(u) = n.as_u64() {
                if u <= 20 {
                    Some(u as usize)
                } else {
                    return Err((
                        format!("'top_logprobs' ({}) must be between 0 and 20", u),
                        "top_logprobs",
                    ));
                }
            } else {
                return Err((
                    "'top_logprobs' must be an integer between 0 and 20".to_string(),
                    "top_logprobs",
                ));
            }
        }
        Some(_) => {
            return Err((
                "'top_logprobs' must be an integer between 0 and 20".to_string(),
                "top_logprobs",
            ))
        }
    };
    if top_n.is_some() && !want_lp {
        return Err((
            "'top_logprobs' may only be set when 'logprobs' is true".to_string(),
            "top_logprobs",
        ));
    }
    Ok(if want_lp {
        Some(top_n.unwrap_or(0))
    } else {
        None
    })
}

fn openai_invalid_request(message: String, param: Option<&str>) -> Response {
    (
        StatusCode::BAD_REQUEST,
        Json(json!({
            "error": {
                "message": message,
                "type": "invalid_request_error",
                "param": param,
                "code": Value::Null
            }
        })),
    )
        .into_response()
}

#[derive(Debug, Deserialize)]
pub struct AnthropicReq {
    #[serde(default)]
    pub model: String,
    #[serde(default)]
    pub system: Option<Value>,
    pub messages: Vec<ChatMessage>,
    #[serde(default = "default_anth_max")]
    pub max_tokens: usize,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub top_k: Option<usize>,
    #[serde(default)]
    pub stream: Option<bool>,
    #[serde(default)]
    pub stop_sequences: Option<Vec<String>>,
    #[serde(default)]
    pub tools: Option<Vec<Value>>,
    #[serde(default)]
    pub reasoning_effort: Option<String>,
    #[serde(default)]
    pub thinking: Option<Value>,
}

fn default_anth_max() -> usize {
    4096
}

fn parse_stops(v: &Option<Value>) -> Vec<String> {
    match v {
        Some(Value::String(s)) => vec![s.clone()],
        Some(Value::Array(arr)) => arr
            .iter()
            .filter_map(|x| x.as_str().map(|s| s.to_string()))
            .collect(),
        _ => Vec::new(),
    }
}

async fn health_handler(State(st): State<Arc<AppState>>) -> Json<Value> {
    let (free, total) = vram_info().unwrap_or((0, 0));
    let used_gb = (total.saturating_sub(free)) as f64 / (1024.0 * 1024.0 * 1024.0);
    let free_gb = free as f64 / (1024.0 * 1024.0 * 1024.0);
    Json(json!({
        "status": "ok",
        "engine": "glimmer-forge",
        "model": st.sched.metrics.model_name,
        "max_ctx": st.sched.metrics.max_ctx,
        "max_slots": st.sched.metrics.max_slots,
        "active_seqs": st.sched.metrics.active_seqs.load(Ordering::Relaxed),
        "vram_used_gb": (used_gb * 100.0).round() / 100.0,
        "vram_free_gb": (free_gb * 100.0).round() / 100.0,
    }))
}

async fn models_handler(State(st): State<Arc<AppState>>) -> Json<Value> {
    let mut data = Vec::with_capacity(st.aliases.len());
    for id in &st.aliases {
        data.push(json!({
            "id": id,
            "object": "model",
            "created": 1766400000,
            "owned_by": "glimmer-forge",
            "max_model_len": st.sched.metrics.max_ctx,
        }));
    }
    Json(json!({ "object": "list", "data": data }))
}

async fn metrics_handler(State(st): State<Arc<AppState>>) -> Json<Value> {
    let m = &st.sched.metrics;
    let (free, total) = vram_info().unwrap_or((0, 0));
    let steps = m.spec_steps_total.load(Ordering::Relaxed);
    let acc = m.spec_accepted_total.load(Ordering::Relaxed);
    let avg_acc = if steps > 0 { acc as f64 / steps as f64 } else { 0.0 };
    Json(json!({
        "requests_total": m.requests_total.load(Ordering::Relaxed),
        "active_seqs": m.active_seqs.load(Ordering::Relaxed),
        "waiting_seqs": m.waiting_seqs.load(Ordering::Relaxed),
        "prompt_tokens_total": m.prompt_tokens_total.load(Ordering::Relaxed),
        "cached_tokens_total": m.cached_tokens_total.load(Ordering::Relaxed),
        "gen_tokens_total": m.gen_tokens_total.load(Ordering::Relaxed),
        "spec_avg_tok_per_step": (avg_acc * 100.0).round() / 100.0,
        "spec_steps_total": steps,
        "spec_accepted_total": acc,
        "vram_used_mib": total.saturating_sub(free) / (1024 * 1024),
        "vram_free_mib": free / (1024 * 1024),
    }))
}

async fn chat_completions_handler(
    State(st): State<Arc<AppState>>,
    payload: Result<Json<ChatCompletionReq>, JsonRejection>,
) -> Response {
    let Json(req) = match payload {
        Ok(j) => j,
        Err(rej) => {
            let msg = rej.body_text();
            let param = if msg.contains("top_logprobs") {
                Some("top_logprobs")
            } else if msg.contains("logprobs") {
                Some("logprobs")
            } else {
                None
            };
            return openai_invalid_request(msg, param);
        }
    };
    let model_id = if req.model.is_empty() {
        st.sched.metrics.model_name.clone()
    } else {
        req.model.clone()
    };

    // Meta Muse Glimmer 1.5 recommended production defaults: T=1.0, top_p=0.95, top_k=64, min_p=0.0, reasoning ON!
    let params = SampleParams {
        temperature: req.temperature.unwrap_or(1.0),
        top_p: req.top_p.unwrap_or(0.95),
        top_k: req.top_k.unwrap_or(64),
        min_p: req.min_p.unwrap_or(0.0),
        seed: req.seed.unwrap_or_else(|| {
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos() as u64)
                .unwrap_or(42)
        }),
    };

    let no_think = req
        .chat_template_kwargs
        .as_ref()
        .and_then(|v| v.get("no_think"))
        .map(|v| match v {
            Value::Bool(b) => *b,
            Value::String(s) => matches!(s.to_ascii_lowercase().as_str(), "true" | "1"),
            _ => false,
        })
        .unwrap_or(false);
    let enable_thinking = !no_think
        && req
            .enable_thinking
            .or_else(|| {
                req.chat_template_kwargs
                    .as_ref()
                    .and_then(|v| v.get("enable_thinking"))
                    .and_then(|v| v.as_bool())
            })
            .unwrap_or(true);
    let effort_str = req.reasoning_effort.as_deref().or_else(|| {
        req.chat_template_kwargs
            .as_ref()
            .and_then(|v| v.get("reasoning_effort"))
            .and_then(|v| v.as_str())
    });
    // Exact Meta Muse Glimmer 1.5 chat-template map & default (`xhigh` = 512)
    let strength = match effort_str {
        Some("none") | Some("off") | Some("minimal") | Some("disabled") | Some("0") => 0,
        Some("low") => 8,
        Some("medium") => 32,
        Some("high") => 256,
        Some("xhigh") | None => 512,
        _ => 512,
    };
    let eff_thinking = enable_thinking && strength > 0;

    let json_mode = req
        .response_format
        .as_ref()
        .and_then(|v| v.get("type"))
        .and_then(|v| v.as_str())
        .map(|t| t == "json_object" || t == "json_schema")
        .unwrap_or(false);

    // If strict JSON mode requested, skip thinking prefix so JSON starts cleanly at `{`!
    let start_thinking = eff_thinking && !json_mode;
    let tools_owned = req.tools;
    let has_tools = tools_owned.as_ref().map(|t| !t.is_empty()).unwrap_or(false);

    let prompt_parts = {
        let rc_guard = st.raw_turn_cache.read().ok();
        render_muse_chat_chunks_with_replay(
            &req.messages,
            tools_owned.as_deref(),
            start_thinking,
            strength,
            rc_guard.as_deref(),
        )
    };
    let max_tokens = req.max_completion_tokens.or(req.max_tokens).unwrap_or(8192);
    let stop_strings = parse_stops(&req.stop);
    let stream_mode = req.stream.unwrap_or(false);
    let logprobs_top_n = match parse_openai_logprobs_params(req.logprobs.as_ref(), req.top_logprobs.as_ref()) {
        Ok(v) => v,
        Err((msg, param)) => return openai_invalid_request(msg, Some(param)),
    };
    let want_logprobs = logprobs_top_n.is_some();

    let (tx, mut rx) = mpsc::unbounded_channel();
    let req_id = st.sched.submit(GenRequest {
        id: 0,
        prompt_parts,
        max_tokens,
        params,
        stop_strings,
        json_mode,
        started_in_thinking: start_thinking,
        logprobs_top_n,
        tx,
    });

    let cid = format!("chatcmpl-{}", req_id);

    if stream_mode {
        let (sse_tx, sse_rx) = mpsc::unbounded_channel::<Result<Event, Infallible>>();
        let st_replay = st.clone();
        let sse_prefix = format!(
            "{{\"id\":\"{}\",\"object\":\"chat.completion.chunk\",\"model\":\"{}\",\"choices\":[{{\"index\":0,\"delta\":{{",
            cid, model_id
        );
        let ctrl_ids = st.control_ids;
        tokio::spawn(async move {
            let mut tokens: Vec<(u32, String)> = Vec::new();
            let mut streamed_rc = String::new();
            let mut streamed_content = String::new();
            let mut parser = MuseStreamParser::new_with_control_ids(start_thinking, has_tools, ctrl_ids);
            let mut pending_lps: Vec<crate::scheduler::TokenLogprob> = Vec::new();
            let send_delta = |key: &str, val: &str, lps: Option<Vec<crate::scheduler::TokenLogprob>>| -> bool {
                if let Ok(esc) = serde_json::to_string(val) {
                    let lp_str = match lps {
                        Some(items) => match serde_json::to_string(&items) {
                            Ok(j) => format!(",\"logprobs\":{{\"content\":{}}}", j),
                            Err(_) => ",\"logprobs\":null".to_string(),
                        },
                        None => ",\"logprobs\":null".to_string(),
                    };
                    let mut s = String::with_capacity(sse_prefix.len() + key.len() + esc.len() + lp_str.len() + 32);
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
                            // Scheduler dropped the request sender without a terminal Done/Error.
                            // Emit an explicit error + [DONE] so clients never observe a truncated
                            // chunked SSE body instead of a clean terminal frame.
                            tracing::error!("SSE request stream closed without a terminal event (req {})", req_id);
                            let err = json!({"error": {"message": "request stream closed unexpectedly"}});
                            let _ = sse_tx.send(Ok(Event::default().data(err.to_string())));
                            let _ = sse_tx.send(Ok(Event::default().data("[DONE]")));
                            break;
                        }
                    }
                };
                match ev {
                    StreamEvent::Token { id, text, logprob } => {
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
                    } => {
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
                                &st_replay.raw_turn_cache,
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
                                if sse_tx.send(Ok(Event::default().data(tc_chunk.to_string()))).is_err() {
                                    return;
                                }
                            }
                        }
                        if want_logprobs && !pending_lps.is_empty() {
                            let flush_chunk = json!({
                                "id": cid,
                                "object": "chat.completion.chunk",
                                "model": model_id,
                                "choices": [{
                                    "index": 0,
                                    "delta": {},
                                    "logprobs": { "content": std::mem::take(&mut pending_lps) },
                                    "finish_reason": null
                                }]
                            });
                            if sse_tx.send(Ok(Event::default().data(flush_chunk.to_string()))).is_err() {
                                return;
                            }
                        }
                        let reasoning_toks = parser.reasoning_tokens.min(completion_tokens);
                        let choice0 = json!({"index": 0, "delta": {}, "logprobs": Value::Null, "finish_reason": fin});
                        let final_chunk = json!({
                            "id": cid, "object": "chat.completion.chunk", "model": model_id,
                            "choices": [choice0],
                            "usage": {
                                "prompt_tokens": prompt_tokens,
                                "completion_tokens": completion_tokens,
                                "total_tokens": prompt_tokens + completion_tokens,
                                "prompt_tokens_details": { "cached_tokens": cached_tokens },
                                "completion_tokens_details": { "reasoning_tokens": reasoning_toks }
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
                        });
                        let _ = sse_tx.send(Ok(Event::default().data(final_chunk.to_string())));
                        let _ = sse_tx.send(Ok(Event::default().data("[DONE]")));
                        break;
                    }
                    StreamEvent::Error(e) => {
                        tracing::error!("SSE request error: {}", e);
                        let err = json!({"error": {"message": e}});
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
    } else {
        let mut tokens: Vec<(u32, String)> = Vec::new();
        let mut prompt_tokens = 0;
        let mut cached_tokens = 0;
        let mut completion_tokens = 0;
        let mut ttft_ms = 0.0;
        let mut gen_ms = 0.0;
        let mut draft_n_accepted = 0usize;
        let mut finish_reason = "stop".to_string();
        let mut logprobs_out = None;

        while let Some(ev) = rx.recv().await {
            match ev {
                StreamEvent::Token { id, text, .. } => tokens.push((id, text)),
                StreamEvent::Done {
                    prompt_tokens: pt,
                    cached_tokens: ct,
                    completion_tokens: gt,
                    ttft_ms: tm,
                    gen_ms: gm,
                    draft_n_accepted: dna,
                    finish_reason: fr,
                    logprobs: lps,
                } => {
                    prompt_tokens = pt;
                    cached_tokens = ct;
                    completion_tokens = gt;
                    ttft_ms = tm;
                    gen_ms = gm;
                    draft_n_accepted = dna;
                    finish_reason = fr;
                    logprobs_out = lps;
                    break;
                }
                StreamEvent::Error(e) => {
                    tracing::error!("HTTP request error: {}", e);
                    return (
                        StatusCode::INTERNAL_SERVER_ERROR,
                        Json(json!({"error": {"message": e}})),
                    )
                        .into_response();
                }
            }
        }

        let raw = joined_token_text(&tokens);
        let parsed = parse_assistant_tokens_ex(
            &tokens,
            st.control_ids,
            start_thinking,
            tools_owned.as_deref(),
            req_id,
        );
        if finish_reason != "length" {
            record_raw_turn(
                &st.raw_turn_cache,
                start_thinking,
                &raw,
                None,
                None,
                &parsed,
                tools_owned.as_deref(),
            );
        }
        let mut msg = json!({
            "role": "assistant",
            "content": if parsed.content.is_empty() && !parsed.tool_calls.is_empty() { Value::Null } else { Value::String(parsed.content) },
        });
        if let Some(rc) = parsed.reasoning {
            msg["reasoning_content"] = Value::String(rc);
        }
        if !parsed.tool_calls.is_empty() {
            finish_reason = "tool_calls".to_string();
            msg["tool_calls"] = Value::Array(
                parsed
                    .tool_calls
                    .into_iter()
                    .map(|tc| {
                        json!({
                            "id": tc.id,
                            "type": "function",
                            "function": { "name": tc.name, "arguments": tc.arguments }
                        })
                    })
                    .collect(),
            );
        }

        let logprobs_val = match logprobs_out {
            Some(lps) => json!({ "content": lps }),
            None => Value::Null,
        };

        Json(json!({
            "id": cid,
            "object": "chat.completion",
            "model": model_id,
            "choices": [{
                "index": 0,
                "message": msg,
                "logprobs": logprobs_val,
                "finish_reason": finish_reason,
            }],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
                "prompt_tokens_details": { "cached_tokens": cached_tokens }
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
        }))
        .into_response()
    }
}

async fn anthropic_messages_handler(
    State(st): State<Arc<AppState>>,
    Json(req): Json<AnthropicReq>,
) -> Response {
    let mut msgs = Vec::with_capacity(req.messages.len() + 1);
    if let Some(sys) = req.system {
        msgs.push(ChatMessage {
            role: "system".to_string(),
            content: sys,
            reasoning_content: None,
            tool_calls: None,
            tool_call_id: None,
            name: None,
        });
    }
    msgs.extend(req.messages);

    let params = SampleParams {
        temperature: req.temperature.unwrap_or(1.0),
        top_p: req.top_p.unwrap_or(0.95),
        top_k: req.top_k.unwrap_or(64),
        min_p: 0.0,
        seed: std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(42),
    };
    let model_id = if req.model.is_empty() {
        st.sched.metrics.model_name.clone()
    } else {
        req.model.clone()
    };
    let stream_mode = req.stream.unwrap_or(false);
    let thinking_disabled = req
        .thinking
        .as_ref()
        .and_then(|v| v.get("type"))
        .and_then(|v| v.as_str())
        .map(|t| t == "disabled")
        .unwrap_or(false);
    let anth_strength = if thinking_disabled {
        0
    } else {
        match req.reasoning_effort.as_deref() {
            Some("none") | Some("off") | Some("minimal") | Some("disabled") | Some("0") => 0,
            Some("low") => 8,
            Some("medium") => 32,
            Some("high") => 256,
            Some("xhigh") | None => 512,
            _ => 512,
        }
    };
    let anth_thinking = anth_strength > 0;
    let tools_owned = req.tools;
    let has_tools = tools_owned.as_ref().map(|t| !t.is_empty()).unwrap_or(false);

    let prompt_parts = {
        let rc_guard = st.raw_turn_cache.read().ok();
        render_muse_chat_chunks_with_replay(
            &msgs,
            tools_owned.as_deref(),
            anth_thinking,
            anth_strength,
            rc_guard.as_deref(),
        )
    };
    let (tx, mut rx) = mpsc::unbounded_channel();
    let req_id = st.sched.submit(GenRequest {
        id: 0,
        prompt_parts,
        max_tokens: req.max_tokens,
        params,
        stop_strings: req.stop_sequences.unwrap_or_default(),
        json_mode: false,
        started_in_thinking: anth_thinking,
        logprobs_top_n: None,
        tx,
    });
    let msg_id = format!("msg_{}", req_id);

    if stream_mode {
        let (sse_tx, sse_rx) = mpsc::unbounded_channel::<Result<Event, Infallible>>();
        let st_replay = st.clone();
        let ctrl_ids = st.control_ids;
        tokio::spawn(async move {
            let start_ev = json!({
                "type": "message_start",
                "message": {
                    "id": msg_id, "type": "message", "role": "assistant", "model": model_id,
                    "content": [], "stop_reason": null, "stop_sequence": null,
                    "usage": {"input_tokens": 0, "output_tokens": 0}
                }
            });
            if sse_tx
                .send(Ok(Event::default().event("message_start").data(start_ev.to_string())))
                .is_err()
            {
                return;
            }

            let mut tokens: Vec<(u32, String)> = Vec::new();
            let mut parser = MuseStreamParser::new_with_control_ids(anth_thinking, has_tools, ctrl_ids);
            let mut streamed_rc = String::new();
            let mut streamed_content = String::new();
            let mut block_idx: usize = 0;
            let mut open_block: Option<&'static str> = None; // Some("thinking") | Some("text")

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
                                        .send(Ok(Event::default().event("content_block_stop").data(bstop.to_string())))
                                        .is_err()
                                    {
                                        return false;
                                    }
                                    *block_idx += 1;
                                }
                                *open_block = Some("thinking");
                                let bstart = json!({"type":"content_block_start","index":*block_idx,"content_block":{"type":"thinking","thinking":""}});
                                if sse_tx
                                    .send(Ok(Event::default().event("content_block_start").data(bstart.to_string())))
                                    .is_err()
                                {
                                    return false;
                                }
                            }
                            let delta = json!({"type":"content_block_delta","index":*block_idx,"delta":{"type":"thinking_delta","thinking":s}});
                            if sse_tx
                                .send(Ok(Event::default().event("content_block_delta").data(delta.to_string())))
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
                                        .send(Ok(Event::default().event("content_block_stop").data(bstop.to_string())))
                                        .is_err()
                                    {
                                        return false;
                                    }
                                    *block_idx += 1;
                                }
                                *open_block = Some("text");
                                let bstart = json!({"type":"content_block_start","index":*block_idx,"content_block":{"type":"text","text":""}});
                                if sse_tx
                                    .send(Ok(Event::default().event("content_block_start").data(bstart.to_string())))
                                    .is_err()
                                {
                                    return false;
                                }
                            }
                            let delta = json!({"type":"content_block_delta","index":*block_idx,"delta":{"type":"text_delta","text":s}});
                            if sse_tx
                                .send(Ok(Event::default().event("content_block_delta").data(delta.to_string())))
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
                            // Scheduler dropped the sender without a terminal event: send an explicit
                            // Anthropic error frame instead of closing the SSE stream silently.
                            tracing::error!("Anthropic SSE stream closed without a terminal event (req {})", req_id);
                            let err = json!({"type":"error","error":{"type":"api_error","message":"request stream closed unexpectedly"}});
                            let _ = sse_tx.send(Ok(Event::default().event("error").data(err.to_string())));
                            break;
                        }
                    }
                };
                match ev {
                    StreamEvent::Token { id, text, .. } => {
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
                        finish_reason,
                        ..
                    } => {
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
                            let _ = sse_tx.send(Ok(Event::default().event("content_block_stop").data(bstop.to_string())));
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
                                &st_replay.raw_turn_cache,
                                anth_thinking,
                                &raw,
                                Some(&streamed_rc),
                                Some(&streamed_content),
                                &parsed,
                                tools_owned.as_deref(),
                            );
                        }
                        let mut stop_reason = if finish_reason == "length" { "max_tokens" } else { "end_turn" };
                        if !parsed.tool_calls.is_empty() {
                            stop_reason = "tool_use";
                            for tc in parsed.tool_calls {
                                let bstart = json!({"type":"content_block_start","index":block_idx,"content_block":{"type":"tool_use","id":tc.id,"name":tc.name,"input":{}}});
                                let _ = sse_tx.send(Ok(Event::default().event("content_block_start").data(bstart.to_string())));
                                let d = json!({"type":"content_block_delta","index":block_idx,"delta":{"type":"input_json_delta","partial_json":tc.arguments}});
                                let _ = sse_tx.send(Ok(Event::default().event("content_block_delta").data(d.to_string())));
                                let bstop = json!({"type":"content_block_stop","index":block_idx});
                                let _ = sse_tx.send(Ok(Event::default().event("content_block_stop").data(bstop.to_string())));
                                block_idx += 1;
                            }
                        }
                        let mdelta = json!({
                            "type": "message_delta",
                            "delta": {"stop_reason": stop_reason, "stop_sequence": null},
                            "usage": {
                                "input_tokens": prompt_tokens.saturating_sub(cached_tokens),
                                "cache_read_input_tokens": cached_tokens,
                                "output_tokens": completion_tokens
                            }
                        });
                        let _ = sse_tx.send(Ok(Event::default().event("message_delta").data(mdelta.to_string())));
                        let _ = sse_tx.send(Ok(Event::default().event("message_stop").data(json!({"type":"message_stop"}).to_string())));
                        break;
                    }
                    StreamEvent::Error(e) => {
                        let err = json!({"type":"error","error":{"type":"api_error","message":e}});
                        let _ = sse_tx.send(Ok(Event::default().event("error").data(err.to_string())));
                        break;
                    }
                }
            }
        });
        let stream = tokio_stream::wrappers::UnboundedReceiverStream::new(sse_rx);
        return Sse::new(stream)
            .keep_alive(KeepAlive::default())
            .into_response();
    }

    let mut tokens: Vec<(u32, String)> = Vec::new();
    let mut prompt_tokens = 0;
    let mut cached_tokens = 0;
    let mut completion_tokens = 0;
    let mut stop_reason = "end_turn".to_string();

    while let Some(ev) = rx.recv().await {
        match ev {
            StreamEvent::Token { id, text, .. } => tokens.push((id, text)),
            StreamEvent::Done {
                prompt_tokens: pt,
                cached_tokens: ct,
                completion_tokens: gt,
                finish_reason,
                ..
            } => {
                prompt_tokens = pt;
                cached_tokens = ct;
                completion_tokens = gt;
                if finish_reason == "length" {
                    stop_reason = "max_tokens".to_string();
                }
                break;
            }
            StreamEvent::Error(e) => {
                return (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(json!({"type": "error", "error": {"message": e}})),
                )
                    .into_response();
            }
        }
    }

    let raw = joined_token_text(&tokens);
    let parsed = parse_assistant_tokens_ex(&tokens, st.control_ids, anth_thinking, tools_owned.as_deref(), req_id);
    if stop_reason != "max_tokens" {
        record_raw_turn(
            &st.raw_turn_cache,
            anth_thinking,
            &raw,
            None,
            None,
            &parsed,
            tools_owned.as_deref(),
        );
    }
    let mut content = Vec::new();
    if let Some(rc) = parsed.reasoning {
        if !rc.is_empty() {
            content.push(json!({"type": "thinking", "thinking": rc}));
        }
    }
    if !parsed.content.is_empty() {
        content.push(json!({"type": "text", "text": parsed.content}));
    }
    if !parsed.tool_calls.is_empty() {
        stop_reason = "tool_use".to_string();
        for tc in parsed.tool_calls {
            let inp: Value = serde_json::from_str(&tc.arguments).unwrap_or_else(|_| json!({}));
            content.push(json!({"type": "tool_use", "id": tc.id, "name": tc.name, "input": inp}));
        }
    }

    Json(json!({
        "id": msg_id,
        "type": "message",
        "role": "assistant",
        "model": model_id,
        "content": content,
        "stop_reason": stop_reason,
        "usage": {
            "input_tokens": prompt_tokens.saturating_sub(cached_tokens),
            "cache_read_input_tokens": cached_tokens,
            "output_tokens": completion_tokens
        }
    }))
    .into_response()
}

pub async fn run_http_server(addr: SocketAddr, state: Arc<AppState>) -> anyhow::Result<()> {
    let app = Router::new()
        .route("/health", get(health_handler))
        .route("/v1/health", get(health_handler))
        .route("/metrics", get(metrics_handler))
        .route("/v1/models", get(models_handler))
        .route("/v1/chat/completions", post(chat_completions_handler))
        .route("/v1/messages", post(anthropic_messages_handler))
        .layer(DefaultBodyLimit::max(64 * 1024 * 1024))
        .with_state(state);

    use axum::serve::ListenerExt as _;
    let listener = tokio::net::TcpListener::bind(addr).await?.tap_io(|tcp| {
        if let Err(err) = tcp.set_nodelay(true) {
            tracing::warn!("failed to set TCP_NODELAY on accepted socket: {}", err);
        }
    });
    tracing::info!("Glimmer Forge HTTP/SSE server listening on http://{}", addr);
    axum::serve(listener, app).await?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{record_raw_turn, parse_openai_logprobs_params};
    use crate::chat::{ChatMessage, ParsedAssistantOutput, ParsedToolCall, RawTurnCache};
    use serde_json::{json, Value};
    use std::sync::RwLock;

    #[test]
    fn openai_logprobs_validation_matrix() {
        assert_eq!(parse_openai_logprobs_params(None, None), Ok(None));
        assert_eq!(parse_openai_logprobs_params(Some(&json!(null)), None), Ok(None));
        assert_eq!(parse_openai_logprobs_params(Some(&json!(false)), None), Ok(None));
        assert_eq!(parse_openai_logprobs_params(Some(&json!(true)), None), Ok(Some(0)));
        assert_eq!(parse_openai_logprobs_params(Some(&json!(true)), Some(&json!(0))), Ok(Some(0)));
        assert_eq!(parse_openai_logprobs_params(Some(&json!(true)), Some(&json!(20))), Ok(Some(20)));

        // Reject invalid types/ranges/combinations -> 400
        assert!(parse_openai_logprobs_params(Some(&json!("yes")), None).is_err());
        assert!(parse_openai_logprobs_params(Some(&json!(1)), None).is_err());
        assert!(parse_openai_logprobs_params(Some(&json!(true)), Some(&json!(21))).is_err());
        assert!(parse_openai_logprobs_params(Some(&json!(true)), Some(&json!(-1))).is_err());
        assert!(parse_openai_logprobs_params(Some(&json!(true)), Some(&json!(1.5))).is_err());
        assert!(parse_openai_logprobs_params(Some(&json!(true)), Some(&json!("5"))).is_err());
        assert!(parse_openai_logprobs_params(None, Some(&json!(0))).is_err());
        assert!(parse_openai_logprobs_params(Some(&json!(false)), Some(&json!(5))).is_err());
    }

    #[test]
    fn record_raw_turn_inserts_canonical_and_streamed_fingerprints() {
        let tools = vec![json!({"type": "function", "function": {"name": "bash", "parameters": {"type": "object", "properties": {"command": {"type": "string"}}}}})];
        let parsed = ParsedAssistantOutput {
            reasoning: Some("Run it.".to_string()),
            content: String::new(),
            tool_calls: vec![ParsedToolCall {
                id: "call_1_1".to_string(),
                // Deliberately un-normalized: canonical insert must map it to `bash`.
                name: "bash.bash".to_string(),
                arguments: " { \"command\" : \"pwd\" } ".to_string(),
            }],
        };
        let cache = RwLock::new(RawTurnCache::default());
        record_raw_turn(
            &cache,
            true,
            "Run it.",
            Some("\nRun it.\n"),
            Some(""),
            &parsed,
            Some(&tools),
        );
        // Lookup echoes the normalized name and compact JSON: exact insert key
        // differs (bash.bash + spaced args), canonical lookup must still hit.
        let msgs = vec![
            ChatMessage {
                role: "user".into(),
                content: Value::String("go".into()),
                reasoning_content: None,
                tool_calls: None,
                tool_call_id: None,
                name: None,
            },
            ChatMessage {
                role: "assistant".into(),
                content: Value::String("".into()),
                reasoning_content: Some("Run it.".to_string()),
                tool_calls: Some(vec![json!({
                    "id": "call_1_1",
                    "type": "function",
                    "function": { "name": "bash", "arguments": "{\"command\":\"pwd\"}" }
                })]),
                tool_call_id: None,
                name: None,
            },
        ];
        let guard = cache.read().unwrap();
        let parts = crate::chat::render_muse_chat_chunks_with_replay(
            &msgs,
            Some(&tools),
            true,
            512,
            Some(&*guard),
        );
        let crate::chat::PromptPart::TextChunk(ref chunk) = parts[2] else {
            panic!("expected assistant chunk");
        };
        assert!(chunk.contains("Run it."));
    }
}
