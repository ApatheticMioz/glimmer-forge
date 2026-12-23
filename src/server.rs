//! Production Zero-Stall OpenAI (`/v1/chat/completions`, `/v1/models`)
//! + Anthropic (`/v1/messages`) HTTP/SSE + `/health` + `/metrics` Server (Axum)!

use crate::chat::{parse_assistant_output, render_muse_chat_chunks, ChatMessage};
use crate::cuda::vram_info;
use crate::scheduler::{EngineSchedulerHandle, GenRequest, StreamEvent};
use crate::spec::SampleParams;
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
use std::sync::Arc;
use tokio::sync::mpsc;

pub struct AppState {
    pub sched: EngineSchedulerHandle,
    pub aliases: Vec<String>,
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
}

fn default_anth_max() -> usize { 4096 }

fn parse_stops(v: &Option<Value>) -> Vec<String> {
    match v {
        Some(Value::String(s)) => vec![s.clone()],
        Some(Value::Array(arr)) => arr.iter().filter_map(|x| x.as_str().map(|s| s.to_string())).collect(),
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
    let mut data = Vec::new();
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
        "vram_used_mib": total.saturating_sub(free) / (1024 * 1024),
        "vram_free_mib": free / (1024 * 1024),
    }))
}

async fn chat_completions_handler(
    State(st): State<Arc<AppState>>,
    Json(req): Json<ChatCompletionReq>,
) -> Response {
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

    let prompt_parts = render_muse_chat_chunks(
        &req.messages,
        req.tools.as_deref(),
        start_thinking,
        strength,
    );
    let max_tokens = req.max_completion_tokens.or(req.max_tokens).unwrap_or(8192);
    let stop_strings = parse_stops(&req.stop);
    let stream_mode = req.stream.unwrap_or(false);

    let (tx, mut rx) = mpsc::unbounded_channel();
    let req_id = st.sched.submit(GenRequest {
        id: 0,
        prompt_parts,
        max_tokens,
        params,
        stop_strings,
        json_mode,
        started_in_thinking: start_thinking,
        tx,
    });

    let cid = format!("chatcmpl-{}", req_id);

    if stream_mode {
        let (sse_tx, sse_rx) = mpsc::unbounded_channel::<Result<Event, Infallible>>();
        let sse_prefix = format!(
            "{{\"id\":\"{}\",\"object\":\"chat.completion.chunk\",\"model\":\"{}\",\"choices\":[{{\"index\":0,\"delta\":{{",
            cid, model_id
        );
        tokio::spawn(async move {
            let mut in_thinking = start_thinking;
            let mut raw_buf = String::new();
            let mut switch_pending = String::new();
            let send_delta = |key: &str, val: &str| {
                if let Ok(esc) = serde_json::to_string(val) {
                    let mut s = String::with_capacity(sse_prefix.len() + key.len() + esc.len() + 32);
                    s.push_str(&sse_prefix);
                    s.push('"'); s.push_str(key); s.push_str("\":"); s.push_str(&esc);
                    s.push_str("},\"finish_reason\":null}]}");
                    let _ = sse_tx.send(Ok(Event::default().data(s)));
                }
            };

            while let Some(ev) = rx.recv().await {
                match ev {
                    StreamEvent::Token { text, .. } => {
                        raw_buf.push_str(&text);
                        if in_thinking {
                            switch_pending.push_str(&text);
                            if let Some(pos) = switch_pending.find("<|start|>assistant to=") {
                                let rest = &switch_pending[pos + "<|start|>assistant to=".len()..];
                                if let Some(msg_end) = rest.find("<|message|>") {
                                    let is_user_target = rest[..msg_end].trim() == "user";
                                    let before = switch_pending[..pos]
                                        .replace("<|eom|>", "")
                                        .replace("<|eot|>", "")
                                        .to_string();
                                    let after = rest[msg_end + "<|message|>".len()..].to_string();
                                    in_thinking = false;
                                    switch_pending.clear();
                                    if !before.is_empty() {
                                        send_delta("reasoning_content", &before);
                                    }
                                    if is_user_target && !after.is_empty() && !after.contains("<|eot|>") && !after.contains("<|eom|>") {
                                        send_delta("content", &after);
                                    }
                                }
                            } else if !switch_pending.contains("<|eot|>")
                                && !switch_pending.contains("<|eom|>")
                                && !switch_pending.contains("<|start|>")
                            {
                                let flush = std::mem::take(&mut switch_pending);
                                send_delta("reasoning_content", &flush);
                            }
                        } else if !text.contains("<|eot|>")
                            && !text.contains("<|eom|>")
                            && !text.contains("<|end_of_text|>")
                            && !text.contains("<|start|>")
                            && !raw_buf.contains("<atem:function_calls>")
                        {
                            send_delta("content", &text);
                        }
                    }
                    StreamEvent::Done { prompt_tokens, cached_tokens, completion_tokens, ttft_ms, gen_ms, finish_reason } => {
                        // Flush any held non-control reasoning suffix before closing stream
                        if in_thinking && !switch_pending.is_empty() {
                            let rem = switch_pending
                                .replace("<|eom|>", "")
                                .replace("<|eot|>", "")
                                .replace("<|end_of_text|>", "");
                            if !rem.is_empty() && !rem.contains("<|start|>") {
                                send_delta("reasoning_content", &rem);
                            }
                        }
                        let parsed = parse_assistant_output(&raw_buf, start_thinking);
                        let mut fin = finish_reason;
                        if !parsed.tool_calls.is_empty() {
                            fin = "tool_calls".to_string();
                            let tcs: Vec<Value> = parsed.tool_calls.iter().enumerate().map(|(i, tc)| {
                                json!({
                                    "index": i,
                                    "id": tc.id,
                                    "type": "function",
                                    "function": { "name": tc.name, "arguments": tc.arguments }
                                })
                            }).collect();
                            let tc_chunk = json!({
                                "id": cid, "object": "chat.completion.chunk", "model": model_id,
                                "choices": [{"index": 0, "delta": {"tool_calls": tcs}, "finish_reason": null}]
                            });
                            let _ = sse_tx.send(Ok(Event::default().data(tc_chunk.to_string())));
                        }
                        let final_chunk = json!({
                            "id": cid, "object": "chat.completion.chunk", "model": model_id,
                            "choices": [{"index": 0, "delta": {}, "finish_reason": fin}],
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
                        break;
                    }
                }
            }
        });
        let stream = tokio_stream::wrappers::UnboundedReceiverStream::new(sse_rx);
        Sse::new(stream).keep_alive(KeepAlive::default()).into_response()
    } else {
        let mut raw = String::new();
        let mut prompt_tokens = 0;
        let mut cached_tokens = 0;
        let mut completion_tokens = 0;
        let mut ttft_ms = 0.0;
        let mut gen_ms = 0.0;
        let mut finish_reason = "stop".to_string();

        while let Some(ev) = rx.recv().await {
            match ev {
                StreamEvent::Token { text, .. } => raw.push_str(&text),
                StreamEvent::Done { prompt_tokens: pt, cached_tokens: ct, completion_tokens: gt, ttft_ms: tm, gen_ms: gm, finish_reason: fr } => {
                    prompt_tokens = pt;
                    cached_tokens = ct;
                    completion_tokens = gt;
                    ttft_ms = tm;
                    gen_ms = gm;
                    finish_reason = fr;
                    break;
                }
                StreamEvent::Error(e) => {
                    tracing::error!("HTTP request error: {}", e);
                    return (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"error": {"message": e}}))).into_response();
                }
            }
        }

        let parsed = parse_assistant_output(&raw, start_thinking);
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

        Json(json!({
            "id": cid,
            "object": "chat.completion",
            "model": model_id,
            "choices": [{
                "index": 0,
                "message": msg,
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
    let model_id = if req.model.is_empty() { st.sched.metrics.model_name.clone() } else { req.model.clone() };
    let stream_mode = req.stream.unwrap_or(false);
    let anth_strength = match req.reasoning_effort.as_deref() {
        Some("none") | Some("off") | Some("minimal") | Some("disabled") | Some("0") => 0,
        Some("low") => 8,
        Some("medium") => 32,
        Some("high") => 256,
        Some("xhigh") | None => 512,
        _ => 512,
    };
    let anth_thinking = anth_strength > 0;
    let prompt_parts = render_muse_chat_chunks(&msgs, req.tools.as_deref(), anth_thinking, anth_strength);
    let (tx, mut rx) = mpsc::unbounded_channel();
    let req_id = st.sched.submit(GenRequest {
        id: 0,
        prompt_parts,
        max_tokens: req.max_tokens,
        params,
        stop_strings: req.stop_sequences.unwrap_or_default(),
        json_mode: false,
        started_in_thinking: anth_thinking,
        tx,
    });
    let msg_id = format!("msg_{}", req_id);

    if stream_mode {
        let (sse_tx, sse_rx) = mpsc::unbounded_channel::<Result<Event, Infallible>>();
        tokio::spawn(async move {
            let start_ev = json!({
                "type": "message_start",
                "message": {
                    "id": msg_id, "type": "message", "role": "assistant", "model": model_id,
                    "content": [], "stop_reason": null, "stop_sequence": null,
                    "usage": {"input_tokens": 0, "output_tokens": 0}
                }
            });
            let _ = sse_tx.send(Ok(Event::default().event("message_start").data(start_ev.to_string())));

            let mut raw = String::new();
            let mut in_thinking = anth_thinking;
            let mut switch_pending = String::new();
            let mut block_idx: usize = 0;
            let mut thinking_open = false;
            let mut text_open = false;

            while let Some(ev) = rx.recv().await {
                match ev {
                    StreamEvent::Token { text, .. } => {
                        raw.push_str(&text);
                        if in_thinking {
                            switch_pending.push_str(&text);
                            if let Some(pos) = switch_pending.find("<|start|>assistant to=") {
                                let rest = &switch_pending[pos + "<|start|>assistant to=".len()..];
                                if let Some(msg_end) = rest.find("<|message|>") {
                                    let is_user_target = rest[..msg_end].trim() == "user";
                                    let before = switch_pending[..pos].replace("<|eom|>", "").replace("<|eot|>", "");
                                    let after = rest[msg_end + "<|message|>".len()..].to_string();
                                    in_thinking = false;
                                    switch_pending.clear();
                                    if !before.is_empty() {
                                        if !thinking_open {
                                            thinking_open = true;
                                            let bstart = json!({"type":"content_block_start","index":block_idx,"content_block":{"type":"thinking","thinking":""}});
                                            let _ = sse_tx.send(Ok(Event::default().event("content_block_start").data(bstart.to_string())));
                                        }
                                        let d = json!({"type":"content_block_delta","index":block_idx,"delta":{"type":"thinking_delta","thinking":before}});
                                        let _ = sse_tx.send(Ok(Event::default().event("content_block_delta").data(d.to_string())));
                                    }
                                    if thinking_open {
                                        let bstop = json!({"type":"content_block_stop","index":block_idx});
                                        let _ = sse_tx.send(Ok(Event::default().event("content_block_stop").data(bstop.to_string())));
                                        thinking_open = false;
                                        block_idx += 1;
                                    }
                                    if is_user_target && !after.is_empty() && !after.contains("<|eot|>") {
                                        text_open = true;
                                        let bstart = json!({"type":"content_block_start","index":block_idx,"content_block":{"type":"text","text":""}});
                                        let _ = sse_tx.send(Ok(Event::default().event("content_block_start").data(bstart.to_string())));
                                        let d = json!({"type":"content_block_delta","index":block_idx,"delta":{"type":"text_delta","text":after}});
                                        let _ = sse_tx.send(Ok(Event::default().event("content_block_delta").data(d.to_string())));
                                    }
                                }
                            } else if !switch_pending.contains("<|eot|>") && !switch_pending.contains("<|eom|>") && !switch_pending.contains("<|start|>") {
                                let flush = std::mem::take(&mut switch_pending);
                                if !thinking_open {
                                    thinking_open = true;
                                    let bstart = json!({"type":"content_block_start","index":block_idx,"content_block":{"type":"thinking","thinking":""}});
                                    let _ = sse_tx.send(Ok(Event::default().event("content_block_start").data(bstart.to_string())));
                                }
                                let d = json!({"type":"content_block_delta","index":block_idx,"delta":{"type":"thinking_delta","thinking":flush}});
                                let _ = sse_tx.send(Ok(Event::default().event("content_block_delta").data(d.to_string())));
                            }
                        } else if !text.contains("<|eot|>") && !text.contains("<|eom|>") && !text.contains("<|end_of_text|>") && !text.contains("<|start|>") && !raw.contains("<atem:function_calls>") {
                            if !text_open {
                                text_open = true;
                                let bstart = json!({"type":"content_block_start","index":block_idx,"content_block":{"type":"text","text":""}});
                                let _ = sse_tx.send(Ok(Event::default().event("content_block_start").data(bstart.to_string())));
                            }
                            let d = json!({"type":"content_block_delta","index":block_idx,"delta":{"type":"text_delta","text":text}});
                            let _ = sse_tx.send(Ok(Event::default().event("content_block_delta").data(d.to_string())));
                        }
                    }
                    StreamEvent::Done { completion_tokens, finish_reason, .. } => {
                        if thinking_open {
                            let bstop = json!({"type":"content_block_stop","index":block_idx});
                            let _ = sse_tx.send(Ok(Event::default().event("content_block_stop").data(bstop.to_string())));
                            block_idx += 1;
                        }
                        if text_open {
                            let bstop = json!({"type":"content_block_stop","index":block_idx});
                            let _ = sse_tx.send(Ok(Event::default().event("content_block_stop").data(bstop.to_string())));
                            block_idx += 1;
                        }
                        let parsed = parse_assistant_output(&raw, anth_thinking);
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
                        let mdelta = json!({"type":"message_delta","delta":{"stop_reason":stop_reason,"stop_sequence":null},"usage":{"output_tokens":completion_tokens}});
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
        return Sse::new(stream).keep_alive(KeepAlive::default()).into_response();
    }

    let mut raw = String::new();
    let mut prompt_tokens = 0;
    let mut completion_tokens = 0;
    let mut stop_reason = "end_turn".to_string();

    while let Some(ev) = rx.recv().await {
        match ev {
            StreamEvent::Token { text, .. } => raw.push_str(&text),
            StreamEvent::Done { prompt_tokens: pt, completion_tokens: gt, finish_reason, .. } => {
                prompt_tokens = pt;
                completion_tokens = gt;
                if finish_reason == "length" { stop_reason = "max_tokens".to_string(); }
                break;
            }
            StreamEvent::Error(e) => {
                return (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"type": "error", "error": {"message": e}}))).into_response();
            }
        }
    }

    let parsed = parse_assistant_output(&raw, anth_thinking);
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
        "usage": { "input_tokens": prompt_tokens, "output_tokens": completion_tokens }
    }))
    .into_response()
}

pub async fn run_http_server(addr: SocketAddr, state: Arc<AppState>) -> anyhow::Result<()> {
    let app = Router::new()
        .route("/health", get(health_handler))
        .route("/metrics", get(metrics_handler))
        .route("/v1/models", get(models_handler))
        .route("/v1/chat/completions", post(chat_completions_handler))
        .route("/v1/messages", post(anthropic_messages_handler))
        .layer(DefaultBodyLimit::max(64 * 1024 * 1024))
        .with_state(state);

    let listener = tokio::net::TcpListener::bind(addr).await?;
    tracing::info!("Glimmer Forge HTTP/SSE server listening on http://{}", addr);
    axum::serve(listener, app).await?;
    Ok(())
}
