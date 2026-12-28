//! `/v1/chat/completions` handler and its non-streaming response.

use crate::chat::{parse_assistant_tokens_ex, render_muse_chat_chunks_with_replay, ChatMessage};
use crate::scheduler::{GenRequest, StreamEvent};
use crate::spec::SampleParams;
use axum::extract::rejection::JsonRejection;
use axum::extract::State;
use axum::http::StatusCode;
use axum::Json;
use axum::response::{IntoResponse, Response};
use serde_json::{json, Value};
use std::sync::Arc;
use tokio::sync::mpsc;
use super::types::{openai_invalid_request, parse_openai_logprobs_params, parse_stops, ChatCompletionReq};
use super::{record_raw_turn, AppState};

use super::joined_token_text;

/// The schema of a `json_schema` response format as a system message. JSON mode enforces the syntax only, so the
/// model has to read which fields are wanted.
fn json_schema_message(format: &Value) -> Option<ChatMessage> {
    let schema = format.get("json_schema")?.get("schema").filter(|s| s.is_object())?;
    Some(ChatMessage {
        role: "system".into(),
        content: format!("Reply only with JSON that follows this JSON Schema, without a code fence:\n{schema}").into(),
        reasoning_content: None,
        tool_calls: None,
        tool_call_id: None,
        name: None,
    })
}

pub(crate) async fn chat_completions_handler(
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
    let mut messages = req.messages;
    if let Some(m) = req.response_format.as_ref().and_then(json_schema_message) {
        messages.push(m);
    }
    let tools_owned = req.tools;
    let has_tools = tools_owned.as_ref().map(|t| !t.is_empty()).unwrap_or(false);

    let prompt_parts = {
        let rc_guard = st.raw_turn_cache.read().ok();
        render_muse_chat_chunks_with_replay(
            &messages,
            tools_owned.as_deref(),
            start_thinking,
            strength,
            rc_guard.as_deref(),
        )
    };
    let max_tokens = req.max_completion_tokens.or(req.max_tokens).unwrap_or(8192);
    let stop_strings = parse_stops(&req.stop);
    let stream_mode = req.stream.unwrap_or(false);
    let return_progress = req.return_progress.unwrap_or(false);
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
        return_progress,
        tx,
    });

    let cid = format!("chatcmpl-{}", req_id);

    if stream_mode {
        return super::stream::openai_sse(
            st, rx, req_id, cid, model_id, start_thinking, has_tools,
            want_logprobs, tools_owned,
        );
    }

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
            StreamEvent::PromptProgress { .. } => {}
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn json_schema_reaches_the_prompt_in_its_own_key_order() {
        let format = json!({"type": "json_schema", "json_schema": {"name": "A", "schema": {
            "type": "object", "properties": {"summary": {"type": "string"}, "impact": {"type": "string"}}, "required": ["summary"]
        }}});
        let m = json_schema_message(&format).unwrap();
        assert_eq!(m.role, "system");
        assert!(m.content.as_str().unwrap().ends_with(
            r#"{"type":"object","properties":{"summary":{"type":"string"},"impact":{"type":"string"}},"required":["summary"]}"#
        ));
        assert!(json_schema_message(&json!({"type": "json_object"})).is_none());
        assert!(json_schema_message(&json!({"type": "json_schema", "json_schema": {"name": "A"}})).is_none());
    }
}
