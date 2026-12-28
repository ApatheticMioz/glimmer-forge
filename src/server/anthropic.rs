//! `/v1/messages` handler and its non-streaming response.

use crate::chat::{parse_assistant_tokens_ex, render_muse_chat_chunks_with_replay, ChatMessage};
use crate::scheduler::{GenRequest, StreamEvent};
use crate::spec::SampleParams;
use axum::extract::State;
use axum::Json;
use axum::response::{IntoResponse, Response};
use serde_json::{json, Value};
use std::sync::Arc;
use tokio::sync::mpsc;
use super::types::AnthropicReq;
use super::{record_raw_turn, AppState};

use axum::http::StatusCode;
use super::joined_token_text;
pub(crate) async fn anthropic_messages_handler(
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
        match render_muse_chat_chunks_with_replay(
            &msgs,
            tools_owned.as_deref(),
            anth_thinking,
            anth_strength,
            rc_guard.as_deref(),
        ) {
            Ok(parts) => parts,
            Err(msg) => {
                return (
                    StatusCode::BAD_REQUEST,
                    Json(json!({
                        "type": "error",
                        "error": {
                            "type": "invalid_request_error",
                            "message": msg
                        }
                    })),
                )
                    .into_response();
            }
        }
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
        return_progress: false,
        tx,
    });
    let msg_id = format!("msg_{}", req_id);

    if stream_mode {
        return super::stream::anthropic_sse(
            st, rx, req_id, msg_id, model_id, anth_thinking, has_tools,
            tools_owned,
        );
    }


    let mut tokens: Vec<(u32, String)> = Vec::new();
    let mut prompt_tokens = 0;
    let mut cached_tokens = 0;
    let mut completion_tokens = 0;
    let mut stop_reason = "end_turn".to_string();

    while let Some(ev) = rx.recv().await {
        match ev {
            StreamEvent::PromptProgress { .. } => {}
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
