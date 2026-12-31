//! `/v1/messages` handler and its non-streaming response.

use super::openai::atem_tool_grammar_lark;
use super::types::{
    anthropic_error_response, anthropic_invalid_request, anthropic_rejection_response,
    anthropic_scheduler_error, parse_anthropic_thinking_with_default, validate_tools,
    AnthropicReq,
};
use axum::http::StatusCode;
use super::telemetry::{diag_outcome_from_finish_reason, record_diag_request_summary};
use super::{joined_token_text, record_raw_turn, try_enqueue_request, HttpState};
use tokio::sync::mpsc::error::TrySendError;
use crate::chat::{
    atem_grammar_enabled, parse_assistant_tokens_ex, render_muse_chat_chunks_with_replay,
    ChatMessage,
};
use crate::scheduler::{GenRequest, StreamEvent};
use crate::spec::SampleParams;
use axum::extract::rejection::JsonRejection;
use axum::extract::State;
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde_json::{json, Value};
use std::sync::Arc;
use tokio::sync::mpsc;

pub(crate) async fn anthropic_messages_handler(
    State(st): State<Arc<HttpState>>,
    payload: Result<Json<AnthropicReq>, JsonRejection>,
) -> Response {
    let t_http_recv = std::time::Instant::now();
    let Json(req) = match payload {
        Ok(j) => j,
        Err(rej) => return anthropic_rejection_response(&rej),
    };

    if let Err(msg) = validate_tools(req.tools.as_deref()) {
        return anthropic_invalid_request(&msg);
    }

    let (anth_thinking, anth_strength) =
        match parse_anthropic_thinking_with_default(
            req.thinking.as_ref(),
            req.reasoning_effort.as_deref(),
            st.default_reasoning_strength,
        ) {
            Ok(v) => v,
            Err(msg) => return anthropic_invalid_request(&msg),
        };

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
        st.app.sched.metrics.model_name.clone()
    } else {
        req.model.clone()
    };
    let stream_mode = req.stream.unwrap_or(false);
    let tools_owned = req.tools;
    let has_tools = tools_owned.as_ref().map(|t| !t.is_empty()).unwrap_or(false);
    let compiled_grammar = if has_tools && atem_grammar_enabled() {
        if st.grammar.is_none() {
            return anthropic_error_response(
                StatusCode::SERVICE_UNAVAILABLE,
                "api_error",
                "grammar engine unavailable",
            );
        }
        if let (Some(ge), Some(tools)) = (st.grammar.as_ref(), tools_owned.as_deref()) {
            match atem_tool_grammar_lark(tools) {
                Ok(lark) => match ge.compile_lark(lark) {
                    Ok(m) => Some(m),
                    Err(e) => {
                        return anthropic_invalid_request(&format!(
                            "ATEM grammar compilation failed: {}",
                            e
                        ));
                    }
                },
                Err(msg) => return anthropic_invalid_request(&msg),
            }
        } else {
            None
        }
    } else {
        None
    };

    let prompt_parts = {
        let rc_guard = st.app.raw_turn_cache.read().ok();
        match render_muse_chat_chunks_with_replay(
            &msgs,
            tools_owned.as_deref(),
            anth_thinking,
            anth_strength,
            rc_guard.as_deref(),
            st.video_cfg.as_ref(),
        ) {
            Ok(parts) => parts,
            Err(msg) => return anthropic_invalid_request(&msg),
        }
    };
    let (tx, mut rx) = mpsc::unbounded_channel();
    let req_id = match try_enqueue_request(
        &st.app.sched,
        GenRequest {
            id: 0,
            prompt_parts,
            max_tokens: req.max_tokens,
            params,
            stop_strings: req.stop_sequences.unwrap_or_default(),
            json_mode: false,
            grammar: compiled_grammar,
            started_in_thinking: anth_thinking,
            logprobs_top_n: None,
            return_progress: false,
            ignore_eos: false,
            cache_prompt: true,
            t_http_recv,
            endpoint: "anthropic_messages",
            tx,
        },
    ) {
        Ok(id) => id,
        Err(TrySendError::Full(_)) => {
            return anthropic_error_response(
                StatusCode::SERVICE_UNAVAILABLE,
                "api_error",
                "server overloaded",
            );
        }
        Err(TrySendError::Closed(_)) => {
            return anthropic_error_response(
                StatusCode::SERVICE_UNAVAILABLE,
                "api_error",
                "server overloaded",
            );
        }
    };
    let msg_id = format!("msg_{}", req_id);

    if stream_mode {
        return super::stream::anthropic_sse(
            &st,
            rx,
            req_id,
            msg_id,
            model_id,
            anth_thinking,
            has_tools,
            tools_owned,
            t_http_recv,
        );
    }

    let mut tokens: Vec<(u32, String)> = Vec::new();
    let mut prompt_tokens = 0;
    let mut cached_tokens = 0;
    let mut completion_tokens = 0;
    let mut stop_reason = "end_turn".to_string();
    let stop_sequence: Option<String> = None;

    let mut saw_done = false;
    while let Some(ev) = rx.recv().await {
        match ev {
            StreamEvent::PromptInfo { .. } | StreamEvent::PromptProgress { .. } => {}
            StreamEvent::Token { id, text, .. } => tokens.push((id, text)),
            StreamEvent::Done {
                prompt_tokens: pt,
                cached_tokens: ct,
                completion_tokens: gt,
                ttft_ms: _,
                gen_ms: _,
                finish_reason,
                timings,
                ..
            } => {
                prompt_tokens = pt;
                cached_tokens = ct;
                completion_tokens = gt;
                if finish_reason == "length" {
                    stop_reason = "max_tokens".to_string();
                }
                st.telemetry.observe_request_phase_timings(&timings);
                record_diag_request_summary(
                    &st.diagnostics,
                    req_id,
                    "anthropic_messages",
                    false,
                    diag_outcome_from_finish_reason(&finish_reason),
                    prompt_tokens,
                    cached_tokens,
                    completion_tokens,
                    Some(&timings),
                );
                saw_done = true;
                break;
            }
            StreamEvent::Error(e) => {
                record_diag_request_summary(
                    &st.diagnostics,
                    req_id,
                    "anthropic_messages",
                    false,
                    "error",
                    prompt_tokens,
                    cached_tokens,
                    tokens.len(),
                    None,
                );
                return anthropic_scheduler_error(&e);
            }
        }
    }
    if !saw_done {
        record_diag_request_summary(
            &st.diagnostics,
            req_id,
            "anthropic_messages",
            false,
            "error",
            prompt_tokens,
            cached_tokens,
            tokens.len(),
            None,
        );
        return anthropic_scheduler_error("inference stream closed unexpectedly");
    }

    let raw = joined_token_text(&tokens);
    let parsed = parse_assistant_tokens_ex(
        &tokens,
        st.app.control_ids,
        anth_thinking,
        tools_owned.as_deref(),
        req_id,
    );
    if stop_reason != "max_tokens" {
        record_raw_turn(
            &st.app.raw_turn_cache,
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
        "stop_sequence": stop_sequence,
        "usage": {
            "input_tokens": prompt_tokens.saturating_sub(cached_tokens),
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": cached_tokens,
            "output_tokens": completion_tokens
        }
    }))
    .into_response()
}
