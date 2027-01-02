//! `/v1/messages` handler and its non-streaming response.

use super::openai::atem_tool_grammar_lark;
use super::types::{
    anthropic_default_max_tokens, anthropic_error_response, anthropic_invalid_request,
    anthropic_rejection_response, anthropic_scheduler_error,
    parse_anthropic_thinking_with_default, tag_reject_reason, validate_tools, AnthropicReq,
};
use super::validation::{
    parse_stop_sequences, validate_anthropic_system, validate_max_tokens, ParamError,
    SamplingInput,
};

fn anthropic_param_error(e: &ParamError, reason: &'static str) -> Response {
    tag_reject_reason(anthropic_invalid_request(&e.message), reason)
}
use axum::http::StatusCode;
use axum::Extension;
use tower_http::request_id::RequestId;
use super::telemetry::{
    correlation_id_from_request, diag_outcome_from_finish_reason, record_request_summary,
    sanitize_log_text, summary_request_id, RequestLogMeta,
};
use super::{
    joined_token_text, mark_request_summary_emitted, record_raw_turn, try_enqueue_request,
    HttpState,
};
use tokio::sync::mpsc::error::TrySendError;
use crate::chat::{
    atem_grammar_enabled, parse_assistant_tokens_ex, render_muse_chat_chunks_with_replay,
    ChatMessage,
};
use crate::scheduler::{GenRequest, StreamEvent};
use axum::extract::rejection::JsonRejection;
use axum::extract::State;
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde_json::{json, Value};
use std::sync::Arc;
use tokio::sync::mpsc;

pub(crate) async fn anthropic_messages_handler(
    State(st): State<Arc<HttpState>>,
    Extension(request_id_ext): Extension<RequestId>,
    payload: Result<Json<AnthropicReq>, JsonRejection>,
) -> Response {
    crate::cuda::set_endpoint("anthropic_messages");
    let t_http_recv = std::time::Instant::now();
    let Json(req) = match payload {
        Ok(j) => j,
        Err(rej) => return anthropic_rejection_response(&rej),
    };

    if let Err(msg) = validate_tools(req.tools.as_deref()) {
        return tag_reject_reason(anthropic_invalid_request(&msg), "invalid_tools");
    }
    if let Err(e) = validate_anthropic_system(req.system.as_ref()) {
        return anthropic_param_error(&e, "invalid_system");
    }
    let seed = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(42);
    let params = match (SamplingInput {
        temperature: req.temperature,
        top_p: req.top_p,
        min_p: None,
        top_k: req.top_k,
    })
    .validate_and_build(seed)
    {
        Ok(p) => p,
        Err(e) => return anthropic_param_error(&e, "invalid_sampling"),
    };
    // Validate only an explicitly-supplied value; an omitted value gets
    // the 4096 default clamped to max_ctx (parity with OpenAI, which
    // validates only `Some(...)` and defaults an omitted limit later).
    let max_ctx = st.app.sched.metrics.max_ctx;
    if let Err(e) = validate_max_tokens("max_tokens", req.max_tokens, max_ctx) {
        return anthropic_param_error(&e, "invalid_max_tokens");
    }
    let max_tokens = req.max_tokens.unwrap_or_else(|| anthropic_default_max_tokens(max_ctx));
    let stop_strings = match parse_stop_sequences("stop_sequences", req.stop_sequences.as_ref()) {
        Ok(s) => s,
        Err(e) => return anthropic_param_error(&e, "invalid_stop"),
    };

    let (anth_thinking, anth_strength) =
        match parse_anthropic_thinking_with_default(
            req.thinking.as_ref(),
            req.reasoning_effort.as_deref(),
            st.default_reasoning_strength,
        ) {
            Ok(v) => v,
            Err(msg) => {
                return tag_reject_reason(
                    anthropic_invalid_request(&msg),
                    "invalid_thinking",
                )
            }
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
            return tag_reject_reason(
                anthropic_error_response(
                    StatusCode::SERVICE_UNAVAILABLE,
                    "api_error",
                    "grammar engine unavailable",
                ),
                "grammar_engine_unavailable",
            );
        }
        if let (Some(ge), Some(tools)) = (st.grammar.as_ref(), tools_owned.as_deref()) {
            match atem_tool_grammar_lark(tools) {
                Ok(lark) => match ge.compile_lark(lark) {
                    Ok(m) => Some(m),
                    Err(e) => {
                        return tag_reject_reason(
                            anthropic_invalid_request(&format!(
                                "ATEM grammar compilation failed: {}",
                                e
                            )),
                            "invalid_tools",
                        );
                    }
                },
                Err(msg) => {
                    return tag_reject_reason(
                        anthropic_invalid_request(&msg),
                        "invalid_tools",
                    )
                }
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
            Err(msg) => {
                return tag_reject_reason(
                    anthropic_invalid_request(&msg),
                    "invalid_messages",
                )
            }
        }
    };
    let (reserve_policy, reasoning_limit, reasoning_close_tokens) = if anth_thinking {
        match st.tok.as_deref() {
            Some(tok) => match crate::answer_reserve::plan_reasoning_budget(
                tok,
                crate::chat::MuseControlIds::from_tokenizer(tok),
                max_tokens,
                st.thinking_answer_reserve,
            ) {
                Ok(plan) => (
                    st.thinking_answer_reserve,
                    plan.reasoning_limit,
                    plan.close_tokens,
                ),
                Err(crate::answer_reserve::ReservePlanError::InvalidRequest(msg)) => {
                    return tag_reject_reason(
                        anthropic_invalid_request(&msg),
                        "invalid_thinking_answer_reserve",
                    );
                }
                Err(crate::answer_reserve::ReservePlanError::Model(msg)) => {
                    return tag_reject_reason(
                        anthropic_error_response(
                            StatusCode::INTERNAL_SERVER_ERROR,
                            "api_error",
                            &msg,
                        ),
                        "thinking_answer_reserve_unavailable",
                    );
                }
            },
            None => {
                tracing::warn!(
                    "thinking answer reserve disabled: server has no tokenizer configured to resolve Muse control tokens"
                );
                (crate::answer_reserve::ReservePolicy::Fixed(0), 0, Vec::new())
            }
        }
    } else {
        (crate::answer_reserve::ReservePolicy::Fixed(0), 0, Vec::new())
    };
    let (tx, mut rx) = mpsc::unbounded_channel();
    let req_id = match try_enqueue_request(
        &st.app.sched,
        GenRequest {
            id: 0,
            prompt_parts,
            max_tokens,
            params,
            stop_strings,
            json_mode: false,
            grammar: compiled_grammar,
            started_in_thinking: anth_thinking,
            reserve_policy,
            reasoning_limit,
            reasoning_close_tokens,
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
            return tag_reject_reason(
                anthropic_error_response(
                    StatusCode::SERVICE_UNAVAILABLE,
                    "api_error",
                    "server overloaded",
                ),
                "server_overloaded",
            );
        }
        Err(TrySendError::Closed(_)) => {
            return tag_reject_reason(
                anthropic_error_response(
                    StatusCode::SERVICE_UNAVAILABLE,
                    "api_error",
                    "server overloaded",
                ),
                "server_overloaded",
            );
        }
    };
    let msg_id = format!("msg_{}", req_id);
    let correlation_id = correlation_id_from_request(&request_id_ext, req_id);

    if stream_mode {
        return super::stream::anthropic_sse(
            &st,
            rx,
            req_id,
            correlation_id,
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
                record_request_summary(
                    &st.diagnostics,
                    req_id,
                    "anthropic_messages",
                    false,
                    diag_outcome_from_finish_reason(&finish_reason),
                    prompt_tokens,
                    cached_tokens,
                    completion_tokens,
                    Some(&timings),
                    RequestLogMeta {
                        correlation_id: Some(&correlation_id),
                        model: &model_id,
                        finish_reason: Some(&finish_reason),
                        error: None,
                        status: None,
                    },
                );
                saw_done = true;
                break;
            }
            StreamEvent::Error(e) => {
                let status = if super::types::is_context_length_error(&e) {
                    400
                } else {
                    500
                };
                record_request_summary(
                    &st.diagnostics,
                    req_id,
                    "anthropic_messages",
                    false,
                    "error",
                    prompt_tokens,
                    cached_tokens,
                    tokens.len(),
                    None,
                    RequestLogMeta {
                        correlation_id: Some(&correlation_id),
                        model: &model_id,
                        finish_reason: Some("error"),
                        error: Some(&e),
                        status: Some(status),
                    },
                );
                tracing::error!(
                    request_id = %summary_request_id(&st.diagnostics, req_id),
                    correlation_id = %correlation_id,
                    req_id = req_id,
                    endpoint = "anthropic_messages",
                    status = status,
                    error = %sanitize_log_text(&e, 240),
                    "HTTP request error"
                );
                return mark_request_summary_emitted(anthropic_scheduler_error(&e));
            }
        }
    }
    if !saw_done {
        let err = "inference stream closed unexpectedly";
        record_request_summary(
            &st.diagnostics,
            req_id,
            "anthropic_messages",
            false,
            "error",
            prompt_tokens,
            cached_tokens,
            tokens.len(),
            None,
            RequestLogMeta {
                correlation_id: Some(&correlation_id),
                model: &model_id,
                finish_reason: Some("error"),
                error: Some(err),
                status: Some(500),
            },
        );
        return mark_request_summary_emitted(anthropic_scheduler_error(err));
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
