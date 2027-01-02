//! `/v1/chat/completions` handler and its non-streaming response.

use super::types::{
    count_reasoning_tokens, openai_error_response, openai_invalid_request,
    openai_rejection_response, openai_scheduler_error, parse_openai_logprobs_params,
    parse_reasoning_effort_with_default, tag_reject_reason, validate_tools,
    validate_unsupported_openai_params, ChatCompletionReq,
};
use super::validation::{
    parse_stop_sequences, validate_max_tokens, ParamError, SamplingInput,
};

fn invalid_param_response(e: &ParamError, reason: &'static str) -> Response {
    tag_reject_reason(openai_invalid_request(&e.message, Some(e.param)), reason)
}
use axum::http::StatusCode;
use axum::Extension;
use tower_http::request_id::RequestId;
use super::telemetry::{
    correlation_id_from_request, diag_outcome_from_finish_reason, record_request_summary,
    sanitize_log_text, summary_request_id, RequestLogMeta,
};
use super::{
    joined_token_text, mark_request_summary_emitted, now_unix_secs, record_raw_turn,
    try_enqueue_request, HttpState,
};
use tokio::sync::mpsc::error::TrySendError;
use crate::chat::{
    atem_grammar_enabled, build_atem_tool_grammar, parse_assistant_tokens_ex,
    render_muse_chat_chunks_with_replay,
};
use crate::scheduler::{GenRequest, StreamEvent};
use axum::extract::rejection::JsonRejection;
use axum::extract::State;
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde_json::{json, Value};
use std::sync::Arc;
use tokio::sync::mpsc;

/// Validate `response_format.json_schema.strict` / `.name` when present.
/// `strict` must be a boolean and `name` a non-empty string.
pub(crate) fn validate_json_schema_meta(rf: &Value) -> Result<(), String> {
    if let Some(js) = rf.get("json_schema") {
        if let Some(strict) = js.get("strict") {
            if !strict.is_boolean() {
                return Err("'response_format.json_schema.strict' must be a boolean".to_string());
            }
        }
        if let Some(name) = js.get("name") {
            match name {
                Value::String(s) if !s.trim().is_empty() => {}
                _ => {
                    return Err(
                        "'response_format.json_schema.name' must be a non-empty string"
                            .to_string(),
                    );
                }
            }
        }
    }
    Ok(())
}

/// Pure shape check for `response_format`: it must be an object whose `type`
/// is a non-empty string. Malformed shapes (non-object, non-string `type`,
/// or `""`) are errors here, never coerced to `"text"`.
pub(crate) fn response_format_type(rf: &Value) -> Result<&str, String> {
    if !rf.is_object() {
        return Err("'response_format' must be an object".to_string());
    }
    match rf.get("type").and_then(|v| v.as_str()) {
        Some(t) if !t.is_empty() => Ok(t),
        _ => Err("'response_format.type' must be a non-empty string".to_string()),
    }
}

/// Pure ATEM grammar decision: `None` from `build_atem_tool_grammar` means
/// the tools declare no valid tool name, which is a client error when ATEM
/// grammar is enabled rather than a silent fallthrough to unguarded
/// generation. Split out so tests can exercise it without racing
/// `GLIMMER_ATEM_GRAMMAR` env state.
pub(crate) fn atem_tool_grammar_lark(tools: &[Value]) -> Result<String, String> {
    build_atem_tool_grammar(tools).ok_or_else(|| {
        "tools must declare at least one valid tool name when GLIMMER_ATEM_GRAMMAR=1".to_string()
    })
}

/// Explicit 503 for a grammar-dependent request when no grammar engine
/// is configured, rather than silently degrading to unguarded generation.
pub(crate) fn grammar_engine_unavailable(param: &str) -> Response {
    tag_reject_reason(
        openai_error_response(
            StatusCode::SERVICE_UNAVAILABLE,
            "grammar engine unavailable",
            "server_error",
            Some(param),
            Some("grammar_engine_unavailable"),
        ),
        "grammar_engine_unavailable",
    )
}

pub(crate) async fn chat_completions_handler(
    State(st): State<Arc<HttpState>>,
    Extension(request_id_ext): Extension<RequestId>,
    payload: Result<Json<ChatCompletionReq>, JsonRejection>,
) -> Response {
    crate::cuda::set_endpoint("openai_chat");
    let t_http_recv = std::time::Instant::now();
    let Json(req) = match payload {
        Ok(j) => j,
        Err(rej) => {
            let msg = rej.body_text();
            let param = [
                "tools",
                "top_logprobs",
                "logprobs",
                "reasoning_effort",
                "stream_options",
                "max_completion_tokens",
                "max_tokens",
                "temperature",
                "top_p",
                "min_p",
                "top_k",
                "stop",
            ]
            .into_iter()
            .find(|name| msg.contains(name));
            return openai_rejection_response(&rej, param);
        }
    };

    if let Err(msg) = validate_tools(req.tools.as_deref()) {
        return tag_reject_reason(openai_invalid_request(&msg, Some("tools")), "invalid_tools");
    }

    if let Err((msg, param)) = validate_unsupported_openai_params(
        req.presence_penalty,
        req.frequency_penalty,
        req.logit_bias.as_ref(),
        req.tool_choice.as_ref(),
    ) {
        return tag_reject_reason(
            openai_invalid_request(&msg, Some(param)),
            "unsupported_parameter",
        );
    }

    // Strict sampling/stop/token validation before any prompt rendering or
    // enqueue: invalid values are rejected 400 with the parameter name.
    let seed = req.seed.unwrap_or_else(|| {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(42)
    });
    // Meta Muse Glimmer 1.5 recommended production defaults: T=1.0, top_p=0.95, top_k=64, min_p=0.0, reasoning ON!
    let params = match (SamplingInput {
        temperature: req.temperature,
        top_p: req.top_p,
        min_p: req.min_p,
        top_k: req.top_k,
    })
    .validate_and_build(seed)
    {
        Ok(p) => p,
        Err(e) => return invalid_param_response(&e, "invalid_sampling"),
    };
    let max_ctx = st.app.sched.metrics.max_ctx;
    if let Err(e) = validate_max_tokens(
        "max_completion_tokens",
        req.max_completion_tokens,
        max_ctx,
    ) {
        return invalid_param_response(&e, "invalid_max_tokens");
    }
    if let Err(e) = validate_max_tokens("max_tokens", req.max_tokens, max_ctx) {
        return invalid_param_response(&e, "invalid_max_tokens");
    }
    let stop_strings = match parse_stop_sequences("stop", req.stop.as_ref()) {
        Ok(s) => s,
        Err(e) => return invalid_param_response(&e, "invalid_stop"),
    };

    let model_id = if req.model.is_empty() {
        st.app.sched.metrics.model_name.clone()
    } else {
        req.model.clone()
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

    let effort_str = if let Some(ref s) = req.reasoning_effort {
        Some(s.as_str())
    } else if let Some(v) = req
        .chat_template_kwargs
        .as_ref()
        .and_then(|k| k.get("reasoning_effort"))
    {
        match v {
            Value::Null => None,
            Value::String(s) => Some(s.as_str()),
            _ => {
                return openai_invalid_request(
                    "'chat_template_kwargs.reasoning_effort' must be a string",
                    Some("reasoning_effort"),
                );
            }
        }
    } else {
        None
    };

    let strength = match parse_reasoning_effort_with_default(effort_str, st.default_reasoning_strength) {
        Ok(s) => s,
        Err(msg) => {
            return tag_reject_reason(
                openai_invalid_request(&msg, Some("reasoning_effort")),
                "invalid_reasoning_effort",
            )
        }
    };
    let eff_thinking = enable_thinking && strength > 0;

    let (json_mode, compiled_grammar) = match req.response_format.as_ref() {
        None | Some(Value::Null) => (false, None),
        Some(rf) => {
            let rf_type = match response_format_type(rf) {
                Ok(t) => t,
                Err(msg) => {
                    return tag_reject_reason(
                        openai_invalid_request(&msg, Some("response_format")),
                        "invalid_response_format",
                    )
                }
            };
            match rf_type {
                "text" => (false, None),
                "json_object" => {
                    let m = match st.grammar.as_ref() {
                        Some(ge) => match ge.compile_json_object() {
                            Ok(m) => Some(m),
                            Err(e) => {
                                return tag_reject_reason(
                                    openai_invalid_request(&e.to_string(), Some("response_format")),
                                    "invalid_response_format",
                                )
                            }
                        },
                        None => return grammar_engine_unavailable("response_format"),
                    };
                    (true, m)
                }
                "json_schema" => {
                    if let Err(msg) = validate_json_schema_meta(rf) {
                        return tag_reject_reason(
                            openai_invalid_request(&msg, Some("response_format")),
                            "invalid_response_format",
                        );
                    }
                    let schema = match rf
                        .get("json_schema")
                        .and_then(|js| js.get("schema"))
                        .cloned()
                    {
                        Some(s) if s.is_object() => s,
                        _ => {
                            return tag_reject_reason(
                                openai_invalid_request(
                                    "'response_format.json_schema.schema' must be a JSON object",
                                    Some("response_format"),
                                ),
                                "invalid_response_format",
                            );
                        }
                    };
                    let m = match st.grammar.as_ref() {
                        Some(ge) => match ge.compile_json_schema(schema) {
                            Ok(m) => Some(m),
                            Err(e) => {
                                return tag_reject_reason(
                                    openai_invalid_request(&e.to_string(), Some("response_format")),
                                    "invalid_response_format",
                                )
                            }
                        },
                        None => return grammar_engine_unavailable("response_format"),
                    };
                    (true, m)
                }
                other => {
                    return tag_reject_reason(
                        openai_invalid_request(
                            &format!(
                                "unsupported response_format.type '{}': expected 'text', 'json_object', or 'json_schema'",
                                other
                            ),
                            Some("response_format"),
                        ),
                        "invalid_response_format",
                    );
                }
            }
        }
    };

    // If strict JSON mode requested, skip thinking prefix so JSON starts cleanly at `{`!
    let start_thinking = eff_thinking && !json_mode;
    let tools_owned = req.tools;
    let has_tools = tools_owned.as_ref().map(|t| !t.is_empty()).unwrap_or(false);
    let compiled_grammar = if compiled_grammar.is_none() && !json_mode && has_tools && atem_grammar_enabled() {
        if st.grammar.is_none() {
            return grammar_engine_unavailable("tools");
        }
        if let (Some(ge), Some(tools)) = (st.grammar.as_ref(), tools_owned.as_deref()) {
            match atem_tool_grammar_lark(tools) {
                Ok(lark) => match ge.compile_lark(lark) {
                    Ok(m) => Some(m),
                    Err(e) => {
                        return tag_reject_reason(
                            openai_invalid_request(
                                &format!("ATEM grammar compilation failed: {}", e),
                                Some("tools"),
                            ),
                            "invalid_tools",
                        );
                    }
                },
                Err(msg) => {
                    return tag_reject_reason(
                        openai_invalid_request(&msg, Some("tools")),
                        "invalid_tools",
                    )
                }
            }
        } else {
            None
        }
    } else {
        compiled_grammar
    };

    let prompt_parts = {
        let rc_guard = st.app.raw_turn_cache.read().ok();
        match render_muse_chat_chunks_with_replay(
            &req.messages,
            tools_owned.as_deref(),
            start_thinking,
            strength,
            rc_guard.as_deref(),
            st.video_cfg.as_ref(),
        ) {
            Ok(parts) => parts,
            Err(msg) => {
                return tag_reject_reason(
                    openai_invalid_request(&msg, Some("messages")),
                    "invalid_messages",
                )
            }
        }
    };
    let max_tokens = req.max_completion_tokens.or(req.max_tokens).unwrap_or(8192);
    let stream_mode = req.stream.unwrap_or(false);
    let include_usage = req
        .stream_options
        .as_ref()
        .map(|o| o.include_usage)
        .unwrap_or(false);
    let return_progress = req.return_progress.unwrap_or(false);
    let ignore_eos = req.ignore_eos.unwrap_or(false);
    let cache_prompt = req.cache_prompt.unwrap_or(true);
    let logprobs_top_n =
        match parse_openai_logprobs_params(req.logprobs.as_ref(), req.top_logprobs.as_ref()) {
            Ok(v) => v,
            Err((msg, param)) => {
                return tag_reject_reason(
                    openai_invalid_request(&msg, Some(param)),
                    "invalid_logprobs",
                )
            }
        };
    let want_logprobs = logprobs_top_n.is_some();
    let (reserve_policy, reasoning_limit, reasoning_close_tokens) = if start_thinking {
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
                        openai_invalid_request(&msg, Some("max_tokens")),
                        "invalid_thinking_answer_reserve",
                    );
                }
                Err(crate::answer_reserve::ReservePlanError::Model(msg)) => {
                    return tag_reject_reason(
                        openai_error_response(
                            StatusCode::INTERNAL_SERVER_ERROR,
                            &msg,
                            "server_error",
                            None,
                            Some("thinking_answer_reserve_unavailable"),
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
            json_mode,
            grammar: compiled_grammar,
            started_in_thinking: start_thinking,
            reserve_policy,
            reasoning_limit,
            reasoning_close_tokens,
            logprobs_top_n,
            return_progress,
            ignore_eos,
            cache_prompt,
            t_http_recv,
            endpoint: "openai_chat",
            tx,
        },
    ) {
        Ok(id) => id,
        Err(TrySendError::Full(_)) => {
            return tag_reject_reason(
                openai_error_response(
                    StatusCode::SERVICE_UNAVAILABLE,
                    "server overloaded",
                    "server_error",
                    None,
                    Some("server_overloaded"),
                ),
                "server_overloaded",
            );
        }
        Err(TrySendError::Closed(_)) => {
            return tag_reject_reason(
                openai_error_response(
                    StatusCode::SERVICE_UNAVAILABLE,
                    "server overloaded",
                    "server_error",
                    None,
                    Some("server_overloaded"),
                ),
                "server_overloaded",
            );
        }
    };

    let cid = format!("chatcmpl-{}", req_id);
    let created = now_unix_secs();
    let correlation_id = correlation_id_from_request(&request_id_ext, req_id);

    if stream_mode {
        return super::stream::openai_sse(
            &st,
            rx,
            req_id,
            correlation_id,
            cid,
            created,
            model_id,
            start_thinking,
            has_tools,
            want_logprobs,
            include_usage,
            tools_owned,
            t_http_recv,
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

    let mut saw_done = false;
    while let Some(ev) = rx.recv().await {
        match ev {
            StreamEvent::PromptInfo { .. } | StreamEvent::PromptProgress { .. } => {}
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
                timings,
            } => {
                prompt_tokens = pt;
                cached_tokens = ct;
                completion_tokens = gt;
                ttft_ms = tm;
                gen_ms = gm;
                draft_n_accepted = dna;
                finish_reason = fr;
                logprobs_out = lps;
                st.telemetry.observe_request_phase_timings(&timings);
                record_request_summary(
                    &st.diagnostics,
                    req_id,
                    "openai_chat",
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
                    "openai_chat",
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
                    endpoint = "openai_chat",
                    status = status,
                    error = %sanitize_log_text(&e, 240),
                    "HTTP request error"
                );
                return mark_request_summary_emitted(openai_scheduler_error(&e));
            }
        }
    }
    if !saw_done {
        let err = "inference stream closed unexpectedly";
        record_request_summary(
            &st.diagnostics,
            req_id,
            "openai_chat",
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
        return mark_request_summary_emitted(openai_scheduler_error(err));
    }

    let raw = joined_token_text(&tokens);
    let reasoning_tokens =
        count_reasoning_tokens(&tokens, st.app.control_ids, start_thinking, has_tools)
            .min(completion_tokens);
    let parsed = parse_assistant_tokens_ex(
        &tokens,
        st.app.control_ids,
        start_thinking,
        tools_owned.as_deref(),
        req_id,
    );
    if finish_reason != "length" {
        record_raw_turn(
            &st.app.raw_turn_cache,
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
        "created": created,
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
    }))
    .into_response()
}
