//! OpenAI, Anthropic, and discovery request DTOs plus strict validation helpers.

use crate::chat::{ChatMessage, MuseControlIds, MuseStreamParser};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde::Deserialize;
use serde_json::{json, Value};

#[derive(Debug, Deserialize)]
pub struct StreamOptions {
    #[serde(default)]
    pub include_usage: bool,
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
    pub stream_options: Option<StreamOptions>,
    #[serde(default)]
    pub return_progress: Option<bool>,
    #[serde(default)]
    pub ignore_eos: Option<bool>,
    #[serde(default)]
    pub cache_prompt: Option<bool>,
    #[serde(default)]
    pub stop: Option<Value>,
    #[serde(default)]
    pub tools: Option<Vec<Value>>,
    #[serde(default)]
    pub tool_choice: Option<Value>,
    #[serde(default)]
    pub response_format: Option<Value>,
    #[serde(default)]
    pub enable_thinking: Option<bool>,
    #[serde(default)]
    pub chat_template_kwargs: Option<Value>,
    #[serde(default)]
    pub reasoning_effort: Option<String>,
    #[serde(default)]
    pub presence_penalty: Option<f32>,
    #[serde(default)]
    pub frequency_penalty: Option<f32>,
    #[serde(default)]
    pub logit_bias: Option<Value>,
    #[serde(default)]
    pub logprobs: Option<Value>,
    #[serde(default)]
    pub top_logprobs: Option<Value>,
}

/// Strictly map `reasoning_effort` to Meta Muse Glimmer 1.5 chat-template strength.
/// Returns `Err` for any unknown string instead of silently defaulting to `xhigh`.
fn parse_reasoning_effort_value(effort: &str) -> Result<u32, String> {
    match effort {
        "none" | "off" | "minimal" | "disabled" | "0" => Ok(0),
        "low" => Ok(8),
        "medium" => Ok(32),
        "high" => Ok(256),
        "xhigh" => Ok(512),
        other => Err(format!(
            "invalid 'reasoning_effort' value '{}': expected one of none, off, minimal, disabled, 0, low, medium, high, xhigh",
            other
        )),
    }
}

/// Strictly parse `GLIMMER_DEFAULT_REASONING_EFFORT` (unset -> `xhigh` = 512).
pub fn parse_default_reasoning_effort(raw: Option<&str>) -> Result<u32, String> {
    match raw {
        None => Ok(512),
        Some(v) => parse_reasoning_effort_value(v.trim()).map_err(|e| {
            format!("invalid GLIMMER_DEFAULT_REASONING_EFFORT: {}", e)
        }),
    }
}

/// Read and strictly validate `GLIMMER_DEFAULT_REASONING_EFFORT` from the environment.
pub fn resolve_default_reasoning_effort() -> Result<u32, String> {
    match std::env::var("GLIMMER_DEFAULT_REASONING_EFFORT") {
        Ok(raw) => parse_default_reasoning_effort(Some(&raw)),
        Err(std::env::VarError::NotPresent) => Ok(512),
        Err(e) => Err(format!("failed to read GLIMMER_DEFAULT_REASONING_EFFORT: {}", e)),
    }
}

/// Strictly map optional `reasoning_effort` with an explicit fallback strength.
pub fn parse_reasoning_effort_with_default(effort: Option<&str>, default_strength: u32) -> Result<u32, String> {
    match effort {
        None => Ok(default_strength),
        Some(s) => parse_reasoning_effort_value(s),
    }
}

/// Strictly map `reasoning_effort` to Meta Muse Glimmer 1.5 chat-template strength.
/// Defaults to `xhigh` (512) when omitted; returns `Err` for any unknown string.
#[allow(dead_code)]
pub fn parse_reasoning_effort(effort: Option<&str>) -> Result<u32, String> {
    parse_reasoning_effort_with_default(effort, 512)
}

/// Reject unsupported OpenAI sampling/tool-choice controls with an explicit HTTP 400
/// rather than silently ignoring them. Exact no-op values (`0.0`, `{}`, `"auto"`, `null`)
/// are accepted.
pub fn validate_unsupported_openai_params(
    presence_penalty: Option<f32>,
    frequency_penalty: Option<f32>,
    logit_bias: Option<&Value>,
    tool_choice: Option<&Value>,
) -> Result<(), (String, &'static str)> {
    if let Some(pp) = presence_penalty {
        if !pp.is_finite() || pp != 0.0 {
            return Err((
                format!(
                    "'presence_penalty' ({}) is not supported (only 0.0 or omitted is allowed)",
                    pp
                ),
                "presence_penalty",
            ));
        }
    }
    if let Some(fp) = frequency_penalty {
        if !fp.is_finite() || fp != 0.0 {
            return Err((
                format!(
                    "'frequency_penalty' ({}) is not supported (only 0.0 or omitted is allowed)",
                    fp
                ),
                "frequency_penalty",
            ));
        }
    }
    match logit_bias {
        None | Some(Value::Null) => {}
        Some(Value::Object(map)) if map.is_empty() => {}
        Some(_) => {
            return Err((
                "'logit_bias' is not supported".to_string(),
                "logit_bias",
            ));
        }
    }
    match tool_choice {
        None | Some(Value::Null) => {}
        Some(Value::String(s)) if s == "auto" => {}
        Some(_) => {
            return Err((
                "'tool_choice' only supports 'auto' or omitted".to_string(),
                "tool_choice",
            ));
        }
    }
    Ok(())
}

/// Validate the `tools` array for both OpenAI and Anthropic request shapes.
/// Accepts OpenAI `{function:{name}}`, Anthropic/direct `{name}`, and
/// namespace `{type:"namespace", name, tools:[...]}` entries.
pub fn validate_tools(tools: Option<&[Value]>) -> Result<(), String> {
    let Some(tools) = tools else {
        return Ok(());
    };
    for (i, tool) in tools.iter().enumerate() {
        validate_tool(tool).map_err(|e| format!("invalid 'tools[{}]': {}", i, e))?;
    }
    Ok(())
}

fn validate_tool(tool: &Value) -> Result<(), String> {
    let Some(obj) = tool.as_object() else {
        return Err("tool must be an object".to_string());
    };
    if obj.get("type").and_then(|v| v.as_str()) == Some("namespace") {
        validate_tool_name(obj.get("name"))?;
        let Some(members) = obj.get("tools").and_then(|v| v.as_array()) else {
            return Err("namespace 'tools' must be an array".to_string());
        };
        for (i, member) in members.iter().enumerate() {
            validate_tool(member).map_err(|e| format!("tools[{}]: {}", i, e))?;
        }
        return Ok(());
    }
    if let Some(func) = obj.get("function") {
        let Some(func) = func.as_object() else {
            return Err("'function' must be an object".to_string());
        };
        return validate_tool_name(func.get("name"));
    }
    validate_tool_name(obj.get("name"))
}

fn validate_tool_name(name: Option<&Value>) -> Result<(), String> {
    match name {
        Some(Value::String(s)) if !s.trim().is_empty() => Ok(()),
        Some(_) => Err("'name' must be a non-empty string".to_string()),
        None => Err("missing 'name'".to_string()),
    }
}

/// Strictly validate Anthropic `thinking` object + `reasoning_effort`.
/// Returns `(thinking_enabled, strength)`.
/// When `thinking.budget_tokens` is provided and `reasoning_effort` is omitted,
/// it maps to Muse's soft `reasoning_strength` tier (no hard mid-generation
/// token cutoff is enforced by the sampler).
pub fn parse_anthropic_thinking_with_default(
    thinking: Option<&Value>,
    reasoning_effort: Option<&str>,
    default_strength: u32,
) -> Result<(bool, u32), String> {
    let mut budget_strength: Option<u32> = None;
    let disabled = match thinking {
        None | Some(Value::Null) => false,
        Some(Value::Object(map)) => match map.get("type").and_then(|v| v.as_str()) {
            Some("disabled") => true,
            Some("enabled") => {
                if let Some(bt) = map.get("budget_tokens") {
                    match bt.as_u64() {
                        Some(n) if n >= 1 => {
                            let mapped = match n {
                                1..=8 => 8,
                                9..=32 => 32,
                                33..=256 => 256,
                                _ => 512,
                            };
                            budget_strength = Some(mapped);
                        }
                        _ => {
                            return Err(
                                "'thinking.budget_tokens' must be a positive integer".to_string(),
                            );
                        }
                    }
                }
                false
            }
            Some("adaptive") => false,
            Some(other) => {
                return Err(format!(
                    "invalid 'thinking.type' value '{}': expected 'enabled', 'disabled', or 'adaptive'",
                    other
                ));
            }
            None => {
                return Err(
                    "'thinking' object must contain a string 'type' field ('enabled', 'disabled', or 'adaptive')"
                        .to_string(),
                );
            }
        },
        Some(_) => {
            return Err(
                "'thinking' must be an object with 'type': 'enabled' | 'disabled' | 'adaptive'"
                    .to_string(),
            );
        }
    };
    let effective_default = match (reasoning_effort, budget_strength) {
        (None, Some(bs)) => {
            tracing::debug!(
                "mapping Anthropic thinking.budget_tokens to Muse soft reasoning_strength={}",
                bs
            );
            bs
        }
        _ => default_strength,
    };
    let strength = parse_reasoning_effort_with_default(reasoning_effort, effective_default)?;
    if disabled {
        Ok((false, 0))
    } else {
        Ok((strength > 0, strength))
    }
}

/// Strictly validate Anthropic `thinking` object + `reasoning_effort` (default `xhigh` = 512).
#[allow(dead_code)]
pub fn parse_anthropic_thinking(
    thinking: Option<&Value>,
    reasoning_effort: Option<&str>,
) -> Result<(bool, u32), String> {
    parse_anthropic_thinking_with_default(thinking, reasoning_effort, 512)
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

/// Bounded rejection reason attached to pre-enqueue error responses so the
/// server observability middleware can log each rejection once without
/// inspecting bodies or raw paths.
#[derive(Clone, Copy, Debug)]
pub(crate) struct RejectReason(pub &'static str);

pub(crate) fn tag_reject_reason(mut resp: Response, reason: &'static str) -> Response {
    resp.extensions_mut().insert(RejectReason(reason));
    resp
}

pub(crate) fn openai_error_json(
    message: &str,
    err_type: &str,
    param: Option<&str>,
    code: Option<&str>,
) -> Value {
    json!({
        "error": {
            "message": message,
            "type": err_type,
            "param": param,
            "code": code,
        }
    })
}

pub(crate) fn openai_error_response(
    status: StatusCode,
    message: &str,
    err_type: &str,
    param: Option<&str>,
    code: Option<&str>,
) -> Response {
    (status, Json(openai_error_json(message, err_type, param, code))).into_response()
}

pub(crate) fn openai_invalid_request(message: &str, param: Option<&str>) -> Response {
    tag_reject_reason(
        openai_error_response(
            StatusCode::BAD_REQUEST,
            message,
            "invalid_request_error",
            param,
            None,
        ),
        "invalid_request",
    )
}

/// Map serde deserialization failures (`JsonDataError`, 422) to 400 while
/// preserving 413 payload-too-large, 400 syntax, and 415 media-type statuses.
fn json_rejection_status(rej: &axum::extract::rejection::JsonRejection) -> StatusCode {
    if matches!(
        rej,
        axum::extract::rejection::JsonRejection::JsonDataError(_)
    ) {
        StatusCode::BAD_REQUEST
    } else {
        rej.status()
    }
}

pub(crate) fn openai_rejection_response(
    rej: &axum::extract::rejection::JsonRejection,
    param: Option<&str>,
) -> Response {
    let status = json_rejection_status(rej);
    let reason = match status {
        StatusCode::PAYLOAD_TOO_LARGE => "payload_too_large",
        StatusCode::UNSUPPORTED_MEDIA_TYPE => "unsupported_media_type",
        _ => "invalid_json",
    };
    tag_reject_reason(
        openai_error_response(
            status,
            &rej.body_text(),
            "invalid_request_error",
            param,
            None,
        ),
        reason,
    )
}

pub(crate) fn openai_scheduler_error(message: &str) -> Response {
    if is_context_length_error(message) {
        return openai_error_response(
            StatusCode::BAD_REQUEST,
            message,
            "invalid_request_error",
            Some("messages"),
            Some("context_length_exceeded"),
        );
    }
    openai_error_response(
        StatusCode::INTERNAL_SERVER_ERROR,
        message,
        "server_error",
        None,
        None,
    )
}

pub(crate) fn anthropic_error_response(
    status: StatusCode,
    err_type: &str,
    message: &str,
) -> Response {
    (
        status,
        Json(json!({
            "type": "error",
            "error": {
                "type": err_type,
                "message": message,
            }
        })),
    )
        .into_response()
}

pub(crate) fn anthropic_invalid_request(message: &str) -> Response {
    tag_reject_reason(
        anthropic_error_response(StatusCode::BAD_REQUEST, "invalid_request_error", message),
        "invalid_request",
    )
}

pub(crate) fn anthropic_rejection_response(
    rej: &axum::extract::rejection::JsonRejection,
) -> Response {
    let status = json_rejection_status(rej);
    let reason = match status {
        StatusCode::PAYLOAD_TOO_LARGE => "payload_too_large",
        StatusCode::UNSUPPORTED_MEDIA_TYPE => "unsupported_media_type",
        _ => "invalid_json",
    };
    tag_reject_reason(
        anthropic_error_response(status, "invalid_request_error", &rej.body_text()),
        reason,
    )
}

pub(crate) fn anthropic_scheduler_error(message: &str) -> Response {
    if is_context_length_error(message) {
        return anthropic_invalid_request(message);
    }
    anthropic_error_response(StatusCode::INTERNAL_SERVER_ERROR, "api_error", message)
}

pub(crate) fn is_context_length_error(message: &str) -> bool {
    message.contains("exceeds max_ctx")
}

/// Count reasoning tokens identically to the streaming SSE parser.
pub(crate) fn count_reasoning_tokens(
    tokens: &[(u32, String)],
    control_ids: MuseControlIds,
    start_thinking: bool,
    has_tools: bool,
) -> usize {
    let mut parser = MuseStreamParser::new_with_control_ids(start_thinking, has_tools, control_ids);
    for (id, text) in tokens {
        let _ = parser.push_token(*id, text);
    }
    let _ = parser.finish();
    parser.reasoning_tokens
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

#[derive(Debug, Deserialize)]
pub struct AnthropicCountTokensReq {
    #[serde(default)]
    #[allow(dead_code)]
    pub model: String,
    #[serde(default)]
    pub system: Option<Value>,
    pub messages: Vec<ChatMessage>,
    #[serde(default)]
    pub tools: Option<Vec<Value>>,
    #[serde(default)]
    pub reasoning_effort: Option<String>,
    #[serde(default)]
    pub thinking: Option<Value>,
}

#[derive(Debug, Deserialize)]
pub struct TokenizeReq {
    pub content: String,
    #[serde(default)]
    pub add_special: Option<bool>,
    #[serde(default)]
    pub parse_special: Option<bool>,
    #[serde(default)]
    pub with_pieces: Option<bool>,
}

#[derive(Debug, Deserialize)]
pub struct DetokenizeReq {
    pub tokens: Vec<u32>,
}

pub(crate) fn default_anth_max() -> usize {
    4096
}

pub(crate) fn parse_stops(v: &Option<Value>) -> Vec<String> {
    match v {
        Some(Value::String(s)) => vec![s.clone()],
        Some(Value::Array(arr)) => arr
            .iter()
            .filter_map(|x| x.as_str().map(|s| s.to_string()))
            .collect(),
        _ => Vec::new(),
    }
}
