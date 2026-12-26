//! OpenAI and Anthropic request DTOs plus logprobs validation.

use crate::chat::ChatMessage;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde::Deserialize;
use serde_json::{json, Value};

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
    pub return_progress: Option<bool>,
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

pub(crate) fn openai_invalid_request(message: String, param: Option<&str>) -> Response {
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
