//! Shared strict request validation for both OpenAI and Anthropic APIs.
//! Every rejection carries the offending parameter name and never clamps or
//! defaults an invalid value.

use crate::engine::MAX_TOPK;
use crate::spec::SampleParams;
use serde_json::Value;

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ParamError {
    pub param: &'static str,
    pub message: String,
}

impl ParamError {
    fn new(param: &'static str, message: impl Into<String>) -> Self {
        Self {
            param,
            message: message.into(),
        }
    }
}

/// Validated sampling controls shared by the OpenAI and Anthropic handlers.
/// Valid ranges: temperature in [0, 2], top_p in (0, 1], min_p in [0, 1],
/// top_k in [1, MAX_TOPK]. Invalid values are rejected, never clamped.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct SamplingInput {
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub min_p: Option<f32>,
    pub top_k: Option<usize>,
}

impl SamplingInput {
    pub(crate) fn validate_and_build(self, seed: u64) -> Result<SampleParams, ParamError> {
        if let Some(t) = self.temperature {
            if !t.is_finite() || !(0.0..=2.0).contains(&t) {
                return Err(ParamError::new(
                    "temperature",
                    format!("'temperature' ({t}) must be a finite number between 0 and 2"),
                ));
            }
        }
        if let Some(p) = self.top_p {
            if !p.is_finite() || !(p > 0.0 && p <= 1.0) {
                return Err(ParamError::new(
                    "top_p",
                    format!("'top_p' ({p}) must be a finite number greater than 0 and at most 1"),
                ));
            }
        }
        if let Some(p) = self.min_p {
            if !p.is_finite() || !(0.0..=1.0).contains(&p) {
                return Err(ParamError::new(
                    "min_p",
                    format!("'min_p' ({p}) must be a finite number between 0 and 1"),
                ));
            }
        }
        if let Some(k) = self.top_k {
            if k == 0 || k > MAX_TOPK {
                return Err(ParamError::new(
                    "top_k",
                    format!("'top_k' ({k}) must be between 1 and {MAX_TOPK}"),
                ));
            }
        }
        Ok(SampleParams {
            temperature: self.temperature.unwrap_or(1.0),
            top_p: self.top_p.unwrap_or(0.95),
            top_k: self.top_k.unwrap_or(MAX_TOPK),
            min_p: self.min_p.unwrap_or(0.0),
            seed,
        })
    }
}

/// Validate a token-limit parameter: must be at least 1 and at most `limit`.
pub(crate) fn validate_max_tokens(
    param: &'static str,
    value: Option<usize>,
    limit: usize,
) -> Result<Option<usize>, ParamError> {
    if let Some(n) = value {
        if n == 0 {
            return Err(ParamError::new(
                param,
                format!("'{param}' must be at least 1"),
            ));
        }
        if n > limit {
            return Err(ParamError::new(
                param,
                format!("'{param}' ({n}) exceeds the maximum context length ({limit})"),
            ));
        }
    }
    Ok(value)
}

/// Strictly parse a stop parameter: omitted/null, a single string, or an array
/// of strings. Non-string scalar/object shapes and non-string array entries are
/// rejected instead of being dropped.
pub(crate) fn parse_stop_sequences(
    param: &'static str,
    value: Option<&Value>,
) -> Result<Vec<String>, ParamError> {
    match value {
        None | Some(Value::Null) => Ok(Vec::new()),
        Some(Value::String(s)) => Ok(vec![s.clone()]),
        Some(Value::Array(items)) => {
            let mut stops = Vec::with_capacity(items.len());
            for (index, item) in items.iter().enumerate() {
                match item {
                    Value::String(s) => stops.push(s.clone()),
                    _ => {
                        return Err(ParamError::new(
                            param,
                            format!("'{param}[{index}]' must be a string"),
                        ))
                    }
                }
            }
            Ok(stops)
        }
        Some(_) => Err(ParamError::new(
            param,
            format!("'{param}' must be a string or an array of strings"),
        )),
    }
}

/// Strictly validate the Anthropic `system` field: absent/null, a string, or
/// an array of `{type:"text", text:"..."}` blocks.
pub(crate) fn validate_anthropic_system(system: Option<&Value>) -> Result<(), ParamError> {
    match system {
        None | Some(Value::Null) | Some(Value::String(_)) => Ok(()),
        Some(Value::Array(blocks)) => {
            for (index, block) in blocks.iter().enumerate() {
                let Some(obj) = block.as_object() else {
                    return Err(ParamError::new(
                        "system",
                        format!("'system[{index}]' must be an object with type 'text'"),
                    ));
                };
                if obj.get("type").and_then(Value::as_str) != Some("text") {
                    return Err(ParamError::new(
                        "system",
                        format!("'system[{index}].type' must be 'text'"),
                    ));
                }
                if !obj.get("text").is_some_and(Value::is_string) {
                    return Err(ParamError::new(
                        "system",
                        format!("'system[{index}].text' must be a string"),
                    ));
                }
            }
            Ok(())
        }
        Some(_) => Err(ParamError::new(
            "system",
            "'system' must be a string or an array of text content blocks",
        )),
    }
}
