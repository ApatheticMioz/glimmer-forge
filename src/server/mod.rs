//! Production Zero-Stall OpenAI (`/v1/chat/completions`, `/v1/models`)
//! + Anthropic (`/v1/messages`) HTTP/SSE + `/health` (`/v1/health`) + `/metrics` Server (Axum)!
//!
//! Router, `run_http_server` entry, `AppState`, and raw-turn recording.

use crate::chat::{
    assistant_turn_fingerprint, canonical_assistant_turn_fingerprint, declared_tool_names,
    MuseControlIds, RawTurnCache, RawTurnEntry,
};
use crate::scheduler::EngineSchedulerHandle;
use axum::extract::DefaultBodyLimit;
use axum::routing::{get, post};
use axum::Router;
use serde_json::Value;
use std::net::SocketAddr;
use std::sync::{Arc, RwLock};

mod anthropic;
mod health;
mod openai;
mod stream;
mod types;

use anthropic::anthropic_messages_handler;
use health::{health_handler, metrics_handler, metrics_json_handler, models_handler};
use openai::chat_completions_handler;

#[allow(unused_imports)]
pub use types::{AnthropicReq, ChatCompletionReq, parse_openai_logprobs_params};
#[allow(unused_imports)]
pub(crate) use types::openai_invalid_request;
#[allow(unused_imports)]
pub(crate) use types::parse_stops;


pub struct AppState {
    pub sched: EngineSchedulerHandle,
    pub aliases: Vec<String>,
    pub raw_turn_cache: RwLock<RawTurnCache>,
    /// Muse control token IDs resolved once from the tokenizer vocab.
    pub control_ids: MuseControlIds,
}

/// Chat-template strength of an effort name (unknown names count as `xhigh`).
fn effort_strength(effort: &str) -> u32 {
    match effort {
        "none" | "off" | "minimal" | "disabled" | "0" => 0,
        "low" => 8,
        "medium" => 32,
        "high" => 256,
        _ => 512,
    }
}

/// Strength for a request. Without an effort, `GLIMMER_DEFAULT_REASONING_EFFORT` decides (unset: `xhigh`).
pub(crate) fn reasoning_strength(effort: Option<&str>) -> u32 {
    static DEFAULT: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    match effort {
        Some(e) => effort_strength(e),
        None => *DEFAULT.get_or_init(|| {
            std::env::var("GLIMMER_DEFAULT_REASONING_EFFORT").map_or(512, |e| effort_strength(e.trim()))
        }),
    }
}

pub(crate) fn joined_token_text(tokens: &[(u32, String)]) -> String {
    tokens.iter().map(|(_, text)| text.as_str()).collect()
}

pub(crate) fn record_raw_turn(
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

pub async fn run_http_server(addr: SocketAddr, state: Arc<AppState>) -> anyhow::Result<()> {
    let app = Router::new()
        .route("/health", get(health_handler))
        .route("/v1/health", get(health_handler))
        .route("/metrics", get(metrics_handler))
        .route("/metrics.json", get(metrics_json_handler))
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
    fn effort_names_map_to_template_strengths() {
        let got: Vec<u32> = ["none", "off", "low", "medium", "high", "xhigh", "typo"].map(super::effort_strength).to_vec();
        assert_eq!(got, [0, 0, 8, 32, 256, 512, 512]);
        assert_eq!(super::reasoning_strength(Some("medium")), 32);
    }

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
