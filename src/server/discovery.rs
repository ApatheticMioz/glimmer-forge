//! Discovery and token utility handlers:
//! `GET /props`, `GET /slots`, `POST /tokenize`, `POST /detokenize`,
//! and `POST /v1/messages/count_tokens`.

use super::types::{
    anthropic_error_response, anthropic_invalid_request, anthropic_rejection_response,
    openai_error_response, openai_rejection_response, parse_anthropic_thinking_with_default,
    tag_reject_reason, validate_tools, AnthropicCountTokensReq, DetokenizeReq, TokenizeReq,
};
use super::HttpState;
use crate::chat::{render_muse_chat_chunks_with_replay, ChatMessage, PromptPart};
use axum::extract::rejection::JsonRejection;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde_json::{json, Value};
use std::sync::atomic::Ordering;
use std::sync::Arc;

pub(crate) async fn props_handler(State(st): State<Arc<HttpState>>) -> Json<Value> {
    let m = &st.app.sched.metrics;
    let alias = st
        .app
        .aliases
        .first()
        .cloned()
        .unwrap_or_else(|| m.model_name.clone());
    let cuda = crate::cuda::env_info();
    Json(json!({
        "total_slots": m.max_slots,
        "model_alias": alias,
        "modalities": {
            "vision": st.vision_enabled,
        },
        "default_generation_settings": {
            "n_ctx": m.max_ctx,
        },
        "build_info": format!("glimmer-forge {}", env!("CARGO_PKG_VERSION")),
        "cuda": {
            "gpu_name": cuda.gpu_name,
            "driver_version": cuda.driver_version,
            "cuda_runtime_version": cuda.cuda_runtime_version,
            "cuda_launch_blocking": cuda.cuda_launch_blocking,
            "cuda_trace_enabled": cuda.trace_enabled,
        },
    }))
}

pub(crate) async fn slots_handler(State(st): State<Arc<HttpState>>) -> Json<Value> {
    let m = &st.app.sched.metrics;
    let active = m.active_seqs.load(Ordering::Relaxed);
    let snaps = st.telemetry.slots_snapshot(m.max_slots, m.max_ctx, active);
    Json(serde_json::to_value(snaps).unwrap_or_else(|_| json!([])))
}

pub(crate) async fn tokenize_handler(
    State(st): State<Arc<HttpState>>,
    payload: Result<Json<TokenizeReq>, JsonRejection>,
) -> Response {
    let Json(req) = match payload {
        Ok(j) => j,
        Err(rej) => return openai_rejection_response(&rej, None),
    };
    let Some(tok) = st.tok.as_ref() else {
        return tag_reject_reason(
            openai_error_response(
                StatusCode::SERVICE_UNAVAILABLE,
                "tokenizer is not attached to HTTP server state",
                "server_error",
                None,
                None,
            ),
            "tokenizer_unavailable",
        );
    };
    let add_special = req.add_special.unwrap_or(false);
    let parse_special = req.parse_special.unwrap_or(true);
    let with_pieces = req.with_pieces.unwrap_or(false);
    let ids = if parse_special {
        tok.encode(&req.content, add_special)
    } else {
        let mut out = Vec::with_capacity(req.content.len() / 3 + 4);
        if add_special {
            out.push(tok.bos_id);
        }
        tok.encode_plain(&req.content, &mut out);
        out
    };
    if with_pieces {
        let tokens: Vec<Value> = ids
            .into_iter()
            .map(|id| json!({ "id": id, "piece": tok.decode_one(id) }))
            .collect();
        Json(json!({ "tokens": tokens })).into_response()
    } else {
        Json(json!({ "tokens": ids })).into_response()
    }
}

pub(crate) async fn detokenize_handler(
    State(st): State<Arc<HttpState>>,
    payload: Result<Json<DetokenizeReq>, JsonRejection>,
) -> Response {
    let Json(req) = match payload {
        Ok(j) => j,
        Err(rej) => return openai_rejection_response(&rej, None),
    };
    let Some(tok) = st.tok.as_ref() else {
        return tag_reject_reason(
            openai_error_response(
                StatusCode::SERVICE_UNAVAILABLE,
                "tokenizer is not attached to HTTP server state",
                "server_error",
                None,
                None,
            ),
            "tokenizer_unavailable",
        );
    };
    let content = tok.decode(&req.tokens, false);
    Json(json!({ "content": content })).into_response()
}

pub(crate) async fn anthropic_count_tokens_handler(
    State(st): State<Arc<HttpState>>,
    payload: Result<Json<AnthropicCountTokensReq>, JsonRejection>,
) -> Response {
    let Json(req) = match payload {
        Ok(j) => j,
        Err(rej) => return anthropic_rejection_response(&rej),
    };
    if let Err(msg) = validate_tools(req.tools.as_deref()) {
        return tag_reject_reason(anthropic_invalid_request(&msg), "invalid_tools");
    }
    if let Err(e) = super::validation::validate_anthropic_system(req.system.as_ref()) {
        return tag_reject_reason(anthropic_invalid_request(&e.message), "invalid_system");
    }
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
    let Some(tok) = st.tok.as_ref() else {
        return tag_reject_reason(
            anthropic_error_response(
                StatusCode::SERVICE_UNAVAILABLE,
                "api_error",
                "tokenizer is not attached to HTTP server state",
            ),
            "tokenizer_unavailable",
        );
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

    let prompt_parts = {
        let rc_guard = st.app.raw_turn_cache.read().ok();
        match render_muse_chat_chunks_with_replay(
            &msgs,
            req.tools.as_deref(),
            anth_thinking,
            anth_strength,
            rc_guard.as_deref(),
            None,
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

    let mut text_chunks = Vec::new();
    for part in prompt_parts {
        match part {
            PromptPart::TextChunk(s) => text_chunks.push(s),
            PromptPart::ImageBytes(_) => {
                return tag_reject_reason(
                    anthropic_invalid_request(
                        "image token counting is not supported on /v1/messages/count_tokens",
                    ),
                    "invalid_messages",
                );
            }
        }
    }
    let ids = tok.encode_chunks_cached(&text_chunks, true);
    Json(json!({ "input_tokens": ids.len() })).into_response()
}
