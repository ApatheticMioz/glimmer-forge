//! Production Zero-Stall OpenAI (`/v1/chat/completions`, `/v1/models`)
//! + Anthropic (`/v1/messages`, `/v1/messages/count_tokens`)
//! + Discovery (`/props`, `/slots`, `/tokenize`, `/detokenize`)
//! + `/health` (`/v1/health`) + Prometheus `/metrics` Server (Axum).

use crate::chat::{
    assistant_turn_key, canonical_assistant_turn_key, declared_tool_names, GrammarEngine,
    MuseControlIds, RawTurnCache, RawTurnEntry, RawTurnKey, RAW_TURN_CACHE_MAX_ENTRY_BYTES,
};
use crate::scheduler::{EngineSchedulerHandle, GenRequest};
use crate::tokenizer::Tokenizer;
use axum::extract::{DefaultBodyLimit, Request, State};
use axum::http::{header, HeaderMap, StatusCode};
use axum::middleware::{self, Next};
use axum::response::Response;
use axum::routing::{get, post};
use axum::Router;
use serde_json::Value;
use std::net::SocketAddr;
use std::sync::atomic::Ordering;
use std::sync::{Arc, RwLock};
use tokio::sync::mpsc::error::TrySendError;
use std::time::{SystemTime, UNIX_EPOCH};

mod anthropic;
mod discovery;
mod health;
mod openai;
mod stream;
mod telemetry;
#[cfg(test)]
mod integration_tests;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_answer_reserve;
#[cfg(test)]
mod tests_brutal;
#[cfg(test)]
mod tests_observability;
mod types;
mod validation;

#[allow(unused_imports)]
pub use telemetry::{PromHistogram, PromTelemetry, SlotSnapshot};

use anthropic::anthropic_messages_handler;
use discovery::{
    anthropic_count_tokens_handler, detokenize_handler, props_handler, slots_handler,
    tokenize_handler,
};
use health::{health_handler, metrics_handler, models_handler};
use openai::chat_completions_handler;
use types::{anthropic_error_response, openai_error_response, tag_reject_reason, RejectReason};

#[allow(unused_imports)]
pub use types::{
    parse_anthropic_thinking, parse_anthropic_thinking_with_default,
    parse_default_reasoning_effort, parse_openai_logprobs_params, parse_reasoning_effort,
    parse_reasoning_effort_with_default, resolve_default_reasoning_effort,
    validate_tools, validate_unsupported_openai_params, AnthropicCountTokensReq, AnthropicReq,
    ChatCompletionReq,
    DetokenizeReq, StreamOptions, TokenizeReq,
};
#[allow(unused_imports)]
pub(crate) use types::openai_invalid_request;
pub use crate::answer_reserve::ReservePolicy;
#[allow(unused_imports)]
pub(crate) use crate::answer_reserve::{
    parse_thinking_answer_reserve, plan_reasoning_budget, MUSE_REASONING_CLOSE,
};

pub struct AppState {
    pub sched: EngineSchedulerHandle,
    pub aliases: Vec<String>,
    pub raw_turn_cache: RwLock<RawTurnCache>,
    /// Muse control token IDs resolved once from the tokenizer vocab.
    pub control_ids: MuseControlIds,
    /// Structured diagnostics sink; `None` (mode `Off`) costs nothing on
    /// the request path. Wired from `cli::run_serve` via this field or
    /// via `ServerOptions::diagnostics` (the latter wins if both set).
    pub diagnostics: Option<Arc<crate::diagnostics::DiagnosticsSink>>,
}

/// Optional HTTP-layer configuration kept outside `AppState` so existing
/// `AppState { ... }` callers continue compiling without modification.
pub struct ServerOptions {
    pub api_key: Option<String>,
    pub tok: Option<Arc<Tokenizer>>,
    pub vision_enabled: bool,
    pub started_unix: u64,
    pub telemetry: Arc<PromTelemetry>,
    pub video_cfg: Option<crate::video::VideoConfig>,
    pub default_reasoning_strength: u32,
    /// Output tokens reserved for the final answer while thinking is active.
    /// Default `Auto`; `Fixed(0)` disables the reserve.
    pub thinking_answer_reserve: ReservePolicy,
    /// Alternative wiring for the diagnostics sink; `None` falls back to
    /// `AppState::diagnostics`. Kept optional so existing
    /// `ServerOptions { ..Default::default() }` callers keep compiling.
    pub diagnostics: Option<Arc<crate::diagnostics::DiagnosticsSink>>,
    /// Invoked once with the bound address after `TcpListener::bind`,
    /// only on a stderr TTY without `RUST_LOG` (Ready Card path).
    /// `None` (the default) preserves the plain `listening on` log line.
    pub on_ready: Option<Box<dyn FnOnce(SocketAddr) + Send>>,
}

impl Default for ServerOptions {
    fn default() -> Self {
        Self {
            api_key: None,
            tok: None,
            vision_enabled: false,
            started_unix: now_unix_secs(),
            telemetry: Arc::new(PromTelemetry::default()),
            video_cfg: None,
            default_reasoning_strength: 512,
            thinking_answer_reserve: ReservePolicy::Auto,
            diagnostics: None,
            on_ready: None,
        }
    }
}

pub(crate) struct HttpState {
    pub app: Arc<AppState>,
    pub api_key: Option<String>,
    pub tok: Option<Arc<Tokenizer>>,
    pub grammar: Option<Arc<GrammarEngine>>,
    pub vision_enabled: bool,
    pub started_unix: u64,
    pub telemetry: Arc<PromTelemetry>,
    pub video_cfg: Option<crate::video::VideoConfig>,
    pub default_reasoning_strength: u32,
    pub thinking_answer_reserve: ReservePolicy,
    pub diagnostics: Option<Arc<crate::diagnostics::DiagnosticsSink>>,
}

/// Enqueue `req` on the bounded scheduler channel, allocating its id
/// first so a rejected request still burns (never reuses) an id.
/// `requests_total` is counted only on success. Callers map
/// `TrySendError::Full` / `TrySendError::Closed` to HTTP 503.
#[allow(clippy::result_large_err)]
pub(crate) fn try_enqueue_request(
    sched: &EngineSchedulerHandle,
    mut req: GenRequest,
) -> Result<u64, TrySendError<GenRequest>> {
    let id = sched.next_req_id.fetch_add(1, Ordering::Relaxed) + 1;
    req.id = id;
    sched.req_tx.try_send(req)?;
    sched.metrics.requests_total.fetch_add(1, Ordering::Relaxed);
    Ok(id)
}

pub(crate) fn now_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Constant-time byte slice comparison via `subtle`.
pub(crate) fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    use subtle::ConstantTimeEq;
    a.ct_eq(b).into()
}

fn extract_request_api_key(headers: &HeaderMap) -> Option<&str> {
    if let Some(auth) = headers.get(header::AUTHORIZATION).and_then(|v| v.to_str().ok()) {
        let auth = auth.trim();
        if auth.len() >= 7 && auth[..7].eq_ignore_ascii_case("bearer ") {
            return Some(auth[7..].trim());
        }
    }
    headers
        .get("x-api-key")
        .and_then(|v| v.to_str().ok())
        .map(|s| s.trim())
}

async fn auth_middleware(
    State(st): State<Arc<HttpState>>,
    req: Request,
    next: Next,
) -> Response {
    let Some(expected) = st.api_key.as_deref() else {
        return next.run(req).await;
    };
    let supplied = extract_request_api_key(req.headers());
    let ok = match supplied {
        Some(k) => constant_time_eq(k.as_bytes(), expected.as_bytes()),
        None => false,
    };
    if ok {
        return next.run(req).await;
    }
    if req.uri().path().starts_with("/v1/messages") {
        tag_reject_reason(
            anthropic_error_response(
                StatusCode::UNAUTHORIZED,
                "authentication_error",
                "Invalid or missing API key",
            ),
            "invalid_api_key",
        )
    } else {
        tag_reject_reason(
            openai_error_response(
                StatusCode::UNAUTHORIZED,
                "Invalid or missing API key",
                "authentication_error",
                None,
                Some("invalid_api_key"),
            ),
            "invalid_api_key",
        )
    }
}

/// Marker for responses whose request outcome already emitted a request
/// summary (post-enqueue failures); the rejection middleware must not log a
/// second pre-enqueue line for them.
#[derive(Clone, Copy)]
pub(crate) struct SkipRejectLog;

pub(crate) fn mark_request_summary_emitted(mut resp: Response) -> Response {
    resp.extensions_mut().insert(SkipRejectLog);
    resp
}

fn endpoint_label(path: &str) -> &'static str {
    match path {
        "/v1/chat/completions" => "openai_chat",
        "/v1/messages" => "anthropic_messages",
        "/v1/messages/count_tokens" => "anthropic_count_tokens",
        "/v1/models" => "models",
        "/props" => "props",
        "/slots" => "slots",
        "/tokenize" => "tokenize",
        "/detokenize" => "detokenize",
        "/health" | "/v1/health" => "health",
        "/metrics" => "metrics",
        _ => "unknown",
    }
}

fn default_reject_reason(status: u16) -> &'static str {
    match status {
        400 | 422 => "invalid_request",
        401 => "invalid_api_key",
        403 => "forbidden",
        404 => "route_not_found",
        405 => "method_not_allowed",
        413 => "payload_too_large",
        415 => "unsupported_media_type",
        429 => "rate_limited",
        503 => "service_unavailable",
        500..=599 => "internal_error",
        _ => "request_rejected",
    }
}

async fn log_rejections_middleware(req: Request, next: Next) -> Response {
    let endpoint = endpoint_label(req.uri().path());
    let raw_request_id = req
        .extensions()
        .get::<tower_http::request_id::RequestId>()
        .and_then(|r| r.header_value().to_str().ok())
        .map(str::to_owned);
    let request_id = telemetry::correlation_id_for_rejection(raw_request_id.as_deref());
    let resp = next.run(req).await;
    let status = resp.status();
    if (status.is_client_error() || status.is_server_error())
        && resp.extensions().get::<SkipRejectLog>().is_none()
    {
        let reason = resp
            .extensions()
            .get::<RejectReason>()
            .map(|r| r.0)
            .unwrap_or_else(|| default_reject_reason(status.as_u16()));
        telemetry::log_request_rejection(&request_id, endpoint, status.as_u16(), reason);
    }
    resp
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
    // Single source of truth: the 256 KiB RawTurnCache entry cap (not a
    // local duplicate); RawTurnCache::insert_aliases enforces it again on write.
    if raw_clean.is_empty() || raw_clean.len() > RAW_TURN_CACHE_MAX_ENTRY_BYTES {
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
    let mut keys: Vec<RawTurnKey> = Vec::new();
    let push_key = |keys: &mut Vec<RawTurnKey>, k: RawTurnKey| {
        if !keys.contains(&k) {
            keys.push(k);
        }
    };
    push_key(
        &mut keys,
        assistant_turn_key(
            parsed.reasoning.as_deref().unwrap_or(""),
            &parsed.content,
            &fp_calls,
        ),
    );
    push_key(
        &mut keys,
        canonical_assistant_turn_key(
            parsed.reasoning.as_deref().unwrap_or(""),
            &parsed.content,
            &fp_calls,
            &declared,
        ),
    );
    if let (Some(src), Some(sc)) = (streamed_rc, streamed_content) {
        push_key(&mut keys, assistant_turn_key(src, sc, &fp_calls));
        push_key(
            &mut keys,
            canonical_assistant_turn_key(src, sc, &fp_calls, &declared),
        );
    }
    if let Ok(mut guard) = cache.write() {
        // One deduplicated insert_aliases call stores the payload once and
        // registers all parsed, canonical, and streamed aliases for that
        // single turn.
        guard.insert_aliases(&keys, entry);
    }
}

pub fn build_router_with_options(state: Arc<AppState>, opts: ServerOptions) -> Router {
    let grammar = opts.tok.as_ref().and_then(|t| match GrammarEngine::from_tokenizer(t) {
        Ok(engine) => Some(Arc::new(engine)),
        Err(e) => {
            tracing::error!("failed to initialize llguidance GrammarEngine from tokenizer: {}", e);
            None
        }
    });
    let ctx = Arc::new(HttpState {
        diagnostics: opts.diagnostics.or_else(|| state.diagnostics.clone()),
        app: state,
        api_key: opts.api_key.filter(|k| !k.is_empty()),
        tok: opts.tok,
        grammar,
        vision_enabled: opts.vision_enabled,
        started_unix: opts.started_unix,
        telemetry: opts.telemetry,
        video_cfg: opts.video_cfg,
        default_reasoning_strength: opts.default_reasoning_strength,
        thinking_answer_reserve: opts.thinking_answer_reserve,
    });

    let open = Router::new()
        .route("/health", get(health_handler))
        .route("/v1/health", get(health_handler))
        .route("/metrics", get(metrics_handler));

    let small_body = || DefaultBodyLimit::max(4 * 1024 * 1024);
    let protected = Router::new()
        .route("/v1/models", get(models_handler))
        .route("/v1/chat/completions", post(chat_completions_handler))
        .route("/v1/messages", post(anthropic_messages_handler))
        .route(
            "/v1/messages/count_tokens",
            post(anthropic_count_tokens_handler).layer(small_body()),
        )
        .route("/props", get(props_handler))
        .route("/slots", get(slots_handler))
        .route("/tokenize", post(tokenize_handler).layer(small_body()))
        .route("/detokenize", post(detokenize_handler).layer(small_body()))
        .route_layer(middleware::from_fn_with_state(ctx.clone(), auth_middleware));

    use tower_http::request_id::{MakeRequestUuid, PropagateRequestIdLayer, SetRequestIdLayer};
    use tower_http::set_header::SetResponseHeaderLayer;
    use tower_http::trace::{
        DefaultMakeSpan, DefaultOnRequest, DefaultOnResponse, TraceLayer,
    };

    open.merge(protected)
        .layer(DefaultBodyLimit::max(64 * 1024 * 1024))
        .layer(SetResponseHeaderLayer::overriding(
            axum::http::header::X_CONTENT_TYPE_OPTIONS,
            axum::http::HeaderValue::from_static("nosniff"),
        ))
        // TraceLayer request/response events and the request span are
        // DEBUG only: `record_request_summary` is the single structured
        // INFO line per request. (Explicit, not left to the
        // new_for_http() defaults, so a default change cannot reintroduce
        // duplicate INFO lines at the production `info` filter.)
        .layer(
            TraceLayer::new_for_http()
                .make_span_with(DefaultMakeSpan::new().level(tracing::Level::DEBUG))
                .on_request(DefaultOnRequest::new().level(tracing::Level::DEBUG))
                .on_response(DefaultOnResponse::new().level(tracing::Level::DEBUG)),
        )
        .layer(middleware::from_fn(log_rejections_middleware))
        .layer(PropagateRequestIdLayer::x_request_id())
        .layer(SetRequestIdLayer::x_request_id(MakeRequestUuid))
        .with_state(ctx)
}

pub async fn run_http_server_with_options(
    addr: SocketAddr,
    state: Arc<AppState>,
    mut opts: ServerOptions,
) -> anyhow::Result<()> {
    // Take the callback before `build_router_with_options` consumes `opts`.
    let on_ready = opts.on_ready.take();
    let app = build_router_with_options(state, opts);

    use axum::serve::{Listener as _, ListenerExt as _};
    let listener = tokio::net::TcpListener::bind(addr).await?.tap_io(|tcp| {
        if let Err(err) = tcp.set_nodelay(true) {
            tracing::warn!("failed to set TCP_NODELAY on accepted socket: {}", err);
        }
    });
    let bound_addr = listener.local_addr().unwrap_or(addr);
    let tc = crate::cli::ui::caps();
    if tc.stderr_tty && !tc.rust_log_set {
        if let Some(cb) = on_ready {
            cb(bound_addr);
        } else {
            tracing::info!(
                ready = true,
                "Glimmer Forge HTTP/SSE server listening on http://{}",
                bound_addr
            );
        }
    } else {
        tracing::info!(
            ready = true,
            "Glimmer Forge HTTP/SSE server listening on http://{}",
            bound_addr
        );
    }
    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await?;
    Ok(())
}

/// Resolve when `Ctrl-C` is pressed, or when SIGTERM arrives on Unix, or
/// when `CTRL_BREAK_EVENT` arrives on Windows.
/// `axum::serve(...).with_graceful_shutdown(shutdown_signal())` stops
/// accepting new connections and drains in-flight requests. The caller
/// (`cli::run_serve`) then `shutdown_and_join`s the GPU scheduler --
/// releasing CUDA graphs/buffers/streams and checkpointing/closing the
/// SQLite disk tier on the scheduler thread -- before flushing
/// diagnostics and returning from `main()`.
pub async fn shutdown_signal() {
    #[cfg(unix)]
    {
        use tokio::signal::unix::{signal, SignalKind};
        match signal(SignalKind::terminate()) {
            Ok(mut sigterm) => {
                tokio::select! {
                    _ = tokio::signal::ctrl_c() => {}
                    _ = sigterm.recv() => {}
                }
            }
            Err(err) => {
                tracing::warn!("failed to register SIGTERM handler: {err}");
                let _ = tokio::signal::ctrl_c().await;
            }
        }
    }
    #[cfg(windows)]
    {
        // Register CTRL_BREAK plus console close/logoff/shutdown so window
        // close and OS shutdown run the same graceful drain + WAL checkpoint
        // as Ctrl-C. Each registration returns a stream awaited in select!.
        use tokio::signal::windows as w;
        match (
            w::ctrl_break(),
            w::ctrl_close(),
            w::ctrl_logoff(),
            w::ctrl_shutdown(),
        ) {
            (Ok(mut ctrl_break), Ok(mut ctrl_close), Ok(mut ctrl_logoff), Ok(mut ctrl_shutdown)) => {
                tokio::select! {
                    _ = tokio::signal::ctrl_c() => {}
                    _ = ctrl_break.recv() => {}
                    _ = ctrl_close.recv() => {}
                    _ = ctrl_logoff.recv() => {}
                    _ = ctrl_shutdown.recv() => {}
                }
            }
            (b, c, l, s) => {
                let err = [b.err(), c.err(), l.err(), s.err()]
                    .into_iter()
                    .flatten()
                    .next();
                tracing::warn!("failed to register a Windows console handler: {err:?}");
                let _ = tokio::signal::ctrl_c().await;
            }
        }
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = tokio::signal::ctrl_c().await;
    }
}

#[cfg(all(test, windows))]
mod shutdown_signal_tests {
    use super::shutdown_signal;

    #[test]
    fn shutdown_signal_is_a_future_on_windows() {
        // Compile-time check only: constructing the future must not await
        // it, which would block waiting for Ctrl-C / CTRL_BREAK_EVENT.
        fn assert_future<T: std::future::Future>(_: T) {}
        assert_future(shutdown_signal());
    }
}
