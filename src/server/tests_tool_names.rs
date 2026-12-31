//! HTTP behavior for ATEM tool-name enforcement across OpenAI and Anthropic,
//! streaming and non-streaming, kept outside `tests.rs` for the line limit.
use super::*;
use crate::chat::{
    MUSE_FALLBACK_EOT_ID, MUSE_FALLBACK_MESSAGE_ID, MUSE_FALLBACK_START_ID,
};
use std::collections::VecDeque;

type ScriptedResponses = Arc<std::sync::Mutex<VecDeque<Vec<(u32, String)>>>>;

fn openai_tools() -> Value {
    json!([{
        "type": "function",
        "function": {
            "name": "bash",
            "parameters": {
                "type": "object",
                "properties": { "command": { "type": "string" } }
            }
        }
    }])
}

fn anthropic_tools() -> Value {
    json!([{
        "name": "bash",
        "description": "Run a shell command",
        "input_schema": {
            "type": "object",
            "properties": { "command": { "type": "string" } }
        }
    }])
}

fn tool_body(opener: &str) -> String {
    format!(
        "<atem:function_calls>{}<atem:parameter name=\"command\">pwd</atem:parameter></atem:invoke></atem:function_calls>",
        opener
    )
}

fn tool_tokens(opener: &str) -> Vec<(u32, String)> {
    vec![
        (MUSE_FALLBACK_START_ID, "<|start|>".to_string()),
        (1000, "assistant to=".to_string()),
        (1001, "bash".to_string()),
        (MUSE_FALLBACK_MESSAGE_ID, "<|message|>".to_string()),
        (1002, tool_body(opener)),
        (MUSE_FALLBACK_EOT_ID, "<|eot|>".to_string()),
    ]
}

fn spawn_scripted_responder(
    mut req_rx: mpsc::Receiver<GenRequest>,
    responses: ScriptedResponses,
) {
    tokio::spawn(async move {
        while let Some(req) = req_rx.recv().await {
            let tokens = responses
                .lock()
                .unwrap()
                .pop_front()
                .expect("scripted response queue exhausted");
            let completion = tokens.len();
            for (id, text) in tokens {
                let _ = req.tx.send(StreamEvent::Token {
                    id,
                    text,
                    logprob: None,
                });
            }
            let _ = req.tx.send(StreamEvent::Done {
                prompt_tokens: 1,
                cached_tokens: 0,
                completion_tokens: completion,
                ttft_ms: 1.0,
                gen_ms: 2.0,
                draft_n_accepted: 0,
                finish_reason: "stop".to_string(),
                logprobs: None,
                timings: Box::new(crate::scheduler::RequestTimings::default()),
            });
        }
    });
}

fn sse_json_events(body: &str) -> Vec<Value> {
    body.lines()
        .filter_map(|line| line.trim_end().strip_prefix("data: "))
        .filter(|data| *data != "[DONE]")
        .filter_map(|data| serde_json::from_str::<Value>(data).ok())
        .collect()
}

const VALID_DUP: &str = "<atem:invoke name=\"bash.bash\">";
const INVALID_BAD_SUFFIX: &str = "<atem:invoke name=\"bash.bash_command\">";
const INVALID_NS: &str = "<atem:invoke name=\"ns.bash\">";
const INVALID_MALFORMED: &str = "<atem:invoke name=\"bash.bash_command";

#[tokio::test]
async fn openai_http_enforces_declared_tool_names_nonstream_and_stream() {
    let (state, req_rx) = make_test_state();
    let responses = Arc::new(std::sync::Mutex::new(VecDeque::from(vec![
        tool_tokens(VALID_DUP),
        tool_tokens(INVALID_BAD_SUFFIX),
        tool_tokens(INVALID_NS),
        tool_tokens(INVALID_MALFORMED),
        tool_tokens(VALID_DUP),
        tool_tokens(INVALID_BAD_SUFFIX),
        tool_tokens(VALID_DUP),
    ])));
    spawn_scripted_responder(req_rx, responses);
    let (addr, handle) = spawn_server(
        state,
        ServerOptions {
            started_unix: 1770000500,
            ..ServerOptions::default()
        },
    )
    .await;
    let headers = [("Content-Type", "application/json")];
    let tools = serde_json::to_string(&openai_tools()).unwrap();

    for (stream, valid) in [(false, true), (false, false), (false, false), (false, false), (true, true), (true, false), (true, true)] {
        let body = format!(
            r#"{{"messages":[{{"role":"user","content":"hi"}}],"stream":{},"tools":{}}}"#,
            stream, tools
        );
        let (status, _, resp_body) = http_req(
            addr,
            "POST",
            "/v1/chat/completions",
            &headers,
            Some(&body),
        )
        .await;
        assert_eq!(status, 200, "stream={stream} body={resp_body}");
        if stream {
            let events = sse_json_events(&resp_body);
            let tool_chunks: Vec<&Value> = events
                .iter()
                .filter(|ev| !ev["choices"][0]["delta"]["tool_calls"].is_null())
                .collect();
            assert_eq!(tool_chunks.len(), usize::from(valid), "stream={stream} events={resp_body}");
            if valid {
                let tc = &tool_chunks[0]["choices"][0]["delta"]["tool_calls"][0];
                assert_eq!(tc["function"]["name"], "bash");
                let args: Value =
                    serde_json::from_str(tc["function"]["arguments"].as_str().unwrap()).unwrap();
                assert_eq!(args["command"], "pwd");
            }
            let finish: Vec<&str> = events
                .iter()
                .filter_map(|ev| ev["choices"][0]["finish_reason"].as_str())
                .collect();
            assert!(finish.contains(&if valid { "tool_calls" } else { "stop" }), "finish={finish:?}");
        } else {
            let resp: Value = serde_json::from_str(&resp_body).unwrap();
            let msg = &resp["choices"][0]["message"];
            if valid {
                assert_eq!(resp["choices"][0]["finish_reason"], "tool_calls");
                assert_eq!(msg["tool_calls"][0]["function"]["name"], "bash");
            } else {
                assert_eq!(resp["choices"][0]["finish_reason"], "stop");
                assert!(msg.get("tool_calls").is_none(), "invalid tool accepted: {resp_body}");
                assert!(!resp_body.contains("<atem:"), "ATEM leaked: {resp_body}");
            }
        }
    }
    handle.abort();
}

#[tokio::test]
async fn anthropic_http_enforces_declared_tool_names_nonstream_and_stream() {
    let (state, req_rx) = make_test_state();
    let responses = Arc::new(std::sync::Mutex::new(VecDeque::from(vec![
        tool_tokens(VALID_DUP),
        tool_tokens(INVALID_BAD_SUFFIX),
        tool_tokens(INVALID_NS),
        tool_tokens(INVALID_MALFORMED),
        tool_tokens(VALID_DUP),
        tool_tokens(INVALID_BAD_SUFFIX),
        tool_tokens(VALID_DUP),
    ])));
    spawn_scripted_responder(req_rx, responses);
    let (addr, handle) = spawn_server(
        state,
        ServerOptions {
            started_unix: 1770000500,
            ..ServerOptions::default()
        },
    )
    .await;
    let headers = [("Content-Type", "application/json")];
    let tools = serde_json::to_string(&anthropic_tools()).unwrap();

    for (stream, valid) in [(false, true), (false, false), (false, false), (false, false), (true, true), (true, false), (true, true)] {
        let body = format!(
            r#"{{"messages":[{{"role":"user","content":"hi"}}],"max_tokens":16,"stream":{},"tools":{}}}"#,
            stream, tools
        );
        let (status, _, resp_body) = http_req(addr, "POST", "/v1/messages", &headers, Some(&body)).await;
        assert_eq!(status, 200, "stream={stream} body={resp_body}");
        if stream {
            let events = sse_json_events(&resp_body);
            let tool_starts: Vec<&Value> = events
                .iter()
                .filter(|ev| ev["type"] == "content_block_start" && ev["content_block"]["type"] == "tool_use")
                .collect();
            assert_eq!(tool_starts.len(), usize::from(valid), "stream={stream} body={resp_body}");
            if valid {
                assert_eq!(tool_starts[0]["content_block"]["name"], "bash");
                assert!(resp_body.contains("input_json_delta"));
            } else {
                assert!(!resp_body.contains("<atem:"), "ATEM leaked: {resp_body}");
            }
            let stop_reasons: Vec<&str> = events
                .iter()
                .filter_map(|ev| ev["delta"]["stop_reason"].as_str())
                .collect();
            assert!(
                stop_reasons.contains(&if valid { "tool_use" } else { "end_turn" }),
                "stops={stop_reasons:?}"
            );
        } else {
            let resp: Value = serde_json::from_str(&resp_body).unwrap();
            let tool_uses: Vec<&Value> = resp["content"]
                .as_array()
                .unwrap()
                .iter()
                .filter(|b| b["type"] == "tool_use")
                .collect();
            assert_eq!(tool_uses.len(), usize::from(valid), "body={resp_body}");
            if valid {
                assert_eq!(resp["stop_reason"], "tool_use");
                assert_eq!(tool_uses[0]["name"], "bash");
                assert_eq!(tool_uses[0]["input"]["command"], "pwd");
            } else {
                assert_eq!(resp["stop_reason"], "end_turn");
                assert!(!resp_body.contains("<atem:"), "ATEM leaked: {resp_body}");
            }
        }
    }
    handle.abort();
}
