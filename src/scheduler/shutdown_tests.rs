//! Shutdown queue-drain tests (kept separate so admission/tests stay under
//! the source line limit).

use super::shutdown::reject_pending_on_shutdown;
use super::state::{GenRequest, PendingRequest, StreamEvent};
use crate::spec::SampleParams;
use std::collections::VecDeque;
use std::time::Instant;
use tokio::sync::mpsc;

fn req() -> (GenRequest, mpsc::UnboundedReceiver<StreamEvent>) {
    let (tx, rx) = mpsc::unbounded_channel();
    let r = GenRequest {
        id: 0,
        prompt_parts: Vec::new(),
        max_tokens: 4,
        params: SampleParams {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 16,
            min_p: 0.0,
            seed: 1,
        },
        stop_strings: Vec::new(),
        json_mode: false,
        grammar: None,
        logprobs_top_n: None,
        return_progress: false,
        ignore_eos: false,
        cache_prompt: true,
        started_in_thinking: false,
        reserve_policy: crate::answer_reserve::ReservePolicy::Fixed(0),
        reasoning_limit: 0,
        reasoning_close_tokens: Vec::new(),
        tx,
        t_http_recv: Instant::now(),
        endpoint: "openai_chat",
    };
    (r, rx)
}

#[test]
fn shutdown_rejects_waiting_and_queued_requests_explicitly() {
    let now = Instant::now();
    let (r1, mut rx1) = req();
    let (r2, mut rx2) = req();
    let mut waiting: VecDeque<PendingRequest> =
        VecDeque::from([(r1, vec![1, 2, 3], Vec::new(), now, now)]);
    let (r2_tx, mut req_rx) = mpsc::channel(2);
    r2_tx.try_send(r2).unwrap();
    reject_pending_on_shutdown(&mut waiting, &mut req_rx);
    assert!(waiting.is_empty());
    for rx in [&mut rx1, &mut rx2] {
        match rx.try_recv() {
            Ok(StreamEvent::Error(msg)) => assert!(msg.contains("shutting down"), "{msg}"),
            other => panic!("expected shutdown Error event, got {other:?}"),
        }
    }
    assert!(req_rx.try_recv().is_err(), "queued requests must be drained");
}
