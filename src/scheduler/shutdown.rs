//! Scheduler shutdown helpers: fail queued/waiting requests explicitly so
//! HTTP handlers never hang waiting for a stream event on shutdown.

use super::state::{GenRequest, PendingRequest, StreamEvent};
use std::collections::VecDeque;
use tokio::sync::mpsc;

/// Fail every waiting and newly received request explicitly on shutdown so
/// HTTP handlers never hang waiting for a stream event on a torn-down
/// scheduler, and stop admitting new work while active sequences drain.
pub(super) fn reject_pending_on_shutdown(
    waiting: &mut VecDeque<PendingRequest>,
    req_rx: &mut mpsc::Receiver<GenRequest>,
) {
    let msg = "server shutting down";
    while let Some((req, _, _, _, _)) = waiting.pop_front() {
        if !req.tx.is_closed() {
            let _ = req.tx.send(StreamEvent::Error(msg.to_string()));
        }
    }
    while let Ok(req) = req_rx.try_recv() {
        if !req.tx.is_closed() {
            let _ = req.tx.send(StreamEvent::Error(msg.to_string()));
        }
    }
}
