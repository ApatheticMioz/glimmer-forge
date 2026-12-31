//! Shared test helper: capture `tracing` INFO logs, runtime-agnostically.
//!
//! The global subscriber writes through [`CaptureWriter`] into a single
//! *globally active* buffer (not a thread-local one), so a handler running
//! on a Tokio worker thread under a `multi_thread` runtime is captured
//! exactly like one running on the capturing thread under
//! `current_thread`. Concurrent `capture_info` calls are serialized by an
//! exclusive lock held for the guard's lifetime, so parallel tests can
//! never interleave logs into one another's buffer; a nested call on the
//! thread that already owns a capture stacks instead of deadlocking on
//! that lock. Installing the subscriber is best-effort: if another test
//! (or production init) installed a global default first,
//! `set_global_default` simply fails and capture proceeds without
//! panicking.

use std::io::Write;
use std::sync::{Arc, Mutex, MutexGuard, Once, OnceLock};

#[derive(Clone, Default)]
pub(crate) struct Buf(Arc<Mutex<Vec<u8>>>);

impl Write for Buf {
    fn write(&mut self, data: &[u8]) -> std::io::Result<usize> {
        lock(&self.0).extend_from_slice(data);
        Ok(data.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl Buf {
    pub(crate) fn text(&self) -> String {
        String::from_utf8(lock(&self.0).clone()).unwrap_or_default()
    }
}

/// Poison-tolerant lock: a panicking writer must not wedge every later
/// capture.
fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

#[derive(Default)]
struct CaptureState {
    active: Option<Buf>,
    /// Thread that owns the exclusive capture, if any (nested captures on
    /// that thread stack on top of `active` without re-taking the lock).
    owner: Option<std::thread::ThreadId>,
    depth: usize,
}

fn state() -> &'static Mutex<CaptureState> {
    static STATE: OnceLock<Mutex<CaptureState>> = OnceLock::new();
    STATE.get_or_init(|| Mutex::new(CaptureState::default()))
}

fn capture_lock() -> &'static Mutex<()> {
    static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
    LOCK.get_or_init(|| Mutex::new(()))
}

struct CaptureWriter;

impl Write for CaptureWriter {
    fn write(&mut self, data: &[u8]) -> std::io::Result<usize> {
        // Resolve the active buffer under the state lock, then write
        // outside it so a slow buffer never blocks capture bookkeeping.
        let active = lock(state()).active.clone();
        if let Some(buf) = active {
            lock(&buf.0).extend_from_slice(data);
        }
        Ok(data.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

pub(crate) struct CaptureGuard {
    buf: Buf,
    previous: Option<Buf>,
    /// Held only by the outermost capture; dropped (releasing the
    /// exclusive lock) when this guard drops.
    lock_guard: Option<MutexGuard<'static, ()>>,
    nested: bool,
}

impl Drop for CaptureGuard {
    fn drop(&mut self) {
        {
            let mut st = lock(state());
            // Restore only if this capture is still the active one, so
            // dropping an outer guard first cannot clobber an inner one.
            if st.active.as_ref().is_some_and(|a| Arc::ptr_eq(&a.0, &self.buf.0)) {
                st.active = self.previous.take();
            }
            if self.nested {
                st.depth = st.depth.saturating_sub(1);
                if st.depth == 0 {
                    // Last live capture (possibly dropped out of LIFO
                    // order): no capture is active any more.
                    st.active = None;
                    st.owner = None;
                }
            } else if st.depth <= 1 {
                st.owner = None;
                st.depth = 0;
            } else {
                // Outermost dropped before a nested capture (non-LIFO):
                // the lock is released below, so the nested capture's
                // exclusivity ends here. Nested captures must be dropped
                // in LIFO order (as all callers do).
                st.depth -= 1;
            }
        }
        // Drop the lock guard last, after state has been restored.
        drop(self.lock_guard.take());
    }
}

/// Install the (single, process-global) INFO subscriber once, ignoring an
/// `AlreadySet` error if another test or production init got there first.
/// Events are routed to the globally active capture buffer.
pub(crate) fn capture_info() -> (Buf, CaptureGuard) {
    static INIT: Once = Once::new();
    INIT.call_once(|| {
        let sub = tracing_subscriber::fmt()
            .with_writer(|| CaptureWriter)
            .with_ansi(false)
            .with_max_level(tracing::Level::INFO)
            .finish();
        // Never panic: a global default may already be installed.
        let _ = tracing::subscriber::set_global_default(sub);
        // Callsites first touched before the global default existed may
        // have cached `Interest::never`; rebuild now that it is live.
        tracing::callsite::rebuild_interest_cache();
    });
    let me = std::thread::current().id();
    let nested = {
        let st = lock(state());
        st.owner == Some(me) && st.depth > 0
    };
    let lock_guard = if nested {
        None
    } else {
        Some(lock(capture_lock()))
    };
    let buf = Buf::default();
    let previous = {
        let mut st = lock(state());
        if nested {
            st.depth += 1;
        } else {
            st.owner = Some(me);
            st.depth = 1;
        }
        st.active.replace(buf.clone())
    };
    (buf.clone(), CaptureGuard { buf, previous, lock_guard, nested })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canary_captures_info_and_is_non_empty() {
        let (buf, _guard) = capture_info();
        tracing::info!(canary = "capture_canary_sync", "capture canary event");
        let text = buf.text();
        assert!(
            text.contains("capture canary event") && text.contains("capture_canary_sync"),
            "capture must be non-empty and contain the emitted event: {text:?}"
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn canary_captures_info_from_spawned_task() {
        let (buf, _guard) = capture_info();
        tokio::spawn(async {
            // Runs on a worker thread, not the capturing thread: the
            // global active buffer (not a thread-local) must still see it.
            tracing::info!(canary = "capture_canary_worker", "capture canary from worker");
        })
        .await
        .unwrap();
        let text = buf.text();
        assert!(
            text.contains("capture canary from worker") && text.contains("capture_canary_worker"),
            "multi_thread capture must be non-empty: {text:?}"
        );
    }
}
