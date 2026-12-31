//! Shared test helper: capture `tracing` INFO logs on the current test thread.
use std::cell::RefCell;
use std::io::Write;
use std::sync::{Arc, Mutex, Once};

#[derive(Clone, Default)]
pub(crate) struct Buf(Arc<Mutex<Vec<u8>>>);

impl Write for Buf {
    fn write(&mut self, data: &[u8]) -> std::io::Result<usize> {
        self.0.lock().unwrap().extend_from_slice(data);
        Ok(data.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl Buf {
    pub(crate) fn text(&self) -> String {
        String::from_utf8(self.0.lock().unwrap().clone()).unwrap()
    }
}

thread_local! {
    static CAPTURE: RefCell<Option<Buf>> = const { RefCell::new(None) };
}

struct CaptureWriter;

impl Write for CaptureWriter {
    fn write(&mut self, data: &[u8]) -> std::io::Result<usize> {
        CAPTURE.with(|slot| {
            if let Some(buf) = slot.borrow().as_ref() {
                buf.0.lock().unwrap().extend_from_slice(data);
            }
        });
        Ok(data.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

pub(crate) struct CaptureGuard {
    previous: Option<Buf>,
}

impl Drop for CaptureGuard {
    fn drop(&mut self) {
        CAPTURE.with(|slot| {
            *slot.borrow_mut() = self.previous.take();
        });
    }
}

/// Install one process-global INFO subscriber so callsite interest is never
/// cached as disabled by another parallel test. Events are routed to the
/// capturing thread's buffer only; tests that make HTTP requests use a
/// current-thread runtime so handlers execute on the capturing thread.
pub(crate) fn capture_info() -> (Buf, CaptureGuard) {
    static INIT: Once = Once::new();
    INIT.call_once(|| {
        let sub = tracing_subscriber::fmt()
            .with_writer(|| CaptureWriter)
            .with_ansi(false)
            .with_max_level(tracing::Level::INFO)
            .finish();
        tracing::subscriber::set_global_default(sub)
            .expect("install global test log subscriber");
        // Callsites first touched before the global default existed may have
        // cached `Interest::never`; rebuild now that the subscriber is live.
        tracing::callsite::rebuild_interest_cache();
    });
    let buf = Buf::default();
    let previous = CAPTURE.with(|slot| slot.borrow_mut().replace(buf.clone()));
    assert!(previous.is_none(), "nested capture_info on the same thread");
    (buf, CaptureGuard { previous })
}
