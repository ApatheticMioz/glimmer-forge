//! Bounded, non-blocking JSONL writer on a dedicated background thread.
//!
//! Producers use `try_send` on a 4096-message `sync_channel`; when the
//! channel is full the event is dropped and counted instead of
//! stalling an inference thread. Rotation is size-based and keeps at
//! most `keep_files` rotated files (`.1`..`.N`).

use super::CHANNEL_CAPACITY;
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, Sender, SyncSender, TrySendError};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;

enum WriterMessage {
    Line(String),
    Flush(Sender<()>),
    Shutdown,
}

pub struct BoundedWriter {
    sender: Mutex<Option<SyncSender<WriterMessage>>>,
    handle: Mutex<Option<JoinHandle<()>>>,
    dropped: Arc<AtomicU64>,
    #[allow(dead_code)]
    paused: Arc<AtomicBool>,
}

impl BoundedWriter {
    pub fn new(path: PathBuf, max_mib: u64, keep_files: usize) -> io::Result<Self> {
        Self::with_max_bytes(
            path,
            max_mib.saturating_mul(1024).saturating_mul(1024),
            keep_files,
        )
    }

    /// `max_bytes == 0` disables rotation.
    pub fn with_max_bytes(path: PathBuf, max_bytes: u64, keep_files: usize) -> io::Result<Self> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        let (tx, rx) = mpsc::sync_channel::<WriterMessage>(CHANNEL_CAPACITY);
        let dropped = Arc::new(AtomicU64::new(0));
        let paused = Arc::new(AtomicBool::new(false));
        let paused_worker = Arc::clone(&paused);
        let handle = thread::Builder::new()
            .name("glimmer-diag-writer".to_owned())
            .spawn(move || writer_loop(&path, max_bytes, keep_files, &rx, &paused_worker))?;
        Ok(Self {
            sender: Mutex::new(Some(tx)),
            handle: Mutex::new(Some(handle)),
            dropped,
            paused,
        })
    }

    /// Enqueue one JSONL line. Never blocks; returns `false` (and
    /// increments `dropped_events`) when the channel is full or shut.
    pub fn send_line(&self, line: impl Into<String>) -> bool {
        let sender = self
            .sender
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let Some(sender) = sender.as_ref() else {
            self.dropped.fetch_add(1, Ordering::Relaxed);
            return false;
        };
        match sender.try_send(WriterMessage::Line(line.into())) {
            Ok(()) => true,
            Err(TrySendError::Full(_)) | Err(TrySendError::Disconnected(_)) => {
                self.dropped.fetch_add(1, Ordering::Relaxed);
                false
            }
        }
    }

    pub fn dropped_events(&self) -> u64 {
        self.dropped.load(Ordering::Relaxed)
    }

    #[allow(dead_code)]
    pub fn is_shutdown(&self) -> bool {
        self.handle
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .is_none()
    }

    /// Pause/resume draining, for overload torture tests only.
    #[allow(dead_code)]
    pub(crate) fn set_paused(&self, paused: bool) {
        self.paused.store(paused, Ordering::SeqCst);
    }

    /// Flush every queued line to disk and join the writer thread.
    /// Idempotent; a second call is a no-op.
    pub fn flush_and_shutdown(&self) {
        let handle = self
            .handle
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .take();
        let Some(handle) = handle else { return };
        let sender = self
            .sender
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone();
        if let Some(sender) = sender {
            let (reply_tx, reply_rx) = mpsc::channel();
            if sender.send(WriterMessage::Flush(reply_tx)).is_ok() {
                let _ = reply_rx.recv();
            }
            let _ = sender.send(WriterMessage::Shutdown);
        }
        let _ = handle.join();
        *self
            .sender
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = None;
    }
}

impl Drop for BoundedWriter {
    fn drop(&mut self) {
        self.flush_and_shutdown();
    }
}

fn open_append(path: &Path) -> io::Result<File> {
    OpenOptions::new().create(true).append(true).open(path)
}

fn file_len(path: &Path) -> u64 {
    match fs::metadata(path) {
        Ok(metadata) => metadata.len(),
        Err(_) => 0,
    }
}

pub(crate) fn rotated_path(path: &Path, index: usize) -> PathBuf {
    let mut name = path.as_os_str().to_owned();
    name.push(format!(".{index}"));
    PathBuf::from(name)
}

fn rename_if_exists(from: &Path, to: &Path) -> io::Result<()> {
    match fs::rename(from, to) {
        Ok(()) => Ok(()),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(error),
    }
}

/// Shift `path` to `.1`, `.1` to `.2`, ..., deleting the oldest.
/// `keep_files == 0` removes the current file instead of rotating it.
pub(crate) fn rotate_files(path: &Path, keep_files: usize) -> io::Result<()> {
    if keep_files == 0 {
        if path.exists() {
            fs::remove_file(path)?;
        }
        return Ok(());
    }
    let oldest = rotated_path(path, keep_files);
    if oldest.exists() {
        fs::remove_file(oldest)?;
    }
    for index in (1..=keep_files).rev() {
        let from = if index == 1 {
            path.to_path_buf()
        } else {
            rotated_path(path, index - 1)
        };
        rename_if_exists(&from, &rotated_path(path, index))?;
    }
    Ok(())
}

fn rotate_and_reopen(
    path: &Path,
    writer: &mut Option<BufWriter<File>>,
    keep_files: usize,
) -> io::Result<()> {
    // Drop the open handle before renaming: Windows rejects renaming an open file.
    if let Some(mut old) = writer.take() {
        let _ = old.flush();
    }
    rotate_files(path, keep_files)?;
    *writer = Some(BufWriter::new(open_append(path)?));
    Ok(())
}

fn writer_loop(
    path: &Path,
    max_bytes: u64,
    keep_files: usize,
    rx: &Receiver<WriterMessage>,
    paused: &AtomicBool,
) {
    let mut writer: Option<BufWriter<File>> = match open_append(path) {
        Ok(file) => Some(BufWriter::new(file)),
        Err(error) => {
            tracing::error!(path = %path.display(), error = %error, "diagnostics writer open failed");
            return;
        }
    };
    let mut current_size = file_len(path);
    let mut dirty = false;
    if max_bytes > 0 && current_size >= max_bytes {
        match rotate_and_reopen(path, &mut writer, keep_files) {
            Ok(()) => current_size = 0,
            Err(error) => {
                tracing::error!(path = %path.display(), error = %error, "diagnostics initial rotation failed");
            }
        }
    }
    loop {
        if paused.load(Ordering::SeqCst) {
            thread::sleep(Duration::from_millis(2));
            continue;
        }
        match rx.recv_timeout(Duration::from_millis(5)) {
            Ok(WriterMessage::Line(line)) => {
                if max_bytes > 0
                    && current_size > 0
                    && current_size.saturating_add(line.len() as u64 + 1) > max_bytes
                {
                    match rotate_and_reopen(path, &mut writer, keep_files) {
                        Ok(()) => {
                            current_size = 0;
                            dirty = false;
                        }
                        Err(error) => tracing::error!(
                            path = %path.display(),
                            error = %error,
                            "diagnostics rotation failed"
                        ),
                    }
                }
                if writer.is_none() {
                    match open_append(path) {
                        Ok(file) => writer = Some(BufWriter::new(file)),
                        Err(error) => {
                            tracing::error!(path = %path.display(), error = %error, "diagnostics reopen failed");
                            continue;
                        }
                    }
                }
                if let Some(ref mut w) = writer {
                    match writeln!(w, "{line}") {
                        Ok(()) => {
                            current_size = current_size.saturating_add(line.len() as u64 + 1);
                            dirty = true;
                        }
                        Err(error) => tracing::error!(
                            path = %path.display(),
                            error = %error,
                            "diagnostics write failed"
                        ),
                    }
                }
            }
            Ok(WriterMessage::Flush(reply)) => {
                if let Some(ref mut w) = writer { let _ = w.flush(); }
                dirty = false;
                let _ = reply.send(());
            }
            Ok(WriterMessage::Shutdown) => {
                if let Some(ref mut w) = writer { let _ = w.flush(); }
                return;
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {
                if dirty {
                    if let Some(ref mut w) = writer { let _ = w.flush(); }
                    dirty = false;
                }
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                if let Some(ref mut w) = writer { let _ = w.flush(); }
                return;
            }
        }
    }
}
