//! Cross-process exclusive lock for a disk-KV namespace.
//!
//! The lock is an OS byte-range lock held on `.kv_index.lock` for the
//! lifetime of the owning `DiskIndex`. The lock file is intentionally never
//! unlinked: ownership is the OS lock, not the file's existence, so a stale
//! file left by a crashed process is harmless and the OS releases the lock
//! deterministically when the owning handle or process exits.

use std::fs::File;
use std::path::Path;

pub(super) const NAMESPACE_LOCK_NAME: &str = ".kv_index.lock";

pub(super) struct NamespaceLock {
    file: File,
}

fn contention_err(ns_dir: &Path, e: impl std::fmt::Display) -> String {
    format!(
        "disk KV namespace {} is already locked by another process ({})",
        ns_dir.display(),
        e
    )
}

fn lock_err(ns_dir: &Path, e: impl std::fmt::Display) -> String {
    format!("locking disk KV namespace {}: {e}", ns_dir.display())
}

impl NamespaceLock {
    pub(super) fn acquire(ns_dir: &Path) -> Result<Self, String> {
        #[cfg(windows)]
        {
            use std::fs::OpenOptions;
            use std::os::windows::fs::OpenOptionsExt;
            let path = ns_dir.join(NAMESPACE_LOCK_NAME);
            // FILE_SHARE_NONE: while the owner holds this handle no other
            // process (or cleanup tool) can open/unlink/replace the lock file,
            // so deleting the path cannot bypass the namespace exclusion. A
            // stale file left by a crashed process has no handle and opens
            // normally.
            let file = OpenOptions::new()
                .read(true)
                .write(true)
                .create(true)
                .truncate(false)
                .share_mode(0)
                .open(&path)
                .map_err(|e| {
                    if imp::is_busy(&e) {
                        contention_err(ns_dir, e)
                    } else {
                        format!("opening namespace lock {}: {e}", path.display())
                    }
                })?;
            match imp::try_lock(&file) {
                Ok(()) => Ok(Self { file }),
                Err(e) if imp::is_busy(&e) => Err(contention_err(ns_dir, e)),
                Err(e) => Err(lock_err(ns_dir, e)),
            }
        }
        #[cfg(unix)]
        {
            use std::fs::OpenOptions;
            let path = ns_dir.join(NAMESPACE_LOCK_NAME);
            // Keep the conventional lock file present for tooling, but the
            // exclusion itself is an OS flock on the namespace directory
            // inode: unlinking/recreating the lock file cannot create a second
            // lock domain.
            let _ = OpenOptions::new()
                .read(true)
                .write(true)
                .create(true)
                .truncate(false)
                .open(&path)
                .map_err(|e| format!("opening namespace lock {}: {e}", path.display()))?;
            let dir = File::open(ns_dir)
                .map_err(|e| format!("opening namespace directory {}: {e}", ns_dir.display()))?;
            match imp::try_lock(&dir) {
                Ok(()) => Ok(Self { file: dir }),
                Err(e) if imp::is_busy(&e) => Err(contention_err(ns_dir, e)),
                Err(e) => Err(lock_err(ns_dir, e)),
            }
        }
        #[cfg(not(any(windows, unix)))]
        {
            use std::fs::OpenOptions;
            let path = ns_dir.join(NAMESPACE_LOCK_NAME);
            let file = OpenOptions::new()
                .read(true)
                .write(true)
                .create(true)
                .truncate(false)
                .open(&path)
                .map_err(|e| format!("opening namespace lock {}: {e}", path.display()))?;
            match imp::try_lock(&file) {
                Ok(()) => Ok(Self { file }),
                Err(e) if imp::is_busy(&e) => Err(contention_err(ns_dir, e)),
                Err(e) => Err(lock_err(ns_dir, e)),
            }
        }
    }
}

impl Drop for NamespaceLock {
    fn drop(&mut self) {
        imp::unlock(&self.file);
    }
}

#[cfg(windows)]
mod imp {
    use std::ffi::c_void;
    use std::fs::File;
    use std::io;
    use std::os::windows::io::AsRawHandle;
    use std::ptr;

    #[repr(C)]
    struct Overlapped {
        internal: usize,
        internal_high: usize,
        offset: u32,
        offset_high: u32,
        h_event: *mut c_void,
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn LockFileEx(
            file: *mut c_void,
            flags: u32,
            reserved: u32,
            bytes_low: u32,
            bytes_high: u32,
            overlapped: *mut Overlapped,
        ) -> i32;
        fn UnlockFileEx(
            file: *mut c_void,
            reserved: u32,
            bytes_low: u32,
            bytes_high: u32,
            overlapped: *mut Overlapped,
        ) -> i32;
    }

    const LOCKFILE_FAIL_IMMEDIATELY: u32 = 0x1;
    const LOCKFILE_EXCLUSIVE_LOCK: u32 = 0x2;
    const ERROR_LOCK_VIOLATION: i32 = 33;
    const ERROR_SHARING_VIOLATION: i32 = 32;

    fn empty_overlapped() -> Overlapped {
        Overlapped {
            internal: 0,
            internal_high: 0,
            offset: 0,
            offset_high: 0,
            h_event: ptr::null_mut(),
        }
    }

    pub(super) fn try_lock(file: &File) -> io::Result<()> {
        let mut overlapped = empty_overlapped();
        let rc = unsafe {
            LockFileEx(
                file.as_raw_handle(),
                LOCKFILE_EXCLUSIVE_LOCK | LOCKFILE_FAIL_IMMEDIATELY,
                0,
                1,
                0,
                &mut overlapped,
            )
        };
        if rc == 0 {
            Err(io::Error::last_os_error())
        } else {
            Ok(())
        }
    }

    pub(super) fn unlock(file: &File) {
        let mut overlapped = empty_overlapped();
        unsafe {
            UnlockFileEx(file.as_raw_handle(), 0, 1, 0, &mut overlapped);
        }
    }

    pub(super) fn is_busy(e: &io::Error) -> bool {
        matches!(e.raw_os_error(), Some(ERROR_LOCK_VIOLATION) | Some(ERROR_SHARING_VIOLATION))
            || e.kind() == io::ErrorKind::WouldBlock
    }
}

#[cfg(unix)]
mod imp {
    use std::ffi::c_int;
    use std::fs::File;
    use std::io;
    use std::os::unix::io::AsRawFd;

    const LOCK_EX: c_int = 2;
    const LOCK_NB: c_int = 4;
    const LOCK_UN: c_int = 8;

    extern "C" {
        fn flock(fd: c_int, operation: c_int) -> c_int;
    }

    pub(super) fn try_lock(file: &File) -> io::Result<()> {
        let rc = unsafe { flock(file.as_raw_fd(), LOCK_EX | LOCK_NB) };
        if rc == 0 {
            Ok(())
        } else {
            Err(io::Error::last_os_error())
        }
    }

    pub(super) fn unlock(file: &File) {
        unsafe {
            flock(file.as_raw_fd(), LOCK_UN);
        }
    }

    pub(super) fn is_busy(e: &io::Error) -> bool {
        // std maps EAGAIN/EWOULDBLOCK to WouldBlock on every Unix target, so
        // this avoids hard-coding raw errno values that alias per platform.
        e.kind() == io::ErrorKind::WouldBlock
    }
}

#[cfg(not(any(windows, unix)))]
mod imp {
    use std::fs::File;
    use std::io;

    pub(super) fn try_lock(_file: &File) -> io::Result<()> {
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "namespace locking is unsupported on this platform",
        ))
    }

    pub(super) fn unlock(_file: &File) {}

    pub(super) fn is_busy(_e: &io::Error) -> bool {
        false
    }
}
