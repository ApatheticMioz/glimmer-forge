//! Zero-bloat external `ffmpeg`/`ffprobe` video frame extraction.
//!
//! Mirrors `llama.cpp` `mtmd` (external `ffmpeg`/`ffprobe` subprocesses, zero
//! extra Cargo dependencies) and `vLLM` budget limits (`fps`, `max_frames`,
//! `max_pixels` snapped to `crate::vision::VIT_CELL = 28`).

use crate::vision::compute_vit_dims;
use serde::Deserialize;
use serde_json::Value;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Duration;
use tempfile::Builder;
use tokio::io::AsyncReadExt;
use tokio::process::Command;

/// Default maximum number of frames sampled per video.
pub const DEFAULT_MAX_VIDEO_FRAMES: usize = 16;
/// Default frame sampling rate in frames per second.
pub const DEFAULT_VIDEO_FPS: f64 = 1.0;
/// Default per-frame pixel budget (matches `VisionTest` default).
pub const DEFAULT_VIDEO_MAX_PIXELS: usize = 896 * 896;
/// Hard ceiling on configured `max_frames` to prevent unbounded memory/KV usage.
pub const MAX_ALLOWED_VIDEO_FRAMES: usize = 256;
/// Default wall-clock timeout for `ffprobe`/`ffmpeg` subprocesses (seconds).
pub const DEFAULT_FFMPEG_TIMEOUT_SECS: u64 = 30;
const MAX_FFMPEG_TIMEOUT_SECS: u64 = 600;

const MAX_INPUT_VIDEO_BYTES: usize = 256 * 1024 * 1024;
const MAX_TOTAL_FRAME_BYTES: usize = 128 * 1024 * 1024;
const MAX_VIDEO_DIM: u32 = 16_384;
const MAX_VIDEO_DURATION_S: f64 = 3_600.0;
const MAX_NB_FRAMES_REPORTED: u64 = 10_000_000;
const PNG_SIG: [u8; 8] = [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];

#[derive(Debug, Clone)]
pub struct VideoConfig {
    pub ffmpeg_dir: Option<PathBuf>,
    pub max_frames: usize,
    pub fps: f64,
    pub max_pixels: usize,
}

impl Default for VideoConfig {
    fn default() -> Self {
        Self {
            ffmpeg_dir: None,
            max_frames: DEFAULT_MAX_VIDEO_FRAMES,
            fps: DEFAULT_VIDEO_FPS,
            max_pixels: DEFAULT_VIDEO_MAX_PIXELS,
        }
    }
}

impl VideoConfig {
    pub fn validate(&self) -> Result<(), String> {
        if self.max_frames == 0 || self.max_frames > MAX_ALLOWED_VIDEO_FRAMES {
            return Err(format!(
                "invalid max_video_frames {} (expected 1..={})",
                self.max_frames, MAX_ALLOWED_VIDEO_FRAMES
            ));
        }
        if !self.fps.is_finite() || self.fps <= 0.0 {
            return Err(format!(
                "invalid video_fps {} (expected finite positive value)",
                self.fps
            ));
        }
        if self.max_pixels == 0 {
            return Err("invalid video max_pixels 0 (expected > 0)".to_string());
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct VideoProbe {
    pub codec: String,
    pub width: u32,
    pub height: u32,
    pub duration_s: f64,
    pub nb_frames: Option<u64>,
}

/// Locate an external CLI binary (`ffmpeg` or `ffprobe`) inside `dir` (when
/// specified) or on `PATH`. Handles `.exe` automatically on Windows and fails
/// loudly with an actionable error if missing.
pub fn resolve_tool(name: &str, dir: Option<&Path>) -> Result<PathBuf, String> {
    if name.is_empty()
        || name.contains('/')
        || name.contains('\\')
        || name.contains("..")
    {
        return Err(format!("invalid tool name '{}'", name));
    }

    let candidates: Vec<String> = if cfg!(windows) {
        if name.to_ascii_lowercase().ends_with(".exe") {
            vec![name.to_string()]
        } else {
            vec![format!("{}.exe", name), name.to_string()]
        }
    } else {
        vec![name.to_string()]
    };

    if let Some(d) = dir {
        if !d.is_dir() {
            return Err(format!(
                "configured --video-ffmpeg-dir '{}' is not an existing directory",
                d.display()
            ));
        }
        for cand in &candidates {
            let p = d.join(cand);
            if p.is_file() {
                return Ok(p);
            }
        }
        return Err(format!(
            "{} not found in '{}' (checked {:?})",
            name,
            d.display(),
            candidates
        ));
    }

    let path_var = std::env::var_os("PATH").ok_or_else(|| {
        format!(
            "PATH is unset; cannot locate '{}' (pass --video-ffmpeg-dir / GLIMMER_VIDEO_FFMPEG_DIR)",
            name
        )
    })?;
    for entry in std::env::split_paths(&path_var) {
        for cand in &candidates {
            let p = entry.join(cand);
            if p.is_file() {
                return Ok(p);
            }
        }
    }

    Err(format!(
        "{} not found on PATH; install ffmpeg/ffprobe or pass --video-ffmpeg-dir / GLIMMER_VIDEO_FFMPEG_DIR",
        name
    ))
}

fn validate_video_container(data: &[u8]) -> Result<(), String> {
    if data.is_empty() {
        return Err("video input is empty".to_string());
    }
    if data.len() > MAX_INPUT_VIDEO_BYTES {
        return Err(format!(
            "video input is {} bytes, exceeding limit of {} bytes",
            data.len(),
            MAX_INPUT_VIDEO_BYTES
        ));
    }
    let is_isobmff = data.len() >= 12 && &data[4..8] == b"ftyp";
    let is_ebml = data.len() >= 4 && data[0..4] == [0x1A, 0x45, 0xDF, 0xA3];
    let is_avi = data.len() >= 12 && &data[0..4] == b"RIFF" && &data[8..12] == b"AVI ";
    let is_flv = data.len() >= 4 && &data[0..3] == b"FLV";
    if !(is_isobmff || is_ebml || is_avi || is_flv) {
        return Err(
            "unsupported or unrecognized video container magic bytes (expected MP4/MOV/WebM/MKV/AVI/FLV)"
                .to_string(),
        );
    }
    Ok(())
}

fn parse_optional_duration(val: Option<&Value>, label: &str) -> Result<Option<f64>, String> {
    let Some(v) = val else {
        return Ok(None);
    };
    let parsed = match v {
        Value::Null => return Ok(None),
        Value::String(s) => {
            let t = s.trim();
            if t.is_empty() || t.eq_ignore_ascii_case("N/A") {
                return Ok(None);
            }
            t.parse::<f64>()
                .map_err(|e| format!("invalid {} '{}': {}", label, t, e))?
        }
        Value::Number(n) => n
            .as_f64()
            .ok_or_else(|| format!("non-representable {} '{}'", label, n))?,
        other => {
            return Err(format!("unexpected type for {}: {}", label, other));
        }
    };
    if !parsed.is_finite() || parsed <= 0.0 {
        return Err(format!(
            "invalid {} {} (expected finite positive seconds)",
            label, parsed
        ));
    }
    if parsed > MAX_VIDEO_DURATION_S {
        return Err(format!(
            "{} {:.2}s exceeds maximum allowed {:.2}s",
            label, parsed, MAX_VIDEO_DURATION_S
        ));
    }
    Ok(Some(parsed))
}

fn parse_optional_u64(val: Option<&Value>, label: &str) -> Result<Option<u64>, String> {
    let Some(v) = val else {
        return Ok(None);
    };
    let parsed = match v {
        Value::Null => return Ok(None),
        Value::String(s) => {
            let t = s.trim();
            if t.is_empty() || t.eq_ignore_ascii_case("N/A") {
                return Ok(None);
            }
            t.parse::<u64>()
                .map_err(|e| format!("invalid {} '{}': {}", label, t, e))?
        }
        Value::Number(n) => n
            .as_u64()
            .ok_or_else(|| format!("invalid unsigned integer {} '{}'", label, n))?,
        other => {
            return Err(format!("unexpected type for {}: {}", label, other));
        }
    };
    if parsed == 0 || parsed > MAX_NB_FRAMES_REPORTED {
        return Err(format!(
            "invalid {} {} (expected 1..={})",
            label, parsed, MAX_NB_FRAMES_REPORTED
        ));
    }
    Ok(Some(parsed))
}

fn parse_dim(val: Option<&Value>, label: &str) -> Result<u32, String> {
    let raw = val
        .and_then(|v| v.as_u64())
        .ok_or_else(|| format!("ffprobe output missing valid {}", label))?;
    if raw == 0 || raw > MAX_VIDEO_DIM as u64 {
        return Err(format!(
            "invalid video {} {} (expected 1..={})",
            label, raw, MAX_VIDEO_DIM
        ));
    }
    Ok(raw as u32)
}

/// Strictly parse `GLIMMER_FFMPEG_TIMEOUT_SECS` (unset -> `DEFAULT_FFMPEG_TIMEOUT_SECS`).
pub fn resolve_ffmpeg_timeout() -> Result<Duration, String> {
    parse_ffmpeg_timeout(std::env::var("GLIMMER_FFMPEG_TIMEOUT_SECS").ok().as_deref())
}

pub(crate) fn parse_ffmpeg_timeout(raw: Option<&str>) -> Result<Duration, String> {
    let Some(s) = raw else {
        return Ok(Duration::from_secs(DEFAULT_FFMPEG_TIMEOUT_SECS));
    };
    let secs: u64 = s
        .trim()
        .parse()
        .map_err(|_| format!("invalid GLIMMER_FFMPEG_TIMEOUT_SECS '{}': expected integer 1..={}", s, MAX_FFMPEG_TIMEOUT_SECS))?;
    if secs == 0 || secs > MAX_FFMPEG_TIMEOUT_SECS {
        return Err(format!(
            "invalid GLIMMER_FFMPEG_TIMEOUT_SECS {}: expected 1..={}",
            secs, MAX_FFMPEG_TIMEOUT_SECS
        ));
    }
    Ok(Duration::from_secs(secs))
}

#[derive(Debug, Deserialize)]
struct FfprobeOutput {
    #[serde(default)]
    streams: Vec<FfprobeStream>,
    #[serde(default)]
    format: Option<FfprobeFormat>,
}

#[derive(Debug, Deserialize)]
struct FfprobeStream {
    codec_name: Option<String>,
    width: Option<Value>,
    height: Option<Value>,
    nb_frames: Option<Value>,
    duration: Option<Value>,
}

#[derive(Debug, Deserialize)]
struct FfprobeFormat {
    duration: Option<Value>,
}

/// Parse `ffprobe -of json` output for the selected video stream.
pub(crate) fn parse_ffprobe_json(json_str: &str) -> Result<VideoProbe, String> {
    let root: FfprobeOutput = serde_json::from_str(json_str)
        .map_err(|e| format!("failed to parse ffprobe JSON: {}", e))?;
    let stream = root
        .streams
        .first()
        .ok_or_else(|| "ffprobe JSON contains no video streams".to_string())?;

    let codec = stream
        .codec_name
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| "ffprobe video stream missing codec_name".to_string())?
        .to_string();

    let width = parse_dim(stream.width.as_ref(), "width")?;
    let height = parse_dim(stream.height.as_ref(), "height")?;
    let nb_frames = parse_optional_u64(stream.nb_frames.as_ref(), "nb_frames")?;

    let stream_dur = parse_optional_duration(stream.duration.as_ref(), "stream.duration")?;
    let duration_s = match stream_dur {
        Some(d) => d,
        None => {
            let fmt_dur = root
                .format
                .as_ref()
                .and_then(|f| parse_optional_duration(f.duration.as_ref(), "format.duration").transpose())
                .transpose()?;
            fmt_dur.ok_or_else(|| {
                "ffprobe JSON missing valid positive duration in both stream and format".to_string()
            })?
        }
    };

    Ok(VideoProbe {
        codec,
        width,
        height,
        duration_s,
        nb_frames,
    })
}

fn run_sync_with_timeout<F, T>(fut: F) -> Result<T, String>
where
    F: std::future::Future<Output = Result<T, String>> + Send,
    T: Send,
{
    match tokio::runtime::Handle::try_current() {
        Ok(handle) if handle.runtime_flavor() == tokio::runtime::RuntimeFlavor::MultiThread => {
            tokio::task::block_in_place(|| handle.block_on(fut))
        }
        _ => std::thread::scope(|s| {
            s.spawn(move || {
                let rt = tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                    .map_err(|e| format!("failed to build tokio runtime for ffmpeg: {}", e))?;
                rt.block_on(fut)
            })
            .join()
            .unwrap_or_else(|_| Err("ffmpeg helper thread panicked".to_string()))
        }),
    }
}

async fn run_command_bounded(
    mut cmd: Command,
    tool_label: &str,
    max_stdout_bytes: usize,
    timeout: Duration,
) -> Result<(Vec<u8>, Vec<u8>), String> {
    cmd.stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .kill_on_drop(true);
    let mut child = cmd
        .spawn()
        .map_err(|e| format!("failed to execute {}: {}", tool_label, e))?;
    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| format!("{} stdout pipe was unavailable", tool_label))?;
    let stderr = child
        .stderr
        .take()
        .ok_or_else(|| format!("{} stderr pipe was unavailable", tool_label))?;

    let fut = async {
        let mut out_buf = Vec::new();
        let mut err_buf = Vec::new();
        let mut out_take = stdout.take((max_stdout_bytes as u64).saturating_add(1));
        let mut err_take = stderr.take(64 * 1024);
        let (out_res, err_res) = tokio::join!(
            out_take.read_to_end(&mut out_buf),
            err_take.read_to_end(&mut err_buf),
        );
        out_res.map_err(|e| format!("failed reading {} stdout: {}", tool_label, e))?;
        let _ = err_res;
        if out_buf.len() > max_stdout_bytes {
            let _ = child.kill().await;
            let _ = child.wait().await;
            return Err(format!(
                "{} output exceeded maximum allowed {} bytes",
                tool_label, max_stdout_bytes
            ));
        }
        let status = child
            .wait()
            .await
            .map_err(|e| format!("failed waiting for {}: {}", tool_label, e))?;
        if !status.success() {
            let msg = String::from_utf8_lossy(&err_buf);
            return Err(format!("{} failed (status {}): {}", tool_label, status, msg.trim()));
        }
        Ok((out_buf, err_buf))
    };

    tokio::time::timeout(timeout, fut)
        .await
        .map_err(|_| format!("{} timed out after {}s", tool_label, timeout.as_secs()))?
}

/// Probe a video file on disk using `ffprobe`.
pub fn probe_video_file(path: &Path, cfg: &VideoConfig) -> Result<VideoProbe, String> {
    let ffprobe = resolve_tool("ffprobe", cfg.ffmpeg_dir.as_deref())?;
    let timeout = resolve_ffmpeg_timeout()?;
    let mut cmd = Command::new(&ffprobe);
    cmd.args([
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=codec_name,width,height,nb_frames,duration",
        "-show_entries",
        "format=duration",
        "-of",
        "json",
    ])
    .arg(path);
    let label = format!("ffprobe '{}'", ffprobe.display());
    let (stdout_bytes, _) = run_sync_with_timeout(run_command_bounded(cmd, &label, 1024 * 1024, timeout))?;
    let stdout = String::from_utf8(stdout_bytes)
        .map_err(|e| format!("ffprobe stdout was not valid UTF-8: {}", e))?;
    parse_ffprobe_json(&stdout)
}

/// Compute `(n_frames, effective_fps, out_w, out_h)` respecting `cfg.max_frames`,
/// `cfg.fps`, and `crate::vision::compute_vit_dims` (`VIT_CELL = 28` alignment).
pub fn compute_video_frame_plan(
    probe: &VideoProbe,
    cfg: &VideoConfig,
) -> Result<(usize, f64, u32, u32), String> {
    cfg.validate()?;
    if probe.width == 0
        || probe.height == 0
        || probe.width > MAX_VIDEO_DIM
        || probe.height > MAX_VIDEO_DIM
    {
        return Err(format!(
            "invalid video dimensions {}x{} (expected 1..={})",
            probe.width, probe.height, MAX_VIDEO_DIM
        ));
    }
    if !probe.duration_s.is_finite()
        || probe.duration_s <= 0.0
        || probe.duration_s > MAX_VIDEO_DURATION_S
    {
        return Err(format!(
            "invalid video duration {}s (expected finite value in (0, {}])",
            probe.duration_s, MAX_VIDEO_DURATION_S
        ));
    }
    if let Some(nb) = probe.nb_frames {
        if nb == 0 || nb > MAX_NB_FRAMES_REPORTED {
            return Err(format!(
                "invalid video nb_frames {} (expected 1..={})",
                nb, MAX_NB_FRAMES_REPORTED
            ));
        }
    }

    let (out_w, out_h) = compute_vit_dims(probe.width, probe.height, cfg.max_pixels);
    let desired_f = (probe.duration_s * cfg.fps).round().max(1.0);
    let capped_by_max_frames = desired_f > cfg.max_frames as f64;
    let mut n_frames = if capped_by_max_frames {
        cfg.max_frames
    } else {
        desired_f as usize
    };
    let mut capped_by_nb_frames = false;
    if let Some(nb) = probe.nb_frames {
        if (nb as usize) < n_frames {
            n_frames = nb as usize;
            capped_by_nb_frames = true;
        }
    }
    n_frames = n_frames.max(1);

    let effective_fps = if capped_by_max_frames || capped_by_nb_frames {
        n_frames as f64 / probe.duration_s
    } else {
        cfg.fps
    };
    if !effective_fps.is_finite() || effective_fps <= 0.0 {
        return Err(format!(
            "computed invalid effective_fps {} from duration={}s, n_frames={}",
            effective_fps, probe.duration_s, n_frames
        ));
    }

    Ok((n_frames, effective_fps, out_w, out_h))
}

/// Split concatenated PNG frames emitted by `ffmpeg -f image2pipe -vcodec png`
/// by validating the PNG signature and walking RFC 2083 chunk lengths to `IEND`.
pub(crate) fn split_png_stream(
    bytes: &[u8],
    max_total_bytes: usize,
) -> Result<Vec<Vec<u8>>, String> {
    if bytes.is_empty() {
        return Err("ffmpeg produced zero PNG bytes".to_string());
    }
    if bytes.len() > max_total_bytes {
        return Err(format!(
            "extracted PNG stream ({} bytes) exceeds limit of {} bytes",
            bytes.len(),
            max_total_bytes
        ));
    }

    let mut frames = Vec::new();
    let mut offset = 0usize;
    while offset < bytes.len() {
        let start = offset;
        if bytes.len() - offset < PNG_SIG.len() || bytes[offset..offset + 8] != PNG_SIG {
            return Err(format!(
                "invalid PNG signature at byte offset {} in ffmpeg output",
                offset
            ));
        }
        let mut pos = offset + PNG_SIG.len();
        let mut saw_ihdr = false;
        let mut saw_iend = false;

        while pos < bytes.len() {
            if bytes.len() - pos < 12 {
                return Err(format!(
                    "truncated PNG chunk header at byte offset {}",
                    pos
                ));
            }
            let len = u32::from_be_bytes([
                bytes[pos],
                bytes[pos + 1],
                bytes[pos + 2],
                bytes[pos + 3],
            ]) as usize;
            let ctype = &bytes[pos + 4..pos + 8];
            let chunk_end = pos
                .checked_add(12)
                .and_then(|v| v.checked_add(len))
                .ok_or_else(|| format!("PNG chunk length overflow at offset {}", pos))?;
            if chunk_end > bytes.len() {
                return Err(format!(
                    "truncated PNG {:?} chunk at offset {} (need {} bytes, have {})",
                    String::from_utf8_lossy(ctype),
                    pos,
                    chunk_end - pos,
                    bytes.len() - pos
                ));
            }
            if !saw_ihdr {
                if ctype != b"IHDR" || len != 13 {
                    return Err(format!(
                        "expected 13-byte IHDR chunk at start of PNG frame (offset {})",
                        start
                    ));
                }
                saw_ihdr = true;
            }
            pos = chunk_end;
            if ctype == b"IEND" {
                if len != 0 {
                    return Err(format!(
                        "invalid IEND chunk length {} (expected 0)",
                        len
                    ));
                }
                saw_iend = true;
                break;
            }
        }

        if !saw_iend {
            return Err(format!(
                "truncated PNG frame starting at byte offset {} (missing IEND)",
                start
            ));
        }
        frames.push(bytes[start..pos].to_vec());
        offset = pos;
    }

    if frames.is_empty() {
        return Err("ffmpeg produced zero PNG frames".to_string());
    }
    Ok(frames)
}

/// Decode an in-memory video container into `(VideoProbe, Vec<png_frame_bytes>)`
/// via external `ffprobe` + `ffmpeg` subprocesses with strict size, frame, and timeout caps.
pub fn extract_video_frames_png(
    data: &[u8],
    cfg: &VideoConfig,
) -> Result<(VideoProbe, Vec<Vec<u8>>), String> {
    validate_video_container(data)?;
    cfg.validate()?;
    let timeout = resolve_ffmpeg_timeout()?;
    let ffmpeg = resolve_tool("ffmpeg", cfg.ffmpeg_dir.as_deref())?;
    let _ffprobe = resolve_tool("ffprobe", cfg.ffmpeg_dir.as_deref())?;

    let mut tmp = Builder::new()
        .prefix("glimmer-forge-video-")
        .suffix(".bin")
        .tempfile()
        .map_err(|e| format!("failed to create temporary video file: {}", e))?;
    tmp.as_file_mut()
        .write_all(data)
        .map_err(|e| format!("failed to write temporary video file '{}': {}", tmp.path().display(), e))?;
    tmp.as_file_mut()
        .flush()
        .map_err(|e| format!("failed to flush temporary video file '{}': {}", tmp.path().display(), e))?;

    let probe = probe_video_file(tmp.path(), cfg)?;
    let (n_frames, effective_fps, out_w, out_h) = compute_video_frame_plan(&probe, cfg)?;

    let vf = format!("fps={:.6},scale={}:{}", effective_fps, out_w, out_h);
    let frames_arg = n_frames.to_string();
    let mut cmd = Command::new(&ffmpeg);
    cmd.args(["-v", "error", "-i"])
        .arg(tmp.path())
        .args([
            "-vf",
            &vf,
            "-frames:v",
            &frames_arg,
            "-f",
            "image2pipe",
            "-vcodec",
            "png",
            "pipe:1",
        ]);
    let label = format!("ffmpeg '{}'", ffmpeg.display());
    let (stdout_buf, _) =
        run_sync_with_timeout(run_command_bounded(cmd, &label, MAX_TOTAL_FRAME_BYTES, timeout))?;

    let frames = split_png_stream(&stdout_buf, MAX_TOTAL_FRAME_BYTES)?;
    if frames.len() > n_frames {
        return Err(format!(
            "ffmpeg returned {} frames, exceeding requested limit {}",
            frames.len(),
            n_frames
        ));
    }
    Ok((probe, frames))
}

#[cfg(test)]
#[path = "video_tests.rs"]
mod tests;
