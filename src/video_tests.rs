//! Unit tests for `crate::video`.

use super::*;
use crate::vision::VIT_CELL;

fn make_minimal_png(payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&PNG_SIG);
    let push_chunk = |dst: &mut Vec<u8>, ctype: &[u8; 4], data: &[u8]| {
        dst.extend_from_slice(&(data.len() as u32).to_be_bytes());
        dst.extend_from_slice(ctype);
        dst.extend_from_slice(data);
        dst.extend_from_slice(&[0u8; 4]); // CRC placeholder for framing tests
    };
    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&1u32.to_be_bytes());
    ihdr[4..8].copy_from_slice(&1u32.to_be_bytes());
    ihdr[8] = 8; // bit depth
    ihdr[9] = 2; // RGB
    push_chunk(&mut out, b"IHDR", &ihdr);
    push_chunk(&mut out, b"IDAT", payload);
    push_chunk(&mut out, b"IEND", &[]);
    out
}

#[test]
fn compute_plan_short_clip_and_normal_clip() {
    let cfg = VideoConfig::default();
    let short = VideoProbe {
        codec: "h264".into(),
        width: 1280,
        height: 720,
        duration_s: 0.4,
        nb_frames: Some(12),
    };
    let (n, fps, w, h) = compute_video_frame_plan(&short, &cfg).unwrap();
    assert_eq!(n, 1);
    assert!((fps - 1.0).abs() < 1e-9);
    assert_eq!(w % VIT_CELL as u32, 0);
    assert_eq!(h % VIT_CELL as u32, 0);
    assert!((w as usize) * (h as usize) <= cfg.max_pixels);

    let normal = VideoProbe {
        codec: "h264".into(),
        width: 640,
        height: 480,
        duration_s: 8.0,
        nb_frames: Some(240),
    };
    let (n, fps, _, _) = compute_video_frame_plan(&normal, &cfg).unwrap();
    assert_eq!(n, 8);
    assert!((fps - 1.0).abs() < 1e-9);
}

#[test]
fn compute_plan_long_clip_capped_by_max_frames() {
    let cfg = VideoConfig {
        max_frames: 16,
        fps: 1.0,
        max_pixels: 896 * 896,
        ..Default::default()
    };
    let long = VideoProbe {
        codec: "hevc".into(),
        width: 1920,
        height: 1080,
        duration_s: 120.0,
        nb_frames: Some(3600),
    };
    let (n, fps, w, h) = compute_video_frame_plan(&long, &cfg).unwrap();
    assert_eq!(n, 16);
    assert!((fps - (16.0 / 120.0)).abs() < 1e-9);
    assert_eq!(w % VIT_CELL as u32, 0);
    assert_eq!(h % VIT_CELL as u32, 0);
    assert!((w as usize) * (h as usize) <= cfg.max_pixels);
}

#[test]
fn compute_plan_caps_by_nb_frames_and_extreme_aspect_ratio() {
    let cfg = VideoConfig {
        max_frames: 16,
        fps: 2.0,
        max_pixels: 896 * 896,
        ..Default::default()
    };
    let probe = VideoProbe {
        codec: "h264".into(),
        width: 12_000,
        height: 20,
        duration_s: 10.0,
        nb_frames: Some(5),
    };
    let (n, fps, w, h) = compute_video_frame_plan(&probe, &cfg).unwrap();
    assert_eq!(n, 5);
    assert!((fps - 0.5).abs() < 1e-9);
    assert_eq!(w % VIT_CELL as u32, 0);
    assert_eq!(h % VIT_CELL as u32, 0);
    assert!(w >= VIT_CELL as u32 && h >= VIT_CELL as u32);
    assert!((w as usize) * (h as usize) <= cfg.max_pixels);
}

#[test]
fn compute_plan_rejects_zero_dims_and_invalid_inputs() {
    let cfg = VideoConfig::default();
    let bad_dims = VideoProbe {
        codec: "h264".into(),
        width: 0,
        height: 720,
        duration_s: 2.0,
        nb_frames: None,
    };
    assert!(compute_video_frame_plan(&bad_dims, &cfg).is_err());

    let absurd_dims = VideoProbe {
        codec: "h264".into(),
        width: MAX_VIDEO_DIM + 1,
        height: 720,
        duration_s: 2.0,
        nb_frames: None,
    };
    assert!(compute_video_frame_plan(&absurd_dims, &cfg).is_err());

    let bad_dur = VideoProbe {
        codec: "h264".into(),
        width: 640,
        height: 480,
        duration_s: f64::NAN,
        nb_frames: None,
    };
    assert!(compute_video_frame_plan(&bad_dur, &cfg).is_err());

    let bad_cfg = VideoConfig {
        max_frames: 0,
        ..Default::default()
    };
    let ok_probe = VideoProbe {
        codec: "h264".into(),
        width: 640,
        height: 480,
        duration_s: 2.0,
        nb_frames: None,
    };
    assert!(compute_video_frame_plan(&ok_probe, &bad_cfg).is_err());
}

#[test]
fn split_png_stream_valid_multi_png_including_embedded_iend_bytes() {
    // Embed literal "IEND" inside IDAT to verify chunk-length parsing does not split early.
    let p1 = make_minimal_png(b"abcIENDdef");
    let p2 = make_minimal_png(b"second-frame");
    let mut combined = p1.clone();
    combined.extend_from_slice(&p2);

    let frames = split_png_stream(&combined, 1024 * 1024).unwrap();
    assert_eq!(frames.len(), 2);
    assert_eq!(frames[0], p1);
    assert_eq!(frames[1], p2);
}

#[test]
fn split_png_stream_rejects_truncated_and_garbage() {
    assert!(split_png_stream(&[], 1024).is_err());
    assert!(split_png_stream(b"not a png stream", 1024).is_err());

    let p1 = make_minimal_png(b"payload");
    let truncated = &p1[..p1.len() - 4];
    assert!(split_png_stream(truncated, 1024).is_err());
    assert!(split_png_stream(&p1, p1.len() - 1).is_err());
}

#[test]
fn parse_ffprobe_json_fallbacks_and_errors() {
    let with_fmt_dur = r#"{
        "streams": [{"codec_name": "h264", "width": 1280, "height": 720, "nb_frames": "90", "duration": "N/A"}],
        "format": {"duration": "3.000"}
    }"#;
    let probe = parse_ffprobe_json(with_fmt_dur).unwrap();
    assert_eq!(probe.codec, "h264");
    assert_eq!(probe.width, 1280);
    assert_eq!(probe.height, 720);
    assert_eq!(probe.nb_frames, Some(90));
    assert!((probe.duration_s - 3.0).abs() < 1e-9);

    let missing_codec = r#"{
        "streams": [{"width": 640, "height": 480, "duration": "1.5"}],
        "format": {"duration": "1.5"}
    }"#;
    assert!(parse_ffprobe_json(missing_codec).is_err());

    let non_finite_stream_dur = r#"{
        "streams": [{"codec_name": "vp9", "width": 640, "height": 480, "duration": "inf"}],
        "format": {"duration": "2.0"}
    }"#;
    assert!(parse_ffprobe_json(non_finite_stream_dur).is_err());

    let nan_format_dur = r#"{
        "streams": [{"codec_name": "vp9", "width": 640, "height": 480}],
        "format": {"duration": "NaN"}
    }"#;
    assert!(parse_ffprobe_json(nan_format_dur).is_err());

    let absurd_nb_frames = r#"{
        "streams": [{"codec_name": "h264", "width": 640, "height": 480, "nb_frames": "999999999", "duration": "2.0"}]
    }"#;
    assert!(parse_ffprobe_json(absurd_nb_frames).is_err());
}

#[test]
fn validate_video_container_checks_magic_bytes() {
    let mut mp4 = vec![0u8; 16];
    mp4[4..8].copy_from_slice(b"ftyp");
    assert!(validate_video_container(&mp4).is_ok());
    assert!(validate_video_container(&[0x1A, 0x45, 0xDF, 0xA3, 0x01]).is_ok());
    assert!(validate_video_container(&[]).is_err());
    assert!(validate_video_container(b"\x89PNG\r\n\x1a\n12345678").is_err());
}

#[test]
fn parse_ffmpeg_timeout_validates_bounds() {
    assert_eq!(parse_ffmpeg_timeout(None).unwrap().as_secs(), DEFAULT_FFMPEG_TIMEOUT_SECS);
    assert_eq!(parse_ffmpeg_timeout(Some("120")).unwrap().as_secs(), 120);
    for bad in ["0", "601", "-5", "abc", ""] {
        assert!(parse_ffmpeg_timeout(Some(bad)).is_err(), "expected reject for {bad:?}");
    }
}
