//! Adversarial non-kernel CLI / GGUF / tokenizer / MixedIq loader tests.
use crate::config::ModelConfig;
use crate::gguf::GgufFile;
use crate::tokenizer::Tokenizer;
use clap::Parser;
use std::io::Write;

fn write_gguf(
    kvs: Vec<(&str, u32, Vec<u8>)>,
    tensors: Vec<(&str, Vec<u64>, u32, u64)>,
) -> tempfile::NamedTempFile {
    let mut f = tempfile::Builder::new().suffix(".gguf").tempfile().unwrap();
    f.write_all(b"GGUF").unwrap();
    f.write_all(&3u32.to_le_bytes()).unwrap();
    f.write_all(&(tensors.len() as u64).to_le_bytes()).unwrap();
    f.write_all(&(kvs.len() as u64).to_le_bytes()).unwrap();
    for (k, vt, raw) in kvs {
        f.write_all(&(k.len() as u64).to_le_bytes()).unwrap();
        f.write_all(k.as_bytes()).unwrap();
        f.write_all(&vt.to_le_bytes()).unwrap();
        f.write_all(&raw).unwrap();
    }
    for (name, dims, tt, off) in tensors {
        f.write_all(&(name.len() as u64).to_le_bytes()).unwrap();
        f.write_all(name.as_bytes()).unwrap();
        f.write_all(&(dims.len() as u32).to_le_bytes()).unwrap();
        for d in dims {
            f.write_all(&d.to_le_bytes()).unwrap();
        }
        f.write_all(&tt.to_le_bytes()).unwrap();
        f.write_all(&off.to_le_bytes()).unwrap();
    }
    f.write_all(&[0u8; 64]).unwrap();
    f.flush().unwrap();
    f
}

fn tokens_meta(tokens: &[&str]) -> Vec<u8> {
    let mut b = Vec::new();
    b.extend_from_slice(&8u32.to_le_bytes()); // elem type string
    b.extend_from_slice(&(tokens.len() as u64).to_le_bytes());
    for t in tokens {
        b.extend_from_slice(&(t.len() as u64).to_le_bytes());
        b.extend_from_slice(t.as_bytes());
    }
    b
}

fn token_type_meta(types: &[i32]) -> Vec<u8> {
    let mut b = Vec::new();
    b.extend_from_slice(&5u32.to_le_bytes()); // elem type i32
    b.extend_from_slice(&(types.len() as u64).to_le_bytes());
    for t in types {
        b.extend_from_slice(&t.to_le_bytes());
    }
    b
}

fn minimal_tokenizer_gguf(include_bos: bool, types: Option<&[i32]>) -> tempfile::NamedTempFile {
    let mut kvs: Vec<(&str, u32, Vec<u8>)> = vec![
        ("tokenizer.ggml.tokens", 9, tokens_meta(&["a", "b"])),
        ("tokenizer.ggml.merges", 9, tokens_meta(&[])),
    ];
    if include_bos {
        kvs.push(("tokenizer.ggml.bos_token_id", 4, 999u32.to_le_bytes().to_vec()));
    }
    if let Some(types) = types {
        kvs.push(("tokenizer.ggml.token_type", 9, token_type_meta(types)));
    }
    write_gguf(kvs, vec![])
}

#[test]
fn brutal_tokenizer_rejects_out_of_range_bos() {
    // bos_token_id=999 with a 2-token vocab must fail loudly, not silently
    // emit an invalid token id on encode(add_bos=true).
    let g = minimal_tokenizer_gguf(true, Some(&[1, 1]));
    let f = GgufFile::open(g.path(), true).unwrap();
    assert!(
        Tokenizer::from_gguf(&f).is_err(),
        "out-of-range bos_token_id must be rejected by Tokenizer::from_gguf"
    );
}

#[test]
fn brutal_tokenizer_rejects_token_type_length_mismatch() {
    // token_type array length must match tokens length rather than silently
    // defaulting missing entries to type 1 (which un-marks special tokens).
    let g2 = minimal_tokenizer_gguf(false, Some(&[1]));
    let f2 = GgufFile::open(g2.path(), true).unwrap();
    match Tokenizer::from_gguf(&f2) {
        Ok(_) => panic!("Tokenizer::from_gguf accepted mismatched token_type length (tokens=2, types=1)"),
        Err(e) => {
            let msg = e.to_string();
            eprintln!("tokenizer token_type mismatch rejection: {msg}");
            assert!(
                msg.contains("token_type") || msg.contains("mismatch"),
                "error must identify token_type length mismatch: {msg}"
            );
        }
    }
}

fn base_model_kvs() -> Vec<(&'static str, u32, Vec<u8>)> {
    let mut pat = Vec::new();
    pat.extend_from_slice(&7u32.to_le_bytes());
    pat.extend_from_slice(&4u64.to_le_bytes());
    pat.extend_from_slice(&[1, 1, 1, 0]);
    vec![
        ("muse-glimmer.block_count", 4, 4u32.to_le_bytes().to_vec()),
        ("muse-glimmer.embedding_length", 4, 16u32.to_le_bytes().to_vec()),
        ("muse-glimmer.feed_forward_length", 4, 32u32.to_le_bytes().to_vec()),
        ("muse-glimmer.attention.head_count", 4, 4u32.to_le_bytes().to_vec()),
        ("muse-glimmer.attention.head_count_kv", 4, 2u32.to_le_bytes().to_vec()),
        ("muse-glimmer.attention.key_length", 4, 4u32.to_le_bytes().to_vec()),
        ("muse-glimmer.vocab_size", 4, 8u32.to_le_bytes().to_vec()),
        ("muse-glimmer.rope.freq_base", 6, 500000.0f32.to_le_bytes().to_vec()),
        ("muse-glimmer.attention.layer_norm_rms_epsilon", 6, 1e-5f32.to_le_bytes().to_vec()),
        ("muse-glimmer.final_logit_softcapping", 6, 20.0f32.to_le_bytes().to_vec()),
        ("muse-glimmer.logit_scale", 6, 0.196f32.to_le_bytes().to_vec()),
        ("muse-glimmer.attention.sliding_window", 4, 2048u32.to_le_bytes().to_vec()),
        ("muse-glimmer.attention.sliding_window_pattern", 9, pat),
        ("tokenizer.ggml.bos_token_id", 4, 1u32.to_le_bytes().to_vec()),
        ("tokenizer.ggml.eos_token_id", 4, 2u32.to_le_bytes().to_vec()),
        ("tokenizer.ggml.eot_token_id", 4, 3u32.to_le_bytes().to_vec()),
        ("tokenizer.ggml.padding_token_id", 4, 4u32.to_le_bytes().to_vec()),
        ("general.sampling.temp", 6, 1.0f32.to_le_bytes().to_vec()),
        ("general.sampling.top_p", 6, 0.95f32.to_le_bytes().to_vec()),
        ("general.sampling.top_k", 5, 64i32.to_le_bytes().to_vec()),
    ]
}

fn expect_model_config_err(mutate: impl FnOnce(&mut Vec<(&'static str, u32, Vec<u8>)>)) {
    let mut kvs = base_model_kvs();
    mutate(&mut kvs);
    let g = write_gguf(kvs, vec![]);
    let f = GgufFile::open(g.path(), false).unwrap();
    assert!(ModelConfig::from_gguf(&f).is_err(), "malformed metadata must be rejected");
}

#[test]
fn brutal_model_config_rejects_all_invalid_metadata_classes() {
    // Baseline is valid.
    let g = write_gguf(base_model_kvs(), vec![]);
    let f = GgufFile::open(g.path(), false).unwrap();
    assert!(ModelConfig::from_gguf(&f).is_ok());

    expect_model_config_err(|kvs| kvs.iter_mut().find(|k| k.0 == "muse-glimmer.attention.head_count").unwrap().2 = 5u32.to_le_bytes().to_vec());
    expect_model_config_err(|kvs| kvs.iter_mut().find(|k| k.0 == "muse-glimmer.attention.head_count_kv").unwrap().2 = 0u32.to_le_bytes().to_vec());
    expect_model_config_err(|kvs| kvs.iter_mut().find(|k| k.0 == "muse-glimmer.attention.key_length").unwrap().2 = 0u32.to_le_bytes().to_vec());
    expect_model_config_err(|kvs| kvs.iter_mut().find(|k| k.0 == "tokenizer.ggml.eos_token_id").unwrap().2 = 999u32.to_le_bytes().to_vec());
    expect_model_config_err(|kvs| kvs.iter_mut().find(|k| k.0 == "general.sampling.top_p").unwrap().2 = 0.0f32.to_le_bytes().to_vec());
    expect_model_config_err(|kvs| kvs.iter_mut().find(|k| k.0 == "general.sampling.top_k").unwrap().2 = 0i32.to_le_bytes().to_vec());
    expect_model_config_err(|kvs| kvs.iter_mut().find(|k| k.0 == "general.sampling.temp").unwrap().2 = f32::NAN.to_le_bytes().to_vec());
    expect_model_config_err(|kvs| kvs.iter_mut().find(|k| k.0 == "muse-glimmer.rope.freq_base").unwrap().2 = f32::INFINITY.to_le_bytes().to_vec());
    expect_model_config_err(|kvs| kvs.iter_mut().find(|k| k.0 == "muse-glimmer.attention.sliding_window").unwrap().2 = 0u32.to_le_bytes().to_vec());
    expect_model_config_err(|kvs| kvs.iter_mut().find(|k| k.0 == "muse-glimmer.logit_scale").unwrap().2 = 0.0f32.to_le_bytes().to_vec());
    expect_model_config_err(|kvs| kvs.iter_mut().find(|k| k.0 == "muse-glimmer.final_logit_softcapping").unwrap().2 = (-1.0f32).to_le_bytes().to_vec());
    expect_model_config_err(|kvs| kvs.retain(|k| k.0 != "tokenizer.ggml.padding_token_id"));
}

fn token_embd_test_cfg() -> ModelConfig {
    // n_embd=256 keeps the element count divisible by the 256-element
    // quantized block size, so `GgufFile::open` accepts the fixture
    // and the rejection/acceptance under test is the loader's.
    ModelConfig {
        n_layer: 1, n_embd: 256, n_ff: 32, n_head: 4, n_head_kv: 2, head_dim: 4,
        n_vocab: 2, rms_eps: 1e-5, post_norm_eps: 1e-8, rope_freq_base: 1.0,
        logit_scale: 1.0, final_logit_softcap: 0.0, swa_window: 4,
        swa_pattern: vec![true], bos_token_id: 0, eos_token_id: 1, eot_token_id: 0,
        pad_token_id: 0, default_temp: 1.0, default_top_p: 0.95, default_top_k: 64,
    }
}

#[test]
fn brutal_iq4_xs_token_embd_valid_dims_is_accepted() {
    // IQ4_XS (raw_type 23) token_embd is supported: the loader dequantizes
    // it to host BF16. With dims matching the config ([n_embd, n_vocab])
    // the embedding classification/dims stage must pass, so a bare
    // fixture fails only later, at the next required tensor.
    assert_eq!(crate::iq::BlockKind::from_raw_type(23), Some(crate::iq::BlockKind::Iq4Xs));
    let g = write_gguf(vec![], vec![("token_embd.weight", vec![256, 2], 23, 0)]);
    let f = GgufFile::open(g.path(), false).unwrap();
    let err = crate::iq::MixedIqWeights::load(&f, &token_embd_test_cfg())
        .err()
        .map(|e| e.to_string())
        .expect("bare fixture must fail on a later required tensor");
    assert_eq!(err, "missing tensor: output.weight", "valid-dim IQ4_XS embedding must be accepted past the embedding stage: {err}");
}

#[test]
fn brutal_unsupported_token_embd_type_rejected_loudly_with_explicit_type() {
    // Q5_K (raw_type 13) / Q6_K (raw_type 14) have no MixedIq BlockKind
    // (they are only transcoded for attn_k/attn_v), so a token_embd in
    // either must be rejected naming the tensor, type, and raw_type --
    // with dims correct, so the rejection is the type, not a dims error.
    assert!(crate::iq::BlockKind::from_raw_type(13).is_none(), "Q5_K is not a MixedIq kernel kind");
    assert!(crate::iq::BlockKind::from_raw_type(14).is_none(), "Q6_K is not a MixedIq kernel kind");
    for (raw_type, type_name) in [(13u32, "Q5_K"), (14, "Q6_K")] {
        let g = write_gguf(vec![], vec![("token_embd.weight", vec![256, 2], raw_type, 0)]);
        let f = GgufFile::open(g.path(), false).unwrap();
        let err = crate::iq::MixedIqWeights::load(&f, &token_embd_test_cfg())
            .err()
            .map(|e| e.to_string())
            .expect("unsupported token_embd type must be rejected");
        assert!(
            err.contains("token_embd.weight") && err.contains(type_name)
                && err.contains(&format!("raw_type={raw_type}")),
            "error must identify token_embd.weight / {type_name} / raw_type={raw_type}: {err}"
        );
    }
}

fn parse_serve(draft: Option<&std::path::Path>, extra: &[&str]) -> crate::cli::ServeArgs {
    use crate::Cmd;
    let mut args: Vec<String> = vec![
        "glimmer-forge".into(), "--model".into(), "dummy.gguf".into(),
    ];
    if let Some(p) = draft {
        args.push("--draft".into());
        args.push(p.to_string_lossy().into_owned());
    }
    args.extend(["serve".into(), "--no-vision".into()]);
    if draft.is_none() {
        args.push("--no-draft".into());
    }
    args.extend(extra.iter().map(|s| s.to_string()));
    let cli = crate::Cli::try_parse_from(args)
        .unwrap_or_else(|e| panic!("parse failed for draft={draft:?} extra={extra:?}: {e}"));
    match cli.cmd {
        Cmd::Serve(a) => *a,
        _ => unreachable!(),
    }
}

#[test]
fn brutal_serve_validation_rejects_zero_slots_batches_and_checks_regressions() {
    let draft = tempfile::NamedTempFile::new().unwrap();

    // Existing/expected validations must keep rejecting bad flags.
    let reject = |args: &[&str], draft: Option<&std::path::Path>| -> Option<String> {
        let a = parse_serve(draft, args);
        let d = draft.unwrap_or(std::path::Path::new("dummy-draft.gguf"));
        crate::cli::validate_serve_args(&a, Some(d), None)
            .err()
            .map(|e| e.to_string())
    };
    // Pairing requirements are enforced by clap `requires` / `requires_if_eq`
    // at parse time, so these never reach `validate_serve_args`.
    for extra in [
        vec!["--diagnostics", "summary"],
        vec!["--diagnostics", "trace"],
        vec!["--kv-cache-dir", "C:\\tmp\\kv"],
        vec!["--kv-cache-disk-gib", "4"],
    ] {
        let mut argv: Vec<String> = vec!["glimmer-forge".into(), "--model".into(), "dummy.gguf".into(), "serve".into(), "--no-vision".into(), "--no-draft".into()];
        argv.extend(extra.iter().map(|s| s.to_string()));
        assert!(crate::Cli::try_parse_from(argv).is_err(), "unpaired {extra:?} must fail clap parse");
    }
    assert!(reject(&["--diagnostics-max-mib", "0"], None).unwrap().contains("diagnostics-max-mib"));
    assert!(reject(&["--max-waiting-requests", "0"], None).unwrap().contains("max-waiting-requests"));
    assert!(reject(&["--api-key", "   "], None).unwrap().contains("api-key"));
    assert!(reject(&["--kv-cache-disk-min-free-gib", "nan"], None).unwrap().contains("finite"));
    assert!(reject(&["--snapshot-cache-mib", "0"], None).unwrap().contains("snapshot-cache-mib"));
    // Baseline with draft+vision disabled validates cleanly.
    let baseline = parse_serve(None, &[]);
    assert!(crate::cli::validate_serve_args(&baseline, None, None).is_ok(), "no-draft/no-vision baseline");

    // Missing validation: zero draft slots / zero mixed batch silently fall
    // back to 1 / 0-token prefill chunks instead of failing fast.
    let zero_draft_rejected = reject(&["--draft-slots", "0"], Some(draft.path())).is_some();
    let zero_mixed_rejected = reject(&["--mixed-batch", "0"], None).is_some();
    assert!(
        zero_draft_rejected && zero_mixed_rejected,
        "--draft-slots 0 rejected={zero_draft_rejected}, --mixed-batch 0 rejected={zero_mixed_rejected}"
    );
}

#[test]
fn brutal_cli_model_and_serve_numeric_limits_are_validated() {
    // Global sizing flags must reject zero values before model open.
    for (ctx, slots, batch, needle) in [
        (0usize, 8usize, 6144usize, "--max-ctx"),
        (131072, 0, 6144, "--max-slots"),
        (131072, 8, 0, "--max-batch"),
    ] {
        let err = crate::cli::validate_model_limits(ctx, slots, batch)
            .unwrap_err()
            .to_string();
        assert!(err.contains(needle), "error must name {needle}: {err}");
    }
    assert!(crate::cli::validate_model_limits(131072, 8, 6144).is_ok());

    let draft = tempfile::NamedTempFile::new().unwrap();
    let a = parse_serve(Some(draft.path()), &["--draft-slots", "0"]);
    assert!(crate::cli::validate_serve_args(&a, Some(draft.path()), None).is_err());
    let a = parse_serve(None, &["--mixed-batch", "0"]);
    assert!(crate::cli::validate_serve_args(&a, None, None).is_err());
    let a = parse_serve(None, &["--diagnostics-keep-files", "0"]);
    assert!(crate::cli::validate_serve_args(&a, None, None).is_err());

    // draft-slots above max-slots is rejected explicitly, not silently clamped.
    let a = parse_serve(Some(draft.path()), &["--draft-slots", "16"]);
    let err = crate::cli::validate_serve_limits(&a, 131072, 8, 6144)
        .unwrap_err()
        .to_string();
    assert!(err.contains("--draft-slots") && err.contains("--max-slots"), "{err}");
    let ok = parse_serve(Some(draft.path()), &["--draft-slots", "8", "--mixed-batch", "512"]);
    assert!(crate::cli::validate_serve_limits(&ok, 131072, 8, 6144).is_ok());
}

#[test]
fn brutal_profile_draft_slots_clamp_when_max_slots_shrinks() {
    // `--profile p1 --max-slots 4 serve` with no `--draft-slots`: the
    // preset fills draft_slots=8, which must clamp to 4 rather than
    // error in validate_serve_limits / run_serve.
    let parsed = crate::Cli::try_parse_from(vec![
        "glimmer-forge", "--model", "dummy.gguf", "--profile", "p1", "--max-slots", "4",
        "serve", "--no-vision", "--no-draft",
    ]).unwrap();
    let limits = parsed.resolve_limits();
    assert_eq!(limits.1, 4);
    let crate::Cmd::Serve(mut args) = parsed.cmd else { panic!("serve") };
    args.apply_profile_defaults(Some(crate::Profile::P1));
    assert_eq!(args.effective_draft_slots(), 8);
    assert!(args.draft_slots_from_profile);
    assert!(crate::cli::validate_serve_limits(&args, limits.0, limits.1, limits.2).is_ok());
    args.clamp_profile_draft_slots(limits.1);
    assert_eq!(args.effective_draft_slots(), 4);
    // An explicit `--draft-slots 8` with `--max-slots 4` still errors.
    let draft = tempfile::NamedTempFile::new().unwrap();
    let explicit = parse_serve(Some(draft.path()), &["--draft-slots", "8"]);
    assert!(!explicit.draft_slots_from_profile);
    assert!(crate::cli::validate_serve_limits(&explicit, 131072, 4, 6144).is_err());
}

#[test]
fn brutal_parse_lora_and_control_dose_edges() {
    for bad in ["x:NaN", "x:inf", "x:-inf", "x:1e39", "x:", ":", "x:notnum", "x:1.0:2.0"] {
        assert!(crate::parse_lora(bad).is_err(), "--lora {bad:?} must be rejected");
    }
    let ok = crate::parse_lora("D:\\models\\x.gguf:-0.5").unwrap();
    assert_eq!(ok.scale, -0.5);
    // --last duration overflow / bad suffix.
    assert!(crate::parse_last_duration("999999999999999999999999h").is_err());
    assert!(crate::parse_last_duration("10ms").is_err());
}
