//! CLI unit tests: unified `--lora <path>[:scale]` parsing and
//! cross-M kernel parity checks.

use crate::parse_lora;
use std::path::PathBuf;

#[test]
fn parse_lora_handles_windows_and_unix_paths() {
    let win = parse_lora(r"D:\LLM\models\spellbreak.gguf:0.85").unwrap();
    assert_eq!(win.path, PathBuf::from(r"D:\LLM\models\spellbreak.gguf"));
    assert!((win.scale - 0.85).abs() < 1e-6);

    let unix = parse_lora("/mnt/d/LLM/loras/unbound.gguf:1.25").unwrap();
    assert_eq!(unix.path, PathBuf::from("/mnt/d/LLM/loras/unbound.gguf"));
    assert!((unix.scale - 1.25).abs() < 1e-6);

    // Bare path defaults to scale 1.0; the Windows drive colon is not a scale.
    let plain = parse_lora(r"D:\LLM\models\spellbreak.gguf").unwrap();
    assert_eq!(plain.path, PathBuf::from(r"D:\LLM\models\spellbreak.gguf"));
    assert_eq!(plain.scale, 1.0);

    assert!(parse_lora(r"D:\LLM\models\spellbreak.gguf:abc").is_err());
    assert!(parse_lora("x:NaN").is_err());
    assert!(parse_lora("x:").is_err());
    assert!(parse_lora(":1.0").is_err());
}
