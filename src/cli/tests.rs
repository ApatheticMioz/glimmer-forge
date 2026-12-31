//! CLI unit tests: `parse_lora_scaled` and cross-M kernel parity checks.

use crate::parse_lora_scaled;
use std::path::PathBuf;
#[test]
fn parse_lora_scaled_handles_windows_and_unix_paths() {
    let win = parse_lora_scaled(r"D:\LLM\models\spellbreak.gguf:0.85").unwrap();
    assert_eq!(win.path, PathBuf::from(r"D:\LLM\models\spellbreak.gguf"));
    assert!((win.scale - 0.85).abs() < 1e-6);

    let unix = parse_lora_scaled("/mnt/d/LLM/loras/unbound.gguf:1.25").unwrap();
    assert_eq!(unix.path, PathBuf::from("/mnt/d/LLM/loras/unbound.gguf"));
    assert!((unix.scale - 1.25).abs() < 1e-6);

    assert!(parse_lora_scaled(r"D:\LLM\models\spellbreak.gguf").is_err());
    assert!(parse_lora_scaled(r"D:\LLM\models\spellbreak.gguf:abc").is_err());
    assert!(parse_lora_scaled(":1.0").is_err());
}
