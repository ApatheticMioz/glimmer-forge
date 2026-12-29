//! `llguidance`-backed constrained decoding (`json_object`, Draft 2020-12
//! `json_schema`, and Lark grammars) replacing the hand-rolled `depth: i32`
//! JSON guard.

use crate::tokenizer::Tokenizer;
use anyhow::{anyhow, Result};
use llguidance::api::TopLevelGrammar;
use llguidance::toktrie::{ApproximateTokEnv, SimpleVob, TokEnv, TokRxInfo, TokTrie, TokenId, TokenizerEnv};
use llguidance::{Matcher, ParserFactory};
use serde_json::{json, Value};
use std::sync::{Arc, OnceLock};

/// Adapter exposing `glimmer-forge`'s `Tokenizer` vocabulary to `llguidance`.
///
/// Marks `is_special` vocab entries with `TokTrie::SPECIAL_TOKEN_MARKER` (`0xFF`)
/// so real Muse control tokens stay distinct from ordinary BPE text bytes.
/// Any non-special byte token whose first byte is `0xFF` is mapped to empty
/// bytes in the trie to avoid colliding with the special-token namespace.
struct GlimmerTokEnv {
    tok: Arc<Tokenizer>,
    trie: TokTrie,
}

impl GlimmerTokEnv {
    fn new(tok: Arc<Tokenizer>, eos_id: u32) -> Self {
        let vocab_size = tok.id_to_bytes.len();
        let mut words: Vec<Vec<u8>> = Vec::with_capacity(vocab_size);
        for (i, bytes) in tok.id_to_bytes.iter().enumerate() {
            let is_spec = tok.is_special.get(i).copied().unwrap_or(false);
            if is_spec {
                let mut w = Vec::with_capacity(bytes.len() + 1);
                w.push(TokTrie::SPECIAL_TOKEN_MARKER);
                w.extend_from_slice(bytes);
                words.push(w);
            } else if bytes.first() == Some(&TokTrie::SPECIAL_TOKEN_MARKER) {
                words.push(Vec::new());
            } else {
                words.push(bytes.clone());
            }
        }
        let info = TokRxInfo {
            vocab_size: vocab_size as u32,
            tok_eos: eos_id.min(vocab_size.saturating_sub(1) as u32),
            tok_bos: Some(tok.bos_id).filter(|&id| (id as usize) < vocab_size),
            tok_pad: None,
            tok_unk: None,
            tok_end_of_turn: tok.piece_id("<|eot|>").filter(|&id| (id as usize) < vocab_size),
        };
        let trie = TokTrie::from(&info, &words);
        Self { tok, trie }
    }
}

impl TokenizerEnv for GlimmerTokEnv {
    fn tok_trie(&self) -> &TokTrie {
        &self.trie
    }

    fn tokenize_bytes(&self, s: &[u8]) -> Vec<TokenId> {
        let mut out = Vec::new();
        if let Ok(text) = std::str::from_utf8(s) {
            self.tok.encode_plain(text, &mut out);
        } else {
            out.extend_from_slice(&self.trie.greedy_tokenize(s));
        }
        out
    }

    fn tokenize_is_canonical(&self) -> bool {
        false
    }
}

/// Whitespace between two JSON tokens: enough for any indentation. Without a bound a
/// model that wants to stop where the grammar goes on can emit blank lines until
/// `max_tokens`, because its other candidates are all forbidden.
const JSON_WHITESPACE: &str = r"[\x20\x0A\x0D\x09]{1,64}";

/// Shared `llguidance::ParserFactory` built once per tokenizer / server.
pub struct GrammarEngine {
    factory: ParserFactory,
}

impl GrammarEngine {
    /// Build a `GrammarEngine` over the real `Tokenizer` vocabulary.
    pub fn from_tokenizer(tok: &Arc<Tokenizer>) -> Result<Self> {
        let eos_id = tok
            .piece_id("<|eot|>")
            .or_else(|| tok.piece_id("<|end_of_text|>"))
            .unwrap_or(0);
        let env: TokEnv = Arc::new(GlimmerTokEnv::new(tok.clone(), eos_id));
        let mut factory = ParserFactory::new_simple(&env)?;
        factory.quiet();
        Ok(Self { factory })
    }

    /// Build a single-byte `GrammarEngine` (used by CPU unit tests without a GGUF vocab).
    pub fn single_byte() -> Result<Self> {
        let env: TokEnv = Arc::new(ApproximateTokEnv::single_byte());
        let mut factory = ParserFactory::new_simple(&env)?;
        factory.quiet();
        Ok(Self { factory })
    }

    pub fn compile_grammar(&self, grammar: TopLevelGrammar) -> Result<Matcher> {
        let matcher = Matcher::new(self.factory.create_parser(grammar));
        if matcher.is_error() {
            return Err(anyhow!(
                "grammar compilation failed: {}",
                matcher.get_error().unwrap_or_else(|| "unknown error".to_string())
            ));
        }
        Ok(matcher)
    }

    pub fn compile_json_object(&self) -> Result<Matcher> {
        self.compile_json_schema(json!({ "type": "object" }))
    }

    /// `x-guidance` in the schema (`llguidance` compile options) replaces the whitespace bound.
    pub fn compile_json_schema(&self, mut schema: Value) -> Result<Matcher> {
        let Some(fields) = schema.as_object_mut() else {
            return Err(anyhow!("response_format.json_schema.schema must be a JSON object"));
        };
        fields.entry("x-guidance").or_insert_with(|| json!({ "whitespace_pattern": JSON_WHITESPACE }));
        self.compile_grammar(TopLevelGrammar::from_json_schema(schema))
    }

    pub fn compile_lark(&self, lark: String) -> Result<Matcher> {
        self.compile_grammar(TopLevelGrammar::from_lark(lark))
    }
}

fn byte_fallback_engine() -> &'static GrammarEngine {
    static ENGINE: OnceLock<GrammarEngine> = OnceLock::new();
    ENGINE.get_or_init(|| GrammarEngine::single_byte().expect("single-byte llguidance engine init"))
}

/// Constrained-decoding guard powered by `llguidance::Matcher`.
///
/// Zero-overhead when `enabled == false` (no matcher allocated, no mask computed).
pub struct FastJsonGuard {
    pub enabled: bool,
    pub finished: bool,
    matcher: Option<Matcher>,
    cached_mask: Option<SimpleVob>,
}

impl Clone for FastJsonGuard {
    fn clone(&self) -> Self {
        Self {
            enabled: self.enabled,
            finished: self.finished,
            matcher: self.matcher.clone(),
            cached_mask: self.cached_mask.clone(),
        }
    }
}

impl std::fmt::Debug for FastJsonGuard {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FastJsonGuard")
            .field("enabled", &self.enabled)
            .field("finished", &self.finished)
            .finish()
    }
}

impl FastJsonGuard {
    /// Construct a disabled guard (`enabled == false`) or a strict RFC 8259
    /// `json_object` guard backed by the shared single-byte `llguidance` engine.
    /// Production requests with a tokenizer should use [`Self::from_matcher`].
    pub fn new(enabled: bool) -> Self {
        if !enabled {
            return Self {
                enabled: false,
                finished: false,
                matcher: None,
                cached_mask: None,
            };
        }
        let matcher = byte_fallback_engine()
            .compile_json_object()
            .expect("compile default RFC 8259 json_object grammar");
        Self::from_matcher(matcher)
    }

    /// Construct an active guard from a pre-compiled `llguidance::Matcher`.
    pub fn from_matcher(matcher: Matcher) -> Self {
        let finished = matcher.is_stopped();
        Self {
            enabled: true,
            finished,
            matcher: Some(matcher),
            cached_mask: None,
        }
    }

    fn ensure_mask(&mut self) -> Option<&SimpleVob> {
        if !self.enabled || self.finished {
            return None;
        }
        if self.cached_mask.is_none() {
            let m = self.matcher.as_mut()?;
            match m.compute_mask() {
                Ok(mask) => self.cached_mask = Some(mask),
                Err(e) => {
                    tracing::error!("llguidance compute_mask failed: {}", e);
                    self.finished = true;
                    return None;
                }
            }
        }
        self.cached_mask.as_ref()
    }

    /// True if `token_id` is allowed by the active grammar in the current state.
    pub fn allow_token(&mut self, token_id: u32) -> bool {
        if !self.enabled {
            return true;
        }
        if self.finished {
            return false;
        }
        match self.ensure_mask() {
            Some(mask) => mask.is_allowed(token_id),
            None => false,
        }
    }

    /// Fallback token ID when none of the GPU top-64 candidates satisfy the
    /// grammar (prevents mid-generation `NO_CANDIDATE` deadlocks without needing
    /// a full-vocab CUDA bitmask kernel). Where the grammar leaves one continuation,
    /// such as the next required key, this is its first token in the usual
    /// tokenization. Otherwise it is the allowed token with the lowest ID that is not
    /// whitespace, which would only put off the choice.
    pub fn fallback_allowed_token(&mut self) -> Option<u32> {
        self.ensure_mask()?;
        let matcher = self.matcher.as_mut()?;
        let forced = matcher.compute_ff_bytes();
        let env = matcher.tok_env().ok()?;
        let mask = self.cached_mask.as_ref()?;
        let next = env.tokenize_bytes(&forced).first().copied();
        next.filter(|&t| mask.is_allowed(t))
            .or_else(|| mask.iter().find(|&t| !env.tok_trie().token(t).trim_ascii().is_empty()))
            .or_else(|| mask.first_bit_set().map(|t| t as u32))
    }

    /// Advance the grammar state by one emitted `token_id`.
    pub fn advance_token(&mut self, token_id: u32) {
        if !self.enabled || self.finished {
            return;
        }
        self.cached_mask = None;
        if let Some(m) = self.matcher.as_mut() {
            if let Err(e) = m.consume_token(token_id) {
                tracing::debug!("llguidance consume_token({}) error: {}", token_id, e);
            }
            if m.is_stopped() {
                self.finished = true;
            }
        }
    }

    /// Check whether appending raw `bytes` keeps a valid prefix (byte-mode helper for unit tests).
    #[cfg(test)]
    pub fn allow_bytes(&self, bytes: &[u8]) -> bool {
        if !self.enabled {
            return true;
        }
        let Some(ref orig) = self.matcher else {
            return true;
        };
        let mut m = orig.clone();
        for &b in bytes {
            if m.is_stopped() {
                if !b.is_ascii_whitespace() {
                    return false;
                }
                continue;
            }
            if m.consume_token(b as u32).is_err() {
                return false;
            }
        }
        true
    }

    /// Advance the grammar state by raw `bytes` (byte-mode helper for unit tests).
    #[cfg(test)]
    pub fn advance(&mut self, bytes: &[u8]) {
        if !self.enabled || self.finished {
            return;
        }
        self.cached_mask = None;
        if let Some(m) = self.matcher.as_mut() {
            for &b in bytes {
                if m.is_stopped() {
                    self.finished = true;
                    return;
                }
                let _ = m.consume_token(b as u32);
            }
            if m.is_stopped() {
                self.finished = true;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn accepts_all(engine: &GrammarEngine, mut m: Matcher, text: &[u8]) -> bool {
        for &b in text {
            if m.is_stopped() {
                return false;
            }
            if m.consume_token(b as u32).is_err() {
                return false;
            }
        }
        let _ = engine;
        m.is_accepting().unwrap_or(false)
    }

    #[test]
    fn json_object_rejects_structural_and_escape_bugs() {
        let g = FastJsonGuard::new(true);
        assert!(g.allow_bytes(br#"{"a": 1, "b": -0.3e+4, "c": true, "d": false, "e": null, "s": "1.982.000 NaN"}"#));
        assert!(g.allow_bytes(br#"{"nested": {"arr": [1, 2, 3]}}"#));
        for bad in [
            br#"{]"#.as_slice(),
            br#"[}"#.as_slice(),
            br#"{:}"#.as_slice(),
            br#"{"a" "b"}"#.as_slice(),
            br#"{"a": 1,}"#.as_slice(),
            br#"{"a": "\q"}"#.as_slice(),
            br#"{"a": "\u123Z"}"#.as_slice(),
            br#"{"a": 1.982.000}"#.as_slice(),
            br#"{"a": 1.}"#.as_slice(),
            br#"{"a": 01}"#.as_slice(),
            br#"{"a": NaN}"#.as_slice(),
            br#"{"a": True}"#.as_slice(),
            br#"[1, 2]"#.as_slice(), // json_object must start with `{`, not `[`
        ] {
            assert!(!g.allow_bytes(bad), "expected reject for {}", String::from_utf8_lossy(bad));
        }
        // Invalid UTF-8 inside string rejected by llguidance.
        assert!(!g.allow_bytes(b"{\"s\": \"\xFF\"}"));

        // Incremental split across token boundaries still rejects double dot.
        let mut inc = FastJsonGuard::new(true);
        inc.advance(br#"{"a": 1.982"#);
        assert!(!inc.allow_bytes(b".000"));
        assert!(inc.allow_bytes(br#", "b": 2}"#));
    }

    #[test]
    fn json_schema_enforces_required_types_enum_additional_properties() {
        let engine = byte_fallback_engine();
        let schema = json!({
            "type": "object",
            "required": ["name", "count", "mode"],
            "additionalProperties": false,
            "properties": {
                "name": { "type": "string" },
                "count": { "type": "integer" },
                "ok": { "type": "boolean" },
                "mode": { "type": "string", "enum": ["fast", "exact"] }
            }
        });
        let ok = br#"{"name":"glimmer","count":42,"ok":true,"mode":"fast"}"#;
        assert!(accepts_all(engine, engine.compile_json_schema(schema.clone()).unwrap(), ok));

        for bad in [
            br#"{"name":"glimmer","mode":"fast"}"#.as_slice(), // missing required `count`
            br#"{"name":"glimmer","count":"42","mode":"fast"}"#.as_slice(), // wrong type
            br#"{"name":"glimmer","count":42,"mode":"slow"}"#.as_slice(), // invalid enum
            br#"{"name":"glimmer","count":42,"mode":"fast","extra":1}"#.as_slice(), // additionalProperties: false
        ] {
            assert!(
                !accepts_all(engine, engine.compile_json_schema(schema.clone()).unwrap(), bad),
                "expected reject for {}",
                String::from_utf8_lossy(bad)
            );
        }

        // Invalid schema type fails loudly.
        assert!(engine.compile_json_schema(json!("not-an-object")).is_err());
    }

    #[test]
    fn whitespace_between_tokens_is_bounded() {
        let g = FastJsonGuard::new(true);
        let gap = |n: usize| [br#"{"a":"#.as_slice(), &b" ".repeat(n), b"1}"].concat();
        assert!(g.allow_bytes(&gap(0)) && g.allow_bytes(&gap(64)));
        assert!(!g.allow_bytes(&gap(65)));
        assert!(g.allow_bytes(b"{\n  \"a\": [\n    1,\r\n\t2\n  ]\n}"));
        assert!(g.allow_bytes(&[br#"{"a": ""#.as_slice(), &b" ".repeat(500), br#""}"#].concat()), "strings are not affected");
    }

    /// Written by the fallback alone, the output is still JSON of the schema with the required keys.
    #[test]
    fn fallback_follows_the_schema() {
        let schema = json!({
            "type": "object",
            "required": ["engine", "passed"],
            "additionalProperties": false,
            "properties": { "engine": { "enum": ["glimmer"] }, "passed": { "const": true } }
        });
        let mut g = FastJsonGuard::from_matcher(byte_fallback_engine().compile_json_schema(schema).unwrap());
        let mut out = Vec::new();
        while !g.finished && out.len() < 100 {
            let t = g.fallback_allowed_token().unwrap();
            assert!(g.allow_token(t));
            g.advance_token(t);
            out.push(t as u8);
        }
        let v: Value = serde_json::from_slice(&out).unwrap();
        assert_eq!(v, json!({"engine": "glimmer", "passed": true}));
    }
}
