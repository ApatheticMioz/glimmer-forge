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

/// Bound on a run of JSON whitespace (space, LF, CR, TAB) between tokens:
/// prevents unbounded blank-line runaways in generated output while leaving
/// whitespace inside string contents untouched.
const JSON_WHITESPACE: &str = r"[\x20\x0A\x0D\x09]{1,64}";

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

    /// Current allowed-token mask, if a mask can be computed.
    pub fn mask(&mut self) -> Option<&SimpleVob> {
        self.ensure_mask()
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
    /// a full-vocab CUDA bitmask kernel).
    #[cfg(test)]
    pub fn fallback_allowed_token(&mut self) -> Option<u32> {
        let mask = self.ensure_mask()?;
        mask.first_bit_set().map(|idx| idx as u32)
    }

    /// Advance by `token_id` only if the grammar allows it in the current state.
    ///
    /// Checks [`Self::allow_token`] first so a forbidden token is never passed
    /// to `llguidance`'s `consume_token`, which would latch a sticky error state.
    /// Returns `true` when disabled (any token passes) or when the token was
    /// consumed, `false` when finished, forbidden, or `consume_token` fails.
    pub fn try_advance_token(&mut self, token_id: u32) -> bool {
        if !self.enabled {
            return true;
        }
        if self.finished {
            return false;
        }
        if !self.allow_token(token_id) {
            return false;
        }
        self.advance_token(token_id)
    }

    /// Roll back the last `num_tokens` consumed tokens.
    ///
    /// Returns `true` when disabled or when `num_tokens == 0` (no-op), or when
    /// `llguidance` accepts the rollback; `false` when the matcher is absent or
    /// the rollback fails. `finished` is refreshed from `is_stopped()`.
    pub fn rollback(&mut self, num_tokens: usize) -> bool {
        if !self.enabled || num_tokens == 0 {
            return true;
        }
        let Some(m) = self.matcher.as_mut() else {
            return false;
        };
        self.cached_mask = None;
        let result = m.rollback(num_tokens);
        self.finished = m.is_stopped();
        result.is_ok()
    }

    /// Advance the grammar state by one emitted `token_id`.
    ///
    /// Returns `true` when disabled or when `llguidance` consumes the token,
    /// `false` when finished, when there is no matcher, or when
    /// `consume_token` fails. A failed consume refreshes `finished` from
    /// `m.is_stopped()` and is never reported as success.
    pub fn advance_token(&mut self, token_id: u32) -> bool {
        if !self.enabled {
            return true;
        }
        if self.finished {
            return false;
        }
        self.cached_mask = None;
        let Some(m) = self.matcher.as_mut() else {
            return false;
        };
        match m.consume_token(token_id) {
            Ok(()) => {
                self.finished = m.is_stopped();
                true
            }
            Err(e) => {
                tracing::debug!("llguidance consume_token({}) error: {}", token_id, e);
                self.finished = m.is_stopped();
                false
            }
        }
    }

}

#[cfg(test)]
mod tests {
    use super::*;

    /// Build a guard over a fresh single-byte engine (token IDs are ASCII bytes).
    fn json_object_guard(engine: &GrammarEngine) -> FastJsonGuard {
        FastJsonGuard::from_matcher(engine.compile_json_object().unwrap())
    }

    fn schema_guard(engine: &GrammarEngine, schema: &Value) -> FastJsonGuard {
        FastJsonGuard::from_matcher(engine.compile_json_schema(schema.clone()).unwrap())
    }

    /// Feed `bytes` through the safe `try_advance_token` API; `false` on the
    /// first byte the grammar forbids (later bytes are not fed).
    fn feed(g: &mut FastJsonGuard, bytes: &[u8]) -> bool {
        bytes.iter().all(|&b| g.try_advance_token(b as u32))
    }

    fn strict_schema() -> Value {
        json!({
            "type": "object",
            "required": ["name", "count", "mode"],
            "additionalProperties": false,
            "properties": {
                "name": { "type": "string" },
                "count": { "type": "integer" },
                "ok": { "type": "boolean" },
                "mode": { "type": "string", "enum": ["fast", "exact"] }
            }
        })
    }

    #[test]
    fn disabled_guard_passes_everything_and_has_no_mask() {
        let mut g = FastJsonGuard::new(false);
        assert!(!g.enabled);
        assert!(!g.finished);
        assert!(g.allow_token(b'[' as u32));
        assert!(g.allow_token(9999));
        assert!(g.mask().is_none());
        assert_eq!(g.fallback_allowed_token(), None);
        assert!(g.try_advance_token(b'[' as u32));
        assert!(g.rollback(0));
        assert!(g.rollback(3));
        g.advance_token(b'[' as u32);
        assert!(!g.finished);
        assert!(g.allow_token(b'x' as u32));
    }

    #[test]
    fn mask_and_allow_token_reflect_json_object_start() {
        let engine = GrammarEngine::single_byte().unwrap();
        let mut g = json_object_guard(&engine);
        assert!(!g.finished);
        assert!(g.mask().is_some());
        assert!(g.allow_token(b'{' as u32));
        assert!(!g.allow_token(b'[' as u32));
        assert!(!g.allow_token(b'x' as u32));
        assert_eq!(g.fallback_allowed_token(), Some(b'{' as u32));
        assert!(feed(&mut g, b"{"));
        assert!(g.mask().is_some());
        let fallback = g.fallback_allowed_token().expect("fallback inside object");
        assert!(g.allow_token(fallback), "fallback token must itself be allowed");
    }

    #[test]
    fn try_advance_token_accepts_valid_json_object_documents() {
        let engine = GrammarEngine::single_byte().unwrap();
        for doc in [
            br#"{"a": 1, "b": -0.3e+4, "c": true, "d": false, "e": null, "s": "1.982.000 NaN"}"#.as_slice(),
            br#"{"nested": {"arr": [1, 2, 3]}}"#.as_slice(),
            br#"{"a":1}"#.as_slice(),
        ] {
            let mut g = json_object_guard(&engine);
            assert!(feed(&mut g, doc), "expected accept for {}", String::from_utf8_lossy(doc));
            assert!(g.finished, "complete document must finish the grammar");
            assert!(g.mask().is_none());
            assert_eq!(g.fallback_allowed_token(), None);
            assert!(!g.allow_token(b' ' as u32));
            assert!(!g.try_advance_token(b' ' as u32));
        }
    }

    #[test]
    fn whitespace_between_tokens_is_bounded() {
        let engine = GrammarEngine::single_byte().unwrap();
        // Zero spaces between tokens.
        let mut g = json_object_guard(&engine);
        assert!(feed(&mut g, br#"{"a":1}"#));
        assert!(g.finished);
        // 64 spaces between tokens: the maximum run allowed.
        let mut doc = br#"{"#.to_vec();
        doc.extend_from_slice(&[b' '; 64]);
        doc.extend_from_slice(br#""a":1}"#);
        let mut g = json_object_guard(&engine);
        assert!(feed(&mut g, &doc), "64 spaces between tokens must pass");
        assert!(g.finished);
        // 65 spaces between tokens: one past the bound, rejected.
        let mut doc = br#"{"#.to_vec();
        doc.extend_from_slice(&[b' '; 65]);
        doc.extend_from_slice(br#""a":1}"#);
        let mut g = json_object_guard(&engine);
        assert!(!feed(&mut g, &doc), "65 spaces between tokens must fail");
        // Ordinary multi-line indentation (LF, CRLF, TAB) still passes.
        let mut g = json_object_guard(&engine);
        assert!(feed(&mut g, b"{\n  \"a\":\n\t1,\r\n  \"b\": 2\n}"));
        assert!(g.finished);
        // Whitespace inside a string value is untouched by the bound.
        // (The opening quote needs `r#"{"s":""#`: in `r#"{"s":"#` the
        // trailing quote would be the raw-string delimiter, not content.)
        let mut doc = br#"{"s":""#.to_vec();
        doc.extend_from_slice(&[b' '; 500]);
        doc.extend_from_slice(br#""}"#);
        let mut g = json_object_guard(&engine);
        assert!(feed(&mut g, &doc), "500 spaces inside a string value must pass");
        assert!(g.finished);
    }

    #[test]
    fn try_advance_token_rejects_bad_json_without_poisoning_state() {
        let engine = GrammarEngine::single_byte().unwrap();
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
            br#"[1, 2]"#.as_slice(),
            b"{\"s\": \"\xFF\"}",
        ] {
            let mut g = json_object_guard(&engine);
            assert!(!feed(&mut g, bad), "expected reject for {}", String::from_utf8_lossy(bad));
        }
        // A forbidden token must not be consumed: the guard stays usable.
        let mut g = json_object_guard(&engine);
        assert!(!g.try_advance_token(b'[' as u32));
        assert!(g.allow_token(b'{' as u32));
        assert!(g.try_advance_token(b'{' as u32));
    }

    #[test]
    fn advance_token_feeds_allowed_bytes_incrementally() {
        let engine = GrammarEngine::single_byte().unwrap();
        let mut g = json_object_guard(&engine);
        for &b in br#"{"a": 1.982"# {
            g.advance_token(b as u32);
        }
        assert!(!g.finished);
        assert!(!g.allow_token(b'.' as u32));
        assert!(!g.try_advance_token(b'.' as u32));
        for &b in br#", "b": 2}"# {
            g.advance_token(b as u32);
        }
        assert!(g.finished);
    }

    #[test]
    fn rollback_rewinds_consumed_tokens() {
        let engine = GrammarEngine::single_byte().unwrap();
        let mut g = json_object_guard(&engine);
        assert!(feed(&mut g, br#"{"a":1}"#));
        assert!(g.finished);
        // Zero-token rollback is a no-op.
        assert!(g.rollback(0));
        assert!(g.finished);
        // Rolling back the closing brace reopens the document.
        assert!(g.rollback(1));
        assert!(!g.finished);
        assert!(g.allow_token(b'}' as u32));
        assert!(g.try_advance_token(b'}' as u32));
        assert!(g.finished);
        // Mid-document rollback: undoing `8` permits `9` but not a second dot.
        let mut g = json_object_guard(&engine);
        assert!(feed(&mut g, br#"{"a":1.98"#));
        assert!(g.rollback(1));
        assert!(g.allow_token(b'9' as u32));
        assert!(!g.allow_token(b'.' as u32));
        // Rolling back more tokens than consumed fails.
        let mut fresh = json_object_guard(&engine);
        assert!(!fresh.rollback(1));
        assert!(!fresh.rollback(999));
        assert!(fresh.rollback(0));
    }

    #[test]
    fn mask_reference_and_rollback_across_closing_brace_refresh_cached_mask() {
        let engine = GrammarEngine::single_byte().unwrap();
        let mut g = json_object_guard(&engine);
        // Hold the `&SimpleVob` only inside this scope: `mask()` borrows
        // `self` mutably, so it must be dropped before any mutable call
        // (`feed`/`rollback`) on `g` — holding it across would be E0502.
        {
            let mask = g.mask().expect("mask at document start");
            assert!(mask.is_allowed(b'{' as u32));
            assert!(!mask.is_allowed(b'[' as u32));
            assert!(!mask.is_allowed(b'x' as u32));
        }
        assert_eq!(g.fallback_allowed_token(), Some(b'{' as u32));
        assert!(feed(&mut g, br#"{"a": 1}"#));
        assert!(g.finished);
        assert!(g.mask().is_none());
        // Rolling back across the JSON-completing `}` reopens the document
        // and clears the cached mask, so `mask()` recomputes from the
        // rewound matcher state.
        assert!(g.rollback(1));
        assert!(!g.finished);
        {
            let mask = g.mask().expect("mask after rollback across `}`");
            assert!(mask.is_allowed(b'}' as u32));
            assert!(!mask.is_allowed(b'[' as u32));
        }
        // `first_bit_set` is the lowest allowed bit, not `}`: JSON
        // whitespace (tab 9, etc.) is also allowed before `}`, so only
        // require the fallback itself to be allowed after the rollback.
        let fallback = g.fallback_allowed_token().expect("fallback after rollback");
        assert!(g.allow_token(fallback), "fallback token must itself be allowed");
        assert!(g.try_advance_token(b'}' as u32));
        assert!(g.finished);
    }

    #[test]
    fn json_schema_strictly_enforces_required_types_enum_and_additional_properties() {
        let engine = GrammarEngine::single_byte().unwrap();
        let schema = strict_schema();
        let mut ok = schema_guard(&engine, &schema);
        assert!(
            feed(&mut ok, br#"{"name":"glimmer","count":42,"ok":true,"mode":"fast"}"#),
            "valid document must feed cleanly"
        );
        assert!(ok.finished);
        // Every bad document is rejected somewhere by the mask.
        for bad in [
            br#"{"name":"glimmer","mode":"fast"}"#.as_slice(), // missing required `count`
            br#"{"name":"glimmer","count":"42","mode":"fast"}"#.as_slice(), // wrong type
            br#"{"name":"glimmer","count":42,"mode":"slow"}"#.as_slice(), // invalid enum
            br#"{"name":"glimmer","count":42,"mode":"fast","extra":1}"#.as_slice(), // additionalProperties: false
        ] {
            let mut g = schema_guard(&engine, &schema);
            assert!(!feed(&mut g, bad), "expected reject for {}", String::from_utf8_lossy(bad));
        }
    }

    #[test]
    fn json_schema_mask_forbids_wrong_type_enum_and_extra_property_at_the_right_byte() {
        let engine = GrammarEngine::single_byte().unwrap();
        let schema = strict_schema();
        // `count` must be an integer: a quote is forbidden, a digit is allowed.
        let mut g = schema_guard(&engine, &schema);
        assert!(feed(&mut g, br#"{"name":"glimmer","count":"#));
        assert!(!g.allow_token(b'"' as u32));
        assert!(g.allow_token(b'4' as u32));
        // `mode` is an enum: only the first bytes of `fast` / `exact` are allowed.
        let mut g = schema_guard(&engine, &schema);
        assert!(feed(&mut g, br#"{"name":"glimmer","count":42,"mode":""#));
        assert!(g.allow_token(b'f' as u32));
        assert!(g.allow_token(b'e' as u32));
        assert!(!g.allow_token(b's' as u32));
        assert!(!g.allow_token(b'o' as u32));
        // After a complete set of properties, a new key is forbidden (the
        // document may only close).
        let mut g = schema_guard(&engine, &schema);
        assert!(feed(&mut g, br#"{"name":"glimmer","count":42,"mode":"fast""#));
        assert!(!g.allow_token(b',' as u32));
        assert!(!g.allow_token(b'"' as u32));
        assert!(g.allow_token(b'}' as u32));
        // `llguidance` emits object properties in schema-declaration
        // order (`name`, `count`, `ok`, `mode`): after `name`, the next
        // key must be `count`. An out-of-order key (`mode`) is rejected
        // at its first byte, which is what rejects a document missing
        // the required `count`. (Verified mask after `{"name":"glimmer"`
        // is only whitespace, `,`, and `}`; `required` itself is not
        // enforced at closing, so no `!allow_token('}')` assertion.)
        let mut g = schema_guard(&engine, &schema);
        assert!(feed(&mut g, br#"{"name":"glimmer","#));
        assert!(g.allow_token(b'"' as u32));
        assert!(feed(&mut g, b"\""));
        assert!(g.allow_token(b'c' as u32));
        assert!(!g.allow_token(b'm' as u32));
        assert!(!g.allow_token(b'o' as u32));
        // Invalid schema type fails loudly.
        assert!(engine.compile_json_schema(json!("not-an-object")).is_err());
    }

    #[test]
    fn real_vocab_from_tokenizer_enforces_schema_and_special_tokens() {
        const PIECES: &[(&str, bool)] = &[
            ("{", false), ("}", false), ("\"", false), (":", false), (",", false),
            ("[", false), ("]", false), ("-", false), (".", false), ("Ġ", false),
            ("0", false), ("1", false), ("2", false), ("3", false), ("4", false),
            ("5", false), ("6", false), ("7", false), ("8", false), ("9", false),
            ("a", false), ("b", false), ("c", false), ("d", false), ("e", false),
            ("f", false), ("g", false), ("h", false), ("i", false), ("j", false),
            ("k", false), ("l", false), ("m", false), ("n", false), ("o", false),
            ("p", false), ("q", false), ("r", false), ("s", false), ("t", false),
            ("u", false), ("v", false), ("w", false), ("x", false), ("y", false),
            ("z", false),
            ("< |eot|>", true), ("< |end_of_text|>", true), ("< |start|>", true),
        ];
        let tok = Arc::new(Tokenizer::from_test_pieces(PIECES));
        let engine = GrammarEngine::from_tokenizer(&tok).expect("real-vocab engine");
        let id = |b: u8| {
            // Byte 0x20 is stored as its byte-to-unicode form, not " ".
            let key = if b == b' ' { "Ġ".to_string() } else { (b as char).to_string() };
            tok.piece_id(&key)
                .unwrap_or_else(|| panic!("missing piece for byte {b}"))
        };
        let eot = tok.piece_id("< |eot|>").unwrap();
        assert_ne!(eot, id(b'{'));
        assert!(tok.is_special[eot as usize]);
        assert!(!tok.is_special[id(b'{') as usize]);
        let end_of_text = tok.piece_id("< |end_of_text|>").unwrap();
        let schema = json!({
            "type": "object",
            "required": ["name", "count"],
            "additionalProperties": false,
            "properties": {
                "name": { "type": "string", "enum": ["fast", "exact"] },
                "count": { "type": "integer" }
            }
        });
        let mut g = FastJsonGuard::from_matcher(engine.compile_json_schema(schema).unwrap());
        assert!(g.allow_token(id(b'{')));
        assert!(!g.allow_token(id(b'[')));
        assert!(!g.allow_token(eot), "special EOS is not a JSON byte token");
        assert!(!g.allow_token(end_of_text));
        assert!(!g.try_advance_token(eot));
        assert!(!g.finished);
        assert!(g.allow_token(id(b'{')));
        assert!(g.try_advance_token(id(b'{')));
        assert!(b"\"name\":\"fast\",\"count\":".iter().all(|&b| g.try_advance_token(id(b))));
        assert!(!g.allow_token(id(b'"')));
        assert!(g.allow_token(id(b'4')));
        assert!(!g.allow_token(eot));
        assert!(!g.try_advance_token(eot));
        assert!(g.try_advance_token(id(b'4')));
        assert!(b"2}".iter().all(|&b| g.try_advance_token(id(b))));
        assert!(g.finished);
        assert!(!g.advance_token(id(b' ')));
        let mut g = FastJsonGuard::from_matcher(engine.compile_json_schema(json!({
            "type": "object",
            "required": ["name", "count"],
            "additionalProperties": false,
            "properties": {
                "name": { "type": "string", "enum": ["fast", "exact"] },
                "count": { "type": "integer" }
            }
        })).unwrap());
        assert!(b"{\"name\":\"fast\",\"count\":42}".iter().all(|&b| g.advance_token(id(b))));
        assert!(g.finished);
        let mut g = json_object_guard(&engine);
        assert!(b"{\"a\":1}".iter().all(|&b| g.try_advance_token(id(b))));
        assert!(g.finished);
        assert!(engine.compile_json_schema(json!("not-an-object")).is_err());
    }
}
