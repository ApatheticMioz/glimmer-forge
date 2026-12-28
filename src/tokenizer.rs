use crate::gguf::GgufFile;
use anyhow::{anyhow, Result};
use fancy_regex::Regex;
use rustc_hash::FxHashMap;
use std::sync::Mutex;

/// GPT-2 byte-to-unicode table used by GGUF gpt2/o200k tokenizers.
fn build_byte_tables() -> ([char; 256], FxHashMap<char, u8>) {
    let mut bs: Vec<u8> = Vec::with_capacity(256);
    bs.extend(b'!'..=b'~');
    bs.extend(0xA1u8..=0xACu8);
    bs.extend(0xAEu8..=0xFFu8);
    let mut cs: Vec<u32> = bs.iter().map(|&b| b as u32).collect();
    let mut n = 0u32;
    for b in 0u8..=255u8 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut b2c = ['\0'; 256];
    let mut c2b = FxHashMap::default();
    for (b, c) in bs.into_iter().zip(cs) {
        let ch = char::from_u32(c).unwrap();
        b2c[b as usize] = ch;
        c2b.insert(ch, b);
    }
    (b2c, c2b)
}

pub struct Tokenizer {
    pub id_to_bytes: Vec<Vec<u8>>,
    pub id_to_str: Vec<String>,
    pub piece_to_id: FxHashMap<String, u32>,
    pub merges: FxHashMap<(String, String), u32>,
    pub special_tokens: Vec<(String, u32)>,
    pub is_special: Vec<bool>,
    pub bos_id: u32,
    pub ignore_merges: bool,
    b2c: [char; 256],
    pre_re: Regex,
    /// Prefix-message token cache: maps (prev_hash, chunk_bytes_hash, chunk_len) -> (new_hash, tokens)
    /// Eliminates O(N_ctx) re-tokenization on 450K-token multi-turn agent sessions!
    prefix_cache: Mutex<FxHashMap<(u64, u64, usize), Vec<u32>>>,
}

impl Tokenizer {
    pub fn from_gguf(g: &GgufFile) -> Result<Self> {
        let tokens = g
            .metadata
            .get("tokenizer.ggml.tokens")
            .and_then(|v| v.as_str_arr())
            .ok_or_else(|| anyhow!("missing tokenizer.ggml.tokens"))?;
        let token_types = g
            .metadata
            .get("tokenizer.ggml.token_type")
            .and_then(|v| v.as_i32_arr());
        let merges_arr = g
            .metadata
            .get("tokenizer.ggml.merges")
            .and_then(|v| v.as_str_arr())
            .ok_or_else(|| anyhow!("missing tokenizer.ggml.merges"))?;

        let (b2c, c2b) = build_byte_tables();
        let n_vocab = tokens.len();
        let mut piece_to_id = FxHashMap::default();
        piece_to_id.reserve(n_vocab);
        let mut id_to_bytes = Vec::with_capacity(n_vocab);
        let mut special_tokens = Vec::new();
        let mut is_special = vec![false; n_vocab];

        for (i, tok) in tokens.iter().enumerate() {
            let id = i as u32;
            piece_to_id.insert(tok.clone(), id);
            let ttype = token_types.and_then(|a| a.get(i).copied()).unwrap_or(1);
            // GGUF token_type: 3 = CONTROL, 4 = USER_DEFINED
            if ttype == 3 || ttype == 4 {
                is_special[i] = true;
                if !tok.is_empty() {
                    special_tokens.push((tok.clone(), id));
                }
                id_to_bytes.push(tok.as_bytes().to_vec());
            } else {
                let mut bytes = Vec::with_capacity(tok.len());
                for ch in tok.chars() {
                    if let Some(&b) = c2b.get(&ch) {
                        bytes.push(b);
                    } else {
                        let mut tmp = [0u8; 4];
                        bytes.extend_from_slice(ch.encode_utf8(&mut tmp).as_bytes());
                    }
                }
                id_to_bytes.push(bytes);
            }
        }
        // Longest special token first for greedy match
        special_tokens.sort_by_key(|t| std::cmp::Reverse(t.0.len()));

        let mut merges = FxHashMap::default();
        merges.reserve(merges_arr.len());
        for (rank, m) in merges_arr.iter().enumerate() {
            if let Some((a, b)) = m.split_once(' ') {
                merges.insert((a.to_string(), b.to_string()), rank as u32);
            }
        }

        let bos_id = g
            .metadata
            .get("tokenizer.ggml.bos_token_id")
            .and_then(|v| v.as_u32())
            .unwrap_or(200000);
        let pre = g
            .metadata
            .get("tokenizer.ggml.pre")
            .and_then(|v| v.as_str())
            .unwrap_or("inkling2");
        let ignore_merges = pre == "inkling2" || pre == "gpt-4o";

        // Exact o200k_base / LLAMA_VOCAB_PRE_TYPE_GPT4O regex
        let pattern = concat!(
            r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|",
            r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|",
            r"\p{N}{1,3}|",
            r" ?[^\s\p{L}\p{N}]+[\r\n/]*|",
            r"\s*[\r\n]+|",
            r"\s+(?!\S)|",
            r"\s+"
        );
        let pre_re = Regex::new(pattern)?;

        let id_to_str: Vec<String> = id_to_bytes
            .iter()
            .map(|b| String::from_utf8_lossy(b).into_owned())
            .collect();

        Ok(Self {
            id_to_bytes,
            id_to_str,
            piece_to_id,
            merges,
            special_tokens,
            is_special,
            bos_id,
            ignore_merges,
            b2c,
            pre_re,
            prefix_cache: Mutex::new(FxHashMap::default()),
        })
    }

    fn bpe_encode_piece(&self, piece: &str, out: &mut Vec<u32>) {
        // Convert UTF-8 bytes to GPT-2 unicode chars
        let mut encoded = String::with_capacity(piece.len() * 2);
        for &b in piece.as_bytes() {
            encoded.push(self.b2c[b as usize]);
        }
        if self.ignore_merges {
            if let Some(&id) = self.piece_to_id.get(&encoded) {
                out.push(id);
                return;
            }
        }
        let mut word: Vec<String> = encoded.chars().map(|c| c.to_string()).collect();
        if word.len() <= 1 {
            if let Some(w) = word.first() {
                if let Some(&id) = self.piece_to_id.get(w) {
                    out.push(id);
                }
            }
            return;
        }
        while word.len() >= 2 {
            let mut best_rank = u32::MAX;
            let mut best_idx = usize::MAX;
            for i in 0..word.len() - 1 {
                if let Some(&rank) = self.merges.get(&(word[i].clone(), word[i + 1].clone())) {
                    if rank < best_rank {
                        best_rank = rank;
                        best_idx = i;
                    }
                }
            }
            if best_idx == usize::MAX {
                break;
            }
            let merged = format!("{}{}", word[best_idx], word[best_idx + 1]);
            word[best_idx] = merged;
            word.remove(best_idx + 1);
        }
        for sym in word {
            if let Some(&id) = self.piece_to_id.get(&sym) {
                out.push(id);
            }
        }
    }

    pub fn encode_plain(&self, text: &str, out: &mut Vec<u32>) {
        let mut pos = 0;
        let bytes = text.as_bytes();
        while pos < bytes.len() {
            match self.pre_re.find_from_pos(text, pos) {
                Ok(Some(m)) => {
                    if m.start() > pos {
                        self.bpe_encode_piece(&text[pos..m.start()], out);
                    }
                    self.bpe_encode_piece(m.as_str(), out);
                    pos = m.end();
                }
                _ => {
                    self.bpe_encode_piece(&text[pos..], out);
                    break;
                }
            }
        }
    }

    /// Encode text with special token parsing (`<|start|>`, `<|message|>`, `<|eot|>`, etc.).
    pub fn encode(&self, text: &str, add_bos: bool) -> Vec<u32> {
        let mut out = Vec::with_capacity(text.len() / 3 + 4);
        if add_bos {
            out.push(self.bos_id);
        }
        self.encode_into(text, &mut out);
        out
    }

    pub fn encode_into(&self, text: &str, out: &mut Vec<u32>) {
        // Fast path: scan for `<|` which begins every Muse Glimmer special token
        let mut cursor = 0usize;
        let len = text.len();
        while cursor < len {
            if let Some(rel) = text[cursor..].find("<|") {
                let sp_start = cursor + rel;
                if sp_start > cursor {
                    self.encode_plain(&text[cursor..sp_start], out);
                }
                let rem = &text[sp_start..];
                let mut matched = false;
                for (tok_str, tok_id) in &self.special_tokens {
                    if rem.starts_with(tok_str.as_str()) {
                        out.push(*tok_id);
                        cursor = sp_start + tok_str.len();
                        matched = true;
                        break;
                    }
                }
                if !matched {
                    // Not a known special token; encode `<|` normally
                    self.encode_plain(&text[sp_start..sp_start + 2], out);
                    cursor = sp_start + 2;
                }
            } else {
                self.encode_plain(&text[cursor..], out);
                break;
            }
        }
    }

    /// Incremental message-chunk tokenizer: each message chunk starts/ends on special token
    /// boundaries (`<|start|>...<|eot|>`), so chunks tokenize independently and cache by hash!
    /// On a 900-message / 450K-token OpenCode turn, only the 1 new message is tokenized (<0.5 ms)!
    pub fn encode_chunks_cached(&self, chunks: &[String], add_bos: bool) -> Vec<u32> {
        let mut out = Vec::new();
        if add_bos {
            out.push(self.bos_id);
        }
        let mut chain_hash: u64 = 0xcbf29ce484222325;
        for chunk in chunks {
            let h = fnv1a64(chunk.as_bytes());
            let key = (chain_hash, h, chunk.len());
            let cached = {
                let guard = self.prefix_cache.lock().unwrap();
                guard.get(&key).cloned()
            };
            if let Some(toks) = cached {
                out.extend_from_slice(&toks);
            } else {
                let mut toks = Vec::with_capacity(chunk.len() / 3 + 8);
                self.encode_into(chunk, &mut toks);
                out.extend_from_slice(&toks);
                let mut guard = self.prefix_cache.lock().unwrap();
                if guard.len() > 32768 {
                    guard.clear();
                }
                guard.insert(key, toks);
            }
            chain_hash = chain_hash.wrapping_mul(0x100000001b3) ^ h;
        }
        out
    }

    pub fn decode_token_bytes(&self, id: u32) -> &[u8] {
        self.id_to_bytes
            .get(id as usize)
            .map(|v| v.as_slice())
            .unwrap_or(&[])
    }

    #[inline]
    pub fn decode_one(&self, id: u32) -> &str {
        self.id_to_str
            .get(id as usize)
            .map(|s| s.as_str())
            .unwrap_or("")
    }

    pub fn decode(&self, ids: &[u32], skip_special: bool) -> String {
        let mut bytes = Vec::with_capacity(ids.len() * 4);
        for &id in ids {
            let idx = id as usize;
            if idx < self.id_to_bytes.len() {
                if skip_special && self.is_special[idx] {
                    continue;
                }
                bytes.extend_from_slice(&self.id_to_bytes[idx]);
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    pub fn piece_id(&self, s: &str) -> Option<u32> {
        self.piece_to_id.get(s).copied()
    }

    #[cfg(test)]
    pub(crate) fn from_test_pieces(pieces: &[(&str, bool)]) -> Self {
        let (b2c, c2b) = build_byte_tables();
        let mut id_to_bytes = Vec::with_capacity(pieces.len());
        let mut id_to_str = Vec::with_capacity(pieces.len());
        let mut piece_to_id = FxHashMap::default();
        let mut is_special = Vec::with_capacity(pieces.len());
        for (i, &(p, spec)) in pieces.iter().enumerate() {
            let raw_bytes: Vec<u8> = if spec {
                p.as_bytes().to_vec()
            } else {
                let mut b = Vec::new();
                for ch in p.chars() {
                    if let Some(&byte) = c2b.get(&ch) {
                        b.push(byte);
                    } else {
                        let mut tmp = [0u8; 4];
                        b.extend_from_slice(ch.encode_utf8(&mut tmp).as_bytes());
                    }
                }
                b
            };
            id_to_str.push(String::from_utf8_lossy(&raw_bytes).into_owned());
            id_to_bytes.push(raw_bytes);
            piece_to_id.insert(p.to_string(), i as u32);
            is_special.push(spec);
        }
        Self {
            id_to_bytes,
            id_to_str,
            piece_to_id,
            merges: FxHashMap::default(),
            special_tokens: Vec::new(),
            is_special,
            bos_id: 0,
            ignore_merges: false,
            b2c,
            pre_re: Regex::new(r".+").unwrap(),
            prefix_cache: Mutex::new(FxHashMap::default()),
        }
    }
}

#[inline]
pub fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn partial_utf8_bpe_bytes_and_lossy_token() {
        // Rocket emoji 🚀 = UTF-8 bytes [0xF0, 0x9F, 0x9A, 0x80]
        // In GPT-2 byte-to-unicode, 0x9F -> U+0178 (Ÿ)? No, build dynamically from b2c!
        let (b2c, _) = build_byte_tables();
        let half1: String = [0xF0u8, 0x9Fu8].iter().map(|&b| b2c[b as usize]).collect();
        let half2: String = [0x9Au8, 0x80u8].iter().map(|&b| b2c[b as usize]).collect();
        let hello: String = b" hello".iter().map(|&b| b2c[b as usize]).collect();
        let tok = Tokenizer::from_test_pieces(&[
            (&hello, false),
            (&half1, false),
            (&half2, false),
            ("<|eom|>", true),
        ]);
        assert_eq!(tok.decode_token_bytes(0), b" hello");
        assert_eq!(tok.decode_one(0), " hello");
        assert_eq!(tok.decode_token_bytes(1), &[0xF0, 0x9F]);
        assert_eq!(tok.decode_token_bytes(2), &[0x9A, 0x80]);
        assert!(tok.decode_one(1).contains('\u{FFFD}'));
        assert!(tok.decode_one(2).contains('\u{FFFD}'));
        assert_eq!(tok.decode(&[0, 1, 2], false), " hello🚀");
        assert_eq!(tok.decode_token_bytes(3), b"<|eom|>");
    }
}
