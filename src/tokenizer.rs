use crate::gguf::GgufFile;
use aho_corasick::{AhoCorasick, MatchKind};
use anyhow::{anyhow, bail, Result};
use fancy_regex::Regex;
use lru::LruCache;
use rustc_hash::FxHashMap;
use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::num::NonZeroUsize;
use std::sync::Mutex;

const PREFIX_CACHE_CAP: usize = 32_768;
const PREFIX_CACHE_MAX_CHUNK_BYTES: usize = 256 * 1024;
const NONE_IDX: usize = usize::MAX;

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

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct PrefixCacheKey {
    prev_h1: u64,
    prev_h2: u64,
    chunk: String,
}

pub struct Tokenizer {
    pub id_to_bytes: Vec<Vec<u8>>,
    pub id_to_str: Vec<String>,
    pub piece_to_id: FxHashMap<String, u32>,
    /// Rank-indexed BPE merge table: `(left_sym, right_sym) -> (rank, merged_sym)`.
    merges_id: FxHashMap<(u32, u32), (u32, u32)>,
    /// Dense symbol ID -> GGUF token ID (covers vocab pieces plus any intermediate merge-only symbols).
    sym_to_tok: Vec<Option<u32>>,
    /// Initial symbol IDs for each single raw UTF-8 byte (via GPT-2 byte-to-unicode mapping).
    byte_to_sym: [Option<u32>; 256],
    /// Leftmost-longest matcher covering ALL control / user-defined special tokens (not just `<|`).
    special_ac: Option<AhoCorasick>,
    special_ids: Vec<u32>,
    pub is_special: Vec<bool>,
    pub bos_id: u32,
    pub ignore_merges: bool,
    b2c: [char; 256],
    pre_re: Regex,
    /// Bounded true-LRU message-chunk token cache keyed by `(prev_hash128, exact_chunk)`.
    /// Eliminates O(N_ctx) re-tokenization on 450K-token multi-turn agent sessions without
    /// clear-cliffs or bare-hash collisions.
    prefix_cache: Mutex<LruCache<PrefixCacheKey, Vec<u32>>>,
}

impl Tokenizer {
    pub fn from_gguf(g: &GgufFile) -> Result<Self> {
        let tokens = g
            .metadata
            .get("tokenizer.ggml.tokens")
            .and_then(|v| v.as_str_arr())
            .ok_or_else(|| anyhow!("missing tokenizer.ggml.tokens"))?;
        let token_types = match g.metadata.get("tokenizer.ggml.token_type") {
            Some(v) => {
                let arr = v.as_i32_arr().ok_or_else(|| {
                    anyhow!("tokenizer.ggml.token_type must be an i32 array")
                })?;
                if arr.len() != tokens.len() {
                    bail!(
                        "tokenizer.ggml.token_type length {} does not match tokenizer.ggml.tokens length {}",
                        arr.len(),
                        tokens.len()
                    );
                }
                Some(arr)
            }
            None => None,
        };
        let merges_arr = g
            .metadata
            .get("tokenizer.ggml.merges")
            .and_then(|v| v.as_str_arr())
            .ok_or_else(|| anyhow!("missing tokenizer.ggml.merges"))?;

        let (b2c, c2b) = build_byte_tables();
        let n_vocab = tokens.len();
        let read_special_id = |key: &str| -> Result<Option<u32>> {
            let Some(value) = g.metadata.get(key) else {
                return Ok(None);
            };
            let id = value
                .as_u32()
                .ok_or_else(|| anyhow!("{} must be a non-negative 32-bit integer", key))?;
            if id as usize >= n_vocab {
                bail!(
                    "{} {} out of range for vocab size {}",
                    key,
                    id,
                    n_vocab
                );
            }
            Ok(Some(id))
        };
        let bos_id = read_special_id("tokenizer.ggml.bos_token_id")?
            .ok_or_else(|| anyhow!("missing tokenizer.ggml.bos_token_id"))?;
        read_special_id("tokenizer.ggml.eos_token_id")?;
        read_special_id("tokenizer.ggml.eot_token_id")?;
        read_special_id("tokenizer.ggml.padding_token_id")?;
        let mut piece_to_id = FxHashMap::default();
        piece_to_id.reserve(n_vocab);
        let mut id_to_bytes = Vec::with_capacity(n_vocab);
        let mut special_patterns: Vec<String> = Vec::new();
        let mut special_ids: Vec<u32> = Vec::new();
        let mut is_special = vec![false; n_vocab];

        let mut sym_to_id: FxHashMap<String, u32> = FxHashMap::default();
        sym_to_id.reserve(n_vocab);
        let mut sym_to_tok: Vec<Option<u32>> = Vec::with_capacity(n_vocab);

        for (i, tok) in tokens.iter().enumerate() {
            let id = i as u32;
            piece_to_id.insert(tok.clone(), id);
            sym_to_id.entry(tok.clone()).or_insert_with(|| {
                let sid = sym_to_tok.len() as u32;
                sym_to_tok.push(Some(id));
                sid
            });
            let ttype = token_types.map_or(1, |a| a[i]);
            // GGUF token_type: 3 = CONTROL, 4 = USER_DEFINED
            if ttype == 3 || ttype == 4 {
                is_special[i] = true;
                if !tok.is_empty() {
                    special_patterns.push(tok.clone());
                    special_ids.push(id);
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

        let special_ac = if special_patterns.is_empty() {
            None
        } else {
            Some(
                AhoCorasick::builder()
                    .match_kind(MatchKind::LeftmostLongest)
                    .build(&special_patterns)
                    .map_err(|e| anyhow!("failed to build special-token automaton: {}", e))?,
            )
        };

        let intern_sym = |s: &str, sym_to_id: &mut FxHashMap<String, u32>, sym_to_tok: &mut Vec<Option<u32>>| -> u32 {
            if let Some(&sid) = sym_to_id.get(s) {
                return sid;
            }
            let sid = sym_to_tok.len() as u32;
            sym_to_tok.push(None);
            sym_to_id.insert(s.to_string(), sid);
            sid
        };

        let mut merges_id = FxHashMap::default();
        merges_id.reserve(merges_arr.len());
        let mut merged_buf = String::new();
        for (rank, m) in merges_arr.iter().enumerate() {
            if let Some((a, b)) = m.split_once(' ') {
                let sa = intern_sym(a, &mut sym_to_id, &mut sym_to_tok);
                let sb = intern_sym(b, &mut sym_to_id, &mut sym_to_tok);
                merged_buf.clear();
                merged_buf.push_str(a);
                merged_buf.push_str(b);
                let sm = intern_sym(&merged_buf, &mut sym_to_id, &mut sym_to_tok);
                merges_id.entry((sa, sb)).or_insert((rank as u32, sm));
            }
        }

        let mut byte_to_sym = [None; 256];
        let mut ch_buf = [0u8; 4];
        for b in 0..256 {
            let s = b2c[b].encode_utf8(&mut ch_buf);
            byte_to_sym[b] = sym_to_id.get(s).copied();
        }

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
            merges_id,
            sym_to_tok,
            byte_to_sym,
            special_ac,
            special_ids,
            is_special,
            bos_id,
            ignore_merges,
            b2c,
            pre_re,
            prefix_cache: Mutex::new(LruCache::new(NonZeroUsize::new(PREFIX_CACHE_CAP).unwrap())),
        })
    }

    /// Rank-indexed O(N log N) BPE merge using doubly-linked node arrays + min-heap.
    /// Zero per-pair `String` allocations; tie-breaking matches `(rank, left_idx)` order identically.
    fn bpe_encode_piece(&self, piece: &str, out: &mut Vec<u32>) {
        let bytes = piece.as_bytes();
        if bytes.is_empty() {
            return;
        }
        if self.ignore_merges {
            let mut encoded = String::with_capacity(bytes.len() * 2);
            for &b in bytes {
                encoded.push(self.b2c[b as usize]);
            }
            if let Some(&id) = self.piece_to_id.get(&encoded) {
                out.push(id);
                return;
            }
        }
        // Build initial sequence of byte symbols (skipping any byte absent from vocab, matching legacy behavior).
        let mut syms: Vec<u32> = Vec::with_capacity(bytes.len());
        for &b in bytes {
            if let Some(sid) = self.byte_to_sym[b as usize] {
                syms.push(sid);
            }
        }
        let n = syms.len();
        if n <= 1 {
            if let Some(&sid) = syms.first() {
                if let Some(Some(id)) = self.sym_to_tok.get(sid as usize) {
                    out.push(*id);
                }
            }
            return;
        }

        let mut prev: Vec<usize> = (0..n).map(|i| if i == 0 { NONE_IDX } else { i - 1 }).collect();
        let mut next: Vec<usize> = (0..n).map(|i| if i + 1 == n { NONE_IDX } else { i + 1 }).collect();
        let mut alive = vec![true; n];
        let mut ver = vec![0u32; n];
        let mut heap: BinaryHeap<Reverse<(u32, usize, u32, u32)>> = BinaryHeap::with_capacity(n);

        for i in 0..n - 1 {
            if let Some(&(rank, _)) = self.merges_id.get(&(syms[i], syms[i + 1])) {
                heap.push(Reverse((rank, i, 0, 0)));
            }
        }

        while let Some(Reverse((_rank, li, lv, rv))) = heap.pop() {
            if !alive[li] || ver[li] != lv {
                continue;
            }
            let ri = next[li];
            if ri == NONE_IDX || !alive[ri] || ver[ri] != rv {
                continue;
            }
            let Some(&(_, merged_sym)) = self.merges_id.get(&(syms[li], syms[ri])) else {
                continue;
            };
            syms[li] = merged_sym;
            ver[li] = ver[li].wrapping_add(1);
            alive[ri] = false;
            let rr = next[ri];
            next[li] = rr;
            if rr != NONE_IDX {
                prev[rr] = li;
            }
            let pl = prev[li];
            if pl != NONE_IDX && alive[pl] {
                if let Some(&(r, _)) = self.merges_id.get(&(syms[pl], syms[li])) {
                    heap.push(Reverse((r, pl, ver[pl], ver[li])));
                }
            }
            if rr != NONE_IDX && alive[rr] {
                if let Some(&(r, _)) = self.merges_id.get(&(syms[li], syms[rr])) {
                    heap.push(Reverse((r, li, ver[li], ver[rr])));
                }
            }
        }

        let mut cur = 0usize;
        while cur != NONE_IDX {
            if let Some(Some(id)) = self.sym_to_tok.get(syms[cur] as usize) {
                out.push(*id);
            }
            cur = next[cur];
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
                Ok(None) => {
                    self.bpe_encode_piece(&text[pos..], out);
                    break;
                }
                Err(e) => {
                    tracing::error!(
                        "pre-tokenizer regex error at byte {} (len {}): {}; splitting into bounded UTF-8 chunks",
                        pos,
                        bytes.len(),
                        e
                    );
                    let mut cur = pos;
                    while cur < text.len() {
                        let mut end = (cur + 256).min(text.len());
                        while end < text.len() && !text.is_char_boundary(end) {
                            end += 1;
                        }
                        self.bpe_encode_piece(&text[cur..end], out);
                        cur = end;
                    }
                    break;
                }
            }
        }
    }

    /// Encode text with special token parsing covering ALL `CONTROL` / `USER_DEFINED` tokens
    /// via `aho_corasick::AhoCorasick` (`LeftmostLongest`).
    pub fn encode(&self, text: &str, add_bos: bool) -> Vec<u32> {
        let mut out = Vec::with_capacity(text.len() / 3 + 4);
        if add_bos {
            out.push(self.bos_id);
        }
        self.encode_into(text, &mut out);
        out
    }

    pub fn encode_into(&self, text: &str, out: &mut Vec<u32>) {
        let Some(ref ac) = self.special_ac else {
            self.encode_plain(text, out);
            return;
        };
        let mut cursor = 0usize;
        for m in ac.find_iter(text) {
            if m.start() > cursor {
                self.encode_plain(&text[cursor..m.start()], out);
            }
            out.push(self.special_ids[m.pattern().as_usize()]);
            cursor = m.end();
        }
        if cursor < text.len() {
            self.encode_plain(&text[cursor..], out);
        }
    }

    /// Incremental message-chunk tokenizer: each message chunk starts/ends on special token
    /// boundaries (`<|start|>...<|eot|>`), so chunks tokenize independently and cache in a
    /// bounded true-LRU table keyed by `(prev_hash128, exact_chunk)`.
    pub fn encode_chunks_cached(&self, chunks: &[String], add_bos: bool) -> Vec<u32> {
        let mut out = Vec::new();
        if add_bos {
            out.push(self.bos_id);
        }
        let mut h1: u64 = 0xcbf29ce484222325;
        let mut h2: u64 = 0x9e3779b97f4a7c15;
        for chunk in chunks {
            let ch1 = fnv1a64(chunk.as_bytes());
            let ch2 = splitmix64(ch1 ^ (chunk.len() as u64).rotate_left(17));
            if chunk.len() <= PREFIX_CACHE_MAX_CHUNK_BYTES {
                let key = PrefixCacheKey {
                    prev_h1: h1,
                    prev_h2: h2,
                    chunk: chunk.clone(),
                };
                let cached = {
                    let mut guard = self.prefix_cache.lock().unwrap();
                    guard.get(&key).cloned()
                };
                if let Some(toks) = cached {
                    out.extend_from_slice(&toks);
                } else {
                    let mut toks = Vec::with_capacity(chunk.len() / 3 + 8);
                    self.encode_into(chunk, &mut toks);
                    out.extend_from_slice(&toks);
                    let mut guard = self.prefix_cache.lock().unwrap();
                    guard.put(key, toks);
                }
            } else {
                self.encode_into(chunk, &mut out);
            }
            h1 = h1.wrapping_mul(0x100000001b3) ^ ch1;
            h2 = splitmix64(h2.wrapping_add(ch2));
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
        Self::from_test_pieces_with_merges(pieces, &[])
    }

    #[cfg(test)]
    pub(crate) fn from_test_pieces_with_merges(
        pieces: &[(&str, bool)],
        merges: &[(&str, &str)],
    ) -> Self {
        let (b2c, c2b) = build_byte_tables();
        let mut id_to_bytes = Vec::with_capacity(pieces.len());
        let mut id_to_str = Vec::with_capacity(pieces.len());
        let mut piece_to_id = FxHashMap::default();
        let mut is_special = Vec::with_capacity(pieces.len());
        let mut special_patterns = Vec::new();
        let mut special_ids = Vec::new();
        let mut sym_to_id = FxHashMap::default();
        let mut sym_to_tok = Vec::new();

        for (i, &(p, spec)) in pieces.iter().enumerate() {
            let id = i as u32;
            let raw_bytes: Vec<u8> = if spec {
                if !p.is_empty() {
                    special_patterns.push(p.to_string());
                    special_ids.push(id);
                }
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
            piece_to_id.insert(p.to_string(), id);
            sym_to_id.entry(p.to_string()).or_insert_with(|| {
                let sid = sym_to_tok.len() as u32;
                sym_to_tok.push(Some(id));
                sid
            });
            is_special.push(spec);
        }

        let special_ac = if special_patterns.is_empty() {
            None
        } else {
            Some(
                AhoCorasick::builder()
                    .match_kind(MatchKind::LeftmostLongest)
                    .build(&special_patterns)
                    .unwrap(),
            )
        };

        let mut merges_id = FxHashMap::default();
        for (rank, &(a, b)) in merges.iter().enumerate() {
            let sa = *sym_to_id.entry(a.to_string()).or_insert_with(|| {
                let sid = sym_to_tok.len() as u32;
                sym_to_tok.push(None);
                sid
            });
            let sb = *sym_to_id.entry(b.to_string()).or_insert_with(|| {
                let sid = sym_to_tok.len() as u32;
                sym_to_tok.push(None);
                sid
            });
            let m = format!("{}{}", a, b);
            let sm = *sym_to_id.entry(m).or_insert_with(|| {
                let sid = sym_to_tok.len() as u32;
                sym_to_tok.push(None);
                sid
            });
            merges_id.entry((sa, sb)).or_insert((rank as u32, sm));
        }

        let mut byte_to_sym = [None; 256];
        let mut ch_buf = [0u8; 4];
        for b in 0..256 {
            let s = b2c[b].encode_utf8(&mut ch_buf);
            byte_to_sym[b] = sym_to_id.get(s).copied();
        }

        Self {
            id_to_bytes,
            id_to_str,
            piece_to_id,
            merges_id,
            sym_to_tok,
            byte_to_sym,
            special_ac,
            special_ids,
            is_special,
            bos_id: 0,
            ignore_merges: true,
            b2c,
            pre_re: Regex::new(r".+").unwrap(),
            prefix_cache: Mutex::new(LruCache::new(NonZeroUsize::new(PREFIX_CACHE_CAP).unwrap())),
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

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn legacy_bpe_encode_piece(
        piece: &str,
        b2c: &[char; 256],
        piece_to_id: &FxHashMap<String, u32>,
        merges: &[(&str, &str)],
        ignore_merges: bool,
    ) -> Vec<u32> {
        let mut encoded = String::with_capacity(piece.len() * 2);
        for &b in piece.as_bytes() {
            encoded.push(b2c[b as usize]);
        }
        if ignore_merges {
            if let Some(&id) = piece_to_id.get(&encoded) {
                return vec![id];
            }
        }
        let merge_map: FxHashMap<(String, String), u32> = merges
            .iter()
            .enumerate()
            .map(|(r, &(a, b))| ((a.to_string(), b.to_string()), r as u32))
            .collect();
        let mut word: Vec<String> = encoded.chars().map(|c| c.to_string()).collect();
        while word.len() >= 2 {
            let mut best_rank = u32::MAX;
            let mut best_idx = usize::MAX;
            for i in 0..word.len() - 1 {
                if let Some(&rank) = merge_map.get(&(word[i].clone(), word[i + 1].clone())) {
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
        word.into_iter()
            .filter_map(|sym| piece_to_id.get(&sym).copied())
            .collect()
    }

    #[test]
    fn partial_utf8_bpe_bytes_and_lossy_token() {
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

    #[test]
    fn heap_bpe_matches_legacy_bit_exact_and_handles_non_pipe_specials() {
        let (b2c, _) = build_byte_tables();
        let rocket_bytes = [0xF0u8, 0x9Fu8, 0x9Au8, 0x80u8];
        let r0: String = [rocket_bytes[0], rocket_bytes[1]].iter().map(|&b| b2c[b as usize]).collect();
        let r1: String = [rocket_bytes[2], rocket_bytes[3]].iter().map(|&b| b2c[b as usize]).collect();
        let rf: String = rocket_bytes.iter().map(|&b| b2c[b as usize]).collect();
        let pieces: Vec<(&str, bool)> = vec![
            ("a", false),
            ("b", false),
            ("c", false),
            ("=", false),
            ("0", false),
            ("ab", false),
            ("bc", false),
            ("abc", false),
            ("abab", false),
            ("==", false),
            ("a=", false),
            ("a==", false),
            ("00", false),
            (&r0, false),
            (&r1, false),
            (&rf, false),
            ("<think>", true),
            ("<thinking>", true),
            ("</s>", true),
            ("<|eot|>", true),
        ];
        // Also cover single UTF-8 bytes of rocket so byte-level merge starts cleanly.
        let byte_strings: Vec<String> = rocket_bytes.iter().map(|&b| b2c[b as usize].to_string()).collect();
        let mut all_pieces: Vec<(&str, bool)> = pieces;
        for bs in &byte_strings {
            all_pieces.push((bs.as_str(), false));
        }
        let merges: Vec<(&str, &str)> = vec![
            ("a", "b"),
            ("ab", "c"),
            ("ab", "ab"),
            ("b", "c"),
            ("=", "="),
            ("a", "="),
            ("a", "=="),
            ("0", "0"),
            (&byte_strings[0], &byte_strings[1]),
            (&byte_strings[2], &byte_strings[3]),
            (&r0, &r1),
        ];
        let mut tok = Tokenizer::from_test_pieces_with_merges(&all_pieces, &merges);
        tok.ignore_merges = false;

        for sample in [
            "abcabababc",
            "abcbcab",
            "a==a===",
            "00000",
            "🚀a==bc🚀",
            "aaaaaaaa",
        ] {
            let mut got = Vec::new();
            tok.bpe_encode_piece(sample, &mut got);
            let want = legacy_bpe_encode_piece(sample, &b2c, &tok.piece_to_id, &merges, false);
            assert_eq!(got, want, "parity mismatch on {:?}", sample);
        }

        // Verify Aho-Corasick matches non-`<|` specials with LeftmostLongest (`<thinking>` > `<think>`).
        let ids = tok.encode("<thinking>ab<think></s><|eot|>", false);
        assert_eq!(
            ids,
            vec![
                tok.piece_id("<thinking>").unwrap(),
                tok.piece_id("ab").unwrap(),
                tok.piece_id("<think>").unwrap(),
                tok.piece_id("</s>").unwrap(),
                tok.piece_id("<|eot|>").unwrap(),
            ]
        );

        // Verify LRU chunk cache returns identical tokens on warm hit and handles duplicate keys cleanly.
        let chunks = vec!["<think>ab".to_string(), "c</s>".to_string()];
        let first = tok.encode_chunks_cached(&chunks, false);
        let second = tok.encode_chunks_cached(&chunks, false);
        assert_eq!(first, second);
    }
}
