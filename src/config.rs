use crate::gguf::GgufFile;
use anyhow::{anyhow, Result};

/// Parsed GGUF model hyperparameters (some metadata defaults are validated but not consumed at runtime).
#[allow(dead_code)]
#[derive(Debug, Clone)]
pub struct ModelConfig {
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_ff: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub n_vocab: usize,
    pub rms_eps: f32,
    pub post_norm_eps: f32,
    pub rope_freq_base: f32,
    pub logit_scale: f32,
    pub final_logit_softcap: f32,
    pub swa_window: usize,
    pub swa_pattern: Vec<bool>, // true = SWA + RoPE, false = Global + NoPE
    pub bos_token_id: u32,
    pub eos_token_id: u32,
    pub eot_token_id: u32,
    pub pad_token_id: u32,
    pub default_temp: f32,
    pub default_top_p: f32,
    pub default_top_k: u32,
}

impl ModelConfig {
    pub fn from_gguf(g: &GgufFile) -> Result<Self> {
        let req_u = |k: &str| -> Result<usize> {
            g.metadata
                .get(k)
                .and_then(|v| v.as_u32())
                .map(|x| x as usize)
                .ok_or_else(|| anyhow!("missing or invalid required GGUF key {}", k))
        };
        let req_f = |k: &str| -> Result<f32> {
            let v = g
                .metadata
                .get(k)
                .and_then(|v| v.as_f32())
                .ok_or_else(|| anyhow!("missing or invalid required GGUF key {}", k))?;
            if !v.is_finite() {
                anyhow::bail!("non-finite GGUF metadata value for {}", k);
            }
            Ok(v)
        };
        let n_layer = req_u("muse-glimmer.block_count")?;
        if n_layer == 0 {
            anyhow::bail!("invalid muse-glimmer.block_count=0");
        }
        let swa_pattern = g
            .metadata
            .get("muse-glimmer.attention.sliding_window_pattern")
            .and_then(|v| v.as_bool_arr())
            .ok_or_else(|| anyhow!("missing or invalid required GGUF key muse-glimmer.attention.sliding_window_pattern"))?
            .to_vec();
        if swa_pattern.len() != n_layer {
            anyhow::bail!(
                "invalid muse-glimmer.attention.sliding_window_pattern length {} (expected {})",
                swa_pattern.len(),
                n_layer
            );
        }
        let vocab_key = g
            .metadata
            .get("muse-glimmer.vocab_size")
            .and_then(|v| v.as_u32())
            .map(|x| x as usize);
        let tokens_len = g
            .metadata
            .get("tokenizer.ggml.tokens")
            .and_then(|v| v.as_str_arr())
            .map(|a| a.len());
        if let (Some(a), Some(b)) = (vocab_key, tokens_len) {
            if a != b {
                anyhow::bail!(
                    "vocab size mismatch: muse-glimmer.vocab_size={} != tokenizer.ggml.tokens length={}",
                    a,
                    b
                );
            }
        }
        let n_vocab = vocab_key.or(tokens_len).ok_or_else(|| {
            anyhow!("missing required vocab size: neither muse-glimmer.vocab_size nor tokenizer.ggml.tokens present")
        })?;
        if n_vocab == 0 {
            anyhow::bail!("invalid vocab size 0 (muse-glimmer.vocab_size / tokenizer.ggml.tokens)");
        }
        let n_head = req_u("muse-glimmer.attention.head_count")?;
        let n_head_kv = req_u("muse-glimmer.attention.head_count_kv")?;
        let head_dim = req_u("muse-glimmer.attention.key_length")?;
        if n_head == 0 || n_head_kv == 0 || n_head % n_head_kv != 0 || head_dim == 0 {
            anyhow::bail!(
                "invalid attention geometry: head_count={} head_count_kv={} key_length={}",
                n_head, n_head_kv, head_dim
            );
        }
        let rms_eps = req_f("muse-glimmer.attention.layer_norm_rms_epsilon")?;
        let rope_freq_base = req_f("muse-glimmer.rope.freq_base")?;
        let logit_scale = req_f("muse-glimmer.logit_scale")?;
        let final_logit_softcap = req_f("muse-glimmer.final_logit_softcapping")?;
        let swa_window = req_u("muse-glimmer.attention.sliding_window")?;
        if rms_eps <= 0.0 || rope_freq_base <= 0.0 || logit_scale == 0.0 || final_logit_softcap < 0.0 || swa_window == 0 {
            anyhow::bail!(
                "invalid model hyperparameters: rms_eps={} rope_freq_base={} logit_scale={} softcap={} swa_window={}",
                rms_eps, rope_freq_base, logit_scale, final_logit_softcap, swa_window
            );
        }
        let bos_token_id = req_u("tokenizer.ggml.bos_token_id")? as u32;
        let eos_token_id = req_u("tokenizer.ggml.eos_token_id")? as u32;
        let eot_token_id = req_u("tokenizer.ggml.eot_token_id")? as u32;
        let pad_token_id = req_u("tokenizer.ggml.padding_token_id")? as u32;
        if [bos_token_id, eos_token_id, eot_token_id, pad_token_id]
            .iter()
            .any(|&id| id as usize >= n_vocab)
        {
            anyhow::bail!("tokenizer special token id out of range for vocab_size={}", n_vocab);
        }
        // Official Ora 3.1bpw GGUF metadata omits the three
        // `general.sampling.*` keys. Fall back to the Meta defaults instead
        // of rejecting the model; explicit keys are still validated strictly.
        let opt_f = |k: &str| -> Result<Option<f32>> {
            match g.metadata.get(k) {
                None => Ok(None),
                Some(v) => {
                    let x = v
                        .as_f32()
                        .ok_or_else(|| anyhow!("missing or invalid required GGUF key {}", k))?;
                    if !x.is_finite() {
                        anyhow::bail!("non-finite GGUF metadata value for {}", k);
                    }
                    Ok(Some(x))
                }
            }
        };
        let opt_u = |k: &str| -> Result<Option<usize>> {
            match g.metadata.get(k) {
                None => Ok(None),
                Some(v) => v
                    .as_u32()
                    .map(|x| Some(x as usize))
                    .ok_or_else(|| anyhow!("missing or invalid required GGUF key {}", k)),
            }
        };
        let sampling_defaulted = !g.metadata.contains_key("general.sampling.temp")
            || !g.metadata.contains_key("general.sampling.top_p")
            || !g.metadata.contains_key("general.sampling.top_k");
        let default_temp = opt_f("general.sampling.temp")?.unwrap_or(1.0);
        let default_top_p = opt_f("general.sampling.top_p")?.unwrap_or(0.95);
        let default_top_k = opt_u("general.sampling.top_k")?.unwrap_or(64) as u32;
        if sampling_defaulted {
            tracing::warn!(
                "GGUF is missing general.sampling.* metadata; using Meta defaults temp={} top_p={} top_k={}",
                default_temp,
                default_top_p,
                default_top_k
            );
        }
        if default_temp < 0.0 || !(default_top_p > 0.0 && default_top_p <= 1.0) || default_top_k == 0 {
            anyhow::bail!(
                "invalid sampling metadata: temp={} top_p={} top_k={}",
                default_temp, default_top_p, default_top_k
            );
        }

        Ok(Self {
            n_layer,
            n_embd: req_u("muse-glimmer.embedding_length")?,
            n_ff: req_u("muse-glimmer.feed_forward_length")?,
            n_head,
            n_head_kv,
            head_dim,
            n_vocab,
            rms_eps,
            post_norm_eps: 1e-8,
            rope_freq_base,
            logit_scale,
            final_logit_softcap,
            swa_window,
            swa_pattern,
            bos_token_id,
            eos_token_id,
            eot_token_id,
            pad_token_id,
            default_temp,
            default_top_p,
            default_top_k,
        })
    }

    pub fn is_swa(&self, layer: usize) -> bool {
        self.swa_pattern[layer]
    }
}

/// Parsed GGUF DFlash drafter hyperparameters (validated at load time; some reserved for future kernels).
#[allow(dead_code)]
#[derive(Debug, Clone)]
pub struct DraftConfig {
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_ff: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub n_vocab: usize,
    pub rms_eps: f32,
    pub rope_freq_base: f32,
    pub swa_window: usize,
    pub block_size: usize,
    pub conv_kernel_size: usize,
    pub conv_group_size: usize,
    pub selector_rank: usize,
    pub selector_top_k: usize,
    pub target_layers: Vec<usize>,
    pub mask_token_id: u32,
}

impl DraftConfig {
    pub fn from_gguf(g: &GgufFile) -> Result<Self> {
        let req_u = |k: &str| -> Result<usize> {
            g.metadata
                .get(k)
                .and_then(|v| v.as_u32())
                .map(|x| x as usize)
                .ok_or_else(|| anyhow!("missing or invalid required DFlash GGUF key {}", k))
        };
        let req_f = |k: &str| -> Result<f32> {
            let v = g
                .metadata
                .get(k)
                .and_then(|v| v.as_f32())
                .ok_or_else(|| anyhow!("missing or invalid required DFlash GGUF key {}", k))?;
            if !v.is_finite() {
                anyhow::bail!("non-finite DFlash GGUF metadata value for {}", k);
            }
            Ok(v)
        };
        let target_layers = g
            .metadata
            .get("dflash.target_layers")
            .and_then(|v| {
                v.as_u32_arr()
                    .map(|a| a.iter().map(|&x| x as usize).collect::<Vec<_>>())
                    .or_else(|| {
                        v.as_i32_arr()
                            .map(|a| a.iter().map(|&x| x as usize).collect::<Vec<_>>())
                    })
            })
            .ok_or_else(|| anyhow!("missing or invalid required DFlash GGUF key dflash.target_layers"))?;
        if target_layers.is_empty() {
            anyhow::bail!("invalid empty dflash.target_layers");
        }
        let mask_token_id = req_u("tokenizer.ggml.mask_token_id")? as u32;
        let rms_eps = req_f("dflash.attention.layer_norm_rms_epsilon")?;
        let rope_freq_base = req_f("dflash.rope.freq_base")?;
        if rms_eps <= 0.0 || rope_freq_base <= 0.0 {
            anyhow::bail!("invalid DFlash hyperparameters: rms_eps={} rope_freq_base={}", rms_eps, rope_freq_base);
        }
        let block_size = req_u("dflash.block_size")?;
        let selector_rank = req_u("dflash.selector_rank")?;
        let selector_top_k = req_u("dflash.selector_top_k")?;
        if block_size == 0 || selector_rank == 0 || selector_top_k == 0 {
            anyhow::bail!(
                "invalid DFlash geometry: block_size={} selector_rank={} selector_top_k={}",
                block_size, selector_rank, selector_top_k
            );
        }

        let n_vocab = g
            .metadata
            .get("dflash.vocab_size")
            .and_then(|v| v.as_u32())
            .map(|x| x as usize)
            .or_else(|| {
                g.metadata
                    .get("tokenizer.ggml.tokens")
                    .and_then(|v| v.as_str_arr())
                    .map(|a| a.len())
            })
            .unwrap_or(202048);
        if n_vocab == 0 {
            anyhow::bail!("invalid DFlash vocab size 0");
        }

        Ok(Self {
            n_layer: req_u("dflash.block_count")?,
            n_embd: req_u("dflash.embedding_length")?,
            n_ff: req_u("dflash.feed_forward_length")?,
            n_head: req_u("dflash.attention.head_count")?,
            n_head_kv: req_u("dflash.attention.head_count_kv")?,
            head_dim: req_u("dflash.attention.key_length")?,
            n_vocab,
            rms_eps,
            rope_freq_base,
            swa_window: req_u("dflash.attention.sliding_window")?,
            block_size,
            conv_kernel_size: req_u("dflash.conv_kernel_size")?,
            conv_group_size: req_u("dflash.conv_group_size")?,
            selector_rank,
            selector_top_k,
            target_layers,
            mask_token_id,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn write_test_gguf(
        kvs: Vec<(&str, u32, &[u8])>,
        tensors: Vec<(&str, Vec<usize>, u32)>,
    ) -> tempfile::NamedTempFile {
        let mut f = tempfile::Builder::new()
            .suffix(".gguf")
            .tempfile()
            .unwrap();
        f.write_all(b"GGUF").unwrap();
        f.write_all(&3u32.to_le_bytes()).unwrap();
        f.write_all(&(tensors.len() as u64).to_le_bytes()).unwrap();
        f.write_all(&(kvs.len() as u64).to_le_bytes()).unwrap();
        for (k, vt, raw) in kvs {
            f.write_all(&(k.len() as u64).to_le_bytes()).unwrap();
            f.write_all(k.as_bytes()).unwrap();
            f.write_all(&vt.to_le_bytes()).unwrap();
            f.write_all(raw).unwrap();
        }
        for (name, dims, tt) in tensors {
            f.write_all(&(name.len() as u64).to_le_bytes()).unwrap();
            f.write_all(name.as_bytes()).unwrap();
            f.write_all(&(dims.len() as u32).to_le_bytes()).unwrap();
            for d in dims {
                f.write_all(&(d as u64).to_le_bytes()).unwrap();
            }
            f.write_all(&tt.to_le_bytes()).unwrap();
            f.write_all(&0u64.to_le_bytes()).unwrap();
        }
        f.write_all(&[0u8; 64]).unwrap();
        f
    }

    fn base_kvs_full() -> Vec<(&'static str, u32, Vec<u8>)> {
        let n_layer = 52usize;
        let mut pat = Vec::new();
        pat.extend_from_slice(&7u32.to_le_bytes()); // bool elem type
        pat.extend_from_slice(&(n_layer as u64).to_le_bytes());
        for i in 0..n_layer {
            pat.push((i % 4 != 3) as u8);
        }
        vec![
            ("muse-glimmer.block_count", 4, (n_layer as u32).to_le_bytes().to_vec()),
            ("muse-glimmer.embedding_length", 4, 6656u32.to_le_bytes().to_vec()),
            ("muse-glimmer.feed_forward_length", 4, 19968u32.to_le_bytes().to_vec()),
            ("muse-glimmer.attention.head_count", 4, 32u32.to_le_bytes().to_vec()),
            ("muse-glimmer.attention.head_count_kv", 4, 2u32.to_le_bytes().to_vec()),
            ("muse-glimmer.attention.key_length", 4, 128u32.to_le_bytes().to_vec()),
            ("muse-glimmer.vocab_size", 4, 202048u32.to_le_bytes().to_vec()),
            ("muse-glimmer.rope.freq_base", 6, 500000.0f32.to_le_bytes().to_vec()),
            ("muse-glimmer.attention.layer_norm_rms_epsilon", 6, 1e-5f32.to_le_bytes().to_vec()),
            ("muse-glimmer.final_logit_softcapping", 6, 20.0f32.to_le_bytes().to_vec()),
            ("muse-glimmer.logit_scale", 6, 0.19611613f32.to_le_bytes().to_vec()),
            ("muse-glimmer.attention.sliding_window", 4, 2048u32.to_le_bytes().to_vec()),
            ("muse-glimmer.attention.sliding_window_pattern", 9, pat),
            ("tokenizer.ggml.bos_token_id", 4, 200000u32.to_le_bytes().to_vec()),
            ("tokenizer.ggml.eos_token_id", 4, 200001u32.to_le_bytes().to_vec()),
            ("tokenizer.ggml.eot_token_id", 4, 200008u32.to_le_bytes().to_vec()),
            ("tokenizer.ggml.padding_token_id", 4, 200018u32.to_le_bytes().to_vec()),
            ("general.sampling.temp", 6, 1.0f32.to_le_bytes().to_vec()),
            ("general.sampling.top_p", 6, 0.95f32.to_le_bytes().to_vec()),
            ("general.sampling.top_k", 5, 64i32.to_le_bytes().to_vec()),
        ]
    }

    fn open_kvs(kvs: &[(&'static str, u32, Vec<u8>)], tensors: Vec<(&str, Vec<usize>, u32)>, load_tok: bool) -> tempfile::NamedTempFile {
        let refs: Vec<(&str, u32, &[u8])> = kvs.iter().map(|(k, t, b)| (*k, *t, b.as_slice())).collect();
        let g = write_test_gguf(refs, tensors);
        GgufFile::open(g.path(), load_tok).unwrap();
        g
    }

    fn tokens_arr(n: usize) -> Vec<u8> {
        let mut tok_arr = Vec::with_capacity(12 + n * 8);
        tok_arr.extend_from_slice(&8u32.to_le_bytes()); // string elem type
        tok_arr.extend_from_slice(&(n as u64).to_le_bytes());
        for _ in 0..n {
            tok_arr.extend_from_slice(&0u64.to_le_bytes()); // empty string entry
        }
        tok_arr
    }

    #[test]
    fn config_requires_valid_vocab_size_and_valid_metadata() {
        // 1. Complete required metadata with explicit muse-glimmer.vocab_size loads cleanly.
        let g1 = open_kvs(&base_kvs_full(), vec![], false);
        let f1 = GgufFile::open(g1.path(), false).unwrap();
        let c1 = ModelConfig::from_gguf(&f1).unwrap();
        assert_eq!(c1.n_vocab, 202048);
        assert_eq!(c1.n_layer, 52);
        assert_eq!(c1.swa_pattern.len(), 52);
        assert!(c1.is_swa(0));
        assert!(!c1.is_swa(3));
        assert_eq!(c1.default_top_k, 64);

        // 2. Missing muse-glimmer.vocab_size falls back to tokenizer.ggml.tokens length.
        let mut kvs2 = base_kvs_full();
        kvs2.retain(|(k, _, _)| *k != "muse-glimmer.vocab_size");
        kvs2.push(("tokenizer.ggml.tokens", 9, tokens_arr(202048)));
        let g2 = open_kvs(&kvs2, vec![], true);
        let f2 = GgufFile::open(g2.path(), true).unwrap();
        let c2 = ModelConfig::from_gguf(&f2).unwrap();
        assert_eq!(c2.n_vocab, 202048);

        // 3. Mismatched muse-glimmer.vocab_size vs tokenizer.ggml.tokens length fails loudly.
        let mut kvs3 = base_kvs_full();
        kvs3.push(("tokenizer.ggml.tokens", 9, tokens_arr(3)));
        let g3 = open_kvs(&kvs3, vec![], true);
        let f3 = GgufFile::open(g3.path(), true).unwrap();
        let err3 = ModelConfig::from_gguf(&f3).unwrap_err().to_string();
        assert!(err3.contains("mismatch"), "unexpected error: {}", err3);

        // 4. Missing both muse-glimmer.vocab_size and tokenizer.ggml.tokens fails loudly.
        let mut kvs4 = base_kvs_full();
        kvs4.retain(|(k, _, _)| *k != "muse-glimmer.vocab_size");
        let g4 = open_kvs(&kvs4, vec![], false);
        let f4 = GgufFile::open(g4.path(), false).unwrap();
        assert!(ModelConfig::from_gguf(&f4).is_err());

        // 5. Wrong sliding_window_pattern length fails loudly.
        let mut kvs5 = base_kvs_full();
        let mut short_pat = Vec::new();
        short_pat.extend_from_slice(&7u32.to_le_bytes());
        short_pat.extend_from_slice(&4u64.to_le_bytes());
        short_pat.extend_from_slice(&[1, 1, 1, 0]);
        for e in kvs5.iter_mut() {
            if e.0 == "muse-glimmer.attention.sliding_window_pattern" {
                e.2 = short_pat.clone();
            }
        }
        let g5 = open_kvs(&kvs5, vec![], false);
        let f5 = GgufFile::open(g5.path(), false).unwrap();
        assert!(ModelConfig::from_gguf(&f5).is_err());

        // 6. Missing required rope metadata fails loudly.
        let mut kvs6 = base_kvs_full();
        kvs6.retain(|(k, _, _)| *k != "muse-glimmer.rope.freq_base");
        let g6 = open_kvs(&kvs6, vec![], false);
        let f6 = GgufFile::open(g6.path(), false).unwrap();
        assert!(ModelConfig::from_gguf(&f6).is_err());

        // 7. Missing optional general.sampling.* metadata falls back to the
        // Meta defaults (official Ora 3.1bpw omits all three keys).
        let mut kvs7 = base_kvs_full();
        kvs7.retain(|(k, _, _)| !k.starts_with("general.sampling."));
        let g7 = open_kvs(&kvs7, vec![], false);
        let f7 = GgufFile::open(g7.path(), false).unwrap();
        let c7 = ModelConfig::from_gguf(&f7).unwrap();
        assert_eq!(c7.default_temp, 1.0);
        assert_eq!(c7.default_top_p, 0.95);
        assert_eq!(c7.default_top_k, 64);

        // 8. Present-but-invalid sampling metadata still fails loudly.
        let mut kvs8 = base_kvs_full();
        for e in kvs8.iter_mut() {
            if e.0 == "general.sampling.top_p" {
                e.2 = 0.0f32.to_le_bytes().to_vec();
            }
        }
        let g8 = open_kvs(&kvs8, vec![], false);
        let f8 = GgufFile::open(g8.path(), false).unwrap();
        assert!(ModelConfig::from_gguf(&f8).is_err());
    }
}
