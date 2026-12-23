use crate::gguf::GgufFile;
use anyhow::{anyhow, Result};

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
        let get_u = |k: &str| -> Result<usize> {
            g.metadata
                .get(k)
                .and_then(|v| v.as_u32())
                .map(|x| x as usize)
                .ok_or_else(|| anyhow!("missing GGUF key {}", k))
        };
        let get_f = |k: &str, def: f32| -> f32 {
            g.metadata.get(k).and_then(|v| v.as_f32()).unwrap_or(def)
        };
        let n_layer = get_u("muse-glimmer.block_count")?;
        let swa_pattern = g
            .metadata
            .get("muse-glimmer.attention.sliding_window_pattern")
            .and_then(|v| v.as_bool_arr())
            .map(|s| s.to_vec())
            .unwrap_or_else(|| (0..n_layer).map(|i| i % 4 != 3).collect());

        Ok(Self {
            n_layer,
            n_embd: get_u("muse-glimmer.embedding_length")?,
            n_ff: get_u("muse-glimmer.feed_forward_length")?,
            n_head: get_u("muse-glimmer.attention.head_count")?,
            n_head_kv: get_u("muse-glimmer.attention.head_count_kv")?,
            head_dim: get_u("muse-glimmer.attention.key_length")?,
            n_vocab: get_u("muse-glimmer.vocab_size")?,
            rms_eps: get_f("muse-glimmer.attention.layer_norm_rms_epsilon", 1e-5),
            post_norm_eps: 1e-8,
            rope_freq_base: get_f("muse-glimmer.rope.freq_base", 500000.0),
            logit_scale: get_f("muse-glimmer.logit_scale", 0.1961161345243454),
            final_logit_softcap: get_f("muse-glimmer.final_logit_softcapping", 20.0),
            swa_window: get_u("muse-glimmer.attention.sliding_window").unwrap_or(2048),
            swa_pattern,
            bos_token_id: get_u("tokenizer.ggml.bos_token_id").unwrap_or(200000) as u32,
            eos_token_id: get_u("tokenizer.ggml.eos_token_id").unwrap_or(200001) as u32,
            eot_token_id: get_u("tokenizer.ggml.eot_token_id").unwrap_or(200008) as u32,
            pad_token_id: get_u("tokenizer.ggml.padding_token_id").unwrap_or(200018) as u32,
            default_temp: get_f("general.sampling.temp", 1.0),
            default_top_p: get_f("general.sampling.top_p", 0.95),
            default_top_k: get_u("general.sampling.top_k").unwrap_or(64) as u32,
        })
    }

    pub fn is_swa(&self, layer: usize) -> bool {
        self.swa_pattern[layer]
    }
}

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
        let get_u = |k: &str| -> Result<usize> {
            g.metadata
                .get(k)
                .and_then(|v| v.as_u32())
                .map(|x| x as usize)
                .ok_or_else(|| anyhow!("missing DFlash GGUF key {}", k))
        };
        let get_f = |k: &str, def: f32| -> f32 {
            g.metadata.get(k).and_then(|v| v.as_f32()).unwrap_or(def)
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
            .unwrap_or_else(|| vec![2, 14, 26, 38, 50]);

        Ok(Self {
            n_layer: get_u("dflash.block_count")?,
            n_embd: get_u("dflash.embedding_length")?,
            n_ff: get_u("dflash.feed_forward_length")?,
            n_head: get_u("dflash.attention.head_count")?,
            n_head_kv: get_u("dflash.attention.head_count_kv")?,
            head_dim: get_u("dflash.attention.key_length")?,
            n_vocab: 202048,
            rms_eps: get_f("dflash.attention.layer_norm_rms_epsilon", 1e-5),
            rope_freq_base: get_f("dflash.rope.freq_base", 500000.0),
            swa_window: get_u("dflash.attention.sliding_window").unwrap_or(2048),
            block_size: get_u("dflash.block_size").unwrap_or(16),
            conv_kernel_size: get_u("dflash.conv_kernel_size").unwrap_or(2),
            conv_group_size: get_u("dflash.conv_group_size").unwrap_or(16),
            selector_rank: get_u("dflash.selector_rank").unwrap_or(256),
            selector_top_k: get_u("dflash.selector_top_k").unwrap_or(16),
            target_layers,
            mask_token_id: get_u("tokenizer.ggml.mask_token_id").unwrap_or(201818) as u32,
        })
    }
}
