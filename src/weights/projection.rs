//! Per-layer residual projection from a control-vector GGUF
//! (`direction.<layer>` tensors): `x <- x - dose * (x . r) * r` with unit
//! `r`, applied to a layer's output before the DFlash-2 tap and the next norm.

use crate::config::ModelConfig;
use crate::cuda::DevBuf;
use crate::gguf::GgufFile;
use anyhow::{anyhow, bail, Result};
use std::path::Path;

pub struct ResidualProjection {
    /// Unit direction `[n_embd]` F32 per layer; `None` leaves the layer as is.
    pub directions: Vec<Option<DevBuf>>,
    pub dose: f32,
}

/// Layer index of a `direction.<layer>` tensor. llama.cpp numbers these from
/// 1 and applies `direction.<il>` to the output of layer `il`.
fn direction_layer(name: &str, n_layer: usize) -> Result<usize> {
    let layer: usize = name
        .strip_prefix("direction.")
        .and_then(|s| s.parse().ok())
        .ok_or_else(|| anyhow!("unsupported control-vector tensor '{}' (expected direction.<layer>)", name))?;
    if layer == 0 || layer >= n_layer {
        bail!("control-vector tensor {} is outside layers 1..={}", name, n_layer - 1);
    }
    Ok(layer)
}

/// Scale to unit L2 norm; `None` for an all-zero direction.
fn unit_direction(name: &str, v: &[f32]) -> Result<Option<Vec<f32>>> {
    if !v.iter().all(|x| x.is_finite()) {
        bail!("control-vector tensor {} has non-finite values", name);
    }
    let norm = v.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt();
    if norm == 0.0 {
        return Ok(None);
    }
    Ok(Some(v.iter().map(|&x| (x as f64 / norm) as f32).collect()))
}

impl ResidualProjection {
    pub fn load(path: &Path, dose: f32, cfg: &ModelConfig) -> Result<Self> {
        if !dose.is_finite() || dose == 0.0 {
            bail!("--control-vector-project-dose must be finite and non-zero, got {}", dose);
        }
        let g = GgufFile::open(path, false)?;
        let mut directions: Vec<Option<DevBuf>> = (0..cfg.n_layer).map(|_| None).collect();
        for name in g.tensors.keys() {
            let layer = direction_layer(name, cfg.n_layer)?;
            let v = g.tensor_f32(name)?;
            if v.len() != cfg.n_embd {
                bail!("control-vector tensor {} has {} values, expected {}", name, v.len(), cfg.n_embd);
            }
            if let Some(unit) = unit_direction(name, &v)? {
                directions[layer] = Some(DevBuf::from_slice(&unit)?);
            }
        }
        let n = directions.iter().flatten().count();
        if n == 0 {
            bail!("control-vector GGUF '{}' has no non-zero direction", path.display());
        }
        tracing::info!("Residual projection: {} layers, dose {} ({})", n, dose, path.display());
        Ok(Self { directions, dose })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn direction_names_map_to_layer_outputs() {
        assert_eq!(direction_layer("direction.1", 52).unwrap(), 1);
        assert_eq!(direction_layer("direction.51", 52).unwrap(), 51);
        for bad in ["direction.0", "direction.52", "direction.x", "direction.", "blk.1.attn_q"] {
            assert!(direction_layer(bad, 52).is_err(), "{bad} must be rejected");
        }
    }

    #[test]
    fn directions_are_normalized_and_invalid_values_rejected() {
        assert_eq!(unit_direction("d", &[3.0, 0.0, -4.0]).unwrap().unwrap(), vec![0.6, 0.0, -0.8]);
        assert!(unit_direction("d", &[0.0; 4]).unwrap().is_none());
        assert!(unit_direction("d", &[1.0, f32::NAN]).is_err());
        assert!(unit_direction("d", &[f32::INFINITY, 0.0]).is_err());
    }
}
