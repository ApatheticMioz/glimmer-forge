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

/// Dose must be finite and within `[0, 1]`: `0` is a clean no-op (the
/// residual is untouched), `1` removes the direction entirely. Negative
/// doses would amplify along the direction and doses above `1` overshoot
/// past orthogonality, so both are rejected rather than silently applied.
/// Non-finite doses are rejected before any file I/O or GPU work.
fn validate_dose(dose: f32) -> Result<()> {
    if !dose.is_finite() || !(0.0..=1.0).contains(&dose) {
        bail!("--control-vector-project-dose must be finite and in [0, 1], got {dose}");
    }
    Ok(())
}

/// Layer index of a `direction.<layer>` tensor. llama.cpp numbers these from
/// 1 and applies `direction.<il>` to the output of layer `il`.
fn direction_layer(name: &str, n_layer: usize) -> Result<usize> {
    let s = name
        .strip_prefix("direction.")
        .filter(|s| !s.is_empty())
        .ok_or_else(|| anyhow!("unsupported control-vector tensor '{}' (expected direction.<layer>)", name))?;
    let layer: usize = s
        .parse()
        .map_err(|_| anyhow!("unsupported control-vector tensor '{}' (expected direction.<layer>)", name))?;
    // Only the canonical base-10 spelling may map to a layer: `parse` also
    // accepts leading `+` and leading zeros, which would let a GGUF carry
    // two spellings for one slot.
    if s != layer.to_string() {
        bail!("unsupported control-vector tensor '{}' (expected direction.<layer>)", name);
    }
    // With `n_layer <= 1` there is no valid layer (`1..=n_layer - 1` is
    // empty); bail before formatting that range so `n_layer - 1` cannot
    // underflow when `n_layer == 0`.
    if n_layer <= 1 {
        bail!("control-vector tensor {name} is outside layers for n_layer {n_layer} (no valid layer range)");
    }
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
        validate_dose(dose)?;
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
        tracing::info!("Residual projection: {} layers, dose {dose} ({})", n, path.display());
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

    #[test]
    fn direction_names_reject_noncanonical_layer_spellings() {
        // Only canonical decimal `direction.<layer>` (no leading zeros, no
        // sign) may map to a layer: accepting `direction.01` / `direction.+1`
        // as layer 1 lets a GGUF carry two spellings for one slot, and
        // `load` overwrites `directions[layer]` in HashMap iteration order.
        for bad in ["direction.01", "direction.+1", "direction.001"] {
            assert!(direction_layer(bad, 52).is_err(), "{bad} must be rejected");
        }
    }

    #[test]
    fn direction_layer_zero_n_layer_errors_without_underflow() {
        let err = direction_layer("direction.1", 0).expect_err("n_layer=0 must be an error");
        assert!(!err.to_string().contains("18446744073709551615"), "error must not underflow n_layer - 1: {err}");
    }

    #[test]
    fn dose_must_be_finite_and_in_unit_range() {
        for ok in [0.0, 0.5, 1.0] {
            assert!(validate_dose(ok).is_ok(), "dose {ok} must be accepted");
        }
        for bad in [-1.0, -0.1, f32::NEG_INFINITY, 1.1, 2.0, f32::INFINITY, f32::NAN] {
            assert!(validate_dose(bad).is_err(), "dose {bad} must be rejected");
        }
    }

    #[test]
    fn zero_dose_is_a_clean_no_op() {
        // dose 0.0 is accepted (see `validate_dose`), and projecting with it
        // leaves every element exactly unchanged: x - 0 * (x . r) * r == x.
        validate_dose(0.0).unwrap();
        let dir = [0.6f32, 0.0, -0.8];
        let mut row = [1.5f32, -2.25, 0.75];
        let original = row;
        let dot: f32 = row.iter().zip(&dir).map(|(x, d)| x * d).sum();
        for (x, d) in row.iter_mut().zip(&dir) {
            *x -= 0.0 * dot * d;
        }
        assert_eq!(row, original);
    }
}
