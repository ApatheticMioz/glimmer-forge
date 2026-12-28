//! Draft-block length selection for batched verify waves.

/// Choose the draft block length `k_blk` for a batched verify wave of
/// `n_spec` speculating sequences plus `n_plain` piggybacked plain tokens
/// (total verify rows `n_spec * k_blk + n_plain <= max_verify_m`). Returns `0` when
/// the wave does not fit even at `k_blk = 4`.
///
/// Q4TC (fast Tensor-Core verify): `k_blk=16` for `n_spec <= 8` when it
/// fits and `max_pos < 32768`, else `k_blk=8` for `n_spec <= 8`, else
/// `k_blk=4` for `n_spec <= 16`. MixedIq: `k_blk=8` only for
/// `n_spec <= 4` or long-ctx (`max_pos >= 32768`) `n_spec <= 8`, else 4.
pub(super) fn choose_batched_k_blk_with_cap(
    is_mixed: bool,
    n_spec: usize,
    n_plain: usize,
    max_pos: usize,
    df_max_m: usize,
    max_verify_m: usize,
) -> usize {
    if n_spec == 0 || n_spec > 16 {
        return 0;
    }
    static K_OVERRIDE: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    let k_ovr = *K_OVERRIDE.get_or_init(|| {
        std::env::var("GLIMMER_BATCH_K_DRAFT")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .filter(|&k| matches!(k, 2 | 3 | 4 | 5 | 6 | 8 | 12 | 16))
    });
    if let Some(k) = k_ovr {
        if n_spec * k + n_plain <= max_verify_m && n_spec * k <= df_max_m {
            return k;
        }
    }
    if is_mixed {
        if (n_spec <= 4 || (n_spec <= 8 && max_pos >= 32768))
            && n_spec * 8 + n_plain <= max_verify_m
            && n_spec * 8 <= df_max_m
        {
            return 8;
        }
    } else {
        if n_spec <= 8
            && n_spec * 16 + n_plain <= max_verify_m
            && n_spec * 16 <= df_max_m
            && max_pos < 32768
        {
            return 16;
        }
        if n_spec <= 8 && n_spec * 8 + n_plain <= max_verify_m && n_spec * 8 <= df_max_m {
            return 8;
        }
    }
    if n_spec * 4 + n_plain <= max_verify_m && n_spec * 4 <= df_max_m {
        4
    } else {
        0
    }
}

#[cfg(test)]
pub(super) fn choose_batched_k_blk(
    is_mixed: bool,
    n_spec: usize,
    n_plain: usize,
    max_pos: usize,
    df_max_m: usize,
) -> usize {
    choose_batched_k_blk_with_cap(is_mixed, n_spec, n_plain, max_pos, df_max_m, 64)
}

#[cfg(test)]
mod tests {
    use super::choose_batched_k_blk;

    #[test]
    fn q4tc_takes_k16_for_n2_and_n4_short_ctx() {
        assert_eq!(choose_batched_k_blk(false, 2, 0, 0, 64), 16);
        assert_eq!(choose_batched_k_blk(false, 4, 0, 0, 64), 16);
        assert_eq!(choose_batched_k_blk(false, 4, 0, 32767, 64), 16);
        // Long ctx or plain-token overflow falls back to k_blk=8.
        assert_eq!(choose_batched_k_blk(false, 2, 0, 32768, 64), 8);
        assert_eq!(choose_batched_k_blk(false, 4, 1, 0, 64), 8);
        // Draft max_m too small for k_blk=16 falls back to k_blk=8.
        assert_eq!(choose_batched_k_blk(false, 4, 0, 0, 32), 8);
    }

    #[test]
    fn q4tc_takes_k8_for_n8_and_k4_for_n16() {
        assert_eq!(choose_batched_k_blk(false, 5, 0, 0, 64), 8);
        assert_eq!(choose_batched_k_blk(false, 8, 0, 0, 64), 8);
        assert_eq!(choose_batched_k_blk(false, 8, 0, 40000, 64), 8);
        assert_eq!(choose_batched_k_blk(false, 16, 0, 0, 64), 4);
        // No fit even at k_blk=4.
        assert_eq!(choose_batched_k_blk(false, 16, 1, 0, 64), 0);
        assert_eq!(choose_batched_k_blk(false, 0, 0, 0, 64), 0);
        // At M=128 cap, N=8 upgrades to k_blk=16 below 32K ctx.
        assert_eq!(super::choose_batched_k_blk_with_cap(false, 8, 0, 0, 128, 128), 16);
        assert_eq!(super::choose_batched_k_blk_with_cap(false, 8, 0, 32768, 128, 128), 8);
        assert_eq!(super::choose_batched_k_blk_with_cap(false, 8, 0, 0, 128, 96), 8);
    }

    #[test]
    fn mixediq_keeps_k8_only_for_n4_or_long_ctx_n8() {
        assert_eq!(choose_batched_k_blk(true, 4, 0, 0, 64), 8);
        assert_eq!(choose_batched_k_blk(true, 4, 0, 40000, 64), 8);
        assert_eq!(choose_batched_k_blk(true, 8, 0, 0, 64), 4);
        assert_eq!(choose_batched_k_blk(true, 8, 0, 32767, 64), 4);
        assert_eq!(choose_batched_k_blk(true, 8, 0, 32768, 64), 8);
        assert_eq!(choose_batched_k_blk(true, 16, 0, 0, 64), 4);
        assert_eq!(choose_batched_k_blk(true, 2, 0, 0, 64), 8);
    }
}
