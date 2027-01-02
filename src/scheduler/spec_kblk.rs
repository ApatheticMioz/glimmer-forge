//! Draft-block length selection for batched verify waves.

/// Choose the draft block length `k_blk` for a batched verify wave of
/// `n_spec` speculating sequences plus `n_plain` piggybacked plain tokens
/// (total verify rows `n_spec * k_blk + n_plain <= max_verify_m`). Returns `0` when
/// the wave does not fit even at `k_blk = 4`.
///
/// Q4TC (fast Tensor-Core verify): `k_blk=16` for `n_spec <= 8` when it
/// fits and `max_pos < 32768`, else `k_blk=8` for `n_spec <= 8`, else
/// `k_blk=4` for `n_spec <= 16`. MixedIq: `k_blk=8` for `n_spec <= 4`,
/// or for `n_spec <= 8` at long-ctx (`max_pos >= 32768`) or at a
/// `max_verify_m >= 64` cap (the MixedIq `n>=5` batch cap), else 4.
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
    if is_mixed {
        if (n_spec <= 4 || (n_spec <= 8 && (max_pos >= 32768 || max_verify_m >= 64)))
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

/// Maximum speculating sequences per batched verify wave. Q4TC grows one
/// wave (up to `M=96` for `n_spec >= 5`) across up to 16 streams;
/// MixedIq splits into 8-stream waves so each chunk fits the fixed-k
/// `M=64` wave at `k_blk=8` (`8*8=64`) instead of hitting `k_blk=0`
/// and falling back to unspeculated plain decode for all streams.
pub(super) fn spec_wave_chunk_for(is_mixed: bool) -> usize {
    if is_mixed { 8 } else { 16 }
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
    use super::{choose_batched_k_blk, choose_batched_k_blk_with_cap, spec_wave_chunk_for};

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
    fn mixediq_waves_chunk_to_eight_spec_streams() {
        assert_eq!(spec_wave_chunk_for(true), 8);
        assert_eq!(spec_wave_chunk_for(false), 16);
        // Every MixedIq chunk of 8 fits the M<=40 fixed-k wave at k_blk=4.
        assert!(choose_batched_k_blk(true, 8, 0, 0, 64) > 0);
        // 16 speculating MixedIq streams need two waves (one 16-stream
        // chunk would return k_blk=0 and drop to plain decode).
        assert_eq!(choose_batched_k_blk_with_cap(true, 16, 0, 0, 64, 40), 0);
    }

    #[test]
    fn mixediq_k8_tiers_follow_cap_and_long_ctx() {
        assert_eq!(choose_batched_k_blk(true, 4, 0, 0, 64), 8);
        assert_eq!(choose_batched_k_blk(true, 4, 0, 40000, 64), 8);
        // `choose_batched_k_blk` pins max_verify_m=64, so n_spec<=8
        // takes k=8 at every ctx; at an M=48 cap only k=4 fits for n=8.
        assert_eq!(choose_batched_k_blk(true, 8, 0, 0, 64), 8);
        assert_eq!(choose_batched_k_blk(true, 8, 0, 32767, 64), 8);
        assert_eq!(choose_batched_k_blk(true, 8, 0, 32768, 64), 8);
        assert_eq!(choose_batched_k_blk_with_cap(true, 8, 0, 0, 64, 48), 4);
        assert_eq!(choose_batched_k_blk_with_cap(true, 6, 0, 0, 64, 64), 8);
        assert_eq!(choose_batched_k_blk(true, 16, 0, 0, 64), 4);
        assert_eq!(choose_batched_k_blk(true, 2, 0, 0, 64), 8);
        // Below the M=64 cap, k=8 cannot fit 8 streams (8*8=64 > 40).
        assert_eq!(choose_batched_k_blk_with_cap(true, 8, 0, 0, 64, 40), 4);
        assert_eq!(choose_batched_k_blk_with_cap(true, 8, 0, 32768, 64, 40), 4);
    }
}
