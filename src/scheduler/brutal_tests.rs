//! Pure scheduler/admission adversarial tests (no CUDA/GPU).
use super::*;
use super::admission::decode_reserve_pages;

#[test]
fn brutal_asymmetric_plan_always_makes_progress_for_valid_budgets() {
    for max_batch in [1usize, 2, 16, 512, 1024, 6144] {
        for rem in [1usize, 2, 16, 127, 128, 129, 4096, 4097, 16384, 16385, 200_000, 1_048_576] {
            for n_dec in [1usize, 2, 4, 8, 16] {
                for n_pre in [1usize, 2, 4, 8, 16] {
                    for budget in [1usize, 64, 192, 512, 1024, 4096] {
                        let (chunk, burst) = asymmetric_interleave_plan_n_prefill(
                            true, rem, n_dec, n_pre, budget, max_batch,
                        );
                        let _ = rem;
                        assert!(
                            chunk >= 1 && chunk <= max_batch,
                            "invalid plan rem={rem} n_dec={n_dec} n_pre={n_pre} budget={budget} max_batch={max_batch}: chunk={chunk}"
                        );
                        assert!((1..=4).contains(&burst), "burst={burst}");
                        let (c2, b2) = asymmetric_interleave_plan_n_prefill(
                            false, rem, n_dec, n_pre, budget, max_batch,
                        );
                        assert_eq!(c2, max_batch, "no decoding must use full batch");
                        assert_eq!(b2, 0);
                    }
                }
            }
        }
    }
}

#[test]
fn brutal_decode_reserve_pages_bounded_and_saturating_for_huge_max_tokens() {
    assert_eq!(decode_reserve_pages(&[], usize::MAX, false), 0);
    let reserve = decode_reserve_pages(&[], usize::MAX, true);
    assert!(reserve <= 8192usize.div_ceil(128) + 1, "reserve={reserve}");
    assert_eq!(decode_reserve_pages(&[(usize::MAX, 0)], 0, true), 8192usize.div_ceil(128));
    // Saturated generation length must never underflow or exceed the cap.
    assert_eq!(decode_reserve_pages(&[(10, usize::MAX)], 10, true), 10usize.div_ceil(128));
}

#[test]
fn turn_ckpt_pos_without_header_leaves_1_to_16_uncached_tokens() {
    const EOT: u32 = 999;
    for prompt_len in 512..=545usize {
        let ckpt = super::prefill::turn_ckpt_pos(&vec![10; prompt_len], EOT);
        assert_eq!(ckpt % 16, 0, "prompt_len={prompt_len}");
        assert!((1..=16).contains(&(prompt_len - ckpt)), "prompt_len={prompt_len} ckpt={ckpt}");
    }
    assert_eq!(super::prefill::turn_ckpt_pos(&[10; 512], EOT), 496);
    assert_eq!(super::prefill::turn_ckpt_pos(&[10; 513], EOT), 512);
}

#[test]
fn turn_ckpt_pos_survives_an_extended_last_message() {
    const EOT: u32 = 999;
    const HEADER: [u32; 6] = [EOT, 1, 2, 3, 4, 5];
    for content_len in 1024..=1055usize {
        let content: Vec<u32> = (0..content_len as u32).map(|i| 10 + i % 50).collect();
        let first = [&content[..], &HEADER[..]].concat();
        let next = [&content[..content_len - 1], &[70, 71, 72][..], &HEADER[..]].concat();
        let ckpt = super::prefill::turn_ckpt_pos(&first, EOT);
        assert_eq!(ckpt % 16, 0, "content_len={content_len}");
        assert!((1..=16).contains(&(content_len - ckpt)), "content_len={content_len} ckpt={ckpt}");
        assert_eq!(first[..ckpt], next[..ckpt], "content_len={content_len}");
    }
}

#[test]
fn non_multiple_of_128_long_prompts_stop_on_unclamped_page_boundary() {
    const EOT: u32 = 999;
    for (prompt_len, expected) in [(4061usize, 3968usize), (6012, 5888), (1231, 1216)] {
        let seq = super::prefill::tests::seq_at(vec![10u32; prompt_len], 0);
        let pb = super::prefill::prefill_boundary_cap(&seq, 8192, EOT);
        assert_eq!(pb.cap, expected, "prompt_len={prompt_len}");
        assert!(pb.is_boundary && pb.is_turn_ckpt, "prompt_len={prompt_len}");
    }
}
