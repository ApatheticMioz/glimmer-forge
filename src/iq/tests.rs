    use super::dequant_ref::dequantize_repacked_slab_row;
    use super::pack::{read_u16_le, write_u16_le};
    use super::*;
    use half::{bf16, f16};
    use super::loader::{
        dequantize_token_embd_to_bf16, inspect_mixed_gguf_header, matrix_2d_dims_ok,
        token_embd_kind,
    };
    use crate::gguf::{GgufFile, TensorInfo};
    use std::io::Write;
    #[cfg(windows)]
    use std::os::windows::fs::FileExt;
    #[cfg(unix)]
    use std::os::unix::fs::FileExt;

    /// Resolve the ISTA GGUF path: `GLIMMER_ISTA_MODEL` env first, then the
    /// settled model path. Callers fail loudly when the file is missing.
    fn ista_gguf_path() -> std::path::PathBuf {
        if let Ok(p) = std::env::var("GLIMMER_ISTA_MODEL") {
            if !p.trim().is_empty() {
                return std::path::PathBuf::from(p);
            }
        }
        #[cfg(windows)]
        return std::path::PathBuf::from(
            r"D:\LLM\models\muse-glimmer-1.5\ista\Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf",
        );
        #[cfg(not(windows))]
        return std::path::PathBuf::from(
            "/mnt/d/LLM/models/muse-glimmer-1.5/ista/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf",
        );
    }

    fn fill_deterministic_bytes(buf: &mut [u8], seed: u64) {
        let mut s = seed ^ 0x9E37_79B9_7F4A_7C15;
        for b in buf.iter_mut() {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            *b = (s & 0xFF) as u8;
        }
    }

    fn make_valid_synthetic_tile_bytes(kind: BlockKind, seed_base: u64) -> Vec<u8> {
        let b256 = kind.native_bytes_per_256();
        let mut raw = vec![0u8; IQ_TILE * b256];
        let d_pos = f16::from_f32(0.0625).to_le_bytes();
        let d_neg = f16::from_f32(-0.03125).to_le_bytes();
        let dmin_pos = f16::from_f32(0.015625).to_le_bytes();

        for row in 0..IQ_TILE {
            let blk = &mut raw[row * b256..(row + 1) * b256];
            fill_deterministic_bytes(blk, seed_base + row as u64 * 97 + kind as u64 * 1009);
            let d_bytes = if row % 2 == 0 { d_pos } else { d_neg };
            match kind {
                BlockKind::Q8_0 => {
                    for ib in 0..8 {
                        blk[ib * 34..ib * 34 + 2].copy_from_slice(&d_bytes);
                    }
                }
                BlockKind::Q2_0 => {
                    for ib in 0..4 {
                        blk[ib * 18..ib * 18 + 2].copy_from_slice(&d_bytes);
                    }
                }
                BlockKind::Q2K => {
                    blk[80..82].copy_from_slice(&d_bytes);
                    blk[82..84].copy_from_slice(&dmin_pos);
                }
                BlockKind::Q3K => {
                    blk[108..110].copy_from_slice(&d_bytes);
                }
                BlockKind::Q4K => {
                    blk[0..2].copy_from_slice(&d_bytes);
                    blk[2..4].copy_from_slice(&dmin_pos);
                    // Force non-uniform scales across the 8 sub-blocks
                    blk[4..16].copy_from_slice(&[
                        3, 19, 41, 63, 5, 22, 44, 60, 0x3A, 0x71, 0xC5, 0x9E,
                    ]);
                }
                BlockKind::Iq4Xs => {
                    blk[0..2].copy_from_slice(&d_bytes);
                }
                BlockKind::Iq2Xxs
                | BlockKind::Iq2Xs
                | BlockKind::Iq2S
                | BlockKind::Iq3Xxs
                | BlockKind::Iq3S
                | BlockKind::Iq1S => {
                    blk[0..2].copy_from_slice(&d_bytes);
                }
                BlockKind::Iq1M => {
                    // Encode valid finite fp16 scale into top 4 bits of sc[0..3]
                    let bits = f16::from_f32(0.05).to_bits();
                    for i in 0..4 {
                        let nib = (bits >> (4 * i)) & 0xF;
                        let mut v = read_u16_le(blk, 48 + i * 2) & 0x0FFF;
                        v |= nib << 12;
                        write_u16_le(blk, 48 + i * 2, v);
                    }
                }
            }
        }
        raw
    }

    #[test]
    fn slab_sizes_match_layout_contract() {
        for kind in BlockKind::ALL {
            assert_eq!(kind.slab_bytes() % 16, 0, "{} slab not 16B aligned", kind.name());
            let native = IQ_TILE * kind.native_bytes_per_256();
            if kind == BlockKind::Iq3Xxs {
                // Lane-major k4 layout adds one 64 B sign/scale plane.
                assert_eq!(kind.slab_bytes(), native + 64, "IQ3_XXS slab size");
            } else if kind == BlockKind::Q3K {
                // Lane-major k4 layout with byte-aligned scales adds 64 B.
                assert_eq!(kind.slab_bytes(), native + 64, "Q3_K slab size");
            } else {
                assert_eq!(kind.slab_bytes(), native, "{} slab bytes grew!", kind.name());
            }
        }
    }

    #[test]
    fn roundtrip_repack_and_dequant_parity_all_13_kinds_synthetic() {
        for kind in BlockKind::ALL {
            let b256 = kind.native_bytes_per_256();
            // Test 32 rows x 512 cols (2 row-tiles x 2 col-groups, stacked from 2 parts!)
            let part0 = make_valid_synthetic_tile_bytes(kind, 111);
            let part1 = make_valid_synthetic_tile_bytes(kind, 222);
            let mut part0_512 = Vec::with_capacity(16 * 2 * b256);
            let mut part1_512 = Vec::with_capacity(16 * 2 * b256);
            for r in 0..16 {
                part0_512.extend_from_slice(&part0[r * b256..(r + 1) * b256]);
                part0_512.extend_from_slice(&part1[r * b256..(r + 1) * b256]);
                part1_512.extend_from_slice(&part1[r * b256..(r + 1) * b256]);
                part1_512.extend_from_slice(&part0[r * b256..(r + 1) * b256]);
            }

            let packed = pack_mixed_stacked(&[(&part0_512, 16), (&part1_512, 16)], 512, kind)
                .unwrap_or_else(|e| panic!("pack failed for {}: {}", kind.name(), e));
            let expected_bytes = if kind == BlockKind::Iq3Xxs {
                (part0_512.len() + part1_512.len()) / 98 * 102
            } else if kind == BlockKind::Q3K {
                (part0_512.len() + part1_512.len()) / 110 * 114
            } else {
                part0_512.len() + part1_512.len()
            };
            assert_eq!(
                packed.len(),
                expected_bytes,
                "packed length check failed for {}",
                kind.name()
            );

            let slab_bytes = kind.slab_bytes();
            let mut ref_row = [0.0f32; 512];
            let mut rep_g = [0.0f32; 256];
            let mut max_err = 0.0f32;

            for row in 0..32 {
                let src_row = if row < 16 {
                    &part0_512[row * 2 * b256..(row + 1) * 2 * b256]
                } else {
                    &part1_512[(row - 16) * 2 * b256..(row - 15) * 2 * b256]
                };
                dequantize_row_ref(kind, src_row, &mut ref_row).unwrap();

                let tile = row / IQ_TILE;
                let r_in_tile = row % IQ_TILE;
                for g in 0..2 {
                    let slab_off = (tile * 2 + g) * slab_bytes;
                    dequantize_repacked_slab_row(
                        kind,
                        &packed[slab_off..slab_off + slab_bytes],
                        r_in_tile,
                        &mut rep_g,
                    )
                    .unwrap();
                    for c in 0..256 {
                        let err = (ref_row[g * 256 + c] - rep_g[c]).abs();
                        if err > max_err {
                            max_err = err;
                        }
                    }
                }
            }
            assert!(
                max_err == 0.0,
                "{}: max_abs_err = {} (expected 0.0)",
                kind.name(),
                max_err
            );
        }
    }

    #[test]
    fn ista_gguf_header_731_tensors_and_real_block_parity_all_13_kinds() {
        let path = ista_gguf_path();
        assert!(
            path.exists(),
            "missing ISTA GGUF at {} (set GLIMMER_ISTA_MODEL to override)",
            path.display()
        );

        let (g, sum) = inspect_mixed_gguf_header(&path).unwrap();
        assert_eq!(sum.n_tensors, 731);
        assert_eq!(sum.data_offset, 13_124_096);
        assert_eq!(sum.file_len, 12_627_774_976);
        assert_eq!(sum.gpu_weight_bytes, 9_924_987_904);
        assert_eq!(sum.host_embd_bytes, 2_689_662_976);
        assert_eq!(
            sum.gpu_weight_bytes + sum.host_embd_bytes,
            12_614_650_880
        );

        let gpu_gib = sum.gpu_weight_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
        let emb_gib = sum.host_embd_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
        assert!((gpu_gib - 9.2434).abs() < 1e-4, "gpu_gib={}", gpu_gib);
        assert!((emb_gib - 2.5049).abs() < 1e-4, "emb_gib={}", emb_gib);

        // Verify exact tensor counts per type from the canonical ISTA map
        let expected_counts: &[(u32, usize)] = &[
            (0, 313),
            (30, 1),
            (8, 104),
            (10, 23),
            (11, 30),
            (12, 4),
            (16, 19),
            (17, 22),
            (18, 61),
            (19, 11),
            (21, 65),
            (22, 48),
            (23, 9),
            (29, 13),
            (42, 8),
        ];
        for &(rt, cnt) in expected_counts {
            let found = sum.type_counts.iter().find(|x| x.0 == rt).unwrap();
            assert_eq!(found.1, cnt, "count mismatch for raw_type={}", rt);
        }

        // Read one real 16xK tile from disk for EVERY ONE of the 13 BlockKinds and verify exact repack parity!
        let file = std::fs::File::open(path).unwrap();
        let mut tested = [false; 13];
        let mut entries: Vec<(&String, &TensorInfo)> = g.tensors.iter().collect();
        entries.sort_by(|a, b| a.0.cmp(b.0));

        for (name, info) in entries {
            let Some(kind) = BlockKind::from_raw_type(info.raw_type) else {
                continue;
            };
            let idx = kind as usize;
            if tested[idx] {
                continue;
            }
            tested[idx] = true;

            let cols = info.dims[0];
            let rows = info.dims[1];
            assert!(rows >= 16 && cols % 256 == 0, "{} bad dims {:?}", name, info.dims);
            let n_groups = cols / 256;
            let row_bytes = n_groups * kind.native_bytes_per_256();
            let tile_bytes = 16 * row_bytes;
            let mut raw = vec![0u8; tile_bytes];
            let start = (g.data_offset + info.offset) as u64;
            let mut done = 0usize;
            while done < tile_bytes {
                #[cfg(windows)]
                let n = file.seek_read(&mut raw[done..], start + done as u64).unwrap();
                #[cfg(unix)]
                let n = file.read_at(&mut raw[done..], start + done as u64).unwrap();
                assert!(n > 0);
                done += n;
            }

            let packed = pack_mixed_stacked(&[(&raw, 16)], cols, kind).unwrap();
            assert_eq!(packed.len(), n_groups * kind.slab_bytes());

            let slab_bytes = kind.slab_bytes();
            let mut ref_row = vec![0.0f32; cols];
            let mut rep_g = [0.0f32; 256];
            let mut max_err = 0.0f32;

            for r in 0..16 {
                dequantize_row_ref(kind, &raw[r * row_bytes..(r + 1) * row_bytes], &mut ref_row).unwrap();
                for grp in 0..n_groups {
                    let off = grp * slab_bytes;
                    dequantize_repacked_slab_row(kind, &packed[off..off + slab_bytes], r, &mut rep_g).unwrap();
                    for c in 0..256 {
                        let e = (ref_row[grp * 256 + c] - rep_g[c]).abs();
                        if e > max_err {
                            max_err = e;
                        }
                    }
                }
            }
            assert!(
                max_err == 0.0,
                "real ISTA tensor {} ({}) parity max_err={}",
                name,
                kind.name(),
                max_err
            );
        }
        assert!(tested.iter().all(|&t| t), "did not cover all 13 kinds: {:?}", tested);
    }

    #[test]
    fn q5k_q6k_transcode_block_layout_and_q8_roundtrip() {
        use super::loader::{dequant_q5_k_block, dequant_q6_k_block, transcode_q_k_to_q8_0};

        // Q5_K synthetic block: d=1, dmin=0, all 8 sub-block scales=1, mins=0.
        let mut q5 = vec![0u8; 176];
        q5[0..2].copy_from_slice(&f16::from_f32(1.0).to_le_bytes());
        q5[2..4].copy_from_slice(&f16::from_f32(0.0).to_le_bytes());
        for i in 0..4 {
            q5[4 + i] = 1;
            q5[8 + i] = 0;
            q5[12 + i] = 1;
        }
        q5[16 + 5] = 0x01; // qh bit u1 (chunk j=0) for l=5
        q5[48 + 3] = 0x0A; // qs low nibble 10, high nibble 0
        q5[48 + 32 + 7] = 0xF2; // j=1: low 2, high 15
        let mut y5 = [0f32; 256];
        dequant_q5_k_block(&q5, &mut y5);
        assert_eq!(y5[3], 10.0);
        assert_eq!(y5[35], 0.0);
        // l=5: qs[48+5]=0 low nibble 0 + qh bit u1 (0x01) => 16
        assert_eq!(y5[5], 16.0);
        // chunk j=1 covers weights 64..127: ql[7]=0xF2 => lo=2, hi=15
        assert_eq!(y5[64 + 7], 2.0);
        assert_eq!(y5[64 + 32 + 7], 15.0);

        // Q6_K synthetic block: d=1, all scales=1, ql pattern, qh=0 -> q = nibble - 32.
        let mut q6 = vec![0u8; 210];
        for (i, q6_i) in q6.iter_mut().enumerate().take(128) {
            *q6_i = (i % 16) as u8 | (((i / 16) as u8 & 0xF) << 4);
        }
        for i in 0..16 {
            q6[192 + i] = 1;
        }
        q6[208..210].copy_from_slice(&f16::from_f32(1.0).to_le_bytes());
        let mut y6 = [0f32; 256];
        dequant_q6_k_block(&q6, &mut y6);
        for l in 0..32usize {
            let ql0 = (q6[l] & 0xF) as i32 - 32;
            let ql1 = (q6[l + 32] & 0xF) as i32 - 32;
            let ql2 = (q6[l] >> 4) as i32 - 32;
            let ql3 = (q6[l + 32] >> 4) as i32 - 32;
            assert_eq!(y6[l], ql0 as f32, "q6 l={}", l);
            assert_eq!(y6[l + 32], ql1 as f32, "q6 l+32={}", l);
            assert_eq!(y6[l + 64], ql2 as f32, "q6 l+64={}", l);
            assert_eq!(y6[l + 96], ql3 as f32, "q6 l+96={}", l);
        }

        // Transcode a full 256-weight Q5_K block to Q8_0 and verify reference parity bounds.
        let mut raw5 = vec![0u8; 176];
        raw5.copy_from_slice(&q5);
        let q8 = transcode_q_k_to_q8_0(13, &raw5, 256).unwrap();
        assert_eq!(q8.len(), 272);
        let mut deq = vec![0f32; 256];
        dequantize_row_ref(BlockKind::Q8_0, &q8, &mut deq).unwrap();
        for i in 0..256 {
            assert!((deq[i] - y5[i]).abs() <= 0.135, "q8 roundtrip i={} got {} want {}", i, deq[i], y5[i]);
        }
    }

    #[test]
    fn rejects_nonuniform_dflash_and_q8_mmproj_cleanly() {
        let mut p = std::env::temp_dir();
        p.push(format!("glimmer_iq_rej_{}.gguf", std::process::id()));
        struct Guard(std::path::PathBuf);
        impl Drop for Guard {
            fn drop(&mut self) {
                let _ = std::fs::remove_file(&self.0);
            }
        }
        let _g = Guard(p.clone());

        let mut hdr = Vec::new();
        hdr.extend_from_slice(b"GGUF");
        hdr.extend_from_slice(&3u32.to_le_bytes());
        hdr.extend_from_slice(&2u64.to_le_bytes());
        hdr.extend_from_slice(&0u64.to_le_bytes());
        for (name, tt, off) in [("blk.0.q.weight", 8u32, 0u64), ("blk.0.k.weight", 8u32, 64u64)] {
            hdr.extend_from_slice(&(name.len() as u64).to_le_bytes());
            hdr.extend_from_slice(name.as_bytes());
            hdr.extend_from_slice(&1u32.to_le_bytes());
            hdr.extend_from_slice(&32u64.to_le_bytes());
            hdr.extend_from_slice(&tt.to_le_bytes());
            hdr.extend_from_slice(&off.to_le_bytes());
        }
        while hdr.len() % 32 != 0 {
            hdr.push(0);
        }
        let mut f = std::fs::File::create(&p).unwrap();
        f.write_all(&hdr).unwrap();
        f.write_all(&[0u8; 128]).unwrap();
        drop(f);

        let gf = GgufFile::open(&p, false).unwrap();
        assert!(validate_mmproj_compat(&gf).is_err());
        assert!(
            validate_dflash_q4k_compat(&gf).is_err(),
            "Q8_0-only DFlash tensor types must be rejected loudly"
        );
        assert!(BlockKind::from_raw_type(306).is_none());
        drop(gf);

        let write_q4k_dflash = |tag: &str, rows: usize, nonuniform: bool, nan_header: bool| -> (std::path::PathBuf, Guard) {
            let mut pd = std::env::temp_dir();
            pd.push(format!("glimmer_iq_dflash_{}_{}.gguf", tag, std::process::id()));
            let guard = Guard(pd.clone());
            let mut hd = Vec::new();
            hd.extend_from_slice(b"GGUF");
            hd.extend_from_slice(&3u32.to_le_bytes());
            hd.extend_from_slice(&1u64.to_le_bytes());
            hd.extend_from_slice(&0u64.to_le_bytes());
            let tname = "blk.0.attn_q.weight";
            hd.extend_from_slice(&(tname.len() as u64).to_le_bytes());
            hd.extend_from_slice(tname.as_bytes());
            hd.extend_from_slice(&2u32.to_le_bytes());
            hd.extend_from_slice(&256u64.to_le_bytes());
            hd.extend_from_slice(&(rows as u64).to_le_bytes());
            hd.extend_from_slice(&12u32.to_le_bytes());
            hd.extend_from_slice(&0u64.to_le_bytes());
            while hd.len() % 32 != 0 {
                hd.push(0);
            }
            let mut fd = std::fs::File::create(&pd).unwrap();
            fd.write_all(&hd).unwrap();
            for _ in 0..rows {
                let mut blk = vec![0u8; 144];
                let d = if nan_header { f16::from_f32(f32::NAN) } else { f16::from_f32(0.0625) };
                blk[0..2].copy_from_slice(&d.to_le_bytes());
                blk[2..4].copy_from_slice(&f16::from_f32(0.015625).to_le_bytes());
                if nonuniform {
                    // Non-uniform sub-block scales/mins (standard ISTA Q4_K_M style).
                    blk[4..16].copy_from_slice(&[3, 19, 41, 63, 5, 22, 44, 60, 0x3A, 0x71, 0xC5, 0x9E]);
                } else {
                    // Uniform across all 8 sub-blocks: scale=3, min=5.
                    blk[4..16].copy_from_slice(&[3, 3, 3, 3, 5, 5, 5, 5, 0x53, 0x53, 0x53, 0x53]);
                }
                fd.write_all(&blk).unwrap();
            }
            drop(fd);
            (pd, guard)
        };

        // Meta-style uniform Q4_K DFlash -> Q4Tc fast path (`Ok(true)`).
        {
            let (path, _guard) = write_q4k_dflash("uniform", 16, false, false);
            let g = GgufFile::open(&path, false).unwrap();
            assert!(
                validate_dflash_q4k_compat(&g).unwrap(),
                "uniform Meta-style DFlash Q4_K must select the Q4Tc fast path"
            );
        }

        // ISTA-style standard non-uniform Q4_K DFlash -> MixedMatrix IQ path (`Ok(false)`).
        {
            let (path, _guard) = write_q4k_dflash("nonuniform", 16, true, false);
            let g = GgufFile::open(&path, false).unwrap();
            assert!(
                !validate_dflash_q4k_compat(&g).unwrap(),
                "standard non-uniform ISTA-style DFlash Q4_K must be accepted via MixedMatrix IQ path"
            );
        }

        // Corrupt non-finite header must fail loudly.
        {
            let (path, _guard) = write_q4k_dflash("nan", 16, false, true);
            let g = GgufFile::open(&path, false).unwrap();
            assert!(validate_dflash_q4k_compat(&g).is_err());
        }

        // Malformed Q4_K shape (rows=1 is not a multiple of 16) must fail loudly, even if non-uniform.
        {
            let (path, _guard) = write_q4k_dflash("badshape", 1, true, false);
            let g = GgufFile::open(&path, false).unwrap();
            assert!(validate_dflash_q4k_compat(&g).is_err());
        }
    }

    #[test]
    fn token_embd_generic_blockkind_dequant_to_bf16_matches_reference() {
        // BF16 (raw_type=30) is copied as-is; every quantized GGUF type with
        // a MixedIq BlockKind (notably IQ4_XS raw_type=23) must decode through
        // dequantize_row_ref into BF16 with exact bit parity per row.
        assert_eq!(token_embd_kind(30).unwrap(), None);
        assert_eq!(token_embd_kind(23).unwrap(), Some(BlockKind::Iq4Xs));
        assert_eq!(token_embd_kind(18).unwrap(), Some(BlockKind::Iq3Xxs));
        for bad in [0u32, 1, 2, 3, 13, 14, 306] {
            let err = token_embd_kind(bad).unwrap_err().to_string();
            assert!(
                err.contains("token_embd.weight"),
                "bad raw_type {} error must name token_embd.weight: {}",
                bad,
                err
            );
        }

        assert!(matrix_2d_dims_ok(&[256, 16], 256, 16));
        assert!(matrix_2d_dims_ok(&[256, 16, 1, 1], 256, 16));
        assert!(!matrix_2d_dims_ok(&[128, 16], 256, 16));
        assert!(!matrix_2d_dims_ok(&[256, 8], 256, 16));
        assert!(!matrix_2d_dims_ok(&[256, 16, 2], 256, 16));
        assert!(!matrix_2d_dims_ok(&[256], 256, 16));

        let n_vocab = 16usize;
        let n_embd = 256usize;
        for kind in BlockKind::ALL {
            let raw = make_valid_synthetic_tile_bytes(kind, 4242);
            let row_raw = (n_embd / IQ_GROUP) * kind.native_bytes_per_256();
            assert_eq!(raw.len(), n_vocab * row_raw, "{} fixture size", kind.name());
            let mut dst = vec![0u8; n_vocab * n_embd * 2];
            dequantize_token_embd_to_bf16(kind, &raw, n_vocab, n_embd, &mut dst)
                .unwrap_or_else(|e| panic!("{} dequant failed: {}", kind.name(), e));
            for r in 0..n_vocab {
                let mut ref_row = vec![0f32; n_embd];
                dequantize_row_ref(kind, &raw[r * row_raw..(r + 1) * row_raw], &mut ref_row)
                    .unwrap();
                for (j, ref_val) in ref_row.iter().enumerate().take(n_embd) {
                    let off = (r * n_embd + j) * 2;
                    let got = u16::from_le_bytes([dst[off], dst[off + 1]]);
                    let want = bf16::from_f32(*ref_val).to_bits();
                    assert_eq!(
                        got, want,
                        "{} row {} col {} BF16 mismatch: got 0x{:04x} want 0x{:04x}",
                        kind.name(),
                        r,
                        j,
                        got,
                        want
                    );
                }
            }
            // Byte-length and dimension rejection for the same kind.
            let mut dst = vec![0u8; n_vocab * n_embd * 2];
            assert!(dequantize_token_embd_to_bf16(kind, &raw[..raw.len() - 1], n_vocab, n_embd, &mut dst)
                .unwrap_err()
                .to_string()
                .contains("raw byte length"));
            let short_dst = dst.len() - 2;
            assert!(dequantize_token_embd_to_bf16(kind, &raw, n_vocab, n_embd, &mut dst[..short_dst])
                .unwrap_err()
                .to_string()
                .contains("BF16 buffer byte length"));
            assert!(dequantize_token_embd_to_bf16(kind, &raw, n_vocab, 255, &mut dst)
                .unwrap_err()
                .to_string()
                .contains("not a multiple"));
            assert!(dequantize_token_embd_to_bf16(kind, &raw, 0, n_embd, &mut dst)
                .unwrap_err()
                .to_string()
                .contains("invalid token_embd.weight dimensions"));
        }
    }

    #[test]
    fn inspect_mixed_gguf_header_counts_transcode_and_iq4xs_raw_types() {
        let mut p = std::env::temp_dir();
        p.push(format!("glimmer_iq_head_types_{}.gguf", std::process::id()));
        struct Guard(std::path::PathBuf);
        impl Drop for Guard {
            fn drop(&mut self) {
                let _ = std::fs::remove_file(&self.0);
            }
        }
        let _g = Guard(p.clone());

        let tensors: [(&str, u32, Vec<u64>, u64); 4] = [
            ("token_embd.weight", 23, vec![256, 16, 1, 1], 0),
            ("output.weight", 12, vec![256, 16], 2176),
            ("blk.0.attn_k.weight", 13, vec![256, 16], 4480),
            ("blk.0.attn_v.weight", 14, vec![256, 16], 7296),
        ];
        let mut hdr = Vec::new();
        hdr.extend_from_slice(b"GGUF");
        hdr.extend_from_slice(&3u32.to_le_bytes());
        hdr.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        hdr.extend_from_slice(&0u64.to_le_bytes());
        for (name, rt, dims, off) in &tensors {
            hdr.extend_from_slice(&(name.len() as u64).to_le_bytes());
            hdr.extend_from_slice(name.as_bytes());
            hdr.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for d in dims {
                hdr.extend_from_slice(&d.to_le_bytes());
            }
            hdr.extend_from_slice(&rt.to_le_bytes());
            hdr.extend_from_slice(&off.to_le_bytes());
        }
        while hdr.len() % 32 != 0 {
            hdr.push(0);
        }
        let data_offset = hdr.len();
        let mut f = std::fs::File::create(&p).unwrap();
        f.write_all(&hdr).unwrap();
        drop(f);

        let (gf, sum) = inspect_mixed_gguf_header(&p).unwrap();
        assert_eq!(gf.tensors["token_embd.weight"].raw_type, 23);
        assert_eq!(sum.n_tensors, 4);
        assert_eq!(sum.data_offset, data_offset);
        let count_of = |rt: u32| {
            let e = sum.type_counts.iter().find(|e| e.0 == rt).unwrap();
            (e.1, e.2)
        };
        assert_eq!(count_of(23), (1, 16 * 136));
        assert_eq!(count_of(12), (1, 16 * 144));
        assert_eq!(count_of(13), (1, 16 * 176));
        assert_eq!(count_of(14), (1, 16 * 210));
        assert_eq!(sum.host_embd_bytes, 16 * 136);
        assert_eq!(
            sum.gpu_weight_bytes,
            16 * (144 + 176 + 210)
        );
        // Types absent from this synthetic file stay present with zero counts.
        assert_eq!(count_of(8), (0, 0));
        assert_eq!(count_of(30), (0, 0));
    }

    #[test]
    fn q4k_bytes_is_uniform_checks_every_block() {
        let make_block = |nonuniform: bool| -> Vec<u8> {
            let mut blk = vec![0u8; 144];
            blk[0..2].copy_from_slice(&f16::from_f32(0.0625).to_le_bytes());
            blk[2..4].copy_from_slice(&f16::from_f32(0.015625).to_le_bytes());
            if nonuniform {
                blk[4..16].copy_from_slice(&[3, 19, 41, 63, 5, 22, 44, 60, 0x3A, 0x71, 0xC5, 0x9E]);
            } else {
                blk[4..16].copy_from_slice(&[3, 3, 3, 3, 5, 5, 5, 5, 0x53, 0x53, 0x53, 0x53]);
            }
            blk
        };
        // 3000 blocks: a 1024-sample stride (step 2) checks only even
        // indices plus the last block, so a non-uniform block at odd index
        // 2997 would slip through sampling; exhaustive check must catch it.
        let mut uniform_bytes = Vec::with_capacity(3000 * 144);
        for _ in 0..3000 {
            uniform_bytes.extend_from_slice(&make_block(false));
        }
        assert!(crate::iq::q4k_bytes_is_uniform("t.weight", &uniform_bytes).unwrap());
        let mut odd_bytes = uniform_bytes.clone();
        odd_bytes[2997 * 144..2998 * 144].copy_from_slice(&make_block(true));
        assert!(!crate::iq::q4k_bytes_is_uniform("t.weight", &odd_bytes).unwrap());
        let mut first_bytes = uniform_bytes.clone();
        first_bytes[..144].copy_from_slice(&make_block(true));
        assert!(!crate::iq::q4k_bytes_is_uniform("t.weight", &first_bytes).unwrap());
        let mut nan_bytes = uniform_bytes;
        nan_bytes[10 * 144..10 * 144 + 2].copy_from_slice(&0x7C00u16.to_le_bytes());
        assert!(crate::iq::q4k_bytes_is_uniform("t.weight", &nan_bytes).is_err());
        assert!(crate::iq::q4k_bytes_is_uniform("t.weight", &[0u8; 10]).is_err());
    }
