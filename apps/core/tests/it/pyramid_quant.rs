//! 🌟 [PYRAMID-QUANT] 원본에서 한 번 양자화하는 블록 인코더(`ggml-kquant`)와 SigLIP2 정밀도 계획 · 지문 (CPU).
//!
//! - 비트 배치: candle 의 역양자화기가 그대로 읽는가 (배치가 틀리면 수십 % 어긋납니다)
//! - 척도 탐색: 가중 최소제곱이 candle 의 `from_float` 보다 오차가 크지 않은가, 같은 입력에서 quant.py 와 같은 척도인가
//! - F16 슈퍼 척도 1 ULP 올림: 슈퍼 척도 × 단계가 가장 큰 하위 척도를 덮는가
//! - 계획 · 지문: 기본 정밀도는 예전 키, 다른 정밀도는 꼬리표가 붙는가

use candle_core::quantized::{ggml_file::qtensor_from_ggml, GgmlDType};
use candle_core::Device;
use premium_discount_quant::kquant::{encode, fit_asymmetric, fit_symmetric, importance, rel, Format};

type R = anyhow::Result<()>;

/// 결정적인 표준 정규 난수 (64비트 LCG + Box–Muller)
fn normals(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    let mut next = || {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((s >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    };
    (0..n).map(|_| ((-2.0 * next().ln()).sqrt() * (std::f64::consts::TAU * next()).cos()) as f32).collect()
}

/// 드물게 큰 값이 섞인 행 (실제 가중치처럼 꼬리가 두꺼움)
fn heavy(rows: usize, cols: usize, seed: u64) -> Vec<f32> {
    let mut xs = normals(rows * cols, seed);
    for (i, x) in xs.iter_mut().enumerate() {
        *x *= 0.02;
        if i % 97 == 0 {
            *x *= 6.0;
        }
    }
    xs
}

fn ggml(f: Format) -> GgmlDType {
    match f {
        Format::Q8_0 => GgmlDType::Q8_0,
        Format::Q6K => GgmlDType::Q6K,
        Format::Q5K => GgmlDType::Q5K,
        Format::Q4K => GgmlDType::Q4K,
        Format::F16 => GgmlDType::F16,
        Format::F32 => GgmlDType::F32,
    }
}

/// candle 의 역양자화기로 읽습니다.
fn decode(f: Format, bytes: &[u8], rows: usize, cols: usize) -> anyhow::Result<Vec<f32>> {
    let mut words = vec![0u64; bytes.len().div_ceil(8)];
    let (_, raw, _) = unsafe { words.align_to_mut::<u8>() };
    raw[..bytes.len()].copy_from_slice(bytes);
    let q = qtensor_from_ggml(ggml(f), &raw[..bytes.len()], vec![rows, cols], &Device::Cpu)?;
    Ok(q.dequantize(&Device::Cpu)?.flatten_all()?.to_vec1::<f32>()?)
}

/// candle 자신의 양자화기 (`from_float`)
fn candle_plain(xs: &[f32], f: Format) -> Vec<u8> {
    let mut q = ggml(f).cpu_zeros(xs.len());
    q.from_float(xs);
    unsafe { std::slice::from_raw_parts(q.as_ptr(), q.storage_size_in_bytes()) }.to_vec()
}

const BLOCKS: [Format; 4] = [Format::Q4K, Format::Q5K, Format::Q6K, Format::Q8_0];

#[test]
fn block_sizes_match_ggml() {
    for f in BLOCKS {
        let g = ggml(f);
        assert_eq!((f.block_size(), f.type_size()), (g.block_size(), g.type_size()), "{f:?}");
    }
}

#[test]
fn candle_reads_the_layout_and_the_search_is_not_worse_than_candle() -> R {
    let cols = 1024;
    let xs = heavy(32, cols, 7);
    let mut errs = Vec::new();
    for f in BLOCKS {
        let ours = encode(&xs, cols, f, None).map_err(anyhow::Error::msg)?;
        assert_eq!(ours.len(), xs.len() / f.block_size() * f.type_size(), "{f:?} 바이트 수");
        let mine = rel(&decode(f, &ours, 32, cols)?, &xs);
        let theirs = rel(&decode(f, &candle_plain(&xs, f), 32, cols)?, &xs);
        // 배치가 틀리면 수십 % 어긋납니다 (32 블록의 4비트 오차는 보통 9 % 안팎).
        let bound = match f {
            Format::Q4K => 0.11,
            Format::Q5K => 0.055,
            Format::Q6K => 0.03,
            _ => 0.008,
        };
        assert!(mine < bound, "{f:?} 오차 {mine}");
        assert!(mine <= theirs * 1.02, "{f:?}: 가중 최소제곱 {mine:.5}, candle {theirs:.5}");
        errs.push(mine);
    }
    assert!(errs.windows(2).all(|w| w[0] > w[1]), "비트가 많을수록 오차가 작아야 합니다: {errs:?}");
    Ok(())
}

#[test]
fn block_fits_match_quant_py() {
    // gravity_ocr/quant.py 를 같은 입력(numpy f32)에 돌린 값 (blueprint-sandbox 에서 잰 것).
    let x: Vec<f32> = (0..32).map(|i| (i as f32 * 1.3).sin() * 0.05 + if i % 7 == 0 { 0.2 } else { 0.0 }).collect();
    let mut w = [0f32; 32];
    importance(&x, None, &mut w);
    let close = |got: f32, want: f32| (got - want).abs() <= want.abs() * 2e-5;
    let (d, m) = fit_asymmetric(&x, &w, 15);
    assert!(close(d, 1.925078221e-02) && close(m, 4.800733924e-02), "q4 {d} {m}");
    let (d, m) = fit_asymmetric(&x, &w, 31);
    assert!(close(d, 9.597460739e-03) && close(m, 4.951747879e-02), "q5 {d} {m}");
    let x16: Vec<f32> = x[..16].iter().map(|v| v - 0.01).collect();
    let mut w16 = [0f32; 16];
    importance(&x16, None, &mut w16);
    assert!(close(fit_symmetric(&x16, &w16, 31, -32), 6.606251933e-03), "q6");
    // quant.py 의 q8 은 −128 까지 씁니다 (여기 Q8_0 은 GGML 처럼 −127).
    assert!(close(fit_symmetric(&x, &w, 127, -128), 1.904964098e-03), "q8");
}

#[test]
fn the_largest_sub_block_keeps_its_scale() -> R {
    // 하위 블록 하나만 20배 큰 슈퍼블록. F16 슈퍼 척도를 올림으로 저장하므로 그 블록의 정수 척도가 단계 상한(63 · 127)에서
    // 잘리지 않습니다 — 잘리면 그 블록 값이 통째로 줄어 candle 보다 크게 어긋납니다.
    let cols = 256;
    for scale in [0.0123_f32, 0.0371, 0.10007, 1.7311] {
        let mut x: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.37).sin() * scale * 0.05).collect();
        for v in x[96..128].iter_mut() {
            *v *= 20.0;
        }
        for f in [Format::Q4K, Format::Q5K, Format::Q6K] {
            let mine = decode(f, &encode(&x, cols, f, None).map_err(anyhow::Error::msg)?, 1, cols)?;
            let theirs = decode(f, &candle_plain(&x, f), 1, cols)?;
            let (a, b) = (rel(&mine[96..128], &x[96..128]), rel(&theirs[96..128], &x[96..128]));
            assert!(a <= b * 1.05 + 1e-4, "{f:?} 척도 {scale}: 큰 하위 블록 오차 {a:.5} (candle {b:.5})");
        }
    }
    Ok(())
}

#[test]
fn zero_and_constant_rows_stay_finite() -> R {
    let cols = 256;
    let mut xs = vec![0f32; cols];
    xs.extend(std::iter::repeat_n(0.03f32, cols));
    xs.extend(std::iter::repeat_n(-0.03f32, cols));
    for f in BLOCKS {
        let back = decode(f, &encode(&xs, cols, f, None).map_err(anyhow::Error::msg)?, 3, cols)?;
        assert!(back.iter().all(|v| v.is_finite()), "{f:?}");
        assert!(back[..cols].iter().all(|v| *v == 0.0), "{f:?}: 0 행은 0");
        assert!(rel(&back[cols..], &xs[cols..]) < 0.02, "{f:?}: 상수 행");
    }
    Ok(())
}

#[test]
fn misaligned_or_unknown_requests_are_refused() {
    assert!(encode(&[0.0; 200], 100, Format::Q8_0, None).is_err(), "블록 배수가 아닌 열");
    assert!(encode(&[0.0; 10], 3, Format::F32, None).is_err(), "행으로 안 나뉨");
    assert!(encode(&[0.0; 256], 256, Format::Q4K, Some(&[1.0; 10])).is_err(), "중요도 길이");
}

#[test]
fn gemma2_widths_round_trip_through_zero_padding() -> R {
    for cols in [logis_schema::embed_space::EMBED_DIM, 1152usize, 4304] {
        // Use Q8_0 for 32-aligned widths (768, 1152) and test super-block K-quants on 256-aligned 768
        let xs = heavy(4, cols, 3);
        let q_formats: &[Format] = if cols % 256 == 0 {
            &[Format::Q8_0, Format::Q6K, Format::Q4K]
        } else if cols % 32 == 0 {
            &[Format::Q8_0]
        } else {
            &[Format::F16]
        };
        for &f in q_formats {
            let bytes = encode(&xs, cols, f, None).map_err(anyhow::Error::msg)?;
            let back = decode(f, &bytes, 4, cols)?;
            assert_eq!(back.len(), xs.len());
            assert!(rel(&back, &xs) < 0.11, "{cols} {f:?}");
        }
    }
    Ok(())
}

#[test]
fn precision_tags_keep_the_default_keys_and_tell_plans_apart() {
    use logis_app::models::doc_vision::{phrase_cache::PhraseCache, quant_fingerprint_suffix};
    use logis_app::models::embedding::EmbedRoleId;

    assert_eq!(
        quant_fingerprint_suffix().as_deref(),
        Some(logis_schema::embed_space::EMBED_SPACE_TAG)
    );
    let plain = PhraseCache::key_with("Invoice No.", Some(logis_schema::embed_space::EMBED_SPACE_TAG));
    assert_eq!(plain, PhraseCache::key_of("Invoice No."));
    assert_ne!(plain, PhraseCache::key_with("Invoice No.", None));
    assert_ne!(plain, PhraseCache::key_with("Invoice No.", Some("q8-1234abcd")));
    assert_ne!(
        PhraseCache::key_with("Invoice No.", Some("q8-1234abcd")),
        PhraseCache::key_with("Invoice No.", Some("pyr-1234abcd"))
    );
    let q = PhraseCache::key_with_role("Invoice No.", EmbedRoleId::Query, None);
    let d = PhraseCache::key_with_role("Invoice No.", EmbedRoleId::Document, None);
    let s = PhraseCache::key_with_role("Invoice No.", EmbedRoleId::Similarity, None);
    assert_ne!(q, d);
    assert_ne!(q, s);
    assert_ne!(d, s);
}
