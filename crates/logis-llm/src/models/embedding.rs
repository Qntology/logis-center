//! Unified `google/embeddinggemma-2` (768d, MRL 256d, 8,192 tokens) text embedder
//! backed directly by `lv-core::gemma_embed::GemmaEmbedder` (Slot 0 host mmap + Slot T 3-Way relay).

use anyhow::Result;
use candle_core::{DType, Device};
use lv_core::quant::{Kernel, QuantEncoder, QuantRecipe, TowerQuantPlan};
use std::path::{Path, PathBuf};
use std::sync::Arc;

pub mod calibration;
pub mod text_cache;
mod batched;
pub use batched::{BatchOpts, BatchRunStats};
#[cfg(feature = "vulkan")]
pub use batched::vulkan_exec_mode;

pub use logis_schema::embed_space::{
    calibrate_cos, cls_to_legacy_knots, forward_mode, interp_knots, ForwardMode,
    CLS_TO_LEGACY_COS, EMBED_DIM, EMBED_FORWARD_ENV, EMBED_MODEL_DIR_NAME, EMBED_MODEL_ID,
    EMBED_SPACE_TAG, MRL_DICT_DIM, VISION_EMBED_DIM,
};
pub use lv_core::gemma_embed::{
    dot_unit_fast, select_perforated_document_text, truncate_mrl_256, with_prompt,
    with_prompt_titled, EmbedIntent, EmbedMode, GemmaEmbedder, GemmaLoadOptions, GemmaPart, Role,
    SwitchingPolicy, MAX_INPUT_TOKENS, MRL_256_DIM, TEXT_VOCAB_SIZE, WEIGHTS_FILE,
};
pub use premium_discount_distill::mrl::reject_f16_embedding_dtype;
pub use premium_discount_distill::role::EmbedRoleId;

/// Explicitly rejects `DType::F16` to prevent activation overflow in `google/embeddinggemma-2`
/// (requires `F32` on CPU or `BF16`/`F32` on GPU).
pub fn validate_embedding_dtype(dtype: DType) -> Result<()> {
    match dtype {
        DType::F16 => reject_f16_embedding_dtype("f16"),
        DType::BF16 => reject_f16_embedding_dtype("bf16"),
        DType::F32 => reject_f16_embedding_dtype("f32"),
        other => reject_f16_embedding_dtype(&format!("{other:?}")),
    }
}

static EMBED_BATCHED_ENV: once_cell::sync::Lazy<Option<bool>> = once_cell::sync::Lazy::new(|| {
    let v = std::env::var("LOGIS_EMBED_BATCHED").ok().map(|v| v.trim() != "0");
    println!(
        "[EMBED-BATCHED] LOGIS_EMBED_BATCHED -> {}",
        match v {
            None => "default (ON)",
            Some(true) => "ON",
            Some(false) => "OFF",
        }
    );
    v
});

pub fn batched_enabled(_device: &Device) -> bool {
    EMBED_BATCHED_ENV.unwrap_or(true)
}

/// Selects safe `GemmaLoadOptions` for `google/embeddinggemma-2`:
/// - CPU: `PackedQ8W` (`NR = 32`) + `EMBED-CPU-PAR` + `StrictThreeWay`
/// - GPU: `tiered_text_pyramid` with `Kernel::Dequant` (BF16/F32 activations + F32 GEMM accumulation, NO W8A8/FP16)
pub fn default_load_options(device: &Device) -> GemmaLoadOptions {
    if device.is_cpu() {
        let mut opts = GemmaLoadOptions::cpu_packed();
        opts.vision_quant = Some(TowerQuantPlan::vision_q8_0());
        opts.audio_quant = Some(TowerQuantPlan::audio_tiered());
        opts.load_vision_on_init = false;
        opts.load_audio_on_init = false;
        opts
    } else {
        GemmaLoadOptions {
            quant: QuantRecipe::tiered_text_pyramid(),
            kernel: Kernel::Dequant,
            encoder: QuantEncoder::CandleFast,
            tower_bits: None,
            vision_quant: Some(TowerQuantPlan::vision_tiered()),
            audio_quant: Some(TowerQuantPlan::audio_tiered()),
            load_vision_on_init: false,
            load_audio_on_init: false,
            switching: SwitchingPolicy::StrictThreeWay,
        }
    }
}

pub struct EmbeddingModel {
    inner: Arc<GemmaEmbedder>,
    device: Device,
    model_dir: PathBuf,
}

impl EmbeddingModel {
    pub fn new<P: AsRef<Path>>(model_path: P) -> Result<Self> {
        Self::new_with_device(model_path, &Device::Cpu)
    }

    pub fn new_with_device<P: AsRef<Path>>(model_path: P, device: &Device) -> Result<Self> {
        Self::new_with_device_and_mode(model_path, device, forward_mode())
    }

    pub fn new_with_device_and_mode<P: AsRef<Path>>(
        model_path: P,
        device: &Device,
        _mode: ForwardMode,
    ) -> Result<Self> {
        let model_dir = model_path.as_ref().to_path_buf();
        let t0 = std::time::Instant::now();
        println!(
            "[EmbeddingModel] Loading google/embeddinggemma-2 (768d) on {:?} (dir={:?})...",
            device, model_dir
        );

        let vram_snap_before = crate::utils::device_utils::device_vram_snapshot(device);
        let opts = default_load_options(device);
        let inner = Arc::new(GemmaEmbedder::load_with_on(&model_dir, opts, device.clone())?);
        let _ = device.synchronize();
        let vram_snap_after = crate::utils::device_utils::device_vram_snapshot(device);

        let dtype = if device.is_cpu() { DType::F32 } else { DType::BF16 };
        validate_embedding_dtype(dtype)?;
        let table_mode = inner.token_table_mode();
        let weights_path = lv_core::gemma_embed::weights_file(&model_dir)
            .unwrap_or_else(|| model_dir.join(WEIGHTS_FILE));

        println!(
            "[EMBED-LOAD] model={} dim={} table={} load_ms={:.0}",
            EMBED_MODEL_ID,
            inner.output_dim(),
            table_mode,
            t0.elapsed().as_secs_f64() * 1e3
        );

        if logis_schema::reflection::ReflectionLogMode::from_env()
            != logis_schema::reflection::ReflectionLogMode::Off
        {
            let rec = logis_schema::reflection::ReflectionRecord {
                ts_ms: logis_schema::reflection::current_ts_ms(),
                run_id: logis_schema::reflection::current_run_id(),
                task_id: "embedding".into(),
                git_rev: option_env!("LOGIS_GIT_REV").unwrap_or("dev").into(),
                build_profile: logis_schema::reflection::build_profile_label(),
                features: Vec::new(),
                backend: text_cache::device_class(device).into(),
                device_name: format!("{:?}", device),
                artifact: logis_schema::reflection::ArtifactReflection {
                    slot: "embeddinggemma_2".into(),
                    bytes: std::fs::metadata(&weights_path).map(|m| m.len()).unwrap_or(0),
                    sha256_16: String::new(),
                    recipe: format!("{dtype:?}"),
                    vocab_v: TEXT_VOCAB_SIZE as u32,
                    artifact_k: TEXT_VOCAB_SIZE as u32,
                    plan_sha256: None,
                    space_tag: Some(EMBED_SPACE_TAG.into()),
                },
                load: Some(logis_schema::reflection::LoadReflection {
                    load_ms: t0.elapsed().as_secs_f32() * 1e3,
                    vram_before_mb: vram_snap_before.map_or(0.0, |s| s.resident_used_mb_f32()),
                    vram_after_mb: vram_snap_after.map_or(0.0, |s| s.resident_used_mb_f32()),
                    table_mode: table_mode.into(),
                    resident_table_mb: 0.0,
                    mapped_table_mb: 256.0,
                    env_overrides: Vec::new(),
                    accel_fallbacks: crate::models::common::accel_check::recorded_fallbacks(device),
                    route_block_reason: None,
                }),
                exec: None,
            };
            logis_schema::reflection::record(&rec);
        }

        text_cache::refresh_fingerprint(&model_dir, text_cache::device_class(device));

        Ok(Self {
            inner,
            device: device.clone(),
            model_dir,
        })
    }

    /// Explicit deterministic 768d embedder for weight-free unit and integration tests.
    pub fn deterministic_for_tests(seed: u64) -> Self {
        Self {
            inner: Arc::new(GemmaEmbedder::deterministic_for_tests(seed)),
            device: Device::Cpu,
            model_dir: PathBuf::from("deterministic-768"),
        }
    }

    pub fn embedder(&self) -> &Arc<GemmaEmbedder> {
        &self.inner
    }

    pub fn model_dir(&self) -> &Path {
        &self.model_dir
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    pub fn forward_mode(&self) -> ForwardMode {
        forward_mode()
    }

    pub fn batched_enabled(&self) -> bool {
        batched_enabled(&self.device)
    }

    pub fn batch_opts(&self) -> BatchOpts {
        BatchOpts::for_device(&self.device)
    }

    pub fn release_all_slots(&self) {
        self.inner.release_all_slots_for_hold_gate();
    }

    pub fn active_slots(&self) -> (bool, bool, bool) {
        self.inner.active_slots()
    }

    pub fn token_len(&self, text: &str) -> Result<usize> {
        self.inner.token_count(text)
    }

    fn bound_prompt_tokens(&self, formatted: String) -> String {
        // Keep well inside embeddinggemma-2 8,192-token window if an oversized page arrives.
        let tok_est = self.inner.token_count(&formatted).unwrap_or(0);
        if tok_est + 16 <= MAX_INPUT_TOKENS {
            return formatted;
        }
        let ratio = ((MAX_INPUT_TOKENS - 64) as f32 / (tok_est.max(1) as f32)).clamp(0.15, 0.90);
        let perf = select_perforated_document_text(&formatted, ratio);
        if self.inner.token_count(&perf).unwrap_or(usize::MAX) + 8 <= MAX_INPUT_TOKENS {
            return perf;
        }
        // Final deterministic UTF-8 char guard when unbreakable strings exceed 8k tokens.
        perf.chars().take(MAX_INPUT_TOKENS * 3).collect()
    }

    pub fn embed_with_role(&self, role: Role, text: &str) -> Result<Vec<f32>> {
        if text.trim().is_empty() {
            return Ok(vec![0.0; EMBED_DIM]);
        }
        let prompt = self.bound_prompt_tokens(with_prompt(role, text));
        self.inner.embed_text(&prompt)
    }

    /// Role-isolated 256D MRL projection + F64 L2 renormalization (`vec![0.0; 256]` on empty input).
    pub fn embed_with_role_mrl_256(&self, role: Role, text: &str) -> Result<Vec<f32>> {
        if text.trim().is_empty() {
            return Ok(vec![0.0; MRL_256_DIM]);
        }
        let full = self.embed_with_role(role, text)?;
        truncate_mrl_256(&full)
    }

    /// Symmetric (`Role::Similarity`) 256D MRL embedding.
    pub fn embed_mrl_256(&self, text: &str) -> Result<Vec<f32>> {
        self.embed_with_role_mrl_256(Role::Similarity, text)
    }

    /// Batched Role-isolated 256D MRL embeddings (keeps zero rows on blank inputs).
    pub fn embed_many_with_role_mrl_256(&self, role: Role, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        let full = self.embed_many_with_role(role, texts)?;
        full.into_iter()
            .map(|v| {
                if v.iter().all(|&x| x == 0.0) {
                    Ok(vec![0.0; MRL_256_DIM])
                } else {
                    truncate_mrl_256(&v)
                }
            })
            .collect()
    }

    pub fn embed_document(&self, title: Option<&str>, body: &str) -> Result<Vec<f32>> {
        if body.trim().is_empty() && title.is_none_or(|t| t.trim().is_empty()) {
            return Ok(vec![0.0; EMBED_DIM]);
        }
        let prompt = self.bound_prompt_tokens(with_prompt_titled(Role::Document, title, body));
        self.inner.embed_text(&prompt)
    }

    pub fn embed_many_with_role(&self, role: Role, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        let formatted: Vec<Option<String>> = texts
            .iter()
            .map(|t| {
                if t.trim().is_empty() {
                    None
                } else {
                    Some(self.bound_prompt_tokens(with_prompt(role, t)))
                }
            })
            .collect();
        self.embed_formatted_batch(&formatted)
    }

    pub fn embed_documents_many(&self, docs: &[(Option<String>, String)]) -> Result<Vec<Vec<f32>>> {
        if docs.is_empty() {
            return Ok(Vec::new());
        }
        let formatted: Vec<Option<String>> = docs
            .iter()
            .map(|(title, body)| {
                if body.trim().is_empty() && title.as_deref().is_none_or(|t| t.trim().is_empty()) {
                    None
                } else {
                    Some(self.bound_prompt_tokens(with_prompt_titled(
                        Role::Document,
                        title.as_deref(),
                        body,
                    )))
                }
            })
            .collect();
        self.embed_formatted_batch(&formatted)
    }

    fn embed_formatted_batch(&self, formatted: &[Option<String>]) -> Result<Vec<Vec<f32>>> {
        let mut out = vec![vec![0.0; EMBED_DIM]; formatted.len()];
        let mut non_empty_idx = Vec::with_capacity(formatted.len());
        let mut non_empty_strs = Vec::with_capacity(formatted.len());
        for (i, f) in formatted.iter().enumerate() {
            if let Some(s) = f {
                non_empty_idx.push(i);
                non_empty_strs.push(s.as_str());
            }
        }
        if non_empty_strs.is_empty() {
            return Ok(out);
        }
        let single_parts: Vec<[GemmaPart<'_>; 1]> =
            non_empty_strs.iter().map(|&s| [GemmaPart::Text(s)]).collect();
        let part_slices: Vec<&[GemmaPart<'_>]> =
            single_parts.iter().map(|arr| arr.as_slice()).collect();
        let vecs = self
            .inner
            .embed_batch_parts(&part_slices, EmbedMode::CanonicalFull, None)?;
        for (dst_idx, v) in non_empty_idx.into_iter().zip(vecs.into_iter()) {
            out[dst_idx] = v;
        }
        Ok(out)
    }

    /// Default symmetric embedding (`Role::Similarity`) for label/bias/dedup comparisons.
    pub fn embed(&self, text: &str) -> Result<Vec<f32>> {
        self.embed_with_role(Role::Similarity, text)
    }

    pub fn embed_batch(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        self.embed_many_with_role(Role::Similarity, texts)
    }

    pub fn embed_many(&self, texts: &[String], _opts: &BatchOpts) -> Result<Vec<Vec<f32>>> {
        self.embed_many_with_role(Role::Similarity, texts)
    }

    pub fn embed_many_with_stats(
        &self,
        texts: &[String],
        opts: &BatchOpts,
    ) -> Result<(Vec<Vec<f32>>, BatchRunStats)> {
        let vecs = self.embed_many_with_role(Role::Similarity, texts)?;
        let real_tokens: usize = texts
            .iter()
            .filter_map(|t| self.inner.token_count(t).ok())
            .sum();
        let stats = BatchRunStats {
            texts: texts.len(),
            seqs: texts.len(),
            micro_batches: texts.len().div_ceil(opts.max_rows.max(1)),
            padded_batches: 0,
            real_tokens,
            computed_tokens: real_tokens,
        };
        Ok((vecs, stats))
    }

    pub fn record_unit_activation(free_before_mb: u64, free_after_mb: u64, threads: usize) {
        if threads == 0 || free_before_mb <= free_after_mb {
            return;
        }
        let unit = ((free_before_mb - free_after_mb) / threads as u64).max(1);
        let prev = EMBED_UNIT_ACTIVATION_MB.load(std::sync::atomic::Ordering::SeqCst);
        if unit > prev {
            EMBED_UNIT_ACTIVATION_MB.store(unit, std::sync::atomic::Ordering::SeqCst);
        }
    }

    pub fn last_thread_count(&self, len: usize) -> usize {
        if self.device.is_cpu() || len == 0 {
            1
        } else {
            len.min(3)
        }
    }
}

static EMBED_UNIT_ACTIVATION_MB: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

#[cfg(test)]
mod space_tests {
    use super::*;

    #[test]
    fn gemma2_space_contract_and_identity_calibration() {
        assert_eq!(EMBED_DIM, 768);
        assert_eq!(VISION_EMBED_DIM, 768);
        assert_eq!(MRL_DICT_DIM, 256);
        assert_eq!(MAX_INPUT_TOKENS, 8192);
        assert_eq!(ForwardMode::from_env_value(None).space_tag(), "gemma2-distill-768-v1");
        assert_eq!(ForwardMode::from_env_value(Some("legacy")).space_tag(), "gemma2-distill-768-v1");
        for raw in [-1.0f32, -0.3, 0.0, 0.25, 0.72, 1.0] {
            assert_eq!(calibrate_cos(raw).to_bits(), raw.to_bits());
        }
    }

    #[test]
    fn deterministic_role_embeddings_preserve_768_dim_and_role_separation() {
        let model = EmbeddingModel::deterministic_for_tests(42);
        let q = model.embed_with_role(Role::Query, "HS-8471.30 invoice").unwrap();
        let d = model.embed_document(Some("Commercial Invoice"), "HS-8471.30 invoice").unwrap();
        let s = model.embed("HS-8471.30 invoice").unwrap();
        assert_eq!(q.len(), 768);
        assert_eq!(d.len(), 768);
        assert_eq!(s.len(), 768);
        assert_ne!(q, d);
        assert_ne!(q, s);

        let batch = model
            .embed_many_with_role(
                Role::Similarity,
                &["HS-8471.30 invoice".into(), "B/L No.".into()],
            )
            .unwrap();
        assert_eq!(batch.len(), 2);
        assert_eq!(batch[0], s);
    }

    #[test]
    fn deterministic_256d_mrl_embeddings_norm_and_dot_parity() {
        assert_eq!(MRL_256_DIM, MRL_DICT_DIM);
        assert_eq!(MRL_256_DIM, 256);
        let model = EmbeddingModel::deterministic_for_tests(42);
        let q = model.embed_with_role_mrl_256(Role::Query, "HS-8471.30 invoice").unwrap();
        let d = model.embed_with_role_mrl_256(Role::Document, "HS-8471.30 invoice").unwrap();
        let s = model.embed_mrl_256("HS-8471.30 invoice").unwrap();
        assert_eq!(q.len(), 256);
        assert_eq!(d.len(), 256);
        assert_eq!(s.len(), 256);
        assert_ne!(q, d);
        assert_ne!(q, s);
        for v in [&q, &d, &s] {
            let norm: f64 = v.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt();
            assert!((norm - 1.0).abs() < 1e-6, "256d norm drifted: {norm}");
        }
        let blank = model.embed_with_role_mrl_256(Role::Query, "   ").unwrap();
        assert_eq!(blank.len(), 256);
        assert!(blank.iter().all(|&x| x == 0.0));

        let inputs = vec![
            "HS-8471.30 invoice".to_string(),
            "".to_string(),
            "B/L No.".to_string(),
        ];
        let batch = model.embed_many_with_role_mrl_256(Role::Similarity, &inputs).unwrap();
        assert_eq!(batch.len(), 3);
        assert_eq!(batch[0], s);
        assert!(batch[1].iter().all(|&x| x == 0.0));
        assert!((dot_unit_fast(&q, &q) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn f16_dtype_is_explicitly_rejected_for_embeddinggemma2() {
        assert!(validate_embedding_dtype(DType::F16).is_err());
        assert!(validate_embedding_dtype(DType::BF16).is_ok());
        assert!(validate_embedding_dtype(DType::F32).is_ok());
    }
}
