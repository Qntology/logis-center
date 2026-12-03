pub mod layout_cache;
pub mod legibility;
pub mod nms_arena;
pub mod phrase_cache;
pub mod value_grounding;
pub mod vision_crop;
pub mod vision_encoder;

use candle_core::{DType, Device};
use candle_nn::VarBuilder;
use lv_core::gemma_embed::{weights_file, GemmaEmbedder, OUTPUT_DIM};
use lv_core::gemma_vision::{
    GemmaTowerProbe, VisionTower, IMAGE_MAX_SOFT_TOKENS, PATCH_SIZE, SOFT_TOKEN_DIM,
};
use lv_core::quant::{Kernel, TowerQuant, TowerQuantPlan};
use premium_discount_distill::heads::candle_runtime::GemmaDensePatchHead;
use premium_discount_distill::heads::DensePatchHeadConfig;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

pub const DENSE_HEAD_FILE: &str = "gemma_dense_patch_head.safetensors";
const EMBED_PROJECTION: &str = "language_model.embedding_projection.weight";

#[derive(Debug, Clone, Copy)]
pub struct DocVisionConfig {
    pub hidden_size: usize,
    pub patch_size: usize,
    pub max_num_patches: usize,
}

impl Default for DocVisionConfig {
    fn default() -> Self {
        Self {
            hidden_size: OUTPUT_DIM,
            patch_size: PATCH_SIZE,
            max_num_patches: IMAGE_MAX_SOFT_TOKENS,
        }
    }
}

/// Optional Option-A zero-shot fallback when `gemma_dense_patch_head.safetensors` is absent.
pub struct OptionAFallback {
    pub tower: VisionTower,
    pub probe: GemmaTowerProbe,
}

/// Unified `google/embeddinggemma-2` document vision model backed by `lv-core::gemma_embed::GemmaEmbedder`
/// (`Slot V` fast-path with optional distilled `GemmaDensePatchHead` or Option-A `GemmaTowerProbe`).
pub struct DocVisionModel {
    pub embedder: Arc<GemmaEmbedder>,
    pub dense_head: Option<Arc<GemmaDensePatchHead>>,
    pub option_a_fallback: Mutex<Option<OptionAFallback>>,
    pub model_dir: Option<PathBuf>,
    pub device: Device,
    pub config: DocVisionConfig,
}

impl DocVisionModel {
    pub fn from_embedder(
        embedder: Arc<GemmaEmbedder>,
        model_dir: &Path,
        device: Device,
    ) -> anyhow::Result<Self> {
        let head_path = model_dir.join(DENSE_HEAD_FILE);
        let dense_head = if head_path.exists() {
            let vb = unsafe { VarBuilder::from_mmaped_safetensors(&[head_path], DType::F32, &device)? };
            let head = GemmaDensePatchHead::from_vb(&vb, DensePatchHeadConfig::default())?;
            println!("[DOC-VISION] Loaded distilled gemma_dense_patch_head (768d Option B).");
            Some(Arc::new(head))
        } else {
            println!("[DOC-VISION] gemma_dense_patch_head.safetensors not found; using Option A probe fallback.");
            None
        };
        Ok(Self {
            embedder,
            dense_head,
            option_a_fallback: Mutex::new(None),
            model_dir: Some(model_dir.to_path_buf()),
            device,
            config: DocVisionConfig::default(),
        })
    }

    pub fn deterministic_for_tests(seed: u64) -> Self {
        Self {
            embedder: Arc::new(GemmaEmbedder::deterministic_for_tests(seed)),
            dense_head: None,
            option_a_fallback: Mutex::new(None),
            model_dir: None,
            device: Device::Cpu,
            config: DocVisionConfig::default(),
        }
    }

    pub fn synthetic_with_head(
        embedder: Arc<GemmaEmbedder>,
        head: Arc<GemmaDensePatchHead>,
        device: Device,
    ) -> Self {
        Self {
            embedder,
            dense_head: Some(head),
            option_a_fallback: Mutex::new(None),
            model_dir: None,
            device,
            config: DocVisionConfig::default(),
        }
    }

    pub fn is_deterministic(&self) -> bool {
        self.model_dir.is_none()
    }

    /// Loads or returns cached Option A `VisionTower + GemmaTowerProbe` when real weights lack a dense head.
    pub fn ensure_option_a(&self) -> anyhow::Result<()> {
        let mut guard = self.option_a_fallback.lock().unwrap_or_else(|p| p.into_inner());
        if guard.is_some() {
            return Ok(());
        }
        let dir = self
            .model_dir
            .as_deref()
            .ok_or_else(|| anyhow::anyhow!("Option A fallback requires a real model directory"))?;
        let weights = weights_file(dir)
            .ok_or_else(|| anyhow::anyhow!("Missing google/embeddinggemma-2 weights in {}", dir.display()))?;
        let vb = unsafe { VarBuilder::from_mmaped_safetensors(&[weights], DType::F32, &self.device)? };
        let plan = if self.device.is_cpu() {
            TowerQuantPlan::vision_q8_0()
        } else {
            TowerQuantPlan::vision_tiered()
        };
        let kernel = Kernel::for_device(&self.device);
        let tower = VisionTower::load_with(&vb, &self.device, TowerQuant::from_plan(&plan, kernel, None))?;
        let proj = vb
            .get((OUTPUT_DIM, SOFT_TOKEN_DIM), EMBED_PROJECTION)?
            .to_dtype(DType::F32)?;
        let probe = GemmaTowerProbe::new(proj)?;
        *guard = Some(OptionAFallback { tower, probe });
        Ok(())
    }

    pub fn detach_vision(&self) {
        if let Ok(mut g) = self.option_a_fallback.lock() {
            *g = None;
        }
        self.embedder.release_all_slots_for_hold_gate();
    }
}

/// Registered with `logis_sds::set_vision_precision` to tag vision SDS ledgers by active precision.
pub fn quant_fingerprint_suffix() -> Option<String> {
    Some(logis_schema::embed_space::EMBED_SPACE_TAG.to_string())
}

pub fn patch_index_to_bbox(
    patch_idx: usize,
    grid_cols: usize,
    patch_size: usize,
    scale_x: f64,
    scale_y: f64,
) -> (u32, u32, u32, u32) {
    let row = patch_idx / grid_cols.max(1);
    let col = patch_idx % grid_cols.max(1);

    let x = (col as f64 * patch_size as f64 * scale_x).floor().max(0.0) as u32;
    let y = (row as f64 * patch_size as f64 * scale_y).floor().max(0.0) as u32;
    let x2 = ((col + 1) as f64 * patch_size as f64 * scale_x).ceil().max(0.0) as u32;
    let y2 = ((row + 1) as f64 * patch_size as f64 * scale_y).ceil().max(0.0) as u32;

    (x, y, x2.max(x + 1), y2.max(y + 1))
}

pub fn patches_to_bounding_box(
    patch_indices: &[usize],
    grid_cols: usize,
    patch_size: usize,
    scale_x: f64,
    scale_y: f64,
) -> Option<(u32, u32, u32, u32)> {
    if patch_indices.is_empty() || grid_cols == 0 {
        return None;
    }

    let mut x_min = u32::MAX;
    let mut y_min = u32::MAX;
    let mut x_max = 0u32;
    let mut y_max = 0u32;

    for &idx in patch_indices {
        let (px, py, px2, py2) =
            patch_index_to_bbox(idx, grid_cols, patch_size, scale_x, scale_y);
        x_min = x_min.min(px);
        y_min = y_min.min(py);
        x_max = x_max.max(px2);
        y_max = y_max.max(py2);
    }

    if x_min == u32::MAX || y_min == u32::MAX {
        return None;
    }

    Some((x_min, y_min, x_max.max(x_min + 1), y_max.max(y_min + 1)))
}
