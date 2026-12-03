//! Unified `google/embeddinggemma-2` (768d, MRL 256d) embedding space contract, forward space tag,
//! and LRU cache defaults shared across `logis-schema`, `logis-sds`, `logis-pug`, `logis-llm`,
//! `logis-vision-doc`, `logis-app`, and `workers/`.

/// Unified text & vision embedding dimension (`google/embeddinggemma-2` output projection = 768d).
pub const EMBED_DIM: usize = 768;
/// Unified vision patch / pooled embedding dimension (same 768d space as text).
pub const VISION_EMBED_DIM: usize = 768;
/// Minimum Matryoshka (MRL) dimension for compact symbol/probe/fault dictionaries.
pub const MRL_DICT_DIM: usize = 256;
/// Canonical HuggingFace / Workers model ID.
pub const EMBED_MODEL_ID: &str = "google/embeddinggemma-2";
/// Canonical model folder name under `<app_dir>/models/`.
pub const EMBED_MODEL_DIR_NAME: &str = "embeddinggemma-2";
/// Canonical LanceDB / SDS / GM2P vector space tag.
pub const EMBED_SPACE_TAG: &str = "gemma2-distill-768-v1";

pub const EMBED_FORWARD_ENV_NAME: &str = "LOGIS_EMBED_FORWARD";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ForwardMode {
    /// Canonical unified `google/embeddinggemma-2` 768d isotropic space.
    Gemma2Canonical,
}

impl ForwardMode {
    pub fn from_env_value(_v: Option<&str>) -> Self {
        ForwardMode::Gemma2Canonical
    }

    /// Saved vector space tag (LanceDB `embed_space.json`, SDS ledger dir, GM2P key).
    pub fn space_tag(&self) -> &'static str {
        EMBED_SPACE_TAG
    }

    /// Cache space suffix separating `embeddinggemma-2` from legacy caches.
    pub fn tag_suffix(&self) -> Option<&'static str> {
        Some("+gemma2-768/v1")
    }

    pub fn is_exact(&self) -> bool {
        true
    }

    pub fn cls_pooling(&self) -> bool {
        false
    }
}

pub static EMBED_FORWARD_ENV: once_cell::sync::Lazy<ForwardMode> = once_cell::sync::Lazy::new(|| {
    let raw = std::env::var(EMBED_FORWARD_ENV_NAME).ok();
    let mode = ForwardMode::from_env_value(raw.as_deref());
    println!(
        "[EMBED-FORWARD] {} -> {} (google/embeddinggemma-2 768d canonical isotropic)",
        raw.as_deref().unwrap_or("default"),
        mode.space_tag()
    );
    mode
});

/// Active embedding forward mode for this process.
pub fn forward_mode() -> ForwardMode {
    *EMBED_FORWARD_ENV
}

/// Identity calibration knots for the isotropic `google/embeddinggemma-2` 768d space.
pub const CLS_TO_LEGACY_COS: [(f32, f32); 2] = [(-1.0, -1.0), (1.0, 1.0)];

/// Active cosine calibration knots (identity in 768d isotropic space).
pub fn cls_to_legacy_knots() -> &'static [(f32, f32)] {
    &CLS_TO_LEGACY_COS
}

/// Piecewise-linear knot interpolation; values outside bounds clamp, NaN/Inf pass through.
pub fn interp_knots(x: f32, knots: &[(f32, f32)]) -> f32 {
    if !x.is_finite() {
        return x;
    }
    if x <= knots[0].0 {
        return knots[0].1;
    }
    for w in knots.windows(2) {
        let ((x0, y0), (x1, y1)) = (w[0], w[1]);
        if x <= x1 {
            return y0 + (y1 - y0) * (x - x0) / (x1 - x0);
        }
    }
    knots[knots.len() - 1].1
}

/// Returns raw cosine unchanged in the isotropic `google/embeddinggemma-2` 768d space.
#[inline]
pub fn calibrate_cos(raw: f32) -> f32 {
    raw
}

/// LRU entry limit (768 x f32 = 3 KB/entry -> ~48 MB at 16,384 entries).
pub const DEFAULT_LRU_CAP: usize = 16_384;
