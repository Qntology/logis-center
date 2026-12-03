// =====================================================================
// Batch execution options & Vulkan exec mode for `EmbeddingModel`
// (`google/embeddinggemma-2` Slot T microbatching lives inside `lv-core`).
// =====================================================================
use candle_core::Device;

pub use lv_core::gemma_embed::MAX_INPUT_TOKENS;

#[derive(Debug, Clone, Copy)]
pub struct BatchOpts {
    pub token_budget: usize,
    pub attn_budget: usize,
    pub max_rows: usize,
    pub exact_len_max: usize,
    pub pad_step: usize,
    pub fixed_shape: bool,
}

impl Default for BatchOpts {
    fn default() -> Self {
        let token_budget = std::env::var("LOGIS_EMBED_TOKEN_BUDGET")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .filter(|v| *v >= 64)
            .unwrap_or(1024);
        Self {
            token_budget,
            attn_budget: 1 << 19,
            max_rows: 256,
            exact_len_max: 64,
            pad_step: 32,
            fixed_shape: true,
        }
    }
}

impl BatchOpts {
    pub fn for_device(device: &Device) -> Self {
        let mut o = Self::default();
        o.fixed_shape = !(device.is_cpu() || device.is_vulkan() || device.is_metal());
        if let Ok(v) = std::env::var("LOGIS_EMBED_FIXED_SHAPE") {
            o.fixed_shape = v.trim() != "0";
        }
        if !o.fixed_shape {
            o.exact_len_max = MAX_INPUT_TOKENS;
        }
        o
    }

    pub fn rows_for(&self, len: usize) -> usize {
        let l = len.max(1);
        let by_tok = self.token_budget / l;
        let by_attn = self.attn_budget / (l * l);
        by_tok.min(by_attn).min(self.max_rows).max(1)
    }

    pub fn bucket_len(&self, len: usize) -> usize {
        if len <= self.exact_len_max {
            len
        } else {
            let step = self.pad_step.max(1);
            (((len + step - 1) / step) * step).min(MAX_INPUT_TOKENS.max(len))
        }
    }
}

#[cfg(feature = "vulkan")]
pub fn vulkan_exec_mode() -> candle_core::vulkan_backend::shaders::ExecMode {
    use candle_core::vulkan_backend::shaders::ExecMode;
    static MODE: std::sync::OnceLock<ExecMode> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        let v = std::env::var("LOGIS_EMBED_VK_MODE").unwrap_or_default();
        let m = match v.trim().to_ascii_lowercase().as_str() {
            "host" => ExecMode::Host,
            "auto" => ExecMode::Auto,
            _ => ExecMode::Gpu,
        };
        println!(
            "[EMBED-BATCHED] Vulkan batch exec mode: {:?} (LOGIS_EMBED_VK_MODE=host|gpu|auto)",
            m
        );
        m
    })
}

#[derive(Debug, Clone, Copy, Default)]
pub struct BatchRunStats {
    pub texts: usize,
    pub seqs: usize,
    pub micro_batches: usize,
    pub padded_batches: usize,
    pub real_tokens: usize,
    pub computed_tokens: usize,
}
