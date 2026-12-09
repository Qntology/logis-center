use anyhow::Result;
use candle_core::{D, IndexOp, Tensor};
use crate::utils::GpuDeviceExt;
use candle_nn::{
    Activation, BatchNorm, BatchNormConfig, Conv1d, Conv1dConfig, Conv2d, Conv2dConfig,
    ConvTranspose1d, ConvTranspose1dConfig, Embedding, LayerNorm, LayerNormConfig, Linear, Module,
    ModuleT, RmsNorm, VarBuilder, batch_norm, conv1d, conv1d_no_bias, conv2d, conv2d_no_bias,
    embedding, layer_norm, linear_b, linear_no_bias, ops::sigmoid, rms_norm,
};

pub mod gguf;
// 🌟 [TURBO-KV-BLOCK] 블록 단위 KV(Qwen3.5)용 TurboQuant 코덱과 블록 어텐션 누산기, KV 압축 형식 정책
pub mod kv_turbo;
// 🌟 [ACCEL-CHECK] GPU 가속 커널(FlashAttention / TurboQuant) 자가 검증과 실측 정확도 감시
pub mod accel_check;
pub mod prejudice;
pub mod qwen_vl_patchify;
pub mod reflection_gate;
pub mod suffix_draft;
pub mod vision_prune;
pub mod vocab_trim;

use crate::{
    position_embed::rope::{RoPE, apply_rotary_pos_emb, apply_rotary_pos_emb_roformer},
    utils::tensor_utils::{prepare_causal_attention_mask, repeat_kv},
};

#[cfg(feature = "turbo-quant")]
use candle_nn::{
    flash_attn::{FlashAttnConfig, flash_attn_bhsd},
    turbo_quant::TurboKvCache,
};

/// 🌟 [TURBO-KV] TurboKvCache 압축 버퍼가 한 번에 늘어나는 토큰 수입니다.
#[cfg(feature = "turbo-quant")]
pub const TURBO_KV_GROW_BY: usize = 1024;

/// 🌟 [TURBO-KV] KV 캐시를 TurboQuant 로 압축 보관할 수 있는 빌드·장치·설정인지.
/// `turbo-quant` feature 로 빌드되었고, GPU(CUDA / ROCm / Vulkan) 장치이며,
/// `CANDLE_TURBO_QUANT=off` 로 끄지 않았을 때만 true 입니다.
/// false 이면 각 모델은 기존 KV 경로(FP8 압축, RAM 대피 등)를 그대로 사용합니다.
pub fn turbo_kv_active(device: &candle_core::Device) -> bool {
    #[cfg(feature = "turbo-quant")]
    {
        return matches!(
            device,
            candle_core::Device::Cuda(_) | candle_core::Device::Rocm(_) | candle_core::Device::Vulkan(_)
        ) && candle_core::accel::config().turbo_quant.enabled;
    }
    #[cfg(not(feature = "turbo-quant"))]
    {
        let _ = device;
        false
    }
}

/// 🌟 [TURBO-KV] [`turbo_kv_active`] 이면서, 이 장치·head_dim 에서 GPU 자가 검증([`accel_check`])을
/// 통과했고 실측 감시가 TurboQuant 를 끄지 않았는지. 모델들은 이 함수로 압축 캐시 사용 여부를 정합니다.
pub fn turbo_kv_ready(device: &candle_core::Device, head_dim: usize) -> bool {
    turbo_kv_active(device) && accel_check::turbo_quant_ok(device, head_dim)
}

/// Checks whether `raw` contains a balanced top-level JSON object (`{...}`) or array (`[...]`)
/// after stripping optional leading whitespace and markdown code fences (` ```json ` / ` ``` `).
/// Determines the outer container by whichever of `{` or `[` appears first, tracking string
/// escapes so braces/brackets inside JSON string literals never trigger premature early-stop.
pub fn is_balanced_json_complete(raw: &str) -> bool {
    let mut s = raw.trim();
    if let Some(rest) = s.strip_prefix("```json") {
        s = rest.trim_start();
    } else if let Some(rest) = s.strip_prefix("```") {
        s = rest.trim_start();
    }
    if let Some(rest) = s.strip_suffix("```") {
        s = rest.trim_end();
    }
    let obj_at = s.find('{');
    let arr_at = s.find('[');
    let (start, open_ch, close_ch) = match (obj_at, arr_at) {
        (Some(o), Some(a)) if o < a => (o, '{', '}'),
        (Some(_), Some(a)) => (a, '[', ']'),
        (Some(o), None) => (o, '{', '}'),
        (None, Some(a)) => (a, '[', ']'),
        (None, None) => return false,
    };
    let tail = &s[start..];
    if !tail.ends_with(close_ch) {
        return false;
    }
    let mut depth = 0i32;
    let mut in_string = false;
    let mut escape = false;
    let mut started = false;
    for c in tail.chars() {
        if escape {
            escape = false;
            continue;
        }
        if in_string {
            if c == '\\' {
                escape = true;
            } else if c == '"' {
                in_string = false;
            }
            continue;
        }
        match c {
            '"' => in_string = true,
            ch if ch == open_ch => {
                depth += 1;
                started = true;
            }
            ch if ch == close_ch => {
                depth -= 1;
                if started && depth == 0 {
                    // Only complete if this closing delimiter is at the very end.
                    return true;
                }
            }
            _ => {}
        }
    }
    false
}

/// 🌟 [TURBO-KV] 이번 forward 에 압축 캐시 경로를 쓸지 (Qwen3 / QwenVL).
/// - 기본 FP8 형식: 첫 프리필 청크부터 씁니다. (과거 이력은 압축본, 현재 청크는 원본으로 계산)
/// - 4bit 등 저비트 형식: 프리필은 기존 경로로 계산하고, 디코딩(q_len == 1)부터 이력을 한 번에
///   압축 캐시로 옮깁니다. 프롬프트 표현이 저비트 오차를 레이어마다 누적하지 않도록 하기 위해서입니다.
/// - 이미 압축 캐시에 이력이 있으면 계속 씁니다.
pub fn turbo_kv_use(
    device: &candle_core::Device,
    head_dim: usize,
    q_len: usize,
    has_turbo_history: bool,
) -> bool {
    turbo_kv_ready(device, head_dim)
        && (q_len == 1 || has_turbo_history || !kv_turbo::kv_is_compact(device))
}

/// 🌟 [TURBO-KV] [`turbo_kv_step`] 결과
#[cfg(feature = "turbo-quant")]
pub struct TurboStep {
    /// 어텐션 출력 (batch, q_heads, q_len, head_dim)
    pub out: Tensor,
    /// 실측 감시가 압축 캐시를 버린 경우, 호출부가 평문 캐시로 이어 쓸 원본 전체 K/V
    pub plain_kv: Option<(Tensor, Tensor)>,
}

/// 🌟 [TURBO-KV] 한 스텝 분량의 K/V 를 TurboQuant 압축 캐시에 붙이고 어텐션을 계산합니다.
///
/// - `q`: (batch, q_heads, q_len, head_dim), `k`/`v`: (batch, kv_heads, q_len, head_dim)
/// - 출력: (batch, q_heads, q_len, head_dim)
/// - 마스크는 causal(bottom-right 정렬)로 고정됩니다. 청크 프리필(seqlen_offset > 0)도 그대로 맞습니다.
/// - 원본 전체 K/V 가 손에 있을 때(빈 캐시의 첫 채움, 또는 `prev` 평문 이력 흡수)는 원본으로
///   정확하게 계산합니다. `prev` 는 스냅샷 복원본·RAM 대피본·4bit 형식의 프리필 결과처럼 그것이
///   전체 이력인 평문 캐시이므로, 압축 캐시를 비우고 먼저 흡수한 뒤 새 토큰을 붙입니다.
/// - 이력이 압축 캐시에만 있는 청크 프리필(q_len > 1)은 압축된 이력을 풀어 원본 현재 청크와 이어 붙이고
///   타일 flash-attn 커널로 계산합니다. (기존 "FP8 이력 + 원본 현재 청크" 경로와 같은 구성)
/// - 디코딩(q_len == 1)은 압축 캐시 위에서 바로(fused) 계산합니다.
/// - [`accel_check`] 실측 감시: 원본으로 계산하는 스텝에서 같은 질의를 압축 캐시로도 계산해
///   오차를 기록하고, 비정상이면 압축 캐시를 버리고 원본 K/V 를 `plain_kv` 로 돌려줍니다.
#[cfg(feature = "turbo-quant")]
pub fn turbo_kv_step(
    cache: &mut Option<TurboKvCache>,
    prev: Option<(Tensor, Tensor)>,
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    head_dim: usize,
    scaling: f64,
) -> Result<TurboStep> {
    turbo_kv_step_with_cap(cache, prev, q, k, v, head_dim, scaling, None)
}

/// [`turbo_kv_step`] with an explicit KV-PLAN `planned_tokens` reservation (`P4-F13` / `P4-O02`)
/// and direct compressed attention for `q_len <= 4` and FP8 chunked prefill (`P4-F14` / `P4-O03`).
#[cfg(feature = "turbo-quant")]
#[allow(clippy::too_many_arguments)]
pub fn turbo_kv_step_with_cap(
    cache: &mut Option<TurboKvCache>,
    prev: Option<(Tensor, Tensor)>,
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    head_dim: usize,
    scaling: f64,
    planned_tokens: Option<usize>,
) -> Result<TurboStep> {
    let dev = k.device().clone();
    let q_len = q.dim(2)?;
    if cache.is_none() {
        let initial_cap = match planned_tokens {
            Some(p) if p > 0 => p.max(q_len),
            _ => TURBO_KV_GROW_BY.max(q_len.next_power_of_two()),
        };
        *cache = Some(TurboKvCache::with_capacity(
            &kv_turbo::kv_quant_options(),
            head_dim,
            initial_cap,
            &dev,
        )?);
    }
    let Some(c) = cache.as_mut() else {
        anyhow::bail!("turbo-kv: 캐시 초기화 실패");
    };
    let q = q.contiguous()?;
    let k = k.contiguous()?;
    let v = v.contiguous()?;
    let cfg = FlashAttnConfig::new(scaling as f32).causal();
    // 🌟 [ACCEL-CHECK] 아래에서 flash-attn 을 쓰므로 이 dtype·head_dim 의 자가 검증을 먼저 끝냅니다.
    //    (실패하면 이 백엔드의 fused flash-attn 이 꺼지고 candle 의 비융합 경로로 계산됩니다)
    let _ = accel_check::flash_attn_ok(&dev, q.dtype(), head_dim);

    // 원본 전체 K/V 가 손에 있는 경우: 평문 이력 흡수(prev) 또는 빈 캐시의 첫 채움
    let exact_full = match prev {
        Some((pk, pv)) => {
            c.reset();
            let pk = pk.to_device(&dev)?.to_dtype(k.dtype())?.contiguous()?;
            let pv = pv.to_device(&dev)?.to_dtype(v.dtype())?.contiguous()?;
            c.append(&pk, &pv)?;
            c.append(&k, &v)?;
            Some((Tensor::cat(&[&pk, &k], 2)?, Tensor::cat(&[&pv, &v], 2)?))
        }
        None if c.seq_len() == 0 => {
            c.append(&k, &v)?;
            Some((k.clone(), v.clone()))
        }
        None => None,
    };

    if let Some((full_k, full_v)) = exact_full {
        let out = flash_attn_bhsd(&q, &full_k, &full_v, &cfg)?;
        // 🌟 [ACCEL-CHECK] 실측 감시: 프리필 전체 Q 대신 말미 m=min(q_len, 4) 행만 프로브해
        //    동일한 정확도 감시를 유지하면서 프로브 연산 비용을 대폭 줄입니다.
        if accel_check::probe_wanted(&dev) {
            let label = match c.formats() {
                Some((kf, vf)) => format!("K {kf} / V {vf}"),
                None => "plain".to_string(),
            };
            let m = q_len.min(4);
            let q_probe = if m < q_len {
                q.narrow(2, q_len - m, m)?.contiguous()?
            } else {
                q.clone()
            };
            let out_probe = if m < q_len {
                out.narrow(2, q_len - m, m)?.contiguous()?
            } else {
                out.clone()
            };
            let packed = c.attention(&q_probe, &cfg)?;
            let rel = accel_check::rel_err(&packed, &out_probe)?;
            if !accel_check::record_probe(&dev, rel, &label) {
                *cache = None;
                return Ok(TurboStep { out, plain_kv: Some((full_k, full_v)) });
            }
        }
        return Ok(TurboStep { out, plain_kv: None });
    }

    // 🌟 [P1-3 / P4-F14 / P4-O03]
    // - 디코딩 및 소형 멀티토큰(q_len <= 4): 이력을 풀지 않고 압축 캐시 위에서 바로(fused) 계산합니다.
    // - FP8 청크 프리필(CUDA/ROCm): `tq_tile` 타일 압축 어텐션으로 이력을 풀거나 `Tensor::cat` 하지 않고 직접 계산합니다.
    // - 저비트(4bit) 청크 프리필 등: 현재 청크 정밀도를 보존하기 위해 과거 이력만 풀어 원본 청크와 결합합니다.
    let direct_compressed = q_len <= candle_core::accel::attention::FA_DECODE_MAX_Q
        || (!kv_turbo::kv_is_compact(&dev) && dev.is_cuda_or_rocm());
    if !direct_compressed {
        let hist = c.keys_values()?;
        c.append(&k, &v)?;
        let out = match hist {
            Some((hk, hv)) => {
                let full_k = Tensor::cat(&[&hk.to_dtype(k.dtype())?, &k], 2)?;
                let full_v = Tensor::cat(&[&hv.to_dtype(v.dtype())?, &v], 2)?;
                flash_attn_bhsd(&q, &full_k, &full_v, &cfg)?
            }
            None => flash_attn_bhsd(&q, &k, &v, &cfg)?,
        };
        return Ok(TurboStep { out, plain_kv: None });
    }

    // 압축 캐시 위에서 바로(fused / tq_tile) 계산합니다.
    c.append(&k, &v)?;
    let out = c.attention(&q, &cfg)?;
    Ok(TurboStep { out, plain_kv: None })
}

/// Part 2 (Pack D): 소형 생성 LLM CPU 패킹 GEMM + 융합 RMSNorm / SiLU·up + 스트리밍 어텐션 스위치.
/// `LOGIS_LLM_CPU_PACKED=off|0|false` 로 끌 수 있으며, CPU 장치에서 기본 활성화됩니다.
pub fn llm_cpu_packed_enabled(device: &candle_core::Device) -> bool {
    if !device.is_cpu() {
        return false;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let v = std::env::var("LOGIS_LLM_CPU_PACKED")
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase();
        !matches!(v.as_str(), "0" | "off" | "false" | "no")
    })
}

/// CPU F32 1-pass RMSNorm (단일 패스 `embed_cpu_kernels::rms_norm` 직결).
pub fn fast_cpu_rms_norm(norm: &RmsNorm, x: &Tensor, eps: f32) -> candle_core::Result<Tensor> {
    if !llm_cpu_packed_enabled(x.device()) || x.dtype() != candle_core::DType::F32 {
        if norm.weight().dtype() != x.dtype() {
            let x_w = x.to_dtype(norm.weight().dtype())?;
            return norm.forward(&x_w)?.to_dtype(x.dtype());
        }
        return norm.forward(x);
    }
    let dims = x.dims().to_vec();
    let h = *dims.last().unwrap_or(&0);
    if h == 0 {
        return norm.forward(x);
    }
    let xv = x.contiguous()?.flatten_all()?.to_vec1::<f32>()?;
    let wv = norm
        .weight()
        .to_dtype(candle_core::DType::F32)?
        .contiguous()?
        .to_vec1::<f32>()?;
    let mut out = vec![0.0f32; xv.len()];
    premium_discount_cpu_kernels::rms_norm(&xv, h, &wv, eps, &mut out);
    Tensor::from_vec(out, dims.as_slice(), x.device())
}

fn fuse_proj_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let v = std::env::var("LOGIS_FUSE_PROJ")
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase();
        !matches!(v.as_str(), "0" | "off" | "false" | "no")
    })
}

#[derive(Clone, Debug)]
enum GateUpProj {
    Split {
        gate: gguf::ProjKind,
        up: gguf::ProjKind,
    },
    /// SPD-08 / S5-SP03: Row-concatenated `[gate | up]` exact quantized projection (saves 1 mat-vec launch/layer, zero extra VRAM).
    Fused {
        gate_up: gguf::ExactQLinear,
        inter_dim: usize,
    },
}

#[derive(Clone)]
pub struct GateUpDownMLP {
    // 🌟 [W8A16] dense Linear(safetensors·기존 경로) 또는 정확 양자화 선형층(Qwen3 Q8_0 상주)
    gate_up: GateUpProj,
    down_proj: gguf::ProjKind,
    /// Part 2 (Pack D): CPU F32 + SiLU 무편향 MLP 용 (gate | up) 교차 패킹 패널.
    /// 중간 `[M, 2I]` 텐서 할당 없이 에필로그에서 `silu(gate) * up` 을 직기록합니다.
    cpu_glu: Option<std::sync::Arc<premium_discount_cpu_kernels::PackedW>>,
    act_fn: Activation,
}

impl std::fmt::Debug for GateUpDownMLP {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GateUpDownMLP")
            .field("gate_up", &self.gate_up)
            .field("down_proj", &self.down_proj)
            .field("has_cpu_glu", &self.cpu_glu.is_some())
            .field("act_fn", &self.act_fn)
            .finish()
    }
}

impl GateUpDownMLP {
    pub fn new(
        vb: VarBuilder,
        hidden_size: usize,
        intermediate_size: usize,
        act_fn: Activation,
        bias: bool,
        gate_pp_name: Option<&str>,
        up_pp_name: Option<&str>,
        down_pp_name: Option<&str>,
    ) -> Result<Self> {
        let gate_pp_name = gate_pp_name.unwrap_or("gate_proj");
        let up_pp_name = up_pp_name.unwrap_or("up_proj");
        let down_pp_name = down_pp_name.unwrap_or("down_proj");
        let gate_lin = linear_b(hidden_size, intermediate_size, bias, vb.pp(gate_pp_name))?;
        let up_lin = linear_b(hidden_size, intermediate_size, bias, vb.pp(up_pp_name))?;
        let down_lin = linear_b(intermediate_size, hidden_size, bias, vb.pp(down_pp_name))?;

        let cpu_glu = if !bias
            && matches!(act_fn, Activation::Silu)
            && llm_cpu_packed_enabled(vb.device())
            && gate_lin.weight().dtype() == candle_core::DType::F32
        {
            let gw = gate_lin.weight().contiguous()?.flatten_all()?.to_vec1::<f32>()?;
            let uw = up_lin.weight().contiguous()?.flatten_all()?.to_vec1::<f32>()?;
            Some(std::sync::Arc::new(premium_discount_cpu_kernels::PackedW::pack_glu_pair(
                &gw,
                &uw,
                intermediate_size,
                hidden_size,
            )))
        } else {
            None
        };

        let gate_proj = if cpu_glu.is_some() {
            gguf::ProjKind::LinearProj(gate_lin)
        } else {
            gguf::ProjKind::from_linear_maybe_cpu_packed(gate_lin)?
        };
        let up_proj = if cpu_glu.is_some() {
            gguf::ProjKind::LinearProj(up_lin)
        } else {
            gguf::ProjKind::from_linear_maybe_cpu_packed(up_lin)?
        };
        let down_proj = gguf::ProjKind::from_linear_maybe_cpu_packed(down_lin)?;

        Ok(Self {
            gate_up: GateUpProj::Split {
                gate: gate_proj,
                up: up_proj,
            },
            down_proj,
            cpu_glu,
            act_fn,
        })
    }

    /// 🌟 [W8A16] 이미 만든 프로젝션으로 조립합니다. (Qwen3 Q8_0 상주 로더)
    /// CUDA/ROCm ExactQLinear 쌍은 행 연결(`QTensor::cat_rows`)해 단일 mat-vec 으로 융합합니다 (`SPD-08`).
    pub fn from_projs(
        gate_proj: gguf::ProjKind,
        up_proj: gguf::ProjKind,
        down_proj: gguf::ProjKind,
        act_fn: Activation,
    ) -> Self {
        let gate_up = if fuse_proj_enabled() {
            match (&gate_proj, &up_proj) {
                (gguf::ProjKind::Exact(g), gguf::ProjKind::Exact(u))
                    if g.weight().device().is_cuda_or_rocm()
                        && g.weight().dtype() == u.weight().dtype() =>
                {
                    let inter_dim = g.weight().shape().dims2().map(|(n, _)| n).unwrap_or(0);
                    match candle_core::quantized::QTensor::cat_rows(&[g.weight(), u.weight()]) {
                        Ok(cat) => GateUpProj::Fused {
                            gate_up: gguf::ExactQLinear::new(std::sync::Arc::new(cat)),
                            inter_dim,
                        },
                        Err(_) => GateUpProj::Split {
                            gate: gate_proj,
                            up: up_proj,
                        },
                    }
                }
                _ => GateUpProj::Split {
                    gate: gate_proj,
                    up: up_proj,
                },
            }
        } else {
            GateUpProj::Split {
                gate: gate_proj,
                up: up_proj,
            }
        };
        Self {
            gate_up,
            down_proj,
            cpu_glu: None,
            act_fn,
        }
    }
}

impl Module for GateUpDownMLP {
    fn forward(&self, xs: &Tensor) -> candle_core::Result<Tensor> {
        if let Some(ref glu_w) = self.cpu_glu {
            if xs.device().is_cpu() && xs.dtype() == candle_core::DType::F32 {
                let mut dims = xs.dims().to_vec();
                let k = *dims.last().unwrap_or(&0);
                let inter = glu_w.n_valid / 2;
                let m = xs.elem_count() / k.max(1);
                let xv = xs.contiguous()?.flatten_all()?.to_vec1::<f32>()?;
                let mut mid = vec![0.0f32; m * inter];
                premium_discount_cpu_kernels::gemm(
                    &xv,
                    m,
                    glu_w,
                    &mut mid,
                    premium_discount_cpu_kernels::Blocking::default(),
                    premium_discount_cpu_kernels::Epilogue::SiluMul,
                    rayon::current_num_threads().max(1),
                );
                if let Some(last) = dims.last_mut() {
                    *last = inter;
                }
                let mid_t = Tensor::from_vec(mid, dims.as_slice(), xs.device())?;
                return mid_t.apply(&self.down_proj);
            }
        }
        if matches!(self.act_fn, Activation::Silu) {
            if let GateUpProj::Split { gate, up } = &self.gate_up {
                if let Some(mid) = gguf::ProjKind::try_fused_gate_up_silu(gate, up, xs)? {
                    return mid.apply(&self.down_proj);
                }
            }
        }
        let (gate, up) = match &self.gate_up {
            GateUpProj::Fused { gate_up, inter_dim } => {
                let gu = gate_up.forward(xs)?;
                let g = gu.narrow(D::Minus1, 0, *inter_dim)?;
                let u = gu.narrow(D::Minus1, *inter_dim, *inter_dim)?;
                (g, u)
            }
            GateUpProj::Split { gate, up } => (xs.apply(gate)?, xs.apply(up)?),
        };
        if matches!(self.act_fn, Activation::Silu) {
            let inter = *gate.dims().last().unwrap_or(&0);
            if accel_check::fused_op_ok(
                gate.device(),
                accel_check::FusedOpKind::SiluMul,
                gate.dtype(),
                inter,
            ) {
                let mid = candle_core::decoder_ops::silu_mul(&gate, &up)?;
                return mid.apply(&self.down_proj);
            }
        }
        (gate.apply(&self.act_fn)? * up)?.apply(&self.down_proj)
    }
}

pub struct TwoLinearMLP {
    linear1: Linear,
    linear2: Linear,
    act: Activation,
}

impl TwoLinearMLP {
    pub fn new(
        vb: VarBuilder,
        // embedding_dim: usize,
        // mlp_dim: usize,
        in_dim: usize,
        middle_dim: usize,
        out_dim: usize,
        act: Activation,
        bias: bool,
        linear1_pp_name: &str,
        linear2_pp_name: &str,
    ) -> Result<Self> {
        let linear1 = linear_b(in_dim, middle_dim, bias, vb.pp(linear1_pp_name))?;
        let linear2 = linear_b(middle_dim, out_dim, bias, vb.pp(linear2_pp_name))?;

        Ok(Self {
            linear1,
            linear2,
            act,
        })
    }
    pub fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let xs = xs
            .apply(&self.linear1)?
            .apply(&self.act)?
            .apply(&self.linear2)?;
        Ok(xs)
    }
}

#[derive(Debug, Clone)]
pub struct NaiveAttention {
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    o_proj: Linear,
    num_heads: usize,
    num_kv_heads: usize,
    num_kv_groups: usize,
    head_dim: usize,
    middle_size: usize,
    kv_cache: Option<(Tensor, Tensor)>,
}

impl NaiveAttention {
    pub fn new(
        vb: VarBuilder,
        hidden_size: usize,
        num_attention_heads: usize,
        num_key_value_heads: usize,
        head_dim: Option<usize>,
        bias: bool,
        q_proj_pp_name: Option<&str>,
        k_proj_pp_name: Option<&str>,
        v_proj_pp_name: Option<&str>,
        o_proj_pp_name: Option<&str>,
    ) -> Result<Self> {
        let num_kv_groups = num_attention_heads / num_key_value_heads;
        let head_dim = match head_dim {
            None => hidden_size / num_attention_heads,
            Some(dim) => dim,
        };
        let q_proj_pp_name = q_proj_pp_name.unwrap_or("q_proj");
        let k_proj_pp_name = k_proj_pp_name.unwrap_or("k_proj");
        let v_proj_pp_name = v_proj_pp_name.unwrap_or("v_proj");
        let o_proj_pp_name = o_proj_pp_name.unwrap_or("o_proj");
        let q_proj = linear_b(
            hidden_size,
            num_attention_heads * head_dim,
            bias,
            vb.pp(q_proj_pp_name),
        )?;
        let k_proj = linear_b(
            hidden_size,
            num_key_value_heads * head_dim,
            bias,
            vb.pp(k_proj_pp_name),
        )?;
        let v_proj = linear_b(
            hidden_size,
            num_key_value_heads * head_dim,
            bias,
            vb.pp(v_proj_pp_name),
        )?;
        let o_proj = linear_b(
            num_attention_heads * head_dim,
            hidden_size,
            bias,
            vb.pp(o_proj_pp_name),
        )?;

        Ok(Self {
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            num_heads: num_attention_heads,
            num_kv_heads: num_key_value_heads,
            num_kv_groups,
            head_dim,
            middle_size: num_attention_heads * head_dim,
            kv_cache: None,
        })
    }

    pub fn forward(
        &self,
        xs: &Tensor,
        cos: Option<&Tensor>,
        sin: Option<&Tensor>,
        attention_mask: Option<&Tensor>,
        tof32: bool,
    ) -> Result<Tensor> {
        let (b_sz, q_len, _) = xs.dims3()?;
        let query_states = self.q_proj.forward(xs)?;
        let key_states = self.k_proj.forward(xs)?;
        let value_states = self.v_proj.forward(xs)?;
        let query_states = query_states
            .reshape((b_sz, q_len, self.num_heads, self.head_dim))?
            .transpose(1, 2)?;
        let key_states = key_states
            .reshape((b_sz, q_len, self.num_kv_heads, self.head_dim))?
            .transpose(1, 2)?;
        let value_states = value_states
            .reshape((b_sz, q_len, self.num_kv_heads, self.head_dim))?
            .transpose(1, 2)?;
        let (query_states, key_states) = if let Some(cos) = cos {
            if let Some(sin) = sin {
                apply_rotary_pos_emb(&query_states, &key_states, cos, sin, tof32)?
            } else {
                (query_states, key_states)
            }
        } else {
            (query_states, key_states)
        };

        let scale = 1f64 / f64::sqrt(self.head_dim as f64);
        let attn_output = eager_attention_forward(
            &query_states,
            &key_states,
            &value_states,
            Some(self.num_kv_groups),
            attention_mask,
            scale,
        )?;
        let attn_output = attn_output.reshape((b_sz, q_len, self.middle_size))?;
        let attn_output = attn_output.apply(&self.o_proj)?;
        Ok(attn_output)
    }

    pub fn forward_with_cache(
        &mut self,
        xs: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        attention_mask: Option<&Tensor>,
        tof32: bool,
    ) -> Result<Tensor> {
        let (b_sz, q_len, _) = xs.dims3()?;
        let query_states = self.q_proj.forward(xs)?;
        let key_states = self.k_proj.forward(xs)?;
        let value_states = self.v_proj.forward(xs)?;
        let query_states = query_states
            .reshape((b_sz, q_len, self.num_heads, self.head_dim))?
            .transpose(1, 2)?;
        let key_states = key_states
            .reshape((b_sz, q_len, self.num_kv_heads, self.head_dim))?
            .transpose(1, 2)?;
        let value_states = value_states
            .reshape((b_sz, q_len, self.num_kv_heads, self.head_dim))?
            .transpose(1, 2)?;
        let (query_states, key_states) =
            apply_rotary_pos_emb(&query_states, &key_states, cos, sin, tof32)?;
        let (key_states, value_states) = match &self.kv_cache {
            None => (key_states, value_states),
            Some((prev_k, prev_v)) => {
                let key_states = Tensor::cat(&[prev_k, &key_states], 2)?;
                let value_states = Tensor::cat(&[prev_v, &value_states], 2)?;
                (key_states, value_states)
            }
        };

        self.kv_cache = Some((key_states.clone(), value_states.clone()));
        let scale = 1f64 / f64::sqrt(self.head_dim as f64);
        let attn_output = eager_attention_forward(
            &query_states,
            &key_states,
            &value_states,
            Some(self.num_kv_groups),
            attention_mask,
            scale,
        )?;
        let attn_output = attn_output.reshape((b_sz, q_len, self.middle_size))?;
        let attn_output = attn_output.apply(&self.o_proj)?;
        Ok(attn_output)
    }

    pub fn clear_kv_cache(&mut self) {
        self.kv_cache = None
    }
}

#[derive(Debug, Clone)]
pub struct QKVCatAttention {
    qkv_proj: Linear,
    o_proj: Linear,
    num_heads: usize,
    head_dim: usize,
    middle_size: usize,
    kv_cache: Option<(Tensor, Tensor)>,
}

impl QKVCatAttention {
    pub fn new(
        vb: VarBuilder,
        hidden_size: usize,
        num_attention_heads: usize,
        head_dim: Option<usize>,
        bias: bool,
        qkv_proj_pp_name: Option<&str>,
        o_proj_pp_name: Option<&str>,
    ) -> Result<Self> {
        let head_dim = match head_dim {
            None => hidden_size / num_attention_heads,
            Some(dim) => dim,
        };
        let qkv_proj_pp_name = qkv_proj_pp_name.unwrap_or("wqkv");
        let o_proj_pp_name = o_proj_pp_name.unwrap_or("o_proj");
        let qkv_proj = linear_b(
            hidden_size,
            3 * num_attention_heads * head_dim,
            bias,
            vb.pp(qkv_proj_pp_name),
        )?;
        let o_proj = linear_b(
            num_attention_heads * head_dim,
            hidden_size,
            bias,
            vb.pp(o_proj_pp_name),
        )?;

        Ok(Self {
            qkv_proj,
            o_proj,
            num_heads: num_attention_heads,
            head_dim,
            middle_size: num_attention_heads * head_dim,
            kv_cache: None,
        })
    }

    pub fn forward(
        &self,
        xs: &Tensor,
        cos: Option<&Tensor>,
        sin: Option<&Tensor>,
        attention_mask: Option<&Tensor>,
        tof32: bool,
        use_roformer: bool,
    ) -> Result<Tensor> {
        let (b, q_len, _) = xs.dims3()?;
        // (3, B, n_head, seq_len, head_dim)
        let qkv = self
            .qkv_proj
            .forward(xs)?
            .reshape((b, q_len, 3, self.num_heads, ()))?
            .permute((2, 0, 3, 1, 4))?
            .contiguous()?;
        let query_states = qkv.i(0)?.contiguous()?;
        let key_states = qkv.i(1)?.contiguous()?;
        let value_states = qkv.i(2)?.contiguous()?;
        let (query_states, key_states) = if let Some(cos) = cos {
            if let Some(sin) = sin {
                if use_roformer {
                    apply_rotary_pos_emb_roformer(&query_states, &key_states, cos, sin, tof32)?
                } else {
                    apply_rotary_pos_emb(&query_states, &key_states, cos, sin, tof32)?
                }
            } else {
                (query_states, key_states)
            }
        } else {
            (query_states, key_states)
        };

        let scale = 1f64 / f64::sqrt(self.head_dim as f64);
        let attn_output = eager_attention_forward(
            &query_states,
            &key_states,
            &value_states,
            None,
            attention_mask,
            scale,
        )?;
        let attn_output = attn_output.reshape((b, q_len, self.middle_size))?;
        let attn_output = attn_output.apply(&self.o_proj)?;
        Ok(attn_output)
    }

    pub fn forward_with_cache(
        &mut self,
        xs: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        attention_mask: Option<&Tensor>,
        tof32: bool,
        use_roformer: bool,
    ) -> Result<Tensor> {
        let (b, q_len, _) = xs.dims3()?;
        let qkv = self
            .qkv_proj
            .forward(xs)?
            .reshape((b, q_len, 3, self.num_heads, ()))?
            .permute((2, 0, 3, 1, 4))?
            .contiguous()?;
        let query_states = qkv.i(0)?.contiguous()?;
        let key_states = qkv.i(1)?.contiguous()?;
        let value_states = qkv.i(2)?.contiguous()?;
        let (query_states, key_states) = if use_roformer {
            apply_rotary_pos_emb_roformer(&query_states, &key_states, cos, sin, tof32)?
        } else {
            apply_rotary_pos_emb(&query_states, &key_states, cos, sin, tof32)?
        };
        let (key_states, value_states) = match &self.kv_cache {
            None => (key_states, value_states),
            Some((prev_k, prev_v)) => {
                let key_states = Tensor::cat(&[prev_k, &key_states], 2)?;
                let value_states = Tensor::cat(&[prev_v, &value_states], 2)?;
                (key_states, value_states)
            }
        };

        self.kv_cache = Some((key_states.clone(), value_states.clone()));
        let scale = 1f64 / f64::sqrt(self.head_dim as f64);
        let attn_output = eager_attention_forward(
            &query_states,
            &key_states,
            &value_states,
            None,
            attention_mask,
            scale,
        )?;
        let attn_output = attn_output.reshape((b, q_len, self.middle_size))?;
        let attn_output = attn_output.apply(&self.o_proj)?;
        Ok(attn_output)
    }

    pub fn clear_kv_cache(&mut self) {
        self.kv_cache = None
    }
}

/// Part 5 (Pack C): 중복된 `[.., rot_dim]` (cat(half, half)) RoPE cos/sin 표를
/// `candle_core::decoder_ops::rope_kv_write` 가 요구하는 `[T, rot_dim/2]` 또는 `[B, T, rot_dim/2]` 로 변환합니다.
pub fn rope_half_table(t: &Tensor) -> candle_core::Result<Tensor> {
    let squeezed = match t.rank() {
        4 if t.dim(1)? == 1 => t.squeeze(1)?,
        _ => t.clone(),
    };
    let rd = squeezed.dim(D::Minus1)?;
    let half = rd / 2;
    match squeezed.rank() {
        2 => squeezed.narrow(1, 0, half)?.contiguous(),
        3 => {
            if squeezed.dim(0)? == 1 {
                squeezed.squeeze(0)?.narrow(1, 0, half)?.contiguous()
            } else {
                squeezed.narrow(2, 0, half)?.contiguous()
            }
        }
        _ => Ok(squeezed),
    }
}

enum QkvProj {
    Split {
        q: gguf::ProjKind,
        k: gguf::ProjKind,
        v: gguf::ProjKind,
    },
    /// SPD-08 / S5-SP03: Row-concatenated `[q | k | v]` exact quantized projection (saves 2 mat-vec launches/layer, zero extra VRAM).
    Fused {
        qkv: gguf::ExactQLinear,
        q_dim: usize,
        kv_dim: usize,
    },
}

pub struct QKNormAttention {
    // 🌟 [W8A16] dense Linear(기존 경로) 또는 정확 양자화 선형층(Qwen3 Q8_0 상주)
    qkv: QkvProj,
    o_proj: gguf::ProjKind,
    q_norm: RmsNorm,
    k_norm: RmsNorm,
    rms_norm_eps: f32,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    num_kv_groups: usize,
    head_dim: usize,
    scaling: f64,
    pub kv_cache: Option<(Tensor, Tensor)>,
    /// SPD-07: Preallocated BHSD exact KV buffer `(B, hkv, cap, head_dim)` on VRAM so `rope_kv_write`
    /// writes directly at `past_len` without `Tensor::zeros` / `Tensor::cat` / `transpose.contiguous`.
    kv_buf: Option<(Tensor, Tensor)>,
    kv_len: usize,
    kv_cap: usize,
    // 🌟 [TURBO-KV] TurboQuant 로 압축된 KV 캐시. 이 경로가 켜져 있으면 kv_cache(평문)는 비어 있습니다.
    #[cfg(feature = "turbo-quant")]
    turbo_kv: Option<TurboKvCache>,
    // 🌟 [TURBO-KV] 레이어가 TurboQuant 경로를 써도 되는지. KV 를 RAM 으로 대피시키는 동안은 false.
    turbo_kv_allowed: bool,
    // 🌟 [P4-F13 / P4-O02] KV-PLAN 이 산정한 planned_tokens (TurboKvCache 및 사전할당 KV 초기 용량 예약)
    planned_kv_tokens: Option<usize>,
}

impl QKNormAttention {
    pub fn new(
        vb: VarBuilder,
        hidden_size: usize,
        num_attention_heads: usize,
        head_dim: Option<usize>,
        num_key_value_heads: Option<usize>,
        attention_bias: bool,
        rms_norm_eps: f64,
        q_proj_pp_name: Option<&str>,
        k_proj_pp_name: Option<&str>,
        v_proj_pp_name: Option<&str>,
        o_proj_pp_name: Option<&str>,
        q_norm_pp_name: Option<&str>,
        k_norm_pp_name: Option<&str>,
    ) -> Result<Self> {
        let head_dim = head_dim.unwrap_or(hidden_size / num_attention_heads);
        let num_key_value_heads = num_key_value_heads.unwrap_or(num_attention_heads);
        let q_proj_pp_name = q_proj_pp_name.unwrap_or("q_proj");
        let k_proj_pp_name = k_proj_pp_name.unwrap_or("k_proj");
        let v_proj_pp_name = v_proj_pp_name.unwrap_or("v_proj");
        let o_proj_pp_name = o_proj_pp_name.unwrap_or("o_proj");
        let q_norm_pp_name = q_norm_pp_name.unwrap_or("q_norm");
        let k_norm_pp_name = k_norm_pp_name.unwrap_or("k_norm");
        let q_proj = linear_b(
            hidden_size,
            num_attention_heads * head_dim,
            attention_bias,
            vb.pp(q_proj_pp_name),
        )?;
        let k_proj = linear_b(
            hidden_size,
            num_key_value_heads * head_dim,
            attention_bias,
            vb.pp(k_proj_pp_name),
        )?;
        let v_proj = linear_b(
            hidden_size,
            num_key_value_heads * head_dim,
            attention_bias,
            vb.pp(v_proj_pp_name),
        )?;
        let o_proj = linear_b(
            num_attention_heads * head_dim,
            hidden_size,
            attention_bias,
            vb.pp(o_proj_pp_name),
        )?;
        let q_norm = rms_norm(head_dim, rms_norm_eps, vb.pp(q_norm_pp_name))?;
        let k_norm = rms_norm(head_dim, rms_norm_eps, vb.pp(k_norm_pp_name))?;
        Ok(Self::from_parts(
            gguf::ProjKind::from_linear_maybe_cpu_packed(q_proj)?,
            gguf::ProjKind::from_linear_maybe_cpu_packed(k_proj)?,
            gguf::ProjKind::from_linear_maybe_cpu_packed(v_proj)?,
            gguf::ProjKind::from_linear_maybe_cpu_packed(o_proj)?,
            q_norm,
            k_norm,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
        )
        .with_eps(rms_norm_eps))
    }

    /// 🌟 [W8A16] 이미 만든 프로젝션·노름으로 조립합니다. (Qwen3 Q8_0 상주 로더)
    /// CUDA/ROCm ExactQLinear 3종은 행 연결(`QTensor::cat_rows`)해 단일 mat-vec 으로 융합합니다 (`SPD-08`).
    #[allow(clippy::too_many_arguments)]
    pub fn from_parts(
        q_proj: gguf::ProjKind,
        k_proj: gguf::ProjKind,
        v_proj: gguf::ProjKind,
        o_proj: gguf::ProjKind,
        q_norm: RmsNorm,
        k_norm: RmsNorm,
        num_attention_heads: usize,
        num_key_value_heads: usize,
        head_dim: usize,
    ) -> Self {
        let q_dim = num_attention_heads * head_dim;
        let kv_dim = num_key_value_heads * head_dim;
        let qkv = if fuse_proj_enabled() {
            match (&q_proj, &k_proj, &v_proj) {
                (gguf::ProjKind::Exact(q), gguf::ProjKind::Exact(k), gguf::ProjKind::Exact(v))
                    if q.weight().device().is_cuda_or_rocm()
                        && q.weight().dtype() == k.weight().dtype()
                        && q.weight().dtype() == v.weight().dtype() =>
                {
                    match candle_core::quantized::QTensor::cat_rows(&[
                        q.weight(),
                        k.weight(),
                        v.weight(),
                    ]) {
                        Ok(cat) => QkvProj::Fused {
                            qkv: gguf::ExactQLinear::new(std::sync::Arc::new(cat)),
                            q_dim,
                            kv_dim,
                        },
                        Err(_) => QkvProj::Split {
                            q: q_proj,
                            k: k_proj,
                            v: v_proj,
                        },
                    }
                }
                _ => QkvProj::Split {
                    q: q_proj,
                    k: k_proj,
                    v: v_proj,
                },
            }
        } else {
            QkvProj::Split {
                q: q_proj,
                k: k_proj,
                v: v_proj,
            }
        };
        Self {
            qkv,
            o_proj,
            q_norm,
            k_norm,
            rms_norm_eps: 1e-6,
            num_attention_heads,
            num_key_value_heads,
            num_kv_groups: num_attention_heads / num_key_value_heads.max(1),
            head_dim,
            scaling: 1f64 / f64::sqrt(head_dim as f64),
            kv_cache: None,
            kv_buf: None,
            kv_len: 0,
            kv_cap: 0,
            #[cfg(feature = "turbo-quant")]
            turbo_kv: None,
            turbo_kv_allowed: true,
            planned_kv_tokens: None,
        }
    }

    pub fn set_planned_kv_tokens(&mut self, planned: usize) {
        self.planned_kv_tokens = (planned > 0).then_some(planned);
    }

    pub fn with_eps(mut self, eps: f64) -> Self {
        self.rms_norm_eps = eps as f32;
        self
    }

    /// Returns whether any plain (uncompressed) KV cache is currently held (preallocated or legacy).
    pub fn has_plain_kv(&self) -> bool {
        self.kv_cache.is_some() || (self.kv_buf.is_some() && self.kv_len > 0)
    }

    /// Returns an independent contiguous `(k, v)` snapshot of the plain KV cache (`[B, hkv, len, d]`)
    /// without disturbing the preallocated buffer. Safe for retry/prefix KV snapshots (`SPD-03`).
    pub fn plain_kv_snapshot(&self) -> Result<Option<(Tensor, Tensor)>> {
        if let Some((kb, vb)) = &self.kv_buf {
            if self.kv_len > 0 {
                let k = kb.narrow(2, 0, self.kv_len)?.contiguous()?;
                let v = vb.narrow(2, 0, self.kv_len)?.contiguous()?;
                return Ok(Some((k, v)));
            }
        }
        Ok(self.kv_cache.clone())
    }

    /// Moves out the plain KV cache as exact-length `(k, v)` tensors and resets the preallocated buffer.
    pub fn take_plain_kv(&mut self) -> Result<Option<(Tensor, Tensor)>> {
        if let Some((kb, vb)) = self.kv_buf.take() {
            let len = self.kv_len;
            self.kv_len = 0;
            self.kv_cap = 0;
            if len > 0 {
                let k = kb.narrow(2, 0, len)?.contiguous()?;
                let v = vb.narrow(2, 0, len)?.contiguous()?;
                return Ok(Some((k, v)));
            }
        }
        Ok(self.kv_cache.take())
    }

    /// Replaces the plain KV cache (e.g. snapshot restore or RAM offload restore).
    pub fn set_plain_kv(&mut self, cache: Option<(Tensor, Tensor)>) {
        self.kv_buf = None;
        self.kv_len = 0;
        self.kv_cap = 0;
        self.kv_cache = cache;
    }

    /// Ensures `self.kv_buf` can hold `needed` tokens on `dev` with `dtype` (B, hkv, cap, head_dim),
    /// migrating any existing `kv_cache` or growing geometrically if required.
    fn ensure_kv_buf(
        &mut self,
        b_sz: usize,
        needed: usize,
        dtype: candle_core::DType,
        dev: &candle_core::Device,
    ) -> Result<()> {
        // Migrate legacy kv_cache (e.g. snapshot restore) into preallocated buffer once.
        if self.kv_buf.is_none() {
            if let Some((pk, pv)) = self.kv_cache.take() {
                let pk = if !pk.device().same_device(dev) {
                    pk.to_device(dev)?
                } else {
                    pk
                };
                let pv = if !pv.device().same_device(dev) {
                    pv.to_device(dev)?
                } else {
                    pv
                };
                let pk = if pk.dtype() != dtype { pk.to_dtype(dtype)? } else { pk };
                let pv = if pv.dtype() != dtype { pv.to_dtype(dtype)? } else { pv };
                let prev_len = pk.dim(2)?;
                let cap = self
                    .planned_kv_tokens
                    .unwrap_or(512)
                    .max(prev_len + needed)
                    .max(64);
                let kb = Tensor::zeros((b_sz, self.num_key_value_heads, cap, self.head_dim), dtype, dev)?;
                let vb = Tensor::zeros((b_sz, self.num_key_value_heads, cap, self.head_dim), dtype, dev)?;
                if prev_len > 0 {
                    kb.slice_set(&pk.contiguous()?, 2, 0)?;
                    vb.slice_set(&pv.contiguous()?, 2, 0)?;
                }
                self.kv_buf = Some((kb, vb));
                self.kv_len = prev_len;
                self.kv_cap = cap;
                return Ok(());
            }
        }
        let target_len = self.kv_len + needed;
        let need_alloc = match &self.kv_buf {
            None => true,
            Some((kb, _)) => {
                self.kv_cap < target_len
                    || kb.dim(0)? != b_sz
                    || kb.dtype() != dtype
                    || !kb.device().same_device(dev)
            }
        };
        if need_alloc {
            let new_cap = if self.kv_cap == 0 {
                self.planned_kv_tokens
                    .unwrap_or(512)
                    .max(target_len)
                    .max(64)
            } else {
                (self.kv_cap * 2).max(target_len + 256)
            };
            let new_k = Tensor::zeros((b_sz, self.num_key_value_heads, new_cap, self.head_dim), dtype, dev)?;
            let new_v = Tensor::zeros((b_sz, self.num_key_value_heads, new_cap, self.head_dim), dtype, dev)?;
            if let Some((old_k, old_v)) = self.kv_buf.take() {
                if self.kv_len > 0 && old_k.dim(0)? == b_sz {
                    let ok = old_k.narrow(2, 0, self.kv_len)?.to_device(dev)?.to_dtype(dtype)?.contiguous()?;
                    let ov = old_v.narrow(2, 0, self.kv_len)?.to_device(dev)?.to_dtype(dtype)?.contiguous()?;
                    new_k.slice_set(&ok, 2, 0)?;
                    new_v.slice_set(&ov, 2, 0)?;
                } else {
                    self.kv_len = 0;
                }
            }
            self.kv_buf = Some((new_k, new_v));
            self.kv_cap = new_cap;
        }
        Ok(())
    }

    pub fn forward(
        &mut self,
        xs: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        attention_mask: Option<&Tensor>,
    ) -> Result<Tensor> {
        self.forward_with_rope_half(xs, cos, sin, None, attention_mask)
    }

    pub fn forward_with_rope_half(
        &mut self,
        xs: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        cos_sin_half: Option<(&Tensor, &Tensor)>,
        attention_mask: Option<&Tensor>,
    ) -> Result<Tensor> {
        let (b_sz, q_len, _) = xs.dims3()?;
        let (q_raw, k_raw, v_raw) = match &self.qkv {
            QkvProj::Fused { qkv, q_dim, kv_dim } => {
                let packed = qkv.forward(xs)?;
                let q = packed
                    .narrow(2, 0, *q_dim)?
                    .contiguous()?
                    .reshape((b_sz, q_len, self.num_attention_heads, self.head_dim))?;
                let k = packed
                    .narrow(2, *q_dim, *kv_dim)?
                    .contiguous()?
                    .reshape((b_sz, q_len, self.num_key_value_heads, self.head_dim))?;
                let v = packed
                    .narrow(2, *q_dim + *kv_dim, *kv_dim)?
                    .contiguous()?
                    .reshape((b_sz, q_len, self.num_key_value_heads, self.head_dim))?;
                (q, k, v)
            }
            QkvProj::Split { q, k, v } => (
                q.forward(xs)?.reshape((b_sz, q_len, self.num_attention_heads, self.head_dim))?,
                k.forward(xs)?.reshape((b_sz, q_len, self.num_key_value_heads, self.head_dim))?,
                v.forward(xs)?.reshape((b_sz, q_len, self.num_key_value_heads, self.head_dim))?,
            ),
        };

        let dev = q_raw.device().clone();
        let use_rope_fused = accel_check::fused_op_ok(
            &dev,
            accel_check::FusedOpKind::RopeKvWrite,
            q_raw.dtype(),
            self.head_dim,
        );

        #[cfg(feature = "turbo-quant")]
        let want_turbo = self.turbo_kv_allowed
            && turbo_kv_use(&dev, self.head_dim, q_len, self.has_turbo_kv());
        #[cfg(not(feature = "turbo-quant"))]
        let want_turbo = false;

        // SPD-07: In-place preallocated exact KV cache fast path (VRAM, non-TurboQuant, fused RoPE+KV write).
        // Eliminates per-step Tensor::zeros (x2), Tensor::cat (x2), and eager_attention transpose+contiguous (x3).
        if use_rope_fused && !want_turbo && dev.is_cuda_or_rocm() {
            #[cfg(feature = "turbo-quant")]
            if !self.has_plain_kv() && self.has_turbo_kv() {
                if let Some(kv) = self.take_turbo_kv()? {
                    self.set_plain_kv(Some(kv));
                }
            }
            self.ensure_kv_buf(b_sz, q_len, k_raw.dtype(), &dev)?;
            let owned_half;
            let (cos_h, sin_h) = match cos_sin_half {
                Some((c, s)) => (c, s),
                None => {
                    owned_half = (rope_half_table(cos)?, rope_half_table(sin)?);
                    (&owned_half.0, &owned_half.1)
                }
            };
            let past_len = self.kv_len;
            let (k_buf, v_buf) = self.kv_buf.as_ref().unwrap();
            let query_states = candle_core::decoder_ops::rope_kv_write(
                &q_raw,
                &k_raw,
                &v_raw,
                candle_core::accel::decoder_ops::HeadLayout::Bshd,
                candle_core::accel::decoder_ops::HeadLayout::Bhsd,
                Some(self.q_norm.weight()),
                Some(self.k_norm.weight()),
                cos_h,
                sin_h,
                k_buf,
                v_buf,
                past_len,
                self.rms_norm_eps,
                candle_core::accel::decoder_ops::RopeMode::NeoX,
                false,
            )?;
            self.kv_len = past_len + q_len;
            let k_view = k_buf.narrow(2, 0, self.kv_len)?;
            let v_view = v_buf.narrow(2, 0, self.kv_len)?;

            #[cfg(feature = "flash-attn")]
            if accel_check::flash_attn_ok(&dev, query_states.dtype(), self.head_dim)
                && (q_len == 1 || attention_mask.is_some())
            {
                let cfg = if q_len > 1 {
                    candle_nn::flash_attn::FlashAttnConfig::new(self.scaling as f32).causal()
                } else {
                    candle_nn::flash_attn::FlashAttnConfig::new(self.scaling as f32)
                };
                // Zero-copy strided BHSD flash-attn directly over preallocated KV views!
                let out_bhsd = candle_nn::flash_attn::flash_attn_bhsd(&query_states, &k_view, &v_view, &cfg)?;
                let attn_output = if q_len == 1 {
                    out_bhsd.reshape((b_sz, 1, self.num_attention_heads * self.head_dim))?
                } else {
                    out_bhsd
                        .transpose(1, 2)?
                        .contiguous()?
                        .reshape((b_sz, q_len, self.num_attention_heads * self.head_dim))?
                };
                return Ok(attn_output.apply(&self.o_proj)?);
            }

            let attn_output = eager_attention_forward(
                &query_states,
                &k_view,
                &v_view,
                Some(self.num_kv_groups),
                attention_mask,
                self.scaling,
            )?;
            let attn_output =
                attn_output.reshape((b_sz, q_len, self.num_attention_heads * self.head_dim))?;
            return Ok(attn_output.apply(&self.o_proj)?);
        }

        let (query_states, key_states, value_states) = if use_rope_fused {
            let owned_half;
            let (cos_h, sin_h) = match cos_sin_half {
                Some((c, s)) => (c, s),
                None => {
                    owned_half = (rope_half_table(cos)?, rope_half_table(sin)?);
                    (&owned_half.0, &owned_half.1)
                }
            };
            let k_out = Tensor::zeros(
                (b_sz, self.num_key_value_heads, q_len, self.head_dim),
                k_raw.dtype(),
                k_raw.device(),
            )?;
            let v_out = Tensor::zeros(
                (b_sz, self.num_key_value_heads, q_len, self.head_dim),
                v_raw.dtype(),
                v_raw.device(),
            )?;
            let q_out = candle_core::decoder_ops::rope_kv_write(
                &q_raw,
                &k_raw,
                &v_raw,
                candle_core::accel::decoder_ops::HeadLayout::Bshd,
                candle_core::accel::decoder_ops::HeadLayout::Bhsd,
                Some(self.q_norm.weight()),
                Some(self.k_norm.weight()),
                cos_h,
                sin_h,
                &k_out,
                &v_out,
                0,
                self.rms_norm_eps,
                candle_core::accel::decoder_ops::RopeMode::NeoX,
                false,
            )?;
            (q_out, k_out, v_out)
        } else {
            let query_states = fast_cpu_rms_norm(&self.q_norm, &q_raw, self.rms_norm_eps)?.transpose(1, 2)?;
            let key_states = fast_cpu_rms_norm(&self.k_norm, &k_raw, self.rms_norm_eps)?.transpose(1, 2)?;
            let value_states = v_raw.transpose(1, 2)?;
            let (query_states, key_states) =
                apply_rotary_pos_emb(&query_states, &key_states, cos, sin, false)?;
            (query_states, key_states, value_states)
        };

        // 🌟 [TURBO-KV] GPU + turbo-quant 빌드에서는 새 K/V 를 TurboQuant 압축 캐시에 붙이고
        //    압축된 캐시로 어텐션을 계산합니다. (FP8 재압축/전체 복원 왕복이 사라집니다)
        #[cfg(feature = "turbo-quant")]
        {
            if want_turbo {
                let prev = self.take_plain_kv()?;
                let step = turbo_kv_step_with_cap(
                    &mut self.turbo_kv,
                    prev,
                    &query_states,
                    &key_states,
                    &value_states,
                    self.head_dim,
                    self.scaling,
                    self.planned_kv_tokens,
                )?;
                if let Some(kv) = step.plain_kv {
                    self.set_plain_kv(Some(kv));
                }
                let attn_output = step
                    .out
                    .transpose(1, 2)?
                    .contiguous()?
                    .reshape((b_sz, q_len, self.num_attention_heads * self.head_dim))?;
                return Ok(attn_output.apply(&self.o_proj)?);
            }
            if !self.has_plain_kv() && self.has_turbo_kv() {
                let kv = self.take_turbo_kv()?;
                self.set_plain_kv(kv);
            }
        }

        let (key_states, value_states) = match self.take_plain_kv()? {
            None => (key_states.contiguous()?, value_states.contiguous()?),
            Some((prev_k, prev_v)) => {
                let dev = key_states.device();
                let prev_k = if !prev_k.device().same_device(dev) { prev_k.to_device(dev)? } else { prev_k };
                let prev_v = if !prev_v.device().same_device(dev) { prev_v.to_device(dev)? } else { prev_v };
                let k = Tensor::cat(&[&prev_k, &key_states], 2)?.contiguous()?;
                let v = Tensor::cat(&[&prev_v, &value_states], 2)?.contiguous()?;
                (k, v)
            }
        };

        self.kv_cache = Some((key_states.clone(), value_states.clone()));
        let attn_output = eager_attention_forward(
            &query_states,
            &key_states,
            &value_states,
            Some(self.num_kv_groups),
            attention_mask,
            self.scaling,
        )?;
        let attn_output =
            attn_output.reshape((b_sz, q_len, self.num_attention_heads * self.head_dim))?;
        let attn_output = attn_output.apply(&self.o_proj)?;
        Ok(attn_output)
    }

    pub fn clear_kv_cache(&mut self) {
        self.kv_cache = None;
        self.kv_buf = None;
        self.kv_len = 0;
        self.kv_cap = 0;
        self.reset_turbo_kv();
    }

    /// 🌟 [TURBO-KV] TurboQuant 경로 허용 여부를 바꿉니다. (KV 를 RAM/SSD 로 대피시킬 때 false)
    pub fn set_turbo_kv_allowed(&mut self, allowed: bool) {
        self.turbo_kv_allowed = allowed;
    }

    /// 🌟 [TURBO-KV] 압축 캐시를 비웁니다. (평문 kv_cache 는 건드리지 않습니다)
    pub fn reset_turbo_kv(&mut self) {
        #[cfg(feature = "turbo-quant")]
        {
            self.turbo_kv = None;
        }
    }

    /// 🌟 [TURBO-KV] 압축 캐시에 토큰이 들어 있는지.
    pub fn has_turbo_kv(&self) -> bool {
        #[cfg(feature = "turbo-quant")]
        {
            return self.turbo_kv.as_ref().map_or(false, |c| c.seq_len() > 0);
        }
        #[cfg(not(feature = "turbo-quant"))]
        {
            false
        }
    }

    /// 🌟 [TURBO-KV] 압축 캐시를 원래 dtype 의 (k, v) 로 풀어 돌려줍니다. 캐시는 그대로 유지됩니다. (스냅샷 저장용)
    /// 형태: (batch, kv_heads, seq, head_dim)
    pub fn turbo_kv_snapshot(&self) -> Result<Option<(Tensor, Tensor)>> {
        #[cfg(feature = "turbo-quant")]
        {
            if let Some(c) = &self.turbo_kv {
                if c.seq_len() > 0 {
                    return Ok(c.keys_values()?);
                }
            }
        }
        Ok(None)
    }

    /// 🌟 [TURBO-KV] 압축 캐시를 풀어서 꺼내고 비웁니다. (VRAM → RAM 대피 전환용)
    /// 압축 해제에 실패하면 캐시를 그대로 둔 채 에러를 돌려줍니다.
    pub fn take_turbo_kv(&mut self) -> Result<Option<(Tensor, Tensor)>> {
        let kv = self.turbo_kv_snapshot()?;
        self.reset_turbo_kv();
        Ok(kv)
    }
}

pub struct NaiveAttnTwoLinearMLPBlock {
    self_attn: NaiveAttention,
    mlp: TwoLinearMLP,
    input_layernorm: LayerNorm,
    post_attention_layernorm: LayerNorm,
}

impl NaiveAttnTwoLinearMLPBlock {
    pub fn new(
        vb: VarBuilder,
        hidden_size: usize,
        num_attention_heads: usize,
        num_key_value_heads: Option<usize>,
        head_dim: Option<usize>,
        attn_bias: bool,
        attn_pp_name: &str,
        o_proj_pp_name: Option<&str>,
        intermediate_size: usize,
        hidden_act: Activation,
        mlp_bias: bool,
        mlp_pp_name: &str,
        linear1_pp_name: &str,
        linear2_pp_name: &str,
        norm_eps: f64,
        input_norm_pp_name: &str,
        post_norm_pp_name: &str,
    ) -> Result<Self> {
        let num_key_value_heads = match num_key_value_heads {
            Some(heads) => heads,
            None => num_attention_heads,
        };
        let self_attn = NaiveAttention::new(
            vb.pp(attn_pp_name),
            hidden_size,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            attn_bias,
            None,
            None,
            None,
            o_proj_pp_name,
        )?;
        let mlp = TwoLinearMLP::new(
            vb.pp(mlp_pp_name),
            hidden_size,
            intermediate_size,
            hidden_size,
            hidden_act,
            mlp_bias,
            linear1_pp_name,
            linear2_pp_name,
        )?;

        let input_layernorm =
            get_layer_norm(vb.pp(input_norm_pp_name), norm_eps, hidden_size, true)?;
        let post_attention_layernorm =
            get_layer_norm(vb.pp(post_norm_pp_name), norm_eps, hidden_size, true)?;
        Ok(Self {
            self_attn,
            mlp,
            input_layernorm,
            post_attention_layernorm,
        })
    }

    pub fn forward(
        &self,
        xs: &Tensor,
        cos: Option<&Tensor>,
        sin: Option<&Tensor>,
        attention_mask: Option<&Tensor>,
        tof32: bool,
    ) -> Result<Tensor> {
        let residual = xs.clone();
        let xs = self.input_layernorm.forward(xs)?;
        let xs = self
            .self_attn
            .forward(&xs, cos, sin, attention_mask, tof32)?;
        let residual = residual.add(&xs)?;
        let xs = self.post_attention_layernorm.forward(&residual)?;
        let xs = self.mlp.forward(&xs)?;
        let xs = residual.add(&xs)?;
        Ok(xs)
    }
}

pub struct NaiveAttnGateUpDownMLPBlock {
    self_attn: NaiveAttention,
    mlp: GateUpDownMLP,
    input_layernorm: RmsNorm,
    post_attention_layernorm: RmsNorm,
}

impl NaiveAttnGateUpDownMLPBlock {
    pub fn new(
        vb: VarBuilder,
        hidden_size: usize,
        num_attention_heads: usize,
        num_key_value_heads: Option<usize>,
        head_dim: Option<usize>,
        attn_bias: bool,
        attn_pp_name: &str,
        o_proj_pp_name: Option<&str>,
        intermediate_size: usize,
        hidden_act: Activation,
        mlp_bias: bool,
        mlp_pp_name: &str,
        norm_eps: f64,
        input_norm_pp_name: &str,
        post_norm_pp_name: &str,
    ) -> Result<Self> {
        let num_key_value_heads = match num_key_value_heads {
            Some(heads) => heads,
            None => num_attention_heads,
        };
        let self_attn = NaiveAttention::new(
            vb.pp(attn_pp_name),
            hidden_size,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            attn_bias,
            None,
            None,
            None,
            o_proj_pp_name,
        )?;
        let mlp = GateUpDownMLP::new(
            vb.pp(mlp_pp_name),
            hidden_size,
            intermediate_size,
            hidden_act,
            mlp_bias,
            None,
            None,
            None,
        )?;
        let input_layernorm = rms_norm(hidden_size, norm_eps, vb.pp(input_norm_pp_name))?;
        let post_attention_layernorm = rms_norm(hidden_size, norm_eps, vb.pp(post_norm_pp_name))?;
        Ok(Self {
            self_attn,
            mlp,
            input_layernorm,
            post_attention_layernorm,
        })
    }

    pub fn forward(
        &mut self,
        xs: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        attention_mask: Option<&Tensor>,
    ) -> Result<Tensor> {
        let residual = xs.clone();
        let xs = self.input_layernorm.forward(xs)?;
        let xs = self
            .self_attn
            .forward_with_cache(&xs, cos, sin, attention_mask, false)?;
        let residual = residual.add(&xs)?;
        let xs = self.post_attention_layernorm.forward(&residual)?;
        let xs = self.mlp.forward(&xs)?;
        let xs = residual.add(&xs)?;
        Ok(xs)
    }
    pub fn clear_kv_cache(&mut self) {
        self.self_attn.clear_kv_cache()
    }
}

/// 🌟 [VISION-TILE] eager_attention_forward 의 블록 분할은 KV 축만 자릅니다.
/// 쿼리 축은 seq 전체로 남아 있어 전이 버퍼가 (q_len × min(kv_len, 4096) × heads) 로 커집니다.
/// ViT 는 이미지 1장이 곧 chunk 1개라 q_len == kv_len == N 이 되어
/// N=5720 기준 attn_folded 750MB + broadcast_sub 750MB + exp 750MB = 약 2.2GB 가
/// 동시에 살아 있게 됩니다.
///
/// 소프트맥스는 KV 축에 대해 정규화되므로 쿼리 행은 서로 완전히 독립입니다.
/// 따라서 쿼리를 타일로 잘라 계산한 뒤 이어 붙여도 결과가 완전히 동일합니다.
/// (근사·손실이 전혀 없는 정확한 분해입니다)
///
/// 이 함수는 가용 VRAM 예산 안에 전이 버퍼를 가두는 쿼리 타일 크기를 계산합니다.
/// 0 을 반환하면 타일링을 하지 않는다는 뜻입니다.
pub fn vision_query_tile_size(num_heads: usize, kv_len: usize, dtype_bytes: usize) -> usize {
    // eager_attention_forward 내부 블록 상한
    const ATTN_BLOCK: usize = 4096;
    // attn_folded / broadcast_sub 임시 / exp 결과가 동시에 존재하는 최악 계수
    const LIVE_COPIES: usize = 3;
    // ViT 가중치 + CUDA 컨텍스트 + 파편화 여유
    const RESERVE: u64 = 400_000_000;
    // 어텐션 이외의 전이 텐서(pos_embed 보간, MLP intermediate 등)를 위해 절반만 씁니다.
    const BUDGET_SHARE: u64 = 2;

    const TILE_MIN: usize = 256;
    const TILE_MAX: usize = 4096;

    if num_heads == 0 || kv_len == 0 || dtype_bytes == 0 {
        return 0;
    }

    let span = kv_len.min(ATTN_BLOCK);
    let bytes_per_q_row = LIVE_COPIES
        .saturating_mul(span)
        .saturating_mul(num_heads)
        .saturating_mul(dtype_bytes);
    if bytes_per_q_row == 0 {
        return 0;
    }

    let free_vram = match crate::utils::gpu_mem_info(0) {
        Some((free, _)) => free,
        None => return TILE_MAX.min(kv_len),
    };

    let usable = free_vram.saturating_sub(RESERVE);
    let budget = usable / BUDGET_SHARE;
    if budget == 0 {
        return TILE_MIN;
    }

    let tile = (budget / bytes_per_q_row as u64) as usize;
    let tile = tile.clamp(TILE_MIN, TILE_MAX);
    tile
}

pub fn eager_attention_forward(
    query_states: &Tensor,
    key_states: &Tensor,
    value_states: &Tensor,
    num_key_value_groups: Option<usize>,
    attention_mask: Option<&Tensor>,
    scaling: f64,
) -> Result<Tensor> {
    let dev = query_states.device();
    let orig_dtype = query_states.dtype();
    
    // 🌟 [VRAM 최적화] F32 연산은 VRAM을 2배로 폭식하므로, Attention 연산 직전에만 BF16으로 다운캐스팅하여 OOM을 원천 차단합니다.
    let target_dtype = if dev.is_cuda_or_rocm() { candle_core::DType::BF16 } else { candle_core::DType::F32 };

    #[cfg(feature = "flash-attn")]
    {
        // 🌟 [ACCEL-CHECK] fused flash-attn 이 꺼져 있거나(CANDLE_FLASH_ATTN=off 등) 이 GPU 의
        //    자가 검증을 통과하지 못하면 아래의 기존 블록 어텐션(GQA 접기 + 블록 온라인 소프트맥스)으로 계산합니다.
        //    (candle 의 비융합 대체 경로는 점수 행렬 전체를 F32 로 만들기 때문에 긴 문맥에서 VRAM 을 많이 씁니다)
        if accel_check::flash_attn_ok(dev, target_dtype, query_states.dim(D::Minus1)?) {
            // Flash Attention은 GQA를 네이티브로 지원하며 BF16/F16을 요구합니다.
            let q = query_states.to_dtype(target_dtype)?.transpose(1, 2)?.contiguous()?;
            let k = key_states.to_dtype(target_dtype)?.transpose(1, 2)?.contiguous()?;
            let v = value_states.to_dtype(target_dtype)?.transpose(1, 2)?.contiguous()?;

            // flash_attn 은 (batch, seq, heads, head_dim) 을 그대로 돌려줍니다.
            // 아래 비-flash 경로와 같은 (b, q_len, h, d) 레이아웃이므로 다시 transpose 하지 않습니다.
            // (예전에는 여기서 transpose(1, 2) 를 한 번 더 해서 호출부의 reshape 가 헤드/토큰을 뒤섞었습니다)
            let attn_output = candle_flash_attn::flash_attn(
                &q, &k, &v,
                scaling as f32,
                attention_mask.is_some(),
            )?;

            return Ok(attn_output.to_dtype(orig_dtype)?.contiguous()?);
        }
    }

    // Part 2 (Pack D): CPU F32 64-Key 패널 스트리밍 어텐션 (N×N 점수 행렬 할당 0, GQA + causal 지원).
    if dev.is_cpu() && orig_dtype == candle_core::DType::F32 && llm_cpu_packed_enabled(dev) {
        let (q_b, q_h, q_l, q_d) = query_states.dims4()?;
        let (_, kv_h, kv_l, _) = key_states.dims4()?;
        if kv_h > 0 && q_h % kv_h == 0 && q_l <= kv_l {
            let q_bshd = query_states.transpose(1, 2)?.contiguous()?;
            let k_bshd = key_states.transpose(1, 2)?.contiguous()?;
            let v_bshd = value_states.transpose(1, 2)?.contiguous()?;
            let qv = q_bshd.flatten_all()?.to_vec1::<f32>()?;
            let kv = k_bshd.flatten_all()?.to_vec1::<f32>()?;
            let vv = v_bshd.flatten_all()?.to_vec1::<f32>()?;
            let q_stride = q_l * q_h * q_d;
            let kv_stride = kv_l * kv_h * q_d;
            let mut out = vec![0.0f32; q_b * q_stride];
            let cfg = premium_discount_cpu_kernels::attn::CpuStreamAttnCfg {
                num_heads: q_h,
                num_kv_heads: kv_h,
                head_dim: q_d,
                scale: scaling as f32,
                causal: attention_mask.is_some(),
                past_offset: kv_l.saturating_sub(q_l),
            };
            for bi in 0..q_b {
                premium_discount_cpu_kernels::attn::stream_attention_f32(
                    &qv[bi * q_stride..(bi + 1) * q_stride],
                    &kv[bi * kv_stride..(bi + 1) * kv_stride],
                    &vv[bi * kv_stride..(bi + 1) * kv_stride],
                    q_l,
                    kv_l,
                    &cfg,
                    &mut out[bi * q_stride..(bi + 1) * q_stride],
                );
            }
            return Ok(Tensor::from_vec(out, (q_b, q_l, q_h, q_d), dev)?);
        }
    }

    {
        let kv_seq_len = key_states.dim(2)?;
        let block_size = 4096;

        // 마스크가 현재 청크 길이만큼만 있으면(이전 이력 없이 만든 causal 마스크) 이력 부분을 0(모두 보임)으로
        // 채워 오른쪽(bottom-right)에 맞춥니다. flash-attn 경로의 causal 과 같은 의미입니다.
        let padded_mask = match attention_mask {
            Some(m) if m.dim(D::Minus1)? < kv_seq_len => {
                let mut pad_shape = m.dims().to_vec();
                let last = pad_shape.len() - 1;
                pad_shape[last] = kv_seq_len - m.dim(D::Minus1)?;
                let pad = Tensor::zeros(pad_shape, m.dtype(), m.device())?;
                Some(Tensor::cat(&[&pad, m], D::Minus1)?)
            }
            _ => None,
        };
        let attention_mask = padded_mask.as_ref().or(attention_mask);

        // [GQA-FOLD] repeat_kv는 K/V 전체를 groups배로 물리 복제합니다.
        // Q의 head 축을 접으면 동일 결과를 복제 없이 얻으므로, VRAM 피크와 대역폭을 함께 절감합니다.
        // 그룹 수를 넘겨받지 못했으면 헤드 수(q 헤드 = kv 헤드 × groups)에서 구합니다.
        let groups = match num_key_value_groups {
            Some(g) => g.max(1),
            None => {
                let (q_heads, kv_heads) = (query_states.dim(1)?, key_states.dim(1)?);
                if kv_heads > 0 && q_heads % kv_heads == 0 { q_heads / kv_heads } else { 1 }
            }
        };

        let q_aligned = query_states.to_dtype(target_dtype)?.contiguous()?;
        let k_aligned = key_states.to_dtype(target_dtype)?.contiguous()?;
        let v_aligned = value_states.to_dtype(target_dtype)?.contiguous()?;

        let (q_b, q_h, q_l, q_d) = q_aligned.dims4()?;
        let kv_h = k_aligned.dim(1)?;
        let q_work = if groups > 1 {
            q_aligned.reshape((q_b, kv_h, groups * q_l, q_d))?
        } else {
            q_aligned.clone()
        };

        // 짧은 문맥이거나 이미지가 작을 경우 기존 방식 사용
        if kv_seq_len <= block_size {
            // [GQA-FOLD] q_work(접힌 Q)로 matmul하여 KV 헤드 수 불일치를 해소합니다.
            // q_work: [b, kv_h, groups*q_l, d], k_aligned^T: [b, kv_h, d, kv_len]
            let attn_folded = q_work.matmul(&k_aligned.transpose(D::Minus2, D::Minus1)?)?;
            let attn_folded = (attn_folded * scaling)?;
            // [UNFOLD-SCORES] [b, kv_h, groups*q_l, kv_len] → [b, q_h, q_l, kv_len]
            let attn_weights = if groups > 1 {
                attn_folded.reshape((q_b, q_h, q_l, kv_seq_len))?
            } else {
                attn_folded
            };
            let attn_weights = match attention_mask {
                None => attn_weights,
                Some(mask) => {
                    let mask_aligned = mask.to_dtype(target_dtype)?;
                    attn_weights.broadcast_add(&mask_aligned)?
                }
            };
            let attn_weights = candle_nn::ops::softmax_last_dim(&attn_weights)?;
            // [GQA-FOLD] P @ V: softmax 결과를 다시 접어서 V와 곱합니다.
            let p_folded = if groups > 1 {
                attn_weights.reshape((q_b, kv_h, groups * q_l, kv_seq_len))?
            } else {
                attn_weights
            };
            let out_folded = p_folded.matmul(&v_aligned)?;
            // [UNFOLD-OUT] [b, kv_h, groups*q_l, d] → [b, q_h, q_l, d]
            let attn_output = if groups > 1 {
                out_folded.reshape((q_b, q_h, q_l, q_d))?
            } else {
                out_folded
            };
            return Ok(attn_output.to_dtype(orig_dtype)?.transpose(1, 2)?.contiguous()?);
        }

        // [FLASH-DECODING] 5만 토큰 이상의 초장문 문맥을 위한 블록 단위 어텐션 최적화
        let num_blocks = (kv_seq_len + block_size - 1) / block_size;
        let mut block_outputs = Vec::with_capacity(num_blocks); 
        let mut block_lse = Vec::with_capacity(num_blocks); 

        for i in 0..num_blocks {
            let start = i * block_size;
            let end = (start + block_size).min(kv_seq_len);
            let block_len = end - start;
            let k_block = k_aligned.narrow(2, start, block_len)?;
            let v_block = v_aligned.narrow(2, start, block_len)?;
            // [GQA-FOLD] q_work로 matmul → [b, kv_h, groups*q_l, block_len]
            let attn_folded = (q_work.matmul(&k_block.transpose(2, 3)?)? * scaling)?;
            // [UNFOLD-SCORES] 마스크 적용을 위해 원래 헤드 배열로 복원
            let attn_weights = if groups > 1 {
                attn_folded.reshape((q_b, q_h, q_l, block_len))?
            } else {
                attn_folded
            };
            let attn_weights = if let Some(mask) = attention_mask {
                let m_len = mask.dim(D::Minus1)?;
                if start < m_len {
                    let m_end = end.min(m_len);
                    let sub_mask = mask.narrow(D::Minus1, start, m_end - start)?;
                    attn_weights.broadcast_add(&sub_mask.to_dtype(target_dtype)?)?
                } else {
                    attn_weights
                }
            } else {
                attn_weights
            };
            let max_logits = attn_weights.max_keepdim(D::Minus1)?;
            let safe_floor = Tensor::new(-10000.0_f32, max_logits.device())?.to_dtype(max_logits.dtype())?.broadcast_as(max_logits.shape())?;
            let max_logits_safe = max_logits.maximum(&safe_floor)?;
            let exp_weights = attn_weights.broadcast_sub(&max_logits_safe)?.exp()?;
            let sum_exp = exp_weights.sum_keepdim(D::Minus1)?;
            // [GQA-FOLD] P @ V: exp_weights를 접어서 V와 곱한 뒤 다시 펴ます.
            let p_folded = if groups > 1 {
                exp_weights.reshape((q_b, kv_h, groups * q_l, block_len))?
            } else {
                exp_weights
            };
            let out_folded = p_folded.matmul(&v_block)?;
            let out_block = if groups > 1 {
                out_folded.reshape((q_b, q_h, q_l, q_d))?
            } else {
                out_folded
            };
            block_outputs.push(out_block);
            block_lse.push((sum_exp, max_logits));
        }

        let (mut current_exp_sum, mut current_max_logit) = block_lse[0].clone();
        let mut final_output = block_outputs[0].clone();

        for i in 1..num_blocks {
            let (next_exp_sum, next_max_logit) = &block_lse[i];
            let out_i = &block_outputs[i];

            let new_max_logit = current_max_logit.broadcast_maximum(next_max_logit)?;
            let exp_a = current_max_logit.broadcast_sub(&new_max_logit)?.exp()?;
            let exp_b = next_max_logit.broadcast_sub(&new_max_logit)?.exp()?;

            final_output = (final_output.broadcast_mul(&exp_a)? + out_i.broadcast_mul(&exp_b)?)?;
            current_exp_sum = (current_exp_sum.broadcast_mul(&exp_a)? + next_exp_sum.broadcast_mul(&exp_b)?)?;
            current_max_logit = new_max_logit;
        }

        let final_output = final_output.broadcast_div(&current_exp_sum)?;
        Ok(final_output.to_dtype(orig_dtype)?.transpose(1, 2)?.contiguous()?)
    }
}

pub fn get_conv2d(
    vb: VarBuilder,
    in_c: usize,
    out_c: usize,
    kernel_size: usize,
    padding: usize,
    stride: usize,
    dilation: usize,
    groups: usize,
    bias: bool,
) -> Result<Conv2d> {
    let cfg = Conv2dConfig {
        padding,
        stride,
        dilation,
        groups,
        cudnn_fwd_algo: None,
    };
    let conv2d = if bias {
        conv2d(in_c, out_c, kernel_size, cfg, vb)?
    } else {
        conv2d_no_bias(in_c, out_c, kernel_size, cfg, vb)?
    };
    Ok(conv2d)
}

pub fn get_conv1d(
    vb: VarBuilder,
    in_c: usize,
    out_c: usize,
    kernel_size: usize,
    padding: usize,
    stride: usize,
    dilation: usize,
    groups: usize,
    bias: bool,
) -> Result<Conv1d> {
    let cfg = Conv1dConfig {
        padding,
        stride,
        dilation,
        groups,
        cudnn_fwd_algo: None,
    };
    let conv1d = if bias {
        conv1d(in_c, out_c, kernel_size, cfg, vb)?
    } else {
        conv1d_no_bias(in_c, out_c, kernel_size, cfg, vb)?
    };
    Ok(conv1d)
}

pub fn get_layer_norm(vb: VarBuilder, eps: f64, dim: usize, affine: bool) -> Result<LayerNorm> {
    let ln_config = LayerNormConfig {
        eps,
        remove_mean: true, // true for layernorm, false for RMSNorm
        affine,            // true for with bias, false for without bias
    };
    let norm = layer_norm(dim, ln_config, vb)?;
    Ok(norm)
}

pub fn get_layer_norm_without_weight(vb: VarBuilder, eps: f64, dim: usize) -> Result<LayerNorm> {
    let weight = Tensor::ones(dim, vb.dtype(), vb.device())?;
    let bias = Tensor::zeros(dim, vb.dtype(), vb.device())?;
    Ok(LayerNorm::new(weight, bias, eps))
}

pub fn get_batch_norm(vb: VarBuilder, eps: f64, dim: usize, affine: bool) -> Result<BatchNorm> {
    let bn_config = BatchNormConfig {
        eps,
        remove_mean: true,
        affine,
        momentum: 0.1,
    };
    let norm = batch_norm(dim, bn_config, vb)?;
    Ok(norm)
}

pub fn deform_conv2d_kernel(
    input: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    offset: &Tensor,
    mask: Option<&Tensor>,
    stride: usize,
    padding: usize,
) -> Result<Tensor> {
    // 不考虑空洞卷积, bs = 1
    let (_, in_c, in_h, in_w) = input.dims4()?;
    let (out_channel, _, ker_h, ker_w) = weight.dims4()?;
    let out_h = ((in_h + 2 * padding - ker_h) / stride) + 1;
    let out_w = ((in_w + 2 * padding - ker_w) / stride) + 1;

    let num_kernels = in_c * out_h * out_w;
    let mask_vec = if let Some(mask) = mask {
        Some(mask.squeeze(0)?.to_vec3::<f32>()?)
    } else {
        None
    };
    let offset_vec = offset.squeeze(0)?.to_vec3::<f32>()?;
    let input_vec = input.squeeze(0)?.to_vec3::<f32>()?;
    let mut columns_vec = vec![vec![0.0f32; out_h * out_w]; in_c * ker_h * ker_w];
    for index in 0..num_kernels {
        let out_x = index % out_w;
        let out_y = (index / out_w) % out_h;
        let in_c = index / (out_w * out_h);
        let out_c = in_c * ker_h * ker_w;

        for i in 0..ker_h {
            for j in 0..ker_w {
                let mask_idx = i * ker_w + j;
                let offset_idx = 2 * mask_idx;
                let mask_value = if mask.is_some() {
                    mask_vec.as_ref().unwrap()[mask_idx][out_y][out_x]
                } else {
                    1.0
                };
                let offset_h = offset_vec[offset_idx][out_y][out_x];
                let offset_w = offset_vec[offset_idx + 1][out_y][out_x];
                let y = ((out_y * stride - padding) + i) as f32 + offset_h;
                let x = ((out_x * stride - padding) + j) as f32 + offset_w;
                let val = if y <= -1.0 || in_h as f32 <= y || x <= -1.0 || in_w as f32 <= x {
                    0.0
                } else {
                    let h_low = y.floor();
                    let w_low = x.floor();
                    let h_high = h_low + 1.0;
                    let w_high = w_low + 1.0;
                    let lh = y - h_low;
                    let lw = x - w_low;
                    let hh = 1.0 - lh;
                    let hw = 1.0 - lw;
                    let w1 = hh * hw;
                    let w2 = hh * lw;
                    let w3 = lh * hw;
                    let w4 = lh * lw;
                    let v1 = if h_low >= 0.0 && w_low >= 0.0 {
                        input_vec[in_c][h_low as usize][w_low as usize]
                    } else {
                        0.0
                    };
                    let v2 = if h_low >= 0.0 && w_high <= (in_w - 1) as f32 {
                        input_vec[in_c][h_low as usize][w_high as usize]
                    } else {
                        0.0
                    };
                    let v3 = if h_high <= (in_h - 1) as f32 && w_low >= 0.0 {
                        input_vec[in_c][h_high as usize][w_low as usize]
                    } else {
                        0.0
                    };
                    let v4 = if h_high <= (in_h - 1) as f32 && w_high <= (in_w - 1) as f32 {
                        input_vec[in_c][h_high as usize][w_high as usize]
                    } else {
                        0.0
                    };
                    w1 * v1 + w2 * v2 + w3 * v3 + w4 * v4
                };
                columns_vec[out_c + i * ker_w + j][out_y * out_w + out_x] = mask_value * val;
            }
        }
    }

    let columns = Tensor::new(columns_vec, weight.device())?;
    let mut out =
        weight
            .flatten_from(1)?
            .matmul(&columns)?
            .reshape((1, out_channel, out_h, out_w))?;
    if let Some(bias) = bias {
        out = out.broadcast_add(bias)?;
    }
    Ok(out)
}

pub struct LlamaModel {
    pub embed_tokens: Embedding,
    layers: Vec<NaiveAttnGateUpDownMLPBlock>,
    norm: RmsNorm,
    rotary_emb: RoPE,
}

impl LlamaModel {
    pub fn new(
        vb: VarBuilder,
        vocab_size: usize,
        hidden_size: usize,
        num_hidden_layers: usize,
        num_attention_heads: usize,
        num_key_value_heads: Option<usize>,
        head_dim: Option<usize>,
        attn_bias: bool,
        attn_pp_name: &str,
        o_proj_pp_name: Option<&str>,
        intermediate_size: usize,
        hidden_act: Activation,
        mlp_bias: bool,
        mlp_pp_name: &str,
        norm_eps: f64,
        input_norm_pp_name: &str,
        post_norm_pp_name: &str,
        rope_theta_base: f32,
    ) -> Result<Self> {
        let embed_tokens = embedding(vocab_size, hidden_size, vb.pp("embed_tokens"))?;
        let mut layers = vec![];
        let vb_layers = vb.pp("layers");
        for i in 0..num_hidden_layers {
            let layers_i = NaiveAttnGateUpDownMLPBlock::new(
                vb_layers.pp(i),
                hidden_size,
                num_attention_heads,
                num_key_value_heads,
                head_dim,
                attn_bias,
                attn_pp_name,
                o_proj_pp_name,
                intermediate_size,
                hidden_act,
                mlp_bias,
                mlp_pp_name,
                norm_eps,
                input_norm_pp_name,
                post_norm_pp_name,
            )?;
            layers.push(layers_i);
        }
        let norm = rms_norm(hidden_size, norm_eps, vb.pp("norm"))?;
        let head_dim = head_dim.unwrap_or(hidden_size / num_attention_heads);
        let rotary_emb = RoPE::new(head_dim, rope_theta_base, vb.device())?;
        Ok(Self {
            embed_tokens,
            layers,
            norm,
            rotary_emb,
        })
    }

    pub fn forward(&mut self, inputs_embeds: &Tensor, seqlen_offset: usize) -> Result<Tensor> {
        let (b_size, seq_len, _) = inputs_embeds.dims3()?;

        let (cos, sin) = self
            .rotary_emb
            .forward(seqlen_offset, seq_len, inputs_embeds.device())?;
        let mut xs = inputs_embeds.clone();
        let attention_mask: Option<Tensor> = {
            if seq_len <= 1 {
                None
            } else {
                Some(prepare_causal_attention_mask(
                    b_size,
                    seq_len,
                    0,
                    xs.device(),
                )?)
            }
        };
        for layer in self.layers.iter_mut() {
            xs = layer.forward(&xs, &cos, &sin, attention_mask.as_ref())?;
        }
        let xs = xs.apply(&self.norm)?;
        Ok(xs)
    }

    pub fn clear_kv_cache(&mut self) {
        for layer in self.layers.iter_mut() {
            layer.clear_kv_cache()
        }
    }
}

pub struct LlamaForCausalLM {
    pub model: LlamaModel,
    lm_head: Linear,
}

impl LlamaForCausalLM {
    pub fn new(
        vb: VarBuilder,
        vocab_size: usize,
        hidden_size: usize,
        num_hidden_layers: usize,
        num_attention_heads: usize,
        num_key_value_heads: Option<usize>,
        head_dim: Option<usize>,
        attn_bias: bool,
        attn_pp_name: &str,
        o_proj_pp_name: Option<&str>,
        intermediate_size: usize,
        hidden_act: Activation,
        mlp_bias: bool,
        mlp_pp_name: &str,
        norm_eps: f64,
        input_norm_pp_name: &str,
        post_norm_pp_name: &str,
        rope_theta_base: f32,
    ) -> Result<Self> {
        let model = LlamaModel::new(
            vb.pp("model"),
            vocab_size,
            hidden_size,
            num_hidden_layers,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            attn_bias,
            attn_pp_name,
            o_proj_pp_name,
            intermediate_size,
            hidden_act,
            mlp_bias,
            mlp_pp_name,
            norm_eps,
            input_norm_pp_name,
            post_norm_pp_name,
            rope_theta_base,
        )?;
        let lm_head = linear_no_bias(hidden_size, vocab_size, vb.pp("lm_head"))?;
        Ok(Self { model, lm_head })
    }

    pub fn forward(&mut self, inputs_embeds: &Tensor, seqlen_offset: usize) -> Result<Tensor> {
        let outputs = self.model.forward(inputs_embeds, seqlen_offset)?;
        let seq_len = outputs.dim(1)?;
        let hidden_state = outputs.narrow(1, seq_len - 1, 1)?;
        let logits = self.lm_head.forward(&hidden_state)?;
        Ok(logits)
    }
    pub fn clear_kv_cache(&mut self) {
        self.model.clear_kv_cache();
    }
}

pub struct GLU {
    dim: usize,
}

impl GLU {
    pub fn new(dim: usize) -> Result<Self> {
        Ok(Self { dim })
    }
    pub fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let x_ = xs.chunk(2, self.dim)?;
        let x_1 = sigmoid(x_[1].as_ref())?;
        let xs = x_1.mul(x_[0].as_ref())?;
        Ok(xs)
    }
}

pub struct GEGLU {
    dim: usize,
}

impl GEGLU {
    pub fn new(dim: usize) -> Result<Self> {
        Ok(Self { dim })
    }
    pub fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let x_ = xs.chunk(2, self.dim)?;
        let x_1 = x_[1].as_ref().gelu()?;
        let xs = x_1.mul(x_[0].as_ref())?;
        Ok(xs)
    }
}

pub struct WNConv1d {
    conv: Conv1d,
}
impl WNConv1d {
    pub fn new(
        vb: VarBuilder,
        in_c: usize,
        out_c: usize,
        kernel_size: usize,
        dilation: usize,
        padding: usize,
        groups: usize,
        stride: usize,
        bias: bool,
    ) -> Result<Self> {
        let in_c = in_c / groups;
        let weight_g = vb.get((out_c, 1, 1), "weight_g")?;
        let weight_v = vb.get((out_c, in_c, kernel_size), "weight_v")?;
        // let bias = vb.get(out_c, "bias").ok();
        let bias = if bias {
            vb.get(out_c, "bias").ok()
        } else {
            None
        };
        let weight_norm = weight_v.sqr()?.sum_keepdim(1)?.sum_keepdim(2)?.sqrt()?;
        let normalized_weight = weight_v.broadcast_div(&weight_norm)?;
        let scaled_weight = normalized_weight.broadcast_mul(&weight_g)?;
        let cfg = Conv1dConfig {
            padding,
            stride,
            dilation,
            groups,
            cudnn_fwd_algo: None,
        };
        let conv = Conv1d::new(scaled_weight, bias, cfg);
        Ok(Self { conv })
    }
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let x = self.conv.forward(x)?;
        Ok(x)
    }
}

pub struct WNConvTranspose1d {
    conv_transpose: ConvTranspose1d,
}

impl WNConvTranspose1d {
    pub fn new(
        vb: VarBuilder,
        in_c: usize,
        out_c: usize,
        dilation: usize,
        kernel_size: usize,
        padding: usize,
        output_padding: usize,
        groups: usize,
        stride: usize,
    ) -> Result<Self> {
        let in_c = in_c / groups;
        let weight_g = vb.get((in_c, 1, 1), "weight_g")?;
        let weight_v = vb.get((in_c, out_c, kernel_size), "weight_v")?;
        let bias = vb.get(out_c, "bias").ok();
        let weight_norm = weight_v.sqr()?.sum_keepdim(1)?.sum_keepdim(2)?.sqrt()?;
        let normalized_weight = weight_v.broadcast_div(&weight_norm)?;
        let scaled_weight = normalized_weight.broadcast_mul(&weight_g)?;
        let config = ConvTranspose1dConfig {
            padding,
            output_padding,
            stride,
            dilation,
            groups,
        };
        let conv_transpose = ConvTranspose1d::new(scaled_weight, bias, config);
        Ok(Self { conv_transpose })
    }
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let x = self.conv_transpose.forward(x)?;
        Ok(x)
    }
}

pub struct Conv2dWithBN {
    conv_0: Conv2d,
    bn_1: BatchNorm,
    bn_with_relu: bool,
}

impl Conv2dWithBN {
    pub fn new(
        vb: VarBuilder,
        in_c: usize,
        out_c: usize,
        ks: usize,
        padding: usize,
        stride: usize,
        bias: bool,
        bn_with_relu: bool,
    ) -> Result<Self> {
        let conv_0 = get_conv2d(vb.pp("0"), in_c, out_c, ks, padding, stride, 1, 1, bias)?;
        let bn_1 = get_batch_norm(vb.pp("1"), 1e-5, out_c, true)?;
        Ok(Self {
            conv_0,
            bn_1,
            bn_with_relu,
        })
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let x = self.conv_0.forward(x)?;
        let mut x = self.bn_1.forward_t(&x, false)?;
        if self.bn_with_relu {
            x = x.relu()?;
        }
        Ok(x)
    }
}

pub struct WNLinear {
    linear: Linear,
}
impl WNLinear {
    pub fn new(vb: VarBuilder, in_dim: usize, out_dim: usize, bias: bool) -> Result<Self> {
        let weight_g = vb.get((out_dim, 1), "weight_g")?;
        let weight_v = vb.get((out_dim, in_dim), "weight_v")?;

        let bias = if bias {
            vb.get(out_dim, "bias").ok()
        } else {
            None
        };
        let weight_norm = weight_v.sqr()?.sum_keepdim(0)?.sqrt()?.affine(1.0, 1e-8)?;
        let normalized_weight = weight_v.broadcast_div(&weight_norm)?;
        let scaled_weight = normalized_weight.broadcast_mul(&weight_g)?;
        let linear = Linear::new(scaled_weight, bias);
        Ok(Self { linear })
    }
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let x = self.linear.forward(x)?;
        Ok(x)
    }
}

pub fn mish(xs: &Tensor) -> Result<Tensor> {
    let tanh = xs.exp()?.affine(1.0, 1.0)?.log()?.tanh()?;
    let xs = xs.mul(&tanh)?;
    Ok(xs)
}

pub fn softplus(xs: &Tensor) -> Result<Tensor> {
    // ln(1 + exp(x))
    Ok((xs.exp()? + 1.0)?.log()?)
}

pub fn softplus_stable(xs: &Tensor) -> Result<Tensor> {
    // max(x, 0) + ln(1 + exp(-abs(x)))
    let zero = Tensor::zeros_like(xs)?;
    let x_max_0 = xs.maximum(&zero)?;
    Ok((xs.abs()?.neg()?.exp()? + 1.0)?.log()?.add(&x_max_0)?)
}

pub fn conv1d_depthwise(input: &Tensor, weight: &Tensor, bias: Option<&Tensor>) -> Result<Tensor> {
    let len_in = input.dim(2)?;
    let weight = weight.squeeze(1)?.to_dtype(input.dtype())?;
    let kernel_size = weight.dim(1)?;

    let len_out = len_in - kernel_size + 1;

    let out = if len_out == 1 {
        // 디코딩 초고속 패스
        input.broadcast_mul(&weight.unsqueeze(0)?)?.sum_keepdim(2)?
    } else {
        // 프리필(Prefill) 처리용 기존 패스
        let mut out = input
            .narrow(2, 0, len_out)?
            .broadcast_mul(&weight.narrow(1, 0, 1)?.unsqueeze(0)?)?;
        for k in 1..kernel_size {
            
            let piece = input.narrow(2, k, len_out)?.broadcast_mul(&weight.narrow(1, k, 1)?.unsqueeze(0)?)?;
            out = out.add(&piece)?;
        }
        out
    };

    match bias {
        None => Ok(out),
        Some(bias) => {
            let b = bias.dims1()?;
            
            let bias = bias.reshape((1, b, 1))?.to_dtype(input.dtype())?;
            Ok(out.broadcast_add(&bias)?)
        }
    }
}
// =====================================================================
// 🌟 [GDN-FUSED] Gated DeltaNet(선형 어텐션) 융합 커널 사용 여부
// ---------------------------------------------------------------------
//  Qwen3.5 / Qwen4-Exp 의 선형 어텐션 혼합기(conv1d + SiLU + L2 norm + 게이트 + delta rule 스캔)를
//  포크의 `candle_core::delta_rule::fused_gated_delta_rule` 한 번의 호출로 계산할지 정합니다.
//  - `LOGIS_GDN_FUSED=0` (또는 off/false/legacy) 이면 기존 텐서 연산 경로를 씁니다. (A/B 비교용)
//  - 포크가 이 장치에 커널을 갖고 있지 않으면(Vulkan/Metal 등) 언제나 기존 경로입니다.
//  - 테스트는 [`set_gdn_fused_override`] 로 같은 프로세스 안에서 두 경로를 번갈아 돌립니다.
// =====================================================================
static GDN_FUSED_OVERRIDE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// 🌟 [GDN-FUSED] 테스트용 강제값. `None` = 환경변수 기본, `Some(true/false)` = 강제로 켜기/끄기.
pub fn set_gdn_fused_override(v: Option<bool>) {
    let code = match v {
        None => 0,
        Some(true) => 1,
        Some(false) => 2,
    };
    GDN_FUSED_OVERRIDE.store(code, std::sync::atomic::Ordering::Relaxed);
}

fn gdn_fused_env() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let v = std::env::var("LOGIS_GDN_FUSED").unwrap_or_default().trim().to_ascii_lowercase();
        let on = !matches!(v.as_str(), "0" | "off" | "false" | "no" | "legacy");
        if !on {
            println!("[GDN-FUSED] LOGIS_GDN_FUSED={v} → 선형 어텐션(Gated DeltaNet)을 기존 텐서 연산 경로로 계산합니다.");
        }
        on
    })
}

/// 🌟 [GDN-FUSED] 이 장치·형상에서 융합 GDN 커널을 쓸지.
pub fn gdn_fused_enabled(device: &candle_core::Device, cfg: &candle_core::delta_rule::GdnConfig) -> bool {
    let want = match GDN_FUSED_OVERRIDE.load(std::sync::atomic::Ordering::Relaxed) {
        1 => true,
        2 => false,
        _ => gdn_fused_env(),
    };
    want && candle_core::delta_rule::fused_gdn_supported_for(device, cfg)
}

/// 🌟 [GDN-FUSED + ACCEL-CHECK] Part 5: 장치·dtype·형상 조합에 대해 `accel_check` 자가 검증 및
/// `LOGIS_FUSED_OPS` 스위치까지 통과했는지 확인합니다.
pub fn gdn_fused_ready(
    device: &candle_core::Device,
    dtype: candle_core::DType,
    cfg: &candle_core::delta_rule::GdnConfig,
) -> bool {
    if !gdn_fused_enabled(device, cfg) {
        return false;
    }
    if matches!(
        device,
        candle_core::Device::Cuda(_)
            | candle_core::Device::Rocm(_)
            | candle_core::Device::Metal(_)
            | candle_core::Device::Vulkan(_)
    ) {
        accel_check::fused_op_ok(
            device,
            accel_check::FusedOpKind::GatedDeltaRule,
            dtype,
            cfg.head_v_dim,
        )
    } else {
        // CPU / Vulkan host-shared 경로에서도 LOGIS_FUSED_OPS=off 또는 고장 주입 시 폴백
        accel_check::fused_op_allowed_cpu(accel_check::FusedOpKind::GatedDeltaRule, device, dtype, cfg.head_v_dim)
    }
}

/// 🌟 [WS-TRIM] 생성 호출·프리필 청크마다 하던 프로세스 작업 집합(working set) 강제 반환.
///
/// 매 호출마다 OS 에 페이지를 토해내게 하면 다음 호출이 같은 페이지를 다시 폴트로 끌어와
/// RAM 사용량이 널뛰고(내렸다 다시 오름) 시간도 듭니다. 기본은 아무것도 하지 않으며,
/// `LOGIS_GEN_WS_TRIM=1` 이면 예전처럼 SetProcessWorkingSetSizeEx / malloc_trim 을 호출합니다.
pub fn legacy_working_set_trim() {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let on = *ON.get_or_init(|| {
        let v = std::env::var("LOGIS_GEN_WS_TRIM").unwrap_or_default().trim().to_ascii_lowercase();
        matches!(v.as_str(), "1" | "on" | "true" | "yes")
    });
    if !on {
        return;
    }
    #[cfg(target_os = "windows")]
    unsafe {
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        use windows_sys::Win32::System::Memory::{SetProcessWorkingSetSizeEx, QUOTA_LIMITS_HARDWS_MIN_DISABLE, QUOTA_LIMITS_HARDWS_MAX_DISABLE};
        let _ = SetProcessWorkingSetSizeEx(GetCurrentProcess(), usize::MAX, usize::MAX, QUOTA_LIMITS_HARDWS_MIN_DISABLE | QUOTA_LIMITS_HARDWS_MAX_DISABLE);
    }
    #[cfg(target_os = "linux")]
    unsafe { extern "C" { fn malloc_trim(pad: usize) -> i32; } malloc_trim(0); }
    #[cfg(target_os = "macos")]
    unsafe { extern "C" { fn malloc_zone_pressure_relief(zone: *mut std::ffi::c_void, goal: usize) -> usize; } malloc_zone_pressure_relief(std::ptr::null_mut(), 0); }
}

#[cfg(test)]
mod audit_balanced_json_tests {
    use super::is_balanced_json_complete;

    #[test]
    fn balanced_json_handles_arrays_fences_and_escapes() {
        assert!(!is_balanced_json_complete("[{\"a\": 1}"));
        assert!(is_balanced_json_complete("[{\"a\": 1}, {\"b\": \"x]y\"}]"));
        assert!(is_balanced_json_complete("```json\n{\"k\": \"v\\\"}\"}\n```"));
        assert!(!is_balanced_json_complete("{\"k\": \"unclosed"));
    }
}
