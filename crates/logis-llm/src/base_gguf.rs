//! 원본 safetensors 를 이 기기에서 한 번 GGUF 로 만드는 두 기본 모델: Qwen3-0.6B, Qwen3.5-2B(그림 입력 포함).
//!
//! 완성된 GGUF 를 받지 않는다. 원본은 세 앱이 함께 쓰는 폴더에 있고(`premium_discount_manifest::models`), 만든 파일은 그 곁의
//! `runtime-q8_0/` 에 둔다. [`lang_gguf`] 의 Qwen3.5-4B(Q4_K_M)와 같은 쓰기 코드 · 준비 표식을 쓴다.
//!
//! - 글: Q8_0(기본), 또는 Qwen3.5-2B 를 그래픽 메모리가 모자란 기기에서 쓸 때 Q4_K_M 피라미드 ([`choose`]). 나머지는 F32
//! - Qwen3-0.6B 는 Q8_0 하나다: 실행 코드가 Q8_0 만 그대로 올리고, 다른 형식은 BF16 으로 풀어 오히려 메모리를 더 쓴다
//! - 그림: 2차원 가중치는 F16, 나머지는 F32. 실행 코드(`models::qwen3vl`)가 읽는 이름(`v.blk.*`, `mm.*`)으로 적는다
//! - 예전 판이 받아 둔 GGUF 가 폴더에 있으면 그대로 쓴다

use anyhow::{anyhow, bail, Context, Result};
use candle_core::quantized::GgmlDType;
use candle_core::{DType, Device, Tensor};
use serde_json::Value;
use std::collections::HashSet;
use std::path::{Path, PathBuf};

use crate::lang_gguf::{self, Meta, Out, Precision, StSet};
use crate::models::qwen3_5::generate::Qwen3_5GenerateModel;

pub const VISION_FILE: &str = "mmproj-f16.gguf";
const VISION_READY: &str = "READY-vision";
const RECIPE_QWEN3: &str = "qwen3-q8_0/1";
const RECIPE_VISION: &str = "qwen35-vision-f16/1";

type Progress<'a> = &'a (dyn Fn(u64, u64) + Sync);

/// 폴더 바로 아래의 GGUF (예전 판이 받은 것)
fn older_gguf(dir: &Path, vision: bool) -> Option<PathBuf> {
    let files = std::fs::read_dir(dir).ok()?.flatten().map(|e| e.path());
    let mut found: Vec<PathBuf> = files
        .filter(|p| p.extension().is_some_and(|e| e == "gguf") && p.is_file())
        .filter(|p| p.file_name().is_some_and(|n| n.to_string_lossy().contains("mmproj")) == vision)
        .collect();
    found.sort();
    found.into_iter().next()
}

fn architecture(dir: &Path) -> Result<String> {
    let config = lang_gguf::read_json(&dir.join("config.json"))?;
    Ok(config.get("model_type").and_then(Value::as_str).unwrap_or_default().to_string())
}

/// 이 폴더의 원본을 GGUF 로 만드는 규칙이 있는가
pub fn converts(dir: &Path) -> bool {
    matches!(architecture(dir).as_deref(), Ok("qwen3" | "qwen3_5")) && lang_gguf::weight_files(dir).is_ok()
}

/// 그래픽 메모리가 이만큼 더 있어야 Q8_0 을 고른다 (KV 캐시와 작업 공간). Qwen3.5-4B 를 고르는 규칙과 같다.
const HEADROOM: u64 = 1_500_000_000;
/// 정밀도를 직접 정한다: `q8`, `q4`. 비우면 남은 그래픽 메모리로 고른다.
pub const PRECISION_ENV: &str = "LOGIS_BASE_PRECISION";

/// Qwen3.5-2B 의 정밀도. 올리기 직전에 부른다: 다른 모델을 내린 뒤에도 Q8_0 이 들어가지 않을 때만 Q4_K_M 을 쓴다.
pub fn choose(dir: &Path, device: &Device) -> Precision {
    match std::env::var(PRECISION_ENV).unwrap_or_default().trim().to_ascii_lowercase().as_str() {
        "q4" | "q4km" | "q4_k_m" => return Precision::Q4KM,
        "q8" | "q8_0" => return Precision::Q8,
        _ => {}
    }
    let free = crate::utils::device_utils::device_vram_snapshot(device).map(|s| s.effective_free_bytes());
    fits(text_bytes(dir), free)
}

/// 메모리를 잴 수 없으면(CPU) Q8_0
fn fits(q8_bytes: u64, free: Option<u64>) -> Precision {
    match free {
        Some(free) if free < q8_bytes.saturating_add(HEADROOM) => Precision::Q4KM,
        _ => Precision::Q8,
    }
}

/// 글 모델의 Q8_0 GGUF. 이미 있으면 그 길, 없으면 원본에서 만든다.
pub fn text_gguf(dir: &Path, progress: Progress) -> Result<PathBuf> {
    text_gguf_as(dir, Precision::Q8, progress)
}

/// `precision` 의 GGUF. 정밀도마다 폴더가 달라(`runtime-q8_0`, `runtime-q4km`) 함께 있을 수 있다.
pub fn text_gguf_as(dir: &Path, precision: Precision, progress: Progress) -> Result<PathBuf> {
    if let Some(file) = older_gguf(dir, false) {
        return Ok(file);
    }
    match architecture(dir)?.as_str() {
        "qwen3" => prepare_qwen3(dir, progress),
        "qwen3_5" => lang_gguf::prepare_for(dir, precision, progress),
        other => bail!("{dir:?}: '{other}' 원본을 GGUF 로 만드는 규칙이 없습니다"),
    }
}

/// Q8_0 글 모델 파일의 크기 (메모리 예산). 아직 만들지 않았으면 원본에서 어림한다 (BF16 → Q8_0 은 34/64).
pub fn text_bytes(dir: &Path) -> u64 {
    let size = |p: &Path| std::fs::metadata(p).map(|m| m.len()).unwrap_or(0);
    let made = older_gguf(dir, false).map_or_else(|| lang_gguf::runtime_bytes_for(dir, Precision::Q8), |p| size(&p));
    if made > 0 {
        return made;
    }
    let original: u64 = std::fs::read_dir(dir)
        .map(|files| files.flatten().map(|e| e.path()).filter(|p| p.extension().is_some_and(|e| e == "safetensors")).map(|p| size(&p)).sum())
        .unwrap_or(0);
    original / 64 * 34
}

/// Qwen3.5 기본 모델을 올린다. 만든 GGUF 는 토크나이저 병합 규칙을 담지 않으므로 원본의 `tokenizer.json` 을 쓴다.
pub fn load_qwen35(dir: &Path, vision: bool, device: &Device) -> Result<Qwen3_5GenerateModel> {
    let text = text_gguf_as(dir, choose(dir, device), &|_, _| {})?;
    let picture = if vision { vision_gguf(dir)? } else { None };
    let path = |p: &Path| p.to_str().map(str::to_string).ok_or_else(|| anyhow!("경로를 UTF-8 로 읽을 수 없습니다: {p:?}"));
    let picture = picture.as_deref().map(path).transpose()?;
    let text = path(&text)?;
    if text.contains(lang_gguf::RUNTIME_DIR_Q8) || text.contains(lang_gguf::RUNTIME_DIR) {
        return lang_gguf::load_with_original_settings(dir, Path::new(&text), picture.as_deref(), device);
    }
    Qwen3_5GenerateModel::init_from_gguf(&text, picture.as_deref(), Some(device))
}

fn tensor_names(prefix: &str, i: usize) -> [(String, String); 11] {
    let pair = |gguf: &str, src: &str| (format!("blk.{i}.{gguf}.weight"), format!("{prefix}layers.{i}.{src}.weight"));
    [
        pair("attn_norm", "input_layernorm"),
        pair("ffn_norm", "post_attention_layernorm"),
        pair("attn_q_norm", "self_attn.q_norm"),
        pair("attn_k_norm", "self_attn.k_norm"),
        pair("attn_q", "self_attn.q_proj"),
        pair("attn_k", "self_attn.k_proj"),
        pair("attn_v", "self_attn.v_proj"),
        pair("attn_output", "self_attn.o_proj"),
        pair("ffn_gate", "mlp.gate_proj"),
        pair("ffn_up", "mlp.up_proj"),
        pair("ffn_down", "mlp.down_proj"),
    ]
}

fn prepare_qwen3(dir: &Path, progress: Progress) -> Result<PathBuf> {
    let out = lang_gguf::runtime_gguf_for(dir, Precision::Q8);
    if ready(&out, RECIPE_QWEN3, dir) {
        return Ok(out);
    }
    let _guard = premium_discount_manifest::models::lock(dir)?;
    if ready(&out, RECIPE_QWEN3, dir) {
        return Ok(out);
    }
    let config = lang_gguf::read_json(&dir.join("config.json"))?;
    let number = |key: &str| config.get(key).and_then(Value::as_u64).ok_or_else(|| anyhow!("config.json 에 {key} 가 없습니다"));
    let st = StSet::open_dir(dir)?;
    let mut names = vec![("token_embd.weight".to_string(), "model.embed_tokens.weight".to_string())];
    for i in 0..number("num_hidden_layers")? as usize {
        names.extend(tensor_names("model.", i));
    }
    names.push(("output_norm.weight".into(), "model.norm.weight".into()));
    // 묶인 출력 투영은 임베딩과 같은 값이라 적지 않는다 (실행 코드가 임베딩을 쓴다)
    let tied = config.get("tie_word_embeddings").and_then(Value::as_bool).unwrap_or(false);
    if !tied {
        names.push(("output.weight".into(), "lm_head.weight".into()));
    }
    let used: HashSet<&str> = names.iter().map(|(_, src)| src.as_str()).collect();
    if let Some(stray) = st.names().into_iter().find(|n| !used.contains(n.as_str()) && !(tied && n == "lm_head.weight")) {
        bail!("{stray} 를 GGUF 로 옮기는 규칙이 없습니다");
    }
    let mut outs = Vec::new();
    for (gguf, src) in &names {
        let shape = st.shape(src).with_context(|| format!("원본에 {src} 가 없습니다"))?;
        let store = if shape.len() == 2 && shape[1] % GgmlDType::Q8_0.block_size() == 0 { Out::Q8 } else { Out::F32 };
        outs.push((gguf.clone(), shape, store));
    }
    let meta = vec![
        ("general.architecture", Meta::Str("qwen3".into())),
        ("general.name", Meta::Str(folder_name(dir))),
        ("general.alignment", Meta::U32(lang_gguf::ALIGN as u32)),
        ("qwen3.block_count", Meta::U32(number("num_hidden_layers")? as u32)),
        ("qwen3.embedding_length", Meta::U32(number("hidden_size")? as u32)),
        ("logis.recipe", Meta::Str(RECIPE_QWEN3.into())),
    ];
    lang_gguf::write_gguf(&out, &meta, &outs, progress, &mut |i| st.load(&names[i].1))?;
    mark_ready(&out, RECIPE_QWEN3, dir)?;
    Ok(out)
}

/// 그림 입력 부분의 GGUF. 원본에 그림 부분이 없으면 None.
pub fn vision_gguf(dir: &Path) -> Result<Option<PathBuf>> {
    if older_gguf(dir, false).is_some() {
        return Ok(older_gguf(dir, true));
    }
    let config = lang_gguf::read_json(&dir.join("config.json"))?;
    let Some(v) = config.get("vision_config").filter(|v| v.is_object()) else { return Ok(None) };
    let out = lang_gguf::runtime_dir_for(dir, Precision::Q8).join(VISION_FILE);
    if vision_ready(&out, dir) {
        return Ok(Some(out));
    }
    let _guard = premium_discount_manifest::models::lock(dir)?;
    if vision_ready(&out, dir) {
        return Ok(Some(out));
    }
    let number = |key: &str| v.get(key).and_then(Value::as_u64).ok_or_else(|| anyhow!("config.json vision_config 에 {key} 가 없습니다"));
    let (depth, patch, positions) = (number("depth")? as usize, number("patch_size")?, number("num_position_embeddings")?);
    let stacked: Vec<u64> = v.get("deepstack_visual_indexes").and_then(Value::as_array).map(|a| a.iter().filter_map(Value::as_u64).collect()).unwrap_or_default();
    let st = StSet::open_dir(dir)?;
    let all: HashSet<String> = st.names();
    let prefix = ["model.visual.", "visual."].into_iter().find(|p| all.iter().any(|n| n.starts_with(p))).ok_or_else(|| anyhow!("원본에 그림 부분의 가중치가 없습니다"))?;

    // (GGUF 이름, 원본 이름, 시간 축에서 고를 조각)
    let mut plan: Vec<(String, String, Option<usize>)> = Vec::new();
    let mut add = |gguf: String, src: String| {
        for part in ["weight", "bias"] {
            plan.push((format!("{gguf}.{part}"), format!("{prefix}{src}.{part}"), None));
        }
    };
    for i in 0..depth {
        for (gguf, src) in [("ln1", "norm1"), ("ln2", "norm2"), ("attn_qkv", "attn.qkv"), ("attn_out", "attn.proj"), ("ffn_up", "mlp.linear_fc1"), ("ffn_down", "mlp.linear_fc2")] {
            add(format!("v.blk.{i}.{gguf}"), format!("blocks.{i}.{src}"));
        }
    }
    add("v.post_ln".into(), "merger.norm".into());
    add("mm.0".into(), "merger.linear_fc1".into());
    add("mm.2".into(), "merger.linear_fc2".into());
    for (k, layer) in stacked.iter().enumerate() {
        for (gguf, src) in [("norm", "norm"), ("fc1", "linear_fc1"), ("fc2", "linear_fc2")] {
            add(format!("v.deepstack.{layer}.{gguf}"), format!("deepstack_merger_list.{k}.{src}"));
        }
    }
    plan.push(("v.position_embd.weight".into(), format!("{prefix}pos_embed.weight"), None));
    plan.push(("v.patch_embd.bias".into(), format!("{prefix}patch_embed.proj.bias"), None));
    // 두 프레임을 묶는 3차원 합성곱을 프레임마다 하나씩 적는다
    for (gguf, frame) in [("v.patch_embd.weight", 0), ("v.patch_embd.weight.1", 1)] {
        plan.push((gguf.into(), format!("{prefix}patch_embed.proj.weight"), Some(frame)));
    }
    let used: HashSet<&str> = plan.iter().map(|(_, src, _)| src.as_str()).collect();
    if let Some(stray) = all.iter().find(|n| n.starts_with(prefix) && !used.contains(n.as_str())) {
        bail!("{stray} 를 GGUF 로 옮기는 규칙이 없습니다");
    }
    let mut outs = Vec::new();
    for (gguf, src, frame) in &plan {
        let mut shape = st.shape(src).with_context(|| format!("원본에 {src} 가 없습니다"))?;
        if frame.is_some() {
            if shape.len() != 5 || shape[2] != 2 {
                bail!("{src} 의 형상 {shape:?} 은 두 프레임 합성곱이 아닙니다");
            }
            shape.remove(2);
        }
        let store = if shape.len() == 2 && gguf != "v.position_embd.weight" { Out::F16 } else { Out::F32 };
        outs.push((gguf.clone(), shape, store));
    }
    let side = (positions as f64).sqrt() as u64;
    let layers: Vec<bool> = (0..depth as u64).map(|i| stacked.contains(&i)).collect();
    let meta = vec![
        ("general.architecture", Meta::Str("clip".into())),
        ("general.name", Meta::Str(folder_name(dir))),
        ("general.alignment", Meta::U32(lang_gguf::ALIGN as u32)),
        ("clip.has_vision_encoder", Meta::Bool(true)),
        ("clip.projector_type", Meta::Str("qwen3vl_merger".into())),
        ("clip.use_gelu", Meta::Bool(true)),
        ("clip.vision.projection_dim", Meta::U32(number("out_hidden_size")? as u32)),
        ("clip.vision.image_size", Meta::U32((side * patch) as u32)),
        ("clip.vision.patch_size", Meta::U32(patch as u32)),
        ("clip.vision.embedding_length", Meta::U32(number("hidden_size")? as u32)),
        ("clip.vision.feed_forward_length", Meta::U32(number("intermediate_size")? as u32)),
        ("clip.vision.block_count", Meta::U32(depth as u32)),
        ("clip.vision.attention.head_count", Meta::U32(number("num_heads")? as u32)),
        ("clip.vision.spatial_merge_size", Meta::U32(number("spatial_merge_size")? as u32)),
        ("clip.vision.attention.layer_norm_epsilon", Meta::F32(1e-6)),
        ("clip.vision.is_deepstack_layers", Meta::ArrBool(layers)),
        ("logis.recipe", Meta::Str(RECIPE_VISION.into())),
    ];
    lang_gguf::write_gguf(&out, &meta, &outs, &|_, _| {}, &mut |i| {
        let (_, src, frame) = &plan[i];
        let t: Tensor = st.load(src)?.to_dtype(DType::F32)?;
        Ok(match frame {
            Some(f) => t.narrow(2, *f, 1)?.squeeze(2)?.contiguous()?,
            None => t,
        })
    })?;
    std::fs::write(out.with_file_name(VISION_READY), vision_key(&out, dir)?)?;
    Ok(Some(out))
}

fn folder_name(dir: &Path) -> String {
    dir.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()
}

fn ready(out: &Path, recipe: &str, dir: &Path) -> bool {
    let made = std::fs::metadata(out).map(|m| m.len()).unwrap_or(0);
    let mark = std::fs::read_to_string(out.with_file_name(lang_gguf::READY_JSON_FILE)).ok().and_then(|t| serde_json::from_str::<Value>(&t).ok());
    let Some(mark) = mark.filter(|_| made > 0) else { return false };
    let source = lang_gguf::source_bytes(dir).unwrap_or(0);
    mark["recipe"] == recipe && mark["gguf_bytes"] == made && (source == 0 || mark["source_bytes"] == source)
}

fn mark_ready(out: &Path, recipe: &str, dir: &Path) -> Result<()> {
    let mark = serde_json::json!({"recipe": recipe, "gguf_bytes": std::fs::metadata(out)?.len(), "source_bytes": lang_gguf::source_bytes(dir)?});
    Ok(std::fs::write(out.with_file_name(lang_gguf::READY_JSON_FILE), serde_json::to_string_pretty(&mark)?)?)
}

fn vision_key(out: &Path, dir: &Path) -> Result<String> {
    Ok(format!("{RECIPE_VISION}|{}|src={}", std::fs::metadata(out)?.len(), lang_gguf::source_bytes(dir)?))
}

fn vision_ready(out: &Path, dir: &Path) -> bool {
    let mark = std::fs::read_to_string(out.with_file_name(VISION_READY)).unwrap_or_default();
    !mark.is_empty() && vision_key(out, dir).is_ok_and(|key| key == mark)
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::quantized::gguf_file::Content;
    use std::collections::HashMap;

    fn temp(tag: &str) -> PathBuf {
        let since = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let dir = std::env::temp_dir().join(format!("logis-base-gguf-{tag}-{}-{since}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn ramp(shape: &[usize]) -> Tensor {
        let n: usize = shape.iter().product();
        Tensor::from_vec((0..n).map(|i| (i as f32 * 0.37).sin()).collect::<Vec<f32>>(), shape, &Device::Cpu).unwrap().to_dtype(DType::BF16).unwrap()
    }

    fn save(dir: &Path, file: &str, tensors: Vec<(String, Tensor)>) {
        candle_core::safetensors::save(&tensors.into_iter().collect::<HashMap<_, _>>(), dir.join(file)).unwrap();
    }

    /// 만든 파일에서 텐서를 읽어 원본과의 가장 큰 차이를 본다
    fn worst(file: &Path, name: &str, original: &Tensor) -> f32 {
        let mut f = std::fs::File::open(file).unwrap();
        let content = Content::read(&mut f).unwrap();
        let made = content.tensor(&mut f, name, &Device::Cpu).unwrap().dequantize(&Device::Cpu).unwrap();
        assert_eq!(made.dims(), original.dims(), "{name}");
        (made - original.to_dtype(DType::F32).unwrap()).unwrap().abs().unwrap().flatten_all().unwrap().max(0).unwrap().to_scalar::<f32>().unwrap()
    }

    fn small_qwen3(dir: &Path) -> Vec<(String, Tensor)> {
        let config = r#"{"model_type":"qwen3","num_hidden_layers":1,"hidden_size":64,"tie_word_embeddings":true}"#;
        std::fs::write(dir.join("config.json"), config).unwrap();
        let mut tensors = vec![("model.embed_tokens.weight".to_string(), ramp(&[10, 64])), ("model.norm.weight".into(), ramp(&[64])), ("lm_head.weight".into(), ramp(&[10, 64]))];
        for (_, src) in tensor_names("model.", 0) {
            let shape: &[usize] = if src.contains("norm") { &[64] } else { &[32, 64] };
            tensors.push((src, ramp(shape)));
        }
        save(dir, "model.safetensors", tensors.clone());
        tensors
    }

    #[test]
    fn the_original_becomes_a_gguf_once_and_again_when_it_changes() {
        let dir = temp("qwen3");
        let tensors = small_qwen3(&dir);
        assert!(converts(&dir));
        let made = text_gguf(&dir, &|_, _| {}).unwrap();
        for (gguf, src) in tensor_names("model.", 0) {
            let original = &tensors.iter().find(|(n, _)| *n == src).unwrap().1;
            let limit = if original.rank() == 2 { 0.005 } else { 0.0 };
            assert!(worst(&made, &gguf, original) <= limit, "{gguf}");
        }
        let content = Content::read(&mut std::fs::File::open(&made).unwrap()).unwrap();
        assert!(!content.tensor_infos.contains_key("output.weight"), "묶인 출력 투영은 적지 않는다");
        assert_eq!(text_bytes(&dir), std::fs::metadata(&made).unwrap().len());

        let time = |p: &Path| std::fs::metadata(p).unwrap().modified().unwrap();
        let first = time(&made);
        assert_eq!(text_gguf(&dir, &|_, _| {}).unwrap(), made);
        assert_eq!(time(&made), first, "두 번 만들지 않는다");

        let mut changed = tensors;
        changed.retain(|(n, _)| n != "lm_head.weight");
        save(&dir, "model.safetensors", changed);
        text_gguf(&dir, &|_, _| {}).unwrap();
        assert!(time(&made) > first, "원본이 바뀌면 다시 만든다");
    }

    #[test]
    fn the_small_pyramid_is_chosen_only_when_q8_does_not_fit() {
        const GB: u64 = 1_000_000_000;
        assert_eq!(fits(2 * GB, Some(8 * GB)), Precision::Q8);
        assert_eq!(fits(2 * GB, Some(3 * GB)), Precision::Q4KM);
        assert_eq!(fits(2 * GB, None), Precision::Q8);
    }

    #[test]
    fn a_tensor_without_a_rule_stops_the_conversion() {
        let dir = temp("stray");
        let mut tensors = small_qwen3(&dir);
        tensors.push(("model.layers.0.self_attn.q_proj.bias".into(), ramp(&[32])));
        save(&dir, "model.safetensors", tensors);
        let error = text_gguf(&dir, &|_, _| {}).unwrap_err().to_string();
        assert!(error.contains("q_proj.bias"), "{error}");
    }

    #[test]
    fn a_gguf_an_older_version_fetched_is_used_as_it_is() {
        let dir = temp("older");
        std::fs::write(dir.join("Qwen3-0.6B-Q8_0.gguf"), b"old").unwrap();
        std::fs::write(dir.join("mmproj-BF16.gguf"), b"old").unwrap();
        assert_eq!(text_gguf(&dir, &|_, _| {}).unwrap(), dir.join("Qwen3-0.6B-Q8_0.gguf"));
        assert_eq!(vision_gguf(&dir).unwrap(), Some(dir.join("mmproj-BF16.gguf")));
        assert_eq!(text_bytes(&dir), 3);
    }

    #[test]
    fn the_picture_part_keeps_both_frames_of_the_patch_embedding() {
        let dir = temp("vision");
        std::fs::write(
            dir.join("config.json"),
            r#"{"model_type":"qwen3_5","vision_config":{"depth":1,"hidden_size":32,"intermediate_size":64,"num_heads":2,"num_position_embeddings":16,"out_hidden_size":64,"patch_size":4,"spatial_merge_size":2,"deepstack_visual_indexes":[]}}"#,
        )
        .unwrap();
        let shapes: [(&str, &[usize]); 11] = [
            ("blocks.0.norm1", &[32]),
            ("blocks.0.norm2", &[32]),
            ("blocks.0.attn.qkv", &[96, 32]),
            ("blocks.0.attn.proj", &[32, 32]),
            ("blocks.0.mlp.linear_fc1", &[64, 32]),
            ("blocks.0.mlp.linear_fc2", &[32, 64]),
            ("merger.norm", &[32]),
            ("merger.linear_fc1", &[128, 128]),
            ("merger.linear_fc2", &[64, 128]),
            ("patch_embed.proj", &[32, 3, 2, 4, 4]),
            ("pos_embed", &[16, 32]),
        ];
        let mut tensors = Vec::new();
        for (name, shape) in shapes {
            tensors.push((format!("model.visual.{name}.weight"), ramp(shape)));
            if name != "pos_embed" {
                tensors.push((format!("model.visual.{name}.bias"), ramp(&shape[..1])));
            }
        }
        save(&dir, "model.safetensors", tensors.clone());
        let made = vision_gguf(&dir).unwrap().unwrap();
        let of = |name: &str| tensors.iter().find(|(n, _)| n == name).unwrap().1.clone();
        let patch = of("model.visual.patch_embed.proj.weight");
        for (gguf, frame) in [("v.patch_embd.weight", 0), ("v.patch_embd.weight.1", 1)] {
            assert_eq!(worst(&made, gguf, &patch.narrow(2, frame, 1).unwrap().squeeze(2).unwrap()), 0.0);
        }
        assert_eq!(worst(&made, "v.blk.0.ffn_down.weight", &of("model.visual.blocks.0.mlp.linear_fc2.weight")), 0.0);
        assert_eq!(worst(&made, "mm.2.bias", &of("model.visual.merger.linear_fc2.bias")), 0.0);
        let content = Content::read(&mut std::fs::File::open(&made).unwrap()).unwrap();
        assert_eq!(content.metadata["clip.vision.image_size"].to_u32().unwrap(), 16);
        assert_eq!(content.metadata["clip.vision.is_deepstack_layers"].to_vec().unwrap().len(), 1);
    }
}
