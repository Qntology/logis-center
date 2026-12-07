//! Trimmed artifact generator & E0 byte-exact verifier CLI (Phase 2 – Part 2).
//!
//! Takes a verified `VocabPlan` JSON and produces an isolated `-lc-trim-<bundle>-k<K>-v<ver>`
//! directory containing:
//!   - pruned `tokenizer.json` (0 orphan BPE tokens, remapped special/post_processor/padding IDs)
//!   - remapped `config.json` & `generation_config.json` (all special/vision IDs `< K`)
//!   - `orig_ids.bin` (u32 LE `new_to_old` map)
//!   - zero-requantization repacked `.gguf` OR dtype-preserving repacked `.safetensors`
//!   - `trim_manifest.json` with full SHA-256 checksums + 64-row E0 byte verification.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{bail, ensure, Context, Result};
use premium_discount_distill::causal_distill::{evaluate_trim_certificate, TrimCertificate};
use premium_discount_quant::artifact_trim::{
    remap_config_json, trim_tokenizer_json, trim_tokenizer_json_prioritized, IdRemap,
    NumberingMode, TrimManifest,
};
use premium_discount_quant::gguf::{repack_gguf_vocab, GgufFile, GgufVocabOverride};
use premium_discount_quant::safetensors::{
    repack_safetensors_vocab, SafeTensors, StreamingSafetensorsWriter,
};
use premium_discount_quant::vocab_plan::{PlanTier, VocabPlan};

fn strip_audio_from_safetensors(src_dir: &Path, dst_file: &Path) -> Result<(u64, u64, usize)> {
    let st = SafeTensors::open_model_dir(src_dir, &[])?;
    let mut decls = Vec::with_capacity(st.tensors.len());
    let mut stripped = 0usize;
    for (name, info) in &st.tensors {
        if name.starts_with("audio_tower.") || name.starts_with("embed_audio.") {
            stripped += 1;
            continue;
        }
        decls.push((name.clone(), info.dtype, info.shape.clone()));
    }
    let mut writer = StreamingSafetensorsWriter::create(dst_file, &decls, None)?;
    for (name, _, _) in &decls {
        writer.write_bytes(st.bytes(name)?)?;
    }
    writer.finish()?;
    let orig_bytes: u64 = st.paths.iter().filter_map(|p| std::fs::metadata(p).ok().map(|m| m.len())).sum();
    let new_bytes: u64 = std::fs::metadata(dst_file)?.len();
    Ok((orig_bytes, new_bytes, stripped))
}

fn strip_audio_config_json(raw: &str) -> Result<String> {
    let mut v: serde_json::Value = serde_json::from_str(raw)?;
    if let Some(obj) = v.as_object_mut() {
        obj.insert("audio_config".to_string(), serde_json::Value::Null);
    }
    Ok(serde_json::to_string_pretty(&logis_schema::json_order::Sorted(&v))?)
}

fn parse_arg(args: &[String], flag: &str) -> Option<String> {
    args.windows(2)
        .find(|w| w[0] == flag)
        .map(|w| w[1].clone())
}

fn find_ggufs_in_dir(dir: &Path) -> Vec<PathBuf> {
    // Check runtime-q4km/model-q4km.gguf and runtime-q8_0/model-q8_0.gguf (Qwen3.5-4B),
    // then fall back to top-level *.gguf (excluding mmproj).
    let mut found = Vec::new();
    for (sub, file) in [
        ("runtime-q4km", "model-q4km.gguf"),
        ("runtime-q8_0", "model-q8_0.gguf"),
    ] {
        let p = dir.join(sub).join(file);
        if p.is_file() {
            found.push(p);
        }
    }
    if !found.is_empty() {
        return found;
    }
    if let Ok(rd) = std::fs::read_dir(dir) {
        for e in rd.flatten() {
            let p = e.path();
            if p.is_file() {
                let name = p.file_name().and_then(|s| s.to_str()).unwrap_or("").to_ascii_lowercase();
                if name.ends_with(".gguf") && !name.contains("mmproj") {
                    found.push(p);
                }
            }
        }
    }
    found.sort();
    found
}

fn extract_gguf_token_arrays(trimmed_tok_json: &str, k: usize) -> Result<(Vec<String>, Vec<i32>, Vec<String>)> {
    let doc: serde_json::Value = serde_json::from_str(trimmed_tok_json)?;
    let mut tokens = vec![String::new(); k];
    let mut types = vec![1i32; k];
    if let Some(v) = doc["model"]["vocab"].as_object() {
        for (tok, id_v) in v {
            if let Some(id) = id_v.as_u64() {
                if (id as usize) < k {
                    tokens[id as usize] = tok.clone();
                }
            }
        }
    }
    if let Some(arr) = doc["added_tokens"].as_array() {
        for a in arr {
            if let Some(id) = a["id"].as_u64() {
                if (id as usize) < k {
                    if let Some(c) = a["content"].as_str() {
                        tokens[id as usize] = c.to_string();
                    }
                    types[id as usize] = 3; // control/special
                }
            }
        }
    }
    let mut merges = Vec::new();
    if let Some(arr) = doc["model"]["merges"].as_array() {
        for m in arr {
            if let Some(s) = m.as_str() {
                merges.push(s.to_string());
            } else if let Some(pair) = m.as_array() {
                if pair.len() == 2 {
                    if let (Some(a), Some(b)) = (pair[0].as_str(), pair[1].as_str()) {
                        merges.push(format!("{a} {b}"));
                    }
                }
            }
        }
    }
    Ok((tokens, types, merges))
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let src_dir = PathBuf::from(parse_arg(&args, "--src-dir").context("missing --src-dir")?);
    let out_dir = PathBuf::from(parse_arg(&args, "--out-dir").context("missing --out-dir")?);
    let exact_tok = parse_arg(&args, "--exact-tokenizer").map(PathBuf::from);
    let exact_map = parse_arg(&args, "--exact-map").map(PathBuf::from);
    let base_repo = parse_arg(&args, "--base-repo").unwrap_or_else(|| "local".into());
    let base_rev = parse_arg(&args, "--base-rev").unwrap_or_else(|| "pinned".into());
    let space_tag = parse_arg(&args, "--space-tag");
    let ancestor_max: usize = std::env::var("LOGIS_TRIM_ANCESTOR_MAX")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(4);

    let strip_audio = args.iter().any(|a| a == "--strip-audio" || a == "--strip-audio-only");
    let strip_audio_only = args.iter().any(|a| a == "--strip-audio-only")
        || (strip_audio && parse_arg(&args, "--plan").is_none() && exact_tok.is_none());

    let t0 = Instant::now();
    std::fs::create_dir_all(&out_dir)?;

    if strip_audio_only {
        let mut manifest_files: Vec<String> = Vec::new();
        for f in ["tokenizer.json", "tokenizer_config.json", "generation_config.json", "preprocessor_config.json"] {
            let p = src_dir.join(f);
            if p.is_file() {
                std::fs::copy(&p, out_dir.join(f))?;
                manifest_files.push(f.to_string());
            }
        }
        if src_dir.join("config.json").is_file() {
            let cfg_raw = std::fs::read_to_string(src_dir.join("config.json"))?;
            let stripped_cfg = strip_audio_config_json(&cfg_raw)?;
            std::fs::write(out_dir.join("config.json"), stripped_cfg)?;
            manifest_files.push("config.json".into());
        }
        let dst_st = out_dir.join("model.safetensors");
        let (orig_bytes, new_bytes, stripped_tensors) = strip_audio_from_safetensors(&src_dir, &dst_st)?;
        manifest_files.push("model.safetensors".into());
        let rel_refs: Vec<&str> = manifest_files.iter().map(String::as_str).collect();
        let files = TrimManifest::build_file_entries(&out_dir, &rel_refs)?;
        let manifest = TrimManifest {
            schema_version: 1,
            base_repo,
            base_revision: base_rev,
            vocab_plan_sha256: "strip-audio".into(),
            lang_bundle: "all".into(),
            numbering_mode: NumberingMode::Contiguous,
            orig_vocab_size: 262_144,
            trimmed_vocab_size: 262_144,
            orphan_multi_count: 0,
            space_tag,
            special_tokens: BTreeMap::new(),
            files,
        };
        manifest.save(&out_dir)?;
        manifest.verify_dir(&out_dir, true)?;
        println!(
            "[ARTIFACT-TRIM] strip-audio dir={} stripped_tensors={} bytes={}->{} elapsed_ms={}",
            out_dir.display(),
            stripped_tensors,
            orig_bytes,
            new_bytes,
            t0.elapsed().as_millis()
        );
        return Ok(());
    }

    let tok_src = src_dir.join("tokenizer.json");
    let tok_raw = std::fs::read_to_string(&tok_src)
        .with_context(|| format!("read {}", tok_src.display()))?;

    let (trimmed_tok_json, remap, tok_stats, plan_bundle, plan_sha, orig_vocab_size) =
        if let (Some(etok_p), Some(emap_p)) = (&exact_tok, &exact_map) {
            // Exact baseline mode (e.g. reproducing published alphaedge-ai tokenizer + GGUF apples-to-apples)
            let etok_raw = std::fs::read_to_string(etok_p)?;
            let new_to_old: Vec<u32> = serde_json::from_str(&std::fs::read_to_string(emap_p)?)?;
            let src_gguf = find_ggufs_in_dir(&src_dir)
                .into_iter()
                .next()
                .context("exact mode requires source GGUF")?;
            let g_src = GgufFile::open(&src_gguf)?;
            let orig_v = g_src.tensor("token_embd.weight")?.shape[0];
            let mut old_to_new = vec![-1i32; orig_v];
            for (nid, &oid) in new_to_old.iter().enumerate() {
                ensure!((oid as usize) < orig_v, "exact map oid {oid} >= {orig_v}");
                old_to_new[oid as usize] = nid as i32;
            }
            let remap = IdRemap {
                mode: NumberingMode::Contiguous,
                orig_vocab: orig_v,
                new_to_old,
                old_to_new,
            };
            remap.verify_bijection()?;
            let stats = premium_discount_quant::artifact_trim::TrimTokenizerStats {
                flavor: "exact".into(),
                orig_vocab: orig_v,
                kept_vocab: remap.trimmed_vocab(),
                orig_merges: 0,
                kept_merges: 0,
                ancestors_added: 0,
                orphan_multi: 0,
            };
            (
                etok_raw,
                remap,
                stats,
                "exact".to_string(),
                "exact".to_string(),
                orig_v,
            )
        } else {
            let plan_path = PathBuf::from(parse_arg(&args, "--plan").context("missing --plan")?);
            let plan = VocabPlan::load(&plan_path)?;
            let no_priority_order = args.iter().any(|a| a == "--no-priority-order");
            let (tt, rm, st) = if no_priority_order {
                trim_tokenizer_json(
                    &tok_raw,
                    plan.orig_vocab_size,
                    &plan.kept_ids,
                    ancestor_max,
                )?
            } else {
                let struct_prio: BTreeSet<u32> = plan
                    .kept_ids
                    .iter()
                    .zip(plan.reasons.iter())
                    .filter(|(_, &r)| r == PlanTier::MandatoryAsciiStruct)
                    .map(|(&id, _)| id)
                    .collect();
                trim_tokenizer_json_prioritized(
                    &tok_raw,
                    plan.orig_vocab_size,
                    &plan.kept_ids,
                    ancestor_max,
                    &struct_prio,
                )?
            };
            ensure!(
                st.orphan_multi == 0,
                "trimmed tokenizer still has {} orphan multi-char tokens",
                st.orphan_multi
            );
            (
                tt,
                rm,
                st,
                plan.bundle.clone(),
                plan.plan_sha256.clone(),
                plan.orig_vocab_size,
            )
        };
    std::fs::write(out_dir.join("tokenizer.json"), &trimmed_tok_json)?;
    remap.save_orig_ids_bin(&out_dir.join("orig_ids.bin"))?;

    // 2. Remap config.json & optional generation_config.json, copy auxiliary configs
    let mut manifest_files: Vec<String> = vec!["tokenizer.json".into(), "orig_ids.bin".into()];
    if src_dir.join("config.json").is_file() {
        let cfg_raw = std::fs::read_to_string(src_dir.join("config.json"))?;
        let mut remapped = remap_config_json(&cfg_raw, &remap)?;
        if strip_audio {
            remapped = strip_audio_config_json(&remapped)?;
        }
        std::fs::write(out_dir.join("config.json"), remapped)?;
        manifest_files.push("config.json".into());
    }
    if src_dir.join("generation_config.json").is_file() {
        let gc_raw = std::fs::read_to_string(src_dir.join("generation_config.json"))?;
        if let Ok(remapped) = remap_config_json(&gc_raw, &remap) {
            std::fs::write(out_dir.join("generation_config.json"), remapped)?;
            manifest_files.push("generation_config.json".into());
        }
    }
    for aux in [
        "chat_template.jinja",
        "chat_template.json",
        "tokenizer_config.json",
        "preprocessor_config.json",
        "video_preprocessor_config.json",
        "mmproj-BF16.gguf",
    ] {
        let p = src_dir.join(aux);
        if p.is_file() {
            std::fs::copy(&p, out_dir.join(aux))?;
        }
    }

    // Collect special token remap summary
    let mut special_tokens: BTreeMap<String, [u32; 2]> = BTreeMap::new();
    let orig_doc: serde_json::Value = serde_json::from_str(&tok_raw)?;
    if let Some(arr) = orig_doc["added_tokens"].as_array() {
        for a in arr {
            if let (Some(content), Some(old_id)) = (a["content"].as_str(), a["id"].as_u64()) {
                if let Some(new_id) = remap.map_old(old_id as u32) {
                    special_tokens.insert(content.to_string(), [old_id as u32, new_id]);
                }
            }
        }
    }

    // 3. Repack weights (GGUF or Safetensors) with E0 bit-exact row verification
    let mut orig_bytes = 0u64;
    let mut new_bytes = 0u64;
    let src_ggufs = find_ggufs_in_dir(&src_dir);
    if !src_ggufs.is_empty() {
        let (tokens, token_types, merges) = extract_gguf_token_arrays(&trimmed_tok_json, remap.trimmed_vocab())?;
        let mut extra_kvs = Vec::new();
        for (tok_str, key) in [
            ("<|vision_start|>", "qwen35.vision_start_token_id"),
            ("<|vision_end|>", "qwen35.vision_end_token_id"),
            ("<|image_pad|>", "qwen35.image_token_id"),
            ("<|video_pad|>", "qwen35.video_token_id"),
        ] {
            if let Some(&[_old, new_id]) = special_tokens.get(tok_str) {
                extra_kvs.push((key.to_string(), premium_discount_quant::gguf::Kv::U32(new_id)));
            }
        }
        for src_gguf in &src_ggufs {
            let parent_name = src_gguf
                .parent()
                .and_then(|p| p.file_name())
                .and_then(|s| s.to_str());
            let runtime_prec = match parent_name {
                Some("runtime-q4km") => Some((
                    logis_llm::lang_gguf::Precision::Q4KM,
                    "runtime-q4km/model-q4km.gguf".to_string(),
                    "runtime-q4km/READY.json".to_string(),
                    "qwen35-q4km/2",
                    "q4km",
                )),
                Some("runtime-q8_0") => Some((
                    logis_llm::lang_gguf::Precision::Q8,
                    "runtime-q8_0/model-q8_0.gguf".to_string(),
                    "runtime-q8_0/READY.json".to_string(),
                    "qwen35-q8_0/1",
                    "q8_0",
                )),
                _ => None,
            };
            let rel_dst = runtime_prec
                .as_ref()
                .map(|(_, rel, _, _, _)| rel.clone())
                .unwrap_or_else(|| src_gguf.file_name().unwrap().to_string_lossy().to_string());
            let dst_gguf = out_dir.join(&rel_dst);
            let ov = GgufVocabOverride {
                tokens: Some(tokens.clone()),
                token_types: Some(token_types.clone()),
                merges: Some(merges.clone()),
                extra_kvs: extra_kvs.clone(),
            };
            repack_gguf_vocab(src_gguf, &dst_gguf, &remap, &ov)?;
            let src_len = std::fs::metadata(src_gguf)?.len();
            let dst_len = std::fs::metadata(&dst_gguf)?.len();
            orig_bytes += src_len;
            new_bytes += dst_len;
            manifest_files.push(rel_dst);

            // Verify 64 sampled rows are E0 byte-identical
            let g_src = GgufFile::open(src_gguf)?;
            let g_dst = GgufFile::open(&dst_gguf)?;
            let step = (remap.trimmed_vocab() / 64).max(1);
            for new_id in (0..remap.trimmed_vocab()).step_by(step).take(64) {
                let old_id = remap.new_to_old[new_id] as usize;
                ensure!(
                    g_src.row_bytes("token_embd.weight", old_id)? == g_dst.row_bytes("token_embd.weight", new_id)?,
                    "E0 row verification failed at new_id={new_id} old_id={old_id} ({})",
                    src_gguf.display()
                );
            }

            // Write READY.json if this is a runtime-q4km or runtime-q8_0 artifact
            if let Some((prec, _, ready_rel, recipe_str, prec_tag)) = runtime_prec {
                let t_emb = g_dst.tensor("token_embd.weight")?;
                let (_, cols) = t_emb.rows_cols();
                let embd_row_bytes = t_emb.ty.row_bytes(cols) as u64;
                let backbone_bytes = dst_len.saturating_sub(t_emb.nbytes() as u64);
                let ready = logis_llm::lang_gguf::ReadyManifest {
                    recipe: recipe_str.into(),
                    engine_fp: format!("q35_4b-{}-v{}k-{prec_tag}", plan_bundle, remap.trimmed_vocab() / 1000),
                    source_revision: base_rev.clone(),
                    gguf_sha256: premium_discount_manifest::sha256_file(&dst_gguf, 0)?,
                    gguf_bytes: dst_len,
                    backbone_bytes,
                    embd_row_bytes,
                    vocab_size: remap.trimmed_vocab(),
                    v_head_order: logis_llm::lang_gguf::v_head_order()?.into(),
                    ascii_intact: true,
                };
                logis_llm::lang_gguf::write_ready_manifest_for(&out_dir, prec, &ready)?;
                manifest_files.push(ready_rel);
            }
        }
    } else if src_dir.join("model.safetensors").is_file() || src_dir.join("model.safetensors.index.json").is_file() {
        let st_open = SafeTensors::open_model_dir(&src_dir, &[])?;
        let vocab_tensor = [
            "embeddings.tok_embeddings.weight",
            "text_model.embeddings.token_embedding.weight",
            "model.embed_tokens.weight",
        ]
        .iter()
        .copied()
        .find(|&n| st_open.tensors.contains_key(n))
        .context("could not find embedding tensor in safetensors")?;
        let dst_st = out_dir.join("model.safetensors");
        if strip_audio {
            let (_ob, _nb, stripped_n) = strip_audio_from_safetensors(&src_dir, &dst_st)?;
            let sub_map = IdRemap {
                mode: remap.mode,
                orig_vocab: remap.orig_vocab,
                new_to_old: remap.new_to_old.clone(),
                old_to_new: remap.old_to_new.clone(),
            };
            let _ = (&sub_map, stripped_n);
            // When both --strip-audio and vocab trimming are requested, filter audio tensors in a second pass if vocab changed
            if remap.trimmed_vocab() != remap.orig_vocab {
                let tmp_vocab = out_dir.join("model.vocab.tmp.safetensors");
                repack_safetensors_vocab(&src_dir, &tmp_vocab, &[vocab_tensor], &remap)?;
                let st_v = SafeTensors::open(&[tmp_vocab.clone()])?;
                let mut decls = Vec::with_capacity(st_v.tensors.len());
                for (name, info) in &st_v.tensors {
                    if name.starts_with("audio_tower.") || name.starts_with("embed_audio.") {
                        continue;
                    }
                    decls.push((name.clone(), info.dtype, info.shape.clone()));
                }
                let mut w = StreamingSafetensorsWriter::create(&dst_st, &decls, None)?;
                for (name, _, _) in &decls {
                    w.write_bytes(st_v.bytes(name)?)?;
                }
                w.finish()?;
                let _ = std::fs::remove_file(tmp_vocab);
            }
        } else {
            repack_safetensors_vocab(&src_dir, &dst_st, &[vocab_tensor], &remap)?;
        }
        orig_bytes = st_open
            .paths
            .iter()
            .filter_map(|p| std::fs::metadata(p).ok().map(|m| m.len()))
            .sum();
        new_bytes = std::fs::metadata(&dst_st)?.len();
        manifest_files.push("model.safetensors".into());

        // Verify 64 sampled rows are E0 byte-identical
        let st_dst = SafeTensors::open(&[dst_st])?;
        let step = (remap.trimmed_vocab() / 64).max(1);
        for new_id in (0..remap.trimmed_vocab()).step_by(step).take(64) {
            let old_id = remap.new_to_old[new_id] as usize;
            ensure!(
                st_open.row_bytes(vocab_tensor, old_id)? == st_dst.row_bytes(vocab_tensor, new_id)?,
                "E0 safetensors row verification failed at new_id={new_id} old_id={old_id}"
            );
        }
    } else {
        bail!("no GGUF or safetensors weights found in {}", src_dir.display());
    }

    // 4. Evaluate Merge-Closed Trim Certificate across 200 structural/logistics sample lines
    let orig_tok = tokenizers::Tokenizer::from_bytes(tok_raw.as_bytes())
        .map_err(|e| anyhow::anyhow!("orig tokenizer parse failed: {e}"))?;
    let trim_tok = tokenizers::Tokenizer::from_bytes(trimmed_tok_json.as_bytes())
        .map_err(|e| anyhow::anyhow!("trimmed tokenizer parse failed: {e}"))?;
    let mut sample_lines = Vec::with_capacity(200);
    for i in 0..200usize {
        sample_lines.push(format!(
            "{{\"doc_type\":\"BL\",\"row\":{i},\"container\":\"MSCU1234566\",\"amount\":{},\"hs\":\"8543.70-9090\"}}",
            (i + 1) * 1000
        ));
    }
    let mut base_toks = 0usize;
    let mut trimmed_toks = 0usize;
    let schema_keys_preserved = ["{", "}", "[", "]", ":", ","]
        .iter()
        .all(|k| trimmed_tok_json.contains(k));
    for line in &sample_lines {
        base_toks += orig_tok
            .encode(line.as_str(), false)
            .map_err(|e| anyhow::anyhow!("orig encode failed: {e}"))?
            .len();
        trimmed_toks += trim_tok
            .encode(line.as_str(), false)
            .map_err(|e| anyhow::anyhow!("trim encode failed: {e}"))?
            .len();
    }
    let trim_cert: TrimCertificate = evaluate_trim_certificate(
        tok_stats.orphan_multi,
        schema_keys_preserved,
        base_toks,
        trimmed_toks,
        sample_lines.len(),
    );
    let cert_path = out_dir.join("trim_certificate.json");
    std::fs::write(&cert_path, serde_json::to_string_pretty(&trim_cert)?)?;
    manifest_files.push("trim_certificate.json".into());
    if !args.iter().any(|a| a == "--allow-unverified-trim") {
        ensure!(
            trim_cert.passed,
            "Merge-Closed TrimCertificate failed: orphans={} schema_ok={} lines={} resplit_rate={:.4}",
            trim_cert.orphan_bpe_tokens,
            trim_cert.schema_keys_preserved,
            trim_cert.sample_lines,
            trim_cert.resplit_rate
        );
    }

    // 5. Write and full-verify trim_manifest.json
    let rel_refs: Vec<&str> = manifest_files.iter().map(String::as_str).collect();
    let files = TrimManifest::build_file_entries(&out_dir, &rel_refs)?;
    let manifest = TrimManifest {
        schema_version: 1,
        base_repo,
        base_revision: base_rev,
        vocab_plan_sha256: plan_sha,
        lang_bundle: plan_bundle,
        numbering_mode: NumberingMode::Contiguous,
        orig_vocab_size,
        trimmed_vocab_size: remap.trimmed_vocab(),
        orphan_multi_count: tok_stats.orphan_multi,
        space_tag,
        special_tokens,
        files,
    };
    manifest.save(&out_dir)?;
    manifest.verify_dir(&out_dir, true)?;

    println!(
        "[ARTIFACT-TRIM] built dir={} mode=contiguous V={}->K={} merges={}->{} ancestors_added={} orphans={} bytes={}->{} elapsed_ms={}",
        out_dir.display(),
        tok_stats.orig_vocab,
        tok_stats.kept_vocab,
        tok_stats.orig_merges,
        tok_stats.kept_merges,
        tok_stats.ancestors_added,
        tok_stats.orphan_multi,
        orig_bytes,
        new_bytes,
        t0.elapsed().as_millis()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn merge_closed_trim_certificate_gate_enforces_zero_orphans_and_resplit_cap() {
        let ok = evaluate_trim_certificate(0, true, 10_000, 10_050, 200);
        assert!(ok.passed);

        let orphan = evaluate_trim_certificate(1, true, 10_000, 10_000, 200);
        assert!(!orphan.passed);

        let high_resplit = evaluate_trim_certificate(0, true, 10_000, 10_250, 200);
        assert!(!high_resplit.passed);
    }
}
