//! benchbridge_v1 JSONL adapter for logis-center.
//!
//! Implements the benchmark harness JSONL commands:
//! - `bench_perforate_text`: lv-core's deterministic paragraph perforation.
//! - `bench_search_scope`: BM25 + Mrl256Bank/CSLS + AdaptiveScopeBoost hybrid
//!   scope search over caller-provided documents or a built-in scope corpus.
//! - `bench_pug_extract`: logis-pug's HTML5 scraper path with the
//!   `has_data_bearing_descendant` guard preserving form-control values.

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::io::{self, BufRead, Write};
use std::path::Path;

use logis_pug::utils::ai_utils::indexing_leaf_label;
use logis_pug::utils::parsing::{convert_to_clean_pug, PugMode};
use logis_schema::logistics_domain::{
    matches_trade_line_predicates, LineItemPredicate,
};
use logis_search::sparse::SparseIndex;
use lv_core::gemma_embed::{EmbedIntent, GemmaEmbedder, GemmaPart, Role};
use premium_discount_distill::mrl::EmbedModelFamily;
use premium_discount_distill::mrl_bank::Mrl256Bank;
use premium_discount_nms::scope::AdaptiveScopeBoost;
use serde_json::{json, Value};

const BUILTIN_SCOPES: &[(&str, &str)] = &[
    ("scope:invoice", "commercial invoice customs value seller buyer"),
    ("scope:packing_list", "packing list carton weight dimensions"),
    ("scope:bill_of_lading", "bill of lading vessel port shipment"),
    ("scope:certificate_of_origin", "certificate of origin country exporter"),
    ("scope:letter_of_credit", "letter of credit UCP 600 bank"),
    ("scope:insurance", "insurance policy cargo coverage"),
    ("scope:customs_declaration", "customs declaration HS code tariff"),
    ("scope:inspection_certificate", "inspection certificate quality quantity"),
];
const GEMMA_SPACE_TAG: &str = "gemma2-distill-768-v1";
const DETERMINISTIC_SPACE_TAG: &str = "deterministic_768";

struct ResidentEmbedder {
    embedder: GemmaEmbedder,
    backend: String,
    embed_space_tag: String,
}

thread_local! {
    /// Lazy per-process resident state; released explicitly by shutdown commands.
    static RESIDENT_EMBEDDER: RefCell<Option<ResidentEmbedder>> = const { RefCell::new(None) };
}

fn create_embedder() -> Result<(GemmaEmbedder, String, String), (String, String)> {
    let model_dir = std::env::var("BENCH_LOGIS_CENTER_MODEL")
        .ok()
        .or_else(|| std::env::var("BENCH_LOUIS_VISION_MODEL").ok())
        .or_else(|| std::env::var("PD_MODEL_DIR").ok());
    if let Some(dir) = model_dir {
        let path = Path::new(&dir);
        if !path.is_dir() {
            return Err((
                "not_ready".to_string(),
                format!("model directory does not exist: {dir}"),
            ));
        }
        let embedder = GemmaEmbedder::load(path).map_err(|error| {
            (
                "not_ready".to_string(),
                format!("failed to load GemmaEmbedder: {error}"),
            )
        })?;
        return Ok((embedder, "gemma".to_string(), GEMMA_SPACE_TAG.to_string()));
    }
    Ok((
        GemmaEmbedder::deterministic_for_tests(0xC0FFEE),
        "deterministic_768".to_string(),
        DETERMINISTIC_SPACE_TAG.to_string(),
    ))
}

fn with_resident_embedder<T>(
    f: impl FnOnce(&GemmaEmbedder, &str, &str) -> Result<T, String>,
) -> Result<T, (String, String)> {
    RESIDENT_EMBEDDER.with(|slot| {
        if slot.borrow().is_none() {
            let (embedder, backend, embed_space_tag) = create_embedder()?;
            *slot.borrow_mut() = Some(ResidentEmbedder {
                embedder,
                backend,
                embed_space_tag,
            });
        }
        let state = slot.borrow();
        let state = state
            .as_ref()
            .expect("resident embedder must be initialized");
        f(&state.embedder, &state.backend, &state.embed_space_tag)
            .map_err(|message| ("internal".to_string(), message))
    })
}

fn resident_is_loaded() -> bool {
    RESIDENT_EMBEDDER.with(|slot| slot.borrow().is_some())
}

fn shutdown_resident() -> bool {
    RESIDENT_EMBEDDER.with(|slot| {
        let loaded = slot.borrow_mut().take();
        let released = loaded.is_some();
        if let Some(state) = loaded {
            state.embedder.release_all_slots_for_hold_gate();
            drop(state);
        }
        released
    })
}

fn embed_text(
    embedder: &GemmaEmbedder,
    text: &str,
    role: Role,
) -> Result<(Vec<f32>, String), String> {
    let (vector, mode) = embedder
        .embed_parts_auto(&[GemmaPart::Text(text)], EmbedIntent::CanonicalShared, role)
        .map_err(|error| error.to_string())?;
    Ok((vector, format!("{mode:?}")))
}

fn arg_str(args: &Value, key: &str) -> Option<String> {
    args.get(key).and_then(|v| v.as_str()).map(|s| s.to_string())
}

fn value_text(value: &Value) -> Option<String> {
    match value {
        Value::String(text) => Some(text.clone()),
        Value::Number(number) => Some(number.to_string()),
        Value::Bool(flag) => Some(flag.to_string()),
        _ => None,
    }
}

fn document_text(doc: &Value) -> String {
    if let Some(text) = doc.as_str() {
        return text.to_string();
    }
    if let Some(object) = doc.as_object() {
        for key in ["text", "value", "description", "content"] {
            if let Some(text) = object.get(key).and_then(value_text) {
                return text;
            }
        }
    }
    String::new()
}

fn numeric_value(value: &Value) -> Option<f64> {
    value
        .as_f64()
        .or_else(|| value.as_str().and_then(|raw| raw.trim().parse().ok()))
}

fn predicate_from_args(args: &Value) -> Option<LineItemPredicate> {
    let predicate = args
        .get("line_item_predicate")
        .or_else(|| args.get("predicate"))?;
    if !predicate.is_object() {
        return None;
    }
    let text_field = |keys: &[&str]| {
        keys.iter()
            .find_map(|key| predicate.get(*key).and_then(Value::as_str))
            .map(str::to_string)
    };
    let number_field = |keys: &[&str]| {
        keys.iter()
            .find_map(|key| predicate.get(*key).and_then(numeric_value))
    };
    Some(LineItemPredicate {
        origin_country: text_field(&["origin_country", "origin"]),
        hs_prefix: text_field(&["hs_prefix", "hs"]),
        max_unit_price: number_field(&["max_unit_price", "max_price"]),
        min_unit_price: number_field(&["min_unit_price", "min_price"]),
        keyword: text_field(&["keyword"]),
        sku: text_field(&["sku"]),
    })
}

fn scope_label_matches(raw: &str) -> bool {
    matches!(
        raw.trim().to_ascii_lowercase().as_str(),
        "checkpoint" | "checkpoint_l1" | "in_scope" | "current" | "active"
    )
}

fn document_in_scope(
    doc: &Value,
    id: &str,
    in_scope_ids: &HashSet<String>,
    all_in_scope: bool,
) -> bool {
    all_in_scope
        || in_scope_ids.contains(id)
        || doc
            .get("in_scope")
            .and_then(Value::as_bool)
            .unwrap_or(false)
        || doc
            .get("scope")
            .and_then(Value::as_str)
            .is_some_and(scope_label_matches)
}

struct SearchDoc {
    id: String,
    text: String,
    indexed_text: String,
    mode: String,
    cc: String,
    doc_type: String,
    leaf_label: Option<String>,
    in_scope: bool,
    matched_lines: Option<Value>,
}

fn parse_pug_mode(raw: Option<&str>) -> Result<PugMode, (String, String)> {
    match raw.unwrap_or("full_content").to_ascii_lowercase().as_str() {
        "full" | "full_content" => Ok(PugMode::FullContent),
        "structure_only" | "structure" => Ok(PugMode::StructureOnly),
        "detail" | "detail_mode" => Ok(PugMode::DetailMode),
        "thead" | "thead_mode" => Ok(PugMode::TheadMode),
        "list" | "list_mode" => Ok(PugMode::ListMode),
        "no_attributes" | "no_attributes_mode" => Ok(PugMode::NoAttributesMode),
        "action" | "action_mode" => Ok(PugMode::ActionMode),
        other => Err((
            "invalid_input".to_string(),
            format!("unknown pug mode: {other}"),
        )),
    }
}

fn capabilities() -> Value {
    json!({
        "protocol": "benchbridge_v1",
        "project": "logis-center",
        "commands": [
            {"cmd": "bench_capabilities", "status": "implemented"},
            {"cmd": "bench_perforate_text", "status": "implemented"},
            {"cmd": "bench_search_scope", "status": "implemented"},
            {"cmd": "bench_pug_extract", "status": "implemented"},
            {"cmd": "cmd_shutdown", "status": "implemented"},
            {"cmd": "bench_shutdown", "status": "implemented"}
        ],
        "notes": [
            "bench_search_scope combines logis-search BM25 with Mrl256Bank + CSLS, AdaptiveScopeBoost and indexing_leaf_label; it is not the LanceDB app index",
            "bench_search_scope supports line_item_predicate (SD-NN-05) evaluated per row, never across rows",
            "bench_perforate_text uses lv-core deterministic paragraph selection",
            "bench_pug_extract uses logis-pug scraper HTML5 + has_data_bearing_descendant guard"
        ],
        "embed_metadata_fields": ["embed_space_tag", "embed_mode", "backend"],
        "model_env": ["BENCH_LOGIS_CENTER_MODEL", "BENCH_LOUIS_VISION_MODEL", "PD_MODEL_DIR"],
        "fallback": "deterministic_768 when no model directory is set",
        "resident_state": "lazy_per_process",
        "shutdown_commands": ["cmd_shutdown", "bench_shutdown"]
    })
}

fn perforate(args: &Value) -> Result<Value, (String, String)> {
    let text = arg_str(args, "text")
        .ok_or_else(|| ("invalid_input".to_string(), "text is required".to_string()))?;
    let max_ratio = args
        .get("max_ratio")
        .and_then(|v| v.as_f64())
        .unwrap_or(0.65)
        .clamp(0.05, 1.0) as f32;
    let selected = lv_core::gemma_embed::select_perforated_document_text(&text, max_ratio);
    Ok(json!({
        "text": selected,
        "original_chars": text.chars().count(),
        "max_ratio": max_ratio,
    }))
}

fn search_scope(args: &Value) -> Result<Value, (String, String)> {
    let query = arg_str(args, "query")
        .ok_or_else(|| ("invalid_input".to_string(), "query is required".to_string()))?;
    let top_k = args
        .get("top_k")
        .and_then(|v| v.as_u64())
        .unwrap_or(5)
        .clamp(1, 50) as usize;
    let predicate = predicate_from_args(args);
    let in_scope_ids: HashSet<String> = args
        .get("in_scope_ids")
        .and_then(|value| value.as_array())
        .map(|items| {
            items
                .iter()
                .filter_map(Value::as_str)
                .map(str::to_string)
                .collect()
        })
        .unwrap_or_default();
    let all_in_scope = args
        .get("in_scope")
        .and_then(Value::as_bool)
        .unwrap_or(false);

    let mut docs: Vec<SearchDoc> = Vec::new();
    if let Some(documents) = args.get("documents").and_then(|v| v.as_array()) {
        for (idx, doc) in documents.iter().enumerate() {
            let id = doc
                .get("id")
                .and_then(Value::as_str)
                .map(str::to_string)
                .unwrap_or_else(|| format!("doc:{idx}"));
            let mut matched_lines = None;
            if let Some(predicate) = &predicate {
                let has_rows = ["trade_lines", "line_items", "items"]
                    .iter()
                    .any(|key| doc.get(*key).is_some_and(Value::is_array));
                let row_doc = if has_rows {
                    doc.clone()
                } else if doc.is_object() {
                    json!({"line_items": [doc]})
                } else {
                    Value::Null
                };
                let hits = if row_doc.is_object() {
                    matches_trade_line_predicates(&row_doc, predicate)
                } else {
                    Vec::new()
                };
                if hits.is_empty() {
                    continue;
                }
                matched_lines = Some(json!(hits));
            }
            let text = document_text(doc);
            let doc_lang = doc
                .get("doc_lang")
                .and_then(Value::as_str)
                .unwrap_or("en");
            let page_type = doc
                .get("page_type")
                .and_then(Value::as_str)
                .unwrap_or("");
            let field_name = ["field_name", "field", "property"]
                .iter()
                .find_map(|key| doc.get(*key).and_then(Value::as_str))
                .filter(|name| !name.trim().is_empty());
            let leaf_label =
                field_name.map(|field| indexing_leaf_label(doc_lang, page_type, field));
            let value = doc.get("value").and_then(value_text);
            let indexed_text = match (&leaf_label, value.as_deref()) {
                (Some(label), Some(value)) if !value.is_empty() => {
                    format!("{label} {value}")
                }
                (Some(label), _) if !text.is_empty() => format!("{label} {text}"),
                _ => text.clone(),
            };
            docs.push(SearchDoc {
                id: id.clone(),
                text,
                indexed_text,
                mode: doc
                    .get("mode")
                    .and_then(Value::as_str)
                    .unwrap_or("default")
                    .to_string(),
                cc: doc
                    .get("cc")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string(),
                doc_type: doc
                    .get("doc_type")
                    .and_then(Value::as_str)
                    .unwrap_or("document")
                    .to_string(),
                leaf_label,
                in_scope: document_in_scope(doc, &id, &in_scope_ids, all_in_scope),
                matched_lines,
            });
        }
    } else {
        for (id, text) in BUILTIN_SCOPES {
            docs.push(SearchDoc {
                id: (*id).to_string(),
                text: (*text).to_string(),
                indexed_text: (*text).to_string(),
                mode: "scope".to_string(),
                cc: String::new(),
                doc_type: "scope".to_string(),
                leaf_label: None,
                in_scope: all_in_scope,
                matched_lines: None,
            });
        }
    }

    let corpus_size = docs.len();
    let mut response = json!({
        "query": query,
        "top_k": top_k,
        "corpus_size": corpus_size,
        "method": "hybrid_mrl256_csls_adaptive_scope",
        "sparse_method": "bm25_sparse",
        "dense_method": "mrl256_q8_aef_csls",
        "probe": false,
        "csls": true,
        "scope_boost": "AdaptiveScopeBoost::CHECKPOINT_L1",
        "indexing_leaf_label": true,
        "row_predicate": {
            "applied": predicate.is_some(),
            "matched_documents": corpus_size,
        },
        "results": [],
    });
    if docs.is_empty() {
        return Ok(response);
    }

    let query_text = query.clone();
    let texts: Vec<String> = docs.iter().map(|doc| doc.indexed_text.clone()).collect();
    let (query_vector, document_vectors, backend, embed_space_tag, embed_mode) =
        with_resident_embedder(|embedder, backend, embed_space_tag| {
            let (query_vector, query_mode) =
                embed_text(embedder, &query_text, Role::Query)?;
            let mut document_vectors = Vec::with_capacity(texts.len());
            for text in &texts {
                let (vector, _) = embed_text(embedder, text, Role::Document)?;
                document_vectors.push(vector);
            }
            Ok((
                query_vector,
                document_vectors,
                backend.to_string(),
                embed_space_tag.to_string(),
                query_mode,
            ))
        })?;

    let mut bank = Mrl256Bank::new(EmbedModelFamily::MrlNative768, 768)
        .map_err(|error| ("internal".to_string(), error.to_string()))?;
    for vector in &document_vectors {
        bank.push_vector(vector)
            .map_err(|error| ("internal".to_string(), error.to_string()))?;
    }
    let csls_k = bank.len().saturating_sub(1).min(10);
    bank.build_csls_cache(csls_k);
    let dense_hits = bank
        .search_top_k(&query_vector, docs.len(), 128, true, None)
        .map_err(|error| ("internal".to_string(), error.to_string()))?;

    let mut sparse_index = SparseIndex::new();
    for doc in &docs {
        sparse_index.upsert_text(
            &doc.id,
            &doc.mode,
            &doc.cc,
            &doc.doc_type,
            &doc.indexed_text,
        );
    }
    let sparse_hits = sparse_index.search_text(&query, docs.len(), None, None, None);
    let sparse_map: HashMap<String, f32> = sparse_hits.into_iter().collect();
    let sparse_max = sparse_map.values().copied().fold(0.0f32, f32::max);
    let dense_min = dense_hits
        .iter()
        .map(|(_, score)| *score)
        .fold(f32::INFINITY, f32::min);
    let dense_max = dense_hits
        .iter()
        .map(|(_, score)| *score)
        .fold(f32::NEG_INFINITY, f32::max);
    let dense_range = dense_max - dense_min;
    let dense_count = dense_hits.len();

    let mut scored: Vec<(usize, f32, f32, f32, f32, f32, f32)> = Vec::new();
    for (idx, dense_score) in dense_hits {
        let dense_norm = if dense_count <= 1 || dense_range <= 1e-9 {
            if dense_score > 0.0 {
                1.0
            } else {
                0.0
            }
        } else {
            ((dense_score - dense_min) / dense_range).clamp(0.0, 1.0)
        };
        let sparse_score = sparse_map.get(&docs[idx].id).copied().unwrap_or(0.0);
        let sparse_norm = if sparse_max > 0.0 {
            (sparse_score / sparse_max).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let base = 0.65 * dense_norm + 0.35 * sparse_norm;
        let boost = if docs[idx].in_scope {
            AdaptiveScopeBoost::CHECKPOINT_L1.boost(base)
        } else {
            0.0
        };
        scored.push((
            idx,
            base + boost,
            dense_score,
            dense_norm,
            sparse_score,
            sparse_norm,
            boost,
        ));
    }
    scored.sort_by(|left, right| {
        right
            .1
            .total_cmp(&left.1)
            .then_with(|| docs[left.0].id.cmp(&docs[right.0].id))
    });
    scored.truncate(top_k);
    let results: Vec<Value> = scored
        .into_iter()
        .map(|(idx, score, dense_score, dense_norm, sparse_score, sparse_norm, boost)| {
            let doc = &docs[idx];
            json!({
                "id": doc.id,
                "score": score,
                "dense_score": dense_score,
                "dense_norm": dense_norm,
                "sparse_score": sparse_score,
                "sparse_norm": sparse_norm,
                "scope_boost": boost,
                "in_scope": doc.in_scope,
                "leaf_label": doc.leaf_label,
                "text": doc.text,
                "matched_lines": doc.matched_lines,
            })
        })
        .collect();
    response["backend"] = json!(backend);
    response["embed_space_tag"] = json!(embed_space_tag);
    response["embed_mode"] = json!(embed_mode);
    response["csls_k"] = json!(csls_k);
    response["results"] = json!(results);
    Ok(response)
}

fn pug_extract(args: &Value) -> Result<Value, (String, String)> {
    let html = arg_str(args, "html")
        .ok_or_else(|| ("invalid_input".to_string(), "html is required".to_string()))?;
    let mode = parse_pug_mode(arg_str(args, "mode").as_deref())?;
    let base_url = arg_str(args, "base_url");
    let pug = convert_to_clean_pug(&html, mode, base_url.as_deref());
    let pug = logis_pug::sanitize_pug_ingress_text(&pug)
        .map_err(|message| ("blocked_input".to_string(), message))?;
    Ok(json!({
        "pug": pug,
        "html_chars": html.chars().count(),
        "contains_input": pug.to_ascii_lowercase().contains("input"),
        "contains_value_attribute": pug.contains("value="),
        "parser": "scraper_html5",
        "structure_guard": "has_data_bearing_descendant",
    }))
}

fn main_text(args: &Value) -> Result<Value, (String, String)> {
    let html = arg_str(args, "html")
        .ok_or_else(|| ("invalid_input".to_string(), "html is required".to_string()))?;
    let text = logis_pug::utils::main_content::main_text(&html);
    let text = logis_pug::sanitize_pug_ingress_text(&text)
        .map_err(|message| ("blocked_input".to_string(), message))?;
    Ok(json!({ "text": text, "html_chars": html.chars().count() }))
}

fn dispatch(cmd: &str, args: &Value) -> Result<Value, (String, String)> {
    match cmd {
        "bench_capabilities" => Ok(capabilities()),
        "bench_perforate_text" => perforate(args),
        "bench_search_scope" => search_scope(args),
        "bench_pug_extract" => pug_extract(args),
        "bench_main_text" => main_text(args),
        "cmd_shutdown" | "bench_shutdown" => {
            let released = shutdown_resident();
            Ok(json!({"status": "shutdown", "released_resident_state": released}))
        }
        other => Err((
            "unknown_command".to_string(),
            format!("unknown command: {other}"),
        )),
    }
}

fn main() {
    let stdin = io::stdin();
    let mut stdout = io::stdout();
    for line in stdin.lock().lines() {
        let Ok(line) = line else { break };
        if line.trim().is_empty() {
            continue;
        }
        let request: Value = match serde_json::from_str(&line) {
            Ok(value) => value,
            Err(error) => {
                let response = json!({
                    "id": Value::Null,
                    "ok": false,
                    "error": {"kind": "invalid_json", "message": error.to_string()}
                });
                println!("{response}");
                let _ = stdout.flush();
                continue;
            }
        };
        let id = request.get("id").cloned().unwrap_or(Value::Null);
        let cmd = request.get("cmd").and_then(|v| v.as_str()).unwrap_or("");
        let args = request.get("args").cloned().unwrap_or_else(|| json!({}));
        let response = match dispatch(cmd, &args) {
            Ok(result) => json!({"id": id, "ok": true, "result": result}),
            Err((kind, message)) => {
                json!({"id": id, "ok": false, "error": {"kind": kind, "message": message}})
            }
        };
        println!("{response}");
        let _ = stdout.flush();
        if cmd == "cmd_shutdown" || cmd == "bench_shutdown" {
            break;
        }
    }
    shutdown_resident();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn capabilities_are_available() {
        let caps = capabilities();
        assert_eq!(caps["project"], "logis-center");
        assert!(caps["commands"].as_array().unwrap().len() >= 5);
        let commands = caps["commands"].as_array().unwrap();
        assert!(commands.iter().any(|command| command["cmd"] == "bench_pug_extract"));
        assert!(commands.iter().any(|command| command["cmd"] == "bench_shutdown"));
    }

    #[test]
    fn perforation_preserves_short_text() {
        let result = perforate(&json!({"text": "short text", "max_ratio": 0.65})).unwrap();
        assert_eq!(result["text"], "short text");
    }

    #[test]
    fn scope_search_returns_results() {
        let result = search_scope(&json!({"query": "bill of lading vessel", "top_k": 3})).unwrap();
        assert_eq!(result["probe"], false);
        assert_eq!(result["method"], "hybrid_mrl256_csls_adaptive_scope");
        assert_eq!(result["backend"], "deterministic_768");
        assert_eq!(result["embed_space_tag"], "deterministic_768");
        assert_eq!(result["csls"], true);
        assert!(!result["results"].as_array().unwrap().is_empty());
        assert!(result["results"][0].get("dense_score").is_some());
        assert!(result["results"][0].get("sparse_score").is_some());
    }

    #[test]
    fn scope_search_uses_single_semantic_leaf_label() {
        let result = search_scope(&json!({
            "query": "Cable Knit Cardigan",
            "documents": [{
                "id": "goods-1",
                "doc_lang": "en",
                "page_type": "goods",
                "field_name": "product_name",
                "value": "Cable Knit Cardigan"
            }],
            "top_k": 1
        }))
        .unwrap();
        let first = &result["results"][0];
        assert_eq!(first["id"], "goods-1");
        assert!(first["leaf_label"].as_str().is_some_and(|label| !label.is_empty()));
        assert!(first["text"].as_str().unwrap().contains("Cable Knit Cardigan"));
    }

    #[test]
    fn nested_line_predicate_blocks_cross_row_false_positive() {
        let documents = json!([{
            "id": "ci-1",
            "doc_type": "CI",
            "doc_number": "CI-99",
            "line_items": [
                {"sku": "IC-1", "origin_country": "Vietnam", "hs_code": "8542.31-0000", "unit_price": 15.0},
                {"sku": "IC-2", "origin_country": "China", "hs_code": "8471.30-0000", "unit_price": 8.0}
            ]
        }]);
        let false_result = search_scope(&json!({
            "query": "IC",
            "documents": documents.clone(),
            "line_item_predicate": {
                "origin_country": "China",
                "hs_prefix": "8542",
                "max_unit_price": 15.0
            }
        }))
        .unwrap();
        assert!(false_result["results"].as_array().unwrap().is_empty());

        let true_result = search_scope(&json!({
            "query": "IC",
            "documents": documents,
            "line_item_predicate": {
                "origin_country": "베트남산",
                "hs_prefix": "8542",
                "max_unit_price": 15.0
            }
        }))
        .unwrap();
        let results = true_result["results"].as_array().unwrap();
        assert_eq!(results.len(), 1);
        assert_eq!(results[0]["matched_lines"][0]["sku"], "IC-1");
    }

    #[test]
    fn pug_extract_preserves_input_value_through_structure_guard() {
        let result = pug_extract(&json!({
            "html": "<html><body><table><tr><th>이름</th><td><input value=\"세글만\"></td></tr></table></body></html>"
        }))
        .unwrap();
        let pug = result["pug"].as_str().unwrap();
        assert!(pug.contains("input"), "{pug}");
        assert!(pug.contains("세글만"), "{pug}");
        assert_eq!(result["contains_input"], true);
        assert_eq!(result["contains_value_attribute"], true);
        assert_eq!(result["parser"], "scraper_html5");
        assert_eq!(result["structure_guard"], "has_data_bearing_descendant");
    }

    #[test]
    fn action_mode_keeps_everything_a_user_can_act_on() {
        let html = r##"<div><a href="/x">Tennis</a> <a href="/y">Golf</a></div>
            <button aria-label="Close"></button><select><option>Red</option><option selected>Blue</option></select>
            <div style="position: absolute"><a href="/menu">Menu item</a></div><p>Plain <b>words</b> stay together</p>"##;
        let pug = |mode: &str| pug_extract(&json!({ "html": html, "mode": mode })).unwrap()["pug"].as_str().unwrap().to_string();
        let action = pug("action");
        for line in ["a | Tennis", "a | Golf", "button[aria-label=\"Close\"]", "option | Red", "a | Menu item", "Plain words stay together"] {
            assert!(action.contains(line), "{line} is missing in\n{action}");
        }
        assert!(!action.contains("href"), "{action}");
        // 기존 방식은 그대로다: 고르지 않은 선택지와 떠 있는 메뉴를 뺀다
        let full = pug("full_content");
        assert!(!full.contains("Red") && !full.contains("Menu item"), "{full}");
    }

    #[test]
    fn shutdown_commands_release_resident_embedder() {
        shutdown_resident();
        let _ = search_scope(&json!({"query": "bill of lading vessel", "top_k": 1})).unwrap();
        assert!(resident_is_loaded());
        let shutdown = dispatch("bench_shutdown", &json!({})).unwrap();
        assert_eq!(shutdown["status"], "shutdown");
        assert_eq!(shutdown["released_resident_state"], true);
        assert!(!resident_is_loaded());
    }
}
