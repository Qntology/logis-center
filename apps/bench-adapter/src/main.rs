//! benchbridge_v1 JSONL adapter for logis-center.
//!
//! Implements the two public probes used by the benchmark harness:
//! - `bench_perforate_text`: lv-core's deterministic paragraph perforation.
//! - `bench_search_scope`: BM25 scope search over caller-provided documents or
//!   a small built-in scope corpus (probe mode, not the full LanceDB app index).

use std::io::{self, BufRead, Write};

use logis_search::sparse::SparseIndex;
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

fn arg_str(args: &Value, key: &str) -> Option<String> {
    args.get(key).and_then(|v| v.as_str()).map(|s| s.to_string())
}

fn capabilities() -> Value {
    json!({
        "protocol": "benchbridge_v1",
        "project": "logis-center",
        "commands": [
            {"cmd": "bench_capabilities", "status": "implemented"},
            {"cmd": "bench_perforate_text", "status": "implemented"},
            {"cmd": "bench_search_scope", "status": "implemented_probe"},
            {"cmd": "cmd_shutdown", "status": "implemented"}
        ],
        "notes": [
            "bench_search_scope uses logis-search BM25 over supplied documents or a built-in scope corpus; it is not the LanceDB app index",
            "bench_perforate_text uses lv-core deterministic paragraph selection"
        ]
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

    let mut index = SparseIndex::new();
    let mut corpus_size = 0usize;
    if let Some(documents) = args.get("documents").and_then(|v| v.as_array()) {
        for (idx, doc) in documents.iter().enumerate() {
            let (id, text, mode, cc, doc_type) = if let Some(text) = doc.as_str() {
                (format!("doc:{idx}"), text.to_string(), "default", "", "document")
            } else {
                (
                    doc.get("id")
                        .and_then(|v| v.as_str())
                        .map(|s| s.to_string())
                        .unwrap_or_else(|| format!("doc:{idx}")),
                    doc.get("text")
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .to_string(),
                    doc.get("mode").and_then(|v| v.as_str()).unwrap_or("default"),
                    doc.get("cc").and_then(|v| v.as_str()).unwrap_or(""),
                    doc.get("doc_type").and_then(|v| v.as_str()).unwrap_or("document"),
                )
            };
            index.upsert_text(&id, mode, cc, doc_type, &text);
            corpus_size += 1;
        }
    } else {
        for (id, text) in BUILTIN_SCOPES {
            index.upsert_text(id, "scope", "", "scope", text);
            corpus_size += 1;
        }
    }
    let results: Vec<Value> = index
        .search_text(&query, top_k, None, None, None)
        .into_iter()
        .map(|(id, score)| json!({"id": id, "score": score}))
        .collect();
    Ok(json!({
        "query": query,
        "top_k": top_k,
        "corpus_size": corpus_size,
        "method": "bm25_sparse",
        "probe": true,
        "results": results,
    }))
}

fn dispatch(cmd: &str, args: &Value) -> Result<Value, (String, String)> {
    match cmd {
        "bench_capabilities" => Ok(capabilities()),
        "bench_perforate_text" => perforate(args),
        "bench_search_scope" => search_scope(args),
        "cmd_shutdown" => Ok(json!({"status": "shutdown"})),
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
        if cmd == "cmd_shutdown" {
            break;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn capabilities_are_available() {
        let caps = capabilities();
        assert_eq!(caps["project"], "logis-center");
        assert!(caps["commands"].as_array().unwrap().len() >= 3);
    }

    #[test]
    fn perforation_preserves_short_text() {
        let result = perforate(&json!({"text": "short text", "max_ratio": 0.65})).unwrap();
        assert_eq!(result["text"], "short text");
    }

    #[test]
    fn scope_search_returns_results() {
        let result = search_scope(&json!({"query": "bill of lading vessel", "top_k": 3})).unwrap();
        assert_eq!(result["probe"], true);
        assert!(!result["results"].as_array().unwrap().is_empty());
    }
}
