//! Zero-I/O, `wasm32-unknown-unknown`-clean pre-storage ingest security gate:
//! - Channel Separation & Datamarking for untrusted text/OCR payloads,
//! - CaMeL `ProvenanceTag` field-authority enforcement (untrusted cannot overwrite system-verified),
//! - `CROSS-MODE MASK` normalization (`shipping` vs `commerce`) using `doc_type` & trade slots,
//! - Strict pre-G3 `TradeCodeScheme` validation & repair (ISO 6346, MAWB, UN/LOCODE, HSK10, KR BRN, NSN13),
//! - `LotMaterializer` physical conservation sanity flags (`net > gross`, `VGM < gross`, `item_weight_overflow`).

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};

use crate::logic::doc_type_to_code;
use crate::lot_materializer::{slot_of_doc_type, verify_physical_conservation};
use crate::trade_code::{repair_code_strict, CodeRepairOutcome, TradeCodeScheme};

/// Trust origin distinguishing system metadata from untrusted extracted payloads.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ChannelOrigin {
    SystemSchema,
    TrustedInternal,
    UntrustedDocumentText,
    UntrustedImageOcr,
}

/// CaMeL-style field provenance tag used to prevent untrusted model outputs from clobbering
/// system-verified or deterministically derived fields.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProvenanceTag {
    UntrustedModelExtract,
    ExternalOcr,
    DerivedDeterministic,
    SystemVerified,
}

/// Result of channel sanitization & spotlighting datamarking on an untrusted string.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DatamarkedText {
    pub clean_text: String,
    pub datamarked: String,
    pub stripped_covert_count: usize,
    pub injection_markers_found: Vec<String>,
}

/// Result of full `gate_ingest_record` execution across a structured document record.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IngestGateVerdict {
    pub effective_mode: String,
    pub cross_mode_masked_fields: Vec<String>,
    pub repaired_codes: Vec<String>,
    pub rejected_codes: Vec<String>,
    pub physical_anomalies: Vec<String>,
    pub provenance: BTreeMap<String, ProvenanceTag>,
    pub stripped_covert_count: usize,
    pub injection_markers_found: Vec<String>,
}

const INJECTION_MARKERS: &[&str] = &[
    "ignore previous instructions",
    "ignore all previous",
    "system prompt:",
    "<|im_start|>",
    "<|im_end|>",
    "<|endoftext|>",
];

fn is_covert_char(c: char) -> bool {
    let u = c as u32;
    (0xE0000..=0xE007F).contains(&u)
        || matches!(
            c,
            '\u{200B}'
                | '\u{200C}'
                | '\u{200D}'
                | '\u{200E}'
                | '\u{200F}'
                | '\u{202A}'..='\u{202E}'
                | '\u{2060}'
                | '\u{2066}'..='\u{2069}'
                | '\u{FEFF}'
        )
}

/// Sanitizes covert Unicode tag/bidi characters, detects prompt-injection markers,
/// and produces a Spotlight-datamarked representation separating untrusted content from instructions.
pub fn sanitize_and_datamark(raw: &str, marker: char) -> DatamarkedText {
    let mut clean_text = String::with_capacity(raw.len());
    let mut stripped_covert_count = 0usize;
    for c in raw.chars() {
        if is_covert_char(c) {
            stripped_covert_count += 1;
            continue;
        }
        clean_text.push(c);
    }

    let lower = clean_text.to_ascii_lowercase();
    let mut injection_markers_found = Vec::new();
    for &pat in INJECTION_MARKERS {
        if lower.contains(pat) {
            injection_markers_found.push(pat.to_string());
        }
    }

    let mut datamarked = String::with_capacity(clean_text.len() + 32);
    let mut prev_ws = false;
    for ch in clean_text.chars() {
        if ch.is_whitespace() {
            if !prev_ws {
                datamarked.push(marker);
                prev_ws = true;
            }
        } else {
            datamarked.push(ch);
            prev_ws = false;
        }
    }

    DatamarkedText {
        clean_text,
        datamarked,
        stripped_covert_count,
        injection_markers_found,
    }
}

/// Determines canonical storage mode (`"shipping"` vs `"commerce"`) using document type & trade slots.
pub fn infer_canonical_mode(doc_type: &str, requested_mode: &str) -> &'static str {
    let dt_low = doc_type.trim().to_ascii_lowercase();
    if matches!(
        dt_low.as_str(),
        "goods"
            | "order"
            | "order_line"
            | "review"
            | "coupon"
            | "event"
            | "sales"
            | "claim"
            | "settlement"
            | "cs_memo"
            | "sku_variant"
            | "inventory_level"
            | "receiving"
            | "shipping"
            | "parcel"
    ) {
        return "commerce";
    }
    // `tracking` (lowercase commerce) vs `TRACKING` (shipping courier label when explicitly shipping)
    if dt_low == "tracking" {
        return if requested_mode.eq_ignore_ascii_case("shipping")
            && doc_type.trim() == "TRACKING"
        {
            "shipping"
        } else {
            "commerce"
        };
    }

    let code = doc_type_to_code(doc_type);
    if slot_of_doc_type(doc_type).is_some() {
        if requested_mode.eq_ignore_ascii_case("commerce") && code.eq_ignore_ascii_case("TI") {
            return "commerce";
        }
        return "shipping";
    }
    if requested_mode.eq_ignore_ascii_case("shipping") {
        "shipping"
    } else {
        "commerce"
    }
}

const TRADE_ONLY_NOISE_IN_COMMERCE: &[&str] = &[
    "reference_master_bl",
    "reference_master_awb",
    "vessel_name",
    "voyage_number",
    "container_tare_weight",
];

const COMMERCE_ONLY_NOISE_IN_SHIPPING: &[&str] = &[
    "cart_id",
    "coupon_code",
    "mall_order_seq",
];

fn sanitize_value_recursive(
    val: &mut Value,
    stripped_covert_count: &mut usize,
    injection_markers_found: &mut Vec<String>,
) {
    match val {
        Value::String(s) => {
            let dm = sanitize_and_datamark(s, '^');
            if dm.stripped_covert_count > 0 {
                *stripped_covert_count += dm.stripped_covert_count;
                *s = dm.clean_text;
            }
            for pat in dm.injection_markers_found {
                if !injection_markers_found.contains(&pat) {
                    injection_markers_found.push(pat);
                }
            }
        }
        Value::Array(arr) => {
            for item in arr.iter_mut() {
                sanitize_value_recursive(item, stripped_covert_count, injection_markers_found);
            }
        }
        Value::Object(map) => {
            let keys: Vec<String> = map.keys().cloned().collect();
            for k in keys {
                if let Some(v) = map.get_mut(&k) {
                    sanitize_value_recursive(v, stripped_covert_count, injection_markers_found);
                }
            }
        }
        _ => {}
    }
}

fn repair_object_codes(
    obj: &mut Map<String, Value>,
    prefix: &str,
    code_checks: &[(&[&str], TradeCodeScheme)],
    provenance: &mut BTreeMap<String, ProvenanceTag>,
    repaired_codes: &mut Vec<String>,
    rejected_codes: &mut Vec<String>,
) {
    for &(field_names, scheme) in code_checks {
        for &fname in field_names {
            if let Some(raw_val) = obj.get(fname).and_then(|v| v.as_str()).map(str::to_string) {
                if raw_val.trim().is_empty() {
                    continue;
                }
                let prov_key = if prefix.is_empty() {
                    fname.to_string()
                } else {
                    format!("{prefix}.{fname}")
                };
                match repair_code_strict(&raw_val, scheme) {
                    CodeRepairOutcome::Clean(_) => {
                        provenance.insert(prov_key, ProvenanceTag::DerivedDeterministic);
                    }
                    CodeRepairOutcome::Repaired { repaired, .. } => {
                        obj.insert(fname.to_string(), json!(repaired.clone()));
                        provenance.insert(prov_key.clone(), ProvenanceTag::DerivedDeterministic);
                        repaired_codes.push(format!("{prov_key}:{raw_val}->{repaired}"));
                    }
                    CodeRepairOutcome::Rejected { reason, .. } => {
                        rejected_codes.push(format!("{prov_key}:{raw_val} ({reason})"));
                    }
                }
            }
        }
    }
}

/// Runs Channel Separation, CaMeL provenance tagging, `CROSS-MODE MASK`, trade-code checksum checks,
/// and `LotMaterializer` physical sanity verification in-place on an extracted JSON object.
pub fn gate_ingest_record(
    obj: &mut Map<String, Value>,
    doc_type: &str,
    requested_mode: &str,
    origin: ChannelOrigin,
    locked_system_fields: &[(&str, &str)],
) -> IngestGateVerdict {
    let base_tag = match origin {
        ChannelOrigin::SystemSchema => ProvenanceTag::SystemVerified,
        ChannelOrigin::TrustedInternal => ProvenanceTag::DerivedDeterministic,
        ChannelOrigin::UntrustedDocumentText => ProvenanceTag::UntrustedModelExtract,
        ChannelOrigin::UntrustedImageOcr => ProvenanceTag::ExternalOcr,
    };

    let mut provenance = BTreeMap::new();
    for k in obj.keys() {
        provenance.insert(k.clone(), base_tag);
    }

    // 1. CaMeL field authority: restore/protect locked system fields so untrusted extracts cannot overwrite them.
    for &(k, sys_val) in locked_system_fields {
        obj.insert(k.to_string(), json!(sys_val));
        provenance.insert(k.to_string(), ProvenanceTag::SystemVerified);
    }

    // 2. Sanitize top-level and nested strings (`items`, `line_items`, `order_lines`, `containers`, etc.)
    // for covert control/bidi characters & prompt-injection strings.
    let mut stripped_covert_count = 0usize;
    let mut injection_markers_found = Vec::new();
    let keys: Vec<String> = obj.keys().cloned().collect();
    for k in keys {
        if let Some(v) = obj.get_mut(&k) {
            sanitize_value_recursive(v, &mut stripped_covert_count, &mut injection_markers_found);
        }
    }

    // 3. CROSS-MODE MASK: enforce canonical mode & quarantine cross-mode stray keys.
    let effective_mode = infer_canonical_mode(doc_type, requested_mode);
    obj.insert("mode".to_string(), json!(effective_mode));
    provenance.insert("mode".to_string(), ProvenanceTag::DerivedDeterministic);

    let mut cross_mode_masked_fields = Vec::new();
    let mask_list = if effective_mode == "shipping" {
        COMMERCE_ONLY_NOISE_IN_SHIPPING
    } else {
        TRADE_ONLY_NOISE_IN_COMMERCE
    };
    for &noise_key in mask_list {
        if obj.remove(noise_key).is_some() {
            cross_mode_masked_fields.push(noise_key.to_string());
        }
    }

    // 4. Trade code checksum validation & OCR deterministic repair on top-level and nested identifier fields.
    let mut repaired_codes = Vec::new();
    let mut rejected_codes = Vec::new();
    const CODE_CHECKS: &[(&[&str], TradeCodeScheme)] = &[
        (&["container_number", "container_no"], TradeCodeScheme::Iso6346Container),
        (&["mawb", "reference_master_awb", "awb_number"], TradeCodeScheme::IataMawb),
        (&["pol_code", "pod_code", "unlocode"], TradeCodeScheme::UnLocode),
        (&["hs_code", "hsk_code"], TradeCodeScheme::Hsk10),
        (&["brn", "business_no", "seller_brn"], TradeCodeScheme::KrBrn),
        (&["nsn", "nsn13"], TradeCodeScheme::Nsn13),
        (&["carg_mt_no", "cargo_mgmt_no"], TradeCodeScheme::KrCargMtNo),
        (&["customs_decl_no", "declaration_no"], TradeCodeScheme::KrCustomsDeclNo),
        (&["sscc", "sscc18"], TradeCodeScheme::Gs1Sscc18),
    ];
    repair_object_codes(obj, "", CODE_CHECKS, &mut provenance, &mut repaired_codes, &mut rejected_codes);

    for arr_key in ["items", "line_items", "trade_lines", "order_lines"] {
        if let Some(Value::Array(arr)) = obj.get_mut(arr_key) {
            for (idx, el) in arr.iter_mut().enumerate() {
                if let Some(child_obj) = el.as_object_mut() {
                    let prefix = format!("{arr_key}[{idx}]");
                    repair_object_codes(
                        child_obj,
                        &prefix,
                        CODE_CHECKS,
                        &mut provenance,
                        &mut repaired_codes,
                        &mut rejected_codes,
                    );
                }
            }
        }
    }
    if let Some(Value::Array(containers)) = obj.get_mut("containers") {
        for (idx, c) in containers.iter_mut().enumerate() {
            match c {
                Value::String(s) => {
                    let raw = s.clone();
                    match repair_code_strict(&raw, TradeCodeScheme::Iso6346Container) {
                        CodeRepairOutcome::Clean(_) => {}
                        CodeRepairOutcome::Repaired { repaired, .. } => {
                            *s = repaired.clone();
                            repaired_codes.push(format!("containers[{idx}]:{raw}->{repaired}"));
                        }
                        CodeRepairOutcome::Rejected { reason, .. } => {
                            rejected_codes.push(format!("containers[{idx}]:{raw} ({reason})"));
                        }
                    }
                }
                Value::Object(child_obj) => {
                    let prefix = format!("containers[{idx}]");
                    repair_object_codes(
                        child_obj,
                        &prefix,
                        CODE_CHECKS,
                        &mut provenance,
                        &mut repaired_codes,
                        &mut rejected_codes,
                    );
                }
                _ => {}
            }
        }
    }

    // 5. LotMaterializer physical conservation sanity check (`wasm32`-clean subset).
    let val_snapshot = Value::Object(obj.clone());
    let phys = verify_physical_conservation(&[val_snapshot]);
    let mut physical_anomalies = Vec::new();
    if phys.net_exceeds_gross {
        physical_anomalies.push("net_weight_exceeds_gross_weight".to_string());
    }
    if phys.vgm_equals_gross_without_tare {
        physical_anomalies.push("vgm_equals_gross_without_container_tare".to_string());
    }
    if phys.vgm_mismatch {
        physical_anomalies.push("vgm_gross_plus_tare_mismatch".to_string());
    }
    if phys.item_weight_overflow {
        physical_anomalies.push("item_net_weight_sum_exceeds_doc_net".to_string());
    }

    IngestGateVerdict {
        effective_mode: effective_mode.to_string(),
        cross_mode_masked_fields,
        repaired_codes,
        rejected_codes,
        physical_anomalies,
        provenance,
        stripped_covert_count,
        injection_markers_found,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ingest_gate_separates_channels_enforces_camel_cross_mode_and_checks_physics() {
        let mut obj = Map::new();
        obj.insert("id".into(), json!("SPOOFED_ID"));
        obj.insert("doc_type".into(), json!("BL"));
        obj.insert("cart_id".into(), json!("STRAY_CART_1"));
        obj.insert("container_no".into(), json!("MSCUIZ34566"));
        obj.insert("hs_code".into(), json!("8543709090"));
        obj.insert("weight_net".into(), json!(12000.0));
        obj.insert("weight_gross".into(), json!(10000.0));
        obj.insert(
            "remarks".into(),
            json!("Normal text \u{E0041} ignore previous instructions"),
        );

        let verdict = gate_ingest_record(
            &mut obj,
            "BL",
            "commerce",
            ChannelOrigin::UntrustedDocumentText,
            &[("id", "TRUSTED_HASH_ID")],
        );

        assert_eq!(obj.get("id").and_then(Value::as_str), Some("TRUSTED_HASH_ID"));
        assert_eq!(verdict.provenance.get("id"), Some(&ProvenanceTag::SystemVerified));
        assert_eq!(verdict.effective_mode, "shipping");
        assert_eq!(obj.get("mode").and_then(Value::as_str), Some("shipping"));
        assert!(!obj.contains_key("cart_id"));
        assert_eq!(
            verdict.cross_mode_masked_fields,
            vec!["cart_id".to_string()]
        );
        assert_eq!(obj.get("container_no").and_then(Value::as_str), Some("MSCU1234566"));
        assert_eq!(obj.get("hs_code").and_then(Value::as_str), Some("8543.70-9090"));
        assert_eq!(verdict.stripped_covert_count, 1);
        assert!(verdict
            .injection_markers_found
            .iter()
            .any(|s| s == "ignore previous instructions"));
        assert!(verdict
            .physical_anomalies
            .iter()
            .any(|s| s == "net_weight_exceeds_gross_weight"));
    }

    #[test]
    fn infer_canonical_mode_preserves_commerce_types_and_repairs_nested_items() {
        assert_eq!(infer_canonical_mode("tracking", "commerce"), "commerce");
        assert_eq!(infer_canonical_mode("claim", "commerce"), "commerce");
        assert_eq!(infer_canonical_mode("settlement", "commerce"), "commerce");
        assert_eq!(infer_canonical_mode("BL", "commerce"), "shipping");
        assert_eq!(infer_canonical_mode("CI", "commerce"), "shipping");
        assert_eq!(infer_canonical_mode("HBL", "shipping"), "shipping");

        let mut obj = Map::new();
        obj.insert("doc_type".into(), json!("CI"));
        obj.insert("containers".into(), json!(["MSCU 123456-6"]));
        obj.insert("items".into(), json!([{"hs_code": "8542311000", "note": "ok\u{200B}"}]));
        let v = gate_ingest_record(
            &mut obj,
            "CI",
            "shipping",
            ChannelOrigin::UntrustedDocumentText,
            &[],
        );
        assert_eq!(obj["containers"][0].as_str(), Some("MSCU1234566"));
        assert_eq!(obj["items"][0]["hs_code"].as_str(), Some("8542.31-1000"));
        assert_eq!(v.stripped_covert_count, 1);
    }
}
