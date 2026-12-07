use anyhow::Result;
use logis_schema::lot_materializer::{verify_incoterms_consistency, verify_physical_conservation};
use logis_schema::trade_code::{repair_code_strict, CodeRepairOutcome, TradeCodeScheme};
use logis_schema::trade_scope::{
    detect_party_contamination, extract_party_triad, resolve_scope_bundle, PartyTriad,
    TradeScopeBundle,
};
use logis_schema::trade_supersede::{parse_mt707_amendment, Mt707Amendment};
use lv_agent::gates::{AgentVerdict, FIELD_FORBIDDEN};
use lv_agent::interlock::{
    evaluate_interlock, record_interlock, AuditChain, InterlockCheck, InterlockEvidence,
    InterlockState, InterlockStepSpec,
};
use lv_doc::docs::{
    parse_docs_bytes, sanitize_doc_ir, CovertArtifactKind, DocBlock, TrackChange,
    VisionFallbackNeed,
};
pub use lv_domain::CodeScheme;
use lv_domain::repair_code;
use premium_discount_relay::{claim, condition_disjoint, Sentence, Token};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::BTreeMap;

pub fn repair_trade_code(raw: &str, scheme: CodeScheme) -> String {
    repair_code(raw, scheme)
}

pub fn verify_trade_draft_facts(
    draft: &str,
    source_facts: &[&str],
    fallback: &str,
) -> (String, bool, Vec<String>) {
    let mut violations: Vec<String> = Vec::new();
    for term in FIELD_FORBIDDEN {
        if draft.contains(term) {
            violations.push(format!("forbidden internal term '{term}'"));
        }
    }
    let joined_source = source_facts.join("\n");
    let (_, _, bad_numbers) = lv_agent::factcheck::draft_or_fallback(draft, &joined_source, fallback);
    for bn in bad_numbers {
        violations.push(format!("unsupported labeled fact '{bn}'"));
    }
    for fact in source_facts {
        if !fact.trim().is_empty() && !draft.contains(fact.trim()) {
            violations.push(format!("missing source fact '{fact}'"));
        }
    }
    if violations.is_empty() {
        (draft.to_string(), true, violations)
    } else {
        (fallback.to_string(), false, violations)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PreSaveVerifyReport {
    pub scope: TradeScopeBundle,
    pub party_triad: PartyTriad,
    pub party_contaminated: bool,
    pub mt707: Option<Mt707Amendment>,
    pub repaired_codes: Vec<(String, String, String)>,
    pub rejected_codes: Vec<(String, String, String)>,
    pub warnings: Vec<String>,
}

fn try_repair_field(
    obj: &mut serde_json::Map<String, Value>,
    field: &str,
    scheme: TradeCodeScheme,
    repaired_codes: &mut Vec<(String, String, String)>,
    rejected_codes: &mut Vec<(String, String, String)>,
) {
    let Some(raw) = obj
        .get(field)
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
    else {
        return;
    };
    match repair_code_strict(&raw, scheme) {
        CodeRepairOutcome::Clean(norm) => {
            if norm != raw {
                obj.insert(field.to_string(), json!(norm));
            }
        }
        CodeRepairOutcome::Repaired {
            raw: orig,
            repaired,
            ..
        } => {
            repaired_codes.push((field.to_string(), orig, repaired.clone()));
            obj.insert(field.to_string(), json!(repaired));
        }
        CodeRepairOutcome::Rejected { raw: orig, reason } => {
            rejected_codes.push((field.to_string(), orig, reason.to_string()));
        }
    }
}

/// Runs Track A pre-G3 validation, strict logistics code repair, 3-tier scope enrichment,
/// party triad extraction, MT707 amendment detection, and physical/Incoterms guard before save.
pub fn verify_and_enrich_extracted_trade_doc(
    doc_type: &str,
    data: &mut Value,
    fallback_id: &str,
) -> PreSaveVerifyReport {
    let mut repaired_codes = Vec::new();
    let mut rejected_codes = Vec::new();
    let mut warnings = Vec::new();

    if let Some(obj) = data.as_object_mut() {
        try_repair_field(
            obj,
            "container_number",
            TradeCodeScheme::Iso6346Container,
            &mut repaired_codes,
            &mut rejected_codes,
        );
        try_repair_field(
            obj,
            "reference_master_awb",
            TradeCodeScheme::IataMawb,
            &mut repaired_codes,
            &mut rejected_codes,
        );
        if doc_type.eq_ignore_ascii_case("MAWB") {
            try_repair_field(
                obj,
                "doc_number",
                TradeCodeScheme::IataMawb,
                &mut repaired_codes,
                &mut rejected_codes,
            );
        }
        try_repair_field(
            obj,
            "hs_code",
            TradeCodeScheme::Hsk10,
            &mut repaired_codes,
            &mut rejected_codes,
        );
        if let Some(pol) = obj.get("pol").and_then(|v| v.as_str()).map(str::trim) {
            if let Some(loc) = repair_code_strict(pol, TradeCodeScheme::UnLocode).accepted_value() {
                obj.entry("pol_locode".to_string())
                    .or_insert_with(|| json!(loc));
            }
        }
        if let Some(pod) = obj.get("pod").and_then(|v| v.as_str()).map(str::trim) {
            if let Some(loc) = repair_code_strict(pod, TradeCodeScheme::UnLocode).accepted_value() {
                obj.entry("pod_locode".to_string())
                    .or_insert_with(|| json!(loc));
            }
        }
        if let Some(containers) = obj.get_mut("containers").and_then(|v| v.as_array_mut()) {
            for c in containers.iter_mut() {
                if let Some(co) = c.as_object_mut() {
                    try_repair_field(
                        co,
                        "container_number",
                        TradeCodeScheme::Iso6346Container,
                        &mut repaired_codes,
                        &mut rejected_codes,
                    );
                }
            }
        }
        for arr_key in ["items", "line_items"] {
            if let Some(items) = obj.get_mut(arr_key).and_then(|v| v.as_array_mut()) {
                for it in items.iter_mut() {
                    if let Some(io) = it.as_object_mut() {
                        try_repair_field(
                            io,
                            "hs_code",
                            TradeCodeScheme::Hsk10,
                            &mut repaired_codes,
                            &mut rejected_codes,
                        );
                    }
                }
            }
        }
        let items_non_empty = obj
            .get("items")
            .and_then(|v| v.as_array())
            .map_or(false, |a| !a.is_empty());
        let line_items_non_empty = obj
            .get("line_items")
            .and_then(|v| v.as_array())
            .map_or(false, |a| !a.is_empty());
        if items_non_empty && !line_items_non_empty {
            if let Some(cloned) = obj.get("items").cloned() {
                obj.insert("line_items".to_string(), cloned);
            }
        } else if line_items_non_empty && !items_non_empty {
            if let Some(cloned) = obj.get("line_items").cloned() {
                obj.insert("items".to_string(), cloned);
            }
        }
    }

    let mt707_source = format!(
        "{}\n{}",
        data.get("text").and_then(|v| v.as_str()).unwrap_or(""),
        data.get("special_instructions")
            .and_then(|v| v.as_str())
            .unwrap_or("")
    );
    let mt707 = parse_mt707_amendment(&mt707_source);
    if let (Some(amd), Some(obj)) = (&mt707, data.as_object_mut()) {
        if let Some(seq) = amd.amendment_number {
            obj.entry("amendment_seq".to_string()).or_insert_with(|| json!(seq));
        }
        if !amd.lc_number.is_empty() {
            obj.entry("reference_lc".to_string())
                .or_insert_with(|| json!(amd.lc_number));
            obj.entry("supersedes_doc".to_string())
                .or_insert_with(|| json!(amd.lc_number));
        }
    }

    let scope = resolve_scope_bundle(doc_type, data, fallback_id);
    if let Some(obj) = data.as_object_mut() {
        obj.insert("lot_ref".to_string(), json!(scope.lot_key));
        if let Some(c) = &scope.contract_key {
            obj.insert("contract_ref".to_string(), json!(c));
        }
        if let Some(k) = &scope.consol_key {
            obj.insert("consol_ref".to_string(), json!(k));
        }
    }

    let party_triad = extract_party_triad(data);
    let party_contaminated = detect_party_contamination(data);
    if party_contaminated {
        warnings.push("party role contamination suspected on sender_name/recipient_name".to_string());
    }
    let slice = std::slice::from_ref(data);
    let phys = verify_physical_conservation(slice);
    if phys.net_exceeds_gross {
        warnings.push("weight_net exceeds weight_gross".to_string());
    }
    if phys.vgm_equals_gross_without_tare {
        warnings.push("weight_vgm equals weight_gross while container_tare_weight > 0".to_string());
    }
    if phys.vgm_mismatch {
        warnings.push("weight_vgm inconsistent with weight_gross + container_tare_weight".to_string());
    }
    if let Some(inc_msg) = verify_incoterms_consistency(slice) {
        warnings.push(inc_msg);
    }

    PreSaveVerifyReport {
        scope,
        party_triad,
        party_contaminated,
        mt707,
        repaired_codes,
        rejected_codes,
        warnings,
    }
}

/// Summary of `lv-doc` digital AST parse + covert channel sanitization + vision fallback decision.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DocsPreflightSummary {
    pub format: String,
    pub vision_fallback: VisionFallbackNeed,
    pub stripped_covert_artifacts: usize,
    pub covert_kinds: Vec<CovertArtifactKind>,
    pub struck_out_spans: usize,
    pub table_scale_carry_count: usize,
    pub clean_text: String,
}

/// Parses raw digital document bytes using `lv-doc` AST (`docs-io`), runs covert sanitizer,
/// excludes struck/deleted track changes (`TrackChange::Struck` / `Deleted`), and reports per-doc fallback need.
pub fn parse_and_sanitize_docs_bytes(ext: &str, bytes: &[u8]) -> Result<DocsPreflightSummary> {
    let raw_ir = parse_docs_bytes(ext, bytes)?;
    let sanitized = sanitize_doc_ir(raw_ir, Vec::new());
    let mut struck_out_spans = 0usize;
    let mut table_scale_carry_count = 0usize;
    let mut lines: Vec<String> = Vec::new();

    for block in &sanitized.doc.blocks {
        match block {
            DocBlock::Heading { text, .. } => {
                if !text.trim().is_empty() {
                    lines.push(text.trim().to_string());
                }
            }
            DocBlock::Paragraph { text, track_changes } => {
                struck_out_spans += track_changes
                    .iter()
                    .filter(|tc| matches!(tc, TrackChange::Struck(_) | TrackChange::Deleted(_)))
                    .count();
                if !text.trim().is_empty() {
                    lines.push(text.trim().to_string());
                }
            }
            DocBlock::Table(tbl) => {
                if tbl.carried_scale_from_prev || tbl.unit_multiplier > 1 {
                    table_scale_carry_count += 1;
                }
                struck_out_spans += tbl
                    .cell_changes
                    .iter()
                    .filter(|cc| matches!(cc.change, TrackChange::Struck(_) | TrackChange::Deleted(_)))
                    .count();
                for r in tbl.to_plain_rows() {
                    if !r.trim().is_empty() {
                        lines.push(r);
                    }
                }
            }
        }
    }

    Ok(DocsPreflightSummary {
        format: sanitized.doc.format,
        vision_fallback: sanitized.doc.fallback,
        stripped_covert_artifacts: sanitized.stripped_covert_artifacts,
        covert_kinds: sanitized.kinds,
        struck_out_spans,
        table_scale_carry_count,
        clean_text: lines.join("\n"),
    })
}

/// Disambiguates split shipments (`1ST SHIPMENT` vs `2ND SHIPMENT`) from revisions/amendments
/// using `premium-discount-relay::condition_disjoint`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AmendmentRelationVerdict {
    SplitShipmentActive,
    SupersedesPrevious,
    CoexistDistinct,
}

fn to_relay_sentence(text: &str) -> Sentence {
    let tokens = text
        .split_whitespace()
        .enumerate()
        .map(|(i, w)| {
            let up = w.to_ascii_uppercase();
            let upos = if w.chars().all(|c| c.is_ascii_digit() || c == '.') {
                "NUM"
            } else if matches!(
                up.as_str(),
                "1ST" | "2ND" | "3RD" | "FIRST" | "SECOND" | "PARTIAL" | "LOT" | "PHASE"
            ) {
                "ADJ"
            } else {
                "NOUN"
            };
            Token {
                text: w.to_string(),
                lemma: up,
                upos: upos.to_string(),
                deprel: if i == 0 { "root".into() } else { "compound".into() },
                head: 0,
            }
        })
        .collect();
    Sentence {
        text: text.to_string(),
        tokens,
    }
}

/// Distinguishes partial/split shipments (coexisting Active) vs amendments (Supersedes).
pub fn classify_split_vs_supersede(old_text: &str, new_text: &str) -> AmendmentRelationVerdict {
    let old_claim = claim(&to_relay_sentence(old_text));
    let new_claim = claim(&to_relay_sentence(new_text));
    if condition_disjoint(&old_claim, &new_claim) {
        return AmendmentRelationVerdict::SplitShipmentActive;
    }
    let old_up = old_text.to_ascii_uppercase();
    let new_up = new_text.to_ascii_uppercase();
    let ordinal_split = (old_up.contains("1ST SHIPMENT") && new_up.contains("2ND SHIPMENT"))
        || (old_up.contains("FIRST SHIPMENT") && new_up.contains("SECOND SHIPMENT"));
    if ordinal_split {
        return AmendmentRelationVerdict::SplitShipmentActive;
    }
    if ["AMENDMENT", "REVISED", "CORRECTION", "SWITCH B/L", ":26E:", "MT707"]
        .iter()
        .any(|kw| new_up.contains(kw))
    {
        return AmendmentRelationVerdict::SupersedesPrevious;
    }
    AmendmentRelationVerdict::CoexistDistinct
}

/// 4-Step Declarative Interlock Spec for Bonded Area Cargo Release (보세구역 반출 인터록).
pub fn bonded_release_interlock_specs() -> Vec<InterlockStepSpec> {
    vec![
        InterlockStepSpec {
            no: 1,
            name: "customs_clearance_verified".to_string(),
            check: InterlockCheck::AtLeast {
                tag: "customs_cleared".to_string(),
                value: 1.0,
            },
        },
        InterlockStepSpec {
            no: 2,
            name: "duty_or_lg_bond_covered".to_string(),
            check: InterlockCheck::AtLeast {
                tag: "financial_covered".to_string(),
                value: 1.0,
            },
        },
        InterlockStepSpec {
            no: 3,
            name: "demurrage_detention_cleared".to_string(),
            check: InterlockCheck::Below {
                tag: "unpaid_demurrage".to_string(),
                value: 0.01,
            },
        },
        InterlockStepSpec {
            no: 4,
            name: "warehouse_loto_supervisor_release".to_string(),
            check: InterlockCheck::Loto,
        },
    ]
}

/// 4-Step Declarative Interlock Spec for Hazmat / DG Inbound Receiving (위험물 반입 인터록).
pub fn hazmat_inbound_interlock_specs() -> Vec<InterlockStepSpec> {
    vec![
        InterlockStepSpec {
            no: 1,
            name: "dgd_and_msds_present".to_string(),
            check: InterlockCheck::AtLeast {
                tag: "dg_docs_present".to_string(),
                value: 1.0,
            },
        },
        InterlockStepSpec {
            no: 2,
            name: "flash_point_and_un_checked".to_string(),
            check: InterlockCheck::AtLeast {
                tag: "un_class_verified".to_string(),
                value: 1.0,
            },
        },
        InterlockStepSpec {
            no: 3,
            name: "incompatible_segregation_clear".to_string(),
            check: InterlockCheck::Below {
                tag: "segregation_conflict".to_string(),
                value: 0.0,
            },
        },
        InterlockStepSpec {
            no: 4,
            name: "safety_officer_loto_signoff".to_string(),
            check: InterlockCheck::Loto,
        },
    ]
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InterlockEvalReport {
    pub profile: String,
    pub state: InterlockState,
    pub verdict: AgentVerdict,
    pub audit_head: String,
    pub audit_verified: bool,
}

/// Evaluates Bonded Release or Hazmat Inbound interlock profile, optionally applying supervisor LOTO signoff,
/// maps 5-Gate `AgentVerdict`, and seals a SHA-256 `AuditChain` entry.
pub fn evaluate_trade_interlock_profile(
    profile: &str,
    telemetry: &BTreeMap<String, f64>,
    supervisor: Option<&str>,
) -> std::result::Result<InterlockEvalReport, String> {
    let specs = match profile {
        "bonded_release" => bonded_release_interlock_specs(),
        "hazmat_inbound" => hazmat_inbound_interlock_specs(),
        other => return Err(format!("unknown trade interlock profile '{other}'")),
    };
    let mut st = evaluate_interlock(profile, &specs, telemetry);
    if let Some(sup) = supervisor.map(str::trim).filter(|s| !s.is_empty()) {
        record_interlock(
            &mut st,
            4,
            InterlockEvidence::RadioLoto {
                supervisor: sup.to_string(),
            },
        )
        .map_err(|e| e.to_string())?;
    }
    let verdict = if st.complete() {
        AgentVerdict::G3EligibleNormal
    } else {
        AgentVerdict::G3InterceptInterlockOrder
    };
    let mut chain = AuditChain::default();
    let now_ms = chrono::Utc::now().timestamp_millis();
    chain.append(
        now_ms,
        profile,
        if st.complete() {
            "interlock_complete"
        } else {
            "interlock_pending"
        },
        Some(json!({ "verdict": format!("{:?}", verdict), "complete": st.complete() })),
    );
    Ok(InterlockEvalReport {
        profile: profile.to_string(),
        state: st,
        verdict,
        audit_head: chain.head().to_string(),
        audit_verified: chain.verify(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kks_repair_and_fact_gate_preserve_guardrails() {
        let repaired = repair_trade_code("1O-laa-10-aa-123", CodeScheme::Kks);
        assert_eq!(repaired, "10LAA10AA123");
        let (ok_draft, passed, bad) = verify_trade_draft_facts(
            "Confirmed quantity 2000 PCS under PO-99281A",
            &["2000 PCS", "PO-99281A"],
            "fallback",
        );
        assert!(passed && bad.is_empty() && ok_draft.contains("2000 PCS"));
        let (fb, failed_ok, hallucinated) = verify_trade_draft_facts(
            "CONFIRMED QUANTITY G3_VIOLATION UNDER PO-99281A",
            &["2000 PCS", "PO-99281A"],
            "fallback safe",
        );
        assert!(!failed_ok && fb == "fallback safe" && hallucinated.len() >= 2);
    }

    #[test]
    fn enriches_3tier_scope_mt707_and_split_vs_supersede() {
        let mut doc = json!({
            "doc_type": "LC",
            "doc_number": "LC-88492011-AMD1",
            "pol": "kr pus",
            "text": ":20:LC-88492011\n:26E:1\n:31D:2026-11-30\n:79:AMENDMENT NO.1",
            "weight_gross": 5000,
            "weight_net": 5200,
        });
        let rep = verify_and_enrich_extracted_trade_doc("LC", &mut doc, "id-1");
        assert_eq!(doc.get("pol_locode").and_then(|v| v.as_str()), Some("KRPUS"));
        assert_eq!(doc.get("amendment_seq").and_then(|v| v.as_u64()), Some(1));
        assert_eq!(doc.get("lot_ref").and_then(|v| v.as_str()), Some("LC88492011"));
        assert!(!rep.warnings.is_empty());

        assert_eq!(
            classify_split_vs_supersede("1ST SHIPMENT 100 CTN", "2ND SHIPMENT 100 CTN"),
            AmendmentRelationVerdict::SplitShipmentActive
        );
        assert_eq!(
            classify_split_vs_supersede("LC-88492011 USD 50000", "AMENDMENT NO.1 LC-88492011 USD 60000"),
            AmendmentRelationVerdict::SupersedesPrevious
        );
    }

    #[test]
    fn docs_preflight_strips_covert_chars_via_lv_doc() {
        let csv_bytes = "Item\u{202E}Desc,Qty\nBolt,10\n".as_bytes();
        let sum = parse_and_sanitize_docs_bytes("csv", csv_bytes).expect("csv parse");
        assert_eq!(sum.vision_fallback, VisionFallbackNeed::None);
        assert!(sum.stripped_covert_artifacts >= 1);
        assert!(!sum.clean_text.contains('\u{202E}'));
    }

    #[test]
    fn bonded_and_hazmat_interlocks_enforce_order_and_seal_audit() {
        let mut tel = BTreeMap::new();
        tel.insert("customs_cleared".into(), 1.0);
        tel.insert("financial_covered".into(), 1.0);
        tel.insert("unpaid_demurrage".into(), 0.0);
        let pending = evaluate_trade_interlock_profile("bonded_release", &tel, None).unwrap();
        assert_eq!(pending.verdict, AgentVerdict::G3InterceptInterlockOrder);
        assert!(pending.audit_verified);
        let cleared = evaluate_trade_interlock_profile("bonded_release", &tel, Some("sup-customs-01")).unwrap();
        assert_eq!(cleared.verdict, AgentVerdict::G3EligibleNormal);
        assert!(cleared.state.complete());

        let mut haz_tel = BTreeMap::new();
        haz_tel.insert("dg_docs_present".into(), 1.0);
        let err = evaluate_trade_interlock_profile("hazmat_inbound", &haz_tel, Some("sup-hse-02")).unwrap_err();
        assert!(err.contains("G3_INTERCEPT_INTERLOCK_ORDER"));
    }
}
