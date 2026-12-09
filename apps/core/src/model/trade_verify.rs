use anyhow::Result;
use image::GrayImage;
use logis_schema::lot_materializer::{verify_incoterms_consistency, verify_physical_conservation};
use logis_schema::trade_code::{repair_code_strict, CodeRepairOutcome, TradeCodeScheme};
use logis_schema::trade_scope::{
    detect_party_contamination, extract_party_triad, resolve_scope_bundle, PartyTriad,
    TradeScopeBundle,
};
use logis_schema::trade_supersede::{parse_mt707_amendment, Mt707Amendment};
use lv_agent::gates::{check_manual_amount, AgentVerdict, FIELD_FORBIDDEN};
use lv_agent::interlock::{
    evaluate_interlock, record_interlock, AuditChain, InterlockCheck, InterlockEvidence,
    InterlockState, InterlockStepSpec,
};
use lv_agent::sql_guard::validate_sql_predicate;
use lv_agent::staged::{run_staged, Commit, StagedEngine, StagedSnapshot};
use lv_core::watch::{EpochWatch, VisionAbort};
use lv_doc::docs::{
    parse_docs_bytes, sanitize_doc_ir, CovertArtifactKind, DocBlock, TrackChange,
    VisionFallbackNeed,
};
use lv_doc::vision::table_grid_reverse::{inject_virtual_gridlines, VIRTUAL_GRIDLINE_LUMA};
use lv_doc::vision::tiling::{a0_tiles, Tile};
pub use lv_domain::CodeScheme;
use lv_domain::repair_code;
use lv_planar::gate::{evaluate_readability, ReadabilityGateCfg, ReadabilityVerdict};
use lv_router::cross_app_coord::{CrossAppCoordinator, GpuLeaseState};
use lv_screen::naflex::{redact_rgb_for_naflex, Preprocess, DEFAULT_MAX_PATCHES};
use lv_screen::sensor::{LogLumSensor, PurgableSensor};
use lv_spatial::camera::{Intrinsics, Pose};
use lv_spatial::planar::PlanarPatch3D;
use premium_discount_nms::embed::HashedNgramEmbedder;
use premium_discount_relay::{
    claim, compare, condition_disjoint, ChangeKind, KeyClusters, QuarantineEntry,
    QuarantineLedger, QuarantineSyncState, Record as RelayRecord, Relation, RelayConfig, Sentence,
    Standing, Token,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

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

fn is_split_ordinal_or_qualifier(up: &str) -> bool {
    if matches!(
        up,
        "FIRST" | "SECOND" | "THIRD" | "FOURTH" | "FIFTH" | "SIXTH" | "SEVENTH" | "EIGHTH"
            | "NINTH" | "TENTH" | "ELEVENTH" | "TWELFTH" | "THIRTEENTH" | "FOURTEENTH"
            | "FIFTEENTH" | "SIXTEENTH" | "SEVENTEENTH" | "EIGHTEENTH" | "NINETEENTH" | "TWENTIETH"
            | "PARTIAL" | "LOT" | "PHASE" | "INSTALMENT" | "INSTALLMENT" | "SPLIT"
            | "분할선적" | "선적분" | "할부선적" | "分批" | "TEILLIEFERUNG"
    ) {
        return true;
    }
    // ^\d+(ST|ND|RD|TH)$
    if let Some(num) = up
        .strip_suffix("ST")
        .or_else(|| up.strip_suffix("ND"))
        .or_else(|| up.strip_suffix("RD"))
        .or_else(|| up.strip_suffix("TH"))
    {
        if !num.is_empty() && num.bytes().all(|b| b.is_ascii_digit()) {
            return true;
        }
    }
    // ^\d+차(분)?$
    if let Some(num) = up.strip_suffix("차분").or_else(|| up.strip_suffix('차')) {
        if !num.is_empty() && num.bytes().all(|b| b.is_ascii_digit()) {
            return true;
        }
    }
    // ^第\d+[回批]?$
    if let Some(rest) = up.strip_prefix('第') {
        let core = rest.strip_suffix('回').or_else(|| rest.strip_suffix('批')).unwrap_or(rest);
        if !core.is_empty() && core.bytes().all(|b| b.is_ascii_digit()) {
            return true;
        }
    }
    false
}

fn to_relay_sentence(text: &str) -> Sentence {
    let raw_parts: Vec<String> = text
        .split(|c: char| c.is_whitespace() || c == '-' || c == '/' || c == '(' || c == ')' || c == '[' || c == ']' || c == '#')
        .map(|s| s.trim_matches(|c: char| matches!(c, ',' | '.' | ':' | ';' | '"' | '\'')))
        .filter(|s| !s.is_empty())
        .map(|s| s.to_string())
        .collect();
    let root_idx = raw_parts
        .iter()
        .position(|w| {
            let up = w.to_ascii_uppercase();
            !is_split_ordinal_or_qualifier(&up)
                && !w.chars().all(|c| c.is_ascii_digit() || c == '.' || c == ',')
        })
        .unwrap_or(0);
    let tokens = raw_parts
        .iter()
        .enumerate()
        .map(|(i, w)| {
            let up = w.to_ascii_uppercase();
            let is_num = w.chars().any(|c| c.is_ascii_digit())
                && w.chars().all(|c| c.is_ascii_digit() || c == '.' || c == ',');
            let upos = if is_num && !is_split_ordinal_or_qualifier(&up) {
                "NUM"
            } else if is_split_ordinal_or_qualifier(&up) {
                "ADJ"
            } else {
                "NOUN"
            };
            Token {
                text: w.clone(),
                lemma: w.to_lowercase(),
                upos: upos.to_string(),
                deprel: if i == root_idx { "root".into() } else { "compound".into() },
                head: if i == root_idx { 0 } else { root_idx + 1 },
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
    let old_sent = to_relay_sentence(old_text);
    let new_sent = to_relay_sentence(new_text);
    let old_claim = claim(&old_sent);
    let new_claim = claim(&new_sent);
    if condition_disjoint(&old_claim, &new_claim) {
        return AmendmentRelationVerdict::SplitShipmentActive;
    }
    let old_quals: Vec<&str> = old_sent.tokens.iter().filter(|t| t.upos == "ADJ").map(|t| t.lemma.as_str()).collect();
    let new_quals: Vec<&str> = new_sent.tokens.iter().filter(|t| t.upos == "ADJ").map(|t| t.lemma.as_str()).collect();
    if !old_quals.is_empty() && !new_quals.is_empty() && old_quals != new_quals {
        return AmendmentRelationVerdict::SplitShipmentActive;
    }
    let new_up = new_text.to_ascii_uppercase();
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

/// Gate 2 guard (`LC-LV-04`): permits manual downward edits and blocks unproven manual amount increases.
pub fn guard_trade_manual_amount(
    verified_sum: i64,
    requested: i64,
    evidence_sum: i64,
) -> std::result::Result<(), AgentVerdict> {
    check_manual_amount(verified_sum, requested, evidence_sum)
}

/// Read-only SQL predicate sanitizer (`LC-LV-04` / Rule 4): rejects DDL/DML/stacked SQL & raw gov IDs.
pub fn validate_trade_sql_filter(predicate: &str) -> std::result::Result<(), String> {
    validate_sql_predicate(predicate).map_err(|e| e.to_string())
}

fn to_polarity_sentence(raw: &str) -> Sentence {
    let words: Vec<&str> = raw.split_whitespace().collect();
    let total = words.len();
    let tokens = words
        .into_iter()
        .enumerate()
        .map(|(idx, w)| {
            let upos = if w.chars().any(|c| c.is_ascii_digit()) {
                "NUM"
            } else {
                "NOUN"
            };
            let is_last = idx + 1 == total;
            Token {
                text: w.to_string(),
                lemma: w.to_lowercase(),
                upos: upos.to_string(),
                deprel: if is_last { "root".into() } else { "obj".into() },
                head: if is_last { 0 } else { total },
            }
        })
        .collect();
    Sentence {
        text: raw.to_string(),
        tokens,
    }
}

/// Detects opposing predicate polarity flips (`LC-PD-03`, e.g., "부분 선적 가능" -> "부분 선적 불가")
/// while respecting disjoint conditional qualifiers (`1ST SHIPMENT` vs `2ND SHIPMENT`).
pub fn detect_trade_clause_polarity_flip(
    old_clause: &str,
    new_clause: &str,
    old_at_ms: i64,
    new_at_ms: i64,
) -> bool {
    let old_s = to_polarity_sentence(old_clause);
    let new_s = to_polarity_sentence(new_clause);
    let old_claim = claim(&old_s);
    let new_claim = claim(&new_s);
    if old_claim.negated != new_claim.negated
        && !condition_disjoint(&old_claim, &new_claim)
        && !old_claim.core.is_empty()
        && old_claim.core.intersection(&new_claim.core).next().is_some()
    {
        return true;
    }
    let old_rec = RelayRecord {
        sentences: vec![old_s],
        at_ms: old_at_ms,
    };
    let new_rec = RelayRecord {
        sentences: vec![new_s],
        at_ms: new_at_ms,
    };
    let embedder = HashedNgramEmbedder::default();
    let (rel, _) = compare(
        &old_rec,
        &new_rec,
        &KeyClusters::default(),
        &embedder,
        &RelayConfig::for_embedding_gemma2(),
    );
    matches!(
        rel,
        Relation::Supersedes { ref changes, .. }
            if changes.iter().any(|c| c.kind == ChangeKind::PolarityFlip)
    )
}

/// Self-reinstating local quarantine ledger (`LC-PD-03`): revoking an amending doc restores the prior doc.
#[derive(Debug, Default)]
pub struct TradeQuarantineBook {
    ledger: QuarantineLedger,
    revoked: BTreeSet<String>,
}

impl TradeQuarantineBook {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn record_amendment(
        &mut self,
        cc: &str,
        old_id: &str,
        new_id: &str,
        old_at_ms: i64,
        new_at_ms: i64,
        recorded_at_ms: i64,
    ) -> bool {
        self.ledger.record(QuarantineEntry {
            cc: cc.to_string(),
            old_id: old_id.to_string(),
            new_id: new_id.to_string(),
            old_to: None,
            new_to: None,
            old_at_ms,
            new_at_ms,
            value_diff: None,
            recorded_at_ms,
            sync_state: QuarantineSyncState::LocalOnlyCrossScope,
        })
    }

    pub fn revoke_amendment(&mut self, doc_id: &str) {
        self.revoked.insert(doc_id.to_string());
    }

    fn standing_for(&self, id: &str) -> Standing {
        if self.revoked.contains(id) {
            Standing {
                gone: true,
                ..Standing::default()
            }
        } else {
            Standing::default()
        }
    }

    pub fn is_superseded(&self, cc: &str, doc_id: &str) -> bool {
        self.ledger
            .is_quarantined(cc, doc_id, |id| self.standing_for(id))
    }

    pub fn final_operative_doc(&self, cc: &str, doc_id: &str) -> String {
        self.ledger
            .final_version(cc, doc_id, |id| self.standing_for(id))
    }
}

/// Result of pre-VLM 3D readability gating + A0 4x4 tiling + virtual `Luma = 180` table grid restoration (`LC-LV-03`).
#[derive(Debug, Clone, PartialEq)]
pub struct ScannedTradePrecheck {
    pub readability: ReadabilityVerdict,
    pub allow_vlm: bool,
    pub vlm_calls: usize,
    pub tiles: Vec<Tile>,
    pub virtual_grid_valleys_x: Vec<u32>,
    pub virtual_grid_valleys_y: Vec<u32>,
    pub gridline_luma: u8,
}

/// Blocks illegible crops with `ApproachForRead` and `0` VLM calls; on readable pages partitions A0 4x4 tiles
/// and injects `Luma = 180` virtual gridlines for borderless multi-column tables.
pub fn precheck_scanned_trade_page(
    gray: &GrayImage,
    patch3d: &PlanarPatch3D,
    intr: &Intrinsics,
    pose: &Pose,
    cfg: &ReadabilityGateCfg,
) -> ScannedTradePrecheck {
    let readability = evaluate_readability(patch3d, intr, pose, cfg);
    if matches!(readability, ReadabilityVerdict::NeedReposition(_)) {
        return ScannedTradePrecheck {
            readability,
            allow_vlm: false,
            vlm_calls: 0,
            tiles: Vec::new(),
            virtual_grid_valleys_x: Vec::new(),
            virtual_grid_valleys_y: Vec::new(),
            gridline_luma: VIRTUAL_GRIDLINE_LUMA,
        };
    }
    let tiles = a0_tiles(gray.dimensions());
    let (vx, vy) = match inject_virtual_gridlines(gray, 2) {
        Some((_, vx, vy)) => (vx, vy),
        None => (Vec::new(), Vec::new()),
    };
    ScannedTradePrecheck {
        readability,
        allow_vlm: true,
        vlm_calls: 1,
        tiles,
        virtual_grid_valleys_x: vx,
        virtual_grid_valleys_y: vy,
        gridline_luma: VIRTUAL_GRIDLINE_LUMA,
    }
}

/// Lock-free read-snapshot inference guard + 3-stage `CrossAppCoordinator` GPU lease handoff (`LC-LV-02`).
pub struct TradeStagedGuard<S> {
    engine: Mutex<StagedEngine<S>>,
    coordinator: Mutex<CrossAppCoordinator>,
}

impl<S> TradeStagedGuard<S> {
    pub fn new(state: S) -> Self {
        Self {
            engine: Mutex::new(StagedEngine::new(state)),
            coordinator: Mutex::new(CrossAppCoordinator::default()),
        }
    }

    pub fn run_read_staged<I, O, T>(
        &self,
        prepare: impl FnMut(&mut StagedEngine<S>) -> Result<StagedSnapshot<I>>,
        infer_fn: impl FnMut(&I) -> Result<O>,
        commit_fn: impl FnMut(&mut StagedEngine<S>, u64, O) -> Result<Commit<T>>,
    ) -> Result<T> {
        run_staged(&self.engine, prepare, infer_fn, commit_fn)
    }

    pub fn gpu_lease(&self) -> GpuLeaseState {
        self.coordinator
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .gpu_lease
    }

    pub fn enter_coexist_sim(&self) {
        self.coordinator
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .enter_coexist_sim();
    }

    pub fn acquire_stage_pinned_lock(&self) {
        self.coordinator
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .acquire_stage_pinned_lock();
    }

    pub fn release_stage_pinned_lock(&self) {
        self.coordinator
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .release_stage_pinned_lock();
    }
}

/// Outcome of privacy-epoch gated screen capture & partial NaFlex redaction (`LC-LV-05`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrivacyCaptureOutcome {
    pub masked_patches: Vec<u32>,
    pub sensor_primed: bool,
}

/// Checks `EpochWatch` before frame use; on `sensitive_hit` or stale epoch bumps `privacy_epoch`,
/// zeroizes `rgb`, and purges `LogLumSensor` residue (`sensor.purge_privacy_residue()`).
#[allow(clippy::too_many_arguments)]
pub fn capture_privacy_shield_rgb(
    rgb: &mut [u8],
    w: usize,
    h: usize,
    redaction_zones: &[(f32, f32, f32, f32)],
    privacy_epoch: &AtomicU64,
    captured_epoch: u64,
    sensitive_hit: bool,
    sensor: &mut LogLumSensor,
) -> std::result::Result<PrivacyCaptureOutcome, VisionAbort> {
    let watch = EpochWatch::new(privacy_epoch, captured_epoch);
    if sensitive_hit {
        privacy_epoch.fetch_add(1, Ordering::AcqRel);
        rgb.fill(0);
        sensor.purge_privacy_residue();
        return Err(VisionAbort::PrivacyLocked);
    }
    if watch.check().is_err() {
        rgb.fill(0);
        sensor.purge_privacy_residue();
        return Err(VisionAbort::PrivacyLocked);
    }
    let masked_patches = redact_rgb_for_naflex(
        rgb,
        w,
        h,
        redaction_zones,
        DEFAULT_MAX_PATCHES,
        &Preprocess::SIGLIP2,
    );
    Ok(PrivacyCaptureOutcome {
        masked_patches,
        sensor_primed: sensor.is_primed(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Luma;
    use lv_spatial::egoexo::ViewObs;
    use lv_spatial::planar::{PhysicalFormFactor, SurfaceClassHint};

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

    #[test]
    fn manual_amount_sql_polarity_and_self_reinstating_quarantine_work() {
        assert!(guard_trade_manual_amount(1000, 900, 0).is_ok());
        assert!(guard_trade_manual_amount(1000, 1200, 300).is_ok());
        assert_eq!(
            guard_trade_manual_amount(1000, 1500, 300),
            Err(AgentVerdict::G2BlockUnprovenEdit)
        );

        assert!(validate_trade_sql_filter("doc_id = 'PO-2026' AND updated_at > 0").is_ok());
        assert!(validate_trade_sql_filter("1=1; DROP TABLE docs").is_err());

        assert!(detect_trade_clause_polarity_flip(
            "부분 선적 가능",
            "부분 선적 불가",
            1_000,
            2_000
        ));
        assert!(!detect_trade_clause_polarity_flip(
            "1ST SHIPMENT 100 CTN",
            "2ND SHIPMENT 100 CTN",
            1_000,
            2_000
        ));

        let mut book = TradeQuarantineBook::new();
        assert!(book.record_amendment("trade.lc", "LC-1", "LC-1-AMD1", 1_000, 2_000, 2_100));
        assert!(book.is_superseded("trade.lc", "LC-1"));
        assert_eq!(book.final_operative_doc("trade.lc", "LC-1"), "LC-1-AMD1");

        book.revoke_amendment("LC-1-AMD1");
        assert!(!book.is_superseded("trade.lc", "LC-1"));
        assert_eq!(book.final_operative_doc("trade.lc", "LC-1"), "LC-1");
    }

    #[test]
    fn scanned_trade_precheck_blocks_illegible_and_restores_borderless_grid() {
        let intr = Intrinsics::pinhole(1280, 720, 60.0);
        let pose = Pose::at_pos(0.0, 1.6, 0.0);
        let cfg = ReadabilityGateCfg::default();
        let obs = ViewObs {
            origin: [0.0, 1.6, 0.0],
            point: [0.0, 1.0, 1.5],
            sigma_z: 0.005,
            sigma_theta: 0.002,
            weight: 1.0,
        };
        let mut patch = PlanarPatch3D {
            center_w: [0.0, 1.0, 1.5],
            normal_w: [0.0, 0.0, -1.0],
            tangent_u_w: [1.0, 0.0, 0.0],
            tangent_v_w: [0.0, 1.0, 0.0],
            width_mm: 210.0,
            height_mm: 297.0,
            form_factor: PhysicalFormFactor::IsoA4,
            hint: SurfaceClassHint::PaperDocument,
            corners_w: [[0.0; 3]; 4],
            corners_px: [[200.0, 100.0], [1000.0, 100.0], [1000.0, 600.0], [200.0, 600.0]],
            effective_px_per_mm_u: 2.0,
            effective_px_per_mm_v: 6.0,
            view_cos: 0.95,
            depth_hole_frac: 0.0,
            plane_rmse_m: 0.001,
            sigma_z_m: 0.002,
            inliers: 128,
            view_obs: obs,
        };

        let mut gray = GrayImage::from_pixel(200, 110, Luma([252]));
        for y_band in [12u32, 46, 80] {
            for col in [15u32, 60, 105, 150] {
                for y in y_band..y_band + 16 {
                    for x in col..col + 24 {
                        gray.put_pixel(x, y, Luma([30]));
                    }
                }
            }
        }

        let blocked = precheck_scanned_trade_page(&gray, &patch, &intr, &pose, &cfg);
        assert!(matches!(blocked.readability, ReadabilityVerdict::NeedReposition(_)));
        assert!(!blocked.allow_vlm);
        assert_eq!(blocked.vlm_calls, 0);

        patch.effective_px_per_mm_u = 6.0;
        let passed = precheck_scanned_trade_page(&gray, &patch, &intr, &pose, &cfg);
        assert!(matches!(passed.readability, ReadabilityVerdict::Pass { .. }));
        assert!(passed.allow_vlm);
        assert_eq!(passed.vlm_calls, 1);
        assert_eq!(passed.tiles.len(), 16);
        assert_eq!(passed.virtual_grid_valleys_x.len(), 3);
        assert_eq!(passed.virtual_grid_valleys_y.len(), 2);
        assert_eq!(passed.gridline_luma, 180);
    }

    #[test]
    fn staged_guard_and_privacy_capture_enforce_lease_and_zeroize() {
        let guard = TradeStagedGuard::new(vec![10u32, 20u32]);
        let sum = guard
            .run_read_staged(
                |eng| {
                    Ok(StagedSnapshot {
                        rev: eng.rev,
                        input: eng.state.clone(),
                    })
                },
                |inp| Ok(inp.iter().sum::<u32>()),
                |eng, _rev, total| {
                    eng.state.push(total);
                    Ok(Commit::Done(total))
                },
            )
            .expect("staged commit");
        assert_eq!(sum, 30);
        assert_eq!(guard.gpu_lease(), GpuLeaseState::LouisExclusive);
        guard.enter_coexist_sim();
        assert_eq!(guard.gpu_lease(), GpuLeaseState::CoexistSim);
        guard.acquire_stage_pinned_lock();
        assert!(matches!(
            guard.gpu_lease(),
            GpuLeaseState::StagePinnedLock { .. }
        ));
        guard.release_stage_pinned_lock();
        assert_eq!(guard.gpu_lease(), GpuLeaseState::LouisExclusive);

        let w = 64;
        let h = 64;
        let mut sensor = LogLumSensor::new(w, h, 0.15);
        let bgra = vec![200u8; w * h * 4];
        sensor.process_bgra(&bgra);
        assert!(sensor.is_primed());

        let epoch = AtomicU64::new(0);
        let mut rgb = vec![120u8; w * h * 3];
        let ok = capture_privacy_shield_rgb(
            &mut rgb,
            w,
            h,
            &[(0.1, 0.1, 0.3, 0.3)],
            &epoch,
            0,
            false,
            &mut sensor,
        )
        .expect("partial redaction succeeds");
        assert!(!ok.masked_patches.is_empty());
        assert!(ok.sensor_primed);
        assert!(rgb.iter().any(|&b| b == 0));

        let err = capture_privacy_shield_rgb(
            &mut rgb,
            w,
            h,
            &[],
            &epoch,
            0,
            true,
            &mut sensor,
        )
        .expect_err("sensitive screen triggers lockdown");
        assert_eq!(err, VisionAbort::PrivacyLocked);
        assert_eq!(epoch.load(Ordering::Acquire), 1);
        assert!(rgb.iter().all(|&b| b == 0));
        assert!(!sensor.is_primed());
    }
}
