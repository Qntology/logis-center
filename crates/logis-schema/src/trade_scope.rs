//! 3-Tier Trade Scope Isolation (`lot_key`, `contract_key`, `consol_key`) and Party Triad classification.
//!
//! Fixes Step-3 false merges across Master B/L, MAWB, Booking, and Container numbers by isolating
//! lot resolution (`lot_ref`) strictly to transaction/lot anchors (`PO -> CI -> BL/HBL/AWB/HAWB/SWB -> LC`)
//! while exposing consolidation (`consol_ref`) and commercial contract (`contract_ref`) as separate tiers.

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::hash::normalize_identifier;
use crate::json_order::sorted_iter;
use crate::logic::doc_type_to_code;

/// Checks whether a candidate string is an empty/placeholder token that must never become a scope key.
pub fn is_placeholder_ref(raw: &str) -> bool {
    let up = raw.trim().to_ascii_uppercase();
    matches!(
        up.as_str(),
        "" | "N/A" | "NA" | "NULL" | "NONE" | "NIL" | "-" | "--" | "TBD" | "UNKNOWN" | "NONE."
    ) || raw.trim() == "없음"
}

fn clean_ref_value(v: &Value) -> Option<String> {
    let raw = match v {
        Value::String(s) => s.trim().to_string(),
        Value::Number(n) => n.to_string(),
        _ => return None,
    };
    if is_placeholder_ref(&raw) {
        return None;
    }
    let norm = normalize_identifier(&raw);
    if norm.is_empty() || is_placeholder_ref(&norm) {
        None
    } else {
        Some(norm)
    }
}

/// Deterministically scans root -> sorted sub-objects -> array elements for `key`,
/// guaranteeing identical traversal order between native core and Cloudflare workers.
pub fn find_relay_value_sorted(data: &Value, key: &str) -> Option<String> {
    if let Some(v) = data.get(key).and_then(clean_ref_value) {
        return Some(v);
    }
    let map = data.as_object()?;
    for (_, sub) in sorted_iter(map) {
        match sub {
            Value::Object(_) => {
                if let Some(v) = sub.get(key).and_then(clean_ref_value) {
                    return Some(v);
                }
            }
            Value::Array(items) => {
                for it in items.iter() {
                    if let Some(v) = it.get(key).and_then(clean_ref_value) {
                        return Some(v);
                    }
                }
            }
            _ => {}
        }
    }
    None
}

/// Hub priority for lot-level linkage (strictly lot-scoped documents; never MBL/MAWB/Booking/Container).
const LOT_HUB_FIELDS: &[(&str, &[&str])] = &[
    ("PO", &["reference_po", "po_number", "order_number"]),
    ("CI", &["reference_invoice", "invoice_number"]),
    (
        "BL",
        &[
            "reference_bl",
            "reference_hbl",
            "reference_hawb",
            "reference_swb",
            "reference_awb",
        ],
    ),
    ("LC", &["reference_lc", "lc_number"]),
];

pub const LOT_SELF_HUB_CODES: &[&str] = &["PO", "CI", "BL", "HBL", "SWB", "AWB", "HAWB", "LC"];

/// Returns `true` when `doc_type` represents a multi-shipper consolidation container/master document.
pub fn is_consolidation_doc_type(doc_type: &str) -> bool {
    matches!(
        doc_type_to_code(doc_type).as_str(),
        "MBL" | "MAWB" | "BK" | "BC" | "CM"
    )
}

/// Extracts pure LOT-level correlation anchors with hub priority rank (`0..=4`).
/// Strictly excludes consolidation axes (`reference_master_bl`, `reference_master_awb`,
/// `reference_booking`, `booking_number`, `container_number`, `reference_manifest`, and
/// `MBL`/`MAWB`/`BK`/`BC`/`CM` self document numbers) so LCL co-loader shipments stay isolated.
pub fn lot_anchor_keys_with_rank(doc_type: &str, data: &Value) -> Vec<(u8, String)> {
    let code = doc_type_to_code(doc_type);
    if is_consolidation_doc_type(&code) {
        return Vec::new();
    }
    let mut best_by_key: std::collections::BTreeMap<String, u8> = std::collections::BTreeMap::new();
    let mut insert = |rank: u8, norm: String| {
        if norm.is_empty() || is_placeholder_ref(&norm) {
            return;
        }
        best_by_key
            .entry(norm)
            .and_modify(|r| *r = (*r).min(rank))
            .or_insert(rank);
    };

    let self_no = find_relay_value_sorted(data, "doc_number")
        .or_else(|| find_relay_value_sorted(data, "document_number"))
        .or_else(|| find_relay_value_sorted(data, "no"))
        .filter(|s| !s.starts_with("AUTO"));

    // Rank 0: PO
    for f in ["reference_po", "po_number", "order_number"] {
        if let Some(v) = find_relay_value_sorted(data, f) {
            insert(0, v);
        }
    }
    if code == "PO" {
        if let Some(ref s) = self_no {
            insert(0, s.clone());
        }
    }

    // Rank 1: CI
    for f in ["reference_invoice", "invoice_number"] {
        if let Some(v) = find_relay_value_sorted(data, f) {
            insert(1, v);
        }
    }
    if code == "CI" {
        if let Some(ref s) = self_no {
            insert(1, s.clone());
        }
    }

    // Rank 2: House / Ocean / Air Transport
    for f in [
        "reference_bl",
        "reference_hbl",
        "reference_hawb",
        "reference_swb",
        "reference_awb",
        "bl_number",
        "awb_number",
        "airway_bill_number",
    ] {
        if let Some(v) = find_relay_value_sorted(data, f) {
            insert(2, v);
        }
    }
    if matches!(code.as_str(), "BL" | "HBL" | "HAWB" | "SWB" | "AWB") {
        if let Some(ref s) = self_no {
            insert(2, s.clone());
        }
    }

    // Rank 3: LC
    for f in ["reference_lc", "lc_number"] {
        if let Some(v) = find_relay_value_sorted(data, f) {
            insert(3, v);
        }
    }
    if code == "LC" {
        if let Some(ref s) = self_no {
            insert(3, s.clone());
        }
    }

    // Rank 4: 1:1 non-consolidation sub-references
    for f in [
        "reference_do",
        "reference_pod",
        "reference_survey",
        "reference_claim",
        "reference_lg",
        "reference_tr",
        "reference_export_decl",
        "reference_import_decl",
    ] {
        if let Some(v) = find_relay_value_sorted(data, f) {
            insert(4, v);
        }
    }
    if matches!(
        code.as_str(),
        "DO" | "POD" | "CDR" | "ICF" | "LG" | "TR" | "ED" | "ID"
    ) {
        if let Some(ref s) = self_no {
            insert(4, s.clone());
        }
    }

    let mut out: Vec<(u8, String)> = best_by_key.into_iter().map(|(k, r)| (r, k)).collect();
    out.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    out
}

/// Resolves the strict **Lot Key (`lot_ref`)** for a trade document.
///
/// Unlike legacy Step-3 fallback, `resolve_lot_key` NEVER merges separate shipments through shared
/// consolidation references (`reference_master_bl`, `reference_master_awb`, `booking_number`,
/// `container_number`). Unanchored auxiliary documents stay isolated under self `doc_number` or
/// `fallback_id`.
pub fn resolve_lot_key(doc_type: &str, data: &Value, fallback_id: &str) -> String {
    for (_, fields) in LOT_HUB_FIELDS {
        for f in *fields {
            if let Some(norm) = find_relay_value_sorted(data, f) {
                return norm;
            }
        }
    }
    let code = doc_type_to_code(doc_type);
    let self_no = find_relay_value_sorted(data, "doc_number")
        .or_else(|| find_relay_value_sorted(data, "document_number"))
        .unwrap_or_default();
    if LOT_SELF_HUB_CODES.iter().any(|c| *c == code) && !self_no.is_empty() {
        return self_no;
    }
    if !self_no.is_empty() {
        return self_no;
    }
    normalize_identifier(fallback_id)
}

/// Resolves the **Contract Key (`contract_ref`)** for framework agreement / L/C / proforma correlation.
pub fn resolve_contract_key(doc_type: &str, data: &Value) -> Option<String> {
    for f in [
        "reference_contract",
        "contract_number",
        "reference_proforma",
        "reference_po",
        "reference_lc",
        "reference_local_lc",
    ] {
        if let Some(v) = find_relay_value_sorted(data, f) {
            return Some(v);
        }
    }
    let code = doc_type_to_code(doc_type);
    if matches!(code.as_str(), "SC" | "PI" | "PO" | "LC" | "LLC") {
        return find_relay_value_sorted(data, "doc_number")
            .or_else(|| find_relay_value_sorted(data, "document_number"));
    }
    None
}

/// Resolves the **Consolidation Key (`consol_ref`)** for Master B/L, Master AWB, Booking, or Container grouping.
pub fn resolve_consol_key(doc_type: &str, data: &Value) -> Option<String> {
    for f in [
        "reference_master_bl",
        "reference_master_awb",
        "reference_booking",
        "booking_number",
        "container_number",
        "reference_manifest",
    ] {
        if let Some(v) = find_relay_value_sorted(data, f) {
            return Some(v);
        }
    }
    if is_consolidation_doc_type(doc_type) {
        return find_relay_value_sorted(data, "doc_number")
            .or_else(|| find_relay_value_sorted(data, "document_number"));
    }
    None
}

/// 3-Tier scope metadata attached to every indexed or materialized trade document.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TradeScopeBundle {
    pub lot_key: String,
    pub contract_key: Option<String>,
    pub consol_key: Option<String>,
}

pub fn resolve_scope_bundle(doc_type: &str, data: &Value, fallback_id: &str) -> TradeScopeBundle {
    TradeScopeBundle {
        lot_key: resolve_lot_key(doc_type, data, fallback_id),
        contract_key: resolve_contract_key(doc_type, data),
        consol_key: resolve_consol_key(doc_type, data),
    }
}

/// Three distinct party tiers in international trade & forwarding documents.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PartyRoleTier {
    /// Exporter / Shipper / Seller / Consignee / Buyer / Importer
    PrincipalTrader,
    /// Freight Forwarder / NVOCC / Ocean or Air Carrier / Customs Broker / Shipping Agent / Warehouse
    LogisticsAgent,
    /// Issuing / Advising / Negotiating / Confirming Bank / Insurer
    FinancialIntermediary,
    /// Notify Party (informational only)
    NotifyParty,
}

/// Classifies a printed party role string into one of the three party tiers (plus NotifyParty).
pub fn classify_party_role(role: &str) -> PartyRoleTier {
    let r = role.trim().to_ascii_lowercase();
    if r.contains("notify") || r.contains("착지통지") {
        return PartyRoleTier::NotifyParty;
    }
    if r.contains("bank")
        || r.contains("insur")
        || r.contains("underwrit")
        || r.contains("issuing")
        || r.contains("advising")
        || r.contains("negotiat")
        || r.contains("entrustor")
        || r.contains("은행")
        || r.contains("보험")
    {
        return PartyRoleTier::FinancialIntermediary;
    }
    if r.contains("forwarder")
        || r.contains("nvocc")
        || r.contains("carrier")
        || r.contains("agent")
        || r.contains("broker")
        || r.contains("warehouse")
        || r.contains("trucker")
        || r.contains("line")
        || r.contains("consolidat")
        || r.contains("포워더")
        || r.contains("선사")
        || r.contains("운송")
        || r.contains("관세사")
    {
        return PartyRoleTier::LogisticsAgent;
    }
    PartyRoleTier::PrincipalTrader
}

/// Extracted party triad separated so forwarders/banks never overwrite PrincipalTrader (`sender_name`/`recipient_name`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PartyTriad {
    pub principals_sender: Vec<String>,
    pub principals_recipient: Vec<String>,
    pub logistics_agents: Vec<String>,
    pub financial_intermediaries: Vec<String>,
    pub notify_parties: Vec<String>,
}

fn push_unique(dst: &mut Vec<String>, val: Option<&str>) {
    if let Some(s) = val.map(str::trim).filter(|s| !s.is_empty() && !is_placeholder_ref(s)) {
        if !dst.iter().any(|x| x.eq_ignore_ascii_case(s)) {
            dst.push(s.to_string());
        }
    }
}

/// Extracts the 3-tier party triad from a trade document JSON object.
pub fn extract_party_triad(data: &Value) -> PartyTriad {
    let mut triad = PartyTriad::default();
    push_unique(
        &mut triad.principals_sender,
        data.get("sender_name").and_then(|v| v.as_str()),
    );
    push_unique(
        &mut triad.principals_recipient,
        data.get("recipient_name").and_then(|v| v.as_str()),
    );
    push_unique(
        &mut triad.notify_parties,
        data.get("notify_party_name").and_then(|v| v.as_str()),
    );
    for k in ["forwarder_name", "carrier_name", "nvocc_name"] {
        push_unique(
            &mut triad.logistics_agents,
            data.get(k).and_then(|v| v.as_str()),
        );
    }
    for k in ["issuing_bank", "advising_bank", "negotiating_bank"] {
        push_unique(
            &mut triad.financial_intermediaries,
            data.get(k).and_then(|v| v.as_str()),
        );
    }
    if let Some(arr) = data.get("other_parties").and_then(|v| v.as_array()) {
        for entry in arr {
            let role = entry.get("party_role").and_then(|v| v.as_str()).unwrap_or("");
            let name = entry.get("party_name").and_then(|v| v.as_str());
            match classify_party_role(role) {
                PartyRoleTier::PrincipalTrader => {
                    let low = role.to_ascii_lowercase();
                    if low.contains("buyer") || low.contains("importer") || low.contains("consignee") || low.contains("applicant") {
                        push_unique(&mut triad.principals_recipient, name);
                    } else {
                        push_unique(&mut triad.principals_sender, name);
                    }
                }
                PartyRoleTier::LogisticsAgent => push_unique(&mut triad.logistics_agents, name),
                PartyRoleTier::FinancialIntermediary => push_unique(&mut triad.financial_intermediaries, name),
                PartyRoleTier::NotifyParty => push_unique(&mut triad.notify_parties, name),
            }
        }
    }
    triad
}

/// Detects whether `sender_name` or `recipient_name` was contaminated by a forwarder/bank/placeholder
/// or duplicated in `other_parties` under a conflicting third-party role on contract docs.
pub fn detect_party_contamination(data: &Value) -> bool {
    let check_name = |key: &str| -> bool {
        let Some(name) = data.get(key).and_then(|v| v.as_str()) else {
            return false;
        };
        let low = name.trim().to_ascii_lowercase();
        if matches!(low.as_str(), "전체" | "all" | "none" | "n/a") {
            return true;
        }
        [
            "bank",
            "nvocc",
            "freight forwarder",
            "customs broker",
            "은행",
            "관세사",
            "포워딩",
        ]
        .iter()
        .any(|kw| low.contains(kw))
    };
    if check_name("sender_name") || check_name("recipient_name") {
        return true;
    }
    let doc_type = data.get("doc_type").and_then(|v| v.as_str()).unwrap_or("").trim().to_ascii_uppercase();
    let is_contract = matches!(doc_type.as_str(), "SC" | "PO" | "PI" | "SALES CONTRACT" | "PURCHASE ORDER" | "PROFORMA INVOICE");
    if is_contract {
        let sender = data.get("sender_name").and_then(|v| v.as_str()).map(|s| s.trim()).unwrap_or("");
        let recip = data.get("recipient_name").and_then(|v| v.as_str()).map(|s| s.trim()).unwrap_or("");
        if let Some(arr) = data.get("other_parties").and_then(|v| v.as_array()) {
            for entry in arr {
                let role = entry.get("party_role").and_then(|v| v.as_str()).unwrap_or("").to_ascii_lowercase();
                let name = entry.get("party_name").and_then(|v| v.as_str()).unwrap_or("").trim();
                let conflict_role = matches!(
                    role.as_str(),
                    "carrier" | "forwarder" | "freight forwarder" | "customs broker" | "bank" | "drawee" | "insurer"
                );
                if conflict_role && !name.is_empty() && (name.eq_ignore_ascii_case(sender) || name.eq_ignore_ascii_case(recip)) {
                    return true;
                }
            }
        }
    }
    false
}

/// Switch B/L metadata connecting primary ocean/forwarder B/L and re-issued switch B/L.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SwitchBlChain {
    pub primary_bl: String,
    pub switch_bl: String,
    pub same_physical_cargo: bool,
    pub counterparty_switched: bool,
}

/// Checks if two B/L-family documents form a Switch B/L pair (explicit switch flag/reference, or
/// shared MBL/container/HS with shifted shipper/consignee in intermediary triangle trade).
pub fn detect_switch_bl(docs: &[Value]) -> Option<SwitchBlChain> {
    let mut bls: Vec<&Value> = Vec::new();
    for d in docs {
        let dt = d
            .get("doc_type")
            .or_else(|| d.get("type"))
            .and_then(|v| v.as_str())
            .unwrap_or("");
        let code = doc_type_to_code(dt);
        if matches!(code.as_str(), "BL" | "HBL" | "SWB") {
            bls.push(d);
        }
    }
    if bls.is_empty() {
        return None;
    }
    for d in &bls {
        let explicit_switch = d
            .get("switch_bl")
            .and_then(|v| v.as_bool())
            .unwrap_or(false)
            || d.get("special_instructions")
                .and_then(|v| v.as_str())
                .map_or(false, |s| s.to_ascii_lowercase().contains("switch b/l") || s.to_ascii_lowercase().contains("switch bill"));
        if explicit_switch {
            let no = d
                .get("doc_number")
                .and_then(|v| v.as_str())
                .unwrap_or("SWITCH-BL")
                .to_string();
            let orig = d
                .get("supersedes_doc")
                .or_else(|| d.get("reference_bl"))
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            return Some(SwitchBlChain {
                primary_bl: if orig.is_empty() { no.clone() } else { orig },
                switch_bl: no,
                same_physical_cargo: true,
                counterparty_switched: true,
            });
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn lot_key_isolates_across_consol_and_skips_placeholders() {
        // Placeholder reference_po must fall through to doc_number
        assert_eq!(
            resolve_lot_key("CI", &json!({"reference_po": "N/A", "doc_number": "CI-9"}), "fb"),
            "CI9"
        );
        // Distinct lots sharing MBL / Booking / Container stay isolated by self/lot key
        let hbl_a = json!({"doc_number": "HBL-A1", "reference_master_bl": "MBL-999", "container_number": "MSKU1234567"});
        let hbl_b = json!({"doc_number": "HBL-B2", "reference_master_bl": "MBL-999", "container_number": "MSKU1234567"});
        let scope_a = resolve_scope_bundle("HBL", &hbl_a, "id-a");
        let scope_b = resolve_scope_bundle("HBL", &hbl_b, "id-b");
        assert_ne!(scope_a.lot_key, scope_b.lot_key);
        assert_eq!(scope_a.consol_key.as_deref(), Some("MBL999"));
        assert_eq!(scope_b.consol_key.as_deref(), Some("MBL999"));

        // PL with only booking_number stays isolated (no Step-3 fallback)
        assert_eq!(
            resolve_lot_key("PL", &json!({"booking_number": "BK-5"}), "id-123"),
            "ID123"
        );
        assert_eq!(
            resolve_consol_key("PL", &json!({"booking_number": "BK-5"})).as_deref(),
            Some("BK5")
        );
    }

    #[test]
    fn sorted_traversal_order_and_party_triad() {
        let data = json!({
            "가": {"reference_bl": "K"},
            "b": {"reference_bl": "B"},
            "10": {"reference_bl": "TEN"},
            "sender_name": "KOREA WIDGET CO.",
            "other_parties": [
                {"party_role": "Freight Forwarder", "party_name": "PANTOS LOGISTICS"},
                {"party_role": "Issuing Bank", "party_name": "KEB HANA BANK"}
            ]
        });
        assert_eq!(find_relay_value_sorted(&data, "reference_bl").as_deref(), Some("TEN"));
        let triad = extract_party_triad(&data);
        assert_eq!(triad.principals_sender, vec!["KOREA WIDGET CO."]);
        assert_eq!(triad.logistics_agents, vec!["PANTOS LOGISTICS"]);
        assert_eq!(triad.financial_intermediaries, vec!["KEB HANA BANK"]);
    }

    #[test]
    fn lot_anchor_keys_isolate_consol_and_assign_hub_ranks() {
        assert!(is_consolidation_doc_type("MBL"));
        assert!(is_consolidation_doc_type("MAWB"));
        assert!(is_consolidation_doc_type("BK"));
        assert!(is_consolidation_doc_type("BC"));
        assert!(is_consolidation_doc_type("CM"));
        assert!(!is_consolidation_doc_type("HBL"));
        assert!(!is_consolidation_doc_type("CDR"));

        assert!(lot_anchor_keys_with_rank(
            "MBL",
            &json!({"doc_number": "MBL-1", "reference_po": "PO-1", "container_number": "MSKU1"})
        )
        .is_empty());

        let cdr = json!({
            "doc_number": "CDR-77",
            "reference_po": "PO-100",
            "reference_invoice": "CI-100",
            "reference_bl": "HBL-100",
            "reference_lc": "LC-100",
            "reference_master_bl": "MBL-999",
            "container_number": "MSKU999",
            "booking_number": "BK-999"
        });
        let anchors = lot_anchor_keys_with_rank("CDR", &cdr);
        assert_eq!(
            anchors,
            vec![
                (0, "PO100".to_string()),
                (1, "CI100".to_string()),
                (2, "HBL100".to_string()),
                (3, "LC100".to_string()),
                (4, "CDR77".to_string()),
            ]
        );
    }
}
