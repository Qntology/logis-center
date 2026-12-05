//! Track B Lot Materializer, 10 DocRequirementSlots (`E \ A`), Physical Conservation,
//! Bayesian Incoterms guard, Korean Customs Act guard, and Class A/B/C audit flags.

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::logic::doc_type_to_code;
use crate::trade_code::{repair_code_strict, TradeCodeScheme};
use crate::trade_scope::{
    detect_party_contamination, detect_switch_bl, extract_party_triad, resolve_scope_bundle,
    PartyTriad,
};
use crate::trade_supersede::{resolve_amendment_chain, SupersedeLink};

/// 10 canonical equivalence classes for required trade documents within a Shipment Lot.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DocRequirementSlot {
    PurchaseOrder,
    CommercialInvoice,
    PackingList,
    TransportDoc,
    CustomsDeclaration,
    OriginCertificate,
    InspectionQuality,
    DangerousGoods,
    InsurancePolicy,
    SettlementDoc,
}

impl DocRequirementSlot {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::PurchaseOrder => "PurchaseOrder",
            Self::CommercialInvoice => "CommercialInvoice",
            Self::PackingList => "PackingList",
            Self::TransportDoc => "TransportDoc",
            Self::CustomsDeclaration => "CustomsDeclaration",
            Self::OriginCertificate => "OriginCertificate",
            Self::InspectionQuality => "InspectionQuality",
            Self::DangerousGoods => "DangerousGoods",
            Self::InsurancePolicy => "InsurancePolicy",
            Self::SettlementDoc => "SettlementDoc",
        }
    }

    pub fn representative_codes(self) -> &'static [&'static str] {
        match self {
            Self::PurchaseOrder => &["PO", "PI", "SC"],
            Self::CommercialInvoice => &["CI", "CINV", "CSI"],
            Self::PackingList => &["PL"],
            Self::TransportDoc => &["BL", "HBL", "MBL", "SWB", "AWB", "MAWB", "HAWB", "FCR"],
            Self::CustomsDeclaration => &["ED", "ID", "CCC", "EL"],
            Self::OriginCertificate => &["CO", "CNM"],
            Self::InspectionQuality => &["IC", "WC", "CA", "COA", "PHYTO", "PC", "HC", "FC", "BEN_CERT", "CDR"],
            Self::DangerousGoods => &["DGD", "MSDS"],
            Self::InsurancePolicy => &["INS", "IP", "ICF"],
            Self::SettlementDoc => &["LC", "LLC", "CP", "BE", "TR", "LG", "SOA", "DN", "CN", "TI", "FI"],
        }
    }
}

/// Maps any of the 58 trade document types to its `DocRequirementSlot` equivalence class.
pub fn slot_of_doc_type(doc_type: &str) -> Option<DocRequirementSlot> {
    match doc_type_to_code(doc_type).as_str() {
        "PO" | "PI" | "SC" => Some(DocRequirementSlot::PurchaseOrder),
        "CI" | "CINV" | "CSI" => Some(DocRequirementSlot::CommercialInvoice),
        "PL" => Some(DocRequirementSlot::PackingList),
        "BL" | "HBL" | "MBL" | "SWB" | "AWB" | "MAWB" | "HAWB" | "FCR" | "DO" | "AN" | "SA" | "BC" | "BK" | "SR" | "CM" | "POD" | "WR" => {
            Some(DocRequirementSlot::TransportDoc)
        }
        "ED" | "ID" | "CCC" | "EL" => Some(DocRequirementSlot::CustomsDeclaration),
        "CO" | "CNM" => Some(DocRequirementSlot::OriginCertificate),
        "IC" | "WC" | "CA" | "COA" | "PHYTO" | "PC" | "HC" | "FC" | "BEN_CERT" | "CDR" => {
            Some(DocRequirementSlot::InspectionQuality)
        }
        "DGD" | "MSDS" => Some(DocRequirementSlot::DangerousGoods),
        "INS" | "IP" | "ICF" => Some(DocRequirementSlot::InsurancePolicy),
        "LC" | "LLC" | "CP" | "BE" | "TR" | "LG" | "SOA" | "DN" | "CN" | "TI" | "FI" => {
            Some(DocRequirementSlot::SettlementDoc)
        }
        _ => None,
    }
}

/// 8 domain audit flags emitted during Lot materialization & compliance auditing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum AuditFlag {
    MissingRequiredDoc,
    WeightVolumeImbalance,
    VgmGrossConflation,
    AmountCurrencyMismatch,
    IncotermsTransportConflict,
    DateChronologyInversion,
    PartyRoleContamination,
    AmendmentOrSwitchUnresolved,
}

/// Audit triage class: A (clean/auto-clear), B (review recommended), C (hold / block).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AuditClass {
    ClassA,
    ClassB,
    ClassC,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PhysicalConservationReport {
    pub weight_net: Option<f64>,
    pub weight_gross: Option<f64>,
    pub weight_vgm: Option<f64>,
    pub container_tare_weight: Option<f64>,
    pub volume_cbm: Option<f64>,
    pub chargeable_weight: Option<f64>,
    pub revenue_ton: Option<f64>,
    pub net_exceeds_gross: bool,
    pub vgm_equals_gross_without_tare: bool,
    pub vgm_mismatch: bool,
    pub item_weight_overflow: bool,
}

fn num_field(doc: &Value, keys: &[&str]) -> Option<f64> {
    for k in keys {
        if let Some(v) = doc.get(*k) {
            match v {
                Value::Number(n) => {
                    if let Some(f) = n.as_f64().filter(|x| x.is_finite() && *x > 0.0) {
                        return Some(f);
                    }
                }
                Value::String(s) => {
                    let cleaned: String = s.chars().filter(|c| c.is_ascii_digit() || *c == '.').collect();
                    if let Ok(f) = cleaned.parse::<f64>() {
                        if f.is_finite() && f > 0.0 {
                            return Some(f);
                        }
                    }
                }
                _ => {}
            }
        }
    }
    None
}

/// Checks Shadow-Top3 physical mass & volume conservation across active lot documents.
pub fn verify_physical_conservation(docs: &[Value]) -> PhysicalConservationReport {
    let mut weight_net = None;
    let mut weight_gross = None;
    let mut weight_vgm = None;
    let mut tare = None;
    let mut volume = None;
    let mut cw = None;
    let mut rt = None;
    let mut is_air = false;
    let mut item_net_sum = 0.0f64;
    let mut has_item_net = false;

    for d in docs {
        let code = doc_type_to_code(
            d.get("doc_type")
                .or_else(|| d.get("type"))
                .and_then(|v| v.as_str())
                .unwrap_or(""),
        );
        if matches!(code.as_str(), "AWB" | "MAWB" | "HAWB") {
            is_air = true;
        }
        weight_net = weight_net.or_else(|| num_field(d, &["weight_net"]));
        weight_gross = weight_gross.or_else(|| num_field(d, &["weight_gross"]));
        weight_vgm = weight_vgm.or_else(|| num_field(d, &["weight_vgm", "verified_gross_mass"]));
        tare = tare.or_else(|| num_field(d, &["container_tare_weight"]));
        volume = volume.or_else(|| num_field(d, &["volume"]));
        cw = cw.or_else(|| num_field(d, &["chargeable_weight"]));
        rt = rt.or_else(|| num_field(d, &["revenue_ton"]));

        if !has_item_net {
            if let Some(items) = d.get("items").and_then(|v| v.as_array()) {
                for it in items {
                    if let Some(w) = num_field(it, &["item_net_weight"]) {
                        has_item_net = true;
                        item_net_sum += w;
                    }
                }
            }
        }
    }

    if cw.is_none() && is_air {
        if let Some(g) = weight_gross {
            let vol_kg = volume.map(|cbm| cbm * 166.6667).unwrap_or(0.0);
            cw = Some(g.max(vol_kg));
        }
    }
    if rt.is_none() && !is_air {
        if let (Some(g), Some(cbm)) = (weight_gross, volume) {
            rt = Some((g / 1000.0).max(cbm));
        }
    }

    let net_exceeds_gross = matches!((weight_net, weight_gross), (Some(n), Some(g)) if n > g + 1e-3);
    let vgm_equals_gross_without_tare =
        matches!((weight_vgm, weight_gross, tare), (Some(v), Some(g), Some(t)) if t > 100.0 && (v - g).abs() < 1e-3);
    let vgm_mismatch = match (weight_vgm, weight_gross, tare) {
        (Some(v), Some(g), Some(t)) => (v - (g + t)).abs() > (0.02 * v).max(50.0),
        (Some(v), Some(g), None) => v + 1e-3 < g,
        _ => false,
    };
    let item_weight_overflow = matches!(weight_net, Some(n) if has_item_net && item_net_sum > n + (0.01 * n).max(1.0));

    PhysicalConservationReport {
        weight_net,
        weight_gross,
        weight_vgm,
        container_tare_weight: tare,
        volume_cbm: volume,
        chargeable_weight: cw,
        revenue_ton: rt,
        net_exceeds_gross,
        vgm_equals_gross_without_tare,
        vgm_mismatch,
        item_weight_overflow,
    }
}

/// Checks Incoterms 2020 consistency against transport mode & insurance/freight terms.
pub fn verify_incoterms_consistency(docs: &[Value]) -> Option<String> {
    let mut incoterm = None::<String>;
    let mut is_air = false;
    let mut has_insurance = false;
    let mut freight_term = None::<String>;

    for d in docs {
        let code = doc_type_to_code(
            d.get("doc_type")
                .or_else(|| d.get("type"))
                .and_then(|v| v.as_str())
                .unwrap_or(""),
        );
        if matches!(code.as_str(), "AWB" | "MAWB" | "HAWB") {
            is_air = true;
        }
        if matches!(code.as_str(), "INS" | "IP") {
            has_insurance = true;
        }
        if let Some(inc) = d.get("incoterms").and_then(|v| v.as_str()) {
            let up = inc.trim().to_ascii_uppercase();
            if !up.is_empty() {
                incoterm = Some(up);
            }
        }
        if let Some(ft) = d.get("freight_payment_term").and_then(|v| v.as_str()) {
            if !ft.trim().is_empty() {
                freight_term = Some(ft.trim().to_ascii_lowercase());
            }
        }
    }

    let inc = incoterm?;
    if is_air && matches!(inc.as_str(), "FOB" | "FAS" | "CFR" | "CIF") {
        return Some(format!(
            "Sea-only Incoterms '{inc}' combined with Air Waybill (expected FCA/CPT/CIP/DAP/DDP)"
        ));
    }
    if matches!(inc.as_str(), "CIF" | "CIP") && matches!(freight_term.as_deref(), Some(s) if s.contains("collect")) {
        return Some(format!(
            "Incoterms '{inc}' requires seller-paid freight, conflicting with Freight Collect"
        ));
    }
    if matches!(inc.as_str(), "CIF" | "CIP") && !has_insurance && docs.len() >= 3 {
        // Soft check: handled via InsurancePolicy required slot as well
    }
    None
}

/// Korean Customs Act guard verifying HSK-10 validity and declaration vs CI CIF consistency.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KoreanCustomsCheck {
    pub has_declaration: bool,
    pub invalid_hsk_codes: Vec<String>,
    pub value_variance_flag: bool,
}

pub fn verify_korean_customs(docs: &[Value]) -> KoreanCustomsCheck {
    let mut has_declaration = false;
    let mut invalid_hsk_codes = Vec::new();
    let mut ci_amt = None::<f64>;
    let mut decl_val = None::<f64>;

    for d in docs {
        let code = doc_type_to_code(
            d.get("doc_type")
                .or_else(|| d.get("type"))
                .and_then(|v| v.as_str())
                .unwrap_or(""),
        );
        if matches!(code.as_str(), "ED" | "ID" | "CCC") {
            has_declaration = true;
            decl_val = decl_val.or_else(|| num_field(d, &["dutiable_value", "amount"]));
        }
        if code == "CI" {
            ci_amt = ci_amt.or_else(|| num_field(d, &["amount", "grand_total_amount"]));
        }
        if let Some(hs) = d.get("hs_code").and_then(|v| v.as_str()) {
            if !hs.trim().is_empty() && !repair_code_strict(hs, TradeCodeScheme::Hsk10).is_valid() {
                invalid_hsk_codes.push(hs.trim().to_string());
            }
        }
        if let Some(items) = d.get("items").and_then(|v| v.as_array()) {
            for it in items {
                if let Some(hs) = it.get("hs_code").and_then(|v| v.as_str()) {
                    if !hs.trim().is_empty() && !repair_code_strict(hs, TradeCodeScheme::Hsk10).is_valid() {
                        invalid_hsk_codes.push(hs.trim().to_string());
                    }
                }
            }
        }
    }

    let value_variance_flag = match (ci_amt, decl_val) {
        (Some(c), Some(dv)) if c > 0.0 => ((c - dv).abs() / c) > 0.25,
        _ => false,
    };

    KoreanCustomsCheck {
        has_declaration,
        invalid_hsk_codes,
        value_variance_flag,
    }
}

/// Complete Track B Lot Materialization snapshot `E(L) \ A(L)` and Audit verdict.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LotMaterialization {
    pub lot_ref: String,
    pub contract_ref: Option<String>,
    pub consol_ref: Option<String>,
    pub active_doc_count: usize,
    pub superseded_doc_count: usize,
    pub present_slots: Vec<DocRequirementSlot>,
    pub required_slots: Vec<DocRequirementSlot>,
    pub missing_slots: Vec<DocRequirementSlot>,
    pub missing_docs: Vec<String>,
    pub audit_flags: Vec<AuditFlag>,
    pub audit_class: AuditClass,
    pub physical_report: PhysicalConservationReport,
    pub customs_check: KoreanCustomsCheck,
    pub party_triad: PartyTriad,
    pub incoterms_conflict: Option<String>,
    pub supersede_chain: Vec<SupersedeLink>,
    pub switch_bl_detected: bool,
    pub requires_bonded_interlock: bool,
    pub requires_hazmat_interlock: bool,
}

/// Materializes a shipment lot's active state, required equivalence classes `E(L)`, observed `A(L)`,
/// missing docs `E \ A`, 8 audit flags, Class A/B/C triage, and interlock requirements.
pub fn materialize_trade_lot(lot_ref: &str, raw_docs: &[Value]) -> LotMaterialization {
    let mut docs = raw_docs.to_vec();
    let supersede_chain = resolve_amendment_chain(&mut docs);

    let mut active_docs: Vec<Value> = Vec::new();
    let mut superseded_doc_count = 0usize;
    let mut contract_ref = None;
    let mut consol_ref = None;

    for d in docs {
        let dt = d
            .get("doc_type")
            .or_else(|| d.get("type"))
            .and_then(|v| v.as_str())
            .unwrap_or("");
        let scope = resolve_scope_bundle(dt, &d, "");
        if contract_ref.is_none() {
            contract_ref = scope.contract_key;
        }
        if consol_ref.is_none() {
            consol_ref = scope.consol_key;
        }
        if d.get("superseded_by").and_then(|v| v.as_str()).is_some() {
            superseded_doc_count += 1;
        } else {
            active_docs.push(d);
        }
    }

    let mut present_slots: Vec<DocRequirementSlot> = Vec::new();
    let mut hazmat_detected = false;
    let mut bonded_detected = false;
    let mut needs_insurance = false;
    let mut needs_origin = false;
    let mut has_lc = false;
    let mut currencies: Vec<String> = Vec::new();
    let mut party_contaminated = false;
    let mut chronology_inverted = false;

    for d in &active_docs {
        let dt = d
            .get("doc_type")
            .or_else(|| d.get("type"))
            .and_then(|v| v.as_str())
            .unwrap_or("");
        let code = doc_type_to_code(dt);
        if let Some(slot) = slot_of_doc_type(&code) {
            if !present_slots.contains(&slot) {
                present_slots.push(slot);
            }
        }
        if matches!(code.as_str(), "DGD" | "MSDS")
            || d.get("un_number").is_some()
            || d.get("hazard_class").is_some()
        {
            hazmat_detected = true;
        }
        if d.get("special_instructions")
            .and_then(|v| v.as_str())
            .map_or(false, |s| {
                let low = s.to_ascii_lowercase();
                low.contains("bonded") || low.contains("보세") || low.contains("fta")
            })
            || code == "WR"
        {
            bonded_detected = true;
        }
        if let Some(inc) = d.get("incoterms").and_then(|v| v.as_str()) {
            let up = inc.trim().to_ascii_uppercase();
            if matches!(up.as_str(), "CIF" | "CIP") {
                needs_insurance = true;
            }
        }
        if code == "LC" {
            has_lc = true;
        }
        if d.get("fta_agreement_code").is_some() || code == "ED" || code == "ID" {
            needs_origin = true;
        }
        if let Some(cur) = d.get("currency").and_then(|v| v.as_str()) {
            let c = cur.trim().to_ascii_uppercase();
            if !c.is_empty() && !currencies.contains(&c) {
                currencies.push(c);
            }
        }
        if detect_party_contamination(d) {
            party_contaminated = true;
        }
        if let (Some(etd), Some(eta)) = (
            d.get("etd").and_then(|v| v.as_str()),
            d.get("eta").and_then(|v| v.as_str()),
        ) {
            if etd.len() >= 10 && eta.len() >= 10 && eta < etd {
                chronology_inverted = true;
            }
        }
    }

    let mut required_slots = vec![
        DocRequirementSlot::CommercialInvoice,
        DocRequirementSlot::PackingList,
        DocRequirementSlot::TransportDoc,
        DocRequirementSlot::CustomsDeclaration,
    ];
    if needs_insurance {
        required_slots.push(DocRequirementSlot::InsurancePolicy);
    }
    if needs_origin {
        required_slots.push(DocRequirementSlot::OriginCertificate);
    }
    if hazmat_detected {
        required_slots.push(DocRequirementSlot::DangerousGoods);
    }
    if has_lc {
        required_slots.push(DocRequirementSlot::SettlementDoc);
    }

    let missing_slots: Vec<DocRequirementSlot> = required_slots
        .iter()
        .copied()
        .filter(|s| !present_slots.contains(s))
        .collect();
    let missing_docs: Vec<String> = missing_slots
        .iter()
        .filter_map(|s| s.representative_codes().first().copied())
        .map(str::to_string)
        .collect();

    let physical_report = verify_physical_conservation(&active_docs);
    let incoterms_conflict = verify_incoterms_consistency(&active_docs);
    let customs_check = verify_korean_customs(&active_docs);
    let switch_bl_detected = detect_switch_bl(&active_docs).is_some();

    let mut party_triad = PartyTriad::default();
    for d in &active_docs {
        let t = extract_party_triad(d);
        for x in t.principals_sender {
            if !party_triad.principals_sender.contains(&x) {
                party_triad.principals_sender.push(x);
            }
        }
        for x in t.principals_recipient {
            if !party_triad.principals_recipient.contains(&x) {
                party_triad.principals_recipient.push(x);
            }
        }
        for x in t.logistics_agents {
            if !party_triad.logistics_agents.contains(&x) {
                party_triad.logistics_agents.push(x);
            }
        }
        for x in t.financial_intermediaries {
            if !party_triad.financial_intermediaries.contains(&x) {
                party_triad.financial_intermediaries.push(x);
            }
        }
        for x in t.notify_parties {
            if !party_triad.notify_parties.contains(&x) {
                party_triad.notify_parties.push(x);
            }
        }
    }

    let mut audit_flags: Vec<AuditFlag> = Vec::new();
    if !missing_slots.is_empty() {
        audit_flags.push(AuditFlag::MissingRequiredDoc);
    }
    if physical_report.net_exceeds_gross || physical_report.item_weight_overflow || physical_report.vgm_mismatch {
        audit_flags.push(AuditFlag::WeightVolumeImbalance);
    }
    if physical_report.vgm_equals_gross_without_tare {
        audit_flags.push(AuditFlag::VgmGrossConflation);
    }
    if currencies.len() > 1 || customs_check.value_variance_flag {
        audit_flags.push(AuditFlag::AmountCurrencyMismatch);
    }
    if incoterms_conflict.is_some() {
        audit_flags.push(AuditFlag::IncotermsTransportConflict);
    }
    if chronology_inverted {
        audit_flags.push(AuditFlag::DateChronologyInversion);
    }
    if party_contaminated {
        audit_flags.push(AuditFlag::PartyRoleContamination);
    }
    if switch_bl_detected && !supersede_chain.is_empty() {
        audit_flags.push(AuditFlag::AmendmentOrSwitchUnresolved);
    }

    let audit_class = if audit_flags.iter().any(|f| {
        matches!(
            f,
            AuditFlag::WeightVolumeImbalance
                | AuditFlag::VgmGrossConflation
                | AuditFlag::AmountCurrencyMismatch
                | AuditFlag::DateChronologyInversion
                | AuditFlag::PartyRoleContamination
        )
    }) || (!customs_check.invalid_hsk_codes.is_empty())
    {
        AuditClass::ClassC
    } else if !audit_flags.is_empty() {
        AuditClass::ClassB
    } else {
        AuditClass::ClassA
    };

    let requires_bonded_interlock = bonded_detected && customs_check.has_declaration;
    LotMaterialization {
        lot_ref: lot_ref.to_string(),
        contract_ref,
        consol_ref,
        active_doc_count: active_docs.len(),
        superseded_doc_count,
        present_slots,
        required_slots,
        missing_slots,
        missing_docs,
        audit_flags,
        audit_class,
        physical_report,
        customs_check,
        party_triad,
        incoterms_conflict,
        supersede_chain,
        switch_bl_detected,
        requires_bonded_interlock,
        requires_hazmat_interlock: hazmat_detected,
    }
}

/// Alias matching spec naming for v2 Trade Lot Audit.
pub fn audit_trade_lot_v2(lot_ref: &str, docs: &[Value]) -> LotMaterialization {
    materialize_trade_lot(lot_ref, docs)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn materialize_detects_missing_docs_and_vgm_conflation() {
        let docs = vec![
            json!({"doc_type": "CI", "doc_number": "CI-1", "incoterms": "CIF", "weight_gross": 12000, "weight_net": 11500, "currency": "USD"}),
            json!({"doc_type": "PL", "doc_number": "PL-1", "weight_gross": 12000, "weight_net": 11500}),
            json!({"doc_type": "WC", "doc_number": "WC-1", "weight_vgm": 12000, "container_tare_weight": 2200}),
        ];
        let mat = materialize_trade_lot("CI1", &docs);
        assert!(mat.missing_slots.contains(&DocRequirementSlot::TransportDoc));
        assert!(mat.missing_slots.contains(&DocRequirementSlot::InsurancePolicy));
        assert!(mat.missing_docs.iter().any(|s| s == "BL"));
        assert!(mat.missing_docs.iter().any(|s| s == "INS"));
        assert!(mat.audit_flags.contains(&AuditFlag::VgmGrossConflation));
        assert!(mat.audit_flags.contains(&AuditFlag::MissingRequiredDoc));
        assert_eq!(mat.audit_class, AuditClass::ClassC);
    }

    #[test]
    fn clean_complete_lot_achieves_class_a() {
        let docs = vec![
            json!({"doc_type": "CI", "doc_number": "CI-2", "incoterms": "FOB", "weight_gross": 10000, "weight_net": 9500, "currency": "USD", "amount": 50000}),
            json!({"doc_type": "PL", "doc_number": "PL-2", "weight_gross": 10000, "weight_net": 9500}),
            json!({"doc_type": "BL", "doc_number": "BL-2", "etd": "2026-10-01", "eta": "2026-10-15"}),
            json!({"doc_type": "ED", "doc_number": "ED-2", "hs_code": "8543709090", "dutiable_value": 50000}),
            json!({"doc_type": "CO", "doc_number": "CO-2"}),
        ];
        let mat = audit_trade_lot_v2("CI2", &docs);
        assert!(mat.missing_slots.is_empty(), "{:?}", mat.missing_slots);
        assert!(mat.audit_flags.is_empty(), "{:?}", mat.audit_flags);
        assert_eq!(mat.audit_class, AuditClass::ClassA);
    }
}
