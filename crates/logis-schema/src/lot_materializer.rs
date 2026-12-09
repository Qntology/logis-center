//! Track B Lot Materializer, 10 DocRequirementSlots (`E \ A`), Physical Conservation,
//! Bayesian Incoterms guard, Korean Customs Act guard, and Class A/B/C audit flags.

use chrono::NaiveDate;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::hash::normalize_identifier;
use crate::logic::doc_type_to_code;
use crate::trade_code::{repair_code_strict, TradeCodeScheme};
use crate::trade_scope::{
    detect_party_contamination, detect_switch_bl, extract_party_triad, resolve_scope_bundle,
    PartyTriad,
};
use crate::trade_supersede::{fold_operative_lc, resolve_amendment_chain, SupersedeLink};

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
            Self::CustomsDeclaration => &["ED", "ID", "CCC", "EL", "POA", "BIZ_LIC"],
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
        "ED" | "ID" | "CCC" | "EL" | "POA" | "BIZ_LIC" => Some(DocRequirementSlot::CustomsDeclaration),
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
    pub cross_doc_weight_mismatch: bool,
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
                    let mut token = String::new();
                    let mut started = false;
                    let mut seen_dot = false;
                    for c in s.chars() {
                        if c.is_ascii_digit() {
                            started = true;
                            token.push(c);
                        } else if c == ',' && started {
                            continue;
                        } else if c == '.' && started && !seen_dot {
                            seen_dot = true;
                            token.push(c);
                        } else if started {
                            break;
                        }
                    }
                    if let Ok(f) = token.parse::<f64>() {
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
    let mut doc_gross_weights: Vec<f64> = Vec::new();
    let mut doc_net_weights: Vec<f64> = Vec::new();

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
        let d_net = num_field(d, &["weight_net"]);
        let d_gross = num_field(d, &["weight_gross"]);
        if let Some(n) = d_net {
            doc_net_weights.push(n);
        }
        if let Some(g) = d_gross {
            doc_gross_weights.push(g);
        }
        weight_net = weight_net.or(d_net);
        weight_gross = weight_gross.or(d_gross);
        weight_vgm = weight_vgm.or_else(|| num_field(d, &["weight_vgm", "verified_gross_mass"]));
        tare = tare.or_else(|| num_field(d, &["container_tare_weight"]));
        volume = volume.or_else(|| num_field(d, &["volume"]));
        cw = cw.or_else(|| num_field(d, &["chargeable_weight"]));
        rt = rt.or_else(|| num_field(d, &["revenue_ton"]));

        if !has_item_net {
            for arr_key in ["items", "line_items"] {
                if let Some(items) = d.get(arr_key).and_then(|v| v.as_array()) {
                    for it in items {
                        if let Some(w) = num_field(it, &["item_net_weight", "net_weight"]) {
                            has_item_net = true;
                            item_net_sum += w;
                        }
                    }
                    if has_item_net {
                        break;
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
    let cross_doc_weight_mismatch = {
        let g_diff = doc_gross_weights
            .windows(1)
            .next()
            .and_then(|_| {
                let min = doc_gross_weights.iter().copied().fold(f64::INFINITY, f64::min);
                let max = doc_gross_weights.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                (doc_gross_weights.len() >= 2 && (max - min) > (0.01 * max).max(1.0)).then_some(true)
            })
            .unwrap_or(false);
        let n_diff = doc_net_weights
            .windows(1)
            .next()
            .and_then(|_| {
                let min = doc_net_weights.iter().copied().fold(f64::INFINITY, f64::min);
                let max = doc_net_weights.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                (doc_net_weights.len() >= 2 && (max - min) > (0.01 * max).max(1.0)).then_some(true)
            })
            .unwrap_or(false);
        g_diff || n_diff
    };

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
        cross_doc_weight_mismatch,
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
        for arr_key in ["items", "line_items"] {
            if let Some(items) = d.get(arr_key).and_then(|v| v.as_array()) {
                for it in items {
                    if let Some(hs) = it.get("hs_code").and_then(|v| v.as_str()) {
                        if !hs.trim().is_empty() && !repair_code_strict(hs, TradeCodeScheme::Hsk10).is_valid() {
                            invalid_hsk_codes.push(hs.trim().to_string());
                        }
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

/// Extracts specific required document codes declared inside an L/C Field 46A (`field_46a`,
/// `docs_required`, `required_documents`, `special_instructions`, `text`).
pub fn extract_lc_46a_required_codes(doc: &Value) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let mut push_code = |code: &str| {
        if !out.iter().any(|c| c == code) {
            out.push(code.to_string());
        }
    };

    let mut texts: Vec<String> = Vec::new();
    for key in ["field_46a", "docs_required", "required_documents", "special_instructions", "text"] {
        match doc.get(key) {
            Some(Value::String(s)) => texts.push(s.clone()),
            Some(Value::Array(arr)) => {
                for el in arr {
                    if let Some(s) = el.as_str() {
                        texts.push(s.to_string());
                    }
                }
            }
            _ => {}
        }
    }

    let joined = texts.join(" \n ").to_ascii_lowercase();
    if joined.trim().is_empty() {
        return out;
    }

    const HINTS: &[(&[&str], &str)] = &[
        (&["phytosanitary", "phyto", "식물검역"], "PHYTO"),
        (&["fumigation", "훈증"], "FC"),
        (&["certificate of analysis", "coa", "분석증명"], "COA"),
        (&["beneficiary certificate", "beneficiary's certificate", "ben_cert", "수익자증명"], "BEN_CERT"),
        (&["health certificate", "sanitary certificate", "위생증명"], "HC"),
        (&["inspection certificate", "sgs", "검사증명"], "IC"),
        (&["weight certificate", "중량증명"], "WC"),
        (&["certificate of origin", "원산지증명"], "CO"),
        (&["insurance policy", "insurance certificate", "보험증권"], "INS"),
        (&["commercial invoice", "상업송장"], "CI"),
        (&["packing list", "포장명세서"], "PL"),
        (&["bill of lading", "b/l", "선하증권"], "BL"),
        (&["air waybill", "awb", "항공운송장"], "AWB"),
        (&["dangerous goods", "dgd", "위험물"], "DGD"),
        (&["msds", "material safety"], "MSDS"),
    ];
    for (kws, code) in HINTS {
        if kws.iter().any(|kw| joined.contains(kw)) {
            push_code(code);
        }
    }
    for tok in joined.split(|c: char| !c.is_ascii_alphanumeric() && c != '_') {
        let up = tok.to_ascii_uppercase();
        if matches!(
            up.as_str(),
            "PHYTO" | "FC" | "COA" | "CA" | "BEN_CERT" | "IC" | "WC" | "HC" | "CO" | "INS" | "CI" | "PL" | "BL" | "AWB" | "DGD" | "MSDS"
        ) {
            push_code(&up);
        }
    }
    out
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
    pub dynamic_required_codes: Vec<String>,
    pub dynamic_missing_codes: Vec<String>,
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
    let mut present_codes: Vec<String> = Vec::new();
    let mut dynamic_required_codes: Vec<String> = Vec::new();
    let mut hazmat_detected = false;
    let mut bonded_detected = false;
    let mut needs_insurance = false;
    let mut needs_origin = false;
    let mut has_lc = false;
    let mut is_exw_only = false;
    let mut has_non_exw_incoterm = false;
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
        if !code.is_empty() && !present_codes.contains(&code) {
            present_codes.push(code.clone());
        }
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
            if up == "EXW" {
                is_exw_only = true;
            } else if !up.is_empty() {
                has_non_exw_incoterm = true;
            }
        }
        if matches!(code.as_str(), "LC" | "LLC" | "CP") {
            has_lc = true;
            if code == "LC" {
                for req in extract_lc_46a_required_codes(d) {
                    if !dynamic_required_codes.contains(&req) {
                        dynamic_required_codes.push(req);
                    }
                }
            }
        }
        if d.get("fta_agreement_code").is_some() || code == "ED" {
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

    let has_shipment_stage = active_docs.iter().any(|d| {
        let code = doc_type_to_code(
            d.get("doc_type")
                .or_else(|| d.get("type"))
                .and_then(|v| v.as_str())
                .unwrap_or(""),
        );
        !code.is_empty() && !matches!(code.as_str(), "PO" | "PI" | "SC" | "LC" | "LLC")
    });
    let mut required_slots = vec![
        DocRequirementSlot::CommercialInvoice,
        DocRequirementSlot::PackingList,
        DocRequirementSlot::TransportDoc,
    ];
    if has_shipment_stage && !(is_exw_only && !has_non_exw_incoterm) {
        required_slots.push(DocRequirementSlot::CustomsDeclaration);
    }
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

    for req_code in &dynamic_required_codes {
        if let Some(slot) = slot_of_doc_type(req_code) {
            if !required_slots.contains(&slot) {
                required_slots.push(slot);
            }
        }
    }

    let missing_slots: Vec<DocRequirementSlot> = required_slots
        .iter()
        .copied()
        .filter(|s| !present_slots.contains(s))
        .collect();
    let mut missing_docs: Vec<String> = missing_slots
        .iter()
        .filter_map(|s| s.representative_codes().first().copied())
        .map(str::to_string)
        .collect();

    let mut dynamic_missing_codes: Vec<String> = Vec::new();
    for req_code in &dynamic_required_codes {
        let code_norm = if req_code == "CA" { "COA" } else { req_code.as_str() };
        let present = present_codes.iter().any(|c| {
            c.eq_ignore_ascii_case(req_code)
                || (code_norm == "COA" && matches!(c.as_str(), "CA" | "COA"))
                || (req_code == "BL" && matches!(c.as_str(), "BL" | "HBL" | "MBL" | "SWB"))
                || (req_code == "AWB" && matches!(c.as_str(), "AWB" | "MAWB" | "HAWB"))
                || (req_code == "INS" && matches!(c.as_str(), "INS" | "IP" | "ICF"))
        });
        if !present {
            if !dynamic_missing_codes.contains(req_code) {
                dynamic_missing_codes.push(req_code.clone());
            }
            if !missing_docs.iter().any(|m| m.eq_ignore_ascii_case(req_code)) {
                missing_docs.push(req_code.clone());
            }
        }
    }

    let physical_report = verify_physical_conservation(&active_docs);
    let incoterms_conflict = verify_incoterms_consistency(&active_docs);
    let customs_check = verify_korean_customs(&active_docs);
    let switch_bl_detected = detect_switch_bl(&active_docs).is_some();

    let push_ci = |dst: &mut Vec<String>, val: String| {
        if !dst.iter().any(|existing| existing.eq_ignore_ascii_case(&val)) {
            dst.push(val);
        }
    };
    let mut party_triad = PartyTriad::default();
    for d in &active_docs {
        let t = extract_party_triad(d);
        for x in t.principals_sender {
            push_ci(&mut party_triad.principals_sender, x);
        }
        for x in t.principals_recipient {
            push_ci(&mut party_triad.principals_recipient, x);
        }
        for x in t.logistics_agents {
            push_ci(&mut party_triad.logistics_agents, x);
        }
        for x in t.financial_intermediaries {
            push_ci(&mut party_triad.financial_intermediaries, x);
        }
        for x in t.notify_parties {
            push_ci(&mut party_triad.notify_parties, x);
        }
    }

    let mut audit_flags: Vec<AuditFlag> = Vec::new();
    if !missing_slots.is_empty() || !dynamic_missing_codes.is_empty() {
        audit_flags.push(AuditFlag::MissingRequiredDoc);
    }
    if physical_report.net_exceeds_gross
        || physical_report.item_weight_overflow
        || physical_report.vgm_mismatch
        || physical_report.cross_doc_weight_mismatch
    {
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
    if switch_bl_detected && supersede_chain.is_empty() {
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
        dynamic_required_codes,
        dynamic_missing_codes,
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

/// Deterministic UCP 600 N-Way Discrepancy record with ICC article code.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Ucp600Discrepancy {
    pub article: String,
    pub code: String,
    pub severity: AuditClass,
    pub message: String,
}

fn parse_naive_date_prefix(raw: Option<&str>) -> Option<NaiveDate> {
    let s = raw?.trim();
    if s.len() < 10 {
        return None;
    }
    let normalized: String = s.chars().take(10).map(|c| if c == '/' || c == '.' { '-' } else { c }).collect();
    NaiveDate::parse_from_str(&normalized, "%Y-%m-%d").ok()
}

fn str_field<'a>(doc: &'a Value, keys: &[&str]) -> Option<&'a str> {
    keys.iter()
        .find_map(|k| doc.get(*k).and_then(|v| v.as_str()).map(str::trim).filter(|s| !s.is_empty()))
}

fn is_bulk_unit(unit: &str) -> bool {
    matches!(
        unit.trim().to_ascii_uppercase().as_str(),
        "MT" | "KG" | "KGS" | "TON" | "TONS" | "LBS" | "LB" | "CBM" | "M3" | "LITER" | "LITERS" | "LTR"
    )
}

fn is_counted_unit(unit: &str) -> bool {
    matches!(
        unit.trim().to_ascii_uppercase().as_str(),
        "PCS" | "PC" | "UNIT" | "UNITS" | "CARTON" | "CARTONS" | "CTN" | "CTNS" | "BOX" | "BOXES" | "PALLET" | "PALLETS" | "SET" | "SETS" | "EA"
    )
}

/// Deterministic UCP 600 N-Way Discrepancy Checker across a trade document bundle
/// (Art. 6d, 14c, 14d, 18c, 20a(ii), 28, 30, 31).
pub fn check_ucp600_presentation(docs: &[Value], presentation_date: Option<&str>) -> Vec<Ucp600Discrepancy> {
    let mut active = docs.to_vec();
    let _ = resolve_amendment_chain(&mut active);
    let active: Vec<Value> = active
        .into_iter()
        .filter(|d| d.get("superseded_by").and_then(|v| v.as_str()).is_none())
        .collect();

    let mut discrepancies = Vec::new();

    // Fold LC + MT707 amendments when present
    let base_lc_opt = active.iter().find(|d| {
        let dt = doc_type_to_code(str_field(d, &["doc_type", "type"]).unwrap_or(""));
        dt == "LC" && d.get("amendment_seq").and_then(|v| v.as_u64()).unwrap_or(0) == 0 && !d.get("text").and_then(|v| v.as_str()).unwrap_or("").contains("MT707")
    });
    let lc_amendments: Vec<Value> = active
        .iter()
        .filter(|d| {
            let dt = doc_type_to_code(str_field(d, &["doc_type", "type"]).unwrap_or(""));
            (dt == "LC" && (d.get("amendment_seq").and_then(|v| v.as_u64()).unwrap_or(0) > 0 || d.get("text").and_then(|v| v.as_str()).unwrap_or("").contains("MT707") || d.get("amendment_status").is_some()))
                || dt == "MT707"
        })
        .cloned()
        .collect();
    let operative_lc = base_lc_opt.map(|lc| fold_operative_lc(lc, &lc_amendments));

    let ci_doc = active.iter().find(|d| doc_type_to_code(str_field(d, &["doc_type", "type"]).unwrap_or("")) == "CI");
    let pl_doc = active.iter().find(|d| doc_type_to_code(str_field(d, &["doc_type", "type"]).unwrap_or("")) == "PL");
    let bl_docs: Vec<&Value> = active
        .iter()
        .filter(|d| matches!(doc_type_to_code(str_field(d, &["doc_type", "type"]).unwrap_or("")).as_str(), "BL" | "HBL" | "SWB" | "AWB" | "HAWB" | "MAWB"))
        .collect();
    let bl_doc = bl_docs.first().copied();
    let ins_doc = active.iter().find(|d| matches!(doc_type_to_code(str_field(d, &["doc_type", "type"]).unwrap_or("")).as_str(), "INS" | "IP" | "ICF"));
    let po_doc = active.iter().find(|d| doc_type_to_code(str_field(d, &["doc_type", "type"]).unwrap_or("")) == "PO");

    // On-board date (UCP 600 Art. 20(a)(ii)) vs B/L issue date
    let on_board_str = bl_doc.and_then(|b| {
        str_field(b, &["shipped_on_board_date", "on_board_date", "shipment_date", "etd", "issue_date"])
    });
    let on_board_date = parse_naive_date_prefix(on_board_str);
    let pres_date = parse_naive_date_prefix(presentation_date).or_else(|| {
        active.iter().find_map(|d| parse_naive_date_prefix(str_field(d, &["presentation_date"])))
    });

    if let Some(ref lc_view) = operative_lc {
        // Art. 20(a)(ii): Late Shipment via Shipped on Board date
        if let (Some(ob), Some(lsd)) = (on_board_date, parse_naive_date_prefix(lc_view.effective_latest_shipment_date.as_deref())) {
            if ob > lsd {
                discrepancies.push(Ucp600Discrepancy {
                    article: "UCP 600 Art. 20(a)(ii)".to_string(),
                    code: "UCP600-Art20a-LateShipment".to_string(),
                    severity: AuditClass::ClassC,
                    message: format!("On-board date {ob} exceeds LC latest shipment date {lsd}"),
                });
            }
        }
        // Art. 6(d) & Art. 14(c): Expiry & 21-calendar-day presentation deadline
        let expiry_opt = parse_naive_date_prefix(lc_view.effective_expiry_date.as_deref());
        if let (Some(pd), Some(exp)) = (pres_date, expiry_opt) {
            if pd > exp {
                discrepancies.push(Ucp600Discrepancy {
                    article: "UCP 600 Art. 6(d)".to_string(),
                    code: "UCP600-Art6d-ExpiredLC".to_string(),
                    severity: AuditClass::ClassC,
                    message: format!("Presentation date {pd} exceeds LC expiry date {exp}"),
                });
            }
        }
        if let (Some(pd), Some(ob)) = (pres_date, on_board_date) {
            let plus21 = ob + chrono::Duration::days(21);
            let deadline = expiry_opt.map_or(plus21, |exp| plus21.min(exp));
            if pd > deadline {
                discrepancies.push(Ucp600Discrepancy {
                    article: "UCP 600 Art. 14(c)".to_string(),
                    code: "UCP600-Art14c-LatePresentation".to_string(),
                    severity: AuditClass::ClassC,
                    message: format!("Presentation date {pd} exceeds UCP 600 21-day/expiry deadline {deadline}"),
                });
            }
        }
        // Art. 31: Partial shipment prohibition
        let partial_prohibited = lc_view.folded_doc.get("partial_shipment_allowed").and_then(|v| v.as_bool()) == Some(false)
            || lc_view.folded_doc.get("field_43p").and_then(|v| v.as_str()).map_or(false, |s| s.to_ascii_lowercase().contains("not allowed") || s.to_ascii_lowercase().contains("prohibited"));
        if partial_prohibited && bl_docs.len() > 1 {
            discrepancies.push(Ucp600Discrepancy {
                article: "UCP 600 Art. 31".to_string(),
                code: "UCP600-Art31-PartialShipmentProhibited".to_string(),
                severity: AuditClass::ClassC,
                message: format!("Multiple transport documents ({}) present under partial-shipment-prohibited LC", bl_docs.len()),
            });
        }
        // Art. 18: Overdraw / Currency mismatch
        if let Some(ci) = ci_doc {
            if let (Some(lc_cur), Some(ci_cur)) = (
                lc_view.currency.as_deref(),
                str_field(ci, &["currency"]),
            ) {
                if !lc_cur.eq_ignore_ascii_case(ci_cur) {
                    discrepancies.push(Ucp600Discrepancy {
                        article: "UCP 600 Art. 18(a)(i)".to_string(),
                        code: "UCP600-Art18-CurrencyMismatch".to_string(),
                        severity: AuditClass::ClassC,
                        message: format!("CI currency {ci_cur} conflicts with LC currency {lc_cur}"),
                    });
                }
            }
            if let (Some(lc_amt), Some(ci_amt)) = (
                lc_view.effective_amount,
                num_field(ci, &["amount", "grand_total_amount"]),
            ) {
                let about_tol = lc_view.folded_doc.get("about_tolerance").and_then(|v| v.as_bool()) == Some(true)
                    || lc_view.effective_goods_description.as_deref().map_or(false, |s| {
                        let low = s.to_ascii_lowercase();
                        low.contains("about") || low.contains("approximately")
                    });
                let limit = if about_tol { lc_amt * 1.10 } else { lc_amt };
                if ci_amt > limit + 1e-3 {
                    discrepancies.push(Ucp600Discrepancy {
                        article: "UCP 600 Art. 18(b)".to_string(),
                        code: "UCP600-Art18-Overdraw".to_string(),
                        severity: AuditClass::ClassC,
                        message: format!("CI amount {ci_amt:.2} exceeds LC credit limit {limit:.2}"),
                    });
                }
            }
        }
    } else if let (Some(pd), Some(ob)) = (pres_date, on_board_date) {
        if pd > ob + chrono::Duration::days(21) {
            discrepancies.push(Ucp600Discrepancy {
                article: "UCP 600 Art. 14(c)".to_string(),
                code: "UCP600-Art14c-LatePresentation".to_string(),
                severity: AuditClass::ClassC,
                message: format!("Presentation date {pd} exceeds 21 calendar days from on-board date {ob}"),
            });
        }
    }

    // Art. 30: Quantity tolerances (About ±10% vs Bulk ±5% vs Counted Units strictly 0%)
    let contract_src = operative_lc.as_ref().map(|v| &v.folded_doc).or(po_doc);
    if let (Some(ref_doc), Some(ci)) = (contract_src, ci_doc) {
        if let (Some(ref_qty), Some(ci_qty)) = (
            num_field(ref_doc, &["quantity", "total_quantity"]),
            num_field(ci, &["quantity", "total_quantity"]),
        ) {
            let unit = str_field(ci, &["quantity_unit", "unit"])
                .or_else(|| str_field(ref_doc, &["quantity_unit", "unit"]))
                .unwrap_or("PCS");
            let about_tol = ref_doc.get("about_tolerance").and_then(|v| v.as_bool()) == Some(true)
                || str_field(ref_doc, &["description_of_goods", "description", "field_45a"])
                    .map_or(false, |s| {
                        let low = s.to_ascii_lowercase();
                        low.contains("about") || low.contains("approximately")
                    });
            let counted = ref_doc.get("counted_units").and_then(|v| v.as_bool()).unwrap_or_else(|| {
                !is_bulk_unit(unit) && (is_counted_unit(unit) || !unit.is_empty())
            });
            let rel_diff = (ci_qty - ref_qty).abs() / ref_qty.max(1e-6);
            if about_tol {
                if rel_diff > 0.10 + 1e-6 {
                    discrepancies.push(Ucp600Discrepancy {
                        article: "UCP 600 Art. 30(a)".to_string(),
                        code: "UCP600-Art30a-AboutToleranceExceeded".to_string(),
                        severity: AuditClass::ClassC,
                        message: format!("CI qty {ci_qty} deviates >10% from LC/PO qty {ref_qty}"),
                    });
                }
            } else if !counted && is_bulk_unit(unit) {
                if rel_diff > 0.05 + 1e-6 {
                    discrepancies.push(Ucp600Discrepancy {
                        article: "UCP 600 Art. 30(b)".to_string(),
                        code: "UCP600-Art30b-BulkToleranceExceeded".to_string(),
                        severity: AuditClass::ClassC,
                        message: format!("Bulk CI qty {ci_qty} {unit} deviates >5% from LC/PO qty {ref_qty}"),
                    });
                }
            } else if rel_diff > 1e-6 {
                discrepancies.push(Ucp600Discrepancy {
                    article: "UCP 600 Art. 30".to_string(),
                    code: "UCP600-Art30-CountedUnitsZeroTolerance".to_string(),
                    severity: AuditClass::ClassC,
                    message: format!("Counted-unit CI qty {ci_qty} {unit} != {ref_qty} (0% tolerance applies)"),
                });
            }
        }
    }

    // Art. 14(d): CI vs PL quantity & PL vs B/L gross weight & carton/pallet packing hierarchy
    if let (Some(ci), Some(pl)) = (ci_doc, pl_doc) {
        if let (Some(cq), Some(pq)) = (
            num_field(ci, &["quantity", "total_quantity"]),
            num_field(pl, &["quantity", "total_quantity"]),
        ) {
            if (cq - pq).abs() > 1e-3 {
                discrepancies.push(Ucp600Discrepancy {
                    article: "UCP 600 Art. 14(d)".to_string(),
                    code: "UCP600-Art14d-CiPlQuantityMismatch".to_string(),
                    severity: AuditClass::ClassC,
                    message: format!("CI quantity {cq} conflicts with PL quantity {pq}"),
                });
            }
        }
    }
    if let (Some(pl), Some(bl)) = (pl_doc, bl_doc) {
        if let (Some(pw), Some(bw)) = (num_field(pl, &["weight_gross"]), num_field(bl, &["weight_gross"])) {
            if (pw - bw).abs() > (0.005 * pw.max(bw)).max(1.0) {
                discrepancies.push(Ucp600Discrepancy {
                    article: "UCP 600 Art. 14(d)".to_string(),
                    code: "UCP600-Art14d-PlBlGrossWeightMismatch".to_string(),
                    severity: AuditClass::ClassC,
                    message: format!("PL gross weight {pw}kg conflicts with B/L gross weight {bw}kg"),
                });
            }
        }
    }
    if let Some(pl) = pl_doc {
        if let (Some(total_pcs), Some(cartons), Some(per_ctn)) = (
            num_field(pl, &["quantity", "total_quantity"]),
            num_field(pl, &["package_count", "cartons"]),
            num_field(pl, &["pcs_per_carton"]),
        ) {
            if (total_pcs - cartons * per_ctn).abs() > 1e-3 {
                discrepancies.push(Ucp600Discrepancy {
                    article: "UCP 600 Art. 14(d)".to_string(),
                    code: "UCP600-Art14d-PackingHierarchyMismatch".to_string(),
                    severity: AuditClass::ClassC,
                    message: format!("Packing hierarchy mismatch: {total_pcs} pcs != {cartons} cartons x {per_ctn}"),
                });
            }
        }
    }

    // Art. 28: Insurance date <= On-Board date and CIF/CIP >= 110% of CI value
    if let Some(ins) = ins_doc {
        if let (Some(id), Some(ob)) = (parse_naive_date_prefix(str_field(ins, &["issue_date", "effective_date"])), on_board_date) {
            if id > ob {
                discrepancies.push(Ucp600Discrepancy {
                    article: "UCP 600 Art. 28(e)".to_string(),
                    code: "UCP600-Art28e-LateInsurance".to_string(),
                    severity: AuditClass::ClassC,
                    message: format!("Insurance date {id} is later than shipment on-board date {ob}"),
                });
            }
        }
        if let (Some(ci), Some(ins_amt)) = (ci_doc, num_field(ins, &["insured_amount", "amount"])) {
            if let Some(ci_amt) = num_field(ci, &["amount", "grand_total_amount"]) {
                let inc = str_field(ci, &["incoterms"]).unwrap_or("").to_ascii_uppercase();
                if matches!(inc.as_str(), "CIF" | "CIP" | "") && ins_amt + 1e-3 < ci_amt * 1.10 {
                    discrepancies.push(Ucp600Discrepancy {
                        article: "UCP 600 Art. 28(f)(ii)".to_string(),
                        code: "UCP600-Art28f-UnderInsured".to_string(),
                        severity: AuditClass::ClassC,
                        message: format!("Insured amount {ins_amt:.2} is below 110% of CI amount {:.2}", ci_amt * 1.10),
                    });
                }
            }
        }
    }

    discrepancies
}

/// Extracts multiple normalized identifiers from array or comma/semicolon-separated reference fields.
pub fn extract_multi_refs(doc: &Value, keys: &[&str]) -> Vec<String> {
    let mut out = Vec::new();
    for k in keys {
        match doc.get(*k) {
            Some(Value::Array(arr)) => {
                for el in arr {
                    if let Some(s) = el.as_str() {
                        for part in s.split(|c| matches!(c, ',' | ';')) {
                            let norm = normalize_identifier(part);
                            if !norm.is_empty() && !out.contains(&norm) {
                                out.push(norm);
                            }
                        }
                    }
                }
            }
            Some(Value::String(s)) => {
                for part in s.split(|c| matches!(c, ',' | ';')) {
                    let norm = normalize_identifier(part);
                    if !norm.is_empty() && !out.contains(&norm) {
                        out.push(norm);
                    }
                }
            }
            _ => {}
        }
    }
    out
}

/// Audit result for one Shipment Presentation (`BL`/`HBL`/`CI` execution) linked N:M to Contracts (`PO`/`LC`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ShipmentPresentationAudit {
    pub presentation_key: String,
    pub contract_keys: Vec<String>,
    pub doc_numbers: Vec<String>,
    pub materialization: LotMaterialization,
    pub on_board_date: Option<String>,
    pub presentation_deadline: Option<String>,
    pub ucp600_discrepancies: Vec<Ucp600Discrepancy>,
}

/// Contract-level status across all linked Shipment Presentations (supports N:1 Consolidated Invoices & 1:M Partial Shipments).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ContractLotStatus {
    pub contract_key: String,
    pub presentation_keys: Vec<String>,
    pub satisfied: bool,
    pub missing_across_presentations: Vec<String>,
}

/// Complete N:M Trade Graph (`ContractLot <-> ShipmentPresentation`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NmLotGraph {
    pub contracts: Vec<ContractLotStatus>,
    pub presentations: Vec<ShipmentPresentationAudit>,
}

/// Builds the N:M `ContractLot <-> ShipmentPresentation` graph across trade documents,
/// resolving both Consolidated Invoices (multiple POs -> 1 CI+BL) and Partial Shipments
/// (1 Master LC/PO -> M independent Presentations with UCP 600 Art. 14(c) 21-day deadlines).
pub fn build_nm_trade_graph(docs: &[Value], presentation_date: Option<&str>) -> NmLotGraph {
    let mut contract_docs: std::collections::BTreeMap<String, Vec<Value>> =
        std::collections::BTreeMap::new();
    let mut pres_docs: std::collections::BTreeMap<String, Vec<Value>> =
        std::collections::BTreeMap::new();
    let mut pres_contracts: std::collections::BTreeMap<String, Vec<String>> =
        std::collections::BTreeMap::new();

    // 1) Collect all contract-tier anchors (`PO`, `LC`, `SC`, `PI`) and referenced contract keys.
    for d in docs {
        let dt = doc_type_to_code(str_field(d, &["doc_type", "type"]).unwrap_or(""));
        let mut ckeys = extract_multi_refs(
            d,
            &["reference_pos", "reference_po", "po_numbers", "po_number", "reference_lc", "lc_number", "reference_contract", "contract_number"],
        );
        if matches!(dt.as_str(), "PO" | "LC" | "SC" | "PI" | "LLC") {
            if let Some(self_no) = str_field(d, &["doc_number", "no"]) {
                let norm = normalize_identifier(self_no);
                if !norm.is_empty() && !ckeys.contains(&norm) {
                    ckeys.push(norm);
                }
            }
            for ck in &ckeys {
                contract_docs.entry(ck.clone()).or_default().push(d.clone());
            }
            continue;
        }

        // Presentation-tier document (`CI`, `PL`, `BL`, `HBL`, `CO`, `INS`, `ED`, `ID`, etc.)
        for ck in &ckeys {
            contract_docs.entry(ck.clone()).or_default();
        }
        let pkey = d
            .get("presentation_id")
            .or_else(|| d.get("shipment_seq"))
            .and_then(|v| match v {
                Value::String(s) => Some(normalize_identifier(s)),
                Value::Number(n) => Some(format!("SEQ{}", n)),
                _ => None,
            })
            .filter(|s| !s.is_empty())
            .or_else(|| {
                let bl_ref = extract_multi_refs(d, &["reference_bl", "reference_hbl", "reference_hawb", "reference_swb", "reference_awb"]);
                bl_ref.into_iter().next()
            })
            .or_else(|| {
                let ci_ref = extract_multi_refs(d, &["reference_invoice", "invoice_number"]);
                ci_ref.into_iter().next()
            })
            .or_else(|| {
                if matches!(dt.as_str(), "CI" | "BL" | "HBL" | "AWB" | "HAWB" | "SWB") {
                    str_field(d, &["doc_number", "no"]).map(normalize_identifier)
                } else {
                    str_field(d, &["lot_ref"]).map(normalize_identifier)
                }
            })
            .unwrap_or_else(|| "DEFAULT_PRESENTATION".to_string());

        pres_docs.entry(pkey.clone()).or_default().push(d.clone());
        let pc = pres_contracts.entry(pkey).or_default();
        for ck in ckeys {
            if !pc.contains(&ck) {
                pc.push(ck);
            }
        }
    }

    // If multiple documents share the same invoice/BL cross-reference within separate CI vs BL docs,
    // merge groups sharing a CI or BL doc_number/reference_bl.
    let mut merged_presentations: std::collections::BTreeMap<String, Vec<Value>> =
        std::collections::BTreeMap::new();
    let mut merged_contracts: std::collections::BTreeMap<String, Vec<String>> =
        std::collections::BTreeMap::new();
    let mut key_alias: std::collections::BTreeMap<String, String> = std::collections::BTreeMap::new();

    for (pkey, group) in &pres_docs {
        let mut target_key = pkey.clone();
        for d in group {
            let bl_refs = extract_multi_refs(d, &["reference_bl", "reference_hbl", "reference_invoice"]);
            for r in bl_refs {
                if let Some(existing) = key_alias.get(&r) {
                    target_key = existing.clone();
                    break;
                }
            }
            if let Some(self_no) = str_field(d, &["doc_number", "no"]).map(normalize_identifier) {
                if let Some(existing) = key_alias.get(&self_no) {
                    target_key = existing.clone();
                    break;
                }
            }
        }
        key_alias.entry(pkey.clone()).or_insert_with(|| target_key.clone());
        for d in group {
            if let Some(self_no) = str_field(d, &["doc_number", "no"]).map(normalize_identifier) {
                key_alias.entry(self_no).or_insert_with(|| target_key.clone());
            }
            merged_presentations.entry(target_key.clone()).or_default().push(d.clone());
        }
        if let Some(cks) = pres_contracts.get(pkey) {
            let dst = merged_contracts.entry(target_key.clone()).or_default();
            for ck in cks {
                if !dst.contains(ck) {
                    dst.push(ck.clone());
                }
            }
        }
    }

    let mut presentations = Vec::new();
    for (pkey, pdocs) in &merged_presentations {
        let ckeys = merged_contracts.get(pkey).cloned().unwrap_or_default();
        let mut combined_docs = pdocs.clone();
        for ck in &ckeys {
            if let Some(cdocs) = contract_docs.get(ck) {
                for cd in cdocs {
                    combined_docs.push(cd.clone());
                }
            }
        }
        let doc_numbers: Vec<String> = pdocs
            .iter()
            .filter_map(|d| str_field(d, &["doc_number", "no"]).map(str::to_string))
            .collect();
        let mat = materialize_trade_lot(pkey, &combined_docs);
        let disc = check_ucp600_presentation(&combined_docs, presentation_date);
        let on_board_date = combined_docs.iter().find_map(|d| {
            let dt = doc_type_to_code(str_field(d, &["doc_type", "type"]).unwrap_or(""));
            matches!(dt.as_str(), "BL" | "HBL" | "SWB" | "AWB" | "HAWB" | "MAWB")
                .then(|| str_field(d, &["shipped_on_board_date", "on_board_date", "shipment_date", "etd", "issue_date"]).map(str::to_string))
                .flatten()
        });
        let lc_exp = combined_docs.iter().find_map(|d| {
            let dt = doc_type_to_code(str_field(d, &["doc_type", "type"]).unwrap_or(""));
            (dt == "LC").then(|| str_field(d, &["expiry_date", "field_31d"]).map(str::to_string)).flatten()
        });
        let presentation_deadline = parse_naive_date_prefix(on_board_date.as_deref()).map(|ob| {
            let plus21 = ob + chrono::Duration::days(21);
            let dl = parse_naive_date_prefix(lc_exp.as_deref()).map_or(plus21, |e| plus21.min(e));
            dl.format("%Y-%m-%d").to_string()
        });

        presentations.push(ShipmentPresentationAudit {
            presentation_key: pkey.clone(),
            contract_keys: ckeys,
            doc_numbers,
            materialization: mat,
            on_board_date,
            presentation_deadline,
            ucp600_discrepancies: disc,
        });
    }

    let mut contracts = Vec::new();
    for (ck, _) in contract_docs {
        let linked: Vec<&ShipmentPresentationAudit> = presentations
            .iter()
            .filter(|p| p.contract_keys.contains(&ck))
            .collect();
        let pkeys: Vec<String> = linked.iter().map(|p| p.presentation_key.clone()).collect();
        let mut missing_across: Vec<String> = Vec::new();
        for p in &linked {
            for m in &p.materialization.missing_docs {
                if !missing_across.contains(m) {
                    missing_across.push(m.clone());
                }
            }
        }
        let satisfied = !linked.is_empty() && missing_across.is_empty();
        contracts.push(ContractLotStatus {
            contract_key: ck,
            presentation_keys: pkeys,
            satisfied,
            missing_across_presentations: missing_across,
        });
    }

    NmLotGraph {
        contracts,
        presentations,
    }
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

    #[test]
    fn taxonomy_and_num_field_first_token() {
        assert_eq!(doc_type_to_code("COO"), "CO");
        assert_eq!(slot_of_doc_type("POA"), Some(DocRequirementSlot::CustomsDeclaration));
        assert_eq!(slot_of_doc_type("BIZ_LIC"), Some(DocRequirementSlot::CustomsDeclaration));
        assert!(crate::canonical::is_fallback_auto_id("AUTO-123"));
        assert!(crate::canonical::is_fallback_auto_id("task_abc"));
        assert!(!crate::canonical::is_fallback_auto_id("BL-2026-001"));
        let d = json!({"weight_gross": "10.5 kg (net 9.2 kg)"});
        assert_eq!(num_field(&d, &["weight_gross"]), Some(10.5));
    }
}
