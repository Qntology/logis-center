//! Zero-I/O, `wasm32-unknown-unknown`-clean Logistics, Commerce Line-Item, DCSA v2.2 & FMC Part 541 domain contracts:
//! - Commerce `order_line` child decomposition, kit-split, partial-void detection, & `0503` safe-number entity resolution
//! - Trade `trade_line_item` decomposition & nested row-scoped multi-attribute predicate matching (zero cross-row contamination)
//! - Multi-container (`containers[]`) extraction & Consol (MBL) -> Shipment (HBL) ETA/vessel propagation
//! - Cross-mode `HandlingUnitGraph` bridging `shipping` (MBL/HBL/Container/cargMtNo/WR/SSCC) <-> `commerce` (SKU/Order/Tracking)
//! - DCSA Track & Trace v2.2 immutable event ledger (`PLN`/`EST`/`ACT` x `POL`/`RTP`/`POD`)
//! - Runtime Dwell (Demurrage & Detention Pre-Breach) & 2026 Current FMC 46 CFR Part 541 / § 545.5 invoice auditor

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use chrono::NaiveDate;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::hash::normalize_identifier;
use crate::logic::parse_status;
use crate::trade_code::{parse_gs1_128_label, parse_kr_carg_mt_no, repair_code_strict, TradeCodeScheme};

fn text_str(v: Option<&Value>) -> String {
    match v {
        Some(Value::String(s)) => s.trim().to_string(),
        Some(Value::Number(n)) => n.to_string(),
        _ => String::new(),
    }
}

fn num_val(v: Option<&Value>) -> f64 {
    match v {
        Some(Value::Number(n)) => n.as_f64().unwrap_or(0.0),
        Some(Value::String(s)) => {
            let cleaned: String = s.chars().filter(|c| c.is_ascii_digit() || *c == '.').collect();
            cleaned.parse::<f64>().unwrap_or(0.0)
        }
        _ => 0.0,
    }
}

fn u64_val(v: Option<&Value>) -> u64 {
    match v {
        Some(Value::Number(n)) => n.as_u64().unwrap_or_else(|| n.as_f64().unwrap_or(0.0).max(0.0) as u64),
        Some(Value::String(s)) => s.trim().parse::<u64>().unwrap_or(0),
        _ => 0,
    }
}

fn parse_date_prefix(raw: Option<&str>) -> Option<NaiveDate> {
    let s = raw?.trim();
    if s.len() < 10 {
        return None;
    }
    let norm: String = s
        .chars()
        .take(10)
        .map(|c| if c == '/' || c == '.' { '-' } else { c })
        .collect();
    NaiveDate::parse_from_str(&norm, "%Y-%m-%d").ok()
}

// ============================================================================
// 1. Commerce Order Line Decomposition, Partial Void & 0503 Safe-Number Resolution
// ============================================================================

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OrderLineRecord {
    pub line_id: String,
    pub parent_order_id: String,
    pub product_order_id: String,
    pub master_sku: String,
    pub variant_id: String,
    pub gtin: String,
    pub title: String,
    pub qty_ordered: u64,
    pub qty_allocated: u64,
    pub qty_shipped: u64,
    pub qty_cancelled: u64,
    pub qty_returned: u64,
    pub qty_refunded: u64,
    pub unit_price: f64,
    pub payment_status: String,
    pub fulfillment_status: String,
    pub claim_status: String,
    pub tracking_no: String,
    pub batch_no: String,
}

fn line_from_value(parent_order_id: &str, idx: usize, item: &Value, is_kit_child: bool) -> OrderLineRecord {
    let po_id = text_str(
        item.get("product_order_id")
            .or_else(|| item.get("line_id"))
            .or_else(|| item.get("id")),
    );
    let line_id = if po_id.is_empty() {
        format!("{parent_order_id}:L{idx}{}", if is_kit_child { "_K" } else { "" })
    } else {
        po_id.clone()
    };
    let qty_ordered = u64_val(item.get("qty_ordered").or_else(|| item.get("quantity")).or_else(|| item.get("qty"))).max(1);
    let qty_allocated = u64_val(item.get("qty_allocated"));
    let qty_shipped = u64_val(item.get("qty_shipped").or_else(|| item.get("shipped_qty")));
    let qty_cancelled = u64_val(item.get("qty_cancelled").or_else(|| item.get("cancelled_qty")));
    let qty_returned = u64_val(item.get("qty_returned").or_else(|| item.get("returned_qty")));
    let qty_refunded = u64_val(item.get("qty_refunded").or_else(|| item.get("refunded_qty")));
    let line_status = text_str(item.get("line_status").or_else(|| item.get("claim_status")).or_else(|| item.get("status")));
    let pay_status = text_str(item.get("payment_status"));
    let ful_status = text_str(item.get("fulfillment_status"));
    let claim_status = if !line_status.is_empty() {
        line_status
    } else if qty_returned > 0 {
        "returned".to_string()
    } else if qty_cancelled > 0 {
        "cancelled".to_string()
    } else {
        "none".to_string()
    };
    OrderLineRecord {
        line_id,
        parent_order_id: parent_order_id.to_string(),
        product_order_id: po_id,
        master_sku: text_str(item.get("master_sku").or_else(|| item.get("sku"))),
        variant_id: text_str(item.get("variant_id").or_else(|| item.get("option"))),
        gtin: text_str(item.get("gtin").or_else(|| item.get("barcode"))),
        title: text_str(item.get("item_title").or_else(|| item.get("title")).or_else(|| item.get("name"))),
        qty_ordered,
        qty_allocated,
        qty_shipped,
        qty_cancelled,
        qty_returned,
        qty_refunded,
        unit_price: num_val(item.get("unit_price").or_else(|| item.get("sale_price")).or_else(|| item.get("price"))),
        payment_status: pay_status,
        fulfillment_status: ful_status,
        claim_status,
        tracking_no: text_str(item.get("tracking_no").or_else(|| item.get("tracking_number"))),
        batch_no: text_str(item.get("batch_no").or_else(|| item.get("lot_batch")).or_else(|| item.get("lot_no"))),
    }
}

/// Decomposes an order JSON document (`order_lines` / `line_items` / `items` / `goods`, including
/// kit/bundle `kit_components`) into independent `OrderLineRecord`s preserving per-line claim/fulfillment counts.
pub fn decompose_order_lines(order_doc: &Value) -> Vec<OrderLineRecord> {
    let parent_order_id = {
        let s = text_str(order_doc.get("no").or_else(|| order_doc.get("order_no")).or_else(|| order_doc.get("id")));
        if s.is_empty() { "ORD".to_string() } else { s }
    };
    let mut lines = Vec::new();
    let mut seq = 0usize;
    for arr_key in ["order_lines", "line_items", "items", "goods"] {
        if let Some(arr) = order_doc.get(arr_key).and_then(|v| v.as_array()) {
            for entry in arr {
                if let Some(kit) = entry.get("kit_components").and_then(|v| v.as_array()) {
                    if !kit.is_empty() {
                        for comp in kit {
                            lines.push(line_from_value(&parent_order_id, seq, comp, true));
                            seq += 1;
                        }
                        continue;
                    }
                }
                lines.push(line_from_value(&parent_order_id, seq, entry, false));
                seq += 1;
            }
            if !lines.is_empty() {
                break;
            }
        }
    }
    lines
}

/// Returns `true` ONLY when an order is **fully** cancelled/returned/refunded across all its line items.
/// Partial cancellations or partial returns (where at least one line keeps net active ordered/shipped quantity)
/// return `false` so remaining valid items are NOT unfairly demoted as voided.
pub fn is_fully_voided_order(order_doc: &Value) -> bool {
    let lines = decompose_order_lines(order_doc);
    if !lines.is_empty() {
        let mut has_active_line = false;
        for ln in &lines {
            let voided_qty = ln.qty_cancelled + ln.qty_returned.max(ln.qty_refunded);
            let low = ln.claim_status.to_ascii_lowercase();
            let line_explicit_void = matches!(
                low.as_str(),
                "cancel" | "cancelled" | "refund" | "refunded" | "return" | "returned" | "배송전취소" | "반품완료" | "환불완료"
            );
            let net_shipped = ln.qty_shipped.saturating_sub(ln.qty_returned);
            let qty_voided = ln.qty_ordered > 0 && voided_qty >= ln.qty_ordered && net_shipped == 0;
            if !qty_voided && !line_explicit_void {
                has_active_line = true;
                break;
            }
        }
        return !has_active_line;
    }

    if let Some(s) = order_doc.get("status").and_then(|v| v.as_str()) {
        let low = s.trim().to_ascii_lowercase();
        if matches!(
            low.as_str(),
            "cancel" | "cancelled" | "canceled" | "refund" | "refunded" | "return" | "returned"
                | "배송전취소" | "반품완료" | "환불완료" | "취소완료"
        ) {
            return true;
        }
    }
    let code = match order_doc.get("status") {
        Some(Value::Number(n)) => n.as_i64().unwrap_or(0),
        Some(Value::String(s)) => parse_status(s.trim()) as i64,
        _ => 0,
    };
    code != 0
        && ["cancel", "refund", "return"]
            .iter()
            .any(|s| parse_status(s) as i64 == code)
}

/// Detects Korean disposable virtual safe-numbers (`0502`–`0508`, 11-12 digits)
/// printed on parcel/return waybills so they are NEVER mis-indexed as courier tracking numbers.
pub fn is_korean_safe_number(raw: &str) -> bool {
    let digits: String = raw.chars().filter(|c| c.is_ascii_digit()).collect();
    if !(11..=12).contains(&digits.len()) {
        return false;
    }
    digits.starts_with("0502")
        || digits.starts_with("0503")
        || digits.starts_with("0504")
        || digits.starts_with("0505")
        || digits.starts_with("0506")
        || digits.starts_with("0507")
        || digits.starts_with("0508")
}

fn normalize_road_address(raw: &str) -> String {
    raw.chars()
        .filter(|c| c.is_alphanumeric())
        .collect::<String>()
        .to_lowercase()
}

fn recipient_prefix(raw: &str) -> String {
    raw.trim()
        .chars()
        .take_while(|c| c.is_alphanumeric())
        .take(2)
        .collect::<String>()
        .to_lowercase()
}

/// Resolves a return/pickup tracking document (even when carrying an expired/virtual `0503` safe phone number)
/// back to its parent order ID via explicit tracking/order number OR normalized road address + recipient prefix + 30-day window.
pub fn resolve_return_tracking_to_order(tracking_doc: &Value, orders: &[(String, Value)]) -> Option<String> {
    let trk_no = normalize_identifier(&text_str(
        tracking_doc
            .get("tracking_number")
            .or_else(|| tracking_doc.get("no")),
    ));
    let ord_ref = normalize_identifier(&text_str(
        tracking_doc.get("order_no").or_else(|| tracking_doc.get("reference_order")),
    ));
    for (oid, odoc) in orders {
        let o_no = normalize_identifier(&text_str(odoc.get("no").or_else(|| odoc.get("order_no"))));
        let o_trk = normalize_identifier(&text_str(odoc.get("tracking_number")));
        if (!ord_ref.is_empty() && !o_no.is_empty() && ord_ref == o_no)
            || (!trk_no.is_empty() && !o_trk.is_empty() && trk_no == o_trk)
        {
            return Some(oid.clone());
        }
        for ln in decompose_order_lines(odoc) {
            let l_trk = normalize_identifier(&ln.tracking_no);
            if !trk_no.is_empty() && !l_trk.is_empty() && l_trk == trk_no {
                return Some(oid.clone());
            }
        }
    }

    // Fallback entity resolution for disposable 0503 safe numbers: road address + recipient prefix + <=30 days
    let t_addr = normalize_road_address(&text_str(
        tracking_doc
            .get("address")
            .or_else(|| tracking_doc.get("recipient_address"))
            .or_else(|| tracking_doc.get("sender_address")),
    ));
    let t_recip = recipient_prefix(&text_str(
        tracking_doc
            .get("recipient_name")
            .or_else(|| tracking_doc.get("sender_name")),
    ));
    if t_addr.chars().count() < 6 {
        return None;
    }
    let t_date = parse_date_prefix(
        tracking_doc
            .get("pickup_date")
            .or_else(|| tracking_doc.get("issue_date"))
            .or_else(|| tracking_doc.get("created_at_str"))
            .and_then(|v| v.as_str()),
    );

    for (oid, odoc) in orders {
        let o_addr = normalize_road_address(&text_str(
            odoc.get("address").or_else(|| odoc.get("shipping_address")).or_else(|| odoc.get("recipient_address")),
        ));
        if o_addr.is_empty() || (!o_addr.contains(&t_addr) && !t_addr.contains(&o_addr)) {
            continue;
        }
        let o_recip = recipient_prefix(&text_str(
            odoc.get("recipient_name")
                .or_else(|| odoc.get("buyer_name"))
                .or_else(|| odoc.get("customer_name")),
        ));
        if !t_recip.is_empty()
            && !o_recip.is_empty()
            && !(o_recip.starts_with(&t_recip) || t_recip.starts_with(&o_recip))
        {
            continue;
        }
        let ts_date = |doc: &Value, keys: &[&str]| -> Option<chrono::NaiveDate> {
            for k in keys {
                if let Some(d) = parse_date_prefix(doc.get(*k).and_then(|v| v.as_str())) {
                    return Some(d);
                }
                if let Some(ms) = doc.get(*k).and_then(|v| v.as_i64()).filter(|m| *m > 100_000_000_000) {
                    if let Some(dt) = chrono::DateTime::from_timestamp_millis(ms) {
                        return Some(dt.date_naive());
                    }
                }
            }
            None
        };
        let eff_t_date = t_date.or_else(|| ts_date(tracking_doc, &["created_at", "updated_at"]));
        let eff_o_date = ts_date(odoc, &["order_date", "created_at_str", "created_at", "updated_at"]);
        match (eff_t_date, eff_o_date) {
            (Some(td), Some(od)) => {
                if (td - od).num_days().abs() > 30 {
                    continue;
                }
            }
            _ => continue,
        }
        return Some(oid.clone());
    }
    None
}

// ============================================================================
// 2. Trade Line-Item Child Decomposition & Nested Row-Scope Filter
// ============================================================================

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TradeLineRecord {
    pub line_id: String,
    pub parent_doc_id: String,
    pub doc_type: String,
    pub doc_number: String,
    pub line_no: usize,
    pub sku: String,
    pub hs_code: String,
    pub origin_country: String,
    pub description: String,
    pub qty: f64,
    pub unit: String,
    pub unit_price: f64,
    pub line_amount: f64,
    pub net_weight: f64,
    pub gross_weight: f64,
    pub carton_count: u64,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct LineItemPredicate {
    pub origin_country: Option<String>,
    pub hs_prefix: Option<String>,
    pub max_unit_price: Option<f64>,
    pub min_unit_price: Option<f64>,
    pub keyword: Option<String>,
    pub sku: Option<String>,
}

/// Decomposes multi-item trade documents (`trade_lines` / `line_items` / `items`) into per-row child records.
pub fn decompose_trade_lines(doc_id: &str, doc: &Value) -> Vec<TradeLineRecord> {
    let doc_type = text_str(doc.get("doc_type").or_else(|| doc.get("type")));
    let doc_number = text_str(doc.get("doc_number").or_else(|| doc.get("no")));
    let mut out = Vec::new();
    for key in ["trade_lines", "line_items", "items"] {
        if let Some(arr) = doc.get(key).and_then(|v| v.as_array()) {
            for (idx, it) in arr.iter().enumerate() {
                let line_no = u64_val(it.get("line_no")).max((idx + 1) as u64) as usize;
                out.push(TradeLineRecord {
                    line_id: format!("{doc_id}:T{line_no}"),
                    parent_doc_id: doc_id.to_string(),
                    doc_type: doc_type.clone(),
                    doc_number: doc_number.clone(),
                    line_no,
                    sku: text_str(it.get("sku").or_else(|| it.get("item_code")).or_else(|| it.get("master_sku"))),
                    hs_code: text_str(it.get("hs_code").or_else(|| it.get("hsk_code"))),
                    origin_country: text_str(it.get("origin_country").or_else(|| it.get("country_of_origin")).or_else(|| it.get("origin"))),
                    description: text_str(it.get("description").or_else(|| it.get("description_of_goods")).or_else(|| it.get("item_name"))),
                    qty: num_val(it.get("qty").or_else(|| it.get("quantity"))),
                    unit: text_str(it.get("unit")),
                    unit_price: num_val(it.get("unit_price").or_else(|| it.get("price"))),
                    line_amount: num_val(it.get("line_amount").or_else(|| it.get("amount"))),
                    net_weight: num_val(it.get("item_net_weight").or_else(|| it.get("net_weight"))),
                    gross_weight: num_val(it.get("gross_weight")),
                    carton_count: u64_val(it.get("carton_count").or_else(|| it.get("cartons"))),
                });
            }
            if !out.is_empty() {
                break;
            }
        }
    }
    out
}

fn norm_country_code(raw: &str) -> String {
    let low = raw.trim().to_lowercase();
    match low.as_str() {
        "vn" | "vietnam" | "viet nam" | "베트남" | "베트남산" | "ベトナム" | "越南" => "VN".to_string(),
        "cn" | "china" | "prc" | "중국" | "중국산" | "中国" => "CN".to_string(),
        "kr" | "korea" | "south korea" | "한국" | "한국산" | "대한민국" | "韓国" | "韩国" => "KR".to_string(),
        "jp" | "japan" | "일본" | "일본산" | "日本" => "JP".to_string(),
        "us" | "usa" | "united states" | "미국" | "미국산" | "米国" | "美国" => "US".to_string(),
        "de" | "germany" | "독일" | "독일산" | "ドイツ" | "德国" => "DE".to_string(),
        "th" | "thailand" | "태국" | "태국산" => "TH".to_string(),
        "id" | "indonesia" | "인도네시아" | "인도네시아산" => "ID".to_string(),
        _ => raw.trim().to_ascii_uppercase(),
    }
}

/// Evaluates `pred` strictly within each individual `TradeLineRecord` (`inner_hits` semantics)
/// so attributes from row A and row B never cross-contaminate.
pub fn matches_trade_line_predicates(doc: &Value, pred: &LineItemPredicate) -> Vec<TradeLineRecord> {
    let lines = decompose_trade_lines("doc", doc);
    lines
        .into_iter()
        .filter(|ln| {
            if let Some(ref want_origin) = pred.origin_country {
                let wo = norm_country_code(want_origin);
                let lo = norm_country_code(&ln.origin_country);
                if lo.is_empty() || lo != wo {
                    return false;
                }
            }
            if let Some(ref want_hs) = pred.hs_prefix {
                let wh: String = want_hs.chars().filter(|c| c.is_ascii_digit()).collect();
                let lh: String = ln.hs_code.chars().filter(|c| c.is_ascii_digit()).collect();
                if wh.is_empty() || !lh.starts_with(&wh) {
                    return false;
                }
            }
            if let Some(max_p) = pred.max_unit_price {
                if ln.unit_price <= 0.0 || ln.unit_price > max_p + 1e-6 {
                    return false;
                }
            }
            if let Some(min_p) = pred.min_unit_price {
                if ln.unit_price + 1e-6 < min_p {
                    return false;
                }
            }
            if let Some(ref want_sku) = pred.sku {
                if !ln.sku.eq_ignore_ascii_case(want_sku) {
                    return false;
                }
            }
            if let Some(ref kw) = pred.keyword {
                let kl = kw.to_lowercase();
                if !ln.description.to_lowercase().contains(&kl) && !ln.sku.to_lowercase().contains(&kl) {
                    return false;
                }
            }
            true
        })
        .collect()
}

// ============================================================================
// 3. Multi-Container Extraction & Consol MBL -> HBL Propagation
// ============================================================================

/// Extracts and validates ALL ISO 6346 container numbers from array/scalar fields and free text.
pub fn extract_containers(doc: &Value) -> Vec<String> {
    let mut out = Vec::new();
    let mut try_push = |raw: &str| {
        if let Some(clean) = repair_code_strict(raw, TradeCodeScheme::Iso6346Container).accepted_value() {
            if !out.iter().any(|x| x == clean) {
                out.push(clean.to_string());
            }
        }
    };

    for arr_key in ["containers", "container_numbers"] {
        if let Some(arr) = doc.get(arr_key).and_then(|v| v.as_array()) {
            for el in arr {
                match el {
                    Value::String(s) => try_push(s),
                    Value::Object(map) => {
                        for k in ["container_number", "container_no", "no", "id"] {
                            if let Some(s) = map.get(k).and_then(|v| v.as_str()) {
                                try_push(s);
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    for k in ["container_number", "container_no"] {
        if let Some(s) = doc.get(k).and_then(|v| v.as_str()) {
            for part in s.split(|c| matches!(c, ',' | ';' | '\n')) {
                try_push(part);
            }
        }
    }
    if let Some(text) = doc.get("text").and_then(|v| v.as_str()) {
        let chars: Vec<char> = text.chars().collect();
        for i in 0..chars.len() {
            if chars[i].is_ascii_alphabetic() {
                let end = (i + 15).min(chars.len());
                let window: String = chars[i..end].iter().collect();
                let compact: String = window
                    .chars()
                    .take_while(|c| c.is_ascii_alphanumeric() || *c == '-' || *c == ' ')
                    .collect();
                let alnum: String = compact.chars().filter(|c| c.is_ascii_alphanumeric()).collect();
                if alnum.len() == 11 {
                    try_push(&alnum);
                }
            }
        }
    }
    out
}

/// Propagates vessel, voyage, ETA/ATA updates from a Consol (`MBL`/`MAWB`) onto linked child `HBL`/`HAWB` docs.
pub fn propagate_consol_eta_to_hbls(mbl: &Value, hbls: &mut [Value]) -> usize {
    let mbl_no = normalize_identifier(&text_str(mbl.get("doc_number").or_else(|| mbl.get("no"))));
    if mbl_no.is_empty() {
        return 0;
    }
    let mbl_vessel = text_str(mbl.get("vessel"));
    let mbl_voyage = text_str(mbl.get("voyage_number"));
    let mbl_eta = text_str(mbl.get("eta"));
    let mbl_ata = text_str(mbl.get("ata"));

    let mut updated = 0usize;
    for hbl in hbls.iter_mut() {
        let cref = normalize_identifier(&text_str(
            hbl.get("consol_ref")
                .or_else(|| hbl.get("reference_master_bl"))
                .or_else(|| hbl.get("reference_master_awb")),
        ));
        if cref != mbl_no {
            continue;
        }
        let Some(obj) = hbl.as_object_mut() else { continue };
        let mut changed = false;
        if !mbl_eta.is_empty() {
            obj.insert("eta".to_string(), serde_json::json!(mbl_eta));
            changed = true;
        }
        if !mbl_ata.is_empty() {
            obj.insert("ata".to_string(), serde_json::json!(mbl_ata));
            changed = true;
        }
        if !mbl_vessel.is_empty() {
            obj.insert("vessel".to_string(), serde_json::json!(mbl_vessel));
            changed = true;
        }
        if !mbl_voyage.is_empty() {
            obj.insert("voyage_number".to_string(), serde_json::json!(mbl_voyage));
            changed = true;
        }
        if changed {
            obj.insert("propagated_from_consol".to_string(), serde_json::json!(mbl_no));
            updated += 1;
        }
    }
    updated
}

// ============================================================================
// 4. Cross-Mode Supply Chain HandlingUnitGraph (`shipping` <-> `commerce`)
// ============================================================================

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HandlingUnitGraph {
    doc_keys: BTreeMap<String, Vec<String>>,
    key_docs: BTreeMap<String, Vec<String>>,
}

fn push_hu_key(keys: &mut Vec<String>, prefix: &str, raw: &str) {
    let norm = normalize_identifier(raw);
    if norm.is_empty() {
        return;
    }
    let k = format!("{prefix}:{norm}");
    if !keys.contains(&k) {
        keys.push(k);
    }
}

fn extract_handling_unit_keys(doc: &Value) -> Vec<String> {
    let mut keys = Vec::new();
    let dt = text_str(doc.get("doc_type").or_else(|| doc.get("type"))).to_ascii_uppercase();
    let doc_no = text_str(doc.get("doc_number").or_else(|| doc.get("no")));
    if !doc_no.is_empty() {
        match dt.as_str() {
            "MBL" | "MAWB" => push_hu_key(&mut keys, "mbl", &doc_no),
            "HBL" | "BL" | "HAWB" | "AWB" | "SWB" => push_hu_key(&mut keys, "bl", &doc_no),
            "ORDER" | "SALES" => push_hu_key(&mut keys, "order", &doc_no),
            "TRACKING" | "PARCEL" => push_hu_key(&mut keys, "tracking", &doc_no),
            "GOODS" => push_hu_key(&mut keys, "sku", &doc_no),
            _ => push_hu_key(&mut keys, "doc", &doc_no),
        }
    }

    for k in ["reference_master_bl", "reference_master_awb", "consol_ref"] {
        let v = text_str(doc.get(k));
        if !v.is_empty() {
            push_hu_key(&mut keys, "mbl", &v);
        }
    }
    for k in ["reference_bl", "reference_hbl", "reference_hawb", "reference_awb", "bl_number", "lot_ref"] {
        let v = text_str(doc.get(k));
        if !v.is_empty() {
            push_hu_key(&mut keys, "bl", &v);
        }
    }
    for c in extract_containers(doc) {
        push_hu_key(&mut keys, "cntr", &c);
    }
    for k in ["carg_mt_no", "cargo_mgmt_no"] {
        let v = text_str(doc.get(k));
        if let Some(parts) = parse_kr_carg_mt_no(&v) {
            push_hu_key(&mut keys, "cargmt_master", &parts.master_key);
            push_hu_key(&mut keys, "cargmt_house", &parts.house_key);
        } else if !v.is_empty() {
            push_hu_key(&mut keys, "cargmt_house", &v);
        }
    }
    for k in ["customs_decl_no", "declaration_no"] {
        let v = text_str(doc.get(k));
        if !v.is_empty() {
            push_hu_key(&mut keys, "decl", &v);
        }
    }
    for k in ["sscc", "sscc18", "gs1_128", "barcode_label"] {
        let v = text_str(doc.get(k));
        if !v.is_empty() {
            let parsed = parse_gs1_128_label(&v);
            if let Some(sscc) = parsed.sscc18 {
                push_hu_key(&mut keys, "sscc", &sscc);
            } else if let Some(valid) = repair_code_strict(&v, TradeCodeScheme::Gs1Sscc18).accepted_value() {
                push_hu_key(&mut keys, "sscc", valid);
            }
            if let Some(gtin) = parsed.gtin14 {
                push_hu_key(&mut keys, "gtin", &gtin);
            }
            if let Some(lot) = parsed.lot_batch {
                push_hu_key(&mut keys, "batch", &lot);
            }
        }
    }
    for k in ["batch_no", "lot_batch", "lot_no", "import_lot"] {
        let v = text_str(doc.get(k));
        if !v.is_empty() {
            push_hu_key(&mut keys, "batch", &v);
        }
    }
    for k in ["master_sku", "sku", "gtin", "barcode"] {
        let v = text_str(doc.get(k));
        if !v.is_empty() {
            let prefix = if k == "gtin" || k == "barcode" { "gtin" } else { "sku" };
            push_hu_key(&mut keys, prefix, &v);
        }
    }
    for k in ["order_no", "reference_order"] {
        let v = text_str(doc.get(k));
        if !v.is_empty() {
            push_hu_key(&mut keys, "order", &v);
        }
    }
    let tn = text_str(doc.get("tracking_number").or_else(|| doc.get("tracking_no")));
    if !tn.is_empty() && !is_korean_safe_number(&tn) {
        push_hu_key(&mut keys, "tracking", &tn);
    }

    // Nested line items (`order_lines`, `line_items`, `items`, `handling_units`)
    for arr_key in ["order_lines", "line_items", "items", "handling_units"] {
        if let Some(arr) = doc.get(arr_key).and_then(|v| v.as_array()) {
            for el in arr {
                for k in ["master_sku", "sku"] {
                    let v = text_str(el.get(k));
                    if !v.is_empty() {
                        push_hu_key(&mut keys, "sku", &v);
                    }
                }
                for k in ["gtin", "barcode"] {
                    let v = text_str(el.get(k));
                    if !v.is_empty() {
                        push_hu_key(&mut keys, "gtin", &v);
                    }
                }
                for k in ["batch_no", "lot_batch", "lot_no"] {
                    let v = text_str(el.get(k));
                    if !v.is_empty() {
                        push_hu_key(&mut keys, "batch", &v);
                    }
                }
                for k in ["sscc", "sscc18"] {
                    let v = text_str(el.get(k));
                    if !v.is_empty() {
                        push_hu_key(&mut keys, "sscc", &v);
                    }
                }
                let l_tn = text_str(el.get("tracking_no").or_else(|| el.get("tracking_number")));
                if !l_tn.is_empty() && !is_korean_safe_number(&l_tn) {
                    push_hu_key(&mut keys, "tracking", &l_tn);
                }
            }
        }
    }
    keys
}

impl HandlingUnitGraph {
    pub fn build(docs: &[(String, Value)]) -> Self {
        let mut doc_keys: BTreeMap<String, Vec<String>> = BTreeMap::new();
        let mut key_docs: BTreeMap<String, Vec<String>> = BTreeMap::new();
        for (id, doc) in docs {
            let keys = extract_handling_unit_keys(doc);
            for k in &keys {
                let list = key_docs.entry(k.clone()).or_default();
                if !list.contains(id) {
                    list.push(id.clone());
                }
            }
            doc_keys.insert(id.clone(), keys);
        }
        Self { doc_keys, key_docs }
    }

    pub fn keys_for(&self, doc_id: &str) -> &[String] {
        self.doc_keys.get(doc_id).map(|v| v.as_slice()).unwrap_or(&[])
    }

    /// Runs shortest-path BFS across shared HandlingUnit keys (`MBL/HBL <-> cntr <-> cargMtNo <-> SSCC/batch <-> SKU/Order <-> Tracking`),
    /// returning `(doc_id, hops, shared_keys_path)`.
    pub fn traverse(&self, seed_doc_ids: &[String], max_hops: usize) -> Vec<(String, usize, Vec<String>)> {
        let mut visited: BTreeSet<String> = BTreeSet::new();
        let mut queue: VecDeque<(String, usize, Vec<String>)> = VecDeque::new();
        let mut results: Vec<(String, usize, Vec<String>)> = Vec::new();

        for sid in seed_doc_ids {
            if visited.insert(sid.clone()) {
                queue.push_back((sid.clone(), 0, Vec::new()));
                results.push((sid.clone(), 0, Vec::new()));
            }
        }

        while let Some((cur_id, depth, path)) = queue.pop_front() {
            if depth >= max_hops {
                continue;
            }
            if let Some(keys) = self.doc_keys.get(&cur_id) {
                for key in keys {
                    if let Some(neighbors) = self.key_docs.get(key) {
                        for nid in neighbors {
                            if visited.insert(nid.clone()) {
                                let mut next_path = path.clone();
                                next_path.push(key.clone());
                                results.push((nid.clone(), depth + 1, next_path.clone()));
                                queue.push_back((nid.clone(), depth + 1, next_path));
                            }
                        }
                    }
                }
            }
        }
        results
    }
}

// ============================================================================
// 5. DCSA Track & Trace v2.2 Immutable Events & Runtime Dwell / FMC 541 Audit
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "UPPERCASE")]
pub enum EventDomain {
    Shipment,
    Transport,
    Equipment,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "UPPERCASE")]
pub enum EventClassifier {
    Pln,
    Est,
    Act,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "UPPERCASE")]
pub enum LocationRole {
    Pol,
    Rtp,
    Pod,
    Inland,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LogisticsEvent {
    pub equipment_no: Option<String>,
    pub bl_no: Option<String>,
    pub carg_mt_no: Option<String>,
    pub domain: EventDomain,
    pub event_code: String,
    pub classifier: EventClassifier,
    pub location_role: LocationRole,
    pub un_locode: Option<String>,
    pub event_date: String,
}

/// Queries DCSA immutable event history strictly by equipment, event_code, classifier, and location role
/// (e.g., ensuring transshipment `RTP` arrival `ARRI ACT` is never confused with final `POD` discharge).
pub fn latest_event_by<'a>(
    events: &'a [LogisticsEvent],
    equipment_no: &str,
    event_code: &str,
    classifier: EventClassifier,
    role_filter: Option<LocationRole>,
) -> Option<&'a LogisticsEvent> {
    let norm_eq = normalize_identifier(equipment_no);
    events
        .iter()
        .filter(|e| {
            e.equipment_no
                .as_deref()
                .map_or(false, |eq| normalize_identifier(eq) == norm_eq)
                && e.event_code.eq_ignore_ascii_case(event_code)
                && e.classifier == classifier
                && role_filter.map_or(true, |r| e.location_role == r)
        })
        .max_by(|a, b| a.event_date.cmp(&b.event_date))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum DwellSeverity {
    Breached { overdue_days: i64 },
    PreBreachCritical { days_left: i64 },
    PreBreachWarning { days_left: i64 },
    Safe { days_left: i64 },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DwellRiskResult {
    pub doc_id: String,
    pub equipment_no: String,
    pub kind: &'static str,
    pub lfd: String,
    pub severity: DwellSeverity,
    pub reason: String,
}

fn parse_events_from_doc(doc: &Value) -> Vec<LogisticsEvent> {
    let mut out = Vec::new();
    let Some(arr) = doc.get("logistics_events").or_else(|| doc.get("milestones")).and_then(|v| v.as_array()) else {
        return out;
    };
    for ev in arr {
        let code = text_str(ev.get("event_code").or_else(|| ev.get("code"))).to_ascii_uppercase();
        let date = text_str(ev.get("event_date").or_else(|| ev.get("event_time")).or_else(|| ev.get("date")));
        if code.is_empty() || date.is_empty() {
            continue;
        }
        let domain = match text_str(ev.get("event_domain").or_else(|| ev.get("domain"))).to_ascii_uppercase().as_str() {
            "SHIPMENT" => EventDomain::Shipment,
            "TRANSPORT" => EventDomain::Transport,
            _ => EventDomain::Equipment,
        };
        let classifier = match text_str(ev.get("classifier")).to_ascii_uppercase().as_str() {
            "PLN" => EventClassifier::Pln,
            "EST" => EventClassifier::Est,
            _ => EventClassifier::Act,
        };
        let location_role = match text_str(ev.get("location_role").or_else(|| ev.get("role"))).to_ascii_uppercase().as_str() {
            "POL" => LocationRole::Pol,
            "RTP" => LocationRole::Rtp,
            "POD" => LocationRole::Pod,
            _ => LocationRole::Inland,
        };
        out.push(LogisticsEvent {
            equipment_no: ev.get("equipment_no").and_then(|v| v.as_str()).map(str::to_string),
            bl_no: ev.get("bl_no").and_then(|v| v.as_str()).map(str::to_string),
            carg_mt_no: ev.get("carg_mt_no").and_then(|v| v.as_str()).map(str::to_string),
            domain,
            event_code: code,
            classifier,
            location_role,
            un_locode: ev.get("un_locode").and_then(|v| v.as_str()).map(str::to_string),
            event_date: date,
        });
    }
    out
}

fn classify_lfd_severity(lfd: NaiveDate, now_date: NaiveDate, pre_breach_days: i64) -> DwellSeverity {
    let diff = (lfd - now_date).num_days();
    if diff < 0 {
        DwellSeverity::Breached { overdue_days: -diff }
    } else if diff <= pre_breach_days {
        DwellSeverity::PreBreachCritical { days_left: diff }
    } else if diff <= pre_breach_days + 2 {
        DwellSeverity::PreBreachWarning { days_left: diff }
    } else {
        DwellSeverity::Safe { days_left: diff }
    }
}

/// Evaluates Terminal Dwell (Demurrage) and Street Dwell (Detention) at runtime against `now_date`
/// using DCSA events (`DISC ACT`, `GTOT ACT`) and raw arrival/free-time fields, even when the word
/// `"demurrage"` or `"detention"` does not appear anywhere in the document text.
pub fn eval_dwell_risk(
    docs: &[(String, Value)],
    external_events: &[LogisticsEvent],
    now_date: NaiveDate,
    pre_breach_days: i64,
) -> Vec<DwellRiskResult> {
    let mut all_events: Vec<LogisticsEvent> = external_events.to_vec();
    for (_, d) in docs {
        all_events.extend(parse_events_from_doc(d));
    }

    let mut out = Vec::new();
    for (doc_id, d) in docs {
        let eq = extract_containers(d)
            .into_iter()
            .next()
            .unwrap_or_else(|| normalize_identifier(&text_str(d.get("container_number").or_else(|| d.get("doc_number")))));

        // 1) Terminal Dwell (Demurrage): Available (or DISC ACT) + free_time_days, while Gate-Out is absent
        let gate_out_date = parse_date_prefix(
            d.get("gate_out_date")
                .or_else(|| d.get("full_gate_out_date"))
                .and_then(|v| v.as_str()),
        )
        .or_else(|| {
            if eq.is_empty() {
                None
            } else {
                latest_event_by(&all_events, &eq, "GTOT", EventClassifier::Act, None)
                    .and_then(|e| parse_date_prefix(Some(&e.event_date)))
            }
        });

        let available_date = parse_date_prefix(
            d.get("available_date")
                .or_else(|| d.get("disc_act_date"))
                .or_else(|| d.get("ata"))
                .and_then(|v| v.as_str()),
        )
        .or_else(|| {
            if eq.is_empty() {
                None
            } else {
                latest_event_by(&all_events, &eq, "DISC", EventClassifier::Act, Some(LocationRole::Pod))
                    .or_else(|| latest_event_by(&all_events, &eq, "DISC", EventClassifier::Act, None))
                    .and_then(|e| parse_date_prefix(Some(&e.event_date)))
            }
        });

        let dem_free_days = u64_val(d.get("free_time_days").or_else(|| d.get("demurrage_free_days"))) as i64;
        if let (Some(avail), true) = (available_date, gate_out_date.is_none() && dem_free_days > 0) {
            // Inclusive free period: e.g., Available 11/28 + 7 days -> LFD 12/04 (`avail + free_days - 1`)
            let lfd = avail + chrono::Duration::days(dem_free_days - 1);
            let sev = classify_lfd_severity(lfd, now_date, pre_breach_days);
            let reason = match sev {
                DwellSeverity::Breached { overdue_days } => format!(
                    "Terminal Demurrage breached by {overdue_days}d (Available {avail}, Free {dem_free_days}d, LFD {lfd}, Gate-Out missing)"
                ),
                DwellSeverity::PreBreachCritical { days_left } | DwellSeverity::PreBreachWarning { days_left } => format!(
                    "Terminal Free Time expiring in {days_left}d (Available {avail}, Free {dem_free_days}d, LFD {lfd})"
                ),
                DwellSeverity::Safe { days_left } => format!("Terminal Free Time safe ({days_left}d left, LFD {lfd})"),
            };
            out.push(DwellRiskResult {
                doc_id: doc_id.clone(),
                equipment_no: eq.clone(),
                kind: "demurrage",
                lfd: lfd.format("%Y-%m-%d").to_string(),
                severity: sev,
                reason,
            });
        }

        // 2) Street Dwell (Detention): Gate-Out + detention_free_days, while Empty Return is absent
        let empty_return = parse_date_prefix(
            d.get("empty_return_date")
                .or_else(|| d.get("empty_return"))
                .and_then(|v| v.as_str()),
        );
        let det_free_days = u64_val(
            d.get("detention_free_days")
                .or_else(|| if gate_out_date.is_some() { d.get("free_time_days") } else { None }),
        ) as i64;
        if let (Some(gtot), true) = (gate_out_date, empty_return.is_none() && det_free_days > 0) {
            let lfd = gtot + chrono::Duration::days(det_free_days - 1);
            let sev = classify_lfd_severity(lfd, now_date, pre_breach_days);
            let reason = match sev {
                DwellSeverity::Breached { overdue_days } => format!(
                    "Street Detention breached by {overdue_days}d (Gate-Out {gtot}, Free {det_free_days}d, LFD {lfd}, Empty Return missing)"
                ),
                DwellSeverity::PreBreachCritical { days_left } | DwellSeverity::PreBreachWarning { days_left } => format!(
                    "Detention Free Time expiring in {days_left}d (Gate-Out {gtot}, Free {det_free_days}d, LFD {lfd})"
                ),
                DwellSeverity::Safe { days_left } => format!("Detention Free Time safe ({days_left}d left, LFD {lfd})"),
            };
            out.push(DwellRiskResult {
                doc_id: doc_id.clone(),
                equipment_no: eq,
                kind: "detention",
                lfd: lfd.format("%Y-%m-%d").to_string(),
                severity: sev,
                reason,
            });
        }
    }

    // Sort highest urgency first (Breached -> PreBreachCritical -> PreBreachWarning -> Safe)
    out.sort_by_key(|r| match r.severity {
        DwellSeverity::Breached { overdue_days } => (0i64, -overdue_days),
        DwellSeverity::PreBreachCritical { days_left } => (1, days_left),
        DwellSeverity::PreBreachWarning { days_left } => (2, days_left),
        DwellSeverity::Safe { days_left } => (3, days_left),
    });
    out
}

/// Audit verdict under 2026 current U.S. FMC 46 CFR Part 541 (§ 541.5–§ 541.8, § 545.5;
/// note § 541.4 was removed/[Reserved] per Dec 29, 2025 90 FR 60579).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Fmc541AuditResult {
    pub doc_id: String,
    pub payment_obligation_eliminated: bool,
    pub violations: Vec<String>,
}

/// Deterministic auditor for US port Demurrage/Detention invoices under current 46 CFR Part 541 & § 545.5.
pub fn eval_fmc541_invoice(doc_id: &str, doc: &Value) -> Fmc541AuditResult {
    let mut violations = Vec::new();
    let mut eliminated = false;

    // 46 CFR § 541.7: 30-calendar-day billing deadline
    let issue_date = parse_date_prefix(doc.get("invoice_issue_date").or_else(|| doc.get("issue_date")).and_then(|v| v.as_str()));
    let is_nvocc = doc.get("is_nvocc").and_then(|v| v.as_bool()).unwrap_or(false)
        || doc.get("billing_role").and_then(|v| v.as_str()).map_or(false, |s| s.eq_ignore_ascii_case("nvocc"));
    if is_nvocc {
        let orig_recv = parse_date_prefix(doc.get("original_invoice_received_date").and_then(|v| v.as_str()));
        if let (Some(iss), Some(recv)) = (issue_date, orig_recv) {
            if (iss - recv).num_days() > 30 {
                eliminated = true;
                violations.push(format!(
                    "FMC-541.7-NvoccLateInvoice30d: NVOCC billed {} days after receiving original invoice (>30d -> $0 obligation)",
                    (iss - recv).num_days()
                ));
            }
        }
    } else if let (Some(iss), Some(last_chg)) = (
        issue_date,
        parse_date_prefix(doc.get("last_charge_date").and_then(|v| v.as_str())),
    ) {
        if (iss - last_chg).num_days() > 30 {
            eliminated = true;
            violations.push(format!(
                "FMC-541.7-LateInvoice30d: Invoice issued {} days after last charge date (>30d -> $0 obligation under §541.5)",
                (iss - last_chg).num_days()
            ));
        }
    }

    // 46 CFR § 541.6 Mandatory invoice elements & § 541.6(a)(4) billed-party responsibility basis -> § 541.5 elimination
    let mandatory_fields: &[(&[&str], &str)] = &[
        (&["bl_number", "reference_bl", "doc_number"], "§541.6(a)(1) B/L number"),
        (&["container_number", "containers"], "§541.6(b)(1) container number"),
        (&["port_of_discharge", "pod", "pod_locode"], "§541.6(a)(2) port of discharge"),
        (&["billed_party_responsibility_basis", "responsibility_basis"], "§541.6(a)(4) billed-party responsibility basis"),
        (&["available_date"], "§541.6(b)(2) container availability date"),
        (&["free_time_days"], "§541.6(b)(4) free time days"),
        (&["charged_dates", "billing_dates"], "§541.6(b)(6) specific charged dates"),
        (&["tariff_rate", "rate_schedule"], "§541.6(c)(1) applicable tariff/rate"),
        (&["dispute_contact_url", "dispute_contact"], "§541.6(d)(1) fee mitigation/dispute contact"),
    ];
    for (keys, desc) in mandatory_fields {
        let present = keys.iter().any(|k| match doc.get(*k) {
            Some(Value::String(s)) => !s.trim().is_empty(),
            Some(Value::Number(_)) => true,
            Some(Value::Array(a)) => !a.is_empty(),
            _ => false,
        });
        if !present {
            eliminated = true;
            violations.push(format!("FMC-541.5/541.6-MissingElement: {desc}"));
        }
    }
    if doc.get("non_fault_certification").and_then(|v| v.as_bool()) == Some(false)
        || doc.get("non_fault_certification").is_none()
    {
        eliminated = true;
        violations.push("FMC-541.6(d)(3)-MissingNonFaultCertification".to_string());
    }
    if let Some(dw) = doc.get("dispute_window_days").and_then(|v| v.as_i64()) {
        if dw < 30 {
            violations.push(format!("FMC-541.8-DisputeWindowTooShort: {dw}d < 30 calendar days"));
        }
    }

    // 46 CFR § 545.5 Incentive Principle (government exam hold / lack of terminal pickup/return slots)
    if doc.get("customs_exam_hold").and_then(|v| v.as_bool()) == Some(true)
        || doc.get("terminal_appointment_unavailable").and_then(|v| v.as_bool()) == Some(true)
    {
        violations.push("FMC-545.5-IncentivePrincipleDispute: physical pickup/return blocked by govt hold or terminal slot unavailability".to_string());
    }

    Fmc541AuditResult {
        doc_id: doc_id.to_string(),
        payment_obligation_eliminated: eliminated,
        violations,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn order_line_partial_cancel_and_0503_resolution() {
        let ord = json!({
            "no": "ORD-2026-1001",
            "recipient_name": "홍길동",
            "shipping_address": "서울시 강남구 테헤란로 152",
            "order_date": "2026-12-01",
            "order_lines": [
                {"product_order_id": "PO-1", "title": "셔츠", "qty_ordered": 1, "qty_shipped": 1, "tracking_no": "123456789012"},
                {"product_order_id": "PO-2", "title": "바지", "qty_ordered": 2, "qty_cancelled": 1},
                {"product_order_id": "PO-3", "title": "코트세트", "kit_components": [
                    {"product_order_id": "PO-3A", "title": "벨트", "qty_ordered": 1, "qty_returned": 1}
                ]}
            ]
        });
        assert!(!is_fully_voided_order(&ord));
        assert!(is_korean_safe_number("0503-1234-5678"));
        assert!(!is_korean_safe_number("010-1234-5678"));

        let ret_trk = json!({
            "type": "tracking",
            "phone": "0503-9988-7766",
            "address": "서울시 강남구 테헤란로 152 10층",
            "recipient_name": "홍*동",
            "pickup_date": "2026-12-05"
        });
        let matched = resolve_return_tracking_to_order(&ret_trk, &[("ord-id-1".into(), ord)]);
        assert_eq!(matched.as_deref(), Some("ord-id-1"));
    }

    #[test]
    fn nested_trade_line_prevents_cross_row_contamination() {
        let ci = json!({
            "doc_type": "CI",
            "doc_number": "CI-99",
            "line_items": [
                {"sku": "IC-1", "origin_country": "Vietnam", "hs_code": "8542.31-0000", "unit_price": 15.0},
                {"sku": "IC-2", "origin_country": "China", "hs_code": "8471.30-0000", "unit_price": 8.0}
            ]
        });
        let false_combo = LineItemPredicate {
            origin_country: Some("China".into()),
            hs_prefix: Some("8542".into()),
            max_unit_price: Some(15.0),
            ..Default::default()
        };
        assert!(matches_trade_line_predicates(&ci, &false_combo).is_empty());

        let true_combo = LineItemPredicate {
            origin_country: Some("베트남산".into()),
            hs_prefix: Some("8542".into()),
            max_unit_price: Some(15.0),
            ..Default::default()
        };
        let hits = matches_trade_line_predicates(&ci, &true_combo);
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].sku, "IC-1");
    }

    #[test]
    fn dwell_risk_and_fmc541_rules_evaluate_deterministically() {
        let now = NaiveDate::from_ymd_opt(2026, 12, 7).unwrap();
        let docs = vec![
            ("d1".into(), json!({"container_number": "MSCU1234566", "available_date": "2026-11-28", "free_time_days": 7})),
            ("d2".into(), json!({"container_number": "MAEU7654320", "available_date": "2026-12-02", "free_time_days": 7})),
            ("d3".into(), json!({"container_number": "OOLU9988776", "gate_out_date": "2026-12-01", "detention_free_days": 5})),
        ];
        let risks = eval_dwell_risk(&docs, &[], now, 2);
        assert_eq!(risks.len(), 3);
        assert_eq!(risks[0].severity, DwellSeverity::Breached { overdue_days: 3 });
        assert_eq!(risks[1].severity, DwellSeverity::Breached { overdue_days: 2 });
        assert_eq!(risks[2].severity, DwellSeverity::PreBreachCritical { days_left: 1 });

        let late_inv = json!({
            "doc_type": "FI",
            "doc_number": "FI-1",
            "container_number": "MSCU1234566",
            "pod": "USLAX",
            "last_charge_date": "2026-10-01",
            "invoice_issue_date": "2026-11-10"
        });
        let fmc = eval_fmc541_invoice("inv1", &late_inv);
        assert!(fmc.payment_obligation_eliminated);
        assert!(fmc.violations.iter().any(|v| v.contains("FMC-541.7-LateInvoice30d")));
    }

    #[test]
    fn safe_number_and_voided_order_guards() {
        assert!(is_korean_safe_number("0502-1234-5678"));
        assert!(is_korean_safe_number("0508-123-4567"));
        assert!(!is_korean_safe_number("0500-1234-5678"));
        assert!(!is_korean_safe_number("0501-1234-5678"));
        assert!(!is_korean_safe_number("0509-1234-5678"));

        let unparsed_qty_order = json!({
            "items": [{"sku": "SKU-1", "qty_ordered": 0, "qty_cancelled": 0}]
        });
        assert!(!is_fully_voided_order(&unparsed_qty_order));
    }
}
