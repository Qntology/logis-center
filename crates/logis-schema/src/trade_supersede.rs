//! Trade amendment supersede chain & SWIFT MT707 L/C amendment parser.

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::hash::normalize_identifier;
use crate::logic::doc_type_to_code;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AmendmentKind {
    LcAmendmentMt707,
    BlCorrection,
    SwitchBlReissue,
    InvoiceRevision,
}

/// Parsed fields from a SWIFT MT707 Letter of Credit Amendment message.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Mt707Amendment {
    pub lc_number: String,
    pub sender_reference: Option<String>,
    pub amendment_number: Option<u32>,
    pub amendment_date: Option<String>,
    pub issue_date: Option<String>,
    pub new_expiry_date: Option<String>,
    pub latest_shipment_date: Option<String>,
    pub amount_increase: Option<String>,
    pub amount_decrease: Option<String>,
    pub new_credit_amount: Option<String>,
    pub shipment_period: Option<String>,
    pub new_pol: Option<String>,
    pub new_pod: Option<String>,
    pub goods_amendment: Option<String>,
    pub docs_required_amendment: Option<String>,
    pub additional_conditions: Option<String>,
    pub narrative: Option<String>,
}

/// Parses SWIFT MT707 tagged fields (`:20:`, `:21:`, `:26E:`, `:30:`, `:31C:`, `:31D:`, `:31E:`,
/// `:32B:`, `:33B:`, `:34B:`, `:44C:`, `:44D:`, `:44E:`, `:44F:`, `:45B:`, `:46B:`, `:47B:`, `:79:`).
pub fn parse_mt707_amendment(raw: &str) -> Option<Mt707Amendment> {
    let trimmed = raw.trim();
    if !(trimmed.contains(":20:") && (trimmed.contains(":26E:") || trimmed.contains("MT707") || trimmed.contains(":79:"))) {
        return None;
    }
    let tags = [
        "20", "21", "26E", "30", "31C", "31D", "31E", "32B", "33B", "34B",
        "44C", "44D", "44E", "44F", "45B", "46B", "47B", "79",
    ];
    let mut positions: Vec<(usize, &str)> = Vec::new();
    for tag in tags {
        let marker = format!(":{tag}:");
        let mut search_start = 0usize;
        while let Some(rel) = trimmed[search_start..].find(&marker) {
            let pos = search_start + rel;
            positions.push((pos, tag));
            search_start = pos + marker.len();
        }
    }
    if positions.is_empty() {
        return None;
    }
    positions.sort_by_key(|(pos, _)| *pos);
    let mut out = Mt707Amendment {
        lc_number: String::new(),
        sender_reference: None,
        amendment_number: None,
        amendment_date: None,
        issue_date: None,
        new_expiry_date: None,
        latest_shipment_date: None,
        amount_increase: None,
        amount_decrease: None,
        new_credit_amount: None,
        shipment_period: None,
        new_pol: None,
        new_pod: None,
        goods_amendment: None,
        docs_required_amendment: None,
        additional_conditions: None,
        narrative: None,
    };
    for idx in 0..positions.len() {
        let (start, tag) = positions[idx];
        let val_start = start + tag.len() + 2;
        let end = positions
            .get(idx + 1)
            .map(|(p, _)| *p)
            .unwrap_or(trimmed.len());
        let slice = trimmed[val_start..end].trim();
        let first_line = slice
            .lines()
            .next()
            .unwrap_or("")
            .trim()
            .trim_end_matches("-}")
            .trim();
        if slice.is_empty() {
            continue;
        }
        match tag {
            "20" => out.lc_number = first_line.to_string(),
            "21" => out.sender_reference = Some(first_line.to_string()),
            "26E" => out.amendment_number = first_line.parse::<u32>().ok(),
            "30" => out.amendment_date = Some(first_line.to_string()),
            "31C" => out.issue_date = Some(first_line.to_string()),
            "31D" | "31E" => out.new_expiry_date = Some(first_line.to_string()),
            "32B" => out.amount_increase = Some(first_line.to_string()),
            "33B" => out.amount_decrease = Some(first_line.to_string()),
            "34B" => out.new_credit_amount = Some(first_line.to_string()),
            "44C" => out.latest_shipment_date = Some(first_line.to_string()),
            "44D" => out.shipment_period = Some(slice.to_string()),
            "44E" => out.new_pol = Some(first_line.to_string()),
            "44F" => out.new_pod = Some(first_line.to_string()),
            "45B" => out.goods_amendment = Some(slice.trim_end_matches("-}").trim().to_string()),
            "46B" => out.docs_required_amendment = Some(slice.trim_end_matches("-}").trim().to_string()),
            "47B" => out.additional_conditions = Some(slice.trim_end_matches("-}").trim().to_string()),
            "79" => out.narrative = Some(slice.trim_end_matches("-}").trim().to_string()),
            _ => {}
        }
    }
    if out.lc_number.is_empty() {
        None
    } else {
        Some(out)
    }
}

/// Returns `true` unless the amendment is explicitly pending/rejected under UCP 600 Art. 10(c).
pub fn is_amendment_accepted(doc: &Value) -> bool {
    if doc.get("beneficiary_accepted").and_then(|v| v.as_bool()) == Some(false) {
        return false;
    }
    if let Some(status) = doc.get("amendment_status").and_then(|v| v.as_str()) {
        let low = status.trim().to_ascii_lowercase();
        if matches!(
            low.as_str(),
            "pending" | "pending_acceptance" | "unaccepted" | "rejected" | "미승낙" | "승낙대기" | "거절"
        ) {
            return false;
        }
    }
    true
}

/// Summary link between a superseded original document and the superseding revision/amendment.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SupersedeLink {
    pub superseded_doc: String,
    pub superseding_doc: String,
    pub amendment_seq: u32,
    pub kind: AmendmentKind,
}

fn doc_key(doc: &Value) -> String {
    let raw = doc
        .get("doc_number")
        .or_else(|| doc.get("no"))
        .or_else(|| doc.get("id"))
        .and_then(|v| v.as_str())
        .unwrap_or("");
    normalize_identifier(raw)
}

fn infer_amendment_kind(doc: &Value) -> AmendmentKind {
    let dt = doc
        .get("doc_type")
        .or_else(|| doc.get("type"))
        .and_then(|v| v.as_str())
        .unwrap_or("");
    let code = doc_type_to_code(dt);
    let text = doc.get("text").and_then(|v| v.as_str()).unwrap_or("");
    if code == "LC" || text.contains(":26E:") || text.contains("MT707") {
        AmendmentKind::LcAmendmentMt707
    } else if doc.get("switch_bl").and_then(|v| v.as_bool()).unwrap_or(false) {
        AmendmentKind::SwitchBlReissue
    } else if matches!(code.as_str(), "BL" | "HBL" | "SWB" | "AWB" | "MBL" | "MAWB" | "HAWB") {
        AmendmentKind::BlCorrection
    } else {
        AmendmentKind::InvoiceRevision
    }
}

/// Resolves explicit `supersedes_doc` links and higher `amendment_seq` documents of the same type/number prefix,
/// respecting UCP 600 Art. 10(c) acceptance and linking sequential revisions `seq_k -> seq_{k+1}` without
/// quadratic fan-out or cycles.
pub fn resolve_amendment_chain(docs: &mut [Value]) -> Vec<SupersedeLink> {
    let mut links: Vec<SupersedeLink> = Vec::new();
    let snapshots: Vec<(usize, String, String, u32, Option<String>, AmendmentKind, bool)> = docs
        .iter()
        .enumerate()
        .map(|(i, d)| {
            let key = doc_key(d);
            let dt = doc_type_to_code(
                d.get("doc_type")
                    .or_else(|| d.get("type"))
                    .and_then(|v| v.as_str())
                    .unwrap_or(""),
            );
            let seq = d
                .get("amendment_seq")
                .and_then(|v| v.as_u64())
                .unwrap_or(0) as u32;
            let supersedes = d
                .get("supersedes_doc")
                .and_then(|v| v.as_str())
                .map(normalize_identifier)
                .filter(|s| !s.is_empty());
            let accepted = is_amendment_accepted(d);
            (i, key, dt, seq, supersedes, infer_amendment_kind(d), accepted)
        })
        .collect();

    // 1) Explicit `supersedes_doc` links (only for accepted documents, and NOT for MT707 delta docs
    //    unless explicitly marked as full replacement `replaces_original: true` — wait: preserve
    //    existing behavior when `supersedes_doc` is explicitly set AND accepted, while MT707 delta
    //    records without `supersedes_doc` use `fold_operative_lc`!).
    for &(idx_new, ref key_new, _, seq_new, ref supersedes_opt, kind, accepted_new) in &snapshots {
        if !accepted_new {
            continue;
        }
        if let Some(target_key) = supersedes_opt {
            for &(idx_old, ref key_old, _, _, _, _, _) in &snapshots {
                if idx_old != idx_new
                    && !key_old.is_empty()
                    && key_old == target_key
                    && key_old != key_new
                {
                    if let Some(obj) = docs[idx_old].as_object_mut() {
                        obj.insert("superseded_by".to_string(), json!(key_new));
                    }
                    links.push(SupersedeLink {
                        superseded_doc: key_old.clone(),
                        superseding_doc: key_new.clone(),
                        amendment_seq: seq_new.max(1),
                        kind,
                    });
                }
            }
        }
    }

    // 2) Implicit sequential revisions sharing (doc_type, normalized doc_number) -> chain adjacent seqs
    let mut by_key: std::collections::BTreeMap<(String, String), Vec<(usize, u32, AmendmentKind)>> =
        std::collections::BTreeMap::new();
    for &(idx, ref key, ref dt, seq, ref supersedes_opt, kind, accepted) in &snapshots {
        if supersedes_opt.is_some() || !accepted || key.is_empty() {
            continue;
        }
        by_key
            .entry((dt.clone(), key.clone()))
            .or_default()
            .push((idx, seq, kind));
    }
    for ((_, key), mut group) in by_key {
        if group.len() < 2 {
            continue;
        }
        group.sort_by_key(|&(_, seq, _)| seq);
        for w in group.windows(2) {
            let (idx_old, seq_old, _) = w[0];
            let (idx_new, seq_new, kind_new) = w[1];
            if seq_old < seq_new && idx_old != idx_new {
                if let Some(obj) = docs[idx_old].as_object_mut() {
                    obj.insert("superseded_by".to_string(), json!(key));
                }
                links.push(SupersedeLink {
                    superseded_doc: key.clone(),
                    superseding_doc: key.clone(),
                    amendment_seq: seq_new,
                    kind: kind_new,
                });
            }
        }
    }
    links
}

fn parse_currency_amount(raw: &str) -> (Option<String>, Option<f64>) {
    let t = raw.trim();
    if t.is_empty() {
        return (None, None);
    }
    let up = t.to_ascii_uppercase();
    let curr: String = up.chars().take_while(|c| c.is_ascii_alphabetic()).collect();
    let num_str: String = up
        .chars()
        .skip_while(|c| !c.is_ascii_digit())
        .filter(|c| c.is_ascii_digit() || *c == '.')
        .collect();
    let amt = num_str.parse::<f64>().ok().filter(|v| v.is_finite());
    let cur = (curr.len() == 3).then_some(curr);
    (cur, amt)
}

/// Folded operative L/C snapshot combining base SWIFT MT700 with accepted sequential MT707 deltas
/// while preserving UCP 600 Art. 10(c) unaccepted/pending amendments separately.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OperativeLcView {
    pub lc_number: String,
    pub effective_amount: Option<f64>,
    pub currency: Option<String>,
    pub effective_expiry_date: Option<String>,
    pub effective_latest_shipment_date: Option<String>,
    pub effective_pol: Option<String>,
    pub effective_pod: Option<String>,
    pub effective_goods_description: Option<String>,
    pub effective_docs_required: Vec<String>,
    pub applied_amendment_seqs: Vec<u32>,
    pub pending_amendments: Vec<Value>,
    pub seq_gap_detected: bool,
    pub folded_doc: Value,
}

/// Folds a base MT700 L/C document and its sequential MT707 amendments into an `OperativeLcView`.
pub fn fold_operative_lc(base_lc: &Value, amendments: &[Value]) -> OperativeLcView {
    let mut folded = base_lc.clone();
    let lc_number = base_lc
        .get("doc_number")
        .or_else(|| base_lc.get("lc_number"))
        .or_else(|| base_lc.get("no"))
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();

    let mut effective_amount = base_lc.get("amount").and_then(|v| v.as_f64());
    let mut currency = base_lc
        .get("currency")
        .and_then(|v| v.as_str())
        .map(|s| s.trim().to_ascii_uppercase())
        .filter(|s| !s.is_empty());
    let mut effective_expiry_date = base_lc
        .get("expiry_date")
        .or_else(|| base_lc.get("field_31d"))
        .and_then(|v| v.as_str())
        .map(str::to_string);
    let mut effective_latest_shipment_date = base_lc
        .get("latest_shipment_date")
        .or_else(|| base_lc.get("field_44c"))
        .and_then(|v| v.as_str())
        .map(str::to_string);
    let mut effective_pol = base_lc
        .get("pol")
        .or_else(|| base_lc.get("pol_locode"))
        .and_then(|v| v.as_str())
        .map(str::to_string);
    let mut effective_pod = base_lc
        .get("pod")
        .or_else(|| base_lc.get("pod_locode"))
        .and_then(|v| v.as_str())
        .map(str::to_string);
    let mut effective_goods_description = base_lc
        .get("description_of_goods")
        .or_else(|| base_lc.get("description"))
        .or_else(|| base_lc.get("field_45a"))
        .and_then(|v| v.as_str())
        .map(str::to_string);

    let mut effective_docs_required: Vec<String> = Vec::new();
    if let Some(arr) = base_lc
        .get("docs_required")
        .or_else(|| base_lc.get("required_documents"))
        .and_then(|v| v.as_array())
    {
        for el in arr {
            if let Some(s) = el.as_str().map(str::trim).filter(|s| !s.is_empty()) {
                if !effective_docs_required.contains(&s.to_string()) {
                    effective_docs_required.push(s.to_string());
                }
            }
        }
    } else if let Some(s) = base_lc
        .get("field_46a")
        .or_else(|| base_lc.get("docs_required"))
        .and_then(|v| v.as_str())
    {
        for part in s.split(|c| c == ',' || c == ';' || c == '\n') {
            let p = part.trim();
            if !p.is_empty() && !effective_docs_required.contains(&p.to_string()) {
                effective_docs_required.push(p.to_string());
            }
        }
    }

    let mut ordered: Vec<(u32, &Value, Option<Mt707Amendment>)> = amendments
        .iter()
        .map(|a| {
            let parsed = a
                .get("text")
                .or_else(|| a.get("narrative"))
                .and_then(|v| v.as_str())
                .and_then(parse_mt707_amendment);
            let seq = a
                .get("amendment_seq")
                .and_then(|v| v.as_u64())
                .map(|n| n as u32)
                .or_else(|| parsed.as_ref().and_then(|p| p.amendment_number))
                .unwrap_or(0);
            (seq, a, parsed)
        })
        .collect();
    ordered.sort_by_key(|(seq, _, _)| *seq);

    let mut applied_amendment_seqs = Vec::new();
    let mut pending_amendments = Vec::new();
    let mut seq_gap_detected = false;

    for (seq, amd_doc, parsed_opt) in ordered {
        if !is_amendment_accepted(amd_doc) {
            pending_amendments.push(amd_doc.clone());
            continue;
        }
        if let Some(&prev) = applied_amendment_seqs.last() {
            if seq > prev + 1 {
                seq_gap_detected = true;
            }
        } else if seq > 1 {
            seq_gap_detected = true;
        }
        if seq > 0 {
            applied_amendment_seqs.push(seq);
        }

        // Apply numeric deltas (`amount_increase` /:32B:, `amount_decrease` /:33B:, `new_credit_amount` /:34B:)
        if let Some(inc) = amd_doc
            .get("amount_increase")
            .and_then(|v| v.as_f64())
            .or_else(|| {
                amd_doc
                    .get("amount_increase")
                    .and_then(|v| v.as_str())
                    .and_then(|s| parse_currency_amount(s).1)
            })
            .or_else(|| {
                parsed_opt
                    .as_ref()
                    .and_then(|p| p.amount_increase.as_deref())
                    .and_then(|s| parse_currency_amount(s).1)
            })
        {
            effective_amount = Some(effective_amount.unwrap_or(0.0) + inc);
        }
        if let Some(dec) = amd_doc
            .get("amount_decrease")
            .and_then(|v| v.as_f64())
            .or_else(|| {
                amd_doc
                    .get("amount_decrease")
                    .and_then(|v| v.as_str())
                    .and_then(|s| parse_currency_amount(s).1)
            })
            .or_else(|| {
                parsed_opt
                    .as_ref()
                    .and_then(|p| p.amount_decrease.as_deref())
                    .and_then(|s| parse_currency_amount(s).1)
            })
        {
            effective_amount = Some((effective_amount.unwrap_or(0.0) - dec).max(0.0));
        }
        if let Some(new_amt_raw) = amd_doc
            .get("new_credit_amount")
            .and_then(|v| v.as_f64())
            .or_else(|| {
                parsed_opt
                    .as_ref()
                    .and_then(|p| p.new_credit_amount.as_deref())
                    .and_then(|s| parse_currency_amount(s).1)
            })
        {
            effective_amount = Some(new_amt_raw);
        }
        if currency.is_none() {
            if let Some(cur) = parsed_opt
                .as_ref()
                .and_then(|p| {
                    p.amount_increase
                        .as_deref()
                        .or(p.new_credit_amount.as_deref())
                        .or(p.amount_decrease.as_deref())
                })
                .and_then(|s| parse_currency_amount(s).0)
            {
                currency = Some(cur);
            }
        }
        if let Some(exp) = amd_doc
            .get("new_expiry_date")
            .or_else(|| amd_doc.get("expiry_date"))
            .and_then(|v| v.as_str())
            .map(str::to_string)
            .or_else(|| parsed_opt.as_ref().and_then(|p| p.new_expiry_date.clone()))
        {
            effective_expiry_date = Some(exp);
        }
        if let Some(lsd) = amd_doc
            .get("latest_shipment_date")
            .and_then(|v| v.as_str())
            .map(str::to_string)
            .or_else(|| {
                parsed_opt
                    .as_ref()
                    .and_then(|p| p.latest_shipment_date.clone())
            })
        {
            effective_latest_shipment_date = Some(lsd);
        }
        if let Some(pol) = amd_doc
            .get("new_pol")
            .or_else(|| amd_doc.get("pol"))
            .and_then(|v| v.as_str())
            .map(str::to_string)
            .or_else(|| parsed_opt.as_ref().and_then(|p| p.new_pol.clone()))
        {
            effective_pol = Some(pol);
        }
        if let Some(pod) = amd_doc
            .get("new_pod")
            .or_else(|| amd_doc.get("pod"))
            .and_then(|v| v.as_str())
            .map(str::to_string)
            .or_else(|| parsed_opt.as_ref().and_then(|p| p.new_pod.clone()))
        {
            effective_pod = Some(pod);
        }
        if let Some(goods) = amd_doc
            .get("goods_amendment")
            .or_else(|| amd_doc.get("description_of_goods"))
            .and_then(|v| v.as_str())
            .map(str::to_string)
            .or_else(|| parsed_opt.as_ref().and_then(|p| p.goods_amendment.clone()))
        {
            effective_goods_description = Some(goods);
        }
        if let Some(docs_amd) = amd_doc
            .get("docs_required_amendment")
            .or_else(|| amd_doc.get("field_46b"))
            .and_then(|v| v.as_str())
            .map(str::to_string)
            .or_else(|| {
                parsed_opt
                    .as_ref()
                    .and_then(|p| p.docs_required_amendment.clone())
            })
        {
            for part in docs_amd.split(|c| c == ',' || c == ';' || c == '\n') {
                let p = part.trim();
                if !p.is_empty() && !effective_docs_required.contains(&p.to_string()) {
                    effective_docs_required.push(p.to_string());
                }
            }
        }
    }

    if let Some(obj) = folded.as_object_mut() {
        if let Some(a) = effective_amount {
            obj.insert("amount".to_string(), json!(a));
        }
        if let Some(ref c) = currency {
            obj.insert("currency".to_string(), json!(c));
        }
        if let Some(ref d) = effective_expiry_date {
            obj.insert("expiry_date".to_string(), json!(d));
        }
        if let Some(ref d) = effective_latest_shipment_date {
            obj.insert("latest_shipment_date".to_string(), json!(d));
        }
        if let Some(ref p) = effective_pol {
            obj.insert("pol".to_string(), json!(p));
        }
        if let Some(ref p) = effective_pod {
            obj.insert("pod".to_string(), json!(p));
        }
        if let Some(ref g) = effective_goods_description {
            obj.insert("description_of_goods".to_string(), json!(g));
        }
        if !effective_docs_required.is_empty() {
            obj.insert("docs_required".to_string(), json!(effective_docs_required));
        }
        obj.insert("applied_amendment_seqs".to_string(), json!(applied_amendment_seqs));
        obj.insert("pending_amendment_count".to_string(), json!(pending_amendments.len()));
    }

    OperativeLcView {
        lc_number,
        effective_amount,
        currency,
        effective_expiry_date,
        effective_latest_shipment_date,
        effective_pol,
        effective_pod,
        effective_goods_description,
        effective_docs_required,
        applied_amendment_seqs,
        pending_amendments,
        seq_gap_detected,
        folded_doc: folded,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_mt707_amendment_tags() {
        let msg = ":20:LC-88492011\n:21:AMD-REF-1\n:26E:2\n:31D:2026-10-30\n:32B:USD15000\n:44C:2026-10-15\n:79:EXTEND EXPIRY AND INCREASE AMOUNT";
        let amd = parse_mt707_amendment(msg).expect("should parse MT707");
        assert_eq!(amd.lc_number, "LC-88492011");
        assert_eq!(amd.amendment_number, Some(2));
        assert_eq!(amd.new_expiry_date.as_deref(), Some("2026-10-30"));
        assert_eq!(amd.amount_increase.as_deref(), Some("USD15000"));
        assert_eq!(amd.latest_shipment_date.as_deref(), Some("2026-10-15"));
    }

    #[test]
    fn resolves_supersede_chain_across_revisions() {
        let mut docs = vec![
            json!({"doc_type": "LC", "doc_number": "LC-100", "amendment_seq": 0}),
            json!({"doc_type": "LC", "doc_number": "LC-100-AMD1", "amendment_seq": 1, "supersedes_doc": "LC-100"}),
        ];
        let chain = resolve_amendment_chain(&mut docs);
        assert_eq!(chain.len(), 1);
        assert_eq!(chain[0].superseded_doc, "LC100");
        assert_eq!(chain[0].superseding_doc, "LC100AMD1");
        assert_eq!(docs[0].get("superseded_by").and_then(|v| v.as_str()), Some("LC100AMD1"));
    }
}
