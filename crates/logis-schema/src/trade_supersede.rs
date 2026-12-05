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
    pub new_expiry_date: Option<String>,
    pub latest_shipment_date: Option<String>,
    pub amount_increase: Option<String>,
    pub amount_decrease: Option<String>,
    pub shipment_period: Option<String>,
    pub narrative: Option<String>,
}

/// Parses SWIFT MT707 tagged fields (`:20:`, `:21:`, `:26E:`, `:30:`, `:31C:`, `:31D:`, `:32B:`, `:33B:`, `:44C:`, `:44D:`, `:79:`).
pub fn parse_mt707_amendment(raw: &str) -> Option<Mt707Amendment> {
    let trimmed = raw.trim();
    if !(trimmed.contains(":20:") && (trimmed.contains(":26E:") || trimmed.contains("MT707") || trimmed.contains(":79:"))) {
        return None;
    }
    let tags = [
        "20", "21", "26E", "30", "31C", "31D", "32B", "33B", "44C", "44D", "79",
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
        new_expiry_date: None,
        latest_shipment_date: None,
        amount_increase: None,
        amount_decrease: None,
        shipment_period: None,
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
            "31C" | "31D" => out.new_expiry_date = Some(first_line.to_string()),
            "32B" => out.amount_increase = Some(first_line.to_string()),
            "33B" => out.amount_decrease = Some(first_line.to_string()),
            "44C" => out.latest_shipment_date = Some(first_line.to_string()),
            "44D" => out.shipment_period = Some(slice.to_string()),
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
/// annotating superseded documents in-place with `"superseded_by"` and returning the chain.
pub fn resolve_amendment_chain(docs: &mut [Value]) -> Vec<SupersedeLink> {
    let mut links: Vec<SupersedeLink> = Vec::new();
    let snapshots: Vec<(usize, String, String, u32, Option<String>, AmendmentKind)> = docs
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
            (i, key, dt, seq, supersedes, infer_amendment_kind(d))
        })
        .collect();

    for (idx_new, key_new, dt_new, seq_new, supersedes_opt, kind) in &snapshots {
        if let Some(target_key) = supersedes_opt {
            for (idx_old, key_old, _, _, _, _) in &snapshots {
                if idx_old != idx_new && !key_old.is_empty() && key_old == target_key {
                    if let Some(obj) = docs[*idx_old].as_object_mut() {
                        obj.insert("superseded_by".to_string(), json!(key_new));
                    }
                    links.push(SupersedeLink {
                        superseded_doc: key_old.clone(),
                        superseding_doc: key_new.clone(),
                        amendment_seq: (*seq_new).max(1),
                        kind: *kind,
                    });
                }
            }
            continue;
        }
        // Implicit amendment sequence check within the same normalized doc_number / doc_type
        if *seq_new > 0 && !key_new.is_empty() {
            for (idx_old, key_old, dt_old, seq_old, _, _) in &snapshots {
                if idx_old != idx_new && dt_old == dt_new && key_old == key_new && seq_old < seq_new {
                    if let Some(obj) = docs[*idx_old].as_object_mut() {
                        obj.insert("superseded_by".to_string(), json!(key_new));
                    }
                    links.push(SupersedeLink {
                        superseded_doc: key_old.clone(),
                        superseding_doc: key_new.clone(),
                        amendment_seq: *seq_new,
                        kind: *kind,
                    });
                }
            }
        }
    }
    links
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
