//! Mixed-PDF per-page routing, 2-page sliding-context Page Stream Segmentation (PSS),
//! and TableContinuation multi-page table stitching.

use serde::{Deserialize, Serialize};

/// Per-page routing decision for PDF documents (never skips scanned pages due to file-wide >50% digital text).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PdfPageRoute {
    DigitalText,
    VisionOcrRequired,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PdfPageInfo {
    pub page_no: usize,
    pub text: String,
    pub char_count: usize,
    pub alnum_count: usize,
    pub route: PdfPageRoute,
}

/// Evaluates text density strictly **per page** (`>= 40` chars and `>= 20` alphanumeric chars -> `DigitalText`,
/// otherwise `VisionOcrRequired`). Eliminates the file-wide 50% Text-Layer Shortcut blind spot on mixed PDFs.
pub fn classify_pdf_pages(page_texts: &[String]) -> Vec<PdfPageInfo> {
    page_texts
        .iter()
        .enumerate()
        .map(|(idx, text)| {
            let trimmed = text.trim();
            let char_count = trimmed.chars().filter(|c| !c.is_whitespace()).count();
            let alnum_count = trimmed.chars().filter(|c| c.is_alphanumeric()).count();
            let route = if char_count >= 40 && alnum_count >= 20 {
                PdfPageRoute::DigitalText
            } else {
                PdfPageRoute::VisionOcrRequired
            };
            PdfPageInfo {
                page_no: idx + 1,
                text: text.clone(),
                char_count,
                alnum_count,
                route,
            }
        })
        .collect()
}

/// Logical segmented sub-document carved from a multi-document PDF packet with `page_range` lineage.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DocumentSegment {
    pub source_pdf_id: String,
    pub page_range: (usize, usize),
    pub doc_type_hint: Option<String>,
    pub doc_number_hint: Option<String>,
    pub pages: Vec<PdfPageInfo>,
    pub vision_required_pages: Vec<usize>,
}

fn detect_doc_header_hint(text: &str) -> Option<&'static str> {
    let top: String = text.lines().take(12).collect::<Vec<_>>().join(" ").to_uppercase();
    const HEADERS: &[(&[&str], &str)] = &[
        (&["COMMERCIAL INVOICE", "상업송장"], "CI"),
        (&["PACKING LIST", "포장명세서"], "PL"),
        (&["HOUSE BILL OF LADING", "하우스 선하증권"], "HBL"),
        (&["MASTER BILL OF LADING", "마스터 선하증권"], "MBL"),
        (&["BILL OF LADING", "선하증권"], "BL"),
        (&["AIR WAYBILL", "항공운송장"], "AWB"),
        (&["CERTIFICATE OF ORIGIN", "원산지증명서"], "CO"),
        (&["INSURANCE POLICY", "INSURANCE CERTIFICATE", "보험증권"], "INS"),
        (&["DELIVERY ORDER", "인도지시서"], "DO"),
        (&["ARRIVAL NOTICE", "도착통지서"], "AN"),
        (&["PURCHASE ORDER", "발주서"], "PO"),
        (&["LETTER OF CREDIT", "신용장"], "LC"),
        (&["EXPORT DECLARATION", "수출신고필증"], "ED"),
        (&["IMPORT DECLARATION", "수입신고필증"], "ID"),
    ];
    for (kws, code) in HEADERS {
        if kws.iter().any(|k| top.contains(k)) {
            return Some(code);
        }
    }
    None
}

fn detect_doc_number_hint(text: &str) -> Option<String> {
    let top: String = text.lines().take(14).collect::<Vec<_>>().join(" ").to_ascii_uppercase();
    for raw in top.split(|c: char| !(c.is_ascii_alphanumeric() || c == '-' || c == '/')) {
        let tok = raw.trim_matches(|c| c == '-' || c == '/');
        if tok.len() < 6 || !tok.chars().any(|c| c.is_ascii_digit()) {
            continue;
        }
        for prefix in ["CI-", "PL-", "BL-", "HBL-", "MBL-", "CO-", "INS-", "PO-", "LC-", "AWB-", "INV/", "INV-"] {
            if tok.starts_with(prefix) {
                return Some(tok.to_string());
            }
        }
    }
    None
}

fn detect_page_number_reset(text: &str) -> bool {
    let low = text.to_ascii_lowercase();
    for pat in ["page 1 of", "page 1/", "p.1/", "1 / "] {
        if low.contains(pat) {
            return true;
        }
    }
    if let Some(first) = text.lines().take(4).chain(text.lines().rev().take(2)).find(|l| {
        let t = l.trim().to_ascii_lowercase();
        t == "page 1" || t.starts_with("page: 1") || t.starts_with("1/")
    }) {
        let _ = first;
        return true;
    }
    false
}

/// Segments a stream of PDF pages using a 2-page sliding context window (`prev`, `curr`):
/// - Keeps headerless continuation pages (e.g., PL p2-3 table continuations) in the current segment.
/// - Starts a new segment when `curr` introduces a new document header, different `doc_number`,
///   page-number reset (`Page 1 of N`), or switches into a distinct scanned block with no continuation cues.
pub fn segment_page_stream(source_pdf_id: &str, pages: &[PdfPageInfo]) -> Vec<DocumentSegment> {
    if pages.is_empty() {
        return Vec::new();
    }

    let mut segments: Vec<DocumentSegment> = Vec::new();
    let mut cur_pages: Vec<PdfPageInfo> = Vec::new();
    let mut cur_type: Option<String> = None;
    let mut cur_doc_no: Option<String> = None;

    for (idx, curr) in pages.iter().enumerate() {
        let curr_type = detect_doc_header_hint(&curr.text).map(str::to_string);
        let curr_doc_no = detect_doc_number_hint(&curr.text);
        let page_reset = idx > 0 && detect_page_number_reset(&curr.text);

        if idx == 0 {
            cur_type = curr_type;
            cur_doc_no = curr_doc_no;
            cur_pages.push(curr.clone());
            continue;
        }

        let prev = &pages[idx - 1];
        let type_changed = match (&cur_type, &curr_type) {
            (Some(a), Some(b)) => a != b,
            (None, Some(_)) => true,
            _ => false,
        };
        let doc_no_changed = match (&cur_doc_no, &curr_doc_no) {
            (Some(a), Some(b)) => a != b,
            _ => false,
        };
        let modal_shift_new_doc = prev.route == PdfPageRoute::DigitalText
            && curr.route == PdfPageRoute::VisionOcrRequired;
        // Scanned page following scanned page without any continuation text: treat same-type blank scans as
        // belonging together unless a header/number/modal shift starts a new segment.
        let is_new_segment = type_changed || doc_no_changed || page_reset || modal_shift_new_doc;

        if is_new_segment && !cur_pages.is_empty() {
            let start = cur_pages.first().unwrap().page_no;
            let end = cur_pages.last().unwrap().page_no;
            let vision_pages = cur_pages
                .iter()
                .filter(|p| p.route == PdfPageRoute::VisionOcrRequired)
                .map(|p| p.page_no)
                .collect();
            segments.push(DocumentSegment {
                source_pdf_id: source_pdf_id.to_string(),
                page_range: (start, end),
                doc_type_hint: cur_type.clone(),
                doc_number_hint: cur_doc_no.clone(),
                pages: std::mem::take(&mut cur_pages),
                vision_required_pages: vision_pages,
            });
            cur_type = curr_type;
            cur_doc_no = curr_doc_no;
        } else {
            if cur_type.is_none() {
                cur_type = curr_type;
            }
            if cur_doc_no.is_none() {
                cur_doc_no = curr_doc_no;
            }
        }
        cur_pages.push(curr.clone());
    }

    if !cur_pages.is_empty() {
        let start = cur_pages.first().unwrap().page_no;
        let end = cur_pages.last().unwrap().page_no;
        let vision_pages = cur_pages
            .iter()
            .filter(|p| p.route == PdfPageRoute::VisionOcrRequired)
            .map(|p| p.page_no)
            .collect();
        segments.push(DocumentSegment {
            source_pdf_id: source_pdf_id.to_string(),
            page_range: (start, end),
            doc_type_hint: cur_type,
            doc_number_hint: cur_doc_no,
            pages: cur_pages,
            vision_required_pages: vision_pages,
        });
    }

    segments
}

/// Stitched multi-page item table separating intermediate subtotals from grand totals.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct StitchedTable {
    pub headers: Vec<String>,
    pub rows: Vec<Vec<String>>,
    pub subtotals: Vec<Vec<String>>,
    pub grand_totals: Vec<Vec<String>>,
    pub pages_merged: Vec<usize>,
}

fn is_subtotal_row(row: &[String]) -> bool {
    let joined = row.join(" ").to_ascii_lowercase();
    joined.contains("subtotal")
        || joined.contains("sub-total")
        || joined.contains("carried forward")
        || joined.contains("brought forward")
        || joined.contains("소계")
        || joined.contains("이월")
}

fn is_grand_total_row(row: &[String]) -> bool {
    let joined = row.join(" ").to_ascii_lowercase();
    if is_subtotal_row(row) {
        return false;
    }
    joined.contains("grand total")
        || joined.contains("total amount")
        || joined.contains("합계")
        || joined.contains("총계")
        || row.first().map_or(false, |c| c.trim().eq_ignore_ascii_case("total"))
}

fn rows_match_header(row: &[String], headers: &[String]) -> bool {
    if row.len() != headers.len() || headers.is_empty() {
        return false;
    }
    row.iter()
        .zip(headers.iter())
        .all(|(a, b)| a.trim().eq_ignore_ascii_case(b.trim()))
}

fn looks_like_wrapped_tail(row: &[String], expected_cols: usize) -> bool {
    if expected_cols < 2 || row.len() < 2 {
        return false;
    }
    let first_empty = row[0].trim().is_empty();
    let non_empty_cols: Vec<usize> = row
        .iter()
        .enumerate()
        .filter(|(_, c)| !c.trim().is_empty())
        .map(|(i, _)| i)
        .collect();
    first_empty && non_empty_cols.len() == 1 && !row.iter().any(|c| c.trim().parse::<f64>().is_ok())
}

/// Stitches consecutive multi-page tables (`(page_no, grid)`) sharing column alignment,
/// preserving headerless continuation pages, merging wrapped split descriptions onto the previous row,
/// and isolating intermediate subtotals from grand totals.
pub fn stitch_multipage_tables(page_grids: &[(usize, Vec<Vec<String>>)]) -> StitchedTable {
    let mut out = StitchedTable::default();
    for (page_no, grid) in page_grids {
        if grid.is_empty() {
            continue;
        }
        out.pages_merged.push(*page_no);
        for (ri, raw_row) in grid.iter().enumerate() {
            let mut row = raw_row.clone();
            if out.headers.is_empty() {
                if ri == 0 {
                    out.headers = row;
                    continue;
                }
            } else {
                if row.len() < out.headers.len() {
                    row.resize(out.headers.len(), String::new());
                }
                if rows_match_header(&row, &out.headers) {
                    continue;
                }
            }
            if is_subtotal_row(&row) {
                out.subtotals.push(row);
                continue;
            }
            if is_grand_total_row(&row) {
                out.grand_totals.push(row);
                continue;
            }
            if looks_like_wrapped_tail(&row, out.headers.len()) {
                if let Some(prev) = out.rows.last_mut() {
                    for (idx, cell) in row.iter().enumerate() {
                        let c = cell.trim();
                        if !c.is_empty() && idx < prev.len() {
                            if !prev[idx].is_empty() {
                                prev[idx].push(' ');
                            }
                            prev[idx].push_str(c);
                        }
                    }
                    continue;
                }
            }
            out.rows.push(row);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn per_page_routing_and_2page_pss_preserves_mixed_scanned_pages() {
        // 9-page packet: 3p CI (digital), 3p PL (digital, p5-6 headerless continuation), 2p scanned BL, 1p scanned CO
        let pages = classify_pdf_pages(&[
            "COMMERCIAL INVOICE\nInvoice No: CI-2026-001\nExporter: Seoul Trading Co., Ltd.\nItem 1: Sensor Module USD 1500".into(),
            "CI-2026-001 Page 2/3\nLine 2: Controller Board 100 PCS USD 2000\nLine 3: Cable Kit 50 PCS USD 500".into(),
            "CI-2026-001 Page 3/3\nTotal Invoice Amount: USD 4,000.00\nSigned by Exporter Seoul Trading Co., Ltd.".into(),
            "PACKING LIST\nPacking List No: PL-2026-001\nPage 1 of 3\nCarton 1-10 Sensor Module Gross Weight 500kg".into(),
            "11-20 Controller Board 100 PCS Gross Weight 600kg Net Weight 550kg Measurement 2.0 CBM".into(),
            "21-30 Cable Kit 50 PCS Gross Weight 200kg Net Weight 180kg Grand Total 30 Cartons 1300kg".into(),
            "".into(), // Page 7: scanned BL page 1
            "  ".into(), // Page 8: scanned BL page 2
            "[scan]".into(), // Page 9: scanned CO (Wait: let's check if modal shift groups scanned pages cleanly)
        ]);
        assert_eq!(pages[0..6].iter().filter(|p| p.route == PdfPageRoute::DigitalText).count(), 6);
        assert_eq!(pages[6..9].iter().filter(|p| p.route == PdfPageRoute::VisionOcrRequired).count(), 3);

        let segs = segment_page_stream("packet-1.pdf", &pages);
        assert_eq!(segs.len(), 3, "CI(1-3), PL(4-6), Scanned(7-9): {segs:?}");
        assert_eq!(segs[0].page_range, (1, 3));
        assert_eq!(segs[0].doc_type_hint.as_deref(), Some("CI"));
        assert_eq!(segs[1].page_range, (4, 6));
        assert_eq!(segs[1].doc_type_hint.as_deref(), Some("PL"));
        assert_eq!(segs[2].page_range, (7, 9));
        assert_eq!(segs[2].vision_required_pages, vec![7, 8, 9]);
    }

    #[test]
    fn stitches_headerless_table_wrapped_descriptions_and_subtotals() {
        let p1 = vec![
            vec!["No".into(), "Description".into(), "Qty".into(), "Amount".into()],
            vec!["1".into(), "High-speed Optical".into(), "100".into(), "1500".into()],
            vec!["Subtotal".into(), "Page 1 Carried Forward".into(), "".into(), "1500".into()],
        ];
        let p2 = vec![
            vec!["".into(), "Transceiver Module SFP+".into(), "".into(), "".into()],
            vec!["2".into(), "Copper Patch Cord".into(), "200".into(), "1000".into()],
            vec!["Grand Total".into(), "".into(), "300".into(), "2500".into()],
        ];
        let stitched = stitch_multipage_tables(&[(1, p1), (2, p2)]);
        assert_eq!(stitched.rows.len(), 2);
        assert_eq!(stitched.rows[0][1], "High-speed Optical Transceiver Module SFP+");
        assert_eq!(stitched.subtotals.len(), 1);
        assert_eq!(stitched.grand_totals.len(), 1);
    }
}
