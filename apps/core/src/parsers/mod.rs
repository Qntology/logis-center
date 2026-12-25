//! 문서 리더(Excel · Word · HWP · CSV · PDF)는 crates/logis-parsers 로 옮겼습니다. 예전 경로(crate::parsers)를 그대로 씁니다.
//!
//! 업무 문서 한 건을 구조까지 읽는 일은 louis-vision 의 `lv-doc` 이 합니다. 여기서는 그 결과(제목 · 문단 · 표)를 웹 화면과
//! 같은 길(HTML → 줄 → 라벨-값 쌍)에 태울 HTML 로 옮기기만 합니다. 형식을 푸는 코드를 이 앱에 따로 두지 않습니다.
pub use logis_parsers::*;

use lv_doc::docs::{parse_docs_bytes, sanitize_doc_ir, DocBlock, DocIr, TableIr};

/// 라벨이나 열 이름이라고 볼 글의 최대 길이 (글자 수)
const NAME_MAX_CHARS: usize = 40;

/// 문서 파일을 제목과 표의 구조가 살아 있는 HTML 로 읽습니다. 구조를 얻지 못하면 예전 리더의 글을 줄마다 담습니다.
/// 눈에 안 보이게 숨긴 글(모델에게 하는 지시 등)과 지갑 문구는 `sanitize_doc_ir` 이 걸러 냅니다.
pub fn document_html(path: &str) -> anyhow::Result<String> {
    let file = std::path::Path::new(path);
    let ext = file.extension().and_then(|e| e.to_str()).unwrap_or_default();
    let read = std::fs::read(file).map_err(anyhow::Error::from).and_then(|bytes| parse_docs_bytes(ext, &bytes));
    match read {
        Ok(ir) if !ir.plain_text.trim().is_empty() => Ok(ir_html(&sanitize_doc_ir(ir, Vec::new()).doc)),
        _ => {
            let text = extract_document_text(path)?;
            Ok(page(&text.lines().map(|line| format!("<div>{}</div>", escape(line))).collect::<String>()))
        }
    }
}

fn page(body: &str) -> String {
    format!("<html><body>{body}</body></html>")
}

fn escape(text: &str) -> String {
    text.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;")
}

/// 이름일 수 있는 글: 짧고 숫자가 없다
fn is_name(text: &str) -> bool {
    let text = text.trim();
    !text.is_empty() && text.chars().count() <= NAME_MAX_CHARS && !text.chars().any(char::is_numeric)
}

fn ir_html(ir: &DocIr) -> String {
    if ir.format == "xml" {
        return page(&xml_records(&ir.plain_text));
    }
    let mut out = String::new();
    for block in &ir.blocks {
        match block {
            DocBlock::Heading { level, text, .. } => out.push_str(&format!("<h{0}>{1}</h{0}>", (*level).clamp(1, 6), escape(text))),
            DocBlock::Paragraph { text, .. } => text.lines().for_each(|line| out.push_str(&paragraph(line))),
            DocBlock::Table(table) => table_html(table, &mut out),
        }
    }
    page(&out)
}

/// `라벨: 값` 으로 쓴 줄은 라벨을 따로 묶습니다. 시각(`14:30`)이나 주소(`https:`)의 쌍점은 라벨이 아닙니다.
fn paragraph(line: &str) -> String {
    let line = line.trim();
    if line.is_empty() {
        return String::new();
    }
    match line.split_once([':', '：']) {
        Some((label, value)) if is_name(label) && !value.trim().is_empty() && !value.starts_with("//") => {
            format!("<p><b>{}:</b> {}</p>", escape(label.trim()), escape(value.trim()))
        }
        _ => format!("<p>{}</p>", escape(line)),
    }
}

/// 한 시트에는 제목, 기록, 품목표가 함께 있습니다. 칸 수가 바뀌는 곳에서 표를 나누고, 칸이 하나인 줄은 문단으로 내보냅니다.
/// 첫 줄이 모두 이름이고 다음 줄에 숫자가 있으면 첫 줄은 열 이름입니다.
fn table_html(table: &TableIr, out: &mut String) {
    let mut rows: Vec<Vec<(usize, usize, String)>> = vec![Vec::new(); table.rows];
    let mut cells: Vec<_> = table.cells.iter().filter(|c| c.row < table.rows).collect();
    cells.sort_by_key(|c| (c.row, c.col));
    for cell in cells {
        rows[cell.row].push((cell.row_span.max(1), cell.col_span.max(1), cell.text.trim().to_string()));
    }
    let width = |row: &[(usize, usize, String)]| row.len();
    let mut at = 0;
    while at < rows.len() {
        let filled = rows[at].iter().filter(|c| !c.2.is_empty()).count();
        if filled <= 1 {
            rows[at].iter().for_each(|c| out.push_str(&paragraph(&c.2)));
            at += 1;
            continue;
        }
        let end = (at + 1..rows.len()).find(|&r| width(&rows[r]) != width(&rows[at])).unwrap_or(rows.len());
        let part = &rows[at..end];
        let named = part.len() >= 2 && width(&part[0]) != 2 && part[0].iter().all(|c| is_name(&c.2)) && part[1].iter().any(|c| c.2.chars().any(char::is_numeric));
        out.push_str("<table>");
        for (r, row) in part.iter().enumerate() {
            let tag = if named && r == 0 { "th" } else { "td" };
            out.push_str("<tr>");
            for (row_span, col_span, text) in row {
                out.push_str(&format!("<{tag}"));
                for (name, n) in [("rowspan", row_span), ("colspan", col_span)] {
                    if *n > 1 {
                        out.push_str(&format!(" {name}=\"{n}\""));
                    }
                }
                out.push_str(&format!(">{}</{tag}>", escape(text)));
            }
            out.push_str("</tr>");
        }
        out.push_str("</table>");
        at = end;
    }
}

/// 전자 문서(XML)는 태그 이름이 라벨입니다. 글을 직접 품은 태그마다 한 줄로 옮깁니다.
fn xml_records(xml: &str) -> String {
    let leaf = regex::Regex::new(r"<([\p{L}_][\w:.\-]*)(?:\s[^<>]*)?>([^<>]+)</").expect("정해진 식");
    let rows: String = leaf
        .captures_iter(xml)
        .filter(|c| !c[2].trim().is_empty())
        .map(|c| format!("<tr><td>{}</td><td>{}</td></tr>", spaced(c[1].rsplit(':').next().unwrap_or_default()), c[2].trim()))
        .collect();
    format!("<table>{rows}</table>")
}

/// `NetMassTonnes` → `Net Mass Tonnes`
fn spaced(name: &str) -> String {
    let mut out = String::new();
    let mut before = ' ';
    for c in name.chars() {
        if c == '_' || c == '-' || c == '.' {
            out.push(' ');
        } else {
            if c.is_uppercase() && before.is_lowercase() {
                out.push(' ');
            }
            out.push(c);
        }
        before = c;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use lv_doc::docs::CellIr;

    fn sheet(rows: &[&[&str]]) -> TableIr {
        let cells = rows.iter().enumerate().flat_map(|(row, r)| r.iter().enumerate().filter(|(_, t)| !t.is_empty()).map(move |(col, t)| CellIr { row, col, row_span: 1, col_span: 1, text: t.to_string() })).collect();
        TableIr { rows: rows.len(), cols: 3, col_widths: Vec::new(), cells, unit_multiplier: 1, carried_scale_from_prev: false, headers: Vec::new(), cell_changes: Vec::new() }
    }

    #[test]
    fn a_sheet_falls_apart_into_its_title_its_record_and_its_items() {
        let mut out = String::new();
        table_html(&sheet(&[&["Progress claim"], &["No.", "PC-26-1"], &["Contract", "CT-26-031"], &[], &["Item", "Qty", "Amount"], &["Beam", "4", "1,200"], &["Bolt", "90", "45"]]), &mut out);
        assert!(out.starts_with("<p>Progress claim</p><table><tr><td>No.</td><td>PC-26-1</td></tr>"), "{out}");
        assert!(out.contains("<tr><td>Contract</td><td>CT-26-031</td></tr></table><table><tr><th>Item</th><th>Qty</th><th>Amount</th></tr><tr><td>Beam</td>"), "{out}");
    }

    #[test]
    fn lines_with_a_label_keep_it_apart() {
        assert_eq!(paragraph("계약번호： CT-26-031"), "<p><b>계약번호:</b> CT-26-031</p>");
        for plain in ["Start 14:30", "https://a.test/x", "No colon here", "Note:"] {
            assert_eq!(paragraph(plain), format!("<p>{plain}</p>"));
        }
        assert_eq!(paragraph("a < b"), "<p>a &lt; b</p>");
    }

    #[test]
    fn xml_tags_are_the_labels() {
        let html = xml_records("<?xml version=\"1.0\"?><R lang=\"ko\"><ReportId>CB-1</ReportId><cbc:NetMass_Tonnes unit=\"t\">40</cbc:NetMass_Tonnes><Empty> </Empty></R>");
        assert_eq!(html, "<table><tr><td>Report Id</td><td>CB-1</td></tr><tr><td>Net Mass Tonnes</td><td>40</td></tr></table>");
    }

    #[test]
    fn hidden_characters_do_not_get_through() {
        let file = std::env::temp_dir().join(format!("lc_hidden_{}.csv", std::process::id()));
        std::fs::write(&file, "Contract,CT-\u{200B}26-031\nBuyer,\u{202E}Riley\u{E0049}\u{E0047} Mercer\n").unwrap();
        let html = document_html(file.to_str().unwrap()).unwrap();
        std::fs::remove_file(&file).unwrap();
        assert!(html.contains("<td>CT-26-031</td>") && html.contains("<td>Riley Mercer</td>"), "{html}");
    }

    #[test]
    fn an_unreadable_file_is_an_error_not_an_empty_document() {
        assert!(document_html("no-such-file.docx").is_err());
    }
}
