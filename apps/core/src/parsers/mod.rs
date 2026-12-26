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
    match read(path) {
        Some(ir) => Ok(ir_html(&ir)),
        None => Ok(lines_html(&extract_document_text(path)?)),
    }
}

/// 무역 서류를 쪽마다 한 장의 HTML 로 읽습니다. 한 파일에 서식 여러 장이 쪽마다 들어 있습니다(송장 1쪽, 포장명세서 2쪽 …).
/// 쪽이 없는 형식은 한 장입니다. 글이 없는 쪽은 빈 글로 자리를 지킵니다.
///
/// 글 한 줄은 표의 한 줄이 됩니다: `라벨: 값` 은 두 칸, 다른 글은 한 칸. 무역의 길은 화면의 글을 짧게 줄인 꼴로 보는데, 그 꼴은 한 문단에
/// 든 라벨과 값을 합쳐 버리지만 표의 칸은 합치지 않습니다.
pub fn document_pages_html(path: &str) -> anyhow::Result<Vec<String>> {
    match read(path) {
        Some(ir) if ir.format == "xml" => Ok(vec![page(&xml_records(&ir.plain_text))]),
        Some(ir) => Ok(ir.pages().into_iter().map(rows_html).collect()),
        None => Ok(extract_document_pages(path)?.iter().map(|text| if text.trim().is_empty() { String::new() } else { page(&format!("<table>{}</table>", text.lines().map(row).collect::<String>())) }).collect()),
    }
}

fn rows_html(blocks: &[DocBlock]) -> String {
    let (mut out, mut rows) = (String::new(), String::new());
    let close = |rows: &mut String, out: &mut String| {
        if !rows.is_empty() {
            out.push_str(&format!("<table>{}</table>", std::mem::take(rows)));
        }
    };
    for block in blocks {
        match block {
            DocBlock::Heading { text, .. } | DocBlock::Paragraph { text, .. } => text.lines().for_each(|line| rows.push_str(&row(line))),
            DocBlock::Table(table) => {
                close(&mut rows, &mut out);
                table_html(table, &mut out, |line| format!("<table>{}</table>", row(line)));
            }
        }
    }
    close(&mut rows, &mut out);
    if out.is_empty() { out } else { page(&out) }
}

/// 서류의 한 줄: 쌍점이나 넓은 빈칸으로 라벨과 값을 나눈 줄은 두 칸입니다. 시각(`14:30`)과 주소(`https:`)의 쌍점은 나누는 것이 아닙니다.
fn row(line: &str) -> String {
    fn is_label(text: &str) -> bool {
        let text = text.trim();
        let (digits, letters) = (text.chars().filter(char::is_ascii_digit).count(), text.chars().filter(|c| c.is_alphanumeric()).count());
        !text.is_empty() && text.chars().count() <= NAME_MAX_CHARS && text.chars().any(char::is_alphabetic) && digits * 2 < letters.max(1)
    }
    let line = line.trim();
    if line.is_empty() {
        return String::new();
    }
    let digit = |c: Option<char>| c.is_some_and(|c| c.is_ascii_digit());
    let at_a_colon = line.match_indices([':', '：']).find_map(|(at, colon)| {
        let (label, value) = (&line[..at], &line[at + colon.len()..]);
        let part_of_a_value = value.starts_with("//") || digit(label.chars().last()) && digit(value.chars().next());
        (!part_of_a_value && is_label(label)).then_some((label, value))
    });
    let at_a_gap = || {
        let gap = regex::Regex::new(r"\t| {2,}").expect("정해진 식");
        let found = gap.find_iter(line).find(|gap| is_label(&line[..gap.start()]) && !line[gap.end()..].trim().is_empty());
        found.map(|gap| (&line[..gap.start()], &line[gap.end()..]))
    };
    match at_a_colon.or_else(at_a_gap).filter(|(_, value)| !value.trim().is_empty()) {
        Some((label, value)) => format!("<tr><th scope=\"row\">{}</th><td>{}</td></tr>", escape(label.trim()), escape(value.trim())),
        None => format!("<tr><td colspan=\"2\">{}</td></tr>", escape(line)),
    }
}

/// louis-vision 이 읽은 문서. 구조도 글도 얻지 못하면 None
fn read(path: &str) -> Option<DocIr> {
    let file = std::path::Path::new(path);
    let ext = file.extension().and_then(|e| e.to_str()).unwrap_or_default();
    let ir = std::fs::read(file).ok().and_then(|bytes| parse_docs_bytes(ext, &bytes).ok())?;
    (!ir.plain_text.trim().is_empty()).then(|| sanitize_doc_ir(ir, Vec::new()).doc)
}

fn lines_html(text: &str) -> String {
    page(&text.lines().map(|line| format!("<div>{}</div>", escape(line))).collect::<String>())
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
    !text.is_empty() && text.chars().count() <= NAME_MAX_CHARS && !text.chars().any(crate::utils::ai_utils::is_count_digit)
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
            DocBlock::Table(table) => table_html(table, &mut out, paragraph),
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

/// 한 시트에는 제목, 기록, 품목표가 함께 있습니다. 칸 수가 바뀌는 곳에서 표를 나누고, 칸이 하나인 줄은 `line` 이 글 한 줄로 옮깁니다.
/// 첫 줄이 모두 이름이고 다음 줄에 숫자가 있으면 첫 줄은 열 이름입니다.
fn table_html(table: &TableIr, out: &mut String, line: impl Fn(&str) -> String) {
    let mut rows: Vec<Vec<(usize, usize, String)>> = vec![Vec::new(); table.rows];
    let mut cells: Vec<_> = table.cells.iter().filter(|c| c.row < table.rows).collect();
    cells.sort_by_key(|c| (c.row, c.col));
    for cell in cells {
        rows[cell.row].push((cell.row_span.max(1), cell.col_span.max(1), cell.text.trim().to_string()));
    }
    // "Shipper    : ACME Co., Ltd." with its colons in one line below the other: the colon belongs to the label, whether the cells were cut before it or on
    // both sides of it. Left with the value it was saved with it, and a column of colons made a table of the form
    for row in rows.iter_mut() {
        for c in (1..row.len()).rev() {
            let Some(value) = row[c].2.strip_prefix([':', '：']).map(|value| value.trim().to_string()) else { continue };
            if !is_name(&row[c - 1].2) || row[c - 1].2.ends_with([':', '：']) { continue }
            row[c - 1].2.push(':');
            if value.is_empty() { row.remove(c); } else { row[c].2 = value; }
        }
    }
    let width = |row: &[(usize, usize, String)]| row.len();
    let mut at = 0;
    while at < rows.len() {
        let filled = rows[at].iter().filter(|c| !c.2.is_empty()).count();
        if filled <= 1 {
            rows[at].iter().for_each(|c| out.push_str(&line(&c.2)));
            at += 1;
            continue;
        }
        let end = (at + 1..rows.len()).find(|&r| width(&rows[r]) != width(&rows[at])).unwrap_or(rows.len());
        let part = &rows[at..end];
        // 쌍점으로 끝나는 칸은 스스로 라벨이라고 말합니다. 되풀이로 알 수 없는 한두 줄짜리 표("Name:  Oak Ltd." / "Address:  1 Dock Rd")에서는 그것이 라벨을
        // 알려 줍니다. 세 줄부터는 되풀이가 말해 주고, 쌍점 없는 라벨이 섞인 표에서 몇 줄만 라벨이라 하면 나머지를 잃습니다
        // (값의 자리도 쌍점으로 끝나면 나란한 두 제목입니다: "Shipper:  Consignee:")
        let colon = |cell: &(usize, usize, String)| cell.2.ends_with([':', '：']);
        let labelled = |row: &[(usize, usize, String)]| matches!(row.len(), 2 | 4) && row.chunks(2).all(|pair| colon(&pair[0]) && pair[0].2.chars().count() <= NAME_MAX_CHARS && !colon(&pair[1]));
        let says_so = part.len() < 3 && part.iter().all(|row| labelled(row));
        let named = !says_so && part.len() >= 2 && width(&part[0]) != 2 && part[0].iter().all(|c| is_name(&c.2)) && part[1].iter().any(|c| c.2.chars().any(char::is_numeric));
        out.push_str("<table>");
        for (r, row) in part.iter().enumerate() {
            out.push_str("<tr>");
            for (c, (row_span, col_span, text)) in row.iter().enumerate() {
                let label = says_so && c % 2 == 0;
                let text = if label { text.trim_end_matches([':', '：']).trim() } else { text.as_str() };
                let tag = if named && r == 0 || label { "th" } else { "td" };
                out.push_str(&format!("<{tag}{}", if label { " scope=\"row\"" } else { "" }));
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
        table_html(&sheet(&[&["Progress claim"], &["No.", "PC-26-1"], &["Contract", "CT-26-031"], &[], &["Item", "Qty", "Amount"], &["Beam", "4", "1,200"], &["Bolt", "90", "45"]]), &mut out, paragraph);
        assert!(out.starts_with("<p>Progress claim</p><table><tr><td>No.</td><td>PC-26-1</td></tr>"), "{out}");
        assert!(out.contains("<tr><td>Contract</td><td>CT-26-031</td></tr></table><table><tr><th>Item</th><th>Qty</th><th>Amount</th></tr><tr><td>Beam</td>"), "{out}");
        // 쌍점이 값에 붙었거나 제 칸을 가져도 라벨의 것입니다
        for cut in [&[&["Shipper", ": ACME Co., Ltd."][..], &["Vessel", ": MSC ANNA"]][..], &[&["Shipper", ":", "ACME Co., Ltd."], &["Vessel", ":", "MSC ANNA"]]] {
            let mut out = String::new();
            table_html(&sheet(cut), &mut out, row);
            assert_eq!(out, "<table><tr><th scope=\"row\">Shipper</th><td>ACME Co., Ltd.</td></tr><tr><th scope=\"row\">Vessel</th><td>MSC ANNA</td></tr></table>");
        }
        // 두 줄뿐이면 되풀이로는 라벨인지 알 수 없습니다. 쌍점이 말해 줍니다
        let mut out = String::new();
        table_html(&sheet(&[&["Shipper:"], &["Name:", "Oak Ltd."], &["Address:", "1 Dock Rd"]]), &mut out, row);
        assert!(out.contains("<th scope=\"row\">Name</th><td>Oak Ltd.</td>"), "{out}");
        let pug = crate::parsing::convert_to_clean_pug(&crate::parsing::pre_clean_html(&page(&out)), crate::parsing::PugMode::ListMode, None);
        let pairs = crate::utils::ai_utils::collect_record_pairs(&pug.lines().collect::<Vec<_>>());
        assert_eq!(pairs.iter().map(|p| (p.label.as_str(), p.value.as_str())).collect::<Vec<_>>(), [("Name", "Oak Ltd."), ("Address", "1 Dock Rd")]);
        let mut out = String::new();
        table_html(&sheet(&[&["Date:", "2026-06-07"], &["Currency", "EUR"], &["Incoterms:", "FOB"]]), &mut out, row);
        assert!(!out.contains("<th"), "라벨 하나에 쌍점이 없는 세 줄은 되풀이로 압니다: {out}");
        // 두 당사자가 나란히 있는 양식: 제목 줄은 한 쌍이 아니고, 이름 줄은 열 이름이 아닙니다
        let mut out = String::new();
        let mut form = sheet(&[&["Shipper:", "Consignee:"], &["Name:", "Oak Ltd.", "Name:", "Elm GmbH"], &["Address:", "1 Dock Rd", "Address:", "Hafenstr. 2"]]);
        form.cols = 4;
        table_html(&form, &mut out, row);
        assert!(out.contains("<td>Shipper:</td><td>Consignee:</td>") && !out.contains("<th scope=\"row\">Shipper"), "{out}");
        assert!(out.contains("<th scope=\"row\">Name</th><td>Elm GmbH</td>") && !out.contains("<th>"), "{out}");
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
    fn a_line_of_a_paper_is_a_row_with_the_label_in_a_cell_of_its_own() {
        assert_eq!(row("荷送人・輸出者： 株式会社ひなた工房"), "<tr><th scope=\"row\">荷送人・輸出者</th><td>株式会社ひなた工房</td></tr>");
        assert_eq!(row("Port of loading    Felixstowe"), "<tr><th scope=\"row\">Port of loading</th><td>Felixstowe</td></tr>");
        assert_eq!(row("Pickup: 14:30"), "<tr><th scope=\"row\">Pickup</th><td>14:30</td></tr>");
        for whole in ["Consignee:", "[ Item 1 ]", "Start 14:30", "https://a.test/x", "2026-06-07: 12"] {
            assert_eq!(row(whole), format!("<tr><td colspan=\"2\">{whole}</td></tr>"));
        }
        assert_eq!(row("  "), "");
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

    /// "Data:" 는 이탈리아어와 포르투갈어 서류의 날짜 라벨입니다. 위험한 주소(`data:text/html,…`)로 알고 지우면 날짜를 잃습니다
    #[test]
    fn the_date_of_an_italian_paper_gets_through_and_a_dangerous_address_does_not() {
        let file = std::env::temp_dir().join(format!("lc_data_{}.html", std::process::id()));
        std::fs::write(&file, "<html><body><p>Data: 15/09/2026</p><p>Valuta: EUR</p><p>open data:text/html,hi</p></body></html>").unwrap();
        let (html, pages) = (document_html(file.to_str().unwrap()).unwrap(), document_pages_html(file.to_str().unwrap()).unwrap());
        std::fs::remove_file(&file).unwrap();
        assert!(html.contains("<b>Data:</b> 15/09/2026") && !html.contains("data:text"), "{html}");
        assert!(pages[0].contains("<th scope=\"row\">Data</th><td>15/09/2026</td>") && !pages[0].contains("data:text"), "{pages:?}");
    }

    #[test]
    fn an_unreadable_file_is_an_error_not_an_empty_document() {
        assert!(document_html("no-such-file.docx").is_err());
    }
}
