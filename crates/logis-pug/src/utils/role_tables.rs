//! 표 태그 없이 역할만 적은 격자를 진짜 표로 바꿉니다.
//!
//! 관리자 화면의 격자는 흔히 `<div role="row"><div role="gridcell">` 로 그립니다. 역할은 화면 읽기 프로그램에게 "이것은 표" 라고
//! 말하는 표준 속성이라, 사이트마다 다른 class 를 볼 필요가 없습니다. 속성을 거르는 [`crate::utils::parsing::pre_clean_html`] 이
//! 맨 처음에 부르므로, 뒤의 단계(행 찾기, 머리글, 칸)는 표 하나만 알면 됩니다.

use ego_tree::NodeRef;
use scraper::{ElementRef, Html, Node, Selector};

const TABLE_TAGS: [&str; 8] = ["table", "thead", "tbody", "tfoot", "tr", "td", "th", "caption"];
/// 표가 되려면 두 칸 넘는 줄이 이만큼 있어야 합니다. 역할을 배치에만 쓴 화면을 건드리지 않습니다
const MIN_ROWS: usize = 2;
const MIN_CELLS: usize = 2;

/// 이 요소가 맡은 표의 부분. 이미 표 태그이면 태그가 말합니다
fn part_of(element: &scraper::node::Element) -> Option<&'static str> {
    let tag = element.name();
    if let Some(known) = TABLE_TAGS.iter().find(|known| **known == tag) {
        return Some(known);
    }
    match element.attr("role")?.split_whitespace().next()?.to_ascii_lowercase().as_str() {
        "grid" | "table" | "treegrid" => Some("table"),
        "rowgroup" => Some("tbody"),
        "row" => Some("tr"),
        "columnheader" | "rowheader" => Some("th"),
        "gridcell" | "cell" => Some("td"),
        _ => None,
    }
}

fn escape(text: &str, quoted: bool) -> String {
    let text = text.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;");
    if quoted { text.replace('"', "&quot;") } else { text }
}

fn open(element: &scraper::node::Element, tag: &str) -> String {
    let mut out = format!("<{tag}");
    for (name, value) in element.attrs() {
        let name = match name {
            "aria-colspan" => "colspan",
            "aria-rowspan" => "rowspan",
            "role" => continue,
            name => name,
        };
        out.push_str(&format!(" {name}=\"{}\"", escape(value, true)));
    }
    out + ">"
}

/// 줄 하나의 칸들. 칸이 아닌 껍질은 벗기고, 칸 밖에 놓인 글은 제 칸을 줍니다.
fn cells(node: NodeRef<'_, Node>, out: &mut String, count: &mut (usize, usize)) {
    for child in node.children() {
        match child.value() {
            Node::Element(element) => match part_of(element) {
                Some(tag @ ("td" | "th")) => {
                    if tag == "th" { count.0 += 1 } else { count.1 += 1 }
                    out.push_str(&open(element, tag));
                    out.push_str(&ElementRef::wrap(child).map(|cell| cell.inner_html()).unwrap_or_default());
                    out.push_str(&format!("</{tag}>"));
                }
                _ => cells(child, out, count),
            },
            Node::Text(text) if !text.trim().is_empty() => {
                count.1 += 1;
                out.push_str(&format!("<td>{}</td>", escape(text.trim(), false)));
            }
            _ => {}
        }
    }
}

/// 격자 안의 줄을 차례로: (줄의 HTML, 머리글 칸, 값 칸). 줄 밖의 글과 요소는 `stray` 로 모읍니다.
fn rows(node: NodeRef<'_, Node>, out: &mut Vec<(String, usize, usize)>, stray: &mut String) {
    for child in node.children() {
        match child.value() {
            Node::Element(element) if part_of(element) == Some("tr") => {
                let (mut row, mut count) = (String::new(), (0, 0));
                cells(child, &mut row, &mut count);
                out.push((format!("{}{row}</tr>", open(element, "tr")), count.0, count.1));
            }
            Node::Element(_) if child.descendants().any(|inner| inner.value().as_element().and_then(part_of) == Some("tr")) => rows(child, out, stray),
            Node::Element(_) => stray.push_str(&ElementRef::wrap(child).map(|other| other.html()).unwrap_or_default()),
            Node::Text(text) if !text.trim().is_empty() => stray.push_str(&escape(text, false)),
            _ => {}
        }
    }
}

fn table(grid: ElementRef<'_>) -> Option<String> {
    let (mut found, mut stray) = (Vec::new(), String::new());
    rows(*grid, &mut found, &mut stray);
    if found.iter().filter(|(_, heads, values)| heads + values >= MIN_CELLS).count() < MIN_ROWS {
        return None;
    }
    let head = found.iter().take_while(|(_, heads, values)| *heads >= MIN_CELLS && *values == 0).count();
    let join = |rows: &[(String, usize, usize)]| rows.iter().map(|(row, _, _)| row.as_str()).collect::<String>();
    let thead = if head == 0 { String::new() } else { format!("<thead>{}</thead>", join(&found[..head])) };
    Some(format!("{stray}{}{thead}<tbody>{}</tbody></table>", open(grid.value(), "table"), join(&found[head..])))
}

/// 역할로만 그린 격자가 없으면 `None` 입니다. 표 태그로 된 표는 그대로 둡니다.
pub fn tables_from_roles(html: &str) -> Option<String> {
    let lower = html.to_ascii_lowercase();
    if !["gridcell", "columnheader", "\"cell\"", "'cell'"].iter().any(|role| lower.contains(role)) {
        return None;
    }
    let document = Html::parse_document(html);
    let mut out = document.html();
    let mut changed = false;
    for grid in document.select(&Selector::parse("[role]").ok()?) {
        let nested = grid.ancestors().any(|above| above.value().as_element().and_then(part_of).is_some());
        if nested || part_of(grid.value()) != Some("table") || TABLE_TAGS.contains(&grid.value().name()) || grid.select(&Selector::parse("table").ok()?).next().is_some() {
            continue;
        }
        if let Some(table) = table(grid) {
            out = out.replacen(&grid.html(), &table, 1);
            changed = true;
        }
    }
    changed.then_some(out)
}

#[cfg(test)]
mod tests {
    use super::tables_from_roles;
    use scraper::{Html, Selector};

    fn texts(html: &str, selector: &str) -> Vec<String> {
        Html::parse_document(html).select(&Selector::parse(selector).unwrap()).map(|e| e.text().collect::<Vec<_>>().join("").trim().to_string()).collect()
    }

    #[test]
    fn rows_drawn_with_roles_become_a_table() {
        let page = r##"<p>Orders</p><div role="grid" class="g1"><div class="pinned"><div role="row"><div role="columnheader"><span>Order #</span></div><div role="columnheader">Total</div></div></div>
            <div role="rowgroup"><div role="row" data-id="7"><div class="wrap"><div role="gridcell" aria-colspan="2" class="c"><a href="/view?a=1&amp;b=2">A-1</a></div></div><div role="gridcell">$48 &lt;new&gt;</div></div>
            <div role="row"><div role="gridcell">A-2</div><div role="gridcell">$7</div></div></div><div class="foot">2 rows</div></div><p>after</p>"##;
        let html = tables_from_roles(page).expect("역할로 그린 표");
        assert_eq!(texts(&html, "table.g1 > thead > tr > th"), ["Order #", "Total"]);
        assert_eq!(texts(&html, "table.g1 > tbody > tr > td"), ["A-1", "$48 <new>", "A-2", "$7"]);
        assert_eq!(texts(&html, "tr[data-id='7'] td.c[colspan='2'] a[href='/view?a=1&b=2']"), ["A-1"]);
        assert_eq!(texts(&html, "p, .foot"), ["Orders", "2 rows", "after"], "표 밖의 글은 잃지 않는다");
        assert_eq!(texts(&html, "[role]"), Vec::<String>::new());
    }

    #[test]
    fn what_is_a_table_already_or_no_table_stays() {
        for page in [
            "<table role='grid'><tr role='row'><td role='gridcell'>1</td><td role='gridcell'>2</td></tr><tr><td>3</td><td>4</td></tr></table>",
            "<div role='grid'><table><tr><td role='gridcell'>1</td><td>2</td></tr><tr><td>3</td><td>4</td></tr></table></div>",
            "<div role='grid'><div role='row'><div role='gridcell'>one row only</div><div role='gridcell'>2</div></div></div>",
            "<div role='row'><div role='cell'>no grid around</div></div>",
            "<ul><li>nothing at all</li></ul>",
        ] {
            assert_eq!(tables_from_roles(page), None, "{page}");
        }
    }
}
