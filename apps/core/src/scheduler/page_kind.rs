//! 화면이 어느 유형의 기록인지를 라벨에게 묻습니다.
//!
//! 글의 분위기로 유형을 정하면 이벤트 목록이 상품이나 배송이 되기 쉽습니다. 그런데 라벨은 이미 답을 압니다: "시작일 · 종료일 · 상태" 는
//! 배송 기록의 필드로는 설명되지 않습니다. 유형마다 라벨 하나에 필드 하나씩 짝지어 보고, 가장 잘 설명하는 유형을 고릅니다.
//! 라벨만으로 가릴 수 없는 유형(쿠폰과 이벤트는 필드가 같습니다)은 글의 점수가 가립니다.
use super::label_table::{columns_from_labels, explained, list_columns, row_links, ListColumn};
use super::list_census::{self, StructuralLayout};
use crate::model::LogisModel;
pub use crate::utils::link_kind::KINDS;
use crate::utils::link_kind::{kind_of_lines, kind_of_url};
use crate::utils::ai_utils::{detect_field_format, FieldFormat};
use crate::utils::main_content::without_named_frame;
use crate::utils::parsing::{self, PugMode};
use crate::utils::pug_utils::{parse_pug_grid, HeaderGrid};

/// 제 링크를 가진 행이 이만큼이면 가게의 기록 목록입니다
pub const MIN_LINKED_ROWS: usize = 3;
/// 라벨이 이보다 적으면 묻지 않습니다
const MIN_LABELS: usize = 3;
/// 가장 잘 설명하는 유형보다 이만큼 못 미치는 데까지는 라벨만으로 가리지 않습니다
const NEAR: f32 = 0.12;

/// 구조만 보고 찾은 목록: 행의 셀렉터, 행마다의 줄, 행마다 그 안의 주소
fn list_of(html: &str, url: &str, document: &scraper::Html) -> Option<(String, Vec<String>, Vec<String>)> {
    let census = list_census::run(html);
    if census.layout_evidence().verdict == StructuralLayout::Detail {
        return None;
    }
    census.groups.iter().filter(|group| group.structural_grade()).find_map(|group| {
        let rows = parsing::split_doc_to_pug_list_advanced(document, &group.item_selector, PugMode::ListMode, None, Some(url));
        // 한 기록이 두 줄인 표에서는 셀렉터가 모든 줄을 가리켜 정확하지 않다. 나누면서 합친 뒤의 수가 기록의 수와 같으면 그 목록이다
        (group.exact || rows.len() == group.members).then(|| {
            let links = rows.iter().map(|row| row_links(row)).collect();
            (group.item_selector.clone(), rows, links)
        })
    })
}

/// 다른 행에는 없는 제 링크를 가진 행의 수. 가게의 기록 목록은 행마다 제 화면으로 가지만, 무역 서식의 품목 줄은 그렇지 않습니다.
pub fn rows_with_own_link(html: &str, url: &str) -> usize {
    let document = scraper::Html::parse_document(html);
    let links = list_of(html, url, &document).map(|(_, _, links)| links).unwrap_or_default();
    let mut seen: std::collections::HashMap<&str, usize> = std::collections::HashMap::new();
    for row in &links {
        for link in row.split(' ').collect::<std::collections::HashSet<_>>() {
            *seen.entry(link).or_default() += 1;
        }
    }
    links.iter().filter(|row| row.split(' ').any(|link| !link.is_empty() && seen[link] == 1)).count()
}

/// 화면에 적힌 라벨과 그 값들. 목록이면 열이고, 상세 화면이면 라벨마다 한 열입니다. 유형을 알기 전이라 구조만 봅니다.
/// `raw`: 다듬기 전의 쪽. 곁단이라고 밝히는 말(`role`)은 다듬으면 사라지므로, 상세 화면의 틀은 여기서 벗깁니다.
pub fn page_columns(html: &str, raw: &str, url: &str) -> Vec<ListColumn> {
    let document = scraper::Html::parse_document(html);
    if let Some((selector, rows, links)) = list_of(html, url, &document) {
        let header = HeaderGrid::new(parse_pug_grid(&header_lines(&document, html, &selector)));
        let grids: Vec<_> = rows.iter().map(|row| parse_pug_grid(&row.lines().map(str::to_string).collect::<Vec<_>>())).collect();
        let crossed = grids.iter().filter(|cells| header.interleaved_with(cells)).count();
        let columns = list_columns(&header, &grids, &rows, crossed * 2 > rows.len());
        return if columns.is_empty() { columns_from_labels(&rows, &links).0 } else { columns };
    }
    let page = parsing::convert_to_clean_pug(&parsing::pre_clean_html(&without_named_frame(raw)), PugMode::DetailMode, Some(&url.to_string()));
    let mut columns = columns_from_labels(&[page], &[]).0;
    // 이벤트 화면 안의 "관련 상품" 표는 상품의 라벨을 갖고 있습니다. 기록 자신의 라벨이 넉넉하면 그것만 봅니다
    if columns.iter().filter(|column| !column.in_grid).count() >= MIN_LABELS {
        columns.retain(|column| !column.in_grid);
    }
    columns
}

/// 이 유형의 화면이 보여 줄 수 있는 필드. 앱이 스스로 짓는 요약은 화면에 없습니다
fn shown_fields(kind: &str, url: &str, doc_lang: &str) -> Vec<(String, String, String, String)> {
    let mut fields = parsing::get_list_schema_fields(kind, url, doc_lang);
    let more = parsing::get_detail_schema_fields(kind, url, doc_lang).into_iter().filter(|(name, _, _, _)| !fields.iter().any(|(listed, _, _, _)| listed == name)).collect::<Vec<_>>();
    fields.extend(more);
    fields.retain(|(name, _, _, _)| detect_field_format(name) != FieldFormat::Synthesis);
    fields
}

/// `kind` 와 필드가 똑같은 유형들, 자신까지. 유형마다 필드를 적은 순서는 다를 수 있습니다
fn twins_of(kind: &str, names: &[Vec<String>]) -> Vec<&'static str> {
    let fields = |k: usize| names[k].iter().collect::<std::collections::BTreeSet<_>>();
    let own = KINDS.iter().position(|known| *known == kind).map(fields);
    (0..KINDS.len()).filter(|&k| Some(fields(k)) == own).map(|k| KINDS[k]).collect()
}

/// 필드가 똑같은 유형들(쿠폰과 이벤트) 가운데 주소가 말하는 것. 상세 화면은 제 주소가, 목록은 행마다의 첫 링크가 말합니다
fn named_by_link(twins: &[&str], html: &str, url: &str) -> Option<&'static str> {
    let document = scraper::Html::parse_document(html);
    let Some((_, rows, _)) = list_of(html, url, &document) else { return kind_of_url(url).filter(|kind| twins.contains(kind)) };
    let first = |row: &String| row.lines().find_map(|line| kind_of_lines(&[line]).filter(|kind| twins.contains(kind)));
    let said: Vec<&'static str> = rows.iter().filter_map(first).collect();
    KINDS.into_iter().find(|kind| said.iter().filter(|other| *other == kind).count() * 2 > rows.len())
}

fn header_lines(document: &scraper::Html, html: &str, rows: &str) -> Vec<String> {
    let head = super::derive_thead_selector(html, rows).and_then(|(head, _)| scraper::Selector::parse(&head).ok());
    let mut pug = String::new();
    if let Some(node) = head.and_then(|head| document.select(&head).next()) {
        parsing::generate_pug_lines((*node).into(), 0, &mut pug, &PugMode::TheadMode, &mut None);
    }
    pug.trim().lines().map(str::to_string).collect()
}

/// 라벨만으로 가려지지 않는 유형들. 가장 잘 설명하는 것부터
fn candidates(scores: &[f32]) -> Vec<usize> {
    let best = scores.iter().copied().fold(0.0, f32::max);
    let mut near: Vec<usize> = (0..scores.len()).filter(|&k| scores[k] > 0.0 && scores[k] >= best * (1.0 - NEAR)).collect();
    near.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
    near
}

/// 라벨이 말하는 유형. `known` 은 지금 아는 유형(글로 정했거나 기억한 것), `by_text` 는 글의 점수입니다. 라벨이 `known` 을 부정하지 않으면
/// 그대로 두고, 부정하면 라벨이 남긴 후보 가운데 글의 점수가 높은 것을 고릅니다. 둘째 값은 기록에 남길 말입니다.
fn settle(known: &str, scores: &[f32], by_text: &[(String, f32)]) -> (String, bool) {
    let near = candidates(scores);
    if near.is_empty() || near.iter().any(|&k| KINDS[k] == known) {
        return (known.to_string(), false);
    }
    let text = |kind: &str| by_text.iter().find(|(name, _)| name == kind).map_or(0.0, |(_, score)| *score);
    let mut best = near[0];
    for &kind in &near[1..] {
        if text(KINDS[kind]) > text(KINDS[best]) {
            best = kind;
        }
    }
    (KINDS[best].to_string(), true)
}

/// 라벨이 `known` 을 부정하면 바로잡은 유형을, 아니면 `known` 을 냅니다.
pub async fn kind_by_labels(model: &LogisModel, html: &str, raw: &str, url: &str, doc_lang: &str, known: &str, by_text: &[(String, f32)], emit: &(dyn Fn(&str) + Send + Sync)) -> String {
    let columns = page_columns(html, raw, url);
    if columns.len() < MIN_LABELS || !(known.is_empty() || KINDS.contains(&known)) {
        return known.to_string();
    }
    let mut scores = Vec::with_capacity(KINDS.len());
    let mut names: Vec<Vec<String>> = Vec::with_capacity(KINDS.len());
    for kind in KINDS {
        let fields = shown_fields(kind, url, doc_lang);
        scores.push(explained(model, &columns, &fields, doc_lang, kind).await);
        names.push(fields.into_iter().map(|(name, _, _, _)| name).collect());
    }
    let (mut kind, mut changed) = settle(known, &scores, by_text);
    let twins = twins_of(&kind, &names);
    if let Some(named) = named_by_link(&twins, html, url).filter(|named| twins.len() > 1 && *named != kind) {
        (kind, changed) = (named.to_string(), true);
    }
    emit(&format!(
        "  🏷️ [PAGE TYPE BY LABELS] 라벨 {}개 | {} | {}",
        columns.len(),
        KINDS.iter().zip(&scores).map(|(kind, score)| format!("{} {:.3}", kind, score)).collect::<Vec<_>>().join(", "),
        if changed { format!("'{}' 로는 설명되지 않아 '{}' 로 바로잡습니다", known, kind) } else { format!("'{}' 그대로", known) }
    ));
    kind
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn labels_and_values_of_any_page_come_as_columns() {
        let names = |html: &str| page_columns(html, html, "https://a.test/x").iter().map(|c| format!("{}={}", c.header, c.values.join(","))).collect::<Vec<_>>();
        let rows = "<tr><td>EV1</td><td>Spring</td><td>2026-03-01</td><td>Open</td></tr><tr><td>EV2</td><td>Summer</td><td>2026-06-01</td><td>Ended</td></tr><tr><td>EV3</td><td>Harvest</td><td>2026-09-01</td><td>Open</td></tr>";
        let list = format!("<html><body><nav><a>Home</a></nav><main><table class='t'><thead><tr><th>ID</th><th>Campaign</th><th>Starts</th><th>Status</th></tr></thead><tbody>{rows}</tbody></table></main></body></html>");
        assert_eq!(names(&list), ["ID=EV1,EV2,EV3", "Campaign=Spring,Summer,Harvest", "Starts=2026-03-01,2026-06-01,2026-09-01", "Status=Open,Ended,Open"]);
        let page = "<html><body><main><h2>Campaign</h2><dl><dt>Name</dt><dd>Spring</dd><dt>Starts</dt><dd>2026-03-01</dd><dt>Status</dt><dd>Open</dd><dt>Type</dt><dd>Draw</dd></dl></main></body></html>";
        assert_eq!(names(page), ["Name=Spring", "Starts=2026-03-01", "Status=Open", "Type=Draw"]);
    }

    #[test]
    fn a_record_of_two_lines_gives_the_labels_of_both() {
        let head = "<thead><tr><th rowspan='2'>No</th><th>Order no.</th><th>Ordered</th><th>State</th><th>Buyer</th></tr><tr><th>Paid</th><th>Postage</th><th>Method</th><th>Parcel no.</th></tr></thead>";
        let rows: String = (1..7).map(|i| format!("<tr class='list{0}'><td rowspan='2'>{i}</td><td><a href='/admin/order/view?od_id=2026-{i}'>2026-{i}</a></td><td>2026-0{i}-01</td><td>Paid</td><td>Ann {i}</td></tr><tr class='list{0}'><td>{i}9.50</td><td>0.00</td><td>Card</td><td>PX{i}77</td></tr>", i % 2)).collect();
        let list = format!("<html><body><main><table id='orders'>{head}<tbody>{rows}</tbody></table></main></body></html>");
        let columns = page_columns(&list, &list, "https://a.test/admin/order/list");
        let value = |label: &str| columns.iter().find(|c| c.header == label).map(|c| c.values[1].as_str());
        assert_eq!((value("Buyer"), value("Paid"), value("Parcel no.")), (Some("Ann 2"), Some("29.50"), Some("PX277")), "{:?}", columns.iter().map(|c| &c.header).collect::<Vec<_>>());
        assert_eq!(rows_with_own_link(&list, "https://a.test/admin/order/list"), 6);
    }

    #[test]
    fn the_address_tells_two_kinds_with_the_same_fields_apart() {
        let row = |i: usize| format!("<tr><td><a href='/admin/event/view?ev_id=ev{i}'>EV{i}</a></td><td>Walk {i}</td><td>2026-0{i}-01</td><td><a href='/admin/coupon/view?cp_id=cp{i}'>Nur in der App</a></td></tr>");
        let list = format!("<html><body><main><table><thead><tr><th>ID</th><th>Aktion</th><th>Beginn</th><th>Gutschein</th></tr></thead><tbody>{}</tbody></table></main></body></html>", (1..6).map(row).collect::<String>());
        assert_eq!(named_by_link(&["coupon", "event"], &list, "https://a.test/list?x=1"), Some("event"), "행의 첫 링크가 제 기록이고, 쿠폰은 연결이다");
        assert_eq!(named_by_link(&["order"], &list, "https://a.test/list"), None);
        let page = "<html><body><main><dl><dt>Name</dt><dd>Spring</dd></dl></main></body></html>";
        assert_eq!(named_by_link(&["coupon", "event"], page, "https://a.test/admin/coupon/view?cp_id=cp7"), Some("coupon"));
        assert_eq!(named_by_link(&["coupon", "event"], page, "https://a.test/7"), None);
        // 순서가 달라도 같은 필드다. 사전이 바뀌어 둘이 달라지면 이 시험이 먼저 안다
        let names: Vec<Vec<String>> = KINDS.iter().map(|kind| shown_fields(kind, "https://a.test", "de").into_iter().map(|(name, _, _, _)| name).collect()).collect();
        assert_eq!(twins_of("event", &names), ["coupon", "event"]);
        assert_eq!(twins_of("order", &names), ["order"]);
    }

    #[test]
    fn a_table_inside_the_page_does_not_name_the_page() {
        let goods: String = (1..6).map(|i| format!("<tr><td><a href='/admin/goods/edit?it_id=it{i}'>IT{i}</a></td><td>Kettle {i}</td><td>{i}8.00</td></tr>")).collect();
        let page = format!("<html><body><main><dl><dt>ID</dt><dd>EV7</dd><dt>Campaign</dt><dd>Spring</dd><dt>Starts</dt><dd>2026-03-01</dd><dt>Ends</dt><dd>2026-03-31</dd><dt>Status</dt><dd>Open</dd><dt>Coupon</dt><dd>App only</dd></dl><table><thead><tr><th>Product ID</th><th>Product</th><th>Price</th></tr></thead><tbody>{goods}</tbody></table></main></body></html>");
        let names: Vec<String> = page_columns(&page, &page, "https://a.test/admin/event/view?ev_id=ev7").into_iter().map(|c| c.header).collect();
        assert_eq!(names, ["ID", "Campaign", "Starts", "Ends", "Status", "Coupon"]);
    }

    #[test]
    fn a_side_box_named_by_its_role_does_not_name_the_page() {
        let labels = |all: &[(&str, &str)]| all.iter().map(|(label, value)| format!("<dt>{label}</dt><dd>{value}</dd>")).collect::<String>();
        let side = labels(&[("Order no.", "2026-1"), ("Buyer", "Ann"), ("Paid", "$9.50"), ("Postage", "$0"), ("Method", "Card")]);
        let page = format!("<html><body><div role='complementary'><dl>{side}</dl></div><div><dl>{}</dl></div></body></html>", labels(&[("Campaign", "Spring"), ("Starts", "2026-03-01"), ("Ends", "2026-03-31")]));
        let names: Vec<String> = page_columns(&parsing::pre_clean_html(&page), &page, "https://a.test/admin/event/view?ev_id=ev7").into_iter().map(|c| c.header).collect();
        assert_eq!(names, ["Campaign", "Starts", "Ends"], "다듬은 쪽에는 role 이 없다");
    }

    #[test]
    fn a_list_of_records_links_every_row_and_a_trade_document_does_not() {
        let page = |rows: &str| format!("<html><body><nav><a href='/a'>Home</a></nav><main><table><thead><tr><th>No.</th><th>Name</th><th>Qty</th><th>Status</th></tr></thead><tbody>{rows}</tbody></table></main></body></html>");
        let rows = |link: fn(usize) -> String| (1..6).map(|i| format!("<tr><td>{}</td><td>Item name {i}</td><td>{i}</td><td>Open</td></tr>", link(i))).collect::<String>();
        assert_eq!(rows_with_own_link(&page(&rows(|i| format!("<a href='/admin/event/view?ev_id=ev{i}'>EV{i}</a>"))), "https://a.test/list"), 5);
        assert_eq!(rows_with_own_link(&page(&rows(|i| format!("A-{i}"))), "https://a.test/pi"), 0);
        assert_eq!(rows_with_own_link(&page(&rows(|i| format!("<a href='/terms'>A-{i}</a>"))), "https://a.test/pi"), 0, "모든 줄이 같은 곳으로 가면 제 링크가 아니다");
    }

    #[test]
    fn the_labels_decide_and_the_text_only_between_what_they_leave() {
        let text = |pairs: &[(&str, f32)]| pairs.iter().map(|(kind, score)| (kind.to_string(), *score)).collect::<Vec<_>>();
        let by_text = text(&[("tracking", 0.69), ("goods", 0.46), ("event", 0.10), ("coupon", 0.09)]);
        // order, goods, tracking, review, coupon, event
        let event = [0.05, 0.08, 0.06, 0.02, 0.20, 0.20];
        assert_eq!(settle("tracking", &event, &by_text), ("event".into(), true), "쿠폰과 이벤트는 라벨이 같아 글이 가린다");
        assert_eq!(settle("coupon", &event, &by_text), ("coupon".into(), false), "라벨이 부정하지 않으면 그대로다");
        assert_eq!(settle("order", &[0.200, 0.1, 0.199, 0.1, 0.0, 0.0], &by_text), ("order".into(), false));
        assert_eq!(settle("goods", &[0.0; 6], &by_text), ("goods".into(), false), "설명하는 유형이 없으면 라벨은 할 말이 없다");
        assert_eq!(settle("", &event, &[]).0, "coupon");
    }
}
