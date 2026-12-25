//! 스케줄러 계층(`logis_app::scheduler`) 검증 (T13–T20)
//!
//! - 엔터티 키(entity_* / relay_*): `entity` 모듈은 private 이라 `scheduler` 의 pub use 재노출로만 접근합니다.
//! - 릴레이 원장(`scheduler::relay_ledger`): DB 가 필요 없는 순수 헬퍼만 다룹니다.
//! - 반복 구조 센서스(`scheduler::list_census`): 고정 HTML 로 그룹 · 점수 · 발췌 · 빈 표 판정을 확인합니다.
//! 기간/상태 헬퍼(iso_of · in_period · status_is_void …)는 private 이라 여기서 다루지 못합니다.
//! `#[ignore = "BUG(Bn): …"]` 테스트는 '의도된 동작' 을 단언하며, 수정 전까지는 실패합니다.

use serde_json::{json, Value};
use logis_app::scheduler::list_census::{self, harvest_titles};
use logis_app::scheduler::relay_ledger::{
    add_delta, bind_tracking_ref, goods_array_refs, mark_relay_bound, placeholder_origin_establishes,
    self_established, settle_relay_keys, BridgeOutcome, StatsDiff,
};
use logis_app::scheduler::{
    entity_bcc, entity_id, entity_index, entity_key_index, entity_seed, normalize_entity_key, relay_seed,
    relay_type_key,
};
use logis_app::utils::canonical::LedgerPrior;
use logis_app::utils::hash::hash_id;

const TEAM: &str = "0xteam000000000000000000000000000000000001";
const TEAM2: &str = "0xteam000000000000000000000000000000000002";

/// thead 1행 + tbody 3행 (4칸) 주문 표
const ORDERS: &str = concat!(
    r#"<html><body><table id="orders"><thead><tr><th>No</th><th>Item</th><th>Qty</th><th>Price</th></tr></thead>"#,
    r#"<tbody><tr><td>1</td><td>Shirt</td><td>2</td><td>10</td></tr>"#,
    r#"<tr><td>2</td><td>Pants</td><td>1</td><td>20</td></tr>"#,
    r#"<tr><td>3</td><td>Hat</td><td>5</td><td>5</td></tr></tbody></table></body></html>"#,
);

// ── T13 엔터티 키 ────────────────────────────────────────────────

#[test]
fn normalize_entity_key_strips_separators_and_folds_case() -> anyhow::Result<()> {
    for (raw, want) in [
        ("bl-5543 2219", "BL55432219"),
        // S 로 시작하는 서식 코드에 숫자 호모글리프 치환(S→5)을 하지 않습니다.
        ("SC-2026-0802", "SC20260802"),
        ("task_1787731795587", "TASK1787731795587"),
        // 순수 숫자열만 호모글리프(전각 숫자 포함)를 접습니다.
        ("１２３-４５６", "123456"),
        ("--", ""),
        ("", ""),
    ] {
        assert_eq!(normalize_entity_key(raw), want, "{raw:?}");
    }
    Ok(())
}

#[test]
fn relay_type_key_and_seed_rules() -> anyhow::Result<()> {
    for (t, want) in [
        ("bl", "BL"),
        (" CI ", "CI"),
        ("Sales", "order"),
        ("order", "order"),
        ("receiving", "tracking"),
        ("shipping", "tracking"),
        ("goods", "goods"),
        ("coupon", "coupon"),
        ("REVIEW", "review"),
    ] {
        assert_eq!(relay_type_key(t), want, "{t:?}");
    }

    // 무역 서식 · 유효 송장번호는 스코프 없이, 나머지는 '스코프:값'
    assert_eq!(relay_seed("BL", "a.com", " X "), "X");
    assert_eq!(relay_seed("order", "a.com", "X"), "a.com:X");
    assert_eq!(relay_seed("order", "", "X"), "X");
    assert_eq!(relay_seed("goods", "a", "  "), "");
    assert_eq!(relay_seed("tracking", "a.com", "603145678912"), "603145678912");
    assert_eq!(relay_seed("tracking", "a.com", "1234"), "a.com:1234");

    assert_eq!(entity_seed("shop.com", " 12345 "), "shop.com:12345");
    assert_eq!(entity_seed("shop.com", "603145678912"), "603145678912");
    assert_eq!(entity_seed("", "X-1"), "X-1");
    Ok(())
}

#[test]
fn entity_key_index_scoping_rules() -> anyhow::Result<()> {
    // 무역 서식: 스코프 · 구분자 · 대소문자 무관, entity_index 와 동일
    let ci = entity_key_index("ci", TEAM, "a.com", "CI-2026-08001");
    assert_eq!(ci, entity_key_index("CI", TEAM, "b.com", "ci 2026 08001"));
    assert_eq!(ci, entity_index("CI", TEAM, "CI-2026-08001"));

    // 커머스 주문: 사이트(스코프)마다 다른 문서, sales == order
    let order = entity_key_index("order", TEAM, "a.com", "123456");
    assert_ne!(order, entity_key_index("order", TEAM, "b.com", "123456"));
    assert_eq!(order, entity_key_index("sales", TEAM, "a.com", "123456"));

    // 유효한 송장번호는 스코프 무관(receiving == tracking), 짧은 번호는 스코프에 묶임
    assert_eq!(
        entity_key_index("receiving", TEAM, "a.com", "603145678912"),
        entity_key_index("tracking", TEAM, "b.com", "603145678912")
    );
    assert_ne!(
        entity_key_index("tracking", TEAM, "a.com", "1234"),
        entity_key_index("tracking", TEAM, "b.com", "1234")
    );

    // 팀이 다르면 다른 문서
    assert_ne!(ci, entity_key_index("CI", TEAM2, "a.com", "CI-2026-08001"));
    Ok(())
}

#[test]
fn entity_id_and_bcc_derive_from_hash_id() -> anyhow::Result<()> {
    let id = entity_id(TEAM, 7);
    assert_eq!(id, hash_id(&format!("{}{}", TEAM, 7)));
    assert_eq!(id.len(), 42);
    assert!(id.starts_with("0x"));
    assert_ne!(id, entity_id(TEAM, 8));
    assert_eq!(entity_bcc("goods", "shop.com"), hash_id("goodsshop.com"));
    Ok(())
}

#[test]
#[ignore = "BUG(B12): normalize_entity_key does not fold full-width alphanumerics (hash::normalize_identifier does)"]
fn entity_key_folds_full_width() -> anyhow::Result<()> {
    assert_eq!(normalize_entity_key("ＣＩ－４３７２６"), "CI43726");
    assert_eq!(entity_index("CI", TEAM, "ＣＩ－４３７２６"), entity_index("CI", TEAM, "CI-43726"));
    Ok(())
}

// ── T14 릴레이 원장 헬퍼 ─────────────────────────────────────────

#[test]
fn stats_delta_and_relay_bound_marks() -> anyhow::Result<()> {
    let mut stats = StatsDiff::new();
    add_delta(&mut stats, "goods", (1, 0, 1));
    add_delta(&mut stats, "goods", (0, 1, 0));
    add_delta(&mut stats, "", (1, 1, 1));
    add_delta(&mut stats, "  ", (1, 1, 1));
    add_delta(&mut stats, "order", (0, 0, 0));
    assert_eq!(stats.len(), 1, "{stats:?}");
    assert_eq!(stats["goods"], (1, 1, 1));

    let mut item = json!({});
    mark_relay_bound(&mut item, "tracking");
    mark_relay_bound(&mut item, "tracking");
    assert_eq!(item, json!({"_relay_bound": ["tracking"]}));
    mark_relay_bound(&mut item, "goods");
    assert_eq!(item, json!({"_relay_bound": ["tracking", "goods"]}));

    let mut broken = json!({"_relay_bound": "oops"});
    mark_relay_bound(&mut broken, "tracking");
    assert_eq!(broken, json!({"_relay_bound": ["tracking"]}));

    let mut scalar = json!(5);
    mark_relay_bound(&mut scalar, "tracking");
    assert_eq!(scalar, json!(5));
    Ok(())
}

#[test]
fn settle_relay_keys_moves_text_to_title_companions() -> anyhow::Result<()> {
    // 자기 타입 키(order)는 그대로, 숫자 index(tracking)도 그대로, 텍스트 링크 키는 *_title 로 이동
    let mut item = json!({"goods": "Blue Shirt", "order": "null", "tracking": 123, "event": " "});
    let moved = settle_relay_keys(&mut item, "order");
    assert_eq!(moved, ["goods"]);
    assert_eq!(item, json!({"order": "null", "tracking": 123, "goods_title": "Blue Shirt"}));

    // 이미 채워진 companion 은 덮어쓰지 않습니다.
    let mut kept = json!({"goods": "Hat", "goods_title": "Wool Hat"});
    assert_eq!(settle_relay_keys(&mut kept, "sales"), ["goods"]);
    assert_eq!(kept, json!({"goods_title": "Wool Hat"}));
    Ok(())
}

#[test]
fn ledger_establishment_rules() -> anyhow::Result<()> {
    let placeholder = |origin: Value| json!({"ledger": "placeholder", "relay_origin": origin});
    assert!(placeholder_origin_establishes("goods", Some(&placeholder(json!(["order"])))));
    assert!(placeholder_origin_establishes("goods", Some(&placeholder(json!(["review", "tracking"])))));
    assert!(!placeholder_origin_establishes("goods", Some(&placeholder(json!(["review"])))));
    assert!(!placeholder_origin_establishes("goods", Some(&placeholder(json!(["goods"])))));
    assert!(!placeholder_origin_establishes("goods", None));
    // 확정(count) 장부는 placeholder 가 아니므로 해당 없음
    let confirmed = json!({"ledger": "count", "relay_origin": ["order"]});
    assert!(!placeholder_origin_establishes("goods", Some(&confirmed)));

    let none = BridgeOutcome::default();
    assert!(!self_established(LedgerPrior::Draft, false, &none));
    assert!(!self_established(LedgerPrior::Placeholder, false, &none));
    assert!(self_established(LedgerPrior::Confirmed, false, &none));
    assert!(self_established(LedgerPrior::Draft, true, &none));
    let referenced = BridgeOutcome { referenced: true, ..Default::default() };
    assert!(self_established(LedgerPrior::Draft, false, &referenced));
    let outgoing = BridgeOutcome { establishing_out: 1, ..Default::default() };
    assert!(self_established(LedgerPrior::Absent, false, &outgoing));
    Ok(())
}

// ── T15 참조 바인딩 ──────────────────────────────────────────────

#[test]
fn bind_tracking_ref_only_for_order_pages() -> anyhow::Result<()> {
    let mut sale = json!({"tracking_number": "603-145-678-912"});
    let idx = bind_tracking_ref(&mut sale, "sales", TEAM, "shop.com");
    // 유효 송장번호는 스코프 무관 → 다른 사이트에서 계산해도 같은 index
    let want = entity_key_index("tracking", TEAM, "other.com", "603145678912");
    assert_eq!(idx, Some(want));
    assert_eq!(sale["tracking"], json!(want));
    assert_eq!(sale["_relay_bound"], json!(["tracking"]));

    let mut goods = json!({"tracking_number": "603-145-678-912"});
    assert_eq!(bind_tracking_ref(&mut goods, "goods", TEAM, "shop.com"), None);
    assert_eq!(goods, json!({"tracking_number": "603-145-678-912"}));

    // 송장번호가 없으면 기존 tracking index 를 그대로 씁니다 (0 은 미연결).
    assert_eq!(bind_tracking_ref(&mut json!({"tracking": 77}), "order", TEAM, "shop.com"), Some(77));
    assert_eq!(bind_tracking_ref(&mut json!({"tracking": 0}), "order", TEAM, "shop.com"), None);
    Ok(())
}

#[test]
fn goods_array_refs_index_each_element() -> anyhow::Result<()> {
    let mut item = json!({"goods": [{"id": "G-1001"}, {"no": "G-1001"}, {"id": ""}, {"x": 1}]});
    let refs = goods_array_refs(&mut item, TEAM, "c.com");
    let gi = entity_key_index("goods", TEAM, "c.com", "G-1001");
    assert_eq!(refs, vec![("goods".to_string(), gi)], "the same goods is referenced once");
    assert_eq!(item["goods"][0]["index"], json!(gi));
    assert_eq!(item["goods"][1]["index"], json!(gi));
    assert!(item["goods"][2].get("index").is_none());
    assert!(item["goods"][3].get("index").is_none());
    // 커머스 상품은 사이트 스코프에 묶입니다.
    assert_ne!(gi, entity_key_index("goods", TEAM, "d.com", "G-1001"));
    assert!(goods_array_refs(&mut json!({"goods": "Blue Shirt"}), TEAM, "c.com").is_empty());
    Ok(())
}

// ── T17 · T18 반복 구조 센서스 ───────────────────────────────────

#[test]
fn census_finds_order_rows() -> anyhow::Result<()> {
    let census = list_census::run(ORDERS);
    assert_eq!(census.groups.len(), 2, "{:?}", census.groups);

    let g0 = &census.groups[0];
    assert_eq!(g0.tag, "tr");
    assert_eq!(g0.members, 3);
    assert_eq!(g0.parent_sig, "table#orders");
    assert_eq!(g0.item_selector, "table#orders tr");
    assert!(g0.exact && !g0.form_like);
    assert_eq!(g0.avg_cells, 4.0);
    assert_eq!(g0.distinct_ratio, 1.0);
    assert_eq!(g0.score, 12.0);
    assert!((g0.mirror - 1.0 / 9.0).abs() < 1e-4, "mirror {}", g0.mirror);
    assert_eq!(g0.samples, ["1 Shirt 2 10", "2 Pants 1 20", "3 Hat 5 5"]);
    assert!(g0.structural_grade() && g0.data_grade() && !g0.mirror_copy());
    assert_eq!(
        g0.selector_json(),
        json!({"parent": "table#orders", "itemSelector": "table#orders tr", "matchCount": 3})
    );

    // 머리행 th 4개도 후보지만 칸이 1개라 구조급이 아닙니다.
    let g1 = &census.groups[1];
    assert_eq!((g1.tag.as_str(), g1.members), ("th", 4));
    assert_eq!(g1.score, 4.0);
    assert!(!g1.structural_grade());

    // 각 행 안의 td 묶음 3개는 tr 그룹과 겹쳐 억제됩니다.
    assert_eq!(census.suppressed, 3);
    assert_eq!(census.landmark_dropped, 0);
    assert!(census.empty_tables.is_empty());
    assert_eq!(census.data_grade_count(), 1);
    assert!(census.empty_verdict().is_none());

    let lines = census.report_lines();
    assert_eq!(lines.len(), 3, "{lines:?}");
    assert!(lines[0].contains("반복 구조 후보 2개"), "{}", lines[0]);

    // 내용 마진이 없으면 정하지 않고, 양수 마진이 붙으면 tr 그룹을 냅니다.
    assert!(census.decisive_list().is_none());
    let mut scored = census.clone();
    scored.groups[0].content_margin = Some(0.1);
    let list = scored.decisive_list().expect("dominant data-grade rows");
    assert_eq!(list.item_selector, "table#orders tr");
    Ok(())
}

/// 표가 아니어도 한 건이 되풀이되면 목록이고, 상태 탭이나 한 건 안의 칸은 목록이 아닙니다.
#[test]
fn cards_and_definition_lists_are_lists_too() {
    let tabs = "<div class=\"tabs\"><a class=\"tab\">All</a><a class=\"tab\">Paid</a><a class=\"tab\">Sent</a><a class=\"tab\">Done</a></div>";
    let card = |n: usize| format!("<li class=\"card\"><span>A-{n}</span><b>Mug {n}</b><i>{n}0 $</i><em>Paid {n}</em></li>");
    let item = |n: usize| format!("<section class=\"item\"><dl><dt>No</dt><dd>A-{n}</dd><dt>Item</dt><dd>Mug {n}</dd><dt>Total</dt><dd>{n}0</dd></dl></section>");
    for (html, selector) in [
        (format!("{tabs}<ul class=\"cards\">{}{}{}</ul>", card(1), card(2), card(3)), "ul.cards li.card"),
        (format!("{tabs}<div class=\"list\">{}{}{}</div>", item(1), item(2), item(3)), "div.list section.item"),
    ] {
        let mut census = list_census::run(&html);
        for group in census.groups.iter_mut() {
            group.content_margin = Some(if group.item_selector == selector { 0.1 } else { -0.1 });
        }
        let list = census.decisive_list().unwrap_or_else(|| panic!("{selector}: {:?}", census.groups));
        assert_eq!((list.item_selector.as_str(), list.members), (selector, 3));
    }
}

#[test]
fn census_excerpt_anchor_and_shadow() -> anyhow::Result<()> {
    let census = list_census::run(ORDERS);

    let ex = census.title_excerpt(ORDERS).expect("dominant row group");
    assert!(ex.text.starts_with("[LIST ROWS] table#orders tr | rows 3 (first 3 shown) | "), "{}", ex.text);
    assert!(ex.text.contains("[HEADER] No | Item | Qty | Price\n"), "{}", ex.text);
    assert!(ex.text.contains("[ROW 1]\n1\nShirt\n2\n10\n[ROW 2]\n2\nPants\n1\n20\n"), "{}", ex.text);
    assert!(ex.text.contains("[ROW 3]\n3\nHat\n5\n"), "{}", ex.text);
    assert_eq!((ex.rows, ex.members, ex.header_cells), (3, 3, 4));
    assert_eq!(ex.selector, "table#orders tr");
    assert!((ex.dominance - 3.0).abs() < 1e-6, "dominance {}", ex.dominance);

    let titles: Vec<String> = ["shirt", "Hat", "x"].iter().map(|s| s.to_string()).collect();
    let anchored = census.anchor_titles(&titles).expect("titles appear in the rows");
    assert_eq!(anchored.item_selector, "table#orders tr");
    assert!(census.anchor_titles(&["socks".to_string()]).is_none());

    let (agree, top, rows, boa) = census
        .shadow_agreement(ORDERS, "table#orders tbody tr")
        .expect("a structural group exists");
    assert_eq!(agree, 1.0);
    assert_eq!(top.item_selector, "table#orders tr");
    assert_eq!((rows, boa), (3, 3));
    Ok(())
}

// ── T19 빈 표 · 랜드마크 · 폼 ────────────────────────────────────

#[test]
fn census_empty_table_landmark_and_form() -> anyhow::Result<()> {
    let empty = list_census::run(
        r#"<table class="list"><thead><tr><th>A</th><th>B</th><th>C</th></tr></thead><tbody><tr><td colspan="3">No data</td></tr></tbody></table>"#,
    );
    assert_eq!(empty.empty_tables.len(), 1);
    let t = &empty.empty_tables[0];
    assert_eq!(
        (t.selector.as_str(), t.header_cells, t.body_rows, t.notice.as_str()),
        ("table.list", 3, 1, "No data")
    );
    assert!(empty.groups.iter().all(|g| !g.structural_grade()));
    let verdict = empty.empty_verdict().expect("a header-only table is an empty list");
    assert_eq!(verdict.selector, "table.list");

    let nav = list_census::run("<nav><ul><li>Home</li><li>About</li><li>Contact</li></ul></nav>");
    assert!(nav.groups.is_empty(), "{:?}", nav.groups);
    assert_eq!(nav.landmark_dropped, 1);

    let form = list_census::run(
        r#"<table id="f"><tr><th>Name</th><td><input name="n"></td></tr><tr><th>Email</th><td><input name="e"></td></tr></table>"#,
    );
    assert_eq!(form.groups.len(), 1, "{:?}", form.groups);
    let g = &form.groups[0];
    assert_eq!((g.tag.as_str(), g.members), ("tr", 2));
    assert!(g.form_like, "rows led by <th> labels are a form");
    assert!(!g.structural_grade());
    Ok(())
}

// ── T20 제목 수확 ────────────────────────────────────────────────

#[test]
fn harvest_titles_prefers_parsed_json_then_raw_brackets() -> anyhow::Result<()> {
    // 선호 키 배열: 숫자뿐인 값과 중복은 버립니다.
    assert_eq!(
        harvest_titles(&json!({"order": ["Shirt", "Pants", "12,345", "Shirt"]}), ""),
        ["Shirt", "Pants"]
    );
    // 객체 배열: title > name > text > product > goods 순으로 첫 값
    assert_eq!(
        harvest_titles(&json!({"items": [{"name": "A"}, {"title": "B", "name": "X"}]}), ""),
        ["A", "B"]
    );
    // 키가 하나뿐인 문자열 객체
    assert_eq!(harvest_titles(&json!({"x": "Only"}), ""), ["Only"]);
    // 200자 초과 제목은 버립니다.
    let long = "a".repeat(201);
    assert_eq!(harvest_titles(&json!({"order": [long, "Ok"]}), ""), ["Ok"]);
    // 최상위 배열
    assert_eq!(harvest_titles(&json!(["P1", {"product": "P2"}]), ""), ["P1", "P2"]);

    // 파싱 실패(Null / 빈 객체)일 때만 원문의 첫 '[' 이후 문자열 리터럴을 줍습니다 (잘린 JSON 포함).
    assert_eq!(
        harvest_titles(&Value::Null, r#"{"titles": ["Alpha", "Be\"ta", "12.5""#),
        ["Alpha", "Be\"ta"]
    );
    assert_eq!(harvest_titles(&json!({}), r#"["Raw One", "Raw Two"]"#), ["Raw One", "Raw Two"]);
    assert!(harvest_titles(&json!({}), "no brackets").is_empty());
    assert_eq!(harvest_titles(&json!({"order": ["Shirt"]}), r#"["Other"]"#), ["Shirt"]);
    Ok(())
}

// ---------------------------------------------------------------------
//  구조 판정 (list_census::layout_evidence)
// ---------------------------------------------------------------------

fn evidence(html: &str) -> list_census::LayoutEvidence {
    list_census::run(html).layout_evidence()
}

#[test]
fn layout_evidence_reads_record_rows_as_a_list() {
    let rows: String = (1..=8)
        .map(|i| format!("<tr><td>{i}</td><td>Item {i}</td><td>{}</td><td>Paid</td></tr>", i * 10))
        .collect();
    let html = format!("<html><body><main><table><tbody>{rows}</tbody></table></main></body></html>");
    let ev = evidence(&html);
    assert_eq!(ev.verdict, list_census::StructuralLayout::List, "{ev:?}");
    assert_eq!(ev.rows, 8);
}

/// 두 줄이 한 건인 표에서 건마다 번갈아 칠한 줄무늬. 이름은 아는 낱말일 수도, 기계가 지은 것일 수도 있습니다.
#[test]
fn striped_rows_are_one_list_whatever_the_stripes_are_called() {
    let page = |stripes: [&str; 2]| {
        let rows: String = (0..6)
            .map(|i| format!("<tr class=\"{0}\"><td rowspan=\"2\">{i}</td><td>No {i}</td><td>Item {i}</td><td>Buyer {i}</td></tr><tr class=\"{0}\"><td>{1}</td><td>Paid {i}</td><td>Seoul {i}</td></tr>", stripes[i % 2], i * 10))
            .collect();
        format!("<html><body><main><table><tbody>{rows}</tbody></table></main></body></html>")
    };
    for stripes in [["odd", "even"], ["bg0", "bg1"], ["css-1k2j9x", "css-9q8w7e"], ["Row_a1", "Tile"]] {
        let census = list_census::run(&page(stripes));
        assert_eq!(census.groups[0].members, 12, "{stripes:?}: {:?}", census.groups[0].item_selector);
        assert!(census.groups[0].exact, "{stripes:?}");
        // 둘째 줄이 훨씬 짧으면 첫 줄만 묶음에 듭니다. 셀렉터는 두 줄을 다 고르지만 기록의 수는 같으니 정확합니다
        let rows: String = (0..6)
            .map(|i| format!("<tr class=\"{0}\"><td rowspan=\"2\"><input type=\"checkbox\"></td><td rowspan=\"2\">{i}</td><td>No {i}</td><td>Item {i}</td><td>Buyer {i}</td><td>{1}</td><td>Paid {i}</td></tr><tr class=\"{0}\"><td>Seoul {i}</td><td>Edit</td></tr>", stripes[i % 2], i * 10))
            .collect();
        let html = format!("<html><body><main><table id=\"list\"><tbody>{rows}</tbody></table></main></body></html>");
        let census = list_census::run(&html);
        assert_eq!((census.groups[0].members, census.groups[0].exact), (6, true), "{stripes:?}: {:?}", census.groups[0].item_selector);
        assert_eq!(census.whole_of(&html, &format!("table#list tr.{}", stripes[0])).map(|g| g.members), Some(6), "{stripes:?}");
    }
    // 줄무늬 하나만 고른 셀렉터는 기록의 절반입니다. 옛 길이나 기억이 그렇게 골랐으면 전체로 바로잡습니다
    let html = page(["css-1k2j9x", "css-9q8w7e"]);
    let census = list_census::run(&html);
    assert_eq!(census.whole_of(&html, "table tr.css-1k2j9x").map(|g| g.item_selector.contains("css-9q8w7e")), Some(true));
    assert!(census.whole_of(&html, "table tr.css-1k2j9x, table tr.css-9q8w7e").is_none(), "다 골랐으면 그대로");
    assert!(census.whole_of(&html, "table tr.none").is_none() && census.whole_of(&html, "td").is_none());
    // 건마다 소계 줄이 따라오는 표. 번갈아 나오지만 칸의 수가 다르면 기록이 아닙니다
    let rows: String = (0..6).map(|i| format!("<tr class=\"css-1k2j9x\"><td>No {i}</td><td>Item {i}</td><td>{i}0</td><td>Paid</td></tr><tr class=\"css-9q8w7e\"><td colspan=\"3\">Sum</td><td>{i}0</td></tr>")).collect();
    let census = list_census::run(&format!("<html><body><main><table><tbody>{rows}</tbody></table></main></body></html>"));
    assert_eq!(census.groups[0].members, 6, "{:?}", census.groups[0].item_selector);
}

/// 작은 목록이 큰 메뉴 아래에 있습니다. 메뉴가 `nav` 라고 밝히지 않아도 목록입니다.
#[test]
fn layout_evidence_does_not_drown_a_small_list_in_menus() {
    let menu: String = ["Dashboard", "Orders", "Products", "Shipping", "Customers", "Marketing", "Content", "Statistics", "Settings"].iter().map(|m| format!("<li><a href=\"/{m}\">{m} and more</a></li>")).collect();
    let rows: String = (1..=5).map(|i| format!("<tr><td><a href=\"/view?id=EV{i}\">EV{i}</a></td><td>Walk {i}</td><td>06.04.2026</td><td>Open</td></tr>")).collect();
    let page = |tag: &str| format!("<html><body><{tag}><ul>{menu}</ul></{tag}><div><h2>Campaigns</h2><table><tbody>{rows}</tbody></table></div><{tag}><p><a href=\"/a\">Terms of use</a> <a href=\"/b\">Privacy notice</a> <a href=\"/c\">Help centre</a></p></{tag}></body></html>");
    let (said, unsaid) = (evidence(&page("nav")), evidence(&page("div")));
    assert_eq!((said.verdict, unsaid.verdict), (list_census::StructuralLayout::List, list_census::StructuralLayout::List), "{unsaid:?}");
    assert!((said.share - unsaid.share).abs() < 0.1, "{said:?} {unsaid:?}");
    // 그림과 글이 나란한 메뉴의 줄도 라벨과 값이 아닙니다
    let icons = page("div").replace("<li><a href", "<li><span>▸</span><a href");
    assert_eq!((evidence(&icons).pairs, evidence(&icons).verdict), (0, list_census::StructuralLayout::List));
    // 기록이 셋뿐인 목록. 머리 · 본체 · 바닥이 모두 닮은 상자여도 그 셋은 라벨과 값의 줄이 아닙니다
    let few = evidence(&page("div").replace(&format!("<tbody>{rows}"), &format!("<tbody>{}", rows.split_inclusive("</tr>").take(3).collect::<String>())));
    assert_eq!((few.rows, few.pairs), (3, 0), "{few:?}");
    assert_ne!(few.verdict, list_census::StructuralLayout::Detail);
    // 카드가 통째로 링크인 상품 목록은 메뉴가 아니라 목록입니다
    let cards: String = (1..=8).map(|i| format!("<li><a href=\"/p/{i}\"><img src=\"{i}.jpg\"><strong>Trail lamp {i}</strong><em>${i}9.90</em><span>{i} reviews</span></a></li>")).collect();
    let census = list_census::run(&format!("<html><body><div><h2>Outdoor</h2><ul>{cards}</ul></div></body></html>"));
    assert_eq!(census.groups[0].members, 8, "{:?}", census.groups);
}

#[test]
fn layout_evidence_reads_label_value_rows_as_a_detail() {
    let rows: String = (1..=8).map(|i| format!("<tr><th>Label {i}</th><td>Value {i}</td></tr>")).collect();
    let html = format!("<html><body><main><table>{rows}</table></main></body></html>");
    let ev = evidence(&html);
    assert_eq!(ev.verdict, list_census::StructuralLayout::Detail, "{ev:?}");
    assert_eq!(ev.pairs, 8);
}

#[test]
fn layout_evidence_counts_definition_lists_as_pairs() {
    let pairs: String = (1..=6).map(|i| format!("<dt>Label {i}</dt><dd>Value {i}</dd>")).collect();
    let html = format!("<html><body><main><article><dl>{pairs}</dl></article></main></body></html>");
    assert_eq!(evidence(&html).verdict, list_census::StructuralLayout::Detail);
}

/// 주문 상세의 상품 표처럼 상세 안의 작은 반복은 목록이 아닙니다.
#[test]
fn layout_evidence_keeps_a_detail_with_a_small_item_table() {
    let kv: String = (1..=12).map(|i| format!("<tr><th>Label {i}</th><td>Value number {i}</td></tr>")).collect();
    let items: String = (1..=5).map(|i| format!("<tr><td>Thing {i}</td><td>{i}</td><td>{}</td></tr>", i * 100)).collect();
    let html = format!("<html><body><main><table>{kv}</table><table><tbody>{items}</tbody></table></main></body></html>");
    assert_eq!(evidence(&html).verdict, list_census::StructuralLayout::Detail);
}

/// 값이 여섯 쌍뿐이라 상품 표가 본문의 절반 가까이 되는 이벤트 상세도 상세입니다.
#[test]
fn layout_evidence_keeps_a_detail_whose_item_table_is_nearly_half_of_it() {
    let kv: String = ["ID", "Campaign", "Starts", "Ends", "Status", "Coupon"].iter().map(|k| format!("<tr><td>{k}</td><td>Value of {k}</td></tr>")).collect();
    let items: String = (1..=5).map(|i| format!("<tr><td>CL2045{i}</td><td>Featured item {i}</td><td>${i}1.90</td></tr>")).collect();
    let html = format!("<html><body><main><h2>Campaign</h2><table>{kv}</table><div class=\"event-goods\"><h3>Featured products</h3><table><thead><tr><th>Product ID</th><th>Product</th><th>Price</th></tr></thead><tbody>{items}</tbody></table></div></main></body></html>");
    let ev = evidence(&html);
    assert!(ev.rows == 5 && ev.share >= 0.35, "표가 작으면 이 시험은 아무것도 보지 않는다: {ev:?}");
    assert_eq!(ev.verdict, list_census::StructuralLayout::Detail, "{ev:?}");
}

/// 값 하나가 상품 표인 라벨-값 표. 표를 품고 있어도 라벨로 시작하는 줄들입니다.
#[test]
fn layout_evidence_keeps_a_detail_with_a_table_inside_a_value() {
    let items: String = (1..=5).map(|i| format!("<tr><td>CL2045{i}</td><td>Featured item number {i}</td><td>{i}</td><td>${i}1.90</td></tr>")).collect();
    let kv: String = ["Order", "Customer", "Phone", "Address", "Payment", "Status", "Shipped", "Carrier"].iter().map(|k| format!("<tr><td>{k}</td><td>Value of {k}</td></tr>")).collect();
    let html = format!("<html><body><div><table>{kv}<tr><td>Items</td><td><table><tbody>{items}</tbody></table></td></tr></table></div></body></html>");
    let ev = evidence(&html);
    assert_eq!(ev.verdict, list_census::StructuralLayout::Detail, "{ev:?}");
    assert!(ev.pairs >= 8, "{ev:?}");
}

/// 검색 조건이 많은 목록은 목록입니다. 양식의 라벨-값은 보여 주는 값이 아닙니다.
#[test]
fn layout_evidence_keeps_a_list_with_a_long_search_form() {
    let form: String = (1..=8).map(|i| format!("<tr><th>Condition {i}</th><td><input name=\"c{i}\"></td></tr>")).collect();
    let rows: String = (1..=12).map(|i| format!("<tr><td>{i}</td><td>Item {i}</td><td>{}</td><td>Paid</td></tr>", i * 10)).collect();
    let html = format!("<html><body><main><form><table>{form}</table></form><table><tbody>{rows}</tbody></table></main></body></html>");
    let ev = evidence(&html);
    assert_eq!(ev.verdict, list_census::StructuralLayout::List, "{ev:?}");
}

/// 레코드가 없고 값이 서너 쌍뿐인 기획전 · 후기 상세도 상세입니다.
#[test]
fn layout_evidence_reads_sparse_pairs_without_records_as_a_detail() {
    let html = "<html><body><main><article><h1>Spring</h1><dl><dt>Period</dt><dd>3/1 ~ 3/31</dd><dt>Status</dt><dd>Open</dd><dt>Goods</dt><dd>12</dd></dl><p>Long body text here.</p></article></main></body></html>";
    assert_eq!(evidence(html).verdict, list_census::StructuralLayout::Detail);
}

/// 필터 양식만 남은 빈 목록은 라벨-값 쌍이 있어도 상세가 아닙니다.
#[test]
fn layout_evidence_does_not_call_an_empty_list_a_detail() {
    let html = "<html><body><main><form><label>From<input name=\"a\"></label><label>To<input name=\"b\"></label><label>State<select name=\"c\"><option>All</option></select></label></form><table><thead><tr><th>No</th><th>Title</th><th>Date</th></tr></thead><tbody></tbody></table></main></body></html>";
    assert_ne!(evidence(html).verdict, list_census::StructuralLayout::Detail);
}

/// 구획마다 '라벨: 값' 줄이 있는 상세입니다. 구획이 닮았어도 라벨이 겹치지 않으면 레코드가 아닙니다.
#[test]
fn layout_evidence_reads_labelled_sections_as_a_detail() {
    let labels = ["Product", "Status", "Price", "Brand", "SKU", "Model", "Color", "Barcode", "Stock", "Origin"];
    let sections: String = labels
        .chunks(2)
        .map(|c| format!("<section><p><strong>{}:</strong> One {}</p><p><strong>{}:</strong> Two {}</p></section>", c[0], c[0], c[1], c[1]))
        .collect();
    let html = format!("<html><body><main><h1>Details</h1>{sections}</main></body></html>");
    assert_eq!(evidence(&html).verdict, list_census::StructuralLayout::Detail);
}

/// 카드마다 같은 라벨이 반복되면 목록입니다.
#[test]
fn layout_evidence_keeps_cards_with_repeated_labels_as_a_list() {
    let cards: String = (1..=8)
        .map(|i| format!("<section><p><strong>Name:</strong> Item {i}</p><p><strong>Price:</strong> {}</p><p><strong>Stock:</strong> {}</p></section>", i * 10, i))
        .collect();
    let html = format!("<html><body><main>{cards}</main></body></html>");
    assert_eq!(evidence(&html).verdict, list_census::StructuralLayout::List);
}

/// 행이 둘뿐이면 구조만으로 정하지 않고 임베딩 근거에 맡깁니다.
#[test]
fn layout_evidence_stays_silent_on_a_tiny_page() {
    let html = "<html><body><main><table><tr><td>a</td><td>b</td><td>c</td></tr><tr><td>d</td><td>e</td><td>f</td></tr></table></main></body></html>";
    assert_eq!(evidence(html).verdict, list_census::StructuralLayout::Unknown);
}

#[test]
fn landmark_lists_do_not_count_as_records() {
    let links: String = (1..=10).map(|i| format!("<li><a href=\"/{i}\">A{i}</a><span>B{i}</span><em>C{i}</em></li>")).collect();
    let html = format!("<html><body><aside><ul>{links}</ul></aside><main><p>Hello</p></main></body></html>");
    assert_eq!(evidence(&html).rows, 0);
}

/// 합성 쇼핑몰 페이지에서 구조 판정이 목록과 상세를 뒤바꾸지 않습니다. 말을 아끼는 것(Unknown)은 괜찮습니다.
#[test]
fn layout_evidence_never_swaps_synthetic_pages() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../SyntheticData/commerce/output_html");
    let mut seen = 0usize;
    for entry in std::fs::read_dir(&dir).expect("합성 페이지 폴더").flatten() {
        let name = entry.file_name().to_string_lossy().to_string();
        let html = std::fs::read_to_string(entry.path()).expect("html");
        let verdict = evidence(&logis_app::parsing::pre_clean_html(&html)).verdict;
        let wrong = if name.contains("-list-") {
            list_census::StructuralLayout::Detail
        } else {
            list_census::StructuralLayout::List
        };
        assert_ne!(verdict, wrong, "{name}");
        seen += 1;
    }
    assert!(seen >= 144, "{seen}");
}

// ---------------------------------------------------------------------
//  뒷장 판정과 자기 문서번호 (scheduler::trading)
// ---------------------------------------------------------------------

#[test]
fn twin_trade_codes_are_the_same_document() {
    assert!(logis_app::logic::same_trade_doc("CA", "COA"));
    assert!(logis_app::logic::same_trade_doc("bk", "BC"));
    assert!(!logis_app::logic::same_trade_doc("CI", "PL"));
}

#[test]
fn only_a_doc_code_prefix_marks_a_new_document() {
    use logis_app::scheduler::trading::carries_doc_code;
    assert!(carries_doc_code("BL-55432219"));
    assert!(carries_doc_code("CI-2026-08001"));
    for v in ["2500.0", "78500.0", "1102-9983-4401", "SEAL88990", "2026-09-08", ""] {
        assert!(!carries_doc_code(v), "{v}");
    }
}

#[test]
fn measures_and_contacts_are_not_self_numbers() {
    use logis_app::scheduler::trading::self_id_value_possible as possible;
    assert!(!possible("gross_weight_kg", "2500.0"));
    assert!(!possible("quantity", "2000"));
    assert!(!possible("invoice_value", "78500.0"));
    assert!(!possible("contact_number", "+82-2-1234-5690"));
    assert!(possible("reference_no", "20261103"));
}
