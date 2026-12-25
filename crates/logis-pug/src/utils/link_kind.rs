//! 링크가 어떤 기록으로 가는지. 주소 안의 이름(`od_id`, `/coupon/`)은 가게가 스스로 적어 둔 유형입니다.
//!
//! 두 곳에 씁니다. 라벨만으로 가를 수 없는 유형(쿠폰과 이벤트는 필드가 같습니다)을 가리고, 목록에서 다른 기록으로 가는 칸
//! (주문의 "쿠폰", 배송의 "주문번호")을 이 기록의 필드로 착각하지 않게 합니다.
use super::ai_utils::{candidate_type_evidence, collect_id_link_candidates, collect_id_link_candidates_from_url, split_href_parts, IdLinkCandidate};
use crate::logic::relay_type_aliases;

pub const KINDS: [&str; 6] = ["order", "goods", "tracking", "review", "coupon", "event"];
/// 연결을 이을 때는 쿠폰과 이벤트가 한 식구지만, 유형을 가릴 때는 남남입니다
const COUPON: &[&str] = &["coupon", "cp", "cpn", "cpid", "voucher"];
const EVENT: &[&str] = &["event", "ev", "evid", "promotion", "promo", "campaign"];
const TRACK: &[&str] = &["track", "shipping", "ship", "courier"];

/// 주소의 마디에 이름이 통째로 적혀 있는가: `/admin/event/view?id=ev303`. 두세 글자 이름은 나라말(`/it/`)과 헷갈려 보지 않습니다
fn on_the_path(href: &str, names: &[&str]) -> bool {
    let path = split_href_parts(href).1.to_lowercase();
    let named = |word: &str| names.iter().any(|name| name.len() >= 4 && (word == *name || name.len() >= 5 && word.starts_with(name)));
    path.split(|c: char| !c.is_alphanumeric()).any(named)
}

/// 주소의 이름이 이 유형을 얼마나 분명히 말하는가: 번호 앞의 이름이면 2, 그 밖의 자리면 1
fn evidence(cand: &IdLinkCandidate, kind: &str) -> u8 {
    let names: [&[&str]; 2] = match kind {
        "coupon" => [COUPON, &[]],
        "event" => [EVENT, &[]],
        "tracking" => [relay_type_aliases(kind), TRACK],
        _ => [relay_type_aliases(kind), &[]],
    };
    if names.iter().any(|names| candidate_type_evidence(cand, names) >= 2) { 2 } else { u8::from(names.iter().any(|names| on_the_path(&cand.href, names))) }
}

fn kind_of(cands: &[IdLinkCandidate]) -> Option<&'static str> {
    let scores: Vec<u8> = KINDS.iter().map(|kind| cands.iter().map(|cand| evidence(cand, kind)).max().unwrap_or(0)).collect();
    let best = scores.iter().copied().max().filter(|best| *best > 0)?;
    let mut said = KINDS.iter().zip(&scores).filter(|(_, score)| **score == best).map(|(kind, _)| *kind);
    said.next().filter(|_| said.next().is_none()) // 둘이 똑같이 그럴듯하면 모릅니다
}

/// 주소 하나가 가리키는 기록의 유형. 번호가 없는 주소(메뉴, 정렬)는 기록이 아닙니다
pub fn kind_of_url(url: &str) -> Option<&'static str> {
    kind_of(&collect_id_link_candidates_from_url(url))
}

/// 이 유형의 기록을 보여 주는 주소에 적힌 그 기록의 번호: `/admin/event/view?id=ev303`. 번호로 보이는 것이 둘이면 모릅니다
pub fn own_number(url: &str, kind: &str) -> Option<String> {
    let cands = collect_id_link_candidates_from_url(url);
    let first = cands.first()?;
    let one = cands.iter().all(|cand| cand.token.eq_ignore_ascii_case(&first.token));
    (one && kind_of(&cands) == Some(kind)).then(|| first.token.clone())
}

/// 이 줄들 안의 링크가 가리키는 기록의 유형. 서로 다른 유형으로 가면 모릅니다
pub fn kind_of_lines(lines: &[&str]) -> Option<&'static str> {
    let mut kinds: Vec<&'static str> = Vec::new();
    for cand in collect_id_link_candidates(lines) {
        if let Some(kind) = kind_of(std::slice::from_ref(&cand)) {
            if !kinds.contains(&kind) {
                kinds.push(kind);
            }
        }
    }
    (kinds.len() == 1).then(|| kinds[0])
}

/// 다른 기록으로 가는 칸이 채울 수 있는 필드. 그 밖의 필드는 이 기록의 것이라 그런 칸을 갖지 않습니다.
/// 배송의 품명은 상품의 이름이라 상품으로 갑니다
pub fn may_lead_to(page_type: &str, field: &str, kind: &str) -> bool {
    match kind {
        "goods" => ["goods", "additional_goods", "options"].contains(&field) || page_type == "tracking" && field == "title",
        "tracking" => field == "tracking_number",
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_address_says_what_kind_of_record_it_shows() {
        for (url, kind) in [("/admin/order/view?od_id=20260929-301562", Some("order")), ("/admin/goods/edit?it_id=cl20041", Some("goods")), ("/admin/shipping/view?invoice=469490076221", Some("tracking")),
                            ("/admin/coupon/view?cp_id=cp5052", Some("coupon")), ("/admin/event/view?ev_id=ev727", Some("event")), ("/admin/event/EV303", Some("event")), ("/admin/coupon/CP4007", Some("coupon")),
                            ("/my/orders/20260711-100053", Some("order")), ("/products/HP10037", Some("goods")), ("/track/543189543185", Some("tracking")), ("/admin/review/RV7011", Some("review")),
                            ("https://a.test/admin/event/view?id=ev303", Some("event")), ("https://a.test/it/orders/A-101", Some("order")), ("/admin/order/delivery?id=7", None), ("/admin/member/view?mb_id=kim7", None), ("/cart", None), ("?page=2", None), ("#", None)] {
            assert_eq!(kind_of_url(url), kind, "{url}");
        }
    }

    #[test]
    fn the_address_of_a_record_holds_its_number() {
        assert_eq!(own_number("https://a.test/admin/event/view?id=ev303", "event").as_deref(), Some("ev303"));
        assert_eq!(own_number("https://a.test/my/shipments/894459860597", "tracking").as_deref(), Some("894459860597"));
        assert_eq!(own_number("https://a.test/admin/event/view?id=ev303", "goods"), None, "다른 유형의 주소다");
        assert_eq!(own_number("https://a.test/admin/event/view?id=ev303&shop=17", "event"), None, "어느 번호인지 모른다");
        assert_eq!(own_number("https://a.test/admin/event", "event"), None);
    }

    #[test]
    fn a_cell_that_leads_to_another_record_is_no_field_of_this_one() {
        let cell = ["td", "  a[href=\"/admin/coupon/view?cp_id=cp5052\"] | Autumn thank-you sale"];
        assert_eq!(kind_of_lines(&cell), Some("coupon"));
        assert_eq!(kind_of_lines(&["td | Mina"]), None);
        assert_eq!(kind_of_lines(&["a[href=\"/admin/coupon/CP1\"] | a", "a[href=\"/admin/event/EV1\"] | b"]), None);
        assert!(may_lead_to("order", "goods", "goods") && may_lead_to("tracking", "title", "goods") && may_lead_to("order", "tracking_number", "tracking"));
        assert!(!may_lead_to("order", "card", "coupon") && !may_lead_to("review", "title", "goods") && !may_lead_to("event", "title", "coupon") && !may_lead_to("tracking", "id,link", "order"));
    }
}
