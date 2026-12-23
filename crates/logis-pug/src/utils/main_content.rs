//! 웹페이지의 본문만 고른다. 사이트 이름, class, 낱말을 보지 않고 글의 분포만 본다.
//!
//! 1. 화면에 글로 나오지 않는 것과 둘레 장치(메뉴, 바닥글, 입력칸)를 뺀다.
//! 2. `body`에서 내려가며, 링크 밖 글의 [`SHARE`] 이상이 자식 하나에 모여 있는 동안 그 자식으로 들어간다.
//! 3. 남은 상자 안에서 글의 [`LINKY`] 넘게가 링크인 묶음(관련 글, 태그 목록)을 뺀다.

use ego_tree::{NodeId, NodeRef};
use scraper::{Html, Node, Selector};
use std::collections::HashMap;

const SHARE: f32 = 0.5;
const LINKY: f32 = 0.5;
/// 이보다 짧은 링크 묶음은 본문 속 링크일 수 있어 남긴다 (글자 수)
const SHORT: usize = 40;

const LEFT_OUT: &[&str] = &[
    "script", "style", "noscript", "template", "svg", "head", "iframe", "object", "select", "button", "input", "textarea", "nav", "footer", "aside",
    "menu", "dialog", "canvas", "video", "audio",
];
/// 이 안으로는 더 내려가지 않는다: 하나의 글 덩어리다
const WHOLE: &[&str] = &["p", "table", "ul", "ol", "pre", "article"];
/// 링크가 많아도 따로 빼지 않는 조각들. 빼려면 이들을 담은 상자를 통째로 뺀다
const PARTS: &[&str] = &["a", "p", "span", "td", "tr", "li", "h1", "h2", "h3", "h4", "tbody", "table"];

/// 링크 밖의 글자 수와 링크 안의 글자 수
type Amount = (usize, usize);

fn left_out(node: &Node) -> bool {
    match node {
        Node::Element(e) => {
            LEFT_OUT.contains(&e.name())
                || e.attr("hidden").is_some()
                || e.attr("aria-hidden") == Some("true")
                || e.attr("style").is_some_and(|s| s.split_whitespace().collect::<String>().contains("display:none"))
        }
        Node::Text(_) => false,
        _ => true,
    }
}

fn weigh(node: NodeRef<'_, Node>, amounts: &mut HashMap<NodeId, Amount>) -> Amount {
    // 되부름 대신 뒤에서부터 더한다: 아주 깊은 페이지에서도 스택이 넘치지 않는다
    let mut order = vec![node];
    let mut at = 0;
    while at < order.len() {
        order.extend(order[at].children().filter(|c| !left_out(c.value()) && c.value().is_element()));
        at += 1;
    }
    for n in order.iter().rev() {
        let mut sum = (0, 0);
        for c in n.children() {
            match c.value() {
                Node::Text(t) => sum.0 += t.trim().chars().count(),
                Node::Element(e) => {
                    let (plain, link) = amounts.get(&c.id()).copied().unwrap_or_default();
                    if e.name() == "a" {
                        sum.1 += plain + link;
                    } else {
                        sum.0 += plain;
                        sum.1 += link;
                    }
                }
                _ => {}
            }
        }
        amounts.insert(n.id(), sum);
    }
    amounts[&node.id()]
}

fn tag<'a>(node: &NodeRef<'a, Node>) -> &'a str {
    node.value().as_element().map_or("", |e| e.name())
}

/// 본문의 글. 글 조각마다 한 줄이다.
pub fn main_text(html: &str) -> String {
    let page = Html::parse_document(html);
    let body = Selector::parse("body").ok().and_then(|s| page.select(&s).next().map(|e| *e));
    let Some(mut main) = body else { return String::new() };
    let mut amounts = HashMap::new();
    weigh(main, &mut amounts);
    let plain = |n: &NodeRef<'_, Node>| amounts.get(&n.id()).map_or(0, |a| a.0);
    while let Some(largest) = main.children().filter(|c| amounts.contains_key(&c.id())).reduce(|a, b| if plain(&b) > plain(&a) { b } else { a }) {
        if (plain(&largest) as f32) < SHARE * plain(&main).max(1) as f32 || WHOLE.contains(&tag(&largest)) {
            break;
        }
        main = largest;
    }
    let mut out = String::new();
    let mut open = vec![main];
    while let Some(n) = open.pop() {
        if let Node::Text(t) = n.value() {
            let text = t.trim();
            if !text.is_empty() {
                out.push_str(text);
                out.push('\n');
            }
            continue;
        }
        if n.id() != main.id() {
            let Some(&(plain, link)) = amounts.get(&n.id()) else { continue };
            if link > SHORT && link as f32 > LINKY * (plain + link) as f32 && !PARTS.contains(&tag(&n)) {
                continue;
            }
        }
        open.extend(n.children().rev().filter(|c| c.value().is_text() || amounts.contains_key(&c.id())));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    const STORY: &str = "The ferry left the harbour at six and reached the island before noon, carrying mail, two goats and a piano.";

    #[test]
    fn keeps_the_story_and_leaves_the_surroundings() {
        let links: String = (0..12).map(|i| format!("<li><a href='/{i}'>Another headline number {i}</a></li>")).collect();
        let html = format!(
            "<html><head><title>t</title></head><body><div><a href='/'>Home</a> <a href='/news'>News</a></div><nav>Menu</nav>\
             <div><div><h1>Island ferry</h1><p>{STORY}</p><p>{STORY} <a href='/x'>More</a></p><div><ul>{links}</ul></div></div></div>\
             <script>var hidden = 1;</script><p style='display: none'>secret</p><footer>Imprint</footer></body></html>"
        );
        let text = main_text(&html);
        assert_eq!(text.matches("two goats").count(), 2);
        assert!(text.contains("Island ferry") && text.contains("More"), "{text}");
        for noise in ["Another headline", "Menu", "Imprint", "hidden", "secret", "News"] {
            assert!(!text.contains(noise), "{noise} in {text}");
        }
    }

    #[test]
    fn copes_with_empty_and_very_deep_pages() {
        assert_eq!(main_text(""), "");
        let deep = format!("<body>{}{STORY}{}</body>", "<div>".repeat(20_000), "</div>".repeat(20_000));
        assert!(main_text(&deep).contains("two goats"));
    }
}
