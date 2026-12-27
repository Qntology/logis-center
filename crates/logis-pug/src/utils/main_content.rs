//! 웹페이지의 본문만 고른다. 사이트 이름, class, 낱말을 보지 않고 글의 분포만 본다.
//!
//! 1. 화면에 글로 나오지 않는 것과 둘레 장치(메뉴, 바닥글, 입력칸)를 뺀다.
//! 2. `body`에서 내려가며, 링크 밖 글의 [`SHARE`] 이상이 자식 하나에 모여 있는 동안 그 자식으로 들어간다.
//! 3. 다시 올라오며, 상자 밖에 두고 온 제목과 바로 곁의 글을 되찾는다.
//! 4. 남은 상자 안에서 글의 [`LINKY`] 넘게가 링크인 묶음(관련 글, 태그 목록)을 뺀다.

pub use ego_tree::NodeId;
use ego_tree::NodeRef;
use scraper::{Html, Node, Selector};
use std::collections::{HashMap, HashSet};

const SHARE: f32 = 0.6;
const LINKY: f32 = 0.5;
/// 이보다 짧은 링크 묶음은 본문 속 링크일 수 있어 남긴다 (글자 수)
const SHORT: usize = 40;
/// 링크가 이만큼 있으면 글자가 적어도 메뉴다. 한자와 한글의 메뉴는 아홉 칸이 서른 자를 넘지 않는다
const MANY: usize = 3;
/// 본문 안에서는 이보다 짧아야 글 속 링크로 보고 남긴다. 링크가 [`MANY`]개면 짧아도 묶음이다
const SHORT_INSIDE: usize = 15;
/// 본문 앞에서 `h1`을 담은 상자는 글자가 이만큼까지면 제목으로 본다. 더 길면 다른 글이다
const TITLE: usize = 1500;
/// 고른 상자 바로 곁의 글이 본문의 나머지인가: 링크 밖의 글이 이만큼은 있고, 고른 상자의 이 몫은 되고, 링크는 이 몫까지다.
/// 그런 글은 고른 상자에서 [`NEAR`]층 위까지만 찾는다
const BESIDE: usize = 80;
const BESIDE_SHARE: f32 = 0.3;
const NEAR: usize = 2;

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

/// 고른 상자들(쪽에 놓인 순서)과 쪽의 글자 수
struct Choice<'a> {
    parts: Vec<NodeRef<'a, Node>>,
    amounts: HashMap<NodeId, Amount>,
}

impl<'a> Choice<'a> {
    fn of(page: &'a Html) -> Option<Self> {
        let body = Selector::parse("body").ok()?;
        let body = *page.select(&body).next()?;
        let (mut main, mut amounts) = (body, HashMap::new());
        weigh(main, &mut amounts);
        let plain = |n: &NodeRef<'_, Node>| amounts.get(&n.id()).map_or(0, |a| a.0);
        while let Some(largest) = main.children().filter(|c| amounts.contains_key(&c.id())).reduce(|a, b| if plain(&b) > plain(&a) { b } else { a }) {
            if (plain(&largest) as f32) < SHARE * plain(&main).max(1) as f32 || WHOLE.contains(&tag(&largest)) {
                break;
            }
            main = largest;
        }
        let parts = with_what_belongs_to_it(main, body, &amounts);
        Some(Self { parts, amounts })
    }

    fn keeps(&self, n: &NodeRef<'_, Node>) -> bool {
        if n.value().is_text() || self.parts.iter().any(|part| part.id() == n.id()) {
            return true;
        }
        let Some(&(plain, link)) = self.amounts.get(&n.id()) else { return false };
        if link as f32 <= LINKY * (plain + link) as f32 || PARTS.contains(&tag(n)) {
            return true;
        }
        let links = || n.descendants().filter(|d| tag(d) == "a" && self.amounts.contains_key(&d.id())).count();
        link <= SHORT_INSIDE && links() < MANY
    }
}

/// 고른 상자에서 `body`까지 올라오며 두고 온 것을 되찾는다. 상자는 글이 가장 많이 모인 곳이라, 제목은 흔히 그 앞 형제 상자에 있고
/// 상품이나 목록의 쪽은 나머지 글이 바로 곁 상자에 있다.
fn with_what_belongs_to_it<'a>(main: NodeRef<'a, Node>, body: NodeRef<'a, Node>, amounts: &HashMap<NodeId, Amount>) -> Vec<NodeRef<'a, Node>> {
    let titled = |n: &NodeRef<'_, Node>| n.descendants().any(|d| tag(&d) == "h1" && amounts.contains_key(&d.id()));
    let least = (BESIDE as f32).max(BESIDE_SHARE * amounts.get(&main.id()).map_or(0, |a| a.0) as f32);
    let (mut parts, mut here, mut has_title, mut height) = (vec![main], main, titled(&main), 0);
    while let Some(parent) = here.parent().filter(|_| here.id() != body.id()) {
        let (mut before, mut after, mut passed) = (Vec::new(), Vec::new(), false);
        for c in parent.children() {
            if c.id() == here.id() {
                passed = true;
                continue;
            }
            let Some(&(plain, link)) = amounts.get(&c.id()).filter(|a| a.0 + a.1 > 0) else { continue };
            let title = !passed && !has_title && plain + link <= TITLE && titled(&c);
            let text = height < NEAR && plain as f32 >= least && link as f32 <= BESIDE_SHARE * (plain + link) as f32;
            if title || text {
                if passed { after.push(c) } else { before.push(c) }
            }
        }
        has_title = has_title || before.iter().any(titled);
        before.append(&mut parts);
        before.append(&mut after);
        (parts, here, height) = (before, parent, height + 1);
    }
    parts
}

/// 글의 절반 넘게가 링크인 상자들: 스스로 틀이라고 밝히지 않은 메뉴와 링크 모음.
pub fn link_boxes(page: &Html) -> HashSet<NodeId> {
    let Some(body) = Selector::parse("body").ok().and_then(|body| page.select(&body).next()) else { return HashSet::new() };
    let mut amounts = HashMap::new();
    weigh(*body, &mut amounts);
    let menu = |id: &NodeId, (plain, link): Amount| {
        let Some(node) = page.tree.get(*id).filter(|n| !PARTS.contains(&tag(n))) else { return false };
        let many = || node.descendants().filter(|n| tag(n) == "a").count() >= MANY;
        link as f32 > LINKY * (plain + link) as f32 && (link > SHORT || many())
    };
    amounts.iter().filter(|(id, amount)| menu(id, **amount)).map(|(id, _)| *id).collect()
}

/// 쪽이 틀이라고 밝힌 상자인가: 메뉴, 그리고 본문 밖에 있는 맨 위 띠, 바닥글, 곁단.
/// `main` 이나 `article` 안의 머리말, 바닥글, 곁단은 그 글의 것이므로 틀이 아니다.
fn is_frame(node: &NodeRef<'_, Node>) -> bool {
    let named = |n: &NodeRef<'_, Node>, tags: &[&str], roles: &[&str]| {
        n.value().as_element().is_some_and(|e| tags.contains(&e.name()) || e.attr("role").is_some_and(|r| roles.contains(&r.trim().to_lowercase().as_str())))
    };
    named(node, &["nav"], &["navigation"])
        || named(node, &["header", "footer", "aside"], &["banner", "contentinfo", "complementary"]) && !node.ancestors().any(|a| named(&a, &["main", "article"], &["main"]))
}

/// 사이트의 틀을 벗긴 쪽. 본체를 잃을 수 있는 선택은 하지 않는다: 쪽이 스스로 틀이라고 밝힌 것만 뺀다.
/// 다 빼고 남는 글이 없으면 (쪽 전체를 틀 안에 쓴 쪽) 그대로 돌려준다.
pub fn without_frame(html: &str) -> String {
    let mut page = Html::parse_document(html);
    let frame: Vec<NodeId> = page.tree.nodes().filter(is_frame).map(|n| n.id()).collect();
    for id in &frame {
        if let Some(mut node) = page.tree.get_mut(*id) {
            node.detach();
        }
    }
    let body = Selector::parse("body").ok().and_then(|s| page.select(&s).next().map(|b| b.text().any(|t| !t.trim().is_empty())));
    if frame.is_empty() || body != Some(true) {
        return html.to_string();
    }
    page.html()
}

/// 본문의 글. 글 조각마다 한 줄이다.
pub fn main_text(html: &str) -> String {
    let page = Html::parse_document(html);
    let Some(choice) = Choice::of(&page) else { return String::new() };
    let mut out = String::new();
    let mut open: Vec<_> = choice.parts.iter().rev().copied().collect();
    while let Some(n) = open.pop() {
        if let Node::Text(t) = n.value() {
            let text = t.trim();
            if !text.is_empty() {
                out.push_str(text);
                out.push('\n');
            }
        } else if choice.keeps(&n) {
            open.extend(n.children().rev());
        }
    }
    out
}

/// 본문을 구조(제목, 목록, 표)가 살아 있는 HTML로 낸다. 고르는 것은 [`main_text`]와 같다.
pub fn main_html(html: &str) -> String {
    enum Step<'a> {
        Open(NodeRef<'a, Node>),
        Close(&'a str),
    }
    let page = Html::parse_document(html);
    let Some(choice) = Choice::of(&page) else { return String::new() };
    let mut out = String::new();
    let mut steps: Vec<_> = choice.parts.iter().rev().copied().map(Step::Open).collect();
    while let Some(step) = steps.pop() {
        match step {
            Step::Close(name) => out.extend(["</", name, ">"]),
            Step::Open(n) => match n.value() {
                Node::Text(t) => out.push_str(&escape(t, false)),
                Node::Element(e) if choice.keeps(&n) => {
                    let name = if e.name() == "body" { "div" } else { e.name() };
                    out.extend(["<", name]);
                    for (key, value) in e.attrs().filter(|(k, _)| ATTRIBUTES.contains(k)) {
                        out.extend([" ", key, "=\"", &escape(value, true), "\""]);
                    }
                    out.push('>');
                    if !VOID.contains(&name) {
                        steps.push(Step::Close(name));
                        steps.extend(n.children().rev().map(Step::Open));
                    }
                }
                _ => {}
            },
        }
    }
    out
}

/// 구조를 읽는 데 쓰이는 것만 남긴다
const ATTRIBUTES: &[&str] = &["href", "src", "alt", "title", "start", "colspan", "rowspan", "lang", "dir"];
const VOID: &[&str] = &["br", "hr", "img", "wbr", "col", "area", "base", "embed", "link", "meta", "source", "track"];

fn escape(text: &str, attribute: bool) -> String {
    let t = text.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;");
    if attribute { t.replace('"', "&quot;") } else { t }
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
        let kept = main_html(&html);
        assert!(kept.contains("<h1>Island ferry</h1>") && kept.contains("<a href=\"/x\">More</a>"), "{kept}");
        assert!(!kept.contains("Another headline") && !kept.contains("<script") && !kept.contains("secret"), "{kept}");
    }

    #[test]
    fn the_title_outside_the_box_comes_back_and_the_title_of_another_story_does_not() {
        let body = |before: &str, inside: &str| format!("<body><div><a href='/'>Home</a></div><div>{before}<div><div>{inside}<p>{STORY}</p><p>{STORY}</p></div></div></div></body>");
        let text = main_text(&body("<header><h1>Island ferry</h1><span>by the harbour master</span></header>", ""));
        assert!(text.starts_with("Island ferry\n") && text.contains("harbour master") && !text.contains("Home"), "{text}");
        assert!(!main_text(&body("<div><h1>Our shop</h1></div>", "<h1>Island ferry</h1>")).contains("Our shop"), "the box has its own title");
        let long = format!("<div><h1>Another story</h1><a href='/o'>{}</a></div>", "about a lighthouse ".repeat(100));
        assert!(!main_text(&body(&long, "")).contains("Another story"), "a long box with a title is a story of its own");
    }

    #[test]
    fn text_right_beside_the_box_belongs_to_it_and_a_box_of_links_does_not() {
        let details = "Weight 4 kg, oiled oak, made in the harbour workshop, delivered within nine days, two years of guarantee on every joint.";
        let html = |beside: &str| format!("<body><main><div><p>{STORY}</p><p>{STORY}</p></div>{beside}</main></body>");
        let text = main_text(&html(&format!("<div>{details}</div>")));
        assert!(text.contains("two goats") && text.trim_end().ends_with("every joint."), "{text}");
        assert!(!main_text(&html(&format!("<div><a href='/1'>{details}</a></div>"))).contains("oiled oak"));
    }

    #[test]
    fn a_short_row_of_links_inside_the_text_is_no_text() {
        let text = main_text(&format!("<body><div><p>{STORY}</p><div><a href='/a'>Tw</a> <a href='/b'>Fb</a> <a href='/c'>Rss</a></div><p>{STORY} <a href='/x'>More about goats</a></p></div></body>"));
        assert!(!text.contains("Rss") && text.contains("More about goats"), "{text}");
    }

    #[test]
    fn the_frame_goes_and_the_record_stays() {
        let html = "<html><head><title>Order</title></head><body><header><h1>Shop</h1><nav><a href='/4'>Customers</a></nav></header><aside>Side</aside>\
                    <main><header><h2>Order 1</h2></header><table><tr><td>Total</td><td>$9</td></tr></table><aside>Gift note</aside></main>\
                    <div role='contentinfo'>Address 1220 Larkspur Ave</div></body></html>";
        let page = without_frame(html);
        for kept in ["<title>Order</title>", "Order 1", "Total", "Gift note"] {
            assert!(page.contains(kept), "{kept} is missing in {page}");
        }
        for frame in ["Shop", "Customers", "Side", "Larkspur"] {
            assert!(!page.contains(frame), "{frame} is still in {page}");
        }
        // 틀을 밝히지 않은 쪽, 전부 틀 안에 쓴 쪽은 그대로 둔다
        for same in ["<div>Menu</div><p>Text</p>", "<body><header><p>Everything is here</p></header></body>", ""] {
            assert_eq!(without_frame(same), same);
        }
        let deep = format!("<body><nav>Menu</nav>{}{STORY}{}</body>", "<div>".repeat(20_000), "</div>".repeat(20_000));
        assert!(without_frame(&deep).contains("two goats"));
    }

    #[test]
    fn copes_with_empty_and_very_deep_pages() {
        assert_eq!(main_text(""), "");
        assert!(!main_html("<p>a &lt;b&gt; &amp; c</p>").contains("<b>"));
        let deep = format!("<body>{}{STORY}{}</body>", "<div>".repeat(20_000), "</div>".repeat(20_000));
        assert!(main_text(&deep).contains("two goats"));
        assert!(main_html(&deep).contains("two goats"));
    }
}
