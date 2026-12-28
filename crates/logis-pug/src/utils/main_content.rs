//! 웹페이지의 본문만 고른다. 사이트 이름, class, 낱말을 보지 않고 글의 분포만 본다.
//!
//! 1. 화면에 글로 나오지 않는 것과 둘레 장치(메뉴, 바닥글, 입력칸)를 뺀다.
//! 2. `body`에서 내려가며, 링크 밖 글의 [`SHARE`] 이상이 자식 하나에 모여 있는 동안 그 자식으로 들어간다.
//! 3. 다시 올라오며, 상자 밖에 두고 온 제목과 바로 곁의 글을 되찾는다.
//! 4. 남은 상자 안에서 글의 [`LINKY`] 넘게가 링크인 묶음(관련 글, 태그 목록)을 뺀다.

pub use ego_tree::NodeId;
use ego_tree::NodeRef;
use super::main_blocks::{self, MainBlocks};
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
    /// 덩어리마다 골랐으면 남는 것은 이것뿐이다
    only: Option<HashSet<NodeId>>,
}

/// 버리면 되찾을 수 없는 자리에서는 이 점수만 넘어도 본문일 수 있다고 본다
const MAY_BE: f32 = 0.1;

/// 쪽에서 본문을 고른다. 본문을 뽑는 문([`main_text`], [`main_html`], [`main_markdown`])이 모두 이것 하나를 쓴다.
/// 상자의 규칙이 먼저 고르고, 작은 순환망([`MainBlocks`])이 그것까지 보고 덩어리마다 정한다. 망이 고른 것이 없으면 규칙의 답이다.
fn choose_main(page: &Html) -> Option<Choice<'_>> {
    choose_blocks(page, &|net, scores, letters| net.choose(scores, letters))
}

fn choose_blocks<'a>(page: &'a Html, choose: &dyn Fn(&MainBlocks, &[f32], &[usize]) -> Vec<bool>) -> Option<Choice<'a>> {
    let rule = choose_box(page)?;
    let body = *page.select(&Selector::parse("body").ok()?).next()?;
    let (blocks, kept, net) = (main_blocks::blocks(body), rule.kept(), MainBlocks::own());
    let scores = net.scores(&main_blocks::features(body, &blocks, |b| kept.contains(&b.node.id())));
    let letters: Vec<usize> = blocks.iter().map(|b| b.text.chars().count()).collect();
    let mut only = HashSet::new();
    let mut chosen = choose(net, &scores, &letters);
    whole_tables(&blocks, &letters, &mut chosen);
    for (block, _) in blocks.iter().zip(chosen).filter(|(_, chosen)| *chosen) {
        only.extend(block.node.descendants().map(|n| n.id()));
        only.extend(block.node.ancestors().take_while(|n| n.value().is_element()).map(|n| n.id()));
    }
    if only.is_empty() { Some(rule) } else { Some(Choice { parts: vec![body], amounts: rule.amounts, only: Some(only) }) }
}

/// 자료를 담은 표는 조각내지 않는다: 글의 절반이 뽑혔으면 모두, 아니면 하나도 남기지 않는다. 표나 문단을 품은 표는 자리를 잡으려고 쓴 것이라 덩어리마다 본다
fn whole_tables(blocks: &[main_blocks::Block<'_>], letters: &[usize], chosen: &mut [bool]) {
    let mut tables: HashMap<NodeId, Vec<usize>> = HashMap::new();
    for (k, block) in blocks.iter().enumerate() {
        if let Some(table) = std::iter::once(block.node).chain(block.node.ancestors()).find(|n| tag(n) == "table") {
            tables.entry(table.id()).or_default().push(k);
        }
    }
    for rows in tables.into_values() {
        let plain = rows.len() > 1 && rows.iter().all(|&k| matches!(tag(&blocks[k].node), "tr" | "td" | "th"));
        let all: usize = rows.iter().map(|&k| letters[k]).sum();
        let kept: usize = rows.iter().filter(|&&k| chosen[k]).map(|&k| letters[k]).sum();
        if plain && kept > 0 {
            for k in rows { chosen[k] = 2 * kept >= all }
        }
    }
}

/// 글이 가장 많이 모인 상자와 그것에 딸린 것.
fn choose_box(page: &Html) -> Option<Choice<'_>> {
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
    let (parts, titles) = with_what_belongs_to_it(main, body, &amounts);
    // 제목 때문에 되찾은 상자에서 표는 제목이 아니다: 찾기 도움말 같은 둘레의 표가 딸려 온다
    for table in titles.iter().flat_map(|title| title.descendants()).filter(|n| tag(n) == "table") {
        amounts.remove(&table.id());
    }
    Some(Choice { parts, amounts, only: None })
}

impl Choice<'_> {
    /// 남는 것 모두: 고른 상자들과 그 안에서 빼지 않은 것
    fn kept(&self) -> HashSet<NodeId> {
        let (mut out, mut open) = (HashSet::new(), self.parts.clone());
        while let Some(n) = open.pop() {
            if self.keeps(&n) {
                out.insert(n.id());
                open.extend(n.children());
            }
        }
        out
    }

    fn keeps(&self, n: &NodeRef<'_, Node>) -> bool {
        if let Some(only) = &self.only {
            // 고른 덩어리 사이의 빈칸과 줄바꿈도 남긴다. 빼면 이웃한 낱말이 붙는다
            let gap = n.value().as_text().is_some_and(|t| t.trim().is_empty()) || tag(n) == "br" && !main_blocks::unseen(n);
            return gap || only.contains(&n.id()) && !main_blocks::unseen(n);
        }
        if n.value().is_text() || self.parts.iter().any(|part| part.id() == n.id()) {
            return true;
        }
        let Some(&(plain, link)) = self.amounts.get(&n.id()) else { return false };
        // 적은 그대로 두라고 쪽이 말한 글(`pre`)은 링크가 많아도 메뉴가 아니다
        if link as f32 <= LINKY * (plain + link) as f32 || PARTS.contains(&tag(n)) || tag(n) == "pre" {
            return true;
        }
        let links = || n.descendants().filter(|d| tag(d) == "a" && self.amounts.contains_key(&d.id())).count();
        link <= SHORT_INSIDE && links() < MANY
    }
}

/// 고른 상자에서 `body`까지 올라오며 두고 온 것을 되찾는다. 상자는 글이 가장 많이 모인 곳이라, 제목은 흔히 그 앞 형제 상자에 있고
/// 상품이나 목록의 쪽은 나머지 글이 바로 곁 상자에 있다. 쪽에 놓인 순서대로 모두와, 그 가운데 제목만 보고 데려온 것.
fn with_what_belongs_to_it<'a>(main: NodeRef<'a, Node>, body: NodeRef<'a, Node>, amounts: &HashMap<NodeId, Amount>) -> (Vec<NodeRef<'a, Node>>, Vec<NodeRef<'a, Node>>) {
    let titled = |n: &NodeRef<'_, Node>| n.descendants().any(|d| tag(&d) == "h1" && amounts.contains_key(&d.id()));
    let least = (BESIDE as f32).max(BESIDE_SHARE * amounts.get(&main.id()).map_or(0, |a| a.0) as f32);
    let (mut parts, mut titles, mut here, mut has_title, mut height) = (vec![main], Vec::new(), main, titled(&main), 0);
    while let Some(parent) = here.parent().filter(|_| here.id() != body.id()) {
        let (mut before, mut after, mut passed) = (Vec::new(), Vec::new(), false);
        for c in parent.children() {
            if c.id() == here.id() {
                passed = true;
                continue;
            }
            let Some(&(plain, link)) = amounts.get(&c.id()).filter(|a| a.0 + a.1 > 0) else { continue };
            // 가게 이름을 메뉴 띠 안의 h1로 적는 곳이 있다. 그 띠는 제목이 아니라 메뉴다
            let title = !passed && !has_title && plain + link <= TITLE && link as f32 <= LINKY * (plain + link) as f32 && titled(&c);
            let text = height < NEAR && plain as f32 >= least && link as f32 <= BESIDE_SHARE * (plain + link) as f32;
            titles.extend((title && !text).then_some(c));
            if title || text {
                if passed { after.push(c) } else { before.push(c) }
            }
        }
        has_title = has_title || before.iter().any(titled);
        before.append(&mut parts);
        before.append(&mut after);
        (parts, here, height) = (before, parent, height + 1);
    }
    (parts, titles)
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

/// 입력칸이 이만큼 있으면 값을 폼으로 보여 주는 쪽이다. 값이 글이 아니라 칸 안에 있어 글의 분포로는 본문을 모른다
const FORM: usize = 8;
/// 고른 상자들이 쪽의 링크 밖 글을 이만큼은 담아야 본문을 찾았다고 본다
const MOST: f32 = 0.5;
/// 저작권 줄에 적히는 말. 뜻이 아니라 관례로 굳은 글이라 낱말로 안다
const NOTICES: &[&str] = &[
    "©", "copyright", "rights reserved", "rechte vorbehalten", "derechos reservados", "droits réservés", "diritti riservati", "direitos reservados",
    "rechten voorbehouden", "práva vyhrazena", "الحقوق محفوظة", "版权所有", "保留所有权利", "無断転載", "無断複写", "무단 전재", "무단전재", "무단 복제", "저작권",
];
/// 저작권 줄을 담은 상자가 이보다 길면 바닥글이 아니라 글이다 (글자 수)
const NOTICE: usize = 600;

/// 값을 담은 입력칸. 단추와 고르는 점은 화면을 움직이는 것이지 기록이 아니다
fn holds_a_value(n: &NodeRef<'_, Node>) -> bool {
    n.value().as_element().is_some_and(|e| match e.name() {
        "textarea" => true,
        "input" => !matches!(e.attr("type").unwrap_or("text"), "hidden" | "submit" | "button" | "reset" | "image" | "search" | "checkbox" | "radio") && e.attr("value").is_some_and(|v| !v.trim().is_empty()),
        _ => false,
    })
}

/// 상자가 기록을 담았다는 표시: 표, 라벨과 값의 목록, 값이 든 입력칸. 표의 머리글은 차례를 바꾸는 링크로 되어 있어도 그 기록의 라벨이다
fn holds_a_record(n: &NodeRef<'_, Node>) -> bool {
    tag(n) == "thead" || n.descendants().any(|d| matches!(tag(&d), "table" | "dl") || holds_a_value(&d))
}

/// 스스로 밝히지 않았어도 메뉴임이 분명한 상자: 글의 절반 넘게가 링크이고, 링크가 [`MANY`]개는 되고, 그 링크의 절반도 기록을 가리키지 않는다.
/// 번호가 적힌 링크, 주소가 `?it_id=CL2`처럼 무엇 하나를 집는 링크는 기록의 값이다.
fn sure_menu(n: &NodeRef<'_, Node>) -> bool {
    let links: Vec<_> = n.descendants().filter(|d| tag(d) == "a").collect();
    let to_a_record = |a: &&NodeRef<'_, Node>| {
        let text: String = a.descendants().filter_map(|d| d.value().as_text().map(|t| t.to_string())).collect();
        let words: Vec<&str> = text.split_whitespace().collect();
        let digits = |word: &str| word.chars().filter(|c| c.is_numeric()).count();
        // "3번째 분류"의 숫자는 차례이고, `A-1001`과 `주문 20260617`의 숫자는 이름이다
        words.iter().any(|word| digits(word) >= 3 || words.len() == 1 && digits(word) > 0) || a.value().as_element().and_then(|e| e.attr("href")).is_some_and(|href| href.contains('='))
    };
    links.len() >= MANY && 2 * links.iter().filter(to_a_record).count() < links.len() && !holds_a_record(n)
}

/// 본문 뒤에 선 저작권 줄의 상자: 가게의 주소와 전화가 여기 적혀 기록의 값과 다툰다
fn notice(n: &NodeRef<'_, Node>, amount: Amount) -> bool {
    amount.0 + amount.1 <= NOTICE && !holds_a_record(n) && {
        let text: String = n.descendants().filter_map(|d| d.value().as_text().map(|t| t.to_lowercase())).collect::<Vec<_>>().join(" ");
        NOTICES.iter().any(|words| text.contains(words))
    }
}

/// 어디가 틀인지 밝히지 않은 쪽에서 메뉴와 저작권 줄이 **분명한** 상자만 뺀다. 본문의 상자에 들지 못했다는 것은 까닭이 되지 못한다:
/// 긴 메모 곁의 주문 번호, 링크로 적은 상품 이름, 상자들 사이에 그냥 놓인 합계도 본문 상자 밖에 있고, 기록의 값은 잃으면 되찾을 수 없다.
/// 규칙이 쪽 글의 [`MOST`]도 담지 못해 본문을 모르면, 작은 순환망도 본문을 보지 못한 메뉴여야 뺀다. 폼인 쪽과 벗길 것이 없는 쪽은 `None`.
fn without_unnamed_frame(page: &mut Html) -> Option<String> {
    let controls = page.tree.nodes().filter(|n| ["input", "select", "textarea"].contains(&tag(n)) && n.value().as_element().is_none_or(|e| e.attr("type") != Some("hidden"))).count();
    if controls >= FORM {
        return None;
    }
    let outside: Vec<NodeId> = {
        let choice = choose_box(page)?;
        let body = choice.parts[0].ancestors().chain([choice.parts[0]]).find(|n| tag(n) == "body")?;
        let plain = |id: NodeId| choice.amounts.get(&id).map_or(0, |a| a.0);
        let found = choice.parts.iter().map(|part| plain(part.id())).sum::<usize>() as f32 >= MOST * plain(body.id()).max(1) as f32;
        let kept: HashSet<NodeId> = choice.parts.iter().map(|part| part.id()).collect();
        let path: HashSet<NodeId> = choice.parts.iter().flat_map(|part| part.ancestors()).map(|n| n.id()).chain(kept.iter().copied()).collect();
        let seen = if found { None } else { Some(choose_blocks(page, &|_, scores, _| scores.iter().map(|score| *score > MAY_BE).collect())?.only?) };
        let links = link_boxes(page);
        let (mut out, mut open, mut passed) = (Vec::new(), vec![body], false);
        while let Some(n) = open.pop() {
            passed |= kept.contains(&n.id());
            let Some(&amount) = choice.amounts.get(&n.id()) else { continue };
            let on_the_way = path.contains(&n.id());
            let unread = seen.as_ref().is_none_or(|only| !only.contains(&n.id()));
            if !on_the_way && unread && (links.contains(&n.id()) && sure_menu(&n) || passed && notice(&n, amount)) {
                out.push(n.id());
            } else if !(found && kept.contains(&n.id())) {
                open.extend(n.children().rev());
            }
        }
        out
    };
    for id in &outside {
        if let Some(mut node) = page.tree.get_mut(*id) {
            node.detach();
        }
    }
    (!outside.is_empty()).then(|| page.html())
}

/// 사이트의 틀을 벗긴 쪽. 본체를 잃을 수 있는 선택은 하지 않는다: 쪽이 틀을 밝혔으면 밝힌 것만 빼고, 밝히지 않았으면 메뉴와 저작권 줄이 분명한 상자만 뺀다.
/// 다 빼고 남는 글이 없으면 (쪽 전체를 틀 안에 쓴 쪽) 그대로 돌려준다.
pub fn without_frame(html: &str) -> String {
    let mut page = Html::parse_document(html);
    if page.tree.nodes().any(|n| is_frame(&n)) {
        return without_named_frame(html);
    }
    without_unnamed_frame(&mut page).unwrap_or_else(|| html.to_string())
}

/// 쪽이 스스로 틀이라고 밝힌 것만 벗긴 쪽.
pub fn without_named_frame(html: &str) -> String {
    let mut page = Html::parse_document(html);
    let frame: Vec<NodeId> = page.tree.nodes().filter(is_frame).map(|n| n.id()).collect();
    if frame.is_empty() {
        return html.to_string();
    }
    for id in &frame {
        if let Some(mut node) = page.tree.get_mut(*id) {
            node.detach();
        }
    }
    let body = Selector::parse("body").ok().and_then(|s| page.select(&s).next().map(|b| b.text().any(|t| !t.trim().is_empty())));
    if body != Some(true) {
        return html.to_string();
    }
    page.html()
}

/// 본문의 글. 글 조각마다 한 줄이다.
pub fn main_text(html: &str) -> String {
    let page = Html::parse_document(html);
    choose_main(&page).map(|choice| as_text(&choice)).unwrap_or_default()
}

fn as_text(choice: &Choice<'_>) -> String {
    let mut out = String::new();
    let mut open: Vec<_> = choice.parts.iter().rev().copied().collect();
    while let Some(n) = open.pop() {
        if let Node::Text(t) = n.value() {
            let text = t.trim();
            if !text.is_empty() && choice.keeps(&n) {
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
    let page = Html::parse_document(html);
    choose_main(&page).map(|choice| as_html(&choice)).unwrap_or_default()
}

fn as_html(choice: &Choice<'_>) -> String {
    enum Step<'a> {
        Open(NodeRef<'a, Node>),
        Close(&'a str),
    }
    let mut out = String::new();
    let mut steps: Vec<_> = choice.parts.iter().rev().copied().map(Step::Open).collect();
    while let Some(step) = steps.pop() {
        match step {
            Step::Close(name) => out.extend(["</", name, ">"]),
            Step::Open(n) => match n.value() {
                // 고른 상자 안에 그냥 놓인 글도 망이 버렸으면 버린다
                Node::Text(t) if choice.keeps(&n) => out.push_str(&escape(t, false)),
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

/// 본문을 Markdown으로 낸다. 고르는 것은 [`main_text`]와 같고, 쪽의 수식을 먼저 글로 바꿔 둔다.
pub fn main_markdown(html: &str) -> String {
    let mut page = Html::parse_document(html);
    super::markdown::with_formulas(&mut page);
    // 달러 사이를 식으로 그려 주는 도구를 부르는 쪽에서는 달러가 식의 표시다
    let dollars = ["MathJax", "renderMathInElement"].iter().any(|tool| html.contains(tool));
    choose_main(&page).map(|choice| super::markdown::write(&choice.parts, &|n| choice.keeps(n), dollars)).unwrap_or_default()
}

/// 쪽의 글 덩어리마다 (글, [`super::main_blocks`]의 수, 규칙이 골랐는가). 작은 순환망을 가르칠 때와 쓸 때가 이것 하나를 쓴다.
pub fn page_blocks(html: &str) -> Vec<(String, Vec<f32>, bool)> {
    let page = Html::parse_document(html);
    let Some(body) = Selector::parse("body").ok().and_then(|body| page.select(&body).next()) else { return Vec::new() };
    let blocks = super::main_blocks::blocks(*body);
    let kept = choose_box(&page).map(|choice| choice.kept()).unwrap_or_default();
    let chosen = |block: &super::main_blocks::Block<'_>| kept.contains(&block.node.id());
    let numbers = super::main_blocks::features(*body, &blocks, chosen);
    blocks.into_iter().zip(numbers).map(|(block, numbers)| { let by_rule = chosen(&block); (block.text, numbers, by_rule) }).collect()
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

    /// 상자의 규칙만의 답: 망이 보는 수의 하나이고, 망이 아무것도 고르지 않은 쪽의 답이다
    fn by_rule(html: &str) -> String {
        let page = Html::parse_document(html);
        let kept = choose_box(&page).map(|choice| choice.kept()).unwrap_or_default();
        page.tree.nodes().filter(|n| kept.contains(&n.id())).filter_map(|n| n.value().as_text().map(|t| format!("{}\n", t.trim()))).collect()
    }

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
    fn a_menu_that_does_not_say_so_goes_and_a_form_stays_whole() {
        let menu: String = ["Orders", "Goods", "Coupons", "Events", "Reviews", "Settings"].iter().map(|name| format!("<div><a href='/{name}'>{name}</a></div>")).collect();
        let row = |label: &str, value: &str| format!("<tr><td>{label}</td><td>{value}</td></tr>");
        let rows = [row("Order", "20260617-300284"), row("Total", "$33.41"), row("Ship to", "6984 Cedar Ln, Portland, OR 97205"), row("Memo", "<input type='text' value='leave at the door'>")].concat();
        let page = format!("<body><div>{menu}</div><div><h1>Order details</h1><table>{rows}</table></div><div>Copperleaf Goods, all rights reserved</div></body>");
        let kept = without_frame(&page);
        for value in ["Order details", "20260617-300284", "$33.41", "97205", "leave at the door"] {
            assert!(kept.contains(value), "{value} is missing in {kept}");
        }
        assert!(!kept.contains("Reviews") && !kept.contains("rights reserved"), "{kept}");
        let named = page.replace(&menu, &format!("<div><h1>Copperleaf ADMIN</h1>{menu}</div>")).replace("<h1>Order details</h1>", "<p>Order details</p>");
        assert!(!without_frame(&named).contains("Reviews"), "the name of the shop does not bring its menu back");
        let fields: String = (0..9).map(|i| format!("<p>Field {i} <input name='f{i}' value='v{i}'></p>")).collect();
        let form = format!("<body><div>{menu}</div><div><p>{STORY}</p></div><div>{fields}</div></body>");
        assert_eq!(without_frame(&form), form, "the values of a form are no text, so nobody knows where its body is");
    }

    /// 본문의 상자에 들지 못한 것을 모두 지우던 때에는 긴 메모 하나가 곁의 번호와 합계를 모두 지웠다 (2026-12-27에 다른 눈이 찾은 모양들)
    #[test]
    fn what_stands_beside_a_long_text_is_no_frame() {
        let memo = format!("<div><p>{STORY}</p></div>");
        let menu: String = ["Orders", "Goods", "Coupons", "Events"].iter().map(|name| format!("<li><a href='/admin/{name}'>{name}</a></li>")).collect();
        for (what, body, values) in [
            ("a list of labels", format!("<h1>Order</h1><dl><dt>Order number</dt><dd>20260617-300284</dd><dt>Total</dt><dd>$33.41</dd><dt>Memo</dt><dd>{STORY}</dd></dl>"), vec!["20260617-300284", "$33.41", "Memo"]),
            ("a short card", format!("<div><div><p>Order number 20260617-300284</p><p>Total $33.41</p></div>{memo}</div>"), vec!["20260617-300284", "$33.41"]),
            ("values that are links", "<div><a href='/orders/1'>20260617-300284</a></div><div><h1><a href='/goods/1'>Oak stool</a></h1></div><div><p>Total $42.10</p></div>".to_string(), vec!["20260617-300284", "Oak stool", "$42.10"]),
            ("fields to fill in", format!("<div><label>Tracking number <input value='306689037496'></label><label>Status <select><option selected>Shipped</option></select></label></div>{memo}"), vec!["306689037496", "Shipped"]),
            ("loose text", format!("<div>Order number: 20260617-300284<br>Total: $33.41{memo}</div>"), vec!["20260617-300284", "$33.41"]),
            ("a title that is no h1", format!("<div><h2>Oak stool</h2>{memo}</div>"), vec!["Oak stool"]),
            ("goods as links", format!("<div>{memo}</div><ul><li><a href='/goods/edit?it_id=KR1'>Oak stool</a></li><li><a href='/goods/edit?it_id=KR2'>Ash bench</a></li><li><a href='/goods/edit?it_id=KR3'>Elm table</a></li></ul>"), vec!["Oak stool", "Elm table"]),
            ("numbers as links", format!("<div>{memo}</div><div><a href='/o/1'>A-1001</a><a href='/o/2'>A-1002</a><a href='/o/3'>A-1003</a></div>"), vec!["A-1001", "A-1003"]),
            ("a menu before all of it", format!("<ul>{menu}</ul><div><div><p>Total $33.41</p></div>{memo}</div><div><p>Shop Inc. 1220 Larkspur Ave</p><p>All rights reserved.</p></div>"), vec!["$33.41"]),
        ] {
            let kept = without_frame(&format!("<body>{body}</body>"));
            for value in values.into_iter().chain(["two goats"].into_iter().filter(|_| body.contains("two goats"))) {
                assert!(kept.contains(value), "{what}: {value} is missing in {kept}");
            }
            for frame in ["Coupons", "Larkspur"] {
                assert!(!kept.contains(frame), "{what}: {frame} is still in {kept}");
            }
        }
    }

    /// 규칙은 글이 가장 많은 상자 하나를 고르는데, 이 쪽에서는 글이 형제 상자 여럿에 고르게 나뉘어 어느 상자도 쪽을 대표하지 못한다
    #[test]
    fn the_net_chooses_block_by_block_and_the_app_loses_only_menus() {
        let menu: String = (0..14).map(|i| format!("<li><a href='/{i}'>Section number {i}</a></li>")).collect();
        let story: String = (0..6).map(|i| format!("<section><h2>Day {i}</h2><p>{STORY}</p><p>{STORY}</p></section>")).collect();
        let page = Html::parse_document(&format!("<body><div><ul>{menu}</ul></div><div><h1>Island diary</h1>{story}</div><div><ul>{menu}</ul></div></body>"));
        let choice = choose_main(&page).unwrap();
        let body = *page.select(&Selector::parse("body").unwrap()).next().unwrap();
        let blocks = main_blocks::blocks(body);
        let scores = MainBlocks::own().scores(&main_blocks::features(body, &blocks, |_| false));
        let mean = |menu: bool| { let s: Vec<f32> = blocks.iter().zip(&scores).filter(|(b, _)| b.text.starts_with("Section") == menu).map(|(_, s)| *s).collect(); s.iter().sum::<f32>() / s.len() as f32 };
        assert!(mean(false) > 2.0 * mean(true), "text {} against menu {}", mean(false), mean(true));
        assert!(choice.kept().len() > 10);
        let text = main_text(&page.html());
        assert!(text.contains("Island diary") && text.matches("two goats").count() == 12 && !text.contains("Section number"), "{text}");
        let read = without_frame(&page.html());
        assert!(!read.contains("Section number") && (0..6).all(|i| read.contains(&format!("Day {i}"))) && read.contains("Island diary"), "the app loses the menus and nothing else: {read}");
    }

    #[test]
    fn the_title_outside_the_box_comes_back_and_the_title_of_another_story_does_not() {
        let body = |before: &str, inside: &str| format!("<body><div><a href='/'>Home</a></div><div>{before}<div><div>{inside}<p>{STORY}</p><p>{STORY}</p></div></div></div></body>");
        let text = by_rule(&body("<header><h1>Island ferry</h1><span>by the harbour master</span></header>", ""));
        assert!(text.starts_with("Island ferry\n") && text.contains("harbour master") && !text.contains("Home"), "{text}");
        assert!(!by_rule(&body("<div><h1>Our shop</h1></div>", "<h1>Island ferry</h1>")).contains("Our shop"), "the box has its own title");
        let long = format!("<div><h1>Another story</h1><a href='/o'>{}</a></div>", "about a lighthouse ".repeat(100));
        let page = Html::parse_document(&body(&long, ""));
        let by_rule = choose_box(&page).unwrap();
        let title = page.select(&Selector::parse("h1").unwrap()).next().unwrap().id();
        assert!(!by_rule.kept().contains(&title), "a long box with a title is a story of its own");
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
    fn a_table_does_not_come_along_with_a_title_and_a_pre_of_links_is_no_menu() {
        let help = "<table><tr><td>AND</td><td>both words</td></tr><tr><td>OR</td><td>either word</td></tr></table>";
        let links: String = (0..6).map(|i| format!("<a href='/{i}'>section number {i} of the act</a> ")).collect();
        let html = format!("<body><header><h1>Island ferry</h1>{help}</header><div><div><p>{STORY}</p><pre>{links}</pre><p>{STORY}</p></div></div></body>");
        let text = main_text(&html);
        assert!(text.contains("Island ferry") && text.contains("section number 5") && !text.contains("either word"), "{text}");
        let inside = main_text(&format!("<body><div><h1>Island ferry</h1><p>{STORY}</p>{help}</div></body>"));
        assert!(inside.contains("either word"), "{inside}");
    }

    #[test]
    fn the_headings_of_a_table_stay_when_they_are_links_that_sort() {
        let head: String = ["Item", "Quantity", "Amount"].iter().map(|name| format!("<th><a href='/sort/{name}'>{name}</a></th>")).collect();
        let table = format!("<table><thead><tr>{head}</tr></thead><tbody><tr><td>Oak stool</td><td>2</td><td>$42</td></tr><tr><td>Ash bench</td><td>1</td><td>$77</td></tr></tbody></table>");
        for memo in ["", STORY, &STORY.repeat(6)] {
            let kept = without_frame(&format!("<body><div><div><h1>Order 20260617-300284</h1><p>{memo}</p></div><div>{table}</div></div></body>"));
            assert!(["Item", "Quantity", "Amount", "Oak stool"].iter().all(|word| kept.contains(word)), "{kept}");
        }
    }

    #[test]
    fn loose_text_that_was_not_chosen_is_written_nowhere() {
        let page = Html::parse_document(&format!("<body><div>Home | News | Shop<p>{STORY}</p> <p>{STORY}</p>Share this</div></body>"));
        let mut choice = choose_box(&page).unwrap();
        choice.only = Some(page.tree.nodes().filter(|n| n.value().is_element() || n.parent().is_some_and(|p| tag(&p) == "p")).map(|n| n.id()).collect());
        for said in [as_text(&choice), as_html(&choice), super::super::markdown::write(&choice.parts, &|n| choice.keeps(n), false)] {
            assert!(said.matches("two goats").count() == 2 && !said.contains("News") && !said.contains("Share"), "{said}");
        }
    }

    #[test]
    fn words_of_neighbouring_blocks_do_not_run_together() {
        let page = Html::parse_document(&format!("<body><div><p>{STORY}</p> <a>one</a> <a>two</a> <p>{STORY}</p></div></body>"));
        let mut choice = choose_box(&page).unwrap();
        choice.only = Some(page.tree.nodes().filter(|n| !n.value().is_text() || n.value().as_text().is_some_and(|t| !t.trim().is_empty())).map(|n| n.id()).collect());
        let text: String = page.tree.nodes().filter(|n| choice.keeps(n)).filter_map(|n| n.value().as_text().map(|t| t.to_string())).collect();
        assert!(text.contains("one two"), "{text}");
    }

    #[test]
    fn a_table_of_facts_stays_whole_or_goes_whole() {
        let table = "<table><tr><td>Oak stool</td><td>42</td></tr><tr><td>Pine bench</td><td>77</td></tr><tr><td>Tax</td><td>9</td></tr></table>";
        let page = Html::parse_document(&format!("<body>{table}<table><tr><td><p>{STORY}</p></td><td><p>menu</p></td></tr></table></body>"));
        let blocks = main_blocks::blocks(*page.select(&Selector::parse("body").unwrap()).next().unwrap());
        let letters: Vec<usize> = blocks.iter().map(|b| b.text.chars().count()).collect();
        assert_eq!(blocks.len(), 5);
        let settled = |mut chosen: Vec<bool>| { whole_tables(&blocks, &letters, &mut chosen); chosen };
        assert_eq!(settled(vec![true, true, false, true, false]), [true, true, true, true, false], "the last row comes along, the box beside the story does not");
        assert_eq!(settled(vec![false, false, true, false, false]), [false; 5], "one short row is no table");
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
