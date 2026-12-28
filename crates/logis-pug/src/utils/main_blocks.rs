//! 글 덩어리마다 본문일 가능성을 매기는 작은 순환망. 규칙([`super::main_content`])이 고른 것도 수의 하나로 본다.
//!
//! 글의 내용은 보지 않는다. 덩어리마다 [`FEATURES`]가지 수(길이, 링크의 몫, 문장 부호, 제목에서의 거리, 담은 상자들의 크기 …)만 세고,
//! 앞뒤 덩어리를 함께 보는 두 겹의 GRU가 0에서 1 사이의 점수를 낸다. 가르칠 때도 이 파일이 센 수를 쓴다(`examples/main_blocks.rs`):
//! 배운 곳과 쓰는 곳이 다르게 세는 일이 없다.

use ego_tree::{NodeId, NodeRef};
use scraper::Node;
use std::collections::{HashMap, HashSet};

/// 화면에 글로 나오지 않는 것
const UNSEEN: &[&str] = &["script", "style", "noscript", "template", "svg", "head", "iframe", "object", "canvas", "video", "audio", "select"];
/// 안에 다른 덩어리가 없으면 그것이 한 덩어리다
const LEAF: &[&str] = &["p", "li", "tr", "pre", "h1", "h2", "h3", "h4", "h5", "h6", "dt", "dd", "blockquote", "td", "th"];
const SPLITS: &[&str] = &["p", "table", "ul", "ol", "div", "pre"];
const INLINE: &[&str] = &[
    "a", "b", "strong", "i", "em", "u", "span", "font", "small", "big", "sub", "sup", "code", "br", "img", "abbr", "cite", "q", "s", "del", "ins", "mark", "label", "time", "wbr",
    "kbd", "var", "samp", "tt", "bdi", "acronym", "strike",
];
/// 덩어리 자신의 태그. 마지막 자리는 이름 없는 글과 그 밖의 태그다
const OWN: &[&str] = &["p", "li", "tr", "td", "h1", "h2", "h3", "h4", "h5", "div", "span", "a", "dt", "dd", "pre", "blockquote", "th", "label", "strong", "button"];
/// 덩어리가 이 안에 있는가
const WITHIN: &[&str] = &["nav", "footer", "header", "aside", "main", "article", "form", "table", "ul", "ol", "section", "dl", "blockquote", "pre", "button"];
/// 담은 상자를 몇 겹까지 보는가
const ABOVE: usize = 5;
pub const FEATURES: usize = 18 + OWN.len() + 1 + WITHIN.len() + 5 * ABOVE;

fn tag<'a>(node: &NodeRef<'a, Node>) -> &'a str {
    node.value().as_element().map_or("", |e| e.name())
}

pub(super) fn unseen(node: &NodeRef<'_, Node>) -> bool {
    match node.value() {
        Node::Element(e) => {
            UNSEEN.contains(&e.name())
                || e.attr("hidden").is_some()
                || e.attr("aria-hidden") == Some("true")
                || e.attr("style").is_some_and(|s| s.split_whitespace().collect::<String>().contains("display:none"))
        }
        Node::Text(_) => false,
        _ => true,
    }
}

/// 상자 하나에 든 글: 링크 밖의 글자, 링크 안의 글자, 링크의 수, 바로 아래 태그의 수
#[derive(Clone, Copy, Default)]
struct Held {
    plain: usize,
    link: usize,
    links: usize,
    children: usize,
}

/// 쪽을 한 번 훑어 안다: 보이는 것들의 글의 양. 되부르지 않으므로 아주 깊은 쪽에서도 스택이 넘치지 않는다
fn hold<'a>(body: NodeRef<'a, Node>) -> (HashMap<NodeId, Held>, Vec<NodeRef<'a, Node>>) {
    let (mut order, mut at) = (vec![body], 0);
    while at < order.len() {
        order.extend(order[at].children().filter(|c| !unseen(c) && c.value().is_element()));
        at += 1;
    }
    let mut held: HashMap<NodeId, Held> = HashMap::with_capacity(order.len());
    for n in order.iter().rev() {
        let mut sum = Held::default();
        for c in n.children() {
            if let Node::Text(t) = c.value() {
                sum.plain += t.trim().chars().count();
            } else if let Some(&inner) = held.get(&c.id()) {
                sum.children += 1;
                sum.links += inner.links + usize::from(tag(&c) == "a");
                if tag(&c) == "a" {
                    sum.link += inner.plain + inner.link;
                } else {
                    sum.plain += inner.plain;
                    sum.link += inner.link;
                }
            }
        }
        held.insert(n.id(), sum);
    }
    (held, order)
}

/// 한 덩어리: 상자 하나이거나, 상자들 사이에 그냥 놓인 글이다
pub struct Block<'a> {
    pub node: NodeRef<'a, Node>,
    pub text: String,
    /// 링크 안에 든 글자의 몫
    linked: f32,
}

/// 보이는 글을 이어 빈칸 하나씩으로 다듬는다
fn words(node: NodeRef<'_, Node>, held: &HashMap<NodeId, Held>) -> String {
    let (mut out, mut open) = (String::new(), vec![node]);
    while let Some(n) = open.pop() {
        if let Node::Text(t) = n.value() {
            for word in t.split_whitespace() {
                if !out.is_empty() {
                    out.push(' ');
                }
                out.push_str(word);
            }
        } else if held.contains_key(&n.id()) {
            open.extend(n.children().rev().filter(|c| !unseen(c)));
        }
    }
    out
}

/// 이름 있는 HTML 태그가 아닌 것(`x-price`)은 글의 일부로 본다
fn inline(name: &str) -> bool {
    INLINE.contains(&name) || name.contains('-')
}

pub fn blocks<'a>(body: NodeRef<'a, Node>) -> Vec<Block<'a>> {
    let (held, order) = hold(body);
    // 상자마다: 안에 덩어리를 가르는 태그가 있는가, 글의 일부가 아닌 태그가 있는가
    let mut inside: HashMap<NodeId, (bool, bool)> = HashMap::with_capacity(order.len());
    for n in order.iter().rev() {
        let mut found = (false, false);
        for c in n.children() {
            if let Some(&(splits, boxes)) = inside.get(&c.id()) {
                found.0 |= splits || SPLITS.contains(&tag(&c));
                found.1 |= boxes || !inline(tag(&c));
            }
        }
        inside.insert(n.id(), found);
    }
    let (mut out, mut open) = (Vec::new(), vec![body]);
    while let Some(n) = open.pop() {
        let loose = n.value().is_text();
        let whole = loose || n.id() != body.id() && { let (splits, boxes) = inside[&n.id()]; LEAF.contains(&tag(&n)) && !splits || !boxes };
        if whole {
            let text = words(n, &held);
            if !text.is_empty() {
                let h = held.get(&n.id()).copied().unwrap_or_default();
                let linked = if tag(&n) == "a" { 1.0 } else { h.link as f32 / (h.plain + h.link).max(1) as f32 };
                out.push(Block { node: n, text, linked });
            }
        } else {
            open.extend(n.children().rev().filter(|c| c.value().is_text() || held.contains_key(&c.id())));
        }
    }
    out
}

const ENDS: &str = ".!?。！？…:：;؟।";
const COMMAS: &str = ",，、،";

fn log(x: usize) -> f32 {
    (x as f32).ln_1p() / 8.0
}

/// 덩어리마다의 수. `chosen`: 규칙이 본문으로 고른 덩어리인가
pub fn features(body: NodeRef<'_, Node>, blocks: &[Block<'_>], chosen: impl Fn(&Block<'_>) -> bool) -> Vec<Vec<f32>> {
    let (held, _) = hold(body);
    let whole = held.get(&body.id()).copied().unwrap_or_default();
    let (all, count) = ((whole.plain + whole.link).max(1) as f32, blocks.len());
    let paths: Vec<String> = blocks.iter().map(|b| b.node.ancestors().take(4).map(|a| tag(&a)).chain([tag(&b.node)]).collect::<Vec<_>>().join("/")).collect();
    let (mut same_path, mut same_text): (HashMap<&str, usize>, HashMap<&str, usize>) = Default::default();
    for (block, path) in blocks.iter().zip(&paths) {
        *same_path.entry(path).or_default() += 1;
        *same_text.entry(&block.text).or_default() += 1;
    }
    let title = blocks.iter().position(|b| tag(&b.node) == "h1");
    let mut before = 0usize;
    blocks.iter().zip(&paths).enumerate().map(|(i, (block, path))| {
        let letters: Vec<char> = block.text.chars().collect();
        let n = letters.len().max(1);
        let share = |test: &dyn Fn(char) -> bool| letters.iter().filter(|c| test(**c)).count() as f32 / n as f32;
        let above: Vec<NodeRef<'_, Node>> = block.node.ancestors().take_while(|a| a.value().is_element()).collect();
        let names: HashSet<&str> = above.iter().map(tag).chain([tag(&block.node)]).collect();
        let mut f = vec![
            log(n),
            log(block.text.split(' ').count()),
            block.linked,
            f32::from(letters.last().is_some_and(|c| ENDS.contains(*c))),
            share(&|c| ENDS.contains(c) || COMMAS.contains(c)),
            share(&|c| c.is_numeric()),
            share(&|c| c.is_uppercase()),
            f32::from(block.text.contains(['©', '|'])),
            i as f32 / count as f32,
            log(count),
            before as f32 / all,
            above.len() as f32 / 20.0,
            log(same_path[path.as_str()]),
            same_path[path.as_str()] as f32 / count as f32,
            f32::from(same_text[block.text.as_str()] > 1),
            f32::from(chosen(block)),
            f32::from(title.is_some_and(|t| i >= t)),
            title.map_or(0.0, |t| (i as f32 - t as f32) / count as f32),
        ];
        f.extend(OWN.iter().map(|own| f32::from(*own == tag(&block.node))));
        f.push(f32::from(!OWN.contains(&tag(&block.node))));
        f.extend(WITHIN.iter().map(|w| f32::from(names.contains(w))));
        let inner: Vec<Held> = above.iter().take_while(|a| held.contains_key(&a.id())).map(|a| held[&a.id()]).collect();
        for k in 0..ABOVE {
            let h = inner.get(k).copied().unwrap_or(whole);
            f.extend([log(h.plain), h.link as f32 / (h.plain + h.link).max(1) as f32, (h.plain + h.link) as f32 / all, log(h.links), log(h.children)]);
        }
        before += n;
        f
    }).collect()
}

/// 한 방향의 GRU 한 겹: 들어오는 수의 가중치, 앞 상태의 가중치, 두 편향. 문은 PyTorch의 차례(다시, 새로, 지금)다
struct Gru {
    input: Vec<f32>,
    state: Vec<f32>,
    input_bias: Vec<f32>,
    state_bias: Vec<f32>,
}

pub struct MainBlocks {
    width: usize,
    mean: Vec<f32>,
    sd: Vec<f32>,
    first: (Vec<f32>, Vec<f32>),
    layers: Vec<[Gru; 2]>,
    last: (Vec<f32>, f32),
    /// 점수를 얼마나 곧이곧대로 믿는가: 혼자 배운 망은 0이나 1에 너무 가까이 말한다
    temper: f32,
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn times(weights: &[f32], x: &[f32], bias: &[f32]) -> Vec<f32> {
    weights.chunks_exact(x.len()).zip(bias).map(|(row, b)| row.iter().zip(x).map(|(w, x)| w * x).sum::<f32>() + b).collect()
}

impl Gru {
    fn run<'x>(&self, width: usize, rows: impl Iterator<Item = &'x Vec<f32>>) -> Vec<Vec<f32>> {
        let mut state = vec![0.0f32; width];
        rows.map(|x| {
            let (i, s) = (times(&self.input, x, &self.input_bias), times(&self.state, &state, &self.state_bias));
            for k in 0..width {
                let (again, anew) = (sigmoid(i[k] + s[k]), sigmoid(i[width + k] + s[width + k]));
                let now = (i[2 * width + k] + again * s[2 * width + k]).tanh();
                state[k] = (1.0 - anew) * now + anew * state[k];
            }
            state.clone()
        }).collect()
    }
}

impl MainBlocks {
    /// Little-endian: 특징의 수, 폭, 겹의 수(`u32`), 그 뒤로 `f32`: 점수를 믿는 정도, 평균, 표준편차, 첫 표와 편향, 겹마다 앞으로와 거꾸로(네 표씩), 마지막 표와 편향.
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        let word = |at: usize| Some(u32::from_le_bytes(bytes.get(4 * at..4 * at + 4)?.try_into().ok()?) as usize);
        let (features, width, depth) = (word(0)?, word(1)?, word(2)?);
        if features != FEATURES || !(1..=512).contains(&width) || !(1..=8).contains(&depth) || bytes.len() % 4 != 0 {
            return None;
        }
        let numbers: Vec<f32> = bytes[12..].chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
        let mut rest = numbers.iter().all(|x| x.is_finite()).then_some(&numbers[..])?;
        let mut take = |n: usize| { let (head, tail) = rest.split_at_checked(n)?; rest = tail; Some(head.to_vec()) };
        let temper = take(1)?[0];
        let (mean, sd) = (take(features)?, take(features)?);
        let first = (take(features * width)?, take(width)?);
        let mut layers = Vec::new();
        for layer in 0..depth {
            let wide = if layer == 0 { width } else { 2 * width };
            let mut one = || Some(Gru { input: take(3 * width * wide)?, state: take(3 * width * width)?, input_bias: take(3 * width)?, state_bias: take(3 * width)? });
            layers.push([one()?, one()?]);
        }
        let last = (take(2 * width)?, take(1)?[0]);
        rest.is_empty().then_some(Self { width, mean, sd, first, layers, last, temper })
    }

    /// 프로그램에 든 망. Common Crawl의 실제 쪽(벤치마크에 나온 사이트는 모두 뺐다)에 보조 모델이 표시한 본문을 이 파일의 수만 보고 배웠다.
    pub fn own() -> &'static Self {
        static OWN_NET: std::sync::OnceLock<MainBlocks> = std::sync::OnceLock::new();
        OWN_NET.get_or_init(|| Self::from_bytes(include_bytes!("../../assets/main_blocks.f32")).expect("the net is part of the program"))
    }

    pub fn scores(&self, features: &[Vec<f32>]) -> Vec<f32> {
        let mut rows: Vec<Vec<f32>> = features.iter().map(|f| {
            let x: Vec<f32> = f.iter().zip(&self.mean).zip(&self.sd).map(|((x, m), s)| (x - m) / s).collect();
            times(&self.first.0, &x, &self.first.1).into_iter().map(f32::tanh).collect()
        }).collect();
        for [forth, back] in &self.layers {
            let (ahead, mut behind) = (forth.run(self.width, rows.iter()), back.run(self.width, rows.iter().rev()));
            behind.reverse();
            rows = ahead.into_iter().zip(behind).map(|(mut a, b)| { a.extend(b); a }).collect();
        }
        rows.iter().map(|x| sigmoid(x.iter().zip(&self.last.0).map(|(x, w)| x * w).sum::<f32>() + self.last.1)).collect()
    }
}

impl MainBlocks {
    /// 본문인 덩어리들. 문턱은 쪽마다 다르다: 점수가 높은 것부터 더해 가며, 기대되는 F1이 가장 높은 데서 멈춘다.
    /// 뚜렷한 글이 많은 쪽에서는 어중간한 덩어리를 버리고, 모두가 어중간한 쪽(기록이나 강좌의 긴 목록)에서는 함께 남긴다.
    pub fn choose(&self, scores: &[f32], letters: &[usize]) -> Vec<bool> {
        let sure = |s: f32| { let s = s.clamp(1e-4, 1.0 - 1e-4); sigmoid(self.temper * (s / (1.0 - s)).ln()) as f64 };
        let mut order: Vec<(usize, f64, f64)> = scores.iter().zip(letters).enumerate().map(|(k, (s, n))| (k, sure(*s), *n as f64)).collect();
        order.sort_by(|a, b| b.1.total_cmp(&a.1));
        let hoped: f64 = order.iter().map(|(_, p, n)| p * n).sum();
        let (mut right, mut all, mut best) = (0.0, 0.0, (0.0, 0));
        for (taken, (_, p, n)) in order.iter().enumerate() {
            right += p * n;
            all += n;
            let f1 = 2.0 * right / (all + hoped).max(1e-9);
            if f1 > best.0 { best = (f1, taken + 1) }
        }
        let mut out = vec![false; scores.len()];
        for (k, ..) in &order[..best.1] { out[*k] = true }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use scraper::{Html, Selector};

    fn body(page: &Html) -> NodeRef<'_, Node> {
        *page.select(&Selector::parse("body").unwrap()).next().unwrap()
    }

    #[test]
    fn a_page_falls_into_its_blocks_and_loose_text_is_one_too() {
        let page = Html::parse_document("<body><nav><a href='/'>Home</a></nav><div>Loose words<p>One <b>bold</b> line</p>more loose<ul><li>a</li><li>b <a href='/x'>c</a></li></ul></div><script>x()</script><p hidden>no</p></body>");
        let found = blocks(body(&page));
        assert_eq!(found.iter().map(|b| b.text.as_str()).collect::<Vec<_>>(), ["Home", "Loose words", "One bold line", "more loose", "a", "b c"]);
        let numbers = features(body(&page), &found, |b| b.text.starts_with("One"));
        assert!(numbers.iter().all(|f| f.len() == FEATURES && f.iter().all(|x| x.is_finite())));
        assert_eq!((numbers[0][2], numbers[2][2], numbers[2][15], numbers[3][15]), (1.0, 0.0, 1.0, 0.0), "a link, a line, what the rule chose");
    }

    #[test]
    fn a_file_that_is_cut_or_made_for_other_numbers_is_refused() {
        let numbers = 1 + 2 * FEATURES + 2 * FEATURES + 2 + 2 * (3 * 2 * 2 + 3 * 2 * 2 + 6 + 6) + 4 + 1;
        let file = |features: u32, numbers: usize| [features, 2, 1].iter().flat_map(|x| x.to_le_bytes()).chain((0..numbers).flat_map(|_| 1.0f32.to_le_bytes())).collect::<Vec<u8>>();
        let head = MainBlocks::from_bytes(&file(FEATURES as u32, numbers)).expect("whole");
        assert_eq!(head.scores(&vec![vec![0.5; FEATURES]; 3]).len(), 3);
        assert!(MainBlocks::from_bytes(&file(FEATURES as u32, numbers - 1)).is_none());
        assert!(MainBlocks::from_bytes(&file(FEATURES as u32, numbers + 1)).is_none());
        assert!(MainBlocks::from_bytes(&file(FEATURES as u32 + 1, numbers)).is_none());
    }

    /// 망은 PyTorch에서 배웠고 여기서는 손으로 적은 식이 센다. 같은 수를 넣으면 같은 점수가 나와야 한다
    #[test]
    fn the_net_gives_the_same_scores_as_where_it_was_taught() {
        let net = MainBlocks::own();
        let rows: Vec<Vec<f32>> = (0..9).map(|r| (0..FEATURES).map(|c| {
            let wave = ((r * FEATURES + c) as f64 * (0.37 + 161 as f64 * 0.011) + r as f64).sin();
            (net.mean[c] as f64 + net.sd[c] as f64 * wave * 0.6) as f32
        }).collect()).collect();
        let taught = [0.00883, 0.01174, 0.03282, 0.09432, 0.18809, 0.26345, 0.24852, 0.14825, 0.08511];
        for (mine, there) in net.scores(&rows).iter().zip(taught) {
            assert!((mine - there).abs() < 1e-4, "{mine} here, {there} there");
        }
    }

    #[test]
    fn the_threshold_is_the_one_of_the_page() {
        let net = MainBlocks::own();
        assert_eq!(net.choose(&[0.98, 0.35, 0.97, 0.02], &[400, 40, 400, 200]), [true, false, true, false], "clear text beside a doubtful line");
        assert_eq!(net.choose(&[0.35, 0.33, 0.34, 0.01], &[100, 100, 100, 100]), [true, true, true, false], "a page where everything is doubtful");
        assert!(net.choose(&[], &[]).is_empty());
    }

    #[test]
    fn a_very_deep_page_does_not_overflow() {
        let deep = format!("<body>{}words{}</body>", "<div>".repeat(20_000), "</div>".repeat(20_000));
        let page = Html::parse_document(&deep);
        let found = blocks(body(&page));
        assert_eq!(found.len(), 1);
        assert_eq!(features(body(&page), &found, |_| false).len(), 1);
    }
}
