//! 고른 본문을 글(Markdown)로 옮긴다. 표, 코드, 수식은 글의 일부가 아니라 저마다의 모양이 있어 따로 옮긴다.
//!
//! - 수식은 쪽이 LaTeX로 갖고 있으면 그대로 `$…$`로 적는다. 화면에 그린 모양(KaTeX, MathJax)은 같은 식을 여러 번 담으므로 한 번만 읽는다.
//! - 가격의 `$`는 수식이 아니므로 `\$`로 적는다. 그러지 않으면 "$5 … $9" 사이가 통째로 수식이 된다.
//! - 칸을 합치지 않은 표는 Markdown 표로, 합쳤거나 표 안에 표가 있으면 HTML 표로 적는다. Markdown에는 합친 칸이 없다.
//! - `pre`는 줄바꿈까지 그대로 둔다. 제 줄을 혼자 차지한 `code`도 그렇다.
//! - 위첨자와 아래첨자는 태그로 남긴다: 빼면 10의 -27제곱이 10-27이 된다.

use super::main_content::NodeId;
use ego_tree::NodeRef;
use scraper::{node::Text, Html, Node};

/// 수식의 앞뒤. 글을 다듬는 동안 다른 글자와 섞이지 않게 아무도 쓰지 않는 글자로 둔다
const MATH: (char, char) = ('\u{E000}', '\u{E001}');
const DISPLAY: (char, char) = ('\u{E002}', '\u{E003}');
/// 글 속의 코드와, 위첨자와 아래첨자의 앞뒤. 같은 까닭으로 끝에 가서야 제 모양을 얻는다
const CODE: (char, char) = ('\u{E004}', '\u{E005}');
const SUP: (char, char) = ('\u{E006}', '\u{E007}');
const SUB: (char, char) = ('\u{E008}', '\u{E009}');

/// 새 덩어리를 시작하는 태그. 여기 없는 것은, 이름을 모르는 태그까지, 글 속에 선다: 브라우저가 그렇게 그린다
const BLOCKS: &[&str] = &[
    "address", "article", "aside", "blockquote", "body", "center", "dd", "details", "dialog", "dir", "div", "dl", "dt", "fieldset", "figcaption", "figure", "footer", "form", "h1", "h2",
    "h3", "h4", "h5", "h6", "header", "hgroup", "html", "legend", "li", "main", "menu", "nav", "ol", "optgroup", "option", "p", "pre", "section", "summary", "table", "caption", "tbody",
    "td", "tfoot", "th", "thead", "tr", "ul",
];

fn tag<'a>(node: &NodeRef<'a, Node>) -> &'a str {
    node.value().as_element().map_or("", |e| e.name())
}

fn attribute<'a>(node: &NodeRef<'a, Node>, name: &str) -> &'a str {
    node.value().as_element().and_then(|e| e.attr(name)).unwrap_or("")
}

/// 낱말로 본 class
fn is_class(node: &NodeRef<'_, Node>, test: impl Fn(&str) -> bool) -> bool {
    attribute(node, "class").split_whitespace().any(test)
}

fn all_text(node: NodeRef<'_, Node>) -> String {
    node.descendants().filter_map(|d| d.value().as_text().map(|t| t.to_string())).collect()
}

/// 쪽의 수식을 LaTeX가 든 글 한 조각으로 바꾼다. 고르기보다 먼저 한다: 원문이 든 `script`는 고를 때 버려진다.
pub fn with_formulas(page: &mut Html) {
    let mut found: Vec<(NodeId, Option<(String, bool)>)> = Vec::new();
    let scripts = page.tree.nodes().any(|n| tag(&n) == "script" && attribute(&n, "type").starts_with("math/tex"));
    let mut open = vec![page.tree.root()];
    while let Some(n) = open.pop() {
        let name = tag(&n);
        let tex = |n: NodeRef<'_, Node>| n.descendants().find(|d| tag(d) == "annotation" && attribute(d, "encoding").contains("tex")).map(all_text);
        if name == "script" && attribute(&n, "type").starts_with("math/tex") {
            found.push((n.id(), Some((all_text(n), attribute(&n, "type").contains("display")))));
        } else if scripts && is_class(&n, |c| c.starts_with("MathJax") || c.starts_with("mjx-")) {
            found.push((n.id(), None)); // 바로 곁의 script가 같은 식을 말한다
        } else if name == "math" || name == "mjx-container" || is_class(&n, |c| matches!(c, "katex" | "katex-display" | "mwe-math-element" | "MathJax")) {
            let math = n.descendants().find(|d| tag(d) == "math");
            let display = is_class(&n, |c| c == "katex-display") || attribute(&n, "display") == "true" || math.is_some_and(|m| attribute(&m, "display") == "block");
            match tex(n).or_else(|| math.map(|m| latex(m))).filter(|t| !t.trim().is_empty()) {
                Some(said) => found.push((n.id(), Some((said, display)))),
                None => open.extend(n.children()),
            }
        } else if let Some(said) = (name == "img").then(|| from_address(attribute(&n, "src"))).flatten() {
            found.push((n.id(), Some((said, false))));
        } else if name == "img" && (is_class(&n, |c| c.to_lowercase().contains("tex") || c.contains("math")) || attribute(&n, "src").contains("latex")) && attribute(&n, "alt").contains(['\\', '^', '_', '=']) {
            found.push((n.id(), Some((attribute(&n, "alt").trim_matches('$').to_string(), false))));
        } else {
            open.extend(n.children());
        }
    }
    for (id, said) in found {
        let Some(mut node) = page.tree.get_mut(id) else { continue };
        if let Some((said, display)) = said {
            let said = said.trim().trim_start_matches("{\\displaystyle ").to_string();
            let said = if said.ends_with('}') && said.matches('}').count() > said.matches('{').count() { said[..said.len() - 1].to_string() } else { said };
            let (before, after) = if display { DISPLAY } else { MATH };
            node.insert_before(Node::Text(Text { text: format!("{before}{}{after}", said.trim()).into() }));
        }
        node.detach();
    }
}

/// 식을 그려 주는 곳의 그림은 제 주소에 LaTeX를 담고 있다: `…/gif.latex?W%20%5Cto%20e`
fn from_address(src: &str) -> Option<String> {
    let (place, said) = src.split_once('?')?;
    if !place.to_lowercase().ends_with("latex") && !place.contains("mathtex") && !place.contains("mimetex") {
        return None;
    }
    let mut out = Vec::new();
    let mut bytes = said.bytes();
    while let Some(b) = bytes.next() {
        match b {
            b'%' => out.push(u8::from_str_radix(&format!("{}{}", bytes.next()? as char, bytes.next()? as char), 16).ok()?),
            b'+' => out.push(b' '),
            b => out.push(b),
        }
    }
    let said = String::from_utf8(out).ok()?;
    // 그림의 크기와 바탕을 정하는 말은 식이 아니다
    let mut said = said.trim();
    while let Some(rest) = ["\\dpi{", "\\bg_", "\\fn_", "\\inline", "\\large", "\\small"].iter().find(|word| said.starts_with(**word)).map(|word| &said[word.len()..]) {
        said = rest.trim_start_matches(|c: char| c.is_ascii_alphanumeric()).trim_start_matches('}').trim_start();
    }
    (!said.is_empty()).then(|| said.to_string())
}

/// 식의 글자들을 LaTeX의 이름으로. 모르는 글자는 그대로 둔다.
fn signs(text: &str) -> String {
    const NAMES: &[(char, &str)] = &[
        ('α', "alpha"), ('β', "beta"), ('γ', "gamma"), ('δ', "delta"), ('ε', "epsilon"), ('ϵ', "epsilon"), ('ζ', "zeta"), ('η', "eta"), ('θ', "theta"), ('κ', "kappa"), ('λ', "lambda"),
        ('μ', "mu"), ('ν', "nu"), ('ξ', "xi"), ('π', "pi"), ('ρ', "rho"), ('σ', "sigma"), ('τ', "tau"), ('φ', "phi"), ('ϕ', "phi"), ('χ', "chi"), ('ψ', "psi"), ('ω', "omega"),
        ('Γ', "Gamma"), ('Δ', "Delta"), ('Θ', "Theta"), ('Λ', "Lambda"), ('Π', "Pi"), ('Σ', "Sigma"), ('Φ', "Phi"), ('Ψ', "Psi"), ('Ω', "Omega"),
        ('×', "times"), ('⋅', "cdot"), ('±', "pm"), ('÷', "div"), ('≤', "leq"), ('≥', "geq"), ('≠', "neq"), ('≈', "approx"), ('∑', "sum"), ('∏', "prod"), ('∫', "int"), ('∂', "partial"),
        ('∞', "infty"), ('∈', "in"), ('⊂', "subset"), ('∪', "cup"), ('∩', "cap"), ('→', "to"), ('⇒', "Rightarrow"), ('…', "ldots"), ('⋯', "cdots"), ('∇', "nabla"), ('√', "surd"),
    ];
    let mut out = String::new();
    for c in text.chars() {
        match c {
            '−' => out.push('-'),
            '\u{2061}'..='\u{2064}' => {}
            c => match NAMES.iter().find(|(sign, _)| *sign == c) {
                Some((_, name)) => out.extend(["\\", name, " "]),
                None => out.push(c),
            },
        }
    }
    out
}

/// LaTeX 원문이 없는 MathML을 읽는다: 자주 쓰이는 짜임만.
fn latex(node: NodeRef<'_, Node>) -> String {
    let parts: Vec<NodeRef<'_, Node>> = node.children().filter(|c| c.value().is_element()).collect();
    let at = |k: usize| parts.get(k).map(|c| latex(*c)).unwrap_or_default();
    let all = || parts.iter().map(|c| latex(*c)).collect::<Vec<_>>().join("");
    match tag(&node) {
        "mi" | "mn" => signs(all_text(node).trim()),
        "mo" => signs(all_text(node).trim()),
        "mtext" | "ms" => format!("\\text{{{}}}", all_text(node).trim()),
        "mfrac" => format!("\\frac{{{}}}{{{}}}", at(0), at(1)),
        "msqrt" => format!("\\sqrt{{{}}}", all()),
        "mroot" => format!("\\sqrt[{}]{{{}}}", at(1), at(0)),
        "msup" | "mover" => format!("{{{}}}^{{{}}}", at(0), at(1)),
        "msub" | "munder" => format!("{{{}}}_{{{}}}", at(0), at(1)),
        "msubsup" | "munderover" => format!("{{{}}}_{{{}}}^{{{}}}", at(0), at(1), at(2)),
        "mtable" => format!("\\begin{{array}}{{l}}{}\\end{{array}}", parts.iter().map(|c| latex(*c)).collect::<Vec<_>>().join("\\\\ ")),
        "mtr" | "mlabeledtr" => parts.iter().map(|c| latex(*c)).collect::<Vec<_>>().join(" & "),
        "mspace" => " ".into(),
        "annotation" | "annotation-xml" => String::new(),
        _ => all(),
    }
}

/// 식 속의 글(`\text{…}`)을 뺀 나머지. 괄호는 겹칠 수 있다: `\frac{\text { won }}{2}`
fn without_words(said: &str) -> String {
    let mut out = String::new();
    let mut open = said;
    while let Some((at, word)) = ["\\text", "\\begin", "\\end", "\\mbox", "\\mathrm", "\\operatorname"].iter().filter_map(|word| open.find(word).map(|at| (at, word))).min() {
        out.push_str(&open[..at]);
        let rest = &open[at + word.len()..];
        let Some(begin) = rest.find('{') else { open = rest; continue };
        let mut deep = 0;
        let end = rest[begin..].char_indices().find(|(_, c)| { deep += match c { '{' => 1, '}' => -1, _ => 0 }; deep == 0 }).map_or(rest.len(), |(end, _)| begin + end + 1);
        out.push(' ');
        open = &rest[end..];
    }
    out + open
}

/// 중괄호 밖의 글. `P_{total}`이나 `\frac{distance}{time}`의 낱말은 이어지는 글이 아니라 식의 이름이다
fn outside_braces(said: &str) -> String {
    let mut deep = 0i32;
    said.chars().map(|c| { deep += match c { '{' => 1, '}' => -1, _ => 0 }; if deep > 0 || c == '}' { ' ' } else { c } }).collect()
}

/// 가격의 `$`를 `\$`로 적는다. 짝이 맞고 그 사이가 식으로 보이는 것만 수식으로 남긴다.
/// `dollars`: 쪽이 달러 사이를 식으로 그린다. 그때는 `$N(N-1)/2$`처럼 LaTeX의 표시가 없어도 식이다. 값을 적은 달러는 글자나 숫자에 붙어 있거나 숫자를 이끈다
fn with_dollars(text: &str, dollars: bool) -> String {
    let marks: Vec<usize> = text.char_indices().filter(|(at, c)| *c == '$' && !text[..*at].ends_with('\\')).map(|(at, _)| at).collect();
    let math = |from: usize, to: usize| {
        let said = &text[from + 1..to];
        let inside = said.trim();
        // 낱말이 이어지면 글이다: `$wp_error를 넘기고 … $post`. 식 속의 글은 `\text{…}` 안에 있다
        let words = outside_braces(&without_words(inside)).split_whitespace().filter(|w| w.chars().count() > 3 && w.chars().all(char::is_alphabetic)).count();
        let drawn = || dollars && !text[..from].ends_with(char::is_alphanumeric) && !text[to + 1..].starts_with(char::is_alphanumeric) && !said.starts_with(' ')
            && !said.contains([SUP.0, SUP.1, SUB.0, SUB.1]) && !(said.starts_with(|c: char| c.is_ascii_digit()) && said.split(|c: char| !c.is_alphabetic()).any(|w| w.chars().count() > 1));
        words < 3 && said.len() == said.trim_end().len() && !inside.is_empty() && !inside.contains('\n') && (inside.contains(['\\', '^', '_', '{', '=']) || inside.chars().count() == 1 && inside.chars().all(char::is_alphabetic) || drawn())
    };
    let (mut out, mut from, mut k) = (String::with_capacity(text.len() + 8), 0, 0);
    while k < marks.len() {
        let wide = marks.get(k + 1) == Some(&(marks[k] + 1));
        let width = if wide { 2 } else { 1 };
        let end = (k + width..marks.len()).find(|&j| !wide || marks.get(j + 1) == Some(&(marks[j] + 1)));
        out.push_str(&text[from..marks[k]]);
        match end.filter(|&j| wide && !text[marks[k] + 2..marks[j]].contains("\n\n") && text[marks[k] + 2..marks[j]].contains(['\\', '^', '_', '=']) || !wide && math(marks[k], marks[j])) {
            Some(j) => {
                from = marks[j] + width;
                out.push_str(&text[marks[k]..from]);
                k = j + width;
            }
            None => {
                out.push_str(&"\\$".repeat(width));
                from = marks[k] + width;
                k += width;
            }
        }
    }
    out.push_str(&text[from..]);
    out
}

/// `\(…\)`와 `\[…\]`도 수식이다: MathJax가 읽기 전의 쪽에 그대로 적혀 있다.
fn bracketed(text: &str) -> String {
    let mut out = text.to_string();
    for (begin, end, (before, after)) in [("\\[", "\\]", DISPLAY), ("\\(", "\\)", MATH)] {
        let mut from = 0;
        while let Some(at) = out[from..].find(begin).map(|at| at + from) {
            let Some(close) = out[at + 2..].find(end).map(|c| c + at + 2) else { break };
            let said = format!("{before}{}{after}", out[at + 2..close].trim());
            out.replace_range(at..close + 2, &said);
            from = at + said.len();
        }
    }
    out
}

/// 표시해 둔 것에 제 모양을 준다. 코드 안의 달러와 괄호는 식이 아니라 코드다.
fn settle(text: &str, dollars: bool) -> String {
    let mut out = String::new();
    let mut open = text;
    while let Some(at) = open.find(CODE.0) {
        let inside = &open[at + CODE.0.len_utf8()..];
        let end = inside.find(CODE.1).unwrap_or(inside.len());
        out.push_str(&formulas(&open[..at], dollars));
        out.extend(["`", &inside[..end], "`"]);
        open = inside.get(end + CODE.1.len_utf8()..).unwrap_or("");
    }
    out + &formulas(open, dollars)
}

fn formulas(text: &str, dollars: bool) -> String {
    let text: &str = &bracketed(text);
    let mut out = String::new();
    let mut open = text;
    while let Some(at) = open.find([MATH.0, DISPLAY.0]) {
        let wide = open[at..].starts_with(DISPLAY.0);
        let (begin, close, sign) = if wide { (DISPLAY.0, DISPLAY.1, "$$") } else { (MATH.0, MATH.1, "$") };
        let inside = &open[at + begin.len_utf8()..];
        let end = inside.find(close).unwrap_or(inside.len());
        out.push_str(&with_dollars(&open[..at], dollars));
        out.extend([sign, inside[..end].trim(), sign]);
        open = inside.get(end + close.len_utf8()..).unwrap_or("");
    }
    out + &with_dollars(open, dollars)
}

/// 여러 빈칸을 하나로. 줄은 지킨다.
fn tidy(text: &str) -> String {
    text.split('\n').map(|line| line.split_whitespace().collect::<Vec<_>>().join(" ")).filter(|line| !line.is_empty()).collect::<Vec<_>>().join("\n")
}

/// 위첨자나 아래첨자의 앞뒤. 글이 없으면 표시도 없다
fn raised(node: &NodeRef<'_, Node>) -> Option<(char, char)> {
    let marks = match tag(node) { "sup" => SUP, "sub" => SUB, _ => return None };
    if node.descendants().skip(1).any(|d| BLOCKS.contains(&tag(&d))) {
        return None;
    }
    node.descendants().any(|d| d.value().as_text().is_some_and(|t| !t.trim().is_empty())).then_some(marks)
}

fn with_raised(text: &str) -> String {
    let mut out = text.to_string();
    for (mark, said) in [(SUP.0, "<sup>"), (SUP.1, "</sup>"), (SUB.0, "<sub>"), (SUB.1, "</sub>")] {
        if out.contains(mark) { out = out.replace(mark, said) }
    }
    out
}

/// 글 전체를 코드의 글꼴로 적은 쪽에서는 `code`가 제목과 문단을 품는다. 그것은 코드가 아니다
fn holds_blocks(node: &NodeRef<'_, Node>) -> bool {
    node.descendants().skip(1).any(|d| matches!(tag(&d), "h1" | "h2" | "h3" | "h4" | "h5" | "h6" | "p" | "ul" | "ol" | "table" | "pre" | "blockquote"))
}

/// 목록 한 줄의 첫 조각인가: 줄표가 아직 쓰이지 않았다
fn first_of_item(lists: &[String], now: &str) -> bool {
    now.trim().is_empty() && lists.last().is_some_and(|mark| !mark.is_empty())
}

/// 제 줄을 혼자 차지한 `code`인가. 칸이나 목록, 제목의 짧은 이름은 글이다. 원문에서 줄이 넘어갔을 뿐인 글 속의 코드도 글이다: HTML에서 그 줄바꿈은 빈칸이다
fn stands_alone(node: &NodeRef<'_, Node>) -> bool {
    let (said, lines) = (all_text(*node), code(*node).lines().filter(|l| !l.trim().is_empty()).count());
    let Some(around) = node.ancestors().find(|a| BLOCKS.contains(&tag(a))) else { return lines > 1 };
    if lines > 2 || lines == 2 && all_text(around).trim() == said.trim() {
        return true;
    }
    matches!(tag(&around), "p" | "div" | "center" | "figure" | "blockquote" | "section") && all_text(around).trim() == said.trim()
}

/// 상자의 글을 한 줄로 잇는다. 덩어리가 바뀌는 곳에는 빈칸을 둔다.
fn line(node: NodeRef<'_, Node>, keeps: &dyn Fn(&NodeRef<'_, Node>) -> bool) -> String {
    let (mut out, mut open) = (String::new(), vec![Ok(node)]);
    while let Some(step) = open.pop() {
        let n = match step {
            Ok(n) => n,
            Err(mark) => { out.push(mark); continue }
        };
        match n.value() {
            Node::Text(t) if keeps(&n) => out.push_str(t),
            Node::Element(e) if keeps(&n) => {
                let apart = BLOCKS.contains(&e.name()) || e.name() == "br";
                let marks = if apart { Some((' ', ' ')) } else { raised(&n) };
                open.extend(marks.map(|m| Err(m.1)));
                open.extend(n.children().rev().map(Ok));
                open.extend(marks.map(|m| Err(m.0)));
            }
            _ => {}
        }
    }
    out.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// 코드의 글: 줄바꿈과 들여쓰기를 지킨다.
fn code(node: NodeRef<'_, Node>) -> String {
    let mut out = String::new();
    for d in node.descendants() {
        match d.value() {
            Node::Text(t) => out.push_str(t),
            Node::Element(e) if e.name() == "br" => out.push('\n'),
            // 줄마다 상자에 담은 코드
            Node::Element(e) if matches!(e.name(), "div" | "p" | "li") && !out.is_empty() && !out.ends_with('\n') => out.push('\n'),
            _ => {}
        }
    }
    let lines: Vec<&str> = out.lines().map(str::trim_end).collect();
    let (from, to) = (lines.iter().position(|l| !l.is_empty()).unwrap_or(0), lines.iter().rposition(|l| !l.is_empty()).map_or(0, |at| at + 1));
    let lines = &lines[from.min(to)..to];
    let blank = |l: &&str| l.len() - l.trim_start_matches([' ', '\t']).len();
    let shared = lines.iter().filter(|l| !l.trim().is_empty()).map(blank).min().unwrap_or(0);
    lines.iter().map(|l| l.get(shared..).unwrap_or("")).collect::<Vec<_>>().join("\n")
}

struct Cell<'a> {
    node: NodeRef<'a, Node>,
    wide: usize,
    high: usize,
}

/// 이 표 자신의 줄들. 안에 든 표의 줄은 그 표의 것이다.
fn rows<'a>(table: NodeRef<'a, Node>, keeps: &dyn Fn(&NodeRef<'_, Node>) -> bool) -> Vec<Vec<Cell<'a>>> {
    let own = |n: &NodeRef<'a, Node>| n.ancestors().find(|a| tag(a) == "table").is_some_and(|a| a.id() == table.id());
    let span = |n: &NodeRef<'_, Node>, what: &str| attribute(n, what).trim().parse::<usize>().unwrap_or(1).clamp(1, 1000);
    table.descendants().filter(|n| tag(n) == "tr" && own(n) && keeps(n))
        .map(|row| row.children().filter(|c| matches!(tag(c), "td" | "th") && keeps(c)).map(|c| Cell { node: c, wide: span(&c, "colspan"), high: span(&c, "rowspan") }).collect::<Vec<_>>())
        .filter(|row| !row.is_empty()).collect()
}

fn markdown_table(rows: &[Vec<Cell<'_>>], keeps: &dyn Fn(&NodeRef<'_, Node>) -> bool, dollars: bool) -> String {
    let columns = rows.iter().map(Vec::len).max().unwrap_or(0);
    let mut out = Vec::new();
    for (k, row) in rows.iter().enumerate() {
        let cells: Vec<String> = (0..columns).map(|c| row.get(c).map(|cell| settle(&line(cell.node, keeps), dollars).replace('|', "\\|")).unwrap_or_default()).collect();
        out.push(format!("| {} |", cells.join(" | ")));
        if k == 0 {
            out.push(format!("|{}", "---|".repeat(columns)));
        }
    }
    out.join("\n")
}

/// 화면에 글이 보이는 표인가
fn shows(table: &NodeRef<'_, Node>, keeps: &dyn Fn(&NodeRef<'_, Node>) -> bool) -> bool {
    tag(table) == "table" && keeps(table) && !line(*table, keeps).is_empty()
}

/// 표 안의 표를 쪽에 놓인 차례대로: 그 앞의 글과 표가 번갈아 온다
fn pieces<'a>(cell: NodeRef<'a, Node>, keeps: &dyn Fn(&NodeRef<'_, Node>) -> bool) -> Vec<Result<NodeRef<'a, Node>, String>> {
    let (mut out, mut now) = (Vec::new(), String::new());
    let mut open: Vec<Result<NodeRef<'a, Node>, char>> = cell.children().rev().map(Ok).collect();
    while let Some(step) = open.pop() {
        match step {
            Err(mark) => now.push(mark),
            Ok(n) => match n.value() {
                _ if !keeps(&n) => {}
                Node::Text(t) => now.push_str(&t.replace(['\n', '\r', '\t'], " ")),
                Node::Element(e) if e.name() == "br" => now.push('\n'),
                Node::Element(e) if e.name() == "table" => {
                    if shows(&n, keeps) {
                        out.push(Err(std::mem::take(&mut now)));
                        out.push(Ok(n));
                    }
                }
                Node::Element(e) => {
                    let marks = if BLOCKS.contains(&e.name()) { Some(('\n', '\n')) } else { raised(&n) };
                    open.extend(marks.map(|m| Err(m.1)));
                    open.extend(n.children().rev().map(Ok));
                    open.extend(marks.map(|m| Err(m.0)));
                }
                _ => {}
            },
        }
    }
    out.push(Err(now));
    out
}

/// 합친 칸이 있거나 표 안에 표가 있는 표. 칸의 합침과 안의 표만 남기고 나머지 꾸밈은 뺀다. 되부르지 않는다.
fn html_table(table: NodeRef<'_, Node>, keeps: &dyn Fn(&NodeRef<'_, Node>) -> bool, dollars: bool) -> String {
    enum Step<'a> {
        Table(NodeRef<'a, Node>),
        Cell(NodeRef<'a, Node>, usize, usize),
        Say(&'static str),
        Text(String),
    }
    let (mut out, mut open) = (String::new(), vec![Step::Table(table)]);
    while let Some(step) = open.pop() {
        match step {
            Step::Say(text) => out.push_str(text),
            Step::Text(text) => out.push_str(&settle(&tidy(&text), dollars).replace('<', "&lt;")),
            Step::Table(table) => {
                let mut steps = vec![Step::Say("<table><tbody>")];
                for row in rows(table, keeps) {
                    steps.push(Step::Say("<tr>"));
                    steps.extend(row.iter().map(|c| Step::Cell(c.node, c.wide, c.high)));
                    steps.push(Step::Say("</tr>"));
                }
                steps.push(Step::Say("</tbody></table>"));
                open.extend(steps.into_iter().rev());
            }
            Step::Cell(node, wide, high) => {
                let name = if tag(&node) == "th" { ("<th", "</th>") } else { ("<td", "</td>") };
                out.push_str(name.0);
                // 표가 적어 둔 것은 1이라도 적힌 대로 둔다
                for (what, cells) in [("colspan", wide), ("rowspan", high)] {
                    if !attribute(&node, what).is_empty() { out.push_str(&format!(" {what}=\"{cells}\"")) }
                }
                out.push('>');
                open.push(Step::Say(name.1));
                if node.descendants().any(|d| shows(&d, keeps)) {
                    open.extend(pieces(node, keeps).into_iter().rev().map(|piece| match piece { Ok(table) => Step::Table(table), Err(text) => Step::Text(text) }));
                } else {
                    out.push_str(&settle(&line(node, keeps), dollars).replace('<', "&lt;"));
                }
            }
        }
    }
    out
}

/// 덩어리 하나와, 목록의 한 줄인가 (앞의 목록 줄에 바로 붙는다)
type Said = (String, bool);

/// 고른 상자들을 차례대로 읽는다. `keeps`: 고를 때 남긴 것인가.
pub fn write(parts: &[NodeRef<'_, Node>], keeps: &dyn Fn(&NodeRef<'_, Node>) -> bool, dollars: bool) -> String {
    enum Step<'a> {
        Read(NodeRef<'a, Node>),
        Close(Option<usize>),
        Leave,
        Mark(char),
    }
    let (mut said, mut now, mut lists): (Vec<Said>, String, Vec<String>) = Default::default();
    // 목록의 줄표는 그 줄의 첫 덩어리만 갖는다
    let close = |said: &mut Vec<Said>, now: &mut String, heading: Option<usize>, lists: &mut Vec<String>| {
        let text = settle(&tidy(&std::mem::take(now)), dollars);
        if text.is_empty() {
            return;
        }
        let deep = "  ".repeat(lists.len().saturating_sub(1));
        let mark = lists.last_mut().map(std::mem::take).unwrap_or_default();
        let item = !mark.is_empty();
        let sign = heading.map(|level| format!("{} ", "#".repeat(level))).unwrap_or_default();
        let text = if heading.is_some() { text.replace('\n', " ") } else { text };
        said.push((if item { format!("{deep}{mark}{sign}{text}") } else { format!("{sign}{text}") }, item));
    };
    let mut open: Vec<Step<'_>> = parts.iter().rev().flat_map(|part| [Step::Close(None), Step::Read(*part)]).collect();
    while let Some(step) = open.pop() {
        let n = match step {
            Step::Close(heading) => { close(&mut said, &mut now, heading, &mut lists); continue }
            Step::Leave => { close(&mut said, &mut now, None, &mut lists); lists.pop(); continue }
            Step::Mark(mark) => { now.push(mark); continue }
            Step::Read(n) => n,
        };
        if !keeps(&n) {
            continue;
        }
        if let Node::Text(t) = n.value() {
            // 원문의 줄바꿈은 빈칸이다. 줄을 바꾸는 것은 `br`뿐이다
            now.push_str(&t.replace(['\n', '\r', '\t'], " "));
            continue;
        }
        let name = tag(&n);
        match name {
            "br" => now.push('\n'),
            "img" | "hr" => {}
            "code" if !holds_blocks(&n) && (!stands_alone(&n) || first_of_item(&lists, &now) && code(n).lines().count() < 2) => {
                let (raw, text) = (all_text(n), line(n, keeps).replace([SUP.0, SUP.1, SUB.0, SUB.1], ""));
                let marks = (!text.is_empty() && !text.contains('`')).then_some(CODE);
                // 가장자리의 빈칸은 코드가 아니라 글의 것이다
                now.extend(raw.starts_with(char::is_whitespace).then_some(' '));
                now.extend(marks.map(|m| m.0));
                now.push_str(&text);
                now.extend(marks.map(|m| m.1));
                now.extend(raw.ends_with(char::is_whitespace).then_some(' '));
            }
            "pre" | "code" if name == "pre" || !holds_blocks(&n) => {
                close(&mut said, &mut now, None, &mut lists);
                let text = code(n);
                if !text.trim().is_empty() {
                    said.push((format!("```\n{text}\n```"), false));
                }
            }
            "table" => {
                close(&mut said, &mut now, None, &mut lists);
                let rows = rows(n, keeps);
                let nested = n.descendants().skip(1).any(|d| shows(&d, keeps));
                let columns = rows.iter().map(Vec::len).max().unwrap_or(0);
                let coded = rows.iter().flatten().any(|c| c.node.descendants().any(|d| tag(&d) == "pre"));
                if rows.is_empty() || !n.descendants().any(|d| d.value().as_text().is_some_and(|t| !t.trim().is_empty())) {
                } else if coded || !nested && (columns < 2 || rows.len() < 2) {
                    // 자리를 잡으려고 쓴 표: 칸을 차례대로 읽는다. 코드 곁의 줄 번호는 코드가 아니다
                    let number = |c: &NodeRef<'_, Node>| { let t = all_text(*c); !t.trim().is_empty() && t.chars().all(|c| c.is_ascii_digit() || c.is_whitespace()) };
                    let gutter = n.descendants().any(|d| tag(&d) == "pre");
                    open.push(Step::Close(None));
                    for cell in rows.into_iter().flatten().rev().filter(|c| !(gutter && number(&c.node))) {
                        open.extend(cell.node.children().rev().map(Step::Read));
                        open.push(Step::Close(None));
                    }
                } else if nested || rows.iter().flatten().any(|c| c.wide > 1 || c.high > 1) {
                    said.push((html_table(n, keeps, dollars), false));
                } else {
                    said.push((markdown_table(&rows, keeps, dollars), false));
                }
            }
            "li" => {
                close(&mut said, &mut now, None, &mut lists);
                let list = n.parent().filter(|p| tag(p) == "ol");
                let mark = list.map_or("- ".to_string(), |p| {
                    let first = attribute(&p, "start").parse::<usize>().unwrap_or(1);
                    format!("{}. ", first + n.prev_siblings().filter(|s| tag(s) == "li").count())
                });
                lists.push(mark);
                open.push(Step::Leave);
                open.extend(n.children().rev().map(Step::Read));
            }
            _ if !BLOCKS.contains(&name) => {
                let marks = raised(&n);
                open.extend(marks.map(|m| Step::Mark(m.1)));
                open.extend(n.children().rev().map(Step::Read));
                open.extend(marks.map(|m| Step::Mark(m.0)));
            }
            _ => {
                close(&mut said, &mut now, None, &mut lists);
                let heading = name.strip_prefix('h').and_then(|level| level.parse::<usize>().ok()).filter(|level| (1..=6).contains(level));
                open.push(Step::Close(heading));
                open.extend(n.children().rev().map(Step::Read));
            }
        }
    }
    let mut out = String::new();
    let mut last = false;
    for (text, item) in said {
        if !out.is_empty() {
            out.push_str(if last && item { "\n" } else { "\n\n" });
        }
        out.push_str(&text);
        last = item;
    }
    with_raised(&out)
}

#[cfg(test)]
mod tests {
    use super::super::main_content::main_markdown;

    const STORY: &str = "The ferry left the harbour at six and reached the island before noon, carrying mail, two goats and a piano.";

    fn read(inside: &str) -> String {
        main_markdown(&format!("<html><body><main><h1>Island ferry</h1><p>{STORY}</p>{inside}<p>{STORY}</p></main></body></html>"))
    }

    #[test]
    fn a_formula_is_written_once_and_a_price_is_none() {
        let katex = "<p>so <span class='katex'><span class='katex-mathml'><math><semantics><mrow><mi>x</mi></mrow><annotation encoding='application/x-tex'>x^2+1</annotation></semantics></math></span><span class='katex-html' aria-hidden='true'>x2+1</span></span> holds</p>";
        let text = read(katex);
        assert!(text.contains("so $x^2+1$ holds") && !text.contains("x2+1"), "{text}");
        let jax = "<p>and <span class='MathJax_Preview'>a/b</span><span class='MathJax'>a b</span><script type='math/tex'>\\frac{a}{b}</script> too</p><script type='math/tex; mode=display'>E=mc^2</script>";
        let text = read(jax);
        assert!(text.contains("and $\\frac{a}{b}$ too") && text.contains("$$E=mc^2$$") && !text.contains("a b"), "{text}");
        assert!(read("<p><math><msup><mi>r</mi><mn>2</mn></msup><mo>=</mo><mfrac><mn>1</mn><mn>2</mn></mfrac></math></p>").contains("${r}^{2}=\\frac{1}{2}$"));
        let text = read("<p>From $5 to $9, or $x_1$ and $$y^2$$ for US$ 3</p>");
        assert!(read("<p>\\(a_1\\) in $storage_types; where you have set these before $post_id and \\[b^2\\]</p>").contains("$a_1$ in \\$storage_types; where you have set these before \\$post_id and $$b^2$$"));
        assert!(read("<p><math><msub><mi>α</mi><mn>1</mn></msub></math></p>").contains("${\\alpha }_{1}$"));
        assert!(read("<p>so <img src='http://latex.codecogs.com/gif.latex?%5Cdpi%7B110%7D%20W%20%5Cto%20e'></p>").contains("so $W \\to e$"));
        assert!(text.contains("From \\$5 to \\$9, or $x_1$ and $$y^2$$ for US\\$ 3"), "{text}");
    }

    #[test]
    fn a_plain_table_is_markdown_and_one_with_joined_cells_is_html() {
        let text = read("<table><tr><th>Item</th><th>Price</th></tr><tr><td>Oak <b>stool</b></td><td>$42</td></tr></table>");
        assert!(text.contains("| Item | Price |\n|---|---|\n| Oak stool | \\$42 |"), "{text}");
        let text = read("<table class='x'><tr><td rowspan='2'>A</td><td style='y' colspan='1'>B &lt; C</td></tr><tr><td><p>D</p></td></tr></table>");
        assert!(text.contains("<table><tbody><tr><td rowspan=\"2\">A</td><td colspan=\"1\">B &lt; C</td></tr><tr><td>D</td></tr></tbody></table>"), "{text}");
    }

    #[test]
    fn a_table_that_holds_a_table_is_html_in_the_order_of_the_page() {
        let inner = "<table><tr><td>Oak</td><td>$42</td></tr></table>";
        let text = read(&format!("<table><tr><td><h3>Stools</h3><p>before</p>{inner}<p>after</p></td></tr></table>"));
        assert!(text.contains("<table><tbody><tr><td>Stools\nbefore<table><tbody><tr><td>Oak</td><td>\\$42</td></tr></tbody></table>after</td></tr></tbody></table>"), "{text}");
        let empty = read("<table><tr><td><p>kept as text</p><table><tr><td> <script>1</script></td></tr></table></td></tr></table>");
        assert!(empty.contains("kept as text") && !empty.contains("<table"), "{empty}");
        let coded = read("<table><tr><td><table><tr><td><pre>let a = 1;\nlet b = 2;</pre></td></tr></table></td></tr></table>");
        assert!(coded.contains("```\nlet a = 1;\nlet b = 2;\n```"), "{coded}");
    }

    #[test]
    fn dollars_are_formulas_where_the_page_draws_them() {
        let said = "<p>$N(N-1)/2$ pairs, $\\frac{\\text { items sold today only }}{2}$ and $G/H$.</p><p>US$/A$ rate, 10$/20$ per day, $5 to $9</p>";
        let plain = read(said);
        assert!(plain.contains("\\$N(N-1)/2\\$ pairs, $\\frac{\\text { items sold today only }}{2}$ and \\$G/H\\$"), "{plain}");
        let drawn = read(&format!("<script src='MathJax.js'></script>{said}"));
        assert!(drawn.contains("$N(N-1)/2$ pairs") && drawn.contains("and $G/H$."), "{drawn}");
        for text in [plain, drawn] {
            assert!(text.contains("US\\$/A\\$ rate, 10\\$/20\\$ per day, \\$5 to \\$9"), "{text}");
        }
    }

    #[test]
    fn code_in_the_line_and_on_its_own_and_raised_letters() {
        let text = read("<p>call <code>run $x \\(now\\)</code> for 10<sup>-27</sup> of H<sub>2</sub>O<sup></sup></p><p><code>let a = 1;</code></p><div><code>one<br>  two</code></div><ul><li><code>name</code></li></ul>");
        assert!(text.contains("call `run $x \\(now\\)` for 10<sup>-27</sup> of H<sub>2</sub>O\n\n```\nlet a = 1;\n```\n\n```\none\n  two\n```\n\n- `name`"), "{text}");
        assert!(read("<table><tr><td>area</td><td>m<sup>2</sup></td></tr><tr><td>a</td><td>b</td></tr></table>").contains("| area | m<sup>2</sup> |"));
    }

    #[test]
    fn code_inside_a_sentence_does_not_cut_it() {
        for (page, wanted) in [
            ("<p>Run the <code>git\n commit</code> command now</p>", "Run the `git commit` command now"),
            ("<h2>Using <code>git<br>commit</code> well</h2>", "## Using `git commit` well"),
            ("<ul><li><p><code>--force</code></p><p>Overwrite the files.</p></li><li><p><code>beta two</code></p></li></ul>", "- `--force`"),
            ("<p>Use <code>npm </code>install.</p>", "Use `npm` install."),
            ("<p>Call <code>foo()<script>var z=1</script></code> now</p>", "Call `foo()` now"),
            ("<code><h2>Title of it</h2><p>Paragraph one here.</p></code>", "## Title of it\n\nParagraph one here."),
            ("<p>before</p><sup><div>Small note here.</div></sup><p>after</p>", "before\n\nSmall note here.\n\nafter"),
        ] {
            let text = read(page);
            assert!(text.contains(wanted), "{page} became {text}");
        }
        assert!(read("<div>Paths:<code>one = 1\ntwo = 2\nthree = 3</code></div>").contains("```\none = 1\ntwo = 2\nthree = 3\n```"), "a listing stays one");
        assert!(read("<p>What $P_{total} = P_{static} + P_{dynamic}$ and $\\frac{distance}{time} = speed$ say</p>").contains("$P_{total} = P_{static} + P_{dynamic}$ and $\\frac{distance}{time} = speed$"));
        let priced = read("<script src='MathJax.js'></script><p>Tickets cost from $5 to 10$, or $100 (US$) and <sup>$</sup>19 or <sup>$</sup>29, but $2 n$ is one</p>");
        assert!(priced.contains("\\$5 to 10\\$") && priced.contains("\\$100 (US\\$)") && priced.contains("<sup>\\$</sup>19") && priced.contains("$2 n$"), "{priced}");
    }

    #[test]
    fn lines_of_loose_text_do_not_run_together() {
        let lines = "First sentence of an old page goes here, long enough to stay.<br><br>Second sentence of the old page goes here, long as well.<br>Third sentence is the last of them all.<h2>More</h2>";
        let text = read(lines);
        assert!(text.contains("to stay.\nSecond sentence") && text.contains("as well.\nThird"), "{text}");
    }

    #[test]
    fn a_tag_nobody_knows_stands_in_the_line() {
        let text = read("<p>press <x-key>x</x-key> when <blink>ready</blink>.</p><table><tr><td>Rate this</td></tr></table>");
        assert!(text.contains("press x when ready.\n\nRate this\n\n"), "{text}");
    }

    #[test]
    fn code_keeps_its_lines_and_loses_the_numbers_beside_it() {
        let text = read("<table><tr><td class='gutter'><pre>1\n2</pre></td><td><pre>  fn main() {\n      let cost = \"$5\";</pre></td></tr></table>");
        assert!(text.contains("```\nfn main() {\n    let cost = \"$5\";\n```") && !text.contains("1\n2"), "{text}");
    }

    #[test]
    fn lists_stand_close_and_headings_have_their_level() {
        let text = read("<h3>What\n to bring</h3><ul><li>Rope</li><li>Tea<ul><li>green</li></ul></li></ul><ol start='3'><li><p>Third</p></li><li>Fourth</li></ol><p>one<br>two</p>");
        assert!(text.starts_with("# Island ferry\n\nThe ferry"), "{text}");
        assert!(text.contains("### What to bring\n\n- Rope\n- Tea\n  - green\n3. Third\n4. Fourth\n\none\ntwo\n\nThe ferry"), "{text}");
    }

    #[test]
    fn copes_with_empty_and_very_deep_pages() {
        assert_eq!(main_markdown(""), "");
        assert!(main_markdown(&format!("<body>{}{STORY}{}</body>", "<div>".repeat(20_000), "</div>".repeat(20_000))).contains("two goats"));
    }
}
