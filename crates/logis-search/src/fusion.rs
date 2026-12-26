//! 🌟 [WHOLE QUERY FUSION] 질의 전체로 찾은 순위와 질의 조각으로 찾은 순위를 합칩니다.
//!
//!  ── 왜 필요한가 ──
//!   질의 해석은 문장을 조각내 유형과 조건을 붙입니다. 조각마다 유형이 흩어지면 정답 문서는 후보에 들어와도 순위가 밀립니다.
//!   합성 평가에서 의미 질의의 MRR 이 0.11 이었고, 같은 문서를 질의 전체 벡터로만 찾으면 0.72 였습니다.
//!   해석 결과는 그대로 두고, 질의 전체로 찾은 순위를 나란히 세워 해석이 틀려도 그 아래로 떨어지지 않게 합니다.
//!
//!  ── 왜 점수가 아니라 순위인가 ──
//!   트랙마다 눈금이 다릅니다(FTS 고정 +2.0, 벡터 1 - rank × 0.001, 청크 cos × 2.0 ~ 8.0).
//!   눈금을 맞추려면 트랙마다 상수가 필요하지만 순위는 그대로 더할 수 있습니다.

use serde_json::Value;
use std::collections::HashMap;

/// 순위 합산의 완충값. 작을수록 각 트랙의 상위권이 결과를 좌우합니다.
pub const FUSION_K: f32 = 20.0;
/// 글자가 그대로 일치한 근거는 벡터보다 틀릴 일이 적어 두 배로 셉니다.
pub const LITERAL_WEIGHT: f32 = 2.0;
/// FTS / Sparse / Vision 트랙 기본 가중치 (Phase 4-2 D3).
pub const FTS_WEIGHT: f32 = 1.2;
pub const SPARSE_WEIGHT: f32 = 1.4;
pub const VISION_WEIGHT: f32 = 1.1;

/// 공백으로 나눈 질의 낱말 + 다국어(CJK 바이그램 · 아랍어 발음기호 제거 · 구조화 번호) 확장.
pub fn query_terms(query: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for raw in query.split_whitespace() {
        let cleaned: String = logis_schema::text::normalize_digits_ascii(raw)
            .chars()
            .filter(|&c| {
                let u = c as u32;
                c != '\u{0640}' && !(0x064B..=0x065F).contains(&u) && u != 0x0670
            })
            .collect();
        let term = cleaned.trim_matches(|c: char| !c.is_alphanumeric()).to_lowercase();
        if term.chars().count() < 2 || out.contains(&term) {
            continue;
        }
        // '329,800원' 은 저장값 329800 과 글자가 달라 숫자 부분을 함께 찾습니다.
        let digits: String = term.chars().take_while(|c| c.is_ascii_digit() || *c == ',').filter(|c| *c != ',').collect();
        let rest_has_digit = term.chars().skip_while(|c| c.is_ascii_digit() || *c == ',').any(|c| c.is_ascii_digit());
        if digits.len() >= 4 && digits != term && !rest_has_digit && !out.contains(&digits) {
            out.push(digits);
        }
        out.push(term.clone());
        // Add CJK 2-grams so unspaced Japanese/Chinese queries participate in literal ranking.
        let chars: Vec<char> = term.chars().collect();
        let has_cjk = chars.iter().any(|&c| {
            let u = c as u32;
            (0x4E00..=0x9FFF).contains(&u) || (0x3040..=0x30FF).contains(&u)
        });
        if has_cjk && chars.len() >= 3 {
            for w in chars.windows(2) {
                let bi: String = w.iter().collect();
                if !out.contains(&bi) {
                    out.push(bi);
                }
            }
        }
    }
    out
}

/// 모드 중립 다중 트랙 RRF 융합 입력 (commerce · shipping · all 공용, Phase 4-2 D3).
#[derive(Default)]
pub struct FusionTracks<'a> {
    pub pipeline: &'a [String],
    pub vector: &'a [String],
    pub chunks: &'a [String],
    pub literal: &'a [String],
    pub fts: &'a [String],
    pub sparse: &'a [String],
    pub typed_vector: &'a [String],
    pub typed_chunks: &'a [String],
    pub typed_literal: &'a [String],
    pub typed_sparse: &'a [String],
    pub vision: &'a [String],
}

pub fn fuse_query_tracks(t: &FusionTracks<'_>, k: f32) -> Vec<(String, f32)> {
    let mut lists: Vec<(&[String], f32)> = Vec::with_capacity(11);
    if !t.pipeline.is_empty() { lists.push((t.pipeline, 1.0)); }
    if !t.vector.is_empty() { lists.push((t.vector, 1.0)); }
    if !t.chunks.is_empty() { lists.push((t.chunks, 1.0)); }
    if !t.literal.is_empty() { lists.push((t.literal, LITERAL_WEIGHT)); }
    if !t.fts.is_empty() { lists.push((t.fts, FTS_WEIGHT)); }
    if !t.sparse.is_empty() { lists.push((t.sparse, SPARSE_WEIGHT)); }
    if !t.typed_vector.is_empty() { lists.push((t.typed_vector, 1.0)); }
    if !t.typed_chunks.is_empty() { lists.push((t.typed_chunks, 1.0)); }
    if !t.typed_literal.is_empty() { lists.push((t.typed_literal, 1.0)); }
    if !t.typed_sparse.is_empty() { lists.push((t.typed_sparse, 1.0)); }
    if !t.vision.is_empty() { lists.push((t.vision, VISION_WEIGHT)); }
    fuse(&lists, k)
}

/// 저장 JSON 의 값만 모읍니다. 키 이름까지 대조하면 'status' 같은 낱말이 모든 문서에 걸립니다.
pub fn value_text(data_json: &str) -> String {
    fn walk(v: &Value, out: &mut String) {
        match v {
            // 봉투의 해시 주소(cc · bcc · from · to)는 값이 아닙니다.
            Value::String(s) if !s.starts_with("0x") => {
                out.push_str(&s.to_lowercase());
                out.push('\n');
            }
            Value::Number(n) => {
                out.push_str(&n.to_string());
                out.push('\n');
            }
            Value::Array(a) => a.iter().for_each(|x| walk(x, out)),
            Value::Object(o) => logis_schema::json_order::sorted_values(o).for_each(|x| walk(x, out)),
            _ => {}
        }
    }
    let mut out = String::new();
    if let Ok(v) = serde_json::from_str::<Value>(data_json).map(logis_schema::json_order::sorted) {
        walk(&v, &mut out);
    }
    out
}

/// 질의 낱말이 값에 그대로 들어 있는 문서를 드문 낱말 순으로 세웁니다.
///   '이도윤 고객 주문' 에서는 '이도윤' 이 드물어 '주문' 만 맞는 문서보다 앞섭니다. 동점은 입력 순서를 지킵니다.
pub fn literal_ranking(terms: &[String], docs: &[(String, String)]) -> Vec<String> {
    let n = docs.len() as f32;
    let hits: Vec<Vec<bool>> = docs.iter().map(|(_, text)| terms.iter().map(|t| text.contains(t.as_str())).collect()).collect();
    let idf: Vec<f32> = (0..terms.len())
        .map(|t| {
            let df = hits.iter().filter(|h| h[t]).count() as f32;
            if df == 0.0 { 0.0 } else { ((n + 1.0) / (df + 0.5)).ln().max(0.0) }
        })
        .collect();
    let mut scored: Vec<(f32, usize)> = hits
        .iter()
        .enumerate()
        .map(|(i, h)| (h.iter().zip(idf.iter()).filter(|(hit, _)| **hit).map(|(_, w)| *w).sum::<f32>(), i))
        .filter(|(s, _)| *s > 0.0)
        .collect();
    scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
    scored.into_iter().map(|(_, i)| docs[i].0.clone()).collect()
}

/// Top-K bounded literal ranking that additionally promotes Tier-0 exact ID token matches
/// (`>= 6` chars mixing ASCII letters and digits, e.g. `BL-2026-9901`, `MSCU1234566`) to the front.
pub fn literal_ranking_top_k(terms: &[String], docs: &[(String, String)], top_k: usize) -> Vec<String> {
    if top_k == 0 || terms.is_empty() || docs.is_empty() {
        return Vec::new();
    }
    let id_terms: Vec<&str> = terms
        .iter()
        .map(String::as_str)
        .filter(|t| {
            t.len() >= 6
                && t.chars().any(|c| c.is_ascii_alphabetic())
                && t.chars().any(|c| c.is_ascii_digit())
        })
        .collect();
    if id_terms.is_empty() {
        let mut ranked = literal_ranking(terms, docs);
        ranked.truncate(top_k);
        return ranked;
    }
    let n = docs.len() as f32;
    let hits: Vec<Vec<bool>> = docs
        .iter()
        .map(|(_, text)| terms.iter().map(|t| text.contains(t.as_str())).collect())
        .collect();
    let idf: Vec<f32> = (0..terms.len())
        .map(|t| {
            let df = hits.iter().filter(|h| h[t]).count() as f32;
            if df == 0.0 {
                0.0
            } else {
                ((n + 1.0) / (df + 0.5)).ln().max(0.0)
            }
        })
        .collect();
    let mut scored: Vec<(usize, f32, usize)> = hits
        .iter()
        .enumerate()
        .filter_map(|(i, h)| {
            let base: f32 = h
                .iter()
                .zip(idf.iter())
                .filter(|(hit, _)| **hit)
                .map(|(_, w)| *w)
                .sum();
            let id_hits = id_terms
                .iter()
                .filter(|&&idt| docs[i].1.contains(idt))
                .count();
            if base > 0.0 || id_hits > 0 {
                Some((id_hits, base, i))
            } else {
                None
            }
        })
        .collect();
    scored.sort_by(|a, b| {
        b.0.cmp(&a.0)
            .then_with(|| b.1.total_cmp(&a.1))
            .then_with(|| docs[a.2].0.cmp(&docs[b.2].0))
    });
    scored.truncate(top_k);
    scored.into_iter().map(|(_, _, i)| docs[i].0.clone()).collect()
}

/// The endings by which a noun is one or several in the languages of the dictionary, and the English ones of a verb. Closed, so that "order"
/// is in "orders" and "ordered" but not in "orderly", and "event" in "eventi" but not in "eventually". The dictionary holds stems ("ordin",
/// "spedizion", "zending"); with the English endings alone "ordini", "spedizioni", "zendingen" and "Bestellungen" named nothing, and a
/// question that names nothing is taken to be about goods. "a" is not among them: "ordina per prezzo" asks to sort.
const ENDINGS: [&str; 21] =
    ["s", "es", "ed", "ing", "d", "er", "ers", "e", "en", "n", "i", "o", "os", "y", "on", "ón", "ones", "io", "í", "ý", "é"];

/// These English words are another thing with the ending of another language, and take the first seven endings only: "supporto" is the holder an
/// Italian buys. Most are borrowed as they are: "commissioni", "vouchery", "Ordern".
const ENGLISH_ONLY: [&str; 2] = ["support", "document"];

/// French words that never take an ending: "avis" is a review, the Spanish "aviso" a notice.
const WHOLE: [&str; 2] = ["avis", "colis"];

/// Matches an ASCII domain token against an alphanumeric-trimmed query word, with the [`ENDINGS`]. A short token ("cs") has to be the word.
fn ascii_stem_word_matches(word: &str, term: &str) -> bool {
    let w = word.trim_matches(|c: char| !c.is_alphanumeric());
    if w.is_empty() || term.is_empty() {
        return false;
    }
    if w == term {
        return true;
    }
    let endings = if ENGLISH_ONLY.contains(&term) { &ENDINGS[..7] } else { &ENDINGS[..] };
    term.len() > 3 && !WHOLE.contains(&term) && w.strip_prefix(term).is_some_and(|ending| endings.contains(&ending))
}

/// Goods stay beside a kind that only the endings of other languages found, if one of these words stands before it: "Kopfhörer haben die besten Bewertungen",
/// "Kartons für Pakete", "Artikel mit den meisten Bestellungen". Without the ending the question would have been about goods alone.
const BESIDE_GOODS: [&str; 26] = [
    "mit", "met", "con", "com", "with", "avec", "für", "per", "voor", "para", "pour", "for", "na", "haben", "hat", "hanno", "ha", "heeft", "hebben", "tienen", "tiene", "ohne", "senza", "zonder", "sin", "sans",
];

/// The question calls something goods, by the words of the dictionary: "Artikel aus zurückgesendeten Bestellungen", "productos vendidos durante la promoción"
fn names_goods(words: &[String]) -> bool {
    static GOODS: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
    let goods = GOODS.get_or_init(|| {
        let listed = logis_pug::parsing::BIAS_DICT.get("search_bridge").and_then(|b| b.get("domain_words")).and_then(|d| d.get("goods")).and_then(|v| v.as_array());
        listed.into_iter().flatten().filter_map(|term| term.as_str()).map(str::to_lowercase).collect()
    });
    words.iter().any(|word| goods.iter().any(|term| if term.is_ascii() { ascii_stem_word_matches(word, term) } else { word.contains(term) }))
}

/// Whether a kind so many words behind this one only says how the goods are, or how to sort them: "Schuhe mit den besten Bewertungen", "scarpe con spedizione
/// gratuita", "zapatillas en promoción", "vestido para evento", "in ordine di prezzo". Nobody describes goods by their orders ("customers with orders over
/// 100 euro"), and in Dutch "en" joins two things ("klanten en bestellingen").
fn describes_goods(kind: &str, before: &str, back: usize) -> bool {
    match before {
        "con" | "com" | "mit" | "met" | "with" | "avec" => matches!(kind, "event" | "coupon" | "review" | "tracking"),
        "in" if back == 1 && kind == "order" => true,
        "in" | "en" => matches!(kind, "event" | "coupon"),
        "para" | "per" | "für" | "voor" | "pour" | "for" | "na" => kind == "event",
        _ => false,
    }
}

/// 🌟 [QUERY DOMAIN] 질의가 가리키는 문서 유형. 클레임·정산 어휘가 있으면 우선 잡고, 가리키는 낱말이 없으면 상품입니다.
///   주문 · 배송 문서는 상품명을 함께 담아 상품을 찾는 질의에 같이 걸립니다. 합성 평가에서 정답 유형만 놓고 재면 질의 전체 벡터의
///   MRR 이 0.47 에서 0.70 으로 오릅니다. 영문 낱말은 어간 경계(orders ✓, orderly ✗), 한글은 합성어(주문번호) 를 고려해 포함 여부로 봅니다.
pub fn query_domains(query: &str, vocabulary: &[(String, Vec<String>)]) -> Vec<String> {
    let words: Vec<String> = query
        .split_whitespace()
        .map(|w| {
            let low = w.to_lowercase();
            let trimmed = low.trim_matches(|c: char| !c.is_alphanumeric() && c != '\'' && c != '’');
            trimmed
                .strip_suffix("'s")
                .or_else(|| trimmed.strip_suffix("’s"))
                .unwrap_or(trimmed)
                .to_string()
        })
        .filter(|w| !w.is_empty())
        .collect();
    let goods_named = names_goods(&words);
    let mut out: Vec<String> = Vec::new();
    let mut asked_for = false; // some kind is what the question is about, and not only how the goods are
    for (domain, terms) in vocabulary {
        let names = |at: usize, w: &String| {
            // The Italian campaign is the countryside too: "stivali da campagna"
            if w == "campagna" && at > 0 && words[at - 1] == "da" { return false; }
            terms.iter().any(|t| {
                let t = t.trim().to_lowercase();
                if t.is_empty() {
                    return false;
                }
                if t.is_ascii() {
                    ascii_stem_word_matches(w, &t)
                } else {
                    w.contains(&t)
                }
            })
        };
        let naming: Vec<usize> = words.iter().enumerate().filter(|(at, w)| names(*at, w)).map(|(at, _)| at).collect();
        // Found without the ending of another language: as it stands in the dictionary, with an English ending, or in a script of its own
        let as_it_is = |w: &String| terms.iter().map(|t| t.trim().to_lowercase()).filter(|t| !t.is_empty()).any(|t| if t.is_ascii() { *w == t || w.strip_prefix(&t).is_some_and(|ending| ENDINGS[..7].contains(&ending)) } else { w.contains(&t) });
        let beside_goods = |at: usize| {
            let by_its_ending = !as_it_is(&words[at]);
            by_its_ending && goods_named || (1..=4).any(|back| at >= back && (describes_goods(domain, &words[at - back], back) || by_its_ending && BESIDE_GOODS.contains(&words[at - back].as_str())))
        };
        asked_for |= naming.iter().any(|&at| !beside_goods(at));
        if !naming.is_empty() && !out.contains(domain) {
            out.push(domain.clone());
        }
    }
    let low = query.to_lowercase();
    const CLAIM_TRIGGERS: &[&str] = &[
        "반품", "교환", "취소", "환불", "클레임", "회수", "부분취소", "부분환불",
        "return", "refund", "exchange", "claim", "chargeback", "cancel",
        "返品", "交換", "返金", "退货", "退款", "storno", "retour", "devolución", "reembolso", "vrácen", "مرتجع",
    ];
    const SETTLEMENT_TRIGGERS: &[&str] = &[
        "정산", "수수료", "미지급", "미정산", "대사",
        "settlement", "payout", "commission", "reconciliation",
        "精算", "決済", "结算", "abrechnung", "règlement", "liquidación",
    ];
    let has_settlement = SETTLEMENT_TRIGGERS.iter().any(|kw| {
        if kw.is_ascii() {
            words.iter().any(|w| ascii_stem_word_matches(w, kw))
        } else {
            low.contains(kw)
        }
    });
    let has_claim = CLAIM_TRIGGERS.iter().any(|kw| {
        if kw.is_ascii() {
            words.iter().any(|w| ascii_stem_word_matches(w, kw))
        } else {
            low.contains(kw)
        }
    });
    if has_settlement && !out.iter().any(|d| d == "settlement") {
        out.push("settlement".to_string());
    }
    if has_claim && !out.iter().any(|d| d == "claim") {
        out.push("claim".to_string());
    }
    if out.is_empty() || !asked_for && !has_claim && !has_settlement {
        out.push("goods".to_string());
    }
    out
}

/// Lightweight deterministic facet counts returned immediately with search results (`by_type`, `by_status`, `by_mode`, `by_channel_cc`, `by_audit_class`).
#[derive(Debug, Clone, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct FacetCounts {
    pub total: usize,
    pub by_type: std::collections::BTreeMap<String, usize>,
    pub by_status: std::collections::BTreeMap<String, usize>,
    pub by_mode: std::collections::BTreeMap<String, usize>,
    pub by_channel_cc: std::collections::BTreeMap<String, usize>,
    pub by_audit_class: std::collections::BTreeMap<String, usize>,
}

/// Computes facet counts in O(N) over search hits without invoking any generative model.
pub fn compute_facet_counts(ranked_results: &[Value]) -> FacetCounts {
    let mut out = FacetCounts {
        total: ranked_results.len(),
        ..Default::default()
    };
    for row in ranked_results {
        let parsed: Option<Value> = row
            .get("text")
            .and_then(|v| v.as_str())
            .and_then(|s| serde_json::from_str::<Value>(s).ok());
        let doc = parsed.as_ref().unwrap_or(row);

        let ty = row
            .get("doc_type")
            .or_else(|| row.get("context_type"))
            .or_else(|| doc.get("doc_type"))
            .or_else(|| doc.get("type"))
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty());
        if let Some(t) = ty {
            *out.by_type.entry(t.to_string()).or_insert(0) += 1;
        }

        let status = doc.get("status").and_then(|v| match v {
            Value::String(s) if !s.trim().is_empty() => Some(s.trim().to_string()),
            Value::Number(n) => Some(
                n.as_i64()
                    .and_then(logis_schema::logic::status_name)
                    .map(str::to_string)
                    .unwrap_or_else(|| n.to_string()),
            ),
            _ => None,
        });
        if let Some(st) = status {
            *out.by_status.entry(st).or_insert(0) += 1;
        }

        let mode = row
            .get("mode")
            .or_else(|| doc.get("mode"))
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty());
        if let Some(m) = mode {
            *out.by_mode.entry(m.to_string()).or_insert(0) += 1;
        }

        let cc = row
            .get("cc")
            .or_else(|| doc.get("cc"))
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty());
        if let Some(c) = cc {
            *out.by_channel_cc.entry(c.to_string()).or_insert(0) += 1;
        }

        let audit_cls = row
            .get("audit_class")
            .or_else(|| doc.get("audit_class"))
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty());
        if let Some(ac) = audit_cls {
            *out.by_audit_class.entry(ac.to_string()).or_insert(0) += 1;
        }
    }
    out
}

/// 순위 목록을 (목록, 가중치) 로 받아 역순위 가중합으로 합칩니다. 동점은 id 순이라 실행마다 같습니다.
pub fn fuse(lists: &[(&[String], f32)], k: f32) -> Vec<(String, f32)> {
    let mut score: HashMap<&str, f32> = HashMap::new();
    for (list, weight) in lists {
        for (rank, id) in list.iter().enumerate() {
            *score.entry(id.as_str()).or_insert(0.0) += weight / (k + rank as f32 + 1.0);
        }
    }
    let mut out: Vec<(String, f32)> = score.into_iter().map(|(id, s)| (id.to_string(), s)).collect();
    out.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal).then_with(|| a.0.cmp(&b.0)));
    out
}

/// Expands `query_terms` with `premium_discount_nms::normalize::normalize` noun lemmas / stems
/// so Korean particles & conjugated predicates recall literal & sparse search tracks cleanly.
pub fn query_terms_with_nms(query: &str) -> Vec<String> {
    let mut out = query_terms(query);
    let norm = premium_discount_nms::normalize::normalize(query);
    for w in norm.words {
        for cand in [w.surface, w.lemma, w.stem] {
            let clean = cand.trim().to_lowercase();
            if clean.chars().count() >= 2 && !out.contains(&clean) {
                out.push(clean);
            }
        }
    }
    out
}

/// Fuses NMS-normalized literal track with caller-provided vector/FTS/sparse/vision tracks via single-stage RRF.
pub fn fuse_query_tracks_with_nms(
    query: &str,
    docs: &[(String, String)],
    tracks: FusionTracks<'_>,
    k: f32,
) -> Vec<(String, f32)> {
    let nms_terms = query_terms_with_nms(query);
    let nms_literal = literal_ranking(&nms_terms, docs);
    if nms_literal.is_empty() {
        return fuse_query_tracks(&tracks, k);
    }
    if tracks.literal.is_empty() {
        let filled = FusionTracks {
            literal: &nms_literal,
            ..tracks
        };
        return fuse_query_tracks(&filled, k);
    }
    // Single-stage RRF: combine caller literal track and NMS literal track before calling fuse_query_tracks
    // so tracks are never double-fused.
    let mut merged_literal: Vec<String> = Vec::with_capacity(tracks.literal.len() + nms_literal.len());
    let mut seen = std::collections::HashSet::with_capacity(tracks.literal.len() + nms_literal.len());
    for id in tracks.literal.iter().chain(nms_literal.iter()) {
        if seen.insert(id.clone()) {
            merged_literal.push(id.clone());
        }
    }
    let filled = FusionTracks {
        literal: &merged_literal,
        ..tracks
    };
    fuse_query_tracks(&filled, k)
}

/// Applies raw-score-proportional `AdaptiveScopeBoost` to in-scope documents without allowing
/// a borderline in-scope floor hit to invert a strongly higher-scoring out-of-scope document (`LC-PD-02`).
pub fn apply_adaptive_scope_boost(
    ranked: &[(String, f32)],
    in_scope_ids: &std::collections::HashSet<String>,
    boost: premium_discount_nms::scope::AdaptiveScopeBoost,
) -> Vec<(String, f32)> {
    let mut out: Vec<(String, f32)> = ranked
        .iter()
        .map(|(id, score)| {
            let boosted = if in_scope_ids.contains(id) {
                score + boost.boost(*score)
            } else {
                *score
            };
            (id.clone(), boosted)
        })
        .collect();
    out.sort_by(|a, b| {
        b.1.total_cmp(&a.1)
            .then_with(|| a.0.cmp(&b.0))
    });
    out
}

/// Single-stage NMS-normalized RRF + proportional `AdaptiveScopeBoost` fusion (`LC-PD-02`).
/// Normalizes fused RRF scores by the top score into `[0, 1]` before applying `AdaptiveScopeBoost`
/// so rank-compressed RRF values (`~0.047..0.22`) reach the cosine boost floor (`0.42`).
pub fn fuse_query_tracks_with_nms_and_scope(
    query: &str,
    docs: &[(String, String)],
    tracks: FusionTracks<'_>,
    k: f32,
    in_scope_ids: &std::collections::HashSet<String>,
    boost: premium_discount_nms::scope::AdaptiveScopeBoost,
) -> Vec<(String, f32)> {
    let mut fused = fuse_query_tracks_with_nms(query, docs, tracks, k);
    if let Some(top) = fused.first().map(|(_, s)| *s) {
        if top > 0.0 && top.is_finite() {
            let inv = 1.0 / top;
            for (_, score) in &mut fused {
                *score *= inv;
            }
        }
    }
    apply_adaptive_scope_boost(&fused, in_scope_ids, boost)
}

/// Configuration for Hill-2 convex dense+sparse fusion on `[0, 1]` scale.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Hill2FusionConfig {
    pub alpha: f32,
    pub k_sparse: f32,
    pub floor_cosine: f32,
    pub expected_embed_dim: Option<usize>,
}

impl Default for Hill2FusionConfig {
    fn default() -> Self {
        Self {
            alpha: 0.65,
            k_sparse: 1.0,
            floor_cosine: 0.0,
            expected_embed_dim: None,
        }
    }
}

/// Per-document signal input for [`fuse_hill2_convex`] and [`fuse_hill2_with_scope_and_guards`].
#[derive(Debug, Clone, Copy)]
pub struct Hill2DocInput<'a> {
    pub id: &'a str,
    pub dense_cosine: f32,
    pub sparse_bm25: f32,
    pub embed_dim: Option<usize>,
}

/// Computes `alpha * dense + (1 - alpha) * Hill2(sparse_bm25)` while dropping non-finite inputs
/// and embedding dimension mismatches when `cfg.expected_embed_dim` is set.
pub fn fuse_hill2_convex(
    docs: &[Hill2DocInput<'_>],
    cfg: &Hill2FusionConfig,
) -> Vec<(String, f32)> {
    let alpha = if cfg.alpha.is_finite() {
        cfg.alpha.clamp(0.0, 1.0)
    } else {
        0.65
    };
    let k_sp = if cfg.k_sparse.is_finite() && cfg.k_sparse > 1e-6 {
        cfg.k_sparse
    } else {
        1.0
    };
    let floor = if cfg.floor_cosine.is_finite() {
        cfg.floor_cosine
    } else {
        0.0
    };

    let mut out: Vec<(String, f32)> = Vec::with_capacity(docs.len());
    for doc in docs {
        if !doc.dense_cosine.is_finite() || !doc.sparse_bm25.is_finite() {
            continue;
        }
        if let Some(exp_dim) = cfg.expected_embed_dim {
            if doc.embed_dim != Some(exp_dim) {
                continue;
            }
        }
        let dense_clamped = doc.dense_cosine.clamp(0.0, 1.0);
        let dense_term = if dense_clamped < floor { 0.0 } else { dense_clamped };
        let sparse_term = if doc.sparse_bm25 > 0.0 {
            let x = doc.sparse_bm25 / k_sp;
            let x2 = x * x;
            x2 / (1.0 + x2)
        } else {
            0.0
        };
        let score = alpha * dense_term + (1.0 - alpha) * sparse_term;
        if score.is_finite() {
            out.push((doc.id.to_string(), score));
        }
    }
    out.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    out
}

/// Applies ledger ghost-ID filtering, [`fuse_hill2_convex`], and proportional [`AdaptiveScopeBoost`].
pub fn fuse_hill2_with_scope_and_guards(
    docs: &[Hill2DocInput<'_>],
    cfg: &Hill2FusionConfig,
    valid_ledger_ids: Option<&std::collections::HashSet<String>>,
    in_scope_ids: &std::collections::HashSet<String>,
    boost: premium_discount_nms::scope::AdaptiveScopeBoost,
) -> Vec<(String, f32)> {
    let filtered: Vec<Hill2DocInput<'_>> = match valid_ledger_ids {
        Some(valid) => docs.iter().copied().filter(|d| valid.contains(d.id)).collect(),
        None => docs.to_vec(),
    };
    let ranked = fuse_hill2_convex(&filtered, cfg);
    apply_adaptive_scope_boost(&ranked, in_scope_ids, boost)
}

/// 🌟 [CONDITION GROUNDING] 조건 값이 이 행의 칸에 실제로 있는지 봅니다. 프론트엔드의 contains 와 같이 대소문자를 무시합니다.
pub fn field_contains(row: &Value, field: &str, value: &str) -> bool {
    let want = value.to_lowercase();
    match row.get(field) {
        Some(Value::String(s)) => s.to_lowercase().contains(&want),
        Some(Value::Number(n)) => n.to_string().contains(&want),
        Some(Value::Array(a)) => a.iter().any(|x| x.as_str().map_or(false, |s| s.to_lowercase().contains(&want))),
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nms_normalized_terms_boost_korean_noun_recall_in_rrf() {
        let terms = query_terms_with_nms("컨테이너는 선적이 완료된 인보이스");
        assert!(terms.iter().any(|t| t == "컨테이너"));
        assert!(terms.iter().any(|t| t == "선적"));
        let docs = vec![
            ("doc-1".to_string(), "일반 텍스트".to_string()),
            ("doc-2".to_string(), "컨테이너 선적 인보이스 bl-901".to_string()),
        ];
        let fused = fuse_query_tracks_with_nms(
            "컨테이너는 선적이",
            &docs,
            FusionTracks {
                sparse: &["doc-2".to_string(), "doc-1".to_string()],
                fts: &["doc-1".to_string(), "doc-2".to_string()],
                ..Default::default()
            },
            FUSION_K,
        );
        assert_eq!(fused.first().map(|(id, _)| id.as_str()), Some("doc-2"));
    }

    #[test]
    fn single_stage_rrf_avoids_double_rrf_rank_compression_and_top_k_pins_id() {
        let docs = vec![
            ("d1".to_string(), "general invoice bl-0001 summary".to_string()),
            ("d2".to_string(), "contract msck-2026-99100 special item".to_string()),
            ("d3".to_string(), "general invoice other summary".to_string()),
        ];
        let terms = vec!["msck-2026-99100".to_string(), "invoice".to_string()];
        let top = literal_ranking_top_k(&terms, &docs, 2);
        assert_eq!(top, vec!["d2".to_string(), "d1".to_string()]);

        // Verify fuse_query_tracks_with_nms produces exact single-stage RRF scores when tracks.literal is populated.
        let lit = vec!["d2".to_string()];
        let vec_track = vec!["d1".to_string(), "d2".to_string()];
        let fused = fuse_query_tracks_with_nms(
            "msck-2026-99100",
            &docs,
            FusionTracks {
                vector: &vec_track,
                literal: &lit,
                ..Default::default()
            },
            FUSION_K,
        );
        let expected_single = fuse_query_tracks(
            &FusionTracks {
                vector: &vec_track,
                literal: &lit,
                ..Default::default()
            },
            FUSION_K,
        );
        assert_eq!(fused, expected_single);
    }

    #[test]
    fn adaptive_scope_boost_prevents_floor_inversion_and_boosts_strong_match() {
        let boost = premium_discount_nms::scope::AdaptiveScopeBoost {
            full: 0.12,
            floor: 0.42,
            ramp: 0.12,
            min_frac: 0.25,
        };
        let in_scope = std::collections::HashSet::from(["weak-in".to_string(), "strong-in".to_string()]);
        let ranked = vec![
            ("out-strong".to_string(), 0.52),
            ("weak-in".to_string(), 0.43),
            ("strong-in".to_string(), 0.49),
        ];
        // weak-in (0.43 + 0.03 = 0.46) < out-strong (0.52), while strong-in (0.49 + 0.09 = 0.58) > out-strong (0.52).
        let boosted = apply_adaptive_scope_boost(&ranked, &in_scope, boost);
        assert_eq!(boosted[0].0, "strong-in");
        assert_eq!(boosted[1].0, "out-strong");
        assert_eq!(boosted[2].0, "weak-in");
    }

    #[test]
    fn a_kind_is_named_by_its_plural_in_every_language() {
        let vocabulary = [("order", "order bestellung ordin bestelling pedido"), ("tracking", "sendung spedizion zending"), ("event", "event promoci campagn campagna"), ("cs_memo", "cs support"), ("review", "avis")]
            .map(|(kind, terms)| (kind.to_string(), terms.split(' ').map(String::from).collect::<Vec<_>>()));
        for (question, kind) in [
            ("Bestellungen im April", "order"), ("ordini ad aprile", "order"), ("bestellingen in april", "order"), ("pedidos de abril", "order"), ("ordered in May", "order"),
            ("Sendungen an Taylor", "tracking"), ("spedizioni consegnate a Taylor", "tracking"), ("zendingen die in juli zijn bezorgd", "tracking"),
            ("eventi di maggio", "event"), ("promociones de verano", "event"), ("promoción de verano", "event"),
            ("supporto per telefono", "goods"), ("supported in Italy", "cs_memo"), ("campagna di primavera", "event"), ("stivali da campagna", "goods"), ("les avis de mai", "review"), ("un aviso", "goods"), ("Ordern im April", "order"), ("an orderly shelf", "goods"), ("eventually", "goods"), ("ordina per prezzo", "goods"), ("cso", "goods"),
        ] {
            assert_eq!(query_domains(question, &vocabulary), [kind], "{question}");
        }
        // 상품을 꾸밀 뿐인 말입니다. 상품이 빠지면 '50유로 아래' 라는 조건도 함께 사라졌습니다
        let vocabulary = [("order", "bestellung bestelling ordin"), ("event", "promozion promoci event"), ("review", "bewertung recension"), ("tracking", "spedizion paket")].map(|(kind, terms)| (kind.to_string(), terms.split(' ').map(String::from).collect::<Vec<_>>()));
        for (question, kinds) in [
            ("scarpe in promozione sotto i 50 euro", vec!["event", "goods"]), ("Schuhe mit guten Bewertungen unter 50 Euro", vec!["review", "goods"]), ("scarpe con spedizione gratuita", vec!["tracking", "goods"]),
            ("zapatillas en promoción", vec!["event", "goods"]), ("Bestellungen mit guten Bewertungen", vec!["order", "review"]), ("promozioni di primavera", vec!["event"]),
            ("Kunden mit Bestellungen über 100 Euro", vec!["order", "goods"]), ("klanten en bestellingen van juni", vec!["order"]),
            ("Welche Kopfhörer haben die besten Bewertungen?", vec!["review", "goods"]), ("Kartons für Pakete unter 20 Euro", vec!["tracking", "goods"]), ("Artikel mit den meisten Bestellungen", vec!["order", "goods"]),
            ("Schuhe mit den besten Bewertungen unter 50 Euro", vec!["review", "goods"]), ("scarpe sotto i 50 euro in ordine di prezzo", vec!["order", "goods"]), ("vestido para evento formal", vec!["event", "goods"]),
        ] {
            assert_eq!(query_domains(question, &vocabulary), kinds, "{question}");
        }
    }

    #[test]
    fn query_domains_captures_claim_alongside_order() {
        let vocab = vec![("order".to_string(), vec!["주문".to_string()])];
        let domains = query_domains("주문 반품 건", &vocab);
        assert!(domains.contains(&"order".to_string()));
        assert!(domains.contains(&"claim".to_string()));
    }

    #[test]
    fn rrf_with_nms_and_scope_normalizes_before_adaptive_boost() {
        let docs = vec![
            ("d1".to_string(), "invoice alpha".to_string()),
            ("d2".to_string(), "invoice beta".to_string()),
            ("d3".to_string(), "unrelated gamma".to_string()),
        ];
        let vec_track = vec!["d1".to_string(), "d2".to_string(), "d3".to_string()];
        let fts_track = vec!["d2".to_string(), "d1".to_string()];
        let in_scope = std::collections::HashSet::from(["d2".to_string()]);
        let boost = premium_discount_nms::scope::AdaptiveScopeBoost {
            full: 0.12,
            floor: 0.42,
            ramp: 0.12,
            min_frac: 0.25,
        };
        let res = fuse_query_tracks_with_nms_and_scope(
            "invoice",
            &docs,
            FusionTracks {
                vector: &vec_track,
                fts: &fts_track,
                ..Default::default()
            },
            FUSION_K,
            &in_scope,
            boost,
        );
        // Without normalization, top RRF ~0.095 < floor (0.42) so boost would be 0.
        // With top-normalization, d1 & d2 start near 1.0 and in-scope d2 receives full boost (> 1.0).
        let d2_score = res.iter().find(|(id, _)| id == "d2").unwrap().1;
        assert!(d2_score > 1.0, "expected normalized RRF + boost > 1.0, got {d2_score}");
        assert_eq!(res[0].0, "d2");
    }

    #[test]
    fn hill2_hybrid_regimes_dim_guard_and_ghost_ledger_filter_work() {
        let cfg = Hill2FusionConfig {
            alpha: 0.65,
            k_sparse: 2.0,
            floor_cosine: 0.10,
            expected_embed_dim: Some(256),
        };
        let docs = vec![
            // Regime 1: high dense + high sparse
            Hill2DocInput { id: "both-strong", dense_cosine: 0.88, sparse_bm25: 4.0, embed_dim: Some(256) },
            // Regime 2: high dense + zero sparse
            Hill2DocInput { id: "dense-only", dense_cosine: 0.90, sparse_bm25: 0.0, embed_dim: Some(256) },
            // Regime 3: zero dense + high sparse
            Hill2DocInput { id: "sparse-only", dense_cosine: 0.0, sparse_bm25: 6.0, embed_dim: Some(256) },
            // Regime 4: weak both (dense below floor_cosine -> zeroed)
            Hill2DocInput { id: "weak-both", dense_cosine: 0.05, sparse_bm25: 0.2, embed_dim: Some(256) },
            // Guard checks: dim mismatch, NaN, and ghost ledger ID
            Hill2DocInput { id: "wrong-dim", dense_cosine: 0.99, sparse_bm25: 9.0, embed_dim: Some(768) },
            Hill2DocInput { id: "nan-doc", dense_cosine: f32::NAN, sparse_bm25: 5.0, embed_dim: Some(256) },
            Hill2DocInput { id: "ghost-doc", dense_cosine: 0.99, sparse_bm25: 9.0, embed_dim: Some(256) },
        ];
        let valid_ledger = std::collections::HashSet::from([
            "both-strong".to_string(),
            "dense-only".to_string(),
            "sparse-only".to_string(),
            "weak-both".to_string(),
            "wrong-dim".to_string(),
            "nan-doc".to_string(),
        ]);
        let in_scope = std::collections::HashSet::from(["dense-only".to_string()]);
        let boost = premium_discount_nms::scope::AdaptiveScopeBoost {
            full: 0.12,
            floor: 0.42,
            ramp: 0.12,
            min_frac: 0.25,
        };
        let ranked = fuse_hill2_with_scope_and_guards(
            &docs,
            &cfg,
            Some(&valid_ledger),
            &in_scope,
            boost,
        );
        let ids: Vec<&str> = ranked.iter().map(|(id, _)| id.as_str()).collect();
        assert_eq!(ids.len(), 4, "guards must drop wrong-dim, nan-doc, and ghost-doc: {ranked:?}");
        assert!(!ids.contains(&"wrong-dim"));
        assert!(!ids.contains(&"nan-doc"));
        assert!(!ids.contains(&"ghost-doc"));
        assert_eq!(ids[3], "weak-both");

        let raw_convex = fuse_hill2_convex(&docs[..4], &cfg);
        assert_eq!(raw_convex[0].0, "both-strong");
        assert!(raw_convex[1].0 == "dense-only");
        assert!(raw_convex[2].0 == "sparse-only");
        assert!(raw_convex[0].1 <= 1.0 && raw_convex[3].1 >= 0.0);
    }
}
