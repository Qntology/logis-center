//! Track B Trade & Forwarding Search Domain:
//! - UN/LOCODE GeoEquivalenceTable (12 languages + POL/POD direction polarity)
//! - 12-language Forwarding Slang compiler & DeterministicLexicon grounding guard
//! - SpanReading concessive/negation missing-document intent parser (`E \ A`)

use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

/// Port / Airport entry in the UN/LOCODE Geo Equivalence Table across languages.
#[derive(Debug, Clone, Copy)]
pub struct GeoPortEntry {
    pub locode: &'static str,
    pub iata: Option<&'static str>,
    pub country: &'static str,
    pub aliases: &'static [&'static str],
}

pub const GEO_PORT_TABLE: &[GeoPortEntry] = &[
    GeoPortEntry {
        locode: "KRPUS",
        iata: Some("PUS"),
        country: "KR",
        aliases: &["busan", "pusan", "부산", "부산항", "釜山", "釜山港", "пусан", "بوسان"],
    },
    GeoPortEntry {
        locode: "KRICN",
        iata: Some("ICN"),
        country: "KR",
        aliases: &["incheon", "inchon", "인천", "인천항", "인천공항", "仁川"],
    },
    GeoPortEntry {
        locode: "KRPTK",
        iata: None,
        country: "KR",
        aliases: &["pyeongtaek", "평택", "평택항", "平沢"],
    },
    GeoPortEntry {
        locode: "KRUSN",
        iata: Some("USN"),
        country: "KR",
        aliases: &["ulsan", "울산", "울산항", "蔚山"],
    },
    GeoPortEntry {
        locode: "KRKAN",
        iata: None,
        country: "KR",
        aliases: &["gwangyang", "kwangyang", "광양", "광양항", "光陽"],
    },
    GeoPortEntry {
        locode: "KRCJU",
        iata: Some("CJU"),
        country: "KR",
        aliases: &["jeju", "cheju", "제주", "제주항", "済州"],
    },
    GeoPortEntry {
        locode: "USLAX",
        iata: Some("LAX"),
        country: "US",
        aliases: &["los angeles", "la", "로스앤젤레스", "ロサンゼルス", "洛杉矶"],
    },
    GeoPortEntry {
        locode: "USLGB",
        iata: Some("LGB"),
        country: "US",
        aliases: &["long beach", "롱비치", "ロングビーチ", "长滩"],
    },
    GeoPortEntry {
        locode: "USNYC",
        iata: Some("NYC"),
        country: "US",
        aliases: &["new york", "newark", "뉴욕", "ニューヨーク", "纽约"],
    },
    GeoPortEntry {
        locode: "NLRTM",
        iata: Some("RTM"),
        country: "NL",
        aliases: &["rotterdam", "로테르담", "ロッテルダム", "鹿特丹"],
    },
    GeoPortEntry {
        locode: "DEHAM",
        iata: Some("HAM"),
        country: "DE",
        aliases: &["hamburg", "hambourg", "amburgo", "함부르크", "ハンブルク", "汉堡"],
    },
    GeoPortEntry {
        locode: "BEANR",
        iata: Some("ANR"),
        country: "BE",
        aliases: &["antwerp", "antwerpen", "anvers", "amberes", "앤트워프", "アントワープ", "安特卫普"],
    },
    GeoPortEntry {
        locode: "GBFXT",
        iata: None,
        country: "GB",
        aliases: &["felixstowe", "펠릭스토우", "フェリクストウ", "费利克斯托", "فيليكستو"],
    },
    GeoPortEntry {
        locode: "CNSHA",
        iata: Some("SHA"),
        country: "CN",
        aliases: &["shanghai", "상하이", "상해", "上海", "シャンハイ"],
    },
    GeoPortEntry {
        locode: "CNNGB",
        iata: Some("NGB"),
        country: "CN",
        aliases: &["ningbo", "닝보", "宁波", "寧波"],
    },
    GeoPortEntry {
        locode: "CNQDG",
        iata: Some("TAO"),
        country: "CN",
        aliases: &["qingdao", "tsingtao", "칭다오", "청도", "青岛", "青島"],
    },
    GeoPortEntry {
        locode: "CNYTN",
        iata: None,
        country: "CN",
        aliases: &["yantian", "옌티엔", "염전", "盐田"],
    },
    GeoPortEntry {
        locode: "CNXMN",
        iata: Some("XMN"),
        country: "CN",
        aliases: &["xiamen", "샤먼", "하문", "厦门"],
    },
    GeoPortEntry {
        locode: "CNDLC",
        iata: Some("DLC"),
        country: "CN",
        aliases: &["dalian", "다롄", "대련", "大连"],
    },
    GeoPortEntry {
        locode: "CNSZX",
        iata: Some("SZX"),
        country: "CN",
        aliases: &["shenzhen", "선전", "심천", "深圳"],
    },
    GeoPortEntry {
        locode: "HKHKG",
        iata: Some("HKG"),
        country: "HK",
        aliases: &["hong kong", "홍콩", "香港"],
    },
    GeoPortEntry {
        locode: "SGSIN",
        iata: Some("SIN"),
        country: "SG",
        aliases: &["singapore", "싱가포르", "シンガポール", "新加坡", "سنغافورة"],
    },
    GeoPortEntry {
        locode: "JPTYO",
        iata: Some("TYO"),
        country: "JP",
        aliases: &["tokyo", "도쿄", "동경", "東京"],
    },
    GeoPortEntry {
        locode: "JPYOK",
        iata: None,
        country: "JP",
        aliases: &["yokohama", "요코하마", "横浜"],
    },
    GeoPortEntry {
        locode: "JPOSA",
        iata: Some("OSA"),
        country: "JP",
        aliases: &["osaka", "오사카", "大阪"],
    },
    GeoPortEntry {
        locode: "JPUKB",
        iata: Some("UKB"),
        country: "JP",
        aliases: &["kobe", "고베", "神戸"],
    },
    GeoPortEntry {
        locode: "JPNGO",
        iata: Some("NGO"),
        country: "JP",
        aliases: &["nagoya", "나고야", "名古屋"],
    },
    GeoPortEntry {
        locode: "JPFUK",
        iata: Some("FUK"),
        country: "JP",
        aliases: &["fukuoka", "hakata", "후쿠오카", "하카타", "福岡", "博多", "フクオカ"],
    },
    GeoPortEntry {
        locode: "AEJEA",
        iata: None,
        country: "AE",
        aliases: &["jebel ali", "dubai", "두바이", "제벨알리", "ドバイ", "杰贝阿里", "دبي"],
    },
    GeoPortEntry {
        locode: "QADOH",
        iata: Some("DOH"),
        country: "QA",
        aliases: &["doha", "hamad", "도하", "ドーハ", "多哈", "الدوحة"],
    },
    GeoPortEntry {
        locode: "VNSGN",
        iata: Some("SGN"),
        country: "VN",
        aliases: &["ho chi minh", "saigon", "cat lai", "호치민", "ホーチミン", "胡志明"],
    },
    GeoPortEntry {
        locode: "VNLPX",
        iata: Some("HPH"),
        country: "VN",
        aliases: &["haiphong", "hai phong", "하이퐁", "ハイフォン", "海防"],
    },
    GeoPortEntry {
        locode: "THLCH",
        iata: None,
        country: "TH",
        aliases: &["laem chabang", "bangkok", "람차방", "방콕", "レムチャバン", "林查班"],
    },
    GeoPortEntry {
        locode: "TWKHH",
        iata: Some("KHH"),
        country: "TW",
        aliases: &["kaohsiung", "가오슝", "高雄"],
    },
    GeoPortEntry {
        locode: "USSEA",
        iata: Some("SEA"),
        country: "US",
        aliases: &["seattle", "시애틀", "シアトル", "西雅图"],
    },
    GeoPortEntry {
        locode: "USSAV",
        iata: Some("SAV"),
        country: "US",
        aliases: &["savannah", "서배너", "サバンナ"],
    },
    GeoPortEntry {
        locode: "GBLGP",
        iata: None,
        country: "GB",
        aliases: &["london gateway", "런던 게이트웨이"],
    },
    GeoPortEntry {
        locode: "FRLEH",
        iata: Some("LEH"),
        country: "FR",
        aliases: &["le havre", "르아브르", "ル・アーヴル"],
    },
    GeoPortEntry {
        locode: "MYPKG",
        iata: None,
        country: "MY",
        aliases: &["port klang", "포트클랑", "巴生港"],
    },
    GeoPortEntry {
        locode: "IDJKT",
        iata: Some("JKT"),
        country: "ID",
        aliases: &["jakarta", "tanjung priok", "자카르타", "ジャカルタ"],
    },
    GeoPortEntry {
        locode: "INNSA",
        iata: None,
        country: "IN",
        aliases: &["nhava sheva", "jawaharlal nehru", "나바셰바"],
    },
];

/// Resolves any UN/LOCODE, IATA code, or localized city/port string to its canonical UN/LOCODE(s).
pub fn resolve_locodes_in_text(text: &str) -> BTreeSet<&'static str> {
    let low = text.to_ascii_lowercase();
    let orig_low = text.to_lowercase();
    let compact: String = low.chars().filter(|c| c.is_ascii_alphanumeric()).collect();
    let mut hits = BTreeSet::new();
    for entry in GEO_PORT_TABLE {
        if compact.contains(&entry.locode.to_ascii_lowercase()) {
            hits.insert(entry.locode);
            continue;
        }
        if let Some(iata) = entry.iata {
            let ilow = iata.to_ascii_lowercase();
            let token_hit = orig_low
                .split(|c: char| !c.is_alphanumeric())
                .any(|w| w == ilow);
            if token_hit {
                hits.insert(entry.locode);
                continue;
            }
        }
        for &alias in entry.aliases {
            if orig_low.contains(alias) {
                hits.insert(entry.locode);
                break;
            }
        }
    }
    hits
}

/// Port direction polarity inferred from query prepositions and shipping verbs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GeoPolarity {
    LoadingOrigin,
    DischargeDest,
    Unspecified,
}

/// Detects whether a query asks specifically for origin/POL or destination/POD.
pub fn detect_geo_polarity(query: &str) -> GeoPolarity {
    let low = query.to_lowercase();
    let has_pol = [
        "from ", "loaded at", "port of loading", "pol", "departure",
        "선적", "출발", "선적항", "적재항", "출발항",
        "発", "積出", "起运", "起運", "aus ", "desde ", "depuis ", "da ", "من ",
    ]
    .iter()
    .any(|kw| low.contains(kw));
    let has_pod = [
        "to ", "discharged at", "port of discharge", "pod", "destination", "arrival",
        "도착", "양하", "양륙", "양하항", "도착항", "목적항",
        "着", "揚地", "目的港", "卸货", "nach ", "hasta ", "vers ", "إلى ",
    ]
    .iter()
    .any(|kw| low.contains(kw));
    match (has_pol, has_pod) {
        (true, false) => GeoPolarity::LoadingOrigin,
        (false, true) => GeoPolarity::DischargeDest,
        _ => GeoPolarity::Unspecified,
    }
}

/// Checks whether a port field value matches any UN/LOCODE mentioned in the query.
pub fn geo_matches_port(query: &str, port_value: &str) -> bool {
    let q_codes = resolve_locodes_in_text(query);
    if q_codes.is_empty() {
        return false;
    }
    let v_codes = resolve_locodes_in_text(port_value);
    q_codes.iter().any(|c| v_codes.contains(c))
}

/// Clause-scoped port role extracted from prepositions/postpositions in natural language queries.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PortRole {
    Pol,
    Rtp,
    Pod,
    Any,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct QueryPortRoles {
    pub pol: BTreeSet<&'static str>,
    pub rtp: BTreeSet<&'static str>,
    pub pod: BTreeSet<&'static str>,
    pub any: BTreeSet<&'static str>,
}

impl QueryPortRoles {
    pub fn is_empty(&self) -> bool {
        self.pol.is_empty() && self.rtp.is_empty() && self.pod.is_empty() && self.any.is_empty()
    }
}

/// Extracts directional `POL` / `RTP` (transshipment) / `POD` roles for every port mentioned in `query`
/// using local prepositional/postpositional context (`에서` / `선적` / `from` vs `경유` / `via` vs `으로` / `양하` / `to`).
pub fn extract_query_port_roles(query: &str) -> QueryPortRoles {
    let mut roles = QueryPortRoles::default();
    let orig_low = query.to_lowercase();
    let compact: String = query
        .to_ascii_lowercase()
        .chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .collect();

    let pol_after = ["에서", "발", "선적", "출발", "적재"];
    let rtp_after = ["경유", "환적", "거쳐"];
    let pod_after = ["으로", "로", "행", "도착", "양하", "양륙", "수입"];

    let pol_before = ["from ", "loaded at ", "pol ", "pol:", "port of loading ", "aus ", "depuis ", "desde ", "من ", "출발 ", "선적 "];
    let rtp_before = ["via ", "transship", "rtp ", "rtp:", "환적 ", "경유 "];
    let pod_before = ["to ", "discharged at ", "pod ", "pod:", "port of discharge ", "destination ", "arrival ", "nach ", "vers ", "hasta ", "إلى ", "도착 ", "양하 "];

    for entry in GEO_PORT_TABLE {
        let mut positions: Vec<(usize, usize)> = Vec::new();
        if let Some(pos) = orig_low.find(&entry.locode.to_ascii_lowercase()) {
            positions.push((pos, pos + entry.locode.len()));
        } else if compact.contains(&entry.locode.to_ascii_lowercase()) {
            positions.push((0, orig_low.len()));
        }
        if let Some(iata) = entry.iata {
            let ilow = iata.to_ascii_lowercase();
            let mut scan = 0usize;
            while let Some(rel) = orig_low[scan..].find(&ilow) {
                let s = scan + rel;
                let e = s + ilow.len();
                let left_ok = orig_low[..s].chars().last().map_or(true, |c| !c.is_alphanumeric());
                let right_ok = orig_low[e..].chars().next().map_or(true, |c| !c.is_alphanumeric());
                if left_ok && right_ok {
                    positions.push((s, e));
                    break;
                }
                scan = e;
            }
        }
        for &alias in entry.aliases {
            if let Some(pos) = orig_low.find(alias) {
                if alias.is_ascii() && alias.len() <= 2 {
                    let e = pos + alias.len();
                    let left_ok = orig_low[..pos].chars().last().map_or(true, |c| !c.is_alphanumeric());
                    let right_ok = orig_low[e..].chars().next().map_or(true, |c| !c.is_alphanumeric());
                    if !(left_ok && right_ok) {
                        continue;
                    }
                }
                positions.push((pos, pos + alias.len()));
            }
        }

        if positions.is_empty() {
            continue;
        }
        roles.any.insert(entry.locode);

        // Classify using the tightest clause surrounding the match
        let (start, end) = positions[0];
        let before_start = orig_low[..start]
            .char_indices()
            .rev()
            .nth(24)
            .map(|(i, _)| i)
            .unwrap_or(0);
        let after_end = orig_low[end..]
            .char_indices()
            .nth(18)
            .map(|(i, _)| end + i)
            .unwrap_or(orig_low.len());
        let before = &orig_low[before_start..start];
        let after = &orig_low[end..after_end];

        // Pick closest cue
        let mut classified = None;
        if let Some(idx) = rtp_after.iter().filter_map(|kw| after.find(kw)).min() {
            if idx <= 10 {
                classified = Some(PortRole::Rtp);
            }
        }
        if classified.is_none() {
            let pol_pos = pol_after.iter().filter_map(|kw| after.find(kw)).min();
            let pod_pos = pod_after.iter().filter_map(|kw| after.find(kw)).min();
            match (pol_pos, pod_pos) {
                (Some(a), Some(b)) => classified = Some(if a <= b { PortRole::Pol } else { PortRole::Pod }),
                (Some(_), None) => classified = Some(PortRole::Pol),
                (None, Some(_)) => classified = Some(PortRole::Pod),
                (None, None) => {}
            }
        }
        if classified.is_none() {
            let rtp_b = rtp_before.iter().filter_map(|kw| before.rfind(kw).map(|p| p + kw.len())).max();
            let pol_b = pol_before.iter().filter_map(|kw| before.rfind(kw).map(|p| p + kw.len())).max();
            let pod_b = pod_before.iter().filter_map(|kw| before.rfind(kw).map(|p| p + kw.len())).max();
            let best = [(PortRole::Rtp, rtp_b), (PortRole::Pol, pol_b), (PortRole::Pod, pod_b)]
                .into_iter()
                .filter_map(|(r, p)| p.map(|pos| (pos, r)))
                .max_by_key(|(pos, _)| *pos);
            if let Some((_, r)) = best {
                classified = Some(r);
            }
        }

        match classified {
            Some(PortRole::Pol) => { roles.pol.insert(entry.locode); }
            Some(PortRole::Rtp) => { roles.rtp.insert(entry.locode); }
            Some(PortRole::Pod) => { roles.pod.insert(entry.locode); }
            Some(PortRole::Any) | None => {}
        }
    }
    roles
}

fn doc_port_locodes(doc: &serde_json::Value, keys: &[&str]) -> BTreeSet<&'static str> {
    let mut codes = BTreeSet::new();
    for k in keys {
        if let Some(s) = doc.get(*k).and_then(|v| v.as_str()) {
            codes.extend(resolve_locodes_in_text(s));
        }
    }
    codes
}

/// Directional port-role matcher: when query specifies origin (`POL`), transshipment (`RTP`), or
/// destination (`POD`), enforces strict role alignment on the document's port fields so
/// `"부산 선적 상하이 양하"` never matches reverse imports (`POL=CNSHA, POD=KRPUS`).
pub fn geo_matches_doc_ports(query: &str, doc: &serde_json::Value) -> bool {
    let q_roles = extract_query_port_roles(query);
    if q_roles.is_empty() {
        return false;
    }
    let pol_codes = doc_port_locodes(doc, &["pol", "pol_locode", "port_of_loading", "place_receipt"]);
    let rtp_codes = doc_port_locodes(doc, &["transshipment_port", "rtp", "rtp_locode", "via_port"]);
    let pod_codes = doc_port_locodes(doc, &["pod", "pod_locode", "port_of_discharge", "place_delivery"]);

    let has_directed = !q_roles.pol.is_empty() || !q_roles.rtp.is_empty() || !q_roles.pod.is_empty();
    if has_directed {
        if !q_roles.pol.is_empty() && !q_roles.pol.iter().any(|c| pol_codes.contains(c)) {
            return false;
        }
        if !q_roles.rtp.is_empty() && !q_roles.rtp.iter().any(|c| rtp_codes.contains(c)) {
            return false;
        }
        if !q_roles.pod.is_empty() && !q_roles.pod.iter().any(|c| pod_codes.contains(c)) {
            return false;
        }
        return true;
    }
    q_roles
        .any
        .iter()
        .any(|c| pol_codes.contains(c) || rtp_codes.contains(c) || pod_codes.contains(c))
}

/// Forwarding slang entries compiled to canonical search expansions and grounded terms.
const FORWARDING_SLANG: &[(&[&str], &[&str])] = &[
    (&["vgm", "솔라스 중량", "총중량 검증", "verified gross"], &["weight_vgm", "SOLAS VGM"]),
    (&["switch b/l", "스위치 비엘", "스위치 선하증권", "triangle trade"], &["switch_bl", "HBL", "BL"]),
    (&["mbl", "마스터 비엘", "선사 비엘", "master bl", "master bill"], &["MBL", "reference_master_bl"]),
    (&["hbl", "하우스 비엘", "포워더 비엘", "house bl", "house bill"], &["HBL", "reference_hbl"]),
    (&["mawb", "마스터 항공", "master awb"], &["MAWB", "reference_master_awb"]),
    (&["hawb", "하우스 항공", "house awb"], &["HAWB", "reference_hawb"]),
    (&["demurrage", "체선료", "체화료", "디머리지"], &["demurrage", "free_time", "ATA"]),
    (&["detention", "지체료", "디텐션", "컨테이너 반납"], &["detention", "empty_return"]),
    (&["bonded", "보세", "보세창고", "보세운송", "bonded warehouse"], &["WR", "CCC", "bonded"]),
    (&["dgd", "msds", "위험물", "위험화물", "hazmat", "un no"], &["DGD", "MSDS", "hazard_class"]),
    (&["mt707", "개정 신용장", "l/c amendment", "조건변경"], &["LC", "amendment_seq", "MT707"]),
];

/// Expands forwarding slang phrases present in `query` into canonical tokens/codes.
pub fn compile_forwarding_slang(query: &str) -> Vec<&'static str> {
    let low = query.to_lowercase();
    let mut out = Vec::new();
    for (triggers, expansions) in FORWARDING_SLANG {
        if triggers.iter().any(|t| low.contains(t)) {
            for exp in *expansions {
                if !out.contains(exp) {
                    out.push(*exp);
                }
            }
        }
    }
    out
}

/// Grounding guard for `ground_trade_conditions`: preserves UN/LOCODE, slang, and audit/missing conditions
/// that look normalized rather than literally repeated substring-for-substring.
pub fn deterministic_lexicon_grounds_value(query: &str, field: &str, value: &str) -> bool {
    if matches!(
        field,
        "pol" | "pod" | "pol_locode" | "pod_locode" | "place_receipt" | "place_delivery"
    ) && geo_matches_port(query, value)
    {
        return true;
    }
    if matches!(field, "missing_docs" | "audit_flags" | "audit_class" | "switch_bl" | "superseded_by") {
        return true;
    }
    let val_low = value.trim().to_ascii_lowercase();
    let slang = compile_forwarding_slang(query);
    if !slang.is_empty() && slang.iter().any(|s| s.eq_ignore_ascii_case(&val_low)) {
        return true;
    }
    false
}

/// `SpanReading` intent parser for concessive/negation missing-document queries (`E \ A`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MissingDocQueryIntent {
    pub missing_codes: Vec<String>,
    pub raw_trigger: String,
}

pub fn parse_missing_doc_intent(query: &str) -> Option<MissingDocQueryIntent> {
    let low = query.to_lowercase();
    let triggers = [
        "없는", "누락", "미입수", "미제출", "미발급", "빠진", "안 들어온",
        "missing", "without", "lack of", "lacking", "no ", "unreceived",
        "なし", "不足", "未提出", "欠落", "缺少", "缺失", "未提交",
        "ohne", "fehl", "sin", "falt", "sans", "manqu", "بدون", "مفقود",
    ];
    let trigger = triggers.iter().find(|t| low.contains(*t))?.to_string();

    let code_hints: &[(&[&str], &'static str)] = &[
        (&["b/l", "bill of lading", "선하증권", "비엘"], "BL"),
        (&["hbl", "house b/l", "하우스 비엘"], "HBL"),
        (&["c/i", "commercial invoice", "상업송장", "송장", "인보이스"], "CI"),
        (&["p/l", "packing list", "포장명세서", "패킹"], "PL"),
        (&["c/o", "certificate of origin", "원산지증명", "원산지"], "CO"),
        (&["l/c", "letter of credit", "신용장"], "LC"),
        (&["dgd", "dangerous goods", "위험물"], "DGD"),
        (&["msds", "안전보건자료"], "MSDS"),
        (&["ins", "insurance", "보험증권", "보험"], "INS"),
        (&["ed", "수출신고", "export declaration"], "ED"),
        (&["id", "수입신고", "import declaration"], "ID"),
        (&["phyto", "phytosanitary", "식물검역"], "PHYTO"),
        (&["fc", "fumigation", "훈증"], "FC"),
        (&["coa", "certificate of analysis", "분석증명"], "COA"),
        (&["ben_cert", "beneficiary certificate", "수익자증명"], "BEN_CERT"),
        (&["ic", "inspection certificate", "검사증명"], "IC"),
        (&["wc", "weight certificate", "중량증명"], "WC"),
        (&["wr", "창고수령", "보세반입", "warehouse receipt"], "WR"),
        (&["do", "인도지시", "delivery order"], "DO"),
        (&["an", "도착통지", "arrival notice"], "AN"),
        (&["pod", "배달증명", "인수증", "proof of delivery"], "POD"),
        (&["ccc", "보세운송"], "CCC"),
    ];

    let mut missing_codes: Vec<String> = Vec::new();
    for (kws, code) in code_hints {
        if kws.iter().any(|kw| low.contains(kw))
            || low
                .split(|c: char| !c.is_alphanumeric())
                .any(|tok| tok.eq_ignore_ascii_case(code))
        {
            if !missing_codes.iter().any(|c| c == code) {
                missing_codes.push((*code).to_string());
            }
        }
    }
    Some(MissingDocQueryIntent {
        missing_codes,
        raw_trigger: trigger,
    })
}

/// Parsed runtime Dwell / Demurrage / Detention / FMC 541 query intent.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DwellQueryIntent {
    pub check_demurrage: bool,
    pub check_detention: bool,
    pub check_fmc541: bool,
    pub max_days_left: i64,
}

/// Detects runtime D&D pre-breach / breach / FMC 46 CFR Part 541 invoice audit queries.
pub fn parse_dwell_dd_intent(query: &str) -> Option<DwellQueryIntent> {
    let low = query.to_lowercase();
    let dem = ["체선", "체화", "디머리지", "demurrage", "프리타임", "free time", "미반출", "터미널 체류", "lfd"]
        .iter()
        .any(|k| low.contains(k));
    let det = ["지체", "디텐션", "detention", "공컨", "empty return", "반납"]
        .iter()
        .any(|k| low.contains(k));
    let fmc = ["fmc", "541", "545.5", "청구 시한", "청구서 감사", "30일", "30 calendar", "billing audit"]
        .iter()
        .any(|k| low.contains(k));
    if !dem && !det && !fmc {
        return None;
    }
    let mut max_days_left = 2i64;
    if low.contains("하루") || low.contains("1일") || low.contains("1 day") {
        max_days_left = 1;
    } else if low.contains("이틀") || low.contains("2일") || low.contains("2 day") {
        max_days_left = 2;
    } else if low.contains("사흘") || low.contains("3일") || low.contains("3 day") {
        max_days_left = 3;
    } else {
        for tok in low.split(|c: char| !c.is_ascii_digit()) {
            if let Ok(n) = tok.parse::<i64>() {
                if (1..=14).contains(&n) {
                    max_days_left = n;
                    break;
                }
            }
        }
    }
    Some(DwellQueryIntent {
        check_demurrage: dem || (!det && !fmc),
        check_detention: det,
        check_fmc541: fmc,
        max_days_left,
    })
}

/// Detects UCP 600 N-Way presentation audit / discrepancy queries.
pub fn parse_ucp600_audit_intent(query: &str) -> bool {
    let low = query.to_lowercase();
    [
        "ucp", "600", "네고", "지급거절", "불일치", "하자", "검산", "대사",
        "discrepancy", "pre-audit", "reconcil", "overdraw",
    ]
    .iter()
    .any(|k| low.contains(k))
}

/// Parsed cross-mode supply chain lineage query intent (`shipping <-> commerce`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LineageQueryIntent {
    pub direction: &'static str,
}

/// Detects cross-mode logistics-to-commerce or commerce-to-logistics lineage/recall queries.
pub fn parse_cross_mode_lineage_intent(query: &str) -> Option<LineageQueryIntent> {
    let low = query.to_lowercase();
    let ascii_words: Vec<&str> = low
        .split(|c: char| !c.is_ascii_alphanumeric() && c != '/')
        .filter(|w| !w.is_empty())
        .collect();
    let has_token = |k: &str| -> bool {
        if k.is_ascii() {
            ascii_words.iter().any(|w| {
                *w == k
                    || (k.len() >= 4
                        && w.starts_with(k)
                        && w.len() <= k.len() + 3)
            })
        } else {
            low.contains(k)
        }
    };
    let has_shipping = [
        "hbl", "mbl", "b/l", "선하증권", "입항", "수입", "로트", "배치", "화물관리번호", "sscc", "보세", "컨테이너", "import", "lot", "batch",
    ]
    .iter()
    .any(|k| has_token(k));
    let has_commerce = [
        "주문", "택배", "운송장", "소비자", "쇼핑몰", "미출고", "출고", "배송", "order", "courier", "parcel", "recall", "리콜", "역추적",
    ]
    .iter()
    .any(|k| has_token(k));
    if !has_shipping || !has_commerce {
        return None;
    }
    if low.contains("미출고") || low.contains("아직 출고되지") || has_token("unshipped") {
        Some(LineageQueryIntent { direction: "unshipped_inventory" })
    } else if low.contains("역추적") || low.contains("어느 선적") || low.contains("which shipment") || has_token("reverse") {
        Some(LineageQueryIntent { direction: "reverse_trace" })
    } else {
        Some(LineageQueryIntent { direction: "forward_recall" })
    }
}

/// Parses nested multi-attribute trade line-item predicates (`origin`, `HS`, `unit_price <= N`) from natural language.
pub fn parse_nested_line_predicates(
    query: &str,
) -> Option<logis_schema::logistics_domain::LineItemPredicate> {
    let low = query.to_lowercase();
    let mut pred = logis_schema::logistics_domain::LineItemPredicate::default();
    let mut any = false;

    for (kws, country) in [
        (&["베트남산", "베트남", "vietnam", "viet nam"][..], "VN"),
        (&["중국산", "중국", "china"][..], "CN"),
        (&["한국산", "한국", "korea"][..], "KR"),
        (&["일본산", "일본", "japan"][..], "JP"),
        (&["미국산", "미국", "usa", "united states"][..], "US"),
        (&["독일산", "독일", "germany"][..], "DE"),
    ] {
        if kws.iter().any(|k| low.contains(k)) {
            pred.origin_country = Some(country.to_string());
            any = true;
            break;
        }
    }

    let hs_pos = low
        .match_indices("hs")
        .find(|&(idx, _)| {
            let before_ok = low[..idx].chars().last().map_or(true, |c| !c.is_ascii_alphanumeric());
            let after_ok = low[idx + 2..]
                .chars()
                .next()
                .map_or(true, |c| !c.is_ascii_alphabetic());
            before_ok && after_ok
        })
        .map(|(idx, _)| idx)
        .or_else(|| low.find("세번"));
    if let Some(pos) = hs_pos {
        let after = &low[pos..];
        let digits: String = after
            .chars()
            .skip_while(|c| !c.is_ascii_digit())
            .take_while(|c| c.is_ascii_digit() || *c == '.' || *c == '-')
            .filter(|c| c.is_ascii_digit())
            .collect();
        if digits.len() >= 4 {
            pred.hs_prefix = Some(digits);
            any = true;
        }
    }

    let price_cue = ["단가", "가격", "달러", "원", "$", "usd", "price", "under", "below", "이하", "미만", "이상", "초과", "over", "above"]
        .iter()
        .any(|k| low.contains(k));
    if price_cue {
        let words: Vec<&str> = query.split_whitespace().collect();
        for w in words {
            let clean: String = w
                .chars()
                .filter(|c| c.is_ascii_digit() || *c == '.')
                .collect();
            if let Ok(val) = clean.parse::<f64>() {
                // Skip HS codes or years/doc IDs
                if val > 0.0 && val < 1_000_000_000.0 && pred.hs_prefix.as_deref() != Some(clean.as_str()) {
                    if low.contains("이상") || low.contains("초과") || low.contains("over") || low.contains("above") {
                        pred.min_unit_price = Some(val);
                    } else {
                        pred.max_unit_price = Some(val);
                    }
                    any = true;
                    break;
                }
            }
        }
    }

    if any { Some(pred) } else { None }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn geo_table_maps_12lang_ports_and_polarity() {
        assert!(geo_matches_port("부산에서 선적된 B/L", "KRPUS"));
        assert!(geo_matches_port("shipped from 펠릭스토우", "GBFXT - Felixstowe"));
        assert_eq!(detect_geo_polarity("부산에서 선적된 상업송장"), GeoPolarity::LoadingOrigin);
        assert_eq!(detect_geo_polarity("로테르담 도착 화물"), GeoPolarity::DischargeDest);
    }

    #[test]
    fn missing_doc_span_reading_and_slang_grounding() {
        let intent = parse_missing_doc_intent("원산지증명서 없는 CIF 선적 건").unwrap();
        assert_eq!(intent.missing_codes, vec!["CO"]);
        assert!(deterministic_lexicon_grounds_value("부산발 화물", "pol", "KRPUS"));
        assert!(compile_forwarding_slang("솔라스 중량 미스매치").contains(&"weight_vgm"));
    }

    #[test]
    fn lineage_and_line_predicates_respect_word_boundaries() {
        assert!(parse_cross_mode_lineage_intent("pilot order tracking").is_none());
        assert!(parse_cross_mode_lineage_intent("border order summary").is_none());
        assert!(parse_cross_mode_lineage_intent("HBL-123 주문 역추적").is_some());

        assert!(parse_nested_line_predicates("cash payment 5000").is_none());
        let p = parse_nested_line_predicates("베트남산 HS 8542 단가 50,000원 이하").unwrap();
        assert_eq!(p.origin_country.as_deref(), Some("VN"));
        assert_eq!(p.hs_prefix.as_deref(), Some("8542"));
        assert_eq!(p.max_unit_price, Some(50000.0));
    }
}
