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
        locode: "AEJEA",
        iata: None,
        country: "AE",
        aliases: &["jebel ali", "dubai", "두바이", "제벨알리", "ドバイ", "杰贝阿里"],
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
}
