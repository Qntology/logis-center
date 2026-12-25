/// 라틴 글자를 쓰는, 라벨 사전이 있는 언어
const LATIN: [&str; 8] = ["en", "de", "es", "fr", "pt", "cs", "it", "nl"];

/// PUG 줄에서 글만 모읍니다. 태그 이름(`div`, `section`)도 라틴 글자라 언어 판정에 섞이면 영어나 프랑스어로 기웁니다
pub fn text_of_pug(pug: &str) -> String {
    let mut out = String::new();
    for text in pug.lines().filter_map(|line| line.split_once('|')).map(|(_, text)| text.trim()).filter(|text| text.chars().count() >= 2) {
        out.push_str(text);
        out.push('\n');
        if out.len() > 8000 {
            break;
        }
    }
    if out.trim().is_empty() { pug.to_string() } else { out }
}

/// 라벨만 있는 짧은 화면에서는 글자의 버릇으로 언어를 알기 어렵지만, 라벨은 사전에 그대로 있습니다: "Price", "Stock", "Created".
/// 줄 전체가 사전의 낱말인 줄이 가장 많은 언어. 둘보다 적거나 두 언어가 같으면 말하지 않습니다.
fn language_of_labels(text: &str) -> Option<&'static str> {
    use std::collections::HashSet;
    static WORDS: once_cell::sync::Lazy<Vec<HashSet<String>>> = once_cell::sync::Lazy::new(|| {
        let of = |lang: &str| {
            let kinds = crate::bias_schema::BIAS_DICT.get(lang).and_then(|kinds| kinds.as_object()).into_iter().flat_map(|kinds| kinds.values());
            let fields = kinds.filter_map(|fields| fields.as_object()).flat_map(|fields| fields.values());
            fields.filter_map(|field| field.get("semantic")?.as_str()).flat_map(|words| words.split(',')).map(|word| word.trim().to_lowercase()).filter(|word| word.chars().count() > 2).collect()
        };
        LATIN.iter().map(|lang| of(lang)).collect()
    });
    let lines: HashSet<String> = text.lines().map(|line| line.trim().trim_end_matches(':').to_lowercase()).collect();
    let mut votes: Vec<(usize, &str)> = WORDS.iter().zip(LATIN).map(|(words, lang)| (lines.intersection(words).count(), lang)).collect();
    votes.sort_by(|a, b| b.0.cmp(&a.0));
    (votes[0].0 >= 2 && votes[0].0 > votes[1].0).then_some(votes[0].1)
}

/// Character-count-based multilingual document language detector (Phase 4-1 D3).
/// Replaces 1-char boolean precedence so a stray Hangul char cannot override a Japanese/English doc,
/// distinguishes Kanji-only Japanese & Traditional Chinese (`zh-tw`) vs Simplified (`zh-hans`),
/// and uses `whatlang` for Latin disambiguation, or the labels of the page when it is not sure.
pub fn detect_document_language(text: &str) -> String {
    let mut c_ko = 0usize;
    let mut c_kana = 0usize;
    let mut c_han = 0usize;
    let mut c_ru = 0usize;
    let mut c_ar = 0usize;
    let mut c_th = 0usize;
    let mut c_hi = 0usize;
    let mut c_bn = 0usize;
    let mut c_el = 0usize;
    let mut c_he = 0usize;
    let mut c_vi = 0usize;
    let mut c_latin = 0usize;

    for c in text.chars() {
        let u = c as u32;
        if (0xAC00..=0xD7A3).contains(&u) || (0x1100..=0x11FF).contains(&u) || (0x3130..=0x318F).contains(&u) {
            c_ko += 1;
        } else if (0x3040..=0x309F).contains(&u) || (0x30A0..=0x30FF).contains(&u) || (0xFF66..=0xFF9F).contains(&u) {
            c_kana += 1;
        } else if (0x4E00..=0x9FFF).contains(&u) || (0x3400..=0x4DBF).contains(&u) {
            c_han += 1;
        } else if (0x0400..=0x04FF).contains(&u) {
            c_ru += 1;
        } else if (0x0600..=0x06FF).contains(&u) || (0x0750..=0x077F).contains(&u) {
            c_ar += 1;
        } else if (0x0E00..=0x0E7F).contains(&u) {
            c_th += 1;
        } else if (0x0900..=0x097F).contains(&u) {
            c_hi += 1;
        } else if (0x0980..=0x09FF).contains(&u) {
            c_bn += 1;
        } else if (0x0370..=0x03FF).contains(&u) {
            c_el += 1;
        } else if (0x0590..=0x05FF).contains(&u) {
            c_he += 1;
        } else if (0x1EA0..=0x1EF9).contains(&u) {
            c_vi += 1;
        } else if (0x0041..=0x005A).contains(&u) || (0x0061..=0x007A).contains(&u) || (0x00C0..=0x024F).contains(&u) {
            c_latin += 1;
        }
    }

    // Japanese combines Kana + Han when Kana is present; standalone Han is scored separately.
    // 중국어 쪽에도 가나가 몇 자 섞입니다. 일본어 글은 가나가 넷에 하나를 넘고(잰 28장의 가장 낮은 값 26%), 중국어 쪽은 0.3% 를 넘지 않았습니다
    let japanese = c_kana > 0 && c_kana * 10 >= c_kana + c_han;
    let c_ja = if japanese { c_kana + c_han } else { 0 };
    let c_zh = if japanese { 0 } else { c_han };
    let non_latin_counts = [
        ("ko", c_ko),
        ("ja", c_ja),
        ("zh", c_zh),
        ("th", c_th),
        ("ru", c_ru),
        ("ar", c_ar),
        ("hi", c_hi),
        ("bn", c_bn),
        ("el", c_el),
        ("he", c_he),
        ("vi", c_vi),
    ];
    let (best_nl, best_nl_count) = non_latin_counts
        .into_iter()
        .max_by_key(|&(_, n)| n)
        .unwrap_or(("en", 0));

    // 다른 문자가 조금 섞였다고 그 나라 말은 아닙니다. 체코어 상품 화면에 한국 제조사 이름이 하나 있으면(라틴 글자의 3.5% 까지) 여전히 체코어입니다.
    // 합성 가게 406장과 실제 쪽 112장에서, 라틴 문자 언어의 쪽은 모두 3.5% 아래이고 그 밖의 언어는 한 장만 빼고 5% 위였습니다.
    // 짧은 글(질의)에서는 한두 글자도 말해 주는 것이 많아 다섯에 하나를 봅니다
    let nl_wins = best_nl_count > 0 && (best_nl_count >= 2 && best_nl_count * 20 >= c_latin || best_nl_count * 5 >= c_latin);

    let local_language = if nl_wins {
        if best_nl == "zh" {
            // Disambiguate Kanji-only Japanese (Shinjitai) & Traditional Chinese (zh-tw) vs Simplified (zh-hans).
            let has_jp_kanji = text.chars().any(|c| matches!(c, '円' | '駅' | '売' | '込' | '届' | '済' | '払'));
            let has_hant = text.chars().any(|c| matches!(c, '繁' | '體' | '訂' | '貨' | '編' | '號' | '總' | '發' | '運' | '買' | '賣' | '臺' | '灣' | '國' | '際'));
            if has_jp_kanji {
                "ja".to_string()
            } else if has_hant {
                "zh-tw".to_string()
            } else {
                match whatlang::detect(text).map(|i| i.lang()) {
                    Some(whatlang::Lang::Jpn) => "ja".to_string(),
                    _ => "zh-hans".to_string(),
                }
            }
        } else {
            best_nl.to_string()
        }
    } else if c_latin > 0 {
        let guess = whatlang::detect(text);
        if let Some(lang) = language_of_labels(text).filter(|_| !guess.as_ref().is_some_and(|info| info.is_reliable())) {
            return lang.to_string();
        }
        match guess {
            Some(info) => match info.lang() {
                whatlang::Lang::Fra => "fr",
                whatlang::Lang::Deu => "de",
                whatlang::Lang::Spa => "es",
                whatlang::Lang::Ita => "it",
                whatlang::Lang::Por => "pt",
                whatlang::Lang::Nld => "nl",
                whatlang::Lang::Ces => "cs",
                _ => "en",
            }
            .to_string(),
            None => "en".to_string(),
        }
    } else {
        "en".to_string()
    };

    local_language
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_few_foreign_names_do_not_change_the_language() {
        let page = "Detail produktu\nProdukt\nŠkrabadlo pro kočky\nStav\nV prodeji\nKategorie\nMazlíčci\nCena\nSkladem\nVytvořeno\nZnačka\nVýrobce\n누리온산업\nZemě původu\nPolsko\nBarva\nAntracitová\nČárový kód\nNákupní cena\nUpozornění na nízký stav\nDoprava\nPopis\nVálcový sloupek z vlnité lepenky.";
        assert_eq!(detect_document_language(page), "cs");
        assert_eq!(detect_document_language("상품 상세\n상품명\nErgonomic vertical mouse\n판매가\n브랜드\nKestrel Lane\n상태\n판매중"), "ko");
        assert_eq!(detect_document_language("商品详情\n商品名称\n猫抓板\n状态\n在售\n品牌の店\n价格\n库存\n创建时间\n制造商\n原产国\n颜色\n条形码\n采购价\n低库存提醒\n运费\n说明"), "zh-hans");
        assert_eq!(detect_document_language("주문 20260413-302272의 운송장 번호 알려줘"), "ko");
    }

    #[test]
    fn the_labels_tell_the_language_of_a_page_without_sentences() {
        let list = "Products\nAll\nActive\nProduct ID\nProduct\nStatus\nCategory\nPrice\nList price\nStock\nCreated\nBrand\nBL10037\nAutomatic pet feeder\nPets\n$53.15\n하람\nBL10148\n65W fast charger\nMarlow & Finch\nBL10185\nOrganic granola\nGrocery\nTidewell";
        assert_eq!(detect_document_language(list), "en");
        // 다른 언어의 라벨은 그 언어의 사전이 있어야 안다. 디버그 빌드의 사전에는 한국어와 영어뿐이다(BIAS_SOURCE)
        let german = crate::bias_schema::BIAS_DICT.get("de").map(|_| "de");
        assert_eq!(language_of_labels("Preis\nLagerbestand\nMarke\nHersteller"), german);
        assert_eq!(language_of_labels("show the tracking numbers for order 20260413-302272"), None, "문장은 라벨이 아니다");
        assert_eq!(language_of_labels("Status\nStatus"), None);
    }

    #[test]
    fn only_the_words_of_a_page_speak() {
        assert_eq!(text_of_pug("html\n  body[class=\"admin\"]\n    td | Cena\n    td | -\n    a[href=\"/x\"] | Skladem"), "Cena\nSkladem\n");
        assert_eq!(text_of_pug("plain words"), "plain words");
    }
}
