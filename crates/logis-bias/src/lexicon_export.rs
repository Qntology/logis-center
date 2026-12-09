//! Exports domain lexicon phrases and Czech positive `ne-` roots from `BIAS_DICT`
//! into a compiled `UnifiedLexiconAutomaton` (`daachorse` double-array AC).

use once_cell::sync::Lazy;
use premium_discount_nms::lexicon::{LexiconEntrySpec, PatternKind, UnifiedLexiconAutomaton};
use premium_discount_nms::morph::is_cjk;
use serde_json::Value;

const LEXICON_SECTIONS: [&str; 9] = [
    "analytic_event_filters",
    "analytic_page_filters",
    "analytic_action_filters",
    "time_filters",
    "season_filters",
    "status_filters",
    "substantial_filters",
    "find_filters",
    "insight",
];

/// Compiled lexicon automaton together with its `(section, key)` table indexed by `domain_id`.
#[derive(Debug)]
pub struct BiasLexiconBundle {
    pub automaton: UnifiedLexiconAutomaton,
    pub domain_keys: Vec<(String, String)>,
}

/// Global lazy lexicon automaton built from [`crate::bias_schema::BIAS_DICT`] (base + overlay).
pub static BIAS_LEXICON_AUTOMATON: Lazy<BiasLexiconBundle> = Lazy::new(|| {
    build_bias_lexicon_automaton(&crate::bias_schema::BIAS_DICT)
        .expect("BIAS_DICT lexicon automaton must compile")
});

fn harvest_cs_positive_roots(val: &Value, automaton: &mut UnifiedLexiconAutomaton) {
    match val {
        Value::Object(map) => {
            for (k, v) in logis_schema::json_order::sorted_iter(map) {
                if matches!(k.as_str(), "semantic" | "bias") {
                    if let Some(raw) = v.as_str() {
                        for phrase in logis_schema::text::split_phrase_list(raw) {
                            automaton.protected_cs_roots.insert_phrase(&phrase);
                        }
                    }
                } else {
                    harvest_cs_positive_roots(v, automaton);
                }
            }
        }
        Value::Array(arr) => {
            for item in arr {
                harvest_cs_positive_roots(item, automaton);
            }
        }
        _ => {}
    }
}

/// Compiles all exact-match entries and Czech positive `ne*` roots from `dict` into a
/// single `UnifiedLexiconAutomaton`.
pub fn build_bias_lexicon_automaton(dict: &Value) -> anyhow::Result<BiasLexiconBundle> {
    let mut domain_keys: Vec<(String, String)> = Vec::new();
    let mut owned_patterns: Vec<(String, u32, PatternKind)> = Vec::new();

    for sec in LEXICON_SECTIONS {
        let Some(sec_obj) = dict.get(sec).and_then(|v| v.as_object()) else {
            continue;
        };
        for (key, node) in logis_schema::json_order::sorted_iter(sec_obj) {
            let dom_id = domain_keys.len() as u32;
            domain_keys.push((sec.to_string(), key.clone()));
            for field in ["exact_match", "pd_exact_match"] {
                let Some(arr) = node.get(field).and_then(|v| v.as_array()) else {
                    continue;
                };
                for item in arr {
                    let Some(raw) = item.as_str() else {
                        continue;
                    };
                    let trimmed = raw.trim();
                    if trimmed.is_empty() {
                        continue;
                    }
                    owned_patterns.push((trimmed.to_string(), dom_id, PatternKind::ExactSurface));
                    if trimmed.chars().count() >= 2 && trimmed.chars().all(is_cjk) {
                        owned_patterns.push((trimmed.to_string(), dom_id, PatternKind::CjkGlued));
                    }
                }
            }
        }
    }

    let specs: Vec<LexiconEntrySpec<'_>> = owned_patterns
        .iter()
        .map(|(pat, dom_id, kind)| LexiconEntrySpec {
            pattern: pat.as_str(),
            domain_id: *dom_id,
            kind: *kind,
            lang_mask: 0,
        })
        .collect();

    let mut automaton = UnifiedLexiconAutomaton::build_from_specs(&specs)?;
    if let Some(cs_node) = dict.get("cs") {
        harvest_cs_positive_roots(cs_node, &mut automaton);
    }

    Ok(BiasLexiconBundle {
        automaton,
        domain_keys,
    })
}

/// Clones [`crate::bias_schema::BIAS_DICT`], applies `overlay_json` via RFC 7386 merge patch,
/// and recompiles the lexicon bundle for override reload validation or runtime refresh.
pub fn build_lexicon_automaton_with_override(overlay_json: &str) -> anyhow::Result<BiasLexiconBundle> {
    let mut dict = crate::bias_schema::BIAS_DICT.clone();
    crate::bias_schema::apply_bias_overlay(&mut dict, overlay_json)?;
    logis_schema::json_order::sort_all(&mut dict);
    build_bias_lexicon_automaton(&dict)
}

#[cfg(test)]
mod tests {
    use super::*;
    use premium_discount_nms::morph::LangId;
    use premium_discount_nms::normalize::normalize;

    #[test]
    fn global_lexicon_bundle_matches_exact_and_glued_cjk() {
        let bundle = &*BIAS_LEXICON_AUTOMATON;
        assert!(!bundle.domain_keys.is_empty());

        let words_en = normalize("checkout page").words;
        let scan_en = bundle.automaton.scan_utterance(&words_en, LangId::En);
        assert!(
            scan_en.best_non_tied.is_some() || !scan_en.hits.is_empty(),
            "expected exact lexicon hit for checkout: {:?}",
            scan_en
        );

        let words_ja = normalize("カートページを見ました").words;
        let scan_ja = bundle.automaton.scan_utterance(&words_ja, LangId::Ja);
        assert!(
            !scan_ja.hits.is_empty(),
            "expected glued/exact hit for カートページ: {:?}",
            scan_ja
        );
    }

    #[test]
    fn overlay_reload_updates_lexicon_and_cs_protected_roots() {
        let overlay = r#"{
            "analytic_page_filters": {
                "custom_gate": {
                    "exact_match": ["customgateword"]
                }
            },
            "cs": {
                "orders": {
                    "status": {
                        "semantic": "nedoručeno, stav",
                        "bias": "nevyřízených"
                    }
                }
            }
        }"#;
        let bundle = build_lexicon_automaton_with_override(overlay).expect("overlay compile");
        let words = normalize("customgateword").words;
        let scan = bundle.automaton.scan_utterance(&words, LangId::En);
        assert!(
            scan.hits.iter().any(|h| {
                bundle
                    .domain_keys
                    .get(h.domain_id as usize)
                    .map_or(false, |(s, k)| s == "analytic_page_filters" && k == "custom_gate")
            }),
            "expected overridden exact_match hit: {:?}",
            scan.hits
        );
        assert!(bundle.automaton.protected_cs_roots.contains("nedoručeno"));
        assert!(bundle.automaton.protected_cs_roots.contains("nevyřízených"));
    }
}
