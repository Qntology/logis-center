//! Stanza 실행기 (stanza-onnx-export format 2 변환본, 12개 언어) — premium-discount-nlp 의 `stanza` 를 감싸는 얇은 층.
//!
//! 실행기 본체(토크나이저 · MWT · 품사 · 원형 · 의존 구문 · 질의 단위, 언어 캐시)는 premium-discount-nlp 에 있고, 예전 이 파일의
//! 구현과 같은 코드입니다: stanza-onnx-export 의 기준 원문 278개(12개 언어, 1,924 낱말)에서 토큰 · 원형 · 품사 · 형태 · 머리 ·
//! 관계와 질의 분석이 바이트 단위로 같습니다 (`tests/it/stanza_runtime.rs` 의 `dump_analyses`, premium-discount-nlp 에 같은 시험).
//! 규약은 stanza-onnx-export 의 `verify_onnx.py` RefRuntime 과 같고, 같은 기준 JSON 으로 대조합니다(`real_models_match_pytorch_reference`).
//!
//! 이 앱에 남은 것:
//! - 모델 폴더: `LOGIS_STANZA_DIR` 이 있으면 그 아래 `<lang>/`, 없으면 세 앱이 함께 쓰는 모델 폴더의 `stanza/<lang>/` (평가 폴더 `LOGIS_APP_DIR` 포함).
//!   premium-discount-nlp 의 기본 규칙(다른 앱 폴더부터 찾음) 대신 이 규칙을 `set_dir_resolver` 로 겁니다.
//! - 질의 언어 판정: logis-bias 의 `query_lang` (bias 사전의 라틴 언어 구역으로 투표 — premium-discount-nlp 판에는 없음).
//! - 내려받기 목록 (`remote_manifest` · `manifest_files`, 키 순서는 `json_order`).
//!
//! ONNX Runtime 은 링크하지 않고 실행할 때 불러옵니다(premium-discount `runtime-load`): `ORT_DYLIB_PATH`, 실행 파일 옆
//! (배포 앱은 `dlls/*` 가 실행 파일 옆), 앱 모델 폴더의 `onnxruntime/`, 그다음 빌드가 준비한 라이브러리 순서로 전체 경로로만 엽니다
//! (Windows 의 `System32\onnxruntime.dll` 옛 판을 집지 않음).

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::{Arc, Mutex, Once};

use anyhow::{anyhow, Context, Result};
use serde_json::Value;

pub use premium_discount_nlp::stanza::{
    argmax, chuliu_edmonds_one_root, dict_expansion, korean_stem, release_all, remote_base, resolve_head_constraint_violations,
    Composite, QueryAnalysis, QueryUnit, SentenceAnalysis, StanzaLang, WordAnalysis, HF_REPO_PREFIX, HF_REPO_SUBDIR, LANGS,
};

// ---------------------------------------------------------------------------------------------
// 언어 코드
// ---------------------------------------------------------------------------------------------

pub use logis_bias::query_lang::{lang_code, LATIN_LANGS, LATIN_DETECTOR, LATIN_VOCAB, vocab_words, collect_vocab, latin_vocab_vote, name_words, is_latin_letter, Script, QUOTE_PAIRS, quoted_ranges, strip_quoted, quoted_token_flags, SIMPLIFIED_ONLY, KANJI_NOT_SIMPLIFIED, drop_cjk_names, detect_query_lang, lang_without_spaces, UI_LANGS};

// ---------------------------------------------------------------------------------------------
// 모델 폴더 · 내려받기
// ---------------------------------------------------------------------------------------------

pub fn models_root() -> PathBuf {
    match std::env::var("LOGIS_STANZA_DIR") {
        Ok(d) if !d.trim().is_empty() => PathBuf::from(d),
        _ => crate::utils::paths::model_dir(&["stanza"], |dir| dir.is_dir()),
    }
}

/// premium-discount-nlp 가 언어 폴더를 이 앱 규칙([`models_root`] 아래 `<lang>`)으로 찾게 합니다. 처음 한 번만 겁니다.
fn use_app_models_root() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        premium_discount_nlp::stanza::set_dir_resolver(|lang| models_root().join(lang));
    });
}

static LAST_STANZA_USED_MS: AtomicI64 = AtomicI64::new(0);

fn touch_stanza_used() {
    LAST_STANZA_USED_MS.store(chrono::Utc::now().timestamp_millis(), Ordering::Relaxed);
}

/// Releases cached Stanza pipelines when idle for at least `idle_ms` (default 30s).
pub fn release_if_idle(idle_ms: i64) -> bool {
    let last = LAST_STANZA_USED_MS.load(Ordering::Relaxed);
    if last <= 0 {
        return false;
    }
    let now = chrono::Utc::now().timestamp_millis();
    if now.saturating_sub(last) >= idle_ms && LAST_STANZA_USED_MS.compare_exchange(last, 0, Ordering::SeqCst, Ordering::Relaxed).is_ok() {
        release_all();
        true
    } else {
        false
    }
}

/// 언어 변환본을 엽니다 (최근 쓴 언어 하나만 메모리에 둠). 폴더가 없으면 Err.
pub fn pipeline(lang: &str) -> Result<Arc<Mutex<StanzaLang>>> {
    use_app_models_root();
    touch_stanza_used();
    premium_discount_nlp::stanza::pipeline(lang)
}

/// 검색 질의를 질의 단위(공백 어절, 일본어 · 중국어는 Stanza 토큰)로 나눠 대표 품사 · 어간 · 관계를 붙입니다.
pub fn analyze_query(query: &str, lang: &str) -> Result<QueryAnalysis> {
    use_app_models_root();
    touch_stanza_used();
    let mut analysis = premium_discount_nlp::stanza::analyze_query(query, lang)?;
    keep_the_names(&mut analysis.units);
    keep_the_period(&mut analysis.units, crate::utils::time_guide::now_local().date_naive());
    Ok(analysis)
}

/// 분석기는 제 언어가 아닌 문자로 적힌 이름을 문장부호로 봅니다. 영어 질문 속의 한국 이름이나 일본 이름이 그렇게 지워져, 그 고객의
/// 기록을 이름 없이 찾았습니다. 글자나 숫자가 든 낱말은 문장부호가 아니라 이름입니다.
fn keep_the_names(units: &mut [QueryUnit]) {
    for unit in units.iter_mut().filter(|u| u.functional && matches!(u.upos.as_str(), "PUNCT" | "SYM") && u.surface.chars().any(char::is_alphanumeric)) {
        (unit.functional, unit.upos) = (false, "PROPN".to_string());
    }
}

/// 분석기의 단위에서도 기간이 읽히게 합니다. 분석기는 일본어 · 중국어의 `6月` 을 두 단위로 나누고, `in June` 의 `in` 을 지워도 되는
/// 기능어로 표시합니다. 둘 다 기간을 잃게 하므로, 숫자와 단위는 붙이고 기간에 쓰이는 기능어는 내용어로 둡니다.
fn keep_the_period(units: &mut Vec<QueryUnit>, today: chrono::NaiveDate) {
    let mut at = 0;
    while at + 1 < units.len() {
        let next = &units[at + 1].surface;
        let han = next.chars().next().is_some_and(|c| ('\u{4E00}'..='\u{9FFF}').contains(&c));
        if han && units[at].surface.chars().all(char::is_numeric) && crate::utils::ai_utils::time_unit_exact(next).is_some() {
            let next = units.remove(at + 1);
            let unit = &mut units[at];
            unit.surface.push_str(&next.surface);
            (unit.stem, unit.functional) = (unit.surface.clone(), false);
            unit.words.extend(next.words);
        }
        at += 1;
    }
    let words: Vec<String> = units.iter().map(|u| u.surface.clone()).collect();
    let functional: Vec<bool> = units.iter().map(|u| u.functional).collect();
    for i in crate::utils::ai_utils::function_words_of_a_period(&words, &functional, today) {
        units[i].functional = false;
    }
}

/// vocab.json 의 `files` (처리기별 파일 목록)을 펼칩니다. vocab.json 자신은 넣지 않습니다.
pub fn manifest_files(vocab: &Value) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    if let Some(o) = vocab.get("files").and_then(|f| f.as_object()) {
        for v in logis_schema::json_order::sorted_values(o) {
            for f in v.as_array().into_iter().flatten().map(|x| x.as_str().unwrap_or("").to_string()) {
                if !f.is_empty() && !out.contains(&f) {
                    out.push(f);
                }
            }
        }
    }
    out
}

/// 폴더에 format 2 vocab.json 과 그 파일 목록이 모두 있는가
pub fn is_installed(dir: &Path) -> bool {
    let v = match read_json(&dir.join("vocab.json")) {
        Ok(v) => v,
        Err(_) => return false,
    };
    v.get("format").and_then(|x| x.as_i64()) == Some(2) && manifest_files(&v).iter().all(|f| dir.join(f).exists())
}

/// 원격 저장소의 vocab.json 을 읽어 받을 파일 목록을 냅니다 (vocab.json 은 맨 끝). 이전 판(format 1)이면 Err.
pub async fn remote_manifest(base_url: &str) -> Result<Vec<String>> {
    let url = format!("{base_url}/vocab.json");
    let res = reqwest::get(&url).await.with_context(|| format!("{url} 요청"))?;
    if !res.status().is_success() {
        return Err(anyhow!("{url}: HTTP {}", res.status()));
    }
    let v: Value = serde_json::from_slice(&res.bytes().await?).map(logis_schema::json_order::sorted).with_context(|| format!("{url} 해석"))?;
    if v.get("format").and_then(|x| x.as_i64()) != Some(2) {
        return Err(anyhow!(
            "{base_url} 의 Stanza 변환본이 이전 판(format 1)입니다. stanza-onnx-export 의 onnx_final/<lang> (format 2)을 올려야 합니다"
        ));
    }
    let mut files = manifest_files(&v);
    files.push("vocab.json".to_string());
    Ok(files)
}

fn read_json(path: &Path) -> Result<Value> {
    let raw = std::fs::read_to_string(path).with_context(|| format!("{} 읽기", path.display()))?;
    serde_json::from_str(&raw).map(logis_schema::json_order::sorted).with_context(|| format!("{} 해석", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_month_is_read_from_the_units_of_the_analyser_too() {
        let today = chrono::NaiveDate::from_ymd_opt(2026, 12, 11).unwrap();
        let read = |units: &[(&str, bool)]| {
            let mut units: Vec<QueryUnit> =
                units.iter().map(|(word, functional)| QueryUnit { surface: word.to_string(), stem: word.to_string(), functional: *functional, ..Default::default() }).collect();
            keep_the_period(&mut units, today);
            units.into_iter().map(|u| format!("{}{}", u.surface, if u.functional { "-" } else { "" })).collect::<Vec<_>>().join(" ")
        };
        assert_eq!(read(&[("envios", false), ("a", true), ("Taylor", false), ("em", true), ("junho", false)]), "envios a- Taylor em junho");
        assert_eq!(read(&[("2026", false), ("年", false), ("6", false), ("月", false), ("に", true), ("配達", false)]), "2026年 6月 に- 配達");
        assert_eq!(read(&[("マグ", false), ("3", false), ("個", false), ("と", true)]), "マグ 3 個 と-");
    }

    #[test]
    fn a_name_in_another_script_is_no_punctuation() {
        let unit = |surface: &str, upos: &str| QueryUnit { surface: surface.into(), upos: upos.into(), functional: true, ..Default::default() };
        let mut units = vec![unit("加藤", "PUNCT"), unit("이예준", "SYM"), unit("?", "PUNCT"), unit("to", "ADP")];
        keep_the_names(&mut units);
        let read: Vec<(&str, bool)> = units.iter().map(|u| (u.upos.as_str(), u.functional)).collect();
        assert_eq!(read, [("PROPN", false), ("PROPN", false), ("PUNCT", true), ("ADP", true)]);
    }

    #[test]
    fn stanza_release_if_idle_respects_timestamp_threshold() {
        touch_stanza_used();
        assert!(!release_if_idle(60_000));
        assert!(release_if_idle(0));
        assert!(!release_if_idle(0));
    }
}
