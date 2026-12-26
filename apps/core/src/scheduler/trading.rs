use std::sync::{Arc, atomic::{AtomicBool, Ordering}};
use tokio::sync::Mutex;
use serde_json::{json, Value};
use crate::store::VectorStore;
use crate::model::LogisModel;
use crate::scheduler::{Task, PugMode, normalize_entity_key, entity_index, entity_id, entity_bcc, index_item_chunks};
use crate::scheduler::indexing::save_item;
use crate::utils::logger::log_task_progress;
use crate::parsing;
use crate::logic::TRADE_DOC_TITLES;

use crate::logic::{
    TRADE_TITLE_LABEL_ANCHOR, TRADE_REFERENCE_LABEL_ANCHOR,
    TRADE_ITEM_ATTRIBUTE_ANCHOR, TRADE_ROW_MARKER_ANCHOR, SITE_CHROME_ANCHOR,
};

#[derive(Debug, Clone)]
struct TitleCandidate {
    label: String,
    value: String,
    line: usize,
    /// It has no neighbour in its row. "Purchase Order" beside "Invoice No." and "Date" is the name of a column and no title.
    alone: bool,
}

/// Of every line inside a table, the row it stands in, by the first cell of that row; nothing for a cell that has its row for itself
fn rows_of_cells(lines: &[&str]) -> Vec<Option<usize>> {
    let mut open: Vec<(usize, usize, Option<usize>)> = Vec::new(); // depth, line, the cell around it
    let mut cells: std::collections::BTreeMap<usize, Vec<usize>> = Default::default(); // by the line around them, which is the row
    let around: Vec<Option<usize>> = lines.iter().enumerate().map(|(at, line)| {
        let (depth, tag, _, _) = crate::utils::ai_utils::pug_line_parts(line);
        open.retain(|(over, ..)| *over < depth);
        let is_a_cell = matches!(tag.as_str(), "td" | "th");
        let cell = if is_a_cell { Some(at) } else { open.last().and_then(|(_, _, cell)| *cell) };
        if let (true, Some((_, row, _))) = (is_a_cell, open.last()) { cells.entry(*row).or_default().push(at) }
        open.push((depth, at, cell));
        cell
    }).collect();
    let first_of: std::collections::HashMap<usize, usize> = cells.into_values().filter(|row| row.len() > 1).flat_map(|row| row.clone().into_iter().map(move |cell| (cell, row[0]))).collect();
    around.into_iter().map(|cell| cell.and_then(|cell| first_of.get(&cell).copied())).collect()
}

/// The names of the columns of a table as one line, at the line of the first of them, and the lines they stand on: "Invoice No. | Date | Purchase Order | Terms".
/// Each for itself, the name of a column was a title of the paper. A row with a value in it ("th: Invoice date, td: 12 June 2026") is no such row.
fn names_of_columns(lines: &[&str]) -> std::collections::HashMap<usize, String> {
    let mut rows: std::collections::BTreeMap<usize, Vec<usize>> = Default::default();
    rows_of_cells(lines).into_iter().enumerate().for_each(|(at, row)| if let Some(first) = row { rows.entry(first).or_default().push(at) });
    let mut out = std::collections::HashMap::new();
    for (first, cells) in rows {
        let parts: Vec<(String, String)> = cells.iter().map(|&at| { let (_, tag, _, text) = crate::utils::ai_utils::pug_line_parts(lines[at]); (tag, text.trim().to_string()) }).collect();
        if parts.iter().any(|(tag, _)| tag == "td") { continue }
        cells.iter().for_each(|&at| { out.insert(at, String::new()); });
        out.insert(first, parts.into_iter().map(|(_, text)| text).filter(|text| !text.is_empty()).collect::<Vec<_>>().join(" "));
    }
    out
}

/// (영어 앵커, 다국어 앵커) 쌍을 구 단위 임베딩 뱅크로 만듭니다.
///
///  ── 왜 통짜 문장이 아니라 구인가 ──
///   기존 구현은 "document type, kind of document, …" 를 한 문자열로 임베딩해
///   벡터 하나를 얻었습니다. 영어 10구 정도면 그 평균이 '문서 종류' 근처에 있지만,
///   12개 언어 120구를 한 문자열로 합치면 평균이 어느 언어와도 멀어지고
///   임베딩 입력 길이 상한에도 걸립니다.
///   구 단위 Max-Pool 은 '한 언어의 구 하나만 맞아도 그 축이 반응' 하므로
///   언어가 늘수록 판정이 좋아집니다. 이 코드베이스의 다른 앵커가 전부 이 방식입니다.
///
///  ── 중복 접기 ──
///   앵커끼리 겹치는 구(껍데기 ↔ UI 액션 등)는 유일 구만 실연산합니다.
/// 🌟 [DOC NUMBER EVIDENCE] 뒷장이 새 문서라는 근거가 되는 번호인가. 서식 코드로 시작해야 합니다.
///   숫자 네 자리만 있어도 식별자 모양으로 통과해 뒷장의 중량 2500.0 · 금액 78500.0 · 계좌번호가 '자기 문서번호' 가 되었고,
///   두 장짜리 문서 28건 중 16건의 둘째 장이 독립 문서로 갈라졌습니다. 표제가 있는 첫 장은 표제 축이 따로 잡습니다.
pub fn carries_doc_code(value: &str) -> bool {
    let head: String = value.trim().chars().take_while(|c| c.is_alphabetic()).collect();
    !head.is_empty() && crate::utils::bias_schema::canonical_trade_doc_code(&head).is_some()
}

/// 접두어 없는 서식의 코사인 폴백에서 문서번호가 될 수 없는 칸을 거릅니다. 수치 · 날짜 · 연락처 칸과 소수는 번호가 아닙니다.
pub fn self_id_value_possible(label: &str, value: &str) -> bool {
    use crate::utils::ai_utils::{detect_field_format, FieldFormat};
    let v = value.trim();
    let decimal = v.contains('.') && v.replace(',', "").parse::<f64>().is_ok();
    // 숫자가 든 주소는 번호의 모양을 하고 있습니다. 번호에는 숫자 없는 낱말이 둘을 넘지 않습니다
    let words = v.split_whitespace().filter(|word| word.chars().any(char::is_alphabetic) && !word.chars().any(char::is_numeric)).count();
    !decimal && words <= 2 && !v.starts_with('+') && !matches!(detect_field_format(label), FieldFormat::Numeric | FieldFormat::Phone | FieldFormat::Date)
}

/// One number and nothing else: "CI-GB-2606-899", "PO 4500012345". An address may begin like one ("PO Box 17000, Dubai"), and a shipping mark
/// too ("PO 4500012345 / HAMBURG"), but they hold words without a digit.
fn is_one_number(value: &str) -> bool {
    let has_digit = |word: &&str| word.chars().any(char::is_numeric);
    let words: Vec<&str> = value.split_whitespace().collect();
    words.len() <= 3 && words.iter().any(has_digit) && words.iter().skip(1).all(|word| has_digit(&word)) && !value.contains([',', '，', '、'])
}

/// The one number that a value is, or that stands in it before a date: "PO-4500012345 vom 12.06.2026"
fn one_number(value: &str) -> Option<&str> {
    let value = value.trim();
    let is_a_date = |rest: &str| {
        let behind_a_word = rest.split_once(char::is_whitespace).filter(|(word, _)| word.chars().all(char::is_alphabetic)).map_or(rest, |(_, date)| date.trim());
        crate::utils::ai_utils::has_date_shape(rest) || crate::utils::ai_utils::has_date_shape(behind_a_word)
    };
    let dated = value.match_indices(char::is_whitespace).find(|(at, _)| is_one_number(&value[..*at]) && is_a_date(value[*at..].trim()));
    dated.map(|(at, _)| &value[..at]).or_else(|| is_one_number(value).then_some(value))
}

async fn trade_anchor_banks(
    model: &LogisModel,
    defs: &[(&str, &str)],
) -> Vec<Vec<Vec<f32>>> {
    let groups: Vec<Vec<String>> = defs
        .iter()
        .map(|(en, ml)| crate::logic::anchor_phrases(en, ml))
        .collect();
    let mut uniq: Vec<String> = Vec::new();
    let mut index: std::collections::HashMap<String, usize> = std::collections::HashMap::new();
    for g in groups.iter() {
        for p in g.iter() {
            if index.contains_key(p) { continue; }
            index.insert(p.clone(), uniq.len());
            uniq.push(p.clone());
        }
    }
    let mut embs: Vec<Vec<f32>> = Vec::with_capacity(uniq.len());
    for part in uniq.chunks(200) {
        let e = model
            .get_embedding_batch(part.to_vec())
            .await
            .unwrap_or_else(|_| vec![vec![0.0; logis_schema::embed_space::EMBED_DIM]; part.len()]);
        embs.extend(e);
    }
    groups
        .iter()
        .map(|g| {
            g.iter()
                .filter_map(|p| index.get(p).and_then(|&i| embs.get(i).cloned()))
                .filter(|e: &Vec<f32>| !e.iter().all(|&v| v == 0.0))
                .collect()
        })
        .collect()
}

fn collect_title_candidates(pug: &str, band_ratio: f32) -> Vec<TitleCandidate> {
    let all: Vec<&str> = pug.lines().collect();
    if all.is_empty() { return Vec::new(); }
    // 거대 문서에서 O(n²) 페어 수집이 폭주하지 않도록 스캔 상한을 둡니다.
    let scan_cap = all.len().min(2000);
    let scan: Vec<&str> = all[..scan_cap].to_vec();
    let band = (((scan_cap as f32) * band_ratio).ceil() as usize)
        .max(1)
        .min(scan_cap);
    let pairs = crate::utils::ai_utils::collect_record_pairs(&scan);
    let mut consumed: std::collections::HashSet<usize> = std::collections::HashSet::new();
    for p in pairs.iter() {
        consumed.insert(p.primary_line);
        consumed.insert(p.label_line);
    }
    let mut out: Vec<TitleCandidate> = Vec::new();
    let mut seen: std::collections::HashSet<String> = std::collections::HashSet::new();
    // ① 라벨-값 페어
    for p in pairs.iter() {
        if p.label_line >= band && p.primary_line >= band { continue; }
        let v = p.value.trim().to_string();
        if v.chars().count() < 2 { continue; }
        if !seen.insert(v.clone()) { continue; }
        out.push(TitleCandidate {
            label: p.label.trim().to_string(),
            value: v,
            line: p.primary_line,
            alone: false,
        });
    }
    // ② 라벨 없는 헤딩 라인. 열의 이름들은 한 줄로 봅니다: 따로 보면 "Purchase Order" 라는 열이 송장을 발주서로 만들었습니다
    let (row_of, columns) = (rows_of_cells(&scan), names_of_columns(&scan));
    // A title may stand in a box beside "B/L No.: ASHL-889123"; a row without any number holds names
    let has_a_value = |first: usize| (first..scan.len()).take_while(|&j| j == first || row_of[j] == Some(first)).any(|j| scan[j].chars().any(|c| c.is_ascii_digit()));
    for i in 0..band {
        if consumed.contains(&i) { continue; }
        if let Some(names) = columns.get(&i) {
            if names.chars().count() > 1 && seen.insert(names.clone()) {
                out.push(TitleCandidate { label: String::new(), value: names.clone(), line: i, alone: false });
            }
            continue;
        }
        let (_, tag, _, value) = crate::utils::ai_utils::pug_line_parts(scan[i]);
        if matches!(
            tag.as_str(),
            "tr" | "table" | "thead" | "tbody" | "tfoot" | "colgroup" | "col" | "form" | "button"
        ) {
            continue;
        }
        let v = value.trim().to_string();
        if v.chars().count() < 2 { continue; }
        if !seen.insert(v.clone()) { continue; }
        out.push(TitleCandidate { label: String::new(), value: v, line: i, alone: row_of[i].is_none_or(has_a_value) });
    }
    out.sort_by_key(|c| c.line);
    if out.len() > 24 { out.truncate(24); }
    out
}
pub(crate) async fn resolve_title_values_weighted(
    model: &LogisModel,
    light_pug: &str,
    band_ratio: f32,
    emit_term: &(dyn Fn(&str) + Send + Sync),
    verbose: bool,
) -> Vec<(String, f32)> {
    let cands = collect_title_candidates(light_pug, band_ratio);
    if verbose {
        emit_term(&format!("  🪪 [TITLE CANDIDATES] 상단 밴드 표제 후보 {}개 수집", cands.len()));
    }
    if cands.is_empty() { return Vec::new(); }
    let humanize = |raw: &str| -> String {
        let h = crate::utils::ai_utils::humanize_url_token(raw);
        if h.trim().is_empty() { raw.trim().to_string() } else { h }
    };
    let anchors = trade_anchor_banks(
        model,
        &[
            (TRADE_TITLE_LABEL_ANCHOR, crate::logic::TRADE_TITLE_LABEL_ANCHOR_ML),         // 0 자기선언
            (TRADE_REFERENCE_LABEL_ANCHOR, crate::logic::TRADE_REFERENCE_LABEL_ANCHOR_ML), // 1 타문서참조
            (TRADE_ITEM_ATTRIBUTE_ANCHOR, crate::logic::TRADE_ITEM_ATTRIBUTE_ANCHOR_ML),   // 2 품목속성
            (TRADE_ROW_MARKER_ANCHOR, crate::logic::TRADE_ROW_MARKER_ANCHOR_ML),           // 3 행구분자
            (SITE_CHROME_ANCHOR, crate::logic::SITE_CHROME_ANCHOR_ML),                     // 4 사이트 껍데기
            (crate::logic::UI_ACTION_ANCHOR, crate::logic::UI_ACTION_ANCHOR_ML),           // 5 UI 액션
        ],
    )
    .await;
    if verbose {
        emit_term(&format!(
            "  📖 [TITLE ANCHOR BANK / ML] 자기선언 {}구 · 타문서참조 {}구 · 품목속성 {}구 · 행구분자 {}구 · 껍데기 {}구 · UI액션 {}구 — 앵커를 통짜 문장 한 벡터로 두면 12개 언어를 합치는 순간 그 평균이 어느 언어와도 어중간해집니다. 구 단위 Max-Pool 은 한 언어의 구 하나만 맞아도 그 축이 반응하므로 언어가 늘수록 판정이 좋아집니다.",
            anchors[0].len(), anchors[1].len(), anchors[2].len(),
            anchors[3].len(), anchors[4].len(), anchors[5].len()
        ));
    }
    // ── 라벨 축 ──
    let mut label_texts: Vec<String> = Vec::new();
    for c in cands.iter() {
        if c.label.trim().is_empty() { continue; }
        let t = humanize(&c.label);
        if !label_texts.iter().any(|e| e == &t) { label_texts.push(t); }
    }
    let label_embs = if label_texts.is_empty() {
        Vec::new()
    } else {
        model.get_embedding_batch(label_texts.clone()).await
            .unwrap_or_else(|_| vec![vec![0.0; logis_schema::embed_space::EMBED_DIM]; label_texts.len()])
    };
    let mut label_is_title: std::collections::HashMap<String, bool> =
        std::collections::HashMap::new();
    for (li, lt) in label_texts.iter().enumerate() {
        let ts = crate::utils::ai_utils::max_pool_sim(&label_embs[li], &anchors[0]);
        let rs = crate::utils::ai_utils::max_pool_sim(&label_embs[li], &anchors[1]);
        let is = crate::utils::ai_utils::max_pool_sim(&label_embs[li], &anchors[2]);
        let ch = crate::utils::ai_utils::max_pool_sim(&label_embs[li], &anchors[4]);
        let ac = crate::utils::ai_utils::max_pool_sim(&label_embs[li], &anchors[5]);
        // 🌟 [ALL-AXIS RIVAL] 2지선다가 아니라 '나머지 전 축의 최댓값' 과 겨룹니다.
        let rival = rs.max(is).max(ch).max(ac);
        let keep = ts > rival;
        label_is_title.insert(lt.clone(), keep);
        if verbose {
            let why = if keep {
                "표제 후보 유지"
            } else if ch >= ts && ch >= rs && ch >= is && ch >= ac {
                "사이트 껍데기 → 제외"
            } else if ac >= ts && ac >= rs && ac >= is {
                "UI 액션 → 제외"
            } else if is >= ts {
                "품목 속성 → 제외"
            } else {
                "참조 라벨 → 제외"
            };
            emit_term(&format!(
                "     🏷️ [TITLE LABEL GATE] '{}' | 자기선언 {:.4} vs 타문서참조 {:.4} vs 품목속성 {:.4} vs 껍데기 {:.4} vs 액션 {:.4} → {}",
                lt, ts, rs, is, ch, ac, why
            ));
        }
    }
    // ── 값 축 ──
    let mut headless: Vec<String> = Vec::new();
    // 🌟 [T-1] (값, 가중치) 로 승격합니다.
    //    라벨 축을 통과한 후보는 바닥 판정을 거치지 않으므로 항상 1.0 입니다.
    let mut kept: Vec<(String, f32)> = Vec::new();
    for c in cands.iter() {
        if c.label.trim().is_empty() {
            if !headless.iter().any(|e| e == &c.value) { headless.push(c.value.clone()); }
            continue;
        }
        if label_is_title.get(&humanize(&c.label)).copied().unwrap_or(false) {
            if !kept.iter().any(|(e, _)| e == &c.value) { kept.push((c.value.clone(), 1.0)); }
        }
    }
    if !headless.is_empty() {
        let he = model.get_embedding_batch(headless.clone()).await
            .unwrap_or_else(|_| vec![vec![0.0; logis_schema::embed_space::EMBED_DIM]; headless.len()]);
        let mut ts_all: Vec<f32> = Vec::with_capacity(headless.len());
        for i in 0..headless.len() {
            if he[i].iter().all(|&x| x == 0.0) {
                ts_all.push(f32::MIN);
            } else {
                ts_all.push(crate::utils::ai_utils::max_pool_sim(&he[i], &anchors[0]));
            }
        }
        let floor = {
            let v: Vec<f32> = ts_all.iter().cloned().filter(|s| *s > f32::MIN).collect();
            if v.len() < 4 {
                0.0f32
            } else {
                v.iter().sum::<f32>() / (v.len() as f32)
            }
        };
        if verbose {
            emit_term(&format!(
                "     📏 [TITLE FLOOR] 라벨 없는 후보 {}개의 자기선언 분포에서 유도한 바닥 = 평균 = {:.4} (리콜 우선: 상대 5축 비교가 주 판정, 바닥은 하한선)",
                ts_all.iter().filter(|s| **s > f32::MIN).count(), floor
            ));
        }
        // 🌟 [SDS 계측] 표제 바닥과 자기선언 점수 분포를 관측으로 남깁니다.
        //
        //  ── 표적 사고 ──
        //   SA 문서에서 'document_type: Shipping Advice' 가 이 바닥(0.5457)에
        //   미달해 탈락했고, 그 결과 제목 축 정보가 0 으로 수렴했습니다.
        //   문제는 '점수가 낮다' 가 아니라 '탈락시켜 0 으로 만든다' 는 구조입니다.
        //   Phase 1 의 역분산 융합은 이 바닥을 '탈락 임계값' 에서
        //   '저가중 전환점' 으로 바꾸는데, 그러려면 바닥과 점수 분포가
        //   이 서식에서 통상 어느 대역인지가 먼저 관측되어야 합니다.
        //
        //  ── 감쇠 곡선도 함께 남기는 이유 ──
        //   후보가 [6.28, 2.42, 2.03, 2.02] 처럼 승자독식이면 제목 축을 신뢰해야 하고,
        //   [0.49, 0.52, 0.47] 처럼 평탄하면 감쇠시켜야 합니다.
        //   그 판정에 필요한 형상 통계가 record_decay 한 번에 압축됩니다.
        {
            crate::utils::score_dynamics::record_baseline("title_axis.floor", floor);
            let live: Vec<f32> = ts_all.iter().cloned().filter(|s| *s > f32::MIN).collect();
            if live.len() >= 2 {
                crate::utils::score_dynamics::record_decay("title_axis.self_declared", &live);
            }
        }
        // 🌟 [T-1] 바닥 미달 후보의 가중치를 유도할 분포 범위를 미리 구합니다.
        //    min-max 정규화이므로 이 문서의 분포에서만 유도되며 새 상수가 없습니다.
        let (ts_min, ts_max) = {
            let v: Vec<f32> = ts_all.iter().cloned().filter(|s| *s > f32::MIN).collect();
            if v.is_empty() {
                (0.0f32, 0.0f32)
            } else {
                let mn = v.iter().cloned().fold(f32::MAX, f32::min);
                let mx = v.iter().cloned().fold(f32::MIN, f32::max);
                (mn, mx)
            }
        };
        let mut weak_admitted = 0usize;
        for (i, v) in headless.iter().enumerate() {
            if ts_all[i] == f32::MIN { continue; }
            let ts = ts_all[i];
            let rw = crate::utils::ai_utils::max_pool_sim(&he[i], &anchors[3]);
            let is = crate::utils::ai_utils::max_pool_sim(&he[i], &anchors[2]);
            let ch = crate::utils::ai_utils::max_pool_sim(&he[i], &anchors[4]);
            let ac = crate::utils::ai_utils::max_pool_sim(&he[i], &anchors[5]);
            let rival = rw.max(is).max(ch).max(ac);

            // 🌟 [T-1 / 배타 판정은 유지] 경쟁 5축이 이기면 이것은 표제가 아닙니다.
            //    이 탈락은 정당하므로 완화하지 않습니다.
            if ts <= rival {
                if verbose {
                    let why = if ts <= ch {
                        "사이트 껍데기"
                    } else if ts <= ac {
                        "UI 액션"
                    } else if ts <= is {
                        "품목 속성"
                    } else {
                        "행 구분자"
                    };
                    emit_term(&format!(
                        "     🧹 [HEADLESS DROP] '{}' | 자기선언 {:.4} vs 행구분자 {:.4} vs 품목속성 {:.4} vs 껍데기 {:.4} vs 액션 {:.4} | 바닥 {:.4} → {} (표제 아님)",
                        v, ts, rw, is, ch, ac, floor, why
                    ));
                }
                continue;
            }

            // 🌟 [T-1 / 바닥은 저가중 전환점] 바닥 이상이면 가중치 1.0 으로
            //    기존 동작과 산술적으로 동일합니다. 미만이면 백분위로 감쇠해 생존합니다.
            let w = if ts >= floor {
                1.0f32
            } else {
                let span = (ts_max - ts_min).max(1e-6);
                ((ts - ts_min) / span).clamp(0.0, 1.0)
            };
            if w < 1.0 {
                weak_admitted += 1;
                if verbose {
                    emit_term(&format!(
                        "     🪶 [HEADLESS WEAK-KEEP] '{}' | 자기선언 {:.4} < 바닥 {:.4} 이지만 경쟁 5축({:.4})을 이겼습니다. 탈락 대신 가중치 {:.3} 로 생존시킵니다. (탈락시키면 이 축의 정보가 0 으로 수렴합니다)",
                        v, ts, floor, rival, w
                    ));
                }
            }
            if !kept.iter().any(|(e, _)| e == v) { kept.push((v.clone(), w)); }
        }
        if verbose && weak_admitted > 0 {
            emit_term(&format!(
                "     🪶 [WEAK ADMIT] 바닥 미달이지만 배타 판정을 통과한 후보 {}개를 저가중으로 편입했습니다.",
                weak_admitted
            ));
        }
    }
    if verbose {
        let shown: Vec<String> = kept
            .iter()
            .take(8)
            .map(|(v, w)| format!("{}(w{:.2})", v, w))
            .collect();
        emit_term(&format!(
            "  🪪 [TITLE AXIS] 표제 후보 값 {}개: {:?}",
            kept.len(), shown
        ));
    }
    kept
}

// =====================================================================
// 🌟 [BACK-COMPAT] 기존 시그니처를 그대로 유지하는 래퍼입니다.
// ---------------------------------------------------------------------
//  ── 왜 남기는가 ──
//   호출부가 Vec<String> 을 전제로 작성되어 있고, 가중치를 소비하지 않는
//   경로(페이지 연속성 판정 등)까지 시그니처를 바꾸면 회귀 범위가 넓어집니다.
//   이 래퍼는 가중치 1.0(바닥 이상)만 통과시키므로
//   기존 호출부는 T-1 이전과 바이트 단위로 동일한 결과를 받습니다.
//
//  ⚠️ 새 코드에서 표제 축 점수를 산출할 때는 반드시
//     resolve_title_values_weighted 를 쓰십시오.
//     이 래퍼를 쓰면 SA 형 사고가 그대로 재현됩니다.
// =====================================================================
pub(crate) async fn resolve_title_values(
    model: &LogisModel,
    light_pug: &str,
    band_ratio: f32,
    emit_term: &(dyn Fn(&str) + Send + Sync),
    verbose: bool,
) -> Vec<String> {
    resolve_title_values_weighted(model, light_pug, band_ratio, emit_term, verbose)
        .await
        .into_iter()
        .filter(|(_, w)| *w >= 1.0)
        .map(|(v, _)| v)
        .collect()
}

struct PageIdentityVerdict {
    title_top: f32,
    self_id_top: f32,
    is_standalone: bool,
}
const TRADE_SELF_ID_LABEL_ANCHOR: &str = "document number of this document, \
     number printed under the title of this form, own reference number of this form, \
     invoice number, order number, certificate number, declaration number, \
     bill of lading number, waybill number, policy number, claim number, \
     statement number, receipt number, licence number, booking number";

#[derive(Debug, Clone)]
pub struct TradeRerouteVerdict {
    pub code: String,
    pub title: String,
    /// 🌟 Gumbel 보정 후 점수입니다. (경쟁 키 개수 편향 제거됨)
    pub score: f32,
    pub rival: String,
    pub rival_score: f32,
    /// 🌟 이 코드를 지목한 실제 표제 값. 리라우트 감사 로그의 근거입니다.
    pub evidence_value: String,
    /// 🌟 그 값의 '서식 전문' 원시 코사인 (센터링 이전, 레벨 보존)
    pub title_cos: f32,
    /// 🌟 그 값의 '사이트 껍데기' 원시 코사인
    pub chrome_cos: f32,
    /// 🌟 trade_structural_evidence 가 찾은 국제 표준 포맷 증거
    pub markers: Vec<String>,
}
pub async fn probe_trade_document(
    model: &LogisModel,
    light_pug: &str,
    doc_lang: &str,
    emit_term: &(dyn Fn(&str) + Send + Sync),
) -> Option<TradeRerouteVerdict> {
    let (has_marker, markers) = trade_structural_evidence(light_pug);
    let code_marker = markers.iter().any(|m| m.starts_with("doccode:"));
    let strong_structure = code_marker || markers.len() >= 2;
    if has_marker {
        emit_term(&format!(
            "  🔩 [TRADE STRUCTURE] 국제 표준 포맷 증거 {}건 {:?} | 강한 증거: {}",
            markers.len(), markers, if strong_structure { "예(코드 접두어 또는 2종 이상)" } else { "아니오(1종)" }
        ));
    } else {
        emit_term("  ⚪ [TRADE STRUCTURE] 국제 표준 포맷 증거가 없습니다. (Incoterms / HS / 컨테이너 / AWB / B-L / 서식코드 문서번호)");
    }
    // 🌟 [T-1] 가중치를 보존한 채 표제 후보를 받습니다.
    //
    //  ── 왜 이 경로가 표적인가 ──
    //   SA-2026-0828 에서 'document_type: Shipping Advice' 가 바닥 미달로
    //   탈락한 결과, 남은 3개 후보만으로 채점되어
    //   마진 +0.0308 (잡음대 0.5334) 의 코인플립이 발생했습니다.
    //   여기서 약가중군을 합류시키면 그 후보가 서식 전문 'shipping advice' 와
    //   거의 완전 일치하므로 SA 코드의 점수가 정상 수준으로 회복됩니다.
    //
    //  ── 임베딩 비용 증가 없음 ──
    //   values 전체를 한 번에 배치 임베딩한 뒤 슬라이스로 나눕니다.
    //   bank_neutral_key_scores 를 두 번 호출하지만 그것은 순수 산술입니다.
    let weighted = resolve_title_values_weighted(model, light_pug, 0.30, emit_term, true).await;
    if weighted.is_empty() {
        if strong_structure {
            let inferred_code = markers
                .iter()
                .find_map(|m| m.strip_prefix("doccode:").map(|s| s.to_string()))
                .unwrap_or_else(|| {
                    if markers.iter().any(|m| m == "bl_label" || m.starts_with("container:")) {
                        "BL".to_string()
                    } else if markers.iter().any(|m| m.starts_with("awb:")) {
                        "AWB".to_string()
                    } else if markers.iter().any(|m| m.starts_with("carg_mt_no:") || m.starts_with("customs_decl:")) {
                        "ID".to_string()
                    } else {
                        "PL".to_string()
                    }
                });
            let title = crate::logic::trade_title_pairs()
                .iter()
                .find(|(c, _)| *c == inferred_code)
                .map(|(_, t)| t.to_string())
                .unwrap_or_else(|| inferred_code.clone());
            emit_term(&format!(
                "  🧲 [STRUCTURE OVERRIDE] 표제 축이 비었으나 강한 무역 구조 증거({:?})로 '{}' ({}) 로 리라우트합니다.",
                markers, inferred_code, title
            ));
            return Some(TradeRerouteVerdict {
                code: inferred_code,
                title,
                score: 0.72,
                rival: "commerce".to_string(),
                rival_score: 0.0,
                evidence_value: markers.join(","),
                title_cos: 0.0,
                chrome_cos: 0.0,
                markers,
            });
        }
        emit_term("  ⚪ [MODE PROBE] 자기 종류를 선언하는 표제가 없습니다. 커머스 판정을 유지합니다.");
        return None;
    }
    let values: Vec<String> = weighted.iter().map(|(v, _)| v.clone()).collect();
    let title_weights: Vec<f32> = weighted.iter().map(|(_, w)| *w).collect();
    let weak_weight_max = title_weights
        .iter()
        .cloned()
        .filter(|w| *w < 1.0)
        .fold(0.0f32, f32::max);
    if weak_weight_max > 0.0 {
        emit_term(&format!(
            "  🪶 [TITLE WEAK AXIS] 저가중 표제 후보가 존재합니다. 최대 가중치 {:.3} 로 본 채점에 합류시킵니다. (탈락시키면 표제 축이 0 으로 수렴해 구조 증거 하나에만 의존하게 됩니다)",
            weak_weight_max
        ));
    }
    let val_embs = model.get_embedding_batch(values.clone()).await
        .unwrap_or_else(|_| vec![vec![0.0; logis_schema::embed_space::EMBED_DIM]; values.len()]);
    // ── ① 무역 서식 전문 + 커머스 페이지 타입을 한 판에 올립니다 ──
    let mut bias_defs: Vec<(String, String, String)> = Vec::new();
    for (code, title) in crate::logic::trade_title_pairs().iter() {
        bias_defs.push(("trade".to_string(), code.to_string(), title.to_string()));
    }
    emit_term(&format!(
        "  📖 [MODE PROBE BANK / ML] 무역 서식 전문 {}구(12개 언어)를 커머스 페이지 타입과 한 판에 올립니다. 이 뱅크는 편견 축이 '사이트 껍데기' 이므로 전문 간 자기 편견 문제가 없고, 언어가 늘수록 비영어 서식의 리라우트 회수가 올라갑니다.",
        bias_defs.len()
    ));
    const COMMERCE_TYPES: [&str; 6] = ["order", "goods", "tracking", "review", "coupon", "event"];
    let commerce_langs: Vec<String> = crate::utils::ai_utils::bank_lang_order(doc_lang);
    emit_term(&format!(
        "  📖 [MODE PROBE BANK / COMMERCE ML] 커머스 페이지 타입 {}종을 {}개 언어 {:?} 로 세웁니다. 무역 전문은 12개 언어인데 커머스가 2개 언어뿐이면 비영어·비문서언어 화면에서 커머스 축만 얇아져 진영 판정이 무역으로 기웁니다.",
        COMMERCE_TYPES.len(), commerce_langs.len(), commerce_langs
    ));
    for c in COMMERCE_TYPES.iter() {
        for lg in commerce_langs.iter() {
            let anchor = crate::parsing::get_page_type_classification_bias(c, lg);
            for p in crate::utils::ai_utils::split_bias_phrases_full(&anchor) {
                if bias_defs.iter().any(|(_, k, e)| k == *c && e == &p) { continue; }
                bias_defs.push(("commerce".to_string(), c.to_string(), p));
            }
        }
    }
    // ── ② [CHROME PREJUDICE] 전 키 공통 편견 축 ──
    let chrome_phrases: Vec<String> = {
        let mut v = crate::logic::anchor_phrases(SITE_CHROME_ANCHOR, crate::logic::SITE_CHROME_ANCHOR_ML);
        for p in crate::logic::anchor_phrases(
            crate::logic::UI_ACTION_ANCHOR,
            crate::logic::UI_ACTION_ANCHOR_ML,
        ) {
            if !v.iter().any(|e| e.eq_ignore_ascii_case(&p)) { v.push(p); }
        }
        v
    };
    let mut key_order: Vec<(String, String)> = Vec::new();
    for (c, k, _) in bias_defs.iter() {
        if !key_order.iter().any(|(_, kk)| kk == k) {
            key_order.push((c.clone(), k.clone()));
        }
    }
    let mut prej_defs: Vec<(String, String, String)> = Vec::new();
    for (c, k) in key_order.iter() {
        for p in chrome_phrases.iter() {
            prej_defs.push((c.clone(), k.clone(), p.clone()));
        }
    }
    let mut uniq: Vec<String> = Vec::new();
    let mut uniq_index: std::collections::HashMap<String, usize> = std::collections::HashMap::new();
    for (_, _, p) in bias_defs.iter().chain(prej_defs.iter()) {
        if uniq_index.contains_key(p) { continue; }
        uniq_index.insert(p.clone(), uniq.len());
        uniq.push(p.clone());
    }
    let mut uniq_embs: Vec<Vec<f32>> = Vec::with_capacity(uniq.len());
    for part in uniq.chunks(200) {
        let e = model.get_embedding_batch(part.to_vec()).await
            .unwrap_or_else(|_| vec![vec![0.0; logis_schema::embed_space::EMBED_DIM]; part.len()]);
        uniq_embs.extend(e);
    }
    let zero_anchor = vec![0.0f32; logis_schema::embed_space::EMBED_DIM];
    let emb_of = |p: &str| -> Vec<f32> {
        match uniq_index.get(p) {
            Some(&i) => uniq_embs[i].clone(),
            None => zero_anchor.clone(),
        }
    };
    {
        let trade_embs: Vec<Vec<f32>> = bias_defs.iter()
            .filter(|(c, _, _)| c == "trade")
            .map(|(_, _, p)| emb_of(p))
            .collect();
        let mut rebuilt: Vec<(String, String, String)> = Vec::new();
        let mut dropped_total = 0usize;
        for c in COMMERCE_TYPES.iter() {
            let own_phrases: Vec<String> = bias_defs.iter()
                .filter(|(cat, k, _)| cat == "commerce" && k == *c)
                .map(|(_, _, p)| p.clone())
                .collect();
            if own_phrases.is_empty() { continue; }
            let own_embs: Vec<Vec<f32>> = own_phrases.iter().map(|p| emb_of(p)).collect();
            let mut kept: Vec<String> = Vec::new();
            let mut dropped: Vec<String> = Vec::new();
            for (pi, p) in own_phrases.iter().enumerate() {
                if own_embs[pi].iter().all(|&v| v == 0.0) { continue; }
                let mut own = 0.0f32;
                for pj in 0..own_phrases.len() {
                    if pj == pi { continue; }
                    if own_embs[pj].iter().all(|&v| v == 0.0) { continue; }
                    let s = crate::utils::ai_utils::cosine_similarity(&own_embs[pi], &own_embs[pj]);
                    if s > own { own = s; }
                }
                let mut rival = 0.0f32;
                for te in trade_embs.iter() {
                    if te.iter().all(|&v| v == 0.0) { continue; }
                    let s = crate::utils::ai_utils::cosine_similarity(&own_embs[pi], te);
                    if s > rival { rival = s; }
                }
                if rival >= own {
                    dropped.push(format!("{}(own {:.3} <= trade {:.3})", p, own, rival));
                } else {
                    kept.push(p.clone());
                }
            }
            if kept.is_empty() {
                emit_term(&format!(
                    "     ⚠️ [CROSS-MODE MASK] '{}' 뱅크의 모든 구가 실격되어 마스크를 적용하지 않습니다.",
                    c
                ));
                for p in own_phrases { rebuilt.push(("commerce".to_string(), c.to_string(), p)); }
                continue;
            }
            if !dropped.is_empty() {
                dropped_total += dropped.len();
                emit_term(&format!(
                    "     🧹 [CROSS-MODE MASK] 커머스 '{}' 에서 무역 전문을 더 잘 설명하는 구 {}개 제거 (잔존 {}개): {:?}",
                    c, dropped.len(), kept.len(), dropped.iter().take(6).collect::<Vec<_>>()
                ));
            }
            for p in kept { rebuilt.push(("commerce".to_string(), c.to_string(), p)); }
        }
        if dropped_total > 0 {
            let mut merged: Vec<(String, String, String)> = bias_defs.iter()
                .filter(|(c, _, _)| c == "trade").cloned().collect();
            merged.extend(rebuilt);
            bias_defs = merged;
            emit_term(&format!(
                "     🧹 [CROSS-MODE MASK] 총 {}개 공유 개념구를 커머스 뱅크에서 제거했습니다. (mode 간 유사도 충돌 차단)",
                dropped_total
            ));
        }
    }
    let bank: Vec<(String, String, Vec<f32>)> = bias_defs.iter()
        .map(|(c, k, p)| (c.clone(), k.clone(), emb_of(p))).collect();
    let prej_bank: Vec<(String, String, Vec<f32>)> = prej_defs.iter()
        .map(|(c, k, p)| (c.clone(), k.clone(), emb_of(p))).collect();
    let chrome_embs: Vec<Vec<f32>> = chrome_phrases.iter().map(|p| emb_of(p)).collect();
    let (keys, net, raw) = crate::utils::ai_utils::bank_neutral_key_matrix(
        &val_embs, &bank, &prej_bank,
    );
    if keys.is_empty() { return None; }
    let is_commerce = |k: &str| COMMERCE_TYPES.iter().any(|c| *c == k);
    let q = val_embs.len();
    // ── ③ [UNIT NORMALIZE] net 을 이 문서 안에서 다시 z 로 통일합니다 ★ ──
    //
    //  ── 무엇이 문제였나 (실측) ──
    //   bank_neutral_key_matrix 의 ⑤단계에는 SINGLE QUERY GUARD 가 있습니다.
    //       let single = n < 2;
    //       if single { net = raw_b - prej }     ← 코사인 차이 (z 아님)
    //       else      { net = z_b - z_p }        ← z
    //   질의가 1개면 net 은 z 가 아닌데, 여기에 z 공간의 √(2 ln N) 을 빼면
    //   반드시 큰 음수가 나옵니다.
    //     🚢 DGD  raw +0.0940 → 보정 -2.7433
    //     🛒 order raw +0.1482 → 보정 -1.7448
    //   두 값 모두 음수인 것은 판정이 아니라 '단위가 깨졌다' 는 신호입니다.
    //   게다가 무역 draw(56) > 커머스 draw(6) 이므로 무역만 더 깎여
    //   보정이 정확히 반대 방향으로 작동했습니다.
    //
    //   질의가 3개여도 안전하지 않습니다. 행 센터링 자유도가 2뿐이라
    //   max 가 구조적으로 작아지는데(관측 +1.6954) √(2 ln 168)=3.2012 은
    //   i.i.d. 표준정규 가정값이라 여전히 과대합니다.
    //
    //  ── 해결 ──
    //   보정을 빼기 '전에' net 값 전체의 표준편차로 나눠 단위를 z 로 통일합니다.
    //   (열 센터링 때문에 평균은 이미 0 근처이므로 척도만 맞추면 됩니다)
    //   이러면 single 분기든 아니든, 질의가 1개든 15개든 같은 척도가 됩니다.
    let net_sd = {
        let mut sum = 0.0f64;
        let mut sq = 0.0f64;
        let mut cnt = 0usize;
        for ki in 0..keys.len() {
            for qi in 0..q {
                let v = net[ki][qi];
                if v == f32::MIN { continue; }
                sum += v as f64;
                sq += (v as f64) * (v as f64);
                cnt += 1;
            }
        }
        if cnt < 2 {
            1.0f32
        } else {
            let mu = sum / cnt as f64;
            let var = (sq / cnt as f64 - mu * mu).max(0.0);
            (var.sqrt() as f32).max(1e-6)
        }
    };
    let mut trade_keys = 0usize;
    let mut commerce_keys = 0usize;
    for k in keys.iter() {
        if is_commerce(k) { commerce_keys += 1; } else { trade_keys += 1; }
    }
    let trade_draws = trade_keys.saturating_mul(q);
    let commerce_draws = commerce_keys.saturating_mul(q);
    let trade_base = crate::utils::ai_utils::gumbel_expected_z(trade_draws);
    let commerce_base = crate::utils::ai_utils::gumbel_expected_z(commerce_draws);
    let mut best_trade: (String, f32, usize) = (String::new(), f32::MIN, 0);
    let mut best_commerce: (String, f32, usize) = (String::new(), f32::MIN, 0);
    for (ki, k) in keys.iter().enumerate() {
        for qi in 0..q {
            let v = net[ki][qi];
            if v == f32::MIN { continue; }
            if is_commerce(k) {
                if v > best_commerce.1 { best_commerce = (k.clone(), v, qi); }
            } else if v > best_trade.1 {
                best_trade = (k.clone(), v, qi);
            }
        }
    }
    let trade_score = if best_trade.1 == f32::MIN { f32::MIN } else { best_trade.1 / net_sd - trade_base };
    let commerce_score = if best_commerce.1 == f32::MIN { f32::MIN } else { best_commerce.1 / net_sd - commerce_base };
    emit_term(&format!(
        "     📐 [MODE PROBE / EVT] 질의 {}개 | net 표준편차 {:.4} (단위 통일 척도) | 무역 키 {}개(draw {} → 기대 최댓값 {:.4}) | 커머스 키 {}개(draw {} → {:.4})",
        q, net_sd, trade_keys, trade_draws, trade_base, commerce_keys, commerce_draws, commerce_base
    ));
    emit_term(&format!(
        "     📐 [MODE PROBE] 🚢 {} | net {:+.4} → z {:+.4} → 보정 {:+.4}  |  🛒 {} | net {:+.4} → z {:+.4} → 보정 {:+.4}",
        if best_trade.0.is_empty() { "-" } else { best_trade.0.as_str() },
        if best_trade.1 == f32::MIN { 0.0 } else { best_trade.1 },
        if best_trade.1 == f32::MIN { 0.0 } else { best_trade.1 / net_sd },
        if trade_score == f32::MIN { 0.0 } else { trade_score },
        if best_commerce.0.is_empty() { "-" } else { best_commerce.0.as_str() },
        if best_commerce.1 == f32::MIN { 0.0 } else { best_commerce.1 },
        if best_commerce.1 == f32::MIN { 0.0 } else { best_commerce.1 / net_sd },
        if commerce_score == f32::MIN { 0.0 } else { commerce_score }
    ));
    if trade_score == f32::MIN {
        emit_term("  🛒 [MODE KEEP] 무역 코드가 하나도 점수를 얻지 못했습니다. 커머스 판정을 유지합니다.");
        return None;
    }
    // 🌟 [DOC CODE MATCH] 서식코드 증거 하나는 그 코드가 표제 축이 고른 서식일 때만 강한 증거입니다.
    //    표제는 보험증권을 가리키는데 본문에 CO-12345 가 있다는 것은 무역 문서의 증거가 아닙니다.
    let strong_structure = markers.len() >= 2
        || markers.iter().any(|m| m.strip_prefix("doccode:") == Some(best_trade.0.as_str()));
    // ── ④ 게이트 1 : 진영 승패 ──
    //
    //  🌟 [STRUCTURE OVERRIDE] 강한 구조 증거가 있으면 진영 승부를 건너뜁니다.
    //     그 경우 코사인의 역할은 '무역인가' 가 아니라 '무역 중 어느 코드인가' 로 축소됩니다.
    //     커머스 웹페이지가 Incoterms 나 서식코드 문서번호를 갖는 일은 사실상 없습니다.
    if commerce_score >= trade_score {
        if strong_structure {
            emit_term(&format!(
                "  🔩 [STRUCTURE OVERRIDE] 코사인은 커머스 '{}'({:+.4}) 가 무역 '{}'({:+.4}) 이상이지만, 국제 표준 포맷 강한 증거 {:?} 가 있어 무역으로 확정합니다. (커머스 화면에는 이 포맷이 인쇄되지 않습니다)",
                best_commerce.0, commerce_score, best_trade.0, trade_score, markers
            ));
        } else {
            emit_term(&format!(
                "  🛒 [MODE KEEP] 보정 후 커머스 '{}'({:+.4}) 가 무역 '{}'({:+.4}) 이상이고 강한 구조 증거도 없습니다. 무역 리라우트를 하지 않습니다.",
                best_commerce.0, commerce_score, best_trade.0, trade_score
            ));
            return None;
        }
    }
    if trade_score <= 0.0 && !strong_structure {
        emit_term(&format!(
            "  ⚪ [MODE PROBE] 무역 코드 '{}' 의 보정 점수 {:+.4} 는 '무작위로 {}개를 뽑았을 때의 기대 최댓값' 이하이고 강한 구조 증거도 없습니다. 리라우트하지 않습니다.",
            best_trade.0, trade_score, trade_draws
        ));
        return None;
    }
    // ── ⑤ 게이트 2 : [TITLE CONFIRM] 원시 코사인으로 레벨을 되살려 확인 ──
    let win_ki = keys.iter().position(|k| k == &best_trade.0).unwrap_or(0);
    let title_cos = {
        let v = raw[win_ki][best_trade.2];
        if v == f32::MIN { 0.0 } else { v }
    };
    let chrome_cos = {
        let mut m = 0.0f32;
        for e in chrome_embs.iter() {
            if e.iter().all(|&x| x == 0.0) { continue; }
            let s = crate::utils::ai_utils::cosine_similarity(&val_embs[best_trade.2], e);
            if s > m { m = s; }
        }
        m
    };
    let evidence_value = values.get(best_trade.2).cloned().unwrap_or_default();
    if title_cos <= chrome_cos && !strong_structure {
        emit_term(&format!(
            "  🛒 [TITLE NOT CONFIRMED] 무역 1위 '{}' 를 지목한 표제 값 \"{}\" 은 서식 전문({:.4})보다 사이트 껍데기({:.4})에 더 가깝고 강한 구조 증거도 없습니다. 리라우트하지 않습니다.",
            best_trade.0, evidence_value, title_cos, chrome_cos
        ));
        return None;
    }
    // ── ⑥ 게이트 3 : 마진이 극값 잡음대 안이면 구조 증거를 요구 ──
    let margin = trade_score - commerce_score;
    let evt_sd = |n: usize| -> f32 { crate::utils::ai_utils::gumbel_max_sd(n) };
    let noise_band = evt_sd(trade_draws).max(evt_sd(commerce_draws));
    crate::utils::score_dynamics::record_baseline("mode_probe.noise_band", noise_band);
    crate::utils::score_dynamics::record_baseline("mode_probe.margin", margin);
    crate::utils::score_dynamics::record_baseline("mode_probe.net_sd", net_sd);
    crate::utils::score_dynamics::record_baseline("mode_probe.title_cos", title_cos);
    crate::utils::score_dynamics::record_baseline("mode_probe.chrome_cos", chrome_cos);
    {
        let mut trade_row: Vec<f32> = Vec::new();
        for (ki, k) in keys.iter().enumerate() {
            if is_commerce(k) { continue; }
            let mut best = f32::MIN;
            for qi in 0..q {
                let v = net[ki][qi];
                if v == f32::MIN { continue; }
                if v > best { best = v; }
            }
            if best > f32::MIN { trade_row.push(best); }
        }
        if let Some(snr) = crate::utils::ai_utils::axis_snr(&trade_row) {
            emit_term(&format!(
                "  📐 [MODE PROBE / AXIS SNR] 무역 코드 축 SNR {:.4} | 저가중 표제 합류 {} | 마진 {:+.4} (잡음대 {:.4})",
                snr,
                if weak_weight_max > 0.0 { "예" } else { "아니오" },
                margin, noise_band
            ));
            crate::utils::score_dynamics::record_baseline("mode_probe.axis_snr", snr);
            crate::utils::score_dynamics::record_decay("mode_probe.trade_codes", &trade_row);
        }
    }

    if margin < noise_band && !has_marker {
        emit_term(&format!(
            "  🛒 [THIN MARGIN] 진영 마진 {:+.4} 가 극값 잡음대 {:.4} 미만이고 국제 표준 포맷 증거도 없습니다. 리라우트하지 않습니다.",
            margin, noise_band
        ));
        return None;
    }
    let title = TRADE_DOC_TITLES.iter()
        .find(|(c, _)| *c == best_trade.0.as_str())
        .map(|(_, t)| t.to_string())
        .unwrap_or_default();
    emit_term(&format!(
        "  ✅ [MODE PROBE CONFIRMED] '{}' | 보정 {:+.4} | 마진 {:+.4} (잡음대 {:.4}) | 근거 표제 \"{}\" (전문 {:.4} vs 껍데기 {:.4}) | 구조 증거 {:?}",
        best_trade.0, trade_score, margin, noise_band, evidence_value, title_cos, chrome_cos, markers
    ));
    // 🌟 [SDS 계측] 확정된 코드로 1차 스코프를 정밀화합니다.
    //    이 시점 이후의 모든 관측은 'trading|CI|' 처럼 서식별로 격리됩니다.
    crate::utils::score_dynamics::refine_primary(&best_trade.0);
    Some(TradeRerouteVerdict {
        code: best_trade.0,
        title,
        score: trade_score,
        rival: best_commerce.0,
        rival_score: if commerce_score == f32::MIN { 0.0 } else { commerce_score },
        evidence_value,
        title_cos,
        chrome_cos,
        markers,
    })
}

pub fn trade_structural_evidence(pug: &str) -> (bool, Vec<String>) {
    fn window_around(s: &str, start: usize, end: usize, pad_chars: usize) -> String {
        let before: String = s[..start]
            .chars()
            .rev()
            .take(pad_chars)
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect();
        let after: String = s[end..].chars().take(pad_chars).collect();
        format!("{}{}{}", before, &s[start..end], after)
    }

    // 전각 숫자·전각 영문(ＣＩ－４３７２６, ９３７６３)을 ASCII 대문자로 정규화한 뒤 날짜를 먼저 마스킹합니다.
    let upper = crate::utils::ai_utils::normalize_digits_ascii(pug).to_uppercase();
    let date_re = regex::Regex::new(
        r"\b(?:(?:19|20)\d{2}[./-](?:0?[1-9]|1[0-2])[./-](?:0?[1-9]|[12]\d|3[01])|(?:0?[1-9]|[12]\d|3[01])[./-](?:0?[1-9]|1[0-2])[./-](?:19|20)\d{2})\b",
    )
    .ok();
    let masked = if let Some(re) = date_re {
        re.replace_all(&upper, " ").into_owned()
    } else {
        upper
    };

    let mut found: Vec<String> = Vec::new();

    // 1) ISO 6346 컨테이너 (검증 숫자 통과 필수 — 'ITEM 1029384' 오탐 차단)
    if let Ok(re) = regex::Regex::new(r"\b([A-Z]{4})[\s\-]?(\d{6})[\s\-]?(\d)\b") {
        for cap in re.captures_iter(&masked) {
            let full = cap.get(0).map(|m| m.as_str()).unwrap_or("");
            let canon = format!("{}{}{}", &cap[1], &cap[2], &cap[3]);
            if logis_schema::trade_code::repair_code_strict(
                &canon,
                logis_schema::trade_code::TradeCodeScheme::Iso6346Container,
            )
            .accepted_value()
            .is_some()
            {
                found.push(format!("container:{}", full.trim()));
                break;
            }
        }
    }

    // 2) IATA MAWB (은행/환불 계좌 네거티브 ±16자 + Mod-7 체크디지트 — '신한 110-12345678' 오탐 차단)
    if let Ok(re) = regex::Regex::new(r"\b(\d{3})[\s\-](\d{8})\b") {
        const BANK_NEG: &[&str] = &[
            "신한", "국민", "우리", "하나", "농협", "기업", "카카오", "토스", "계좌", "환불", "입금", "BANK",
            "ACCOUNT", "IBAN", "REFUND",
        ];
        for m in re.find_iter(&masked) {
            let win = window_around(&masked, m.start(), m.end(), 16);
            if BANK_NEG.iter().any(|w| win.contains(w)) {
                continue;
            }
            if logis_schema::trade_code::repair_code_strict(
                m.as_str(),
                logis_schema::trade_code::TradeCodeScheme::IataMawb,
            )
            .accepted_value()
            .is_some()
            {
                found.push(format!("awb:{}", m.as_str().trim()));
                break;
            }
        }
    }

    // 3) HS Code 6 / 8 / 10자리 (WCO 유효 류·호 + 날짜/전화/계좌/타임스탬프 네거티브 필터)
    // WCO HS 2022 Chapter 01..=97 최대 호(heading) 번호 (77류는 유보이므로 0)
    const WCO_HS_MAX_HEADING: [u8; 98] = [
        0,
        6, 10, 9, 10, 11, 4, 14, 14, 10, 8,    // 01..10
        9, 14, 2, 4, 22, 5, 4, 6, 5, 9,        // 11..20
        6, 9, 9, 4, 30, 21, 16, 52, 42, 6,     // 21..30
        5, 15, 7, 7, 7, 6, 7, 27, 26, 17,      // 31..40
        15, 6, 4, 21, 4, 2, 7, 23, 11, 7,      // 41..50
        13, 12, 11, 8, 16, 9, 5, 11, 11, 6,    // 51..60
        17, 17, 10, 6, 7, 3, 4, 15, 14, 20,    // 61..70
        18, 29, 26, 19, 8, 16, 0, 11, 7, 7,    // 71..80
        13, 15, 11, 87, 52, 9, 16, 10, 10, 33, // 81..90
        14, 9, 7, 6, 8, 20, 6,                 // 91..97
    ];
    let is_valid_wco_hs_4 = |four: &str| -> bool {
        if four.len() != 4 || !four.bytes().all(|b| b.is_ascii_digit()) {
            return false;
        }
        let chap: usize = four[..2].parse().unwrap_or(0);
        let head: u8 = four[2..4].parse().unwrap_or(0);
        (1..=97).contains(&chap) && head >= 1 && head <= WCO_HS_MAX_HEADING[chap]
    };

    let mut hs_pushed = false;
    if let Ok(re) = regex::Regex::new(r"\b(\d{4})[.\-](\d{2})(?:[.\-]?(\d{2,4}))?\b") {
        for cap in re.captures_iter(&masked) {
            let m = cap.get(0).unwrap();
            let sep = m.as_str();
            if !is_valid_wco_hs_4(&cap[1]) {
                continue;
            }
            let g2: u32 = cap[2].parse().unwrap_or(99);
            let g3: Option<u32> = cap.get(3).and_then(|x| x.as_str().parse().ok());
            if sep.contains('-') && (1..=12).contains(&g2) && g3.map_or(false, |d| (1..=31).contains(&d)) {
                continue;
            }
            // 국제전화/지역전화 접두어(+82-2-, -2-, 02-) 직후의 4자리-4자리 패턴 차단
            let prefix_slice = &masked[m.start().saturating_sub(10)..m.start()];
            if prefix_slice.contains('+') || prefix_slice.ends_with('-') {
                let before_dash = prefix_slice.trim_end_matches('-');
                if before_dash.chars().rev().take_while(|c| c.is_ascii_digit()).count() >= 1
                    && (prefix_slice.contains('+') || prefix_slice.matches('-').count() >= 1)
                {
                    continue;
                }
            }
            let win = window_around(&masked, m.start(), m.end(), 24);
            if ["TEL", "FAX", "PHONE", "CONTACT", "MOBILE", "CELL", "CALL", "전화", "연락", "휴대"]
                .iter()
                .any(|w| win.contains(w))
            {
                continue;
            }
            found.push(format!("hs:{}", m.as_str()));
            hs_pushed = true;
            break;
        }
    }
    if !hs_pushed {
        if let Ok(re) = regex::Regex::new(r"\b(\d{8}|\d{10})\b") {
            const NOT_HS: &[&str] = &[
                "BANK", "ACCOUNT", "계좌", "환불", "TEL", "FAX", "PHONE", "CONTACT",
                "전화", "연락", "주문", "송장", "TRACKING", "상품코드", "재고", "GOODS", "PRODUCT",
            ];
            const HS_CONTEXT: &[&str] = &[
                "HS", "HSK", "TARIFF", "HTS", "CN CODE", "세번", "품목번호", "관세", "税番", "税号",
            ];
            for m in re.find_iter(&masked) {
                let s = m.as_str();
                if s.starts_with("010") || s.starts_with("050") || s.starts_with("19") || s.starts_with("20") {
                    continue;
                }
                if !is_valid_wco_hs_4(&s[..4]) {
                    continue;
                }
                let win = window_around(&masked, m.start(), m.end(), 24);
                if NOT_HS.iter().any(|w| win.contains(w)) {
                    continue;
                }
                if HS_CONTEXT.iter().any(|w| win.contains(w)) {
                    found.push(format!("hs:{}", s));
                    break;
                }
            }
        }
    }

    // 4) 관세청 화물관리번호 (cargMtNo) & 수출입신고번호
    if let Ok(re) = regex::Regex::new(r"\b([A-Z0-9]{15,19})\b") {
        for m in re.find_iter(&masked) {
            if logis_schema::trade_code::parse_kr_carg_mt_no(m.as_str()).is_some() {
                found.push(format!("carg_mt_no:{}", m.as_str()));
                break;
            }
        }
    }
    if let Ok(re) = regex::Regex::new(r"\b(\d{5}[-\s]?\d{2}[-\s]?\d{6,8}[A-Z]?)\b") {
        for m in re.find_iter(&masked) {
            if logis_schema::trade_code::validate_kr_customs_decl_no(m.as_str()).accepted_value().is_some() {
                found.push(format!("customs_decl:{}", m.as_str().trim()));
                break;
            }
        }
    }

    // 5) Incoterms 2020 (±24자 소비자 오디오 기기 네거티브 — 'DAP 플레이어' 오탐 차단)
    const INCOTERMS: [&str; 11] = [
        "EXW", "FCA", "FAS", "FOB", "CFR", "CIF", "CPT", "CIP", "DAP", "DPU", "DDP",
    ];
    const AUDIO_NEG: &[&str] = &[
        "플레이어", "PLAYER", "AUDIO", "MP3", "HI-RES", "HIRES", "FLAC", "DAC", "AMP", "오디오",
        "이어폰", "헤드폰", "HEADPHONE", "EARPHONE", "WALKMAN", "워크맨", "스피커", "SPEAKER",
    ];
    if let Ok(re) = regex::Regex::new(r"\b(EXW|FCA|FAS|FOB|CFR|CIF|CPT|CIP|DAP|DPU|DDP)\b") {
        for m in re.find_iter(&masked) {
            let tok = m.as_str();
            if !INCOTERMS.contains(&tok) {
                continue;
            }
            let win = window_around(&masked, m.start(), m.end(), 24);
            if AUDIO_NEG.iter().any(|w| win.contains(w)) {
                continue;
            }
            found.push(format!("incoterms:{}", tok));
            break;
        }
    }

    // 6) B/L 표제
    {
        let bl_hit = masked.contains("B/L")
            || crate::utils::ai_utils::all_trade_doc_titles()
                .iter()
                .any(|(code, title)| {
                    code.eq_ignore_ascii_case("BL") && masked.contains(&title.to_uppercase())
                });
        if bl_hit {
            found.push("bl_label".to_string());
        }
    }

    // 7) 서식코드 접두 문서번호 ('-' 및 '/' 구분자 지원, ±12자 SKU/모델명 네거티브 필터)
    if let Ok(re) = regex::Regex::new(r"\b([A-Z]{2,8})[-/]([A-Z0-9]+(?:[-/][A-Z0-9]+)*)\b") {
        const SKU_NEG: &[&str] = &["상품코드", "모델명", "품번", "SKU", "MODEL", "옵션"];
        let mut seen: Vec<String> = Vec::new();
        for cap in re.captures_iter(&masked) {
            let m = cap.get(0).unwrap();
            let raw_prefix = match cap.get(1) { Some(p) => p.as_str(), None => continue };
            let prefix = if raw_prefix == "INV" { "CI".to_string() } else { raw_prefix.to_string() };
            let number = cap.get(2).map(|x| x.as_str()).unwrap_or("");
            let body = number.chars().filter(|c| c.is_ascii_alphanumeric()).count();
            if body < 5 || !number.chars().any(|c| c.is_ascii_digit()) { continue; }
            let win = window_around(&masked, m.start(), m.end(), 12);
            if SKU_NEG.iter().any(|w| win.contains(w)) { continue; }
            if seen.iter().any(|e| e == &prefix) { continue; }
            let known = TRADE_DOC_TITLES.iter().any(|(c, _)| *c == prefix.as_str());
            if !known { continue; }
            seen.push(prefix.clone());
            found.push(format!("doccode:{}", prefix));
            if seen.len() >= 4 { break; }
        }
    }
    (!found.is_empty(), found)
}
fn is_row_index_section(section: &str) -> bool {
    let s: Vec<char> = section.trim().chars().collect();
    if s.is_empty() { return false; }
    let mut i = 0usize;
    while i < s.len() {
        if !s[i].is_ascii_digit() { i += 1; continue; }
        let start = i;
        while i < s.len() && s[i].is_ascii_digit() { i += 1; }
        let left_ok  = start == 0 || !s[start - 1].is_alphanumeric();
        let right_ok = i == s.len() || !s[i].is_alphanumeric();
        if left_ok && right_ok { return true; }
    }
    false
}
#[derive(Clone, Copy, PartialEq, Eq)]
enum PartyRole {
    Main(usize),
    Other,
    Undecided,
}

struct PartySectionEvidence {
    main_roles: Vec<(&'static str, &'static str, Option<&'static str>)>,
    sections: Vec<String>,
    verdicts: Vec<PartyRole>,
    kinds: Vec<Option<&'static str>>,
    /// Of every pair, whether its label is, letter for letter, a name for "name of a party"
    named: Vec<bool>,
    /// Of every pair, the main party its own label names: "Consignee: Elm GmbH" on one line
    calls: Vec<Option<usize>>,
    /// Of every section, whether its heading says that a company stands under it. A "Name" is printed under "Vessel", "Product" and "Signature" too
    of_a_company: Vec<bool>,
}

impl PartySectionEvidence {
    /// The field of a line called "name" or "address" under the heading of a main party. By meaning alone "상호" in the consignee's block lay
    /// as near to the marks on the boxes, was left open, and a small model wrote two companies as one.
    fn field_under(&self, section: &str, called: impl Fn(&str) -> bool) -> Option<&'static str> {
        let k = self.sections.iter().position(|known| known == section.trim())?;
        let PartyRole::Main(party) = self.verdicts[k] else { return None };
        let (_, name, address) = self.main_roles[party];
        if called("party_name") { Some(name) } else { address.filter(|_| called("party_address")) }
    }

    /// May a line under this heading fill the field? The sender's fields take nothing from the block of the consignee or of the carrier,
    /// and the name in the sender's block is the sender's, not one of the other parties.
    fn may_hold(&self, section: &str, field: &str) -> bool {
        let Some(k) = self.sections.iter().position(|known| known == section.trim()) else { return true };
        let owner = self.main_roles.iter().position(|(role, ..)| field.starts_with(&format!("{role}_")));
        match (owner, self.verdicts[k]) {
            (_, PartyRole::Undecided) | (None, PartyRole::Other) => true,
            (None, PartyRole::Main(_)) => !matches!(field, "party_name" | "party_address"),
            (Some(_), PartyRole::Other) => false,
            (Some(owner), PartyRole::Main(party)) => owner == party,
        }
    }
}

/// 제목이 조각마다 한 주요 당사자의 이름과 글자까지 같으면("荷送人・輸出者") 견줄 것 없이 그 당사자입니다. 이름은 소문자 낱말을 빈칸으로 이은 꼴입니다
fn party_named(heading: &str, parties: &[std::collections::HashSet<String>], roles: &std::collections::HashSet<String>) -> Option<usize> {
    let word = |part: &str| part.split(|c: char| !c.is_alphanumeric()).filter(|w| !w.is_empty()).map(str::to_lowercase).collect::<Vec<_>>().join(" ");
    let parts: Vec<String> = heading.split(['・', '·', '/', '／', '|', '&', '、', ',']).map(word).filter(|part| !part.is_empty()).collect();
    let mut named = (0..parties.len()).filter(|&p| !parts.is_empty() && parts.iter().all(|part| parties[p].contains(part) && !roles.contains(part)));
    let party = named.next()?;
    named.next().is_none().then_some(party)
}

fn party_section_evidence(
    detail_pairs: &[crate::utils::ai_utils::DetailPair],
    unique_section: &[String],
    leaf_embs: &[Vec<f32>],
    section_embs: &[Vec<f32>],
    pair_phrases: &[String],
    unique_labels: &[String],
    t_field_names: &[String],
    t_label_texts: &[Vec<String>],
    t_label_embs: &[Vec<Vec<f32>>],
    t_label_weights: &[Vec<f32>],
    t_prej_raw: &[Vec<Vec<f32>>],
    role_embs: &Vec<Vec<f32>>,
    main_embs: &Vec<Vec<f32>>,
    emit_term: &(dyn Fn(&str) + Send + Sync),
) -> Option<PartySectionEvidence> {
    use crate::utils::ai_utils::{max_pool_sim, value_matches_format, weighted_max_pool_sim, FieldFormat};

    if role_embs.is_empty() || main_embs.is_empty() {
        return None;
    }
    let fidx = |name: &str| t_field_names.iter().position(|n| n == name);
    let composite = |e: &[f32], f: usize| -> f32 {
        let (bank, weights) = match (t_label_embs.get(f), t_label_weights.get(f)) {
            (Some(b), Some(w)) => (b, w),
            _ => return 0.0,
        };
        if e.iter().all(|&v| v == 0.0) {
            return 0.0;
        }
        let own = weighted_max_pool_sim(e, bank, weights);
        let prej = match t_prej_raw.get(f) {
            Some(p) if !p.is_empty() => max_pool_sim(e, p),
            _ => 0.0,
        };
        own - prej
    };
    let words = |s: &str| -> Vec<String> {
        s.split(|c: char| !c.is_alphanumeric())
            .filter(|w| !w.is_empty())
            .map(|w| w.to_lowercase())
            .collect()
    };
    let ngrams = |s: &str| -> std::collections::HashSet<String> {
        let w = words(s);
        let mut out: std::collections::HashSet<String> = std::collections::HashSet::new();
        for i in 0..w.len() {
            for j in (i + 1)..=w.len() {
                out.insert(w[i..j].join(" "));
            }
        }
        out
    };
    let lex_bank = |f: usize| -> std::collections::HashSet<String> {
        t_label_texts
            .get(f)
            .map(|ps| {
                ps.iter()
                    .map(|p| words(p).join(" "))
                    .filter(|k| !k.is_empty())
                    .collect()
            })
            .unwrap_or_default()
    };

    let main_roles: Vec<(&'static str, &'static str, Option<&'static str>, usize)> = [
        ("sender", "sender_name", Some("sender_address")),
        ("recipient", "recipient_name", Some("recipient_address")),
        ("notify", "notify_party_name", None),
    ]
    .iter()
    .filter_map(|&(r, n, a)| fidx(n).map(|i| (r, n, a, i)))
    .collect();
    let kind_fields: Vec<(&'static str, usize)> = [
        "party_name",
        "party_address",
        "party_contact",
        "signatory_name",
        "sender_tax_number",
        "recipient_tax_number",
    ]
    .iter()
    .filter_map(|&k| fidx(k).map(|i| (k, i)))
    .collect();
    if main_roles.is_empty() || !kind_fields.iter().any(|(k, _)| *k == "party_name") {
        return None;
    }
    let main_lex: Vec<std::collections::HashSet<String>> =
        main_roles.iter().map(|&(_, _, _, f)| lex_bank(f)).collect();
    let role_lex: std::collections::HashSet<String> =
        fidx("party_role").map(|f| lex_bank(f)).unwrap_or_default();

    let of_a_party = fidx("party_name").and_then(|f| t_label_texts.get(f)).map(|names| name_keys(names)).unwrap_or_default();
    let named: Vec<bool> = detail_pairs.iter().map(|p| is_own_name(&p.label, &of_a_party)).collect();
    let of_an_address = fidx("party_address").and_then(|f| t_label_texts.get(f)).map(|names| name_keys(names)).unwrap_or_default();
    let of_a_contact = fidx("party_contact").and_then(|f| t_label_texts.get(f)).map(|names| name_keys(names)).unwrap_or_default();
    let of_taxes = name_keys(&TAX_NUMBER.map(String::from));
    let calls: Vec<Option<usize>> = detail_pairs.iter().map(|p| party_named(&p.label, &main_lex, &role_lex)).collect();
    let mut kinds: Vec<Option<&'static str>> = vec![None; detail_pairs.len()];
    for (pi, p) in detail_pairs.iter().enumerate() {
        let s = p.section.trim();
        if s.is_empty() || is_row_index_section(s) {
            continue;
        }
        let v = p.value.trim();
        if v.is_empty() {
            continue;
        }
        let h = match pair_phrases
            .get(pi)
            .and_then(|ph| unique_labels.iter().position(|u| u == ph))
        {
            Some(h) => h,
            None => continue,
        };
        let e = match leaf_embs.get(h) {
            Some(e) => e,
            None => continue,
        };
        let mut best: Option<(&'static str, f32)> = None;
        for &(k, f) in kind_fields.iter() {
            let c = composite(e, f);
            if best.map_or(true, |(_, bc)| c > bc) {
                best = Some((k, c));
            }
        }
        let contact_shaped = (value_matches_format(FieldFormat::Phone, v)
            && !value_matches_format(FieldFormat::Text, v))
            || (v.contains('@') && !v.chars().any(|c| c.is_whitespace()));
        // By meaning alone "Dirección" and "Telefon" stayed open, and the model gave the seller the port for an address
        let kind = match best {
            _ if is_own_name(&p.label, &of_taxes) => Some("tax_number"),
            _ if named[pi] && !contact_shaped => Some("party_name"),
            _ if is_own_name(&p.label, &of_an_address) && !contact_shaped => Some("party_address"),
            _ if is_own_name(&p.label, &of_a_contact) && contact_shaped => Some("party_contact"),
            Some((k, _)) if contact_shaped => {
                if k == "party_contact" { Some(k) } else { None }
            }
            Some((k, c)) if c > 0.0 => Some(k),
            _ => None,
        };
        let fits = match kind {
            Some("party_name") => value_matches_format(FieldFormat::Text, v),
            Some("party_address") => {
                let a = if p.value_all.trim().is_empty() { v } else { p.value_all.trim() };
                value_matches_format(FieldFormat::Address, a)
            }
            Some("party_contact") => true,
            Some("tax_number") => v.chars().filter(char::is_ascii_digit).count() >= 5,
            _ => false,
        };
        if fits {
            kinds[pi] = kind;
        }
    }

    let mut sections: Vec<String> = Vec::new();
    let mut sec_emb: Vec<usize> = Vec::new();
    for p in detail_pairs.iter() {
        let s = p.section.trim();
        if s.is_empty() || is_row_index_section(s) || sections.iter().any(|x| x == s) {
            continue;
        }
        if let Some(h) = unique_section.iter().position(|u| u == s) {
            sections.push(s.to_string());
            sec_emb.push(h);
        }
    }

    let zero: Vec<f32> = vec![0.0; logis_schema::embed_space::EMBED_DIM];
    let mut verdicts: Vec<PartyRole> = Vec::with_capacity(sections.len());
    for (k, s) in sections.iter().enumerate() {
        let e = section_embs.get(sec_emb[k]).unwrap_or(&zero);
        if e.iter().all(|&v| v == 0.0) {
            verdicts.push(PartyRole::Undecided);
            continue;
        }
        let role_sim = max_pool_sim(e, role_embs);
        let main_sim = max_pool_sim(e, main_embs);
        let comps: Vec<f32> = main_roles.iter().map(|&(_, _, _, f)| composite(e, f)).collect();
        let row: Vec<f32> = (0..t_field_names.len()).map(|f| composite(e, f)).collect();
        let spread = {
            let n = row.len().max(1) as f32;
            let mu = row.iter().sum::<f32>() / n;
            (row.iter().map(|x| (x - mu) * (x - mu)).sum::<f32>() / n).max(0.0).sqrt()
        };
        let grams = ngrams(s);
        let main_hits: Vec<usize> = (0..main_lex.len())
            .filter(|&m| main_lex[m].iter().any(|p| grams.contains(p)))
            .collect();
        let role_hit = role_lex.iter().any(|p| grams.contains(p));
        let max_main = comps.iter().copied().fold(f32::MIN, f32::max);
        let positives: Vec<usize> = (0..comps.len()).filter(|&m| comps[m] > 0.0).collect();
        let verdict = if let Some(party) = party_named(s, &main_lex, &role_lex) {
            PartyRole::Main(party)
        } else if role_sim > main_sim {
            let lexical = role_hit && main_hits.is_empty();
            if lexical || (max_main <= 0.0 && -max_main >= spread) {
                PartyRole::Other
            } else {
                PartyRole::Undecided
            }
        } else if positives.len() == 1 {
            let x = positives[0];
            let lexical = !role_hit && main_hits.len() == 1 && main_hits[0] == x;
            let rival = (0..comps.len())
                .filter(|&m| m != x)
                .map(|m| comps[m])
                .fold(f32::MIN, f32::max);
            let separated = rival != f32::MIN && comps[x] - rival >= spread;
            if lexical || separated {
                PartyRole::Main(x)
            } else {
                PartyRole::Undecided
            }
        } else {
            PartyRole::Undecided
        };
        verdicts.push(verdict);
        let carries_name = detail_pairs
            .iter()
            .enumerate()
            .any(|(pi, p)| p.section.trim() == s.as_str() && kinds[pi] == Some("party_name"));
        if verdict == PartyRole::Undecided && !carries_name {
            continue;
        }
        crate::utils::score_dynamics::record_baseline("trading.party_section_role_gap", role_sim - main_sim);
        let mut hit_names: Vec<&str> = main_hits.iter().map(|&m| main_roles[m].1).collect();
        if role_hit {
            hit_names.push("party_role");
        }
        emit_term(&format!(
            "  🧭 [PARTY SECTION ROLE] 섹션 '{}' | 역할 당사자 축 {:.4} vs 주요 당사자 축 {:.4} | 이름 축(라벨 - 편견) [{}] | 분산 {:.4} | 라벨 구 일치: {} → {}",
            s,
            role_sim,
            main_sim,
            main_roles
                .iter()
                .zip(comps.iter())
                .map(|(r, c)| format!("{} {:+.4}", r.1, c))
                .collect::<Vec<_>>()
                .join(", "),
            spread,
            if hit_names.is_empty() { "없음".to_string() } else { hit_names.join(", ") },
            match verdict {
                PartyRole::Main(m) => format!("주요 당사자 '{}'", main_roles[m].1),
                PartyRole::Other => "역할 당사자 (other_parties)".to_string(),
                PartyRole::Undecided => "판정 보류 (축이 서로 다른 답을 내거나 근거가 분산 안쪽)".to_string(),
            }
        ));
    }

    let roles = fidx("party_role").and_then(|f| t_label_texts.get(f)).map(|names| name_keys(names)).unwrap_or_default();
    let of_a_company = sections.iter().enumerate().map(|(k, section)| {
        let said = section_embs.get(sec_emb[k]).filter(|e| e.iter().any(|&v| v != 0.0));
        let near = |f: usize| said.map_or(0.0, |e| weighted_max_pool_sim(e, &t_label_embs[f], &t_label_weights[f]));
        let nearest = (0..t_field_names.len()).max_by(|&a, &b| near(a).total_cmp(&near(b))).filter(|_| said.is_some()).map(|f| t_field_names[f].as_str()).unwrap_or("");
        // Only a role heads a company. "For and on behalf of Oak Ltd." above "Name: John Smith" lies nearest to the name of a company, and Smith became one
        let company = is_own_name(section, &roles) || nearest == "party_role";
        let has_a_name = || detail_pairs.iter().zip(&named).any(|(p, &named)| named && p.section.trim() == section);
        if verdicts[k] == PartyRole::Undecided && has_a_name() {
            emit_term(&format!("  🏢 [PARTY HEADING] '{section}' 는 '{nearest}' 에 가장 가깝습니다 → {}", if company { "회사가 적힌 구역" } else { "회사가 아닐 수 있어 모델에 맡깁니다" }));
        }
        company
    }).collect();
    Some(PartySectionEvidence {
        of_a_company,
        main_roles: main_roles.iter().map(|&(r, n, a, _)| (r, n, a)).collect(),
        sections,
        verdicts,
        kinds,
        named,
        calls,
    })
}

fn reconcile_party_sections(
    pug_lines: &[String],
    detail_pairs: &[crate::utils::ai_utils::DetailPair],
    evidence: Option<&PartySectionEvidence>,
    t_field_names: &[String],
    assigned_fields: &std::collections::HashMap<String, String>,
    final_data_map: &mut serde_json::Map<String, Value>,
    emit_term: &(dyn Fn(&str) + Send + Sync),
) {
    use crate::utils::ai_utils::lower_alnum;

    let ev = match evidence {
        Some(e) => e,
        None => return,
    };
    let has = |f: &str| t_field_names.iter().any(|n| n == f);

    let headings: std::collections::HashSet<String> = pug_lines.iter().map(|line| lower_alnum(&crate::utils::ai_utils::pug_line_parts(line).3)).collect();
    let mut party_keys: std::collections::HashSet<String> = std::collections::HashSet::new();
    {
        let mut take = |v: &Value| {
            if let Some(s) = v.as_str() {
                let k = lower_alnum(s);
                if !k.is_empty() {
                    party_keys.insert(k);
                }
            }
        };
        if let Some(o) = final_data_map.get("parties").and_then(|v| v.as_object()) {
            for v in logis_schema::json_order::sorted_values(o) {
                take(v);
            }
        }
        if let Some(arr) = final_data_map.get("other_parties").and_then(|v| v.as_array()) {
            for row in arr.iter() {
                if let Some(o) = row.as_object() {
                    for v in logis_schema::json_order::sorted_values(o) {
                        take(v);
                    }
                }
            }
        }
    }
    let printed_in = |p: &crate::utils::ai_utils::DetailPair, key: &str| -> bool {
        !key.is_empty() && (lower_alnum(&p.value) == key || lower_alnum(&p.value_all) == key)
    };
    let sec_of = |p: &crate::utils::ai_utils::DetailPair| -> Option<usize> {
        let s = p.section.trim();
        ev.sections.iter().position(|x| x.as_str() == s)
    };
    let cand: Vec<bool> = (0..ev.sections.len())
        .map(|k| {
            detail_pairs.iter().enumerate().any(|(pi, p)| {
                let known = ev.verdicts[k] != PartyRole::Undecided && ev.named.get(pi).copied().unwrap_or(false);
                sec_of(p) == Some(k)
                    && ev.kinds.get(pi).copied().flatten() == Some("party_name")
                    && (known || party_keys.contains(&lower_alnum(&p.value)))
            })
        })
        .collect();
    if !cand.iter().any(|&c| c) {
        keep_printed_parties(detail_pairs, ev, &has, final_data_map, emit_term);
        return;
    }

    let n = ev.sections.len();
    let mut names: Vec<Vec<String>> = vec![Vec::new(); n];
    let mut addrs: Vec<Vec<String>> = vec![Vec::new(); n];
    let mut contacts: Vec<Vec<String>> = vec![Vec::new(); n];
    let mut taxes: Vec<Vec<String>> = vec![Vec::new(); n];
    let push_unique = |list: &mut Vec<String>, v: &str| {
        let k = lower_alnum(v);
        if !k.is_empty() && !list.iter().any(|x| lower_alnum(x) == k) {
            list.push(v.to_string());
        }
    };
    for (pi, p) in detail_pairs.iter().enumerate() {
        let k = match sec_of(p) {
            Some(k) => k,
            None => continue,
        };
        if !cand[k] || ev.verdicts[k] == PartyRole::Undecided {
            continue;
        }
        let v = p.value.trim();
        match ev.kinds.get(pi).copied().flatten() {
            Some("party_name") => push_unique(&mut names[k], v),
            Some("party_address") => {
                let a = if p.value_all.trim().is_empty() { v } else { p.value_all.trim() };
                push_unique(&mut addrs[k], a);
            }
            Some("party_contact") => push_unique(&mut contacts[k], v),
            Some("tax_number") => push_unique(&mut taxes[k], v),
            _ => {}
        }
    }

    let mut fixes: Vec<String> = Vec::new();
    let mut confirmed: std::collections::HashSet<&str> = std::collections::HashSet::new();
    for (m, &(role, name_f, addr_f)) in ev.main_roles.iter().enumerate() {
        let secs: Vec<usize> = (0..n)
            .filter(|&k| cand[k] && ev.verdicts[k] == PartyRole::Main(m))
            .collect();
        if secs.len() > 1 {
            emit_term(&format!(
                "    ⚪ [PARTY SECTION ROLE] '{}' 로 판정된 섹션이 {}개 {:?} 라 어느 블록의 값인지 정할 수 없습니다. 이 축은 그대로 둡니다.",
                name_f,
                secs.len(),
                secs.iter().map(|&k| ev.sections[k].as_str()).collect::<Vec<_>>()
            ));
        }
        if secs.len() != 1 {
            continue;
        }
        let k = secs[0];
        let mut wants: Vec<(&str, String)> = Vec::new();
        if names[k].len() == 1 {
            wants.push((name_f, names[k][0].clone()));
        }
        if let Some(af) = addr_f {
            if has(af) && addrs[k].len() == 1 {
                wants.push((af, addrs[k][0].clone()));
            }
        }
        let tax_f = match role { "sender" => "sender_tax_number", "recipient" => "recipient_tax_number", _ => "" };
        if has(tax_f) && taxes[k].len() == 1 {
            wants.push((tax_f, taxes[k][0].clone()));
        }
        for (field, val) in wants {
            confirmed.insert(field);
            if assigned_fields.contains_key(field) {
                continue;
            }
            let slot = final_data_map
                .entry("parties".to_string())
                .or_insert_with(|| json!({}));
            if !slot.is_object() {
                *slot = json!({});
            }
            if let Some(obj) = slot.as_object_mut() {
                let cur = obj
                    .get(field)
                    .and_then(|x| x.as_str())
                    .map(|s| s.trim().to_string())
                    .unwrap_or_default();
                if lower_alnum(&cur) == lower_alnum(&val) {
                    continue;
                }
                if cur.is_empty() {
                    fixes.push(format!(
                        "parties.{} ← \"{}\" (섹션 '{}' 의 인쇄값)",
                        field, val, ev.sections[k]
                    ));
                } else {
                    fixes.push(format!(
                        "parties.{} \"{}\" → \"{}\" (섹션 '{}' 의 인쇄값)",
                        field, cur, val, ev.sections[k]
                    ));
                }
                obj.insert(field.to_string(), json!(val));
            }
        }
    }

    for &(field, role) in [
        ("sender_name", "sender"),
        ("sender_address", "sender"),
        ("recipient_name", "recipient"),
        ("recipient_address", "recipient"),
        ("notify_party_name", "notify"),
        ("sender_tax_number", "sender"),
        ("recipient_tax_number", "recipient"),
    ]
    .iter()
    {
        if confirmed.contains(field) || assigned_fields.contains_key(field) {
            continue;
        }
        let cur = match final_data_map
            .get("parties")
            .and_then(|v| v.get(field))
            .and_then(|v| v.as_str())
        {
            Some(s) if !s.trim().is_empty() => s.trim().to_string(),
            _ => continue,
        };
        let key = lower_alnum(&cur);
        if key.is_empty() {
            continue;
        }
        let mut seen = 0usize;
        let mut all_foreign = true;
        let mut foreign_secs: Vec<String> = Vec::new();
        for (pi, p) in detail_pairs.iter().enumerate() {
            if !printed_in(p, &key) {
                continue;
            }
            seen += 1;
            let v = ev.calls.get(pi).copied().flatten().map(PartyRole::Main).or_else(|| sec_of(p).and_then(|k| ev.verdicts.get(k).copied()))
                .unwrap_or(PartyRole::Undecided);
            let differs = match v {
                PartyRole::Other => true,
                PartyRole::Main(m) => ev.main_roles[m].0 != role,
                PartyRole::Undecided => false,
            };
            if !differs {
                all_foreign = false;
                break;
            }
            let s = p.section.trim().to_string();
            if !foreign_secs.contains(&s) {
                foreign_secs.push(s);
            }
        }
        if seen == 0 || !all_foreign {
            continue;
        }
        let guarded: Vec<&str> = (0..n)
            .filter(|&k| {
                !cand[k] && matches!(ev.verdicts[k], PartyRole::Main(m) if ev.main_roles[m].0 == role)
            })
            .map(|k| ev.sections[k].as_str())
            .collect();
        if !guarded.is_empty() {
            emit_term(&format!(
                "    ⚪ [PARTY SECTION KEEP] parties.{} \"{}\" 는 지우지 않습니다. 이 문서에는 같은 역할로 판정된 섹션 {:?} 이 따로 있고, 그 섹션에 인쇄된 값은 지금 저장값과 다릅니다('SAME AS CONSIGNEE' 처럼 다른 칸을 가리키는 표기일 수 있습니다). 앞 단계가 그 표기를 해석해 넣은 값일 수 있습니다.",
                field, cur, guarded
            ));
            continue;
        }
        if let Some(obj) = final_data_map.get_mut("parties").and_then(|v| v.as_object_mut()) {
            obj.remove(field);
        }
        fixes.push(format!(
            "parties.{} \"{}\" 제거 (이 값이 인쇄된 곳은 다른 역할로 판정된 섹션 {:?} 뿐입니다)",
            field, cur, foreign_secs
        ));
    }

    for k in 0..n {
        let verdict = ev.verdicts[k];
        if !cand[k] || verdict == PartyRole::Undecided || names[k].len() != 1 {
            continue;
        }
        let name = names[k][0].clone();
        let nkey = lower_alnum(&name);
        let addr = if addrs[k].len() == 1 { Some(addrs[k][0].clone()) } else { None };
        let contact = if contacts[k].is_empty() { None } else { Some(contacts[k].join(", ")) };
        let skey = lower_alnum(&ev.sections[k]);
        let slot = final_data_map
            .entry("other_parties".to_string())
            .or_insert_with(|| Value::Array(Vec::new()));
        if !slot.is_array() {
            *slot = Value::Array(Vec::new());
        }
        let rows = match slot.as_array_mut() {
            Some(r) => r,
            None => continue,
        };
        // The notified party has a field for its name and none for its address, so its block becomes a row as that of the carrier does
        let has_no_place = addr.is_some() && matches!(verdict, PartyRole::Main(m) if ev.main_roles[m].2.is_none());
        // The policyholder and the insured may be one company: a row that has the role of another heading already is not this one's
        let role_of = |r: &Value| lower_alnum(r.get("party_role").and_then(|x| x.as_str()).unwrap_or(""));
        let taken = |r: &Value| (0..n).any(|other| other != k && (has_no_place || ev.verdicts[other] == PartyRole::Other) && lower_alnum(&ev.sections[other]) == role_of(r));
        let same_name = |r: &&Value| r.get("party_name").and_then(|x| x.as_str()).map_or(false, |s| lower_alnum(s) == nkey);
        let found = rows.iter().position(|r| same_name(&r) && role_of(r) == skey).or_else(|| rows.iter().position(|r| same_name(&r) && !taken(r)));
        match found {
            Some(ri) => {
                if let Some(o) = rows[ri].as_object_mut() {
                    let mut updates: Vec<(&str, String)> = Vec::new();
                    if has("party_role") {
                        let ck = lower_alnum(o.get("party_role").and_then(|x| x.as_str()).unwrap_or(""));
                        let role_conflict = verdict != PartyRole::Other
                            && matches!(
                                ck.as_str(),
                                "carrier" | "forwarder" | "freightforwarder" | "drawee" | "drawer" | "notify" | "notifyparty" | "insurer"
                            );
                        // The role is what the heading prints, not the model's word for it
                        let translated = verdict == PartyRole::Other && !skey.contains(&ck);
                        // "Buyer" stands for a heading that this program knows ("Cliente:"); the paper does not print it
                        let stands_for = matches!(ev.sections[k].as_str(), "Buyer" | "Seller") && !headings.contains(&skey);
                        if ck != skey && (!stands_for || role_conflict) && (ck.is_empty() || ck.contains(&skey) || role_conflict || translated) {
                            updates.push(("party_role", ev.sections[k].clone()));
                        }
                    }
                    for (f, want) in [("party_address", addr.clone()), ("party_contact", contact.clone())] {
                        let want = match want {
                            Some(w) => w,
                            None => continue,
                        };
                        if !has(f) {
                            continue;
                        }
                        let ck = lower_alnum(o.get(f).and_then(|x| x.as_str()).unwrap_or(""));
                        if ck != lower_alnum(&want) {
                            updates.push((f, want));
                        }
                    }
                    // "宁波，中国" is the port, not the address of the carrier whose block prints none
                    for (f, own) in [("party_address", &addr), ("party_contact", &contact)] {
                        let said = lower_alnum(o.get(f).and_then(|x| x.as_str()).unwrap_or(""));
                        let mut prints = detail_pairs.iter().enumerate().filter(|(_, p)| !said.is_empty() && [&p.value, &p.value_all].iter().any(|v| lower_alnum(v) == said)).peekable();
                        if own.is_none() && prints.peek().is_some() && prints.all(|(pi, p)| sec_of(p) != Some(k) || ev.kinds.get(pi).copied().flatten().is_some_and(|kind| kind != f)) {
                            fixes.push(format!("other_parties['{}'].{} \"{}\" 제거 (이 값은 다른 칸에 인쇄된 것입니다)", name, f, o[f].as_str().unwrap_or("")));
                            o.remove(f);
                        }
                    }
                    for (f, want) in updates {
                        let cur = o
                            .get(f)
                            .and_then(|x| x.as_str())
                            .map(|s| s.trim().to_string())
                            .unwrap_or_default();
                        if cur.is_empty() {
                            fixes.push(format!(
                                "other_parties['{}'].{} ← \"{}\" (섹션 '{}')",
                                name, f, want, ev.sections[k]
                            ));
                        } else {
                            fixes.push(format!(
                                "other_parties['{}'].{} \"{}\" → \"{}\" (섹션 '{}')",
                                name, f, cur, want, ev.sections[k]
                            ));
                        }
                        o.insert(f.to_string(), json!(want));
                    }
                }
            }
            None => {
                if verdict != PartyRole::Other && contact.is_none() && !has_no_place {
                    continue;
                }
                let mut row = serde_json::Map::new();
                if has("party_role") {
                    row.insert("party_role".to_string(), json!(ev.sections[k].clone()));
                }
                row.insert("party_name".to_string(), json!(name.clone()));
                if let (true, Some(a)) = (has("party_address"), addr.clone()) {
                    row.insert("party_address".to_string(), json!(a));
                }
                if let (true, Some(c)) = (has("party_contact"), contact.clone()) {
                    row.insert("party_contact".to_string(), json!(c));
                }
                fixes.push(format!(
                    "other_parties 행 추가 {} (섹션 '{}' 의 인쇄 블록)",
                    logis_schema::json_order::Sorted(&Value::Object(row.clone())),
                    ev.sections[k]
                ));
                rows.push(Value::Object(row));
            }
        }
        // Remove orphan single-field party_contact-only rows (e.g. from PLINKO) once a full row holds that contact
        if let Some(c) = contact.as_ref() {
            let ck = lower_alnum(c);
            let has_full_row = rows.iter().any(|r| {
                r.get("party_name").and_then(|x| x.as_str()).map_or(false, |s| !s.trim().is_empty())
                    && r.get("party_contact").and_then(|x| x.as_str()).map_or(false, |s| lower_alnum(s) == ck)
            });
            if has_full_row {
                rows.retain(|r| {
                    let no_name = r.get("party_name").and_then(|x| x.as_str()).map_or(true, |s| s.trim().is_empty());
                    let same_c = r.get("party_contact").and_then(|x| x.as_str()).map_or(false, |s| lower_alnum(s) == ck);
                    !(no_name && same_c && r.as_object().map_or(false, |m| m.len() <= 2))
                });
            }
        }
    }

    // What the model made up beside the printed blocks: a name that stands on the paper only as a part of it ("Komorebi Co., Ltd. (주)새벽공방"
    // are two companies), a heading taken for a name, and the exporter once more as a "Warehouse Operator" that no heading names. The consignee
    // under "Notify:" is printed there, whatever the model calls that role, and so is a party of which only the address stands
    let other = |k: usize| ev.verdicts[k] != PartyRole::Undecided && !matches!(ev.verdicts[k], PartyRole::Main(_));
    let beside: std::collections::HashSet<String> = detail_pairs.iter().filter(|p| sec_of(p).is_some_and(other)).flat_map(|p| [lower_alnum(&p.value), lower_alnum(&p.value_all)]).filter(|key| !key.is_empty()).collect();
    let printed: std::collections::HashSet<String> = detail_pairs.iter().flat_map(|p| [lower_alnum(&p.value), lower_alnum(&p.value_all)]).collect();
    let whole: Vec<String> = names.iter().flatten().map(|name| lower_alnum(name)).filter(|key| key.chars().count() > 1).collect();
    if let Some(rows) = final_data_map.get_mut("other_parties").and_then(|v| v.as_array_mut()).filter(|_| !whole.is_empty()) {
        let mut kept: std::collections::HashSet<(String, String)> = std::collections::HashSet::new();
        let is_a_heading = |role: &str| ev.sections.iter().any(|section| lower_alnum(section) == role);
        let settled: std::collections::HashSet<String> = rows.iter().map(|row| [row.get("party_name"), row.get("party_role")].map(|v| lower_alnum(v.and_then(|v| v.as_str()).unwrap_or(""))))
            .filter(|[name, role]| !name.is_empty() && is_a_heading(role)).map(|[name, _]| name).collect();
        rows.retain(|row| {
            let said = |field: &str| row.get(field).and_then(|v| v.as_str()).unwrap_or("").trim();
            let (name, role) = (lower_alnum(said("party_name")), lower_alnum(said("party_role")));
            let on_a_line = detail_pairs.iter().any(|p| printed_in(p, &name) && lower_alnum(&p.label).contains(&role)); // "Manufacturer: Oak Ltd."
            // The same company once more, under the model's own word for the role that is printed above it ("Carrier" beside "운송인")
            let again = !role.is_empty() && settled.contains(&name) && !is_a_heading(&role) && !on_a_line;
            let mixed = !printed.contains(&name) && whole.iter().any(|own| name.contains(own)) || !name.is_empty() && ev.sections.iter().any(|section| lower_alnum(section) == name);
            let elsewhere = on_a_line || ["party_name", "party_address", "party_contact"].iter().any(|field| beside.contains(&lower_alnum(said(field))));
            if !said("signatory_name").is_empty() && lower_alnum(said("signatory_name")) != name { return true } // "Authorized signatory: John Smith, for Oak Ltd."
            let nobody = !elsewhere && !role.is_empty() && (name.is_empty() || whole.contains(&name)) && !ev.sections.iter().any(|section| lower_alnum(section).contains(&role));
            if mixed || nobody || again {
                fixes.push(format!("other_parties['{}' · '{}'] 제거 (서류에 그렇게 인쇄된 당사자가 없습니다)", said("party_role"), said("party_name")));
            }
            !mixed && !nobody && !again && (name.is_empty() || kept.insert((name, role)))
        });
    }

    keep_printed_parties(detail_pairs, ev, &has, final_data_map, emit_term);
    if fixes.is_empty() {
        return;
    }
    crate::utils::score_dynamics::record_baseline("trading.party_section_fix", fixes.len() as f32);
    emit_term(&format!(
        "  🧭 [PARTY SECTION FIX] 인쇄된 당사자 블록(섹션 제목 아래의 이름 · 주소 · 연락처 칸)을 기준으로 {}건을 바로잡았습니다. 섹션의 역할은 역할/주요 당사자 앵커, 이름 축의 라벨-편견 부호, 라벨 구 일치 또는 분산 밖 격차가 같은 답을 낼 때만 확정합니다.",
        fixes.len()
    ));
    for f in fixes.iter() {
        emit_term(&format!("    ✏️ [PARTY SECTION FIX] {}", f));
    }
}

/// A company printed as "Name" under a heading that says neither consignor nor consignee: "Verfrachter", "Ente emittente". Whether it was kept hung on
/// the model, which answered for it one time and not the next, or added a remark of its own to the name. It stands under the role that is printed, with
/// the address below it; what the model said of it is filled up, and no other company is touched.
fn keep_printed_parties(
    detail_pairs: &[crate::utils::ai_utils::DetailPair],
    ev: &PartySectionEvidence,
    has: &dyn Fn(&str) -> bool,
    paper: &mut serde_json::Map<String, Value>,
    emit_term: &(dyn Fn(&str) + Send + Sync),
) {
    use crate::utils::ai_utils::lower_alnum;
    let said = |row: &Value, field: &str| row.get(field).and_then(|v| v.as_str()).map(lower_alnum).unwrap_or_default();
    for (k, section) in ev.sections.iter().enumerate() {
        if ev.verdicts[k] != PartyRole::Undecided || !ev.of_a_company.get(k).copied().unwrap_or(false) {
            continue;
        }
        let of = |kind: &str| -> Vec<&str> {
            let here = detail_pairs.iter().enumerate().filter(|(pi, p)| p.section.trim() == section && ev.kinds.get(*pi).copied().flatten() == Some(kind));
            here.filter(|(pi, _)| kind != "party_name" || ev.named[*pi]).map(|(_, p)| if kind == "party_address" && !p.value_all.trim().is_empty() { p.value_all.trim() } else { p.value.trim() }).collect()
        };
        let [name] = of("party_name")[..] else { continue };
        let key = lower_alnum(name);
        let a_main_party = paper.get("parties").and_then(|v| v.as_object()).is_some_and(|parties| parties.iter().any(|(field, value)| field.ends_with("_name") && value.as_str().is_some_and(|text| lower_alnum(text) == key)));
        let Some(rows) = paper.entry("other_parties").or_insert_with(|| json!([])).as_array_mut() else { continue };
        let its = |row: &Value| said(row, "party_name") == key || key.chars().count() >= 6 && said(row, "party_name").contains(&key); // "… GmbH (Carrier role based on context)"
        let at = rows.iter().position(its);
        if at.is_none() && (a_main_party || key.is_empty()) {
            continue;
        }
        let at = at.unwrap_or_else(|| {
            emit_term(&format!("    🧾 [PRINTED PARTY] 섹션 '{section}' 의 이름 칸에 인쇄된 {name:?} 를 그 역할의 당사자로 적습니다."));
            rows.push(json!({}));
            rows.len() - 1
        });
        if let Some(row) = rows[at].as_object_mut() {
            row.insert("party_name".to_string(), json!(name));
            for (field, value) in [("party_role", Some(section.as_str())), ("party_address", of("party_address").first().copied()), ("party_contact", of("party_contact").first().copied())] {
                let empty = row.get(field).and_then(|v| v.as_str()).is_none_or(|text| text.trim().is_empty());
                if let Some(value) = value.filter(|_| empty && has(field)) {
                    row.insert(field.to_string(), json!(value));
                }
            }
        }
    }
}

/// The labels and values of a page, each with the heading it stands under, and how many headings were not marked as such.
fn page_pairs(pug_lines: &[String]) -> (Vec<crate::utils::ai_utils::DetailPair>, usize) {
    let lines: Vec<&str> = pug_lines.iter().map(|line| line.as_str()).collect();
    let mut pairs: Vec<_> = crate::utils::ai_utils::collect_record_pairs(&lines);
    let anchors: Vec<(usize, usize)> = pairs.iter().map(|p| (p.label_line, p.primary_line)).collect();
    let cells: Vec<usize> = pairs.iter().filter(|p| p.under_header).map(|p| p.primary_line).collect();
    let mut recovered = 0;
    for (pair, section) in pairs.iter_mut().zip(recover_pair_sections(&anchors, &cells, pug_lines)) {
        if pair.section.trim().is_empty() && !section.is_empty() {
            pair.section = section;
            recovered += 1;
        }
    }
    // The cells of a table with column names are its rows', not lines of the paper: the weight of the first goods became that of the shipment. The
    // model reads such tables, as it did before
    pairs.retain(|pair| !pair.under_header);
    (pairs, recovered)
}

/// How an invoice heads the block of the buyer or the seller besides the names of the dictionary. They are no names of the field: "Customer No.: 10234" would
/// lie next to one of them, and a customer's number is nobody's name.
const HEADS_THE_BUYER: [&str; 42] = [
    "billing address", "rechnungsadresse", "rechnungsanschrift", "dirección de facturación", "adresse de facturation", "indirizzo di fatturazione", "factuuradres", "fakturační adresa",
    "bill to", "billed to", "invoice to", "invoiced to", "sold to", "customer", "client", "messrs", "rechnung an", "rechnungsempfänger", "kunde", "auftraggeber", "facturar a", "cliente", "facturado a", "facturé à", "facturer à", "destinataire de la facture",
    "fatturare a", "intestatario", "spett.le", "faturar a", "factuur aan", "klant", "odběratel", "zákazník", "fakturovat", "請求先", "お客様", "客户", "购货方", "العميل", "고객", "공급받는 자",
];
const HEADS_THE_SELLER: [&str; 12] = ["from", "bill from", "issued by", "sold by", "rechnungssteller", "emisor", "émetteur", "emittente", "emitente", "dodavatel", "請求元", "销货方"];

/// Where the goods go. It heads a block beside that of the buyer, and is nobody's name: "Bill to" and "Ship to" may stand in two lines above two companies.
const HEADS_THE_GOODS_WAY: [&str; 24] = [
    "ship to", "shipped to", "deliver to", "delivery address", "lieferung an", "lieferadresse", "lieferanschrift", "enviar a", "dirección de entrega", "livrer à", "adresse de livraison", "spedire a", "indirizzo di consegna", "destinazione",
    "entregar a", "endereço de entrega", "leveren aan", "afleveradres", "dodací adresa", "納品先", "送付先", "收货地址", "배송지", "عنوان التسليم",
];

/// "Kundennummer 10234", "NIF B12345678": a number behind what it is called, without a colon
fn is_a_number_with_its_name(text: &str) -> bool {
    let words: Vec<&str> = text.split_whitespace().collect();
    let Some((last, before)) = words.split_last().filter(|(last, _)| last.chars().any(|c| c.is_ascii_digit())) else { return false };
    // "Via Garibaldi n. 24" has a number sign too, and is a street
    const WHOSE: [&str; 40] = ["customer", "client", "account", "order", "contract", "registration", "company", "kunde", "debitor", "auftrag", "vertrag", "konto", "cliente", "cuenta", "pedido", "contrato", "compte", "commande", "contrat", "conto", "ordine", "contratto",
        "conta", "encomenda", "klant", "rekening", "bestel", "zákazn", "účt", "účet", "smlouv", "objedn", "顧客", "お客様", "客户", "账号", "고객", "계좌", "العميل", "الحساب"];
    let called = name_key(&before.join(" "));
    let numbered = called.contains('#') && WHOSE.iter().any(|word| called.contains(word));
    !before.is_empty() && last.chars().all(|c| c.is_alphanumeric() || matches!(c, '-' | '/' | '.')) && (numbered || TAX_NUMBER.iter().any(|name| name_key(name) == called))
}

/// A line of an address as it stands below a company: with a number and with words
fn is_a_line_of_an_address(text: &str) -> bool {
    const CALLS: [&str; 27] = ["t", "m", "f", "tel", "telephone", "phone", "ph", "fax", "mobile", "mob", "cell", "telefon", "mobil", "teléfono", "tfno", "móvil", "téléphone", "tél", "telefono", "cellulare", "telefone", "tlm", "telefoon", "電話", "电话", "전화", "هاتف"];
    const REGISTERS: [&str; 24] = ["vat", "ust", "nif", "cif", "tva", "tax", "eori", "iban", "swift", "bic", "dič", "ičo", "siret", "siren", "rcs", "hrb", "hra", "kvk", "btw", "p.iva", "p. iva", "rea", "cnpj", "nipc"];
    let lower = text.trim().to_lowercase();
    let first: String = lower.chars().take_while(|c| c.is_alphabetic()).collect();
    // "Tel Aviv 6688101" is a town: behind the word for a telephone stands its number
    let calls = CALLS.contains(&first.as_str()) && lower[first.len()..].trim_start_matches(|c: char| c.is_whitespace() || matches!(c, '.' | ':')).starts_with(|c: char| c.is_ascii_digit() || matches!(c, '+' | '('));
    let registers = REGISTERS.iter().any(|name| lower.strip_prefix(name).is_some_and(|rest| !rest.starts_with(char::is_alphanumeric)));
    text.chars().any(|c| c.is_ascii_digit()) && text.chars().any(char::is_alphabetic) && !text.ends_with([':', '：']) && !text.contains('@') && !text.trim().starts_with('+') && !calls && !registers
        && !is_a_number_with_its_name(text) && is_only_an_address(text)
}

/// What a paper says without a colon. `names`: the names of a field; `fields`: those of the paper itself. The names of columns over a single row of values, unless
/// they are those of goods ("Invoice No. | Date | Terms" over "2026-4711 | 12 June 2026 | 30 days"); a company, and its address, below the heading of its block ("Bill to:" over
/// "Elm GmbH"); and a total on one line with its amount ("Total USD 12,500.00"). Each becomes a label with its value, as if the paper had written the colon.
fn said_without_a_colon(pug_lines: &[String], pairs: &[crate::utils::ai_utils::DetailPair], doc_type: &str, fields: &[String], names: &dyn Fn(&str) -> Option<std::collections::HashSet<String>>) -> Vec<crate::utils::ai_utils::DetailPair> {
    use crate::utils::ai_utils::{collect_record_pairs, is_heading_tag, pug_line_parts, DetailPair};
    let lines: Vec<&str> = pug_lines.iter().map(String::as_str).collect();
    let is_named = |label: &str, field: &str| names(field).is_some_and(|names| is_own_name(label, &names));
    let mut out: Vec<DetailPair> = Vec::new();

    let paper_names: Vec<std::collections::HashSet<String>> = fields.iter().filter(|field| *field != "doc_type" && !is_of_a_row(field)).filter_map(|field| names(field)).collect();
    let (tables, rows) = (tables_of(pug_lines), rows_of_cells(&lines));
    let mut of_a_table: std::collections::BTreeMap<usize, Vec<DetailPair>> = Default::default();
    for pair in collect_record_pairs(&lines).into_iter().filter(|pair| pair.under_header) {
        if let Some(table) = tables.get(pair.primary_line).copied().flatten() { of_a_table.entry(table).or_default().push(pair) }
    }
    for cells in of_a_table.into_values() {
        let one_row = cells.iter().map(|cell| rows[cell.primary_line]).collect::<std::collections::HashSet<_>>().len() == 1;
        let known_as = |label: &str, field: &str| names(field).is_some_and(|names| parts_of_a_label(label).iter().any(|part| is_named_in_any_order(part, &names)));
        let any_named = |wanted: &[&str]| cells.iter().any(|cell| !says_too_little(&cell.label) && wanted.iter().any(|field| parts_of_a_label(&cell.label).iter().any(|part| is_named(part, field))));
        // "Amount" is the price of a line and the sum of a paper. Beside the number of an invoice or the day it is due it is the sum; beside a bare "Date" and a
        // column of words ("Date | Particulars | Amount") the row is a service. On a credit note such a row names the invoice that is credited
        let of_the_head = is_an_invoice(doc_type) && cells.iter().any(|cell| known_as(&cell.label, "doc_number") || known_as(&cell.label, "due_date"));
        let of_goods = any_named(&["description", "quantity", "unit_price", "item_code", "hs_code", "container_number"]) || any_named(&["total_price"]) && !of_the_head;
        let signed = any_named(&["party_name", "signatory_name"]) && !any_named(&["doc_number"]);
        if one_row && cells.len() > 1 && !of_goods {
            // By meaning alone the bare number under "Purchase Order" became a quantity, so a number needs a column that is the name of something. What stands in the
            // line for the signature ("Name | Title | Date") is no date of the paper, unless it says so ("Date of issue")
            let of_the_paper = |cell: &DetailPair| {
                let a_bare_number = cell.value.chars().all(|c| c.is_ascii_digit() || c.is_whitespace());
                let says_nothing = signed && matches!(name_key(&cell.label).as_str(), "date" | "datum" | "fecha" | "data" | "日付" | "日期" | "날짜" | "일자" | "التاريخ" | "name" | "nombre" | "nom" | "nome" | "naam" | "jméno" | "title" | "titel" | "titre" | "cargo" | "position");
                let bare = without_currency(without_unit(&cell.label));
                !says_nothing && (!a_bare_number || numbers_this_paper(&cell.label) || paper_names.iter().any(|names| is_own_name(&bare, names) || parts_of_a_label(&cell.label).iter().any(|part| is_named_in_any_order(part, names))))
            };
            out.extend(cells.iter().filter(|cell| of_the_paper(cell)).map(|cell| DetailPair { section: String::new(), under_header: false, ..cell.clone() }));
        }
    }

    let taken: std::collections::HashSet<usize> = pairs.iter().flat_map(|pair| (pair.cell_start..=pair.cell_end).chain([pair.label_line, pair.primary_line])).collect();
    // Every line of a paper is a row of its own here. A row of several cells, and a label with its value, speak for themselves; they stay as blanks, so that what
    // stands behind them is not taken for the next line
    let free: Vec<(usize, String, bool)> = (0..lines.len()).filter_map(|at| {
        let (_, tag, _, text) = pug_line_parts(lines[at]);
        (!text.trim().is_empty()).then(|| (at, if taken.contains(&at) || rows[at].is_some() { String::new() } else { text.trim().to_string() }, is_heading_tag(&tag)))
    }).collect();
    let mut say = |label: &str, section: &str, value: String, at: usize, label_line: usize| out.push(DetailPair { label: label.to_string(), section: section.to_string(), value_all: value.clone(), value, primary_line: at, label_line, cell_start: at, cell_end: at, under_header: false });
    for (i, (at, text, _)) in free.iter().enumerate() {
        let heading = text.trim_end_matches([':', '：']).trim();
        let side = if ["sender_name", "recipient_name", "notify_party_name"].iter().any(|field| is_named(heading, field)) { Some(heading) }
            else if HEADS_THE_BUYER.contains(&heading.to_lowercase().as_str()) { Some("Buyer") }
            else if HEADS_THE_SELLER.contains(&heading.to_lowercase().as_str()) && text.ends_with([':', '：']) { Some("Seller") } else { None };
        let heads = |text: &str| { let text = text.to_lowercase(); HEADS_THE_GOODS_WAY.contains(&text.as_str()) || HEADS_THE_BUYER.contains(&text.as_str()) || HEADS_THE_SELLER.contains(&text.as_str()) || ["sender_name", "recipient_name", "notify_party_name"].iter().any(|field| is_named(&text, field)) };
        // "Billing address" may stand right above the street
        let heads_a_street = |text: &str| ["address", "adress", "anschrift", "dirección", "indirizzo", "adres"].iter().any(|word| heading.to_lowercase().contains(word)) && !has_a_legal_form(text) && is_a_line_of_an_address(text);
        let below = i + 1 + usize::from(free.get(i + 1).is_some_and(|(_, text, title)| !title && is_a_number_with_its_name(text)));
        let Some((name_at, company, _)) = side.and(free.get(below)).filter(|(_, below, title)| !title && !below.ends_with([':', '：']) && (names_a_company(below) || heads_a_street(below)) && !heads(below) && !is_a_number_with_its_name(below)) else { continue };
        let side = side.unwrap_or_default();
        let heads_a_street = heads_a_street(company);
        if !heads_a_street { say("Name", side, company.clone(), *name_at, *at) }
        // Its address goes on below it, as long as the lines look like one
        let home: Vec<&(usize, String, bool)> = free[below + usize::from(!heads_a_street)..].iter().take(4).take_while(|(_, text, title)| !title && is_a_line_of_an_address(text)).collect();
        if let Some((first, ..)) = home.first() {
            say("Address", side, home.iter().map(|(_, text, _)| text.trim_end_matches(',')).collect::<Vec<_>>().join(", "), *first, *first);
        }
    }
    for (at, text, _) in &free {
        let words: Vec<&str> = text.split_whitespace().collect();
        let cut = (1..words.len()).find(|&cut| cut <= 4 && is_only_money(&words[cut..].join(" ")) && crate::model::merge::label_has_aggregate_marker(&words[..cut].join(" ")) && !words[..cut].iter().any(|word| word.chars().any(|c| c.is_ascii_digit())));
        if let Some(cut) = cut { say(&words[..cut].join(" "), "", words[cut..].join(" "), *at, *at) }
    }
    out
}

/// The line begins with the number of a paper ("PO 4500012345 / HAMBURG", "CI-GB-2606-899"). "PO Box 17000, Dubai" does not
fn names_a_paper(text: &str) -> bool {
    let mut words = text.split_whitespace();
    let first = words.next().unwrap_or_default();
    let second = words.next().unwrap_or_default();
    let numbered = name_key(second) == "#" && words.next().is_some_and(|word| word.chars().any(|c| c.is_ascii_digit())); // "PO No. 4500012345"
    carries_doc_code(text) && (numbered || is_one_number(text) || first.chars().any(|c| c.is_ascii_digit()) || second.chars().count() > 5 && second.chars().all(|c| c.is_ascii_digit()))
}

/// A line of an address: neither an amount nor a date, nor the number of a paper
fn is_only_an_address(text: &str) -> bool {
    !is_money(text) && !crate::utils::ai_utils::has_date_shape(text) && !names_a_paper(text) && text.chars().count() <= 90
}

/// A table with column names stands on the page, so its goods have rows of their own
fn has_a_table_of_goods(pug_lines: &[String]) -> bool {
    let lines: Vec<&str> = pug_lines.iter().map(String::as_str).collect();
    crate::utils::ai_utils::collect_record_pairs(&lines).iter().any(|pair| pair.under_header)
}

/// What a row of goods or a container is called, in the languages of the dictionary
const ROW_WORDS: [&str; 65] = [
    "item", "items", "line", "line item", "no", "goods", "product", "container", "position", "pos", "posten", "artikel", "ware", "artículo", "articulo", "línea", "posición", "partida",
    "ítem", "producto", "contenedor", "article", "ligne", "poste", "produit", "conteneur", "明細", "品目", "項目", "商品", "行", "コンテナ", "artigo", "linha", "produto", "item de linha",
    "contêiner", "بند", "البند", "صنف", "الصنف", "حاوية", "položka", "řádek", "zboží", "kontejner", "articolo", "voce", "riga", "posizione", "prodotto", "품목", "항목", "상품", "컨테이너",
    "regel", "positie", "goederen", "项目", "货物", "行项目", "集装箱", "明细", "品项", "货品",
];

/// The heading that counts a row: "[ Item 1 ]" or "Item 1". A foot of a page has a number too ("Rev. 3", "[Pág. 2]", "BL-55432219"): taken for a
/// heading, it made the paper on the next page a part of this one.
fn counts_a_row(text: &str) -> bool {
    let text = text.trim().trim_end_matches([':', '：']).trim();
    let inside = [('[', ']'), ('【', '】'), ('〔', '〕')].iter().find_map(|(open, close)| text.strip_prefix(*open)?.strip_suffix(*close));
    let words = inside.unwrap_or(text).to_lowercase();
    let numbers = words.split(|c: char| !c.is_ascii_digit()).filter(|part| !part.is_empty()).count();
    let named: Vec<&str> = words.split(|c: char| !c.is_alphabetic()).filter(|part| !part.is_empty()).collect();
    numbers == 1 && text.chars().count() <= 24 && is_row_index_section(text) && ROW_WORDS.contains(&named.join(" ").as_str())
}

/// What the next page goes on with: the last heading of this page, also when nothing stands under it here any more ("[ Item 1 ]" on the
/// last line), or else the heading of the last pair.
fn heading_at_the_end(pug_lines: &[String], pairs: &[crate::utils::ai_utils::DetailPair]) -> String {
    let last = pairs.iter().rev().map(|p| p.section.trim().to_string()).find(|section| !section.is_empty());
    // A row of goods is ended by the next one only: "Authorised signature:" at the foot of the page takes nothing from it
    let left = heading_left_over(pug_lines, pairs).filter(|heading| counts_a_row(heading) || !last.as_deref().is_some_and(counts_a_row));
    left.or(last).unwrap_or_default()
}

/// The last heading of a page if nothing stands under it. A line is a heading if it is marked as one, ends with a colon or counts the rows.
fn heading_left_over(pug_lines: &[String], pairs: &[crate::utils::ai_utils::DetailPair]) -> Option<String> {
    let after = pairs.iter().map(|p| p.cell_end.max(p.primary_line) + 1).max().unwrap_or(0).min(pug_lines.len());
    let headings: Vec<String> = pug_lines[after..].iter().rev().filter_map(|line| {
        let (_, tag, _, text) = crate::utils::ai_utils::pug_line_parts(line);
        let text = text.trim();
        let heading = crate::utils::ai_utils::is_heading_tag(&tag) || text.ends_with([':', '：']) || counts_a_row(text);
        heading.then(|| text.trim_end_matches([':', '：']).trim().to_string()).filter(|text| text.chars().count() > 1)
    }).collect();
    headings.iter().find(|heading| counts_a_row(heading)).or(headings.first()).cloned()
}

/// A page that ends with the heading of a row ("[ Item 1 ]") goes on, whatever stands on the next one
fn ends_before_a_row(page_html: &str) -> bool {
    let pug = parsing::convert_to_clean_pug(&parsing::pre_clean_html(page_html), PugMode::ListMode, None);
    let lines: Vec<String> = pug.lines().map(str::to_string).collect();
    heading_left_over(&lines, &page_pairs(&lines).0).is_some_and(|heading| counts_a_row(&heading))
}

/// The number of a paper stands on it. Asked for one that was not there, the model had repeated the question: "POLICY NO. / INSURANCE POLICY NO."
fn drop_an_invented_number(paper: &mut serde_json::Map<String, Value>, page: &str, emit_term: &(dyn Fn(&str) + Send + Sync)) {
    use crate::utils::ai_utils::lower_alnum;
    let Some(header) = paper.get_mut("header").and_then(|v| v.as_object_mut()) else { return };
    let number = header.get("doc_number").and_then(|v| v.as_str()).map(lower_alnum).unwrap_or_default();
    if !number.is_empty() && !lower_alnum(page).contains(&number) {
        emit_term(&format!("    🚫 [DOC NUMBER NOT PRINTED] {} 는 이 쪽에 인쇄된 번호가 아니라 받지 않습니다.", header["doc_number"]));
        header.remove("doc_number");
    }
}

/// The fields of a page that a later page does not replace: what a label gave, and what the model read out of a table with column names, where no label
/// gives anything. Left as a guess, the date of an invoice was replaced by the one beside the signature on the last page. A date without a word beside it
/// says there when the paper was signed, so the day of issue stays in any case.
fn read_from_the_page(paper: &serde_json::Map<String, Value>, by_label: &std::collections::HashMap<String, String>, pug_lines: &[String]) -> std::collections::BTreeSet<String> {
    use crate::utils::ai_utils::{collect_record_pairs, lower_alnum};
    let lines: Vec<&str> = pug_lines.iter().map(String::as_str).collect();
    let cells: Vec<String> = collect_record_pairs(&lines).into_iter().filter(|pair| pair.under_header).map(|pair| pair.value).collect();
    let taken: Vec<String> = by_label.values().map(|value| lower_alnum(value)).collect();
    let in_a_cell = |value: &Value| {
        let text = match value { Value::String(text) => text.clone(), Value::Number(number) => number.to_string(), _ => return false };
        !lower_alnum(&text).is_empty() && !taken.contains(&lower_alnum(&text)) && cells.iter().any(|cell| same_print(cell, &text))
    };
    let of_the_model = paper.values().filter_map(|part| part.as_object()).flat_map(|part| part.iter()).filter(|(field, value)| field.as_str() == "issue_date" && !is_empty_value(value) || in_a_cell(value));
    by_label.keys().cloned().chain(of_the_model.map(|(field, _)| field.clone())).collect()
}

fn is_empty_value(value: &Value) -> bool {
    value.is_null() || value.as_str().is_some_and(|text| text.trim().is_empty())
}

/// "10.06.2026", "10 June 2026" and 2026-06-10 are the same three numbers
fn numbers_of_a_date(text: &str) -> std::collections::BTreeSet<u32> {
    const SIGNS: [char; 6] = ['年', '月', '日', '년', '월', '일'];
    let parts = text.split(|c: char| !c.is_alphanumeric()).flat_map(|part| part.split_inclusive(SIGNS).map(|part| part.trim_end_matches(SIGNS)));
    parts.filter_map(|part| part.parse().ok().or_else(|| crate::utils::ai_utils::month_from_name(part))).collect()
}

/// Two ways to write one value: without its signs and blanks, or as a date
fn same_print(a: &str, b: &str) -> bool {
    use crate::utils::ai_utils::{has_date_shape, lower_alnum};
    lower_alnum(a) == lower_alnum(b) || has_date_shape(a) && has_date_shape(b) && numbers_of_a_date(a) == numbers_of_a_date(b)
}

/// A date, the number of a paper, a flight, or a text about origin and insurance, that a label gave to another field and that stands on the page only there. Asked
/// for the criterion of origin the model gave the number of the certificate, for the port of loading the flight, and for the day of departure the day of issue. A
/// label with two names ("Shipped / issued on") may mean both. Only a label that is a name of its field counts: "Deliver by: 30 June 2026" had gone to the place of
/// delivery, which lies nearest, and the right date was the copy then. `is_named`: whether the field is called so.
fn drop_a_copy(paper: &mut serde_json::Map<String, Value>, by_label: &std::collections::HashMap<String, String>, pairs: &[crate::utils::ai_utils::DetailPair], page: &str, is_named: &dyn Fn(&str, &str) -> bool, emit_term: &(dyn Fn(&str) + Send + Sync)) {
    use crate::utils::ai_utils::{detect_field_format, has_date_shape, lower_alnum, FieldFormat};
    let words = |text: &str| -> Vec<String> { text.split(|c: char| !c.is_alphanumeric()).filter(|word| !word.is_empty()).map(str::to_lowercase).collect() };
    let stands_in = |line: &str, value: &str| {
        let (line_words, value_words) = (words(line), words(value));
        line_words.windows(value_words.len().max(1)).any(|part| part == value_words.as_slice()) || has_date_shape(value) && numbers_of_a_date(value).is_subset(&numbers_of_a_date(line))
    };
    for (part, fields) in paper.iter_mut() {
        let Some(fields) = fields.as_object_mut() else { continue };
        let copied: Vec<String> = fields.iter().filter_map(|(field, value)| {
            let text = value.as_str().filter(|text| lower_alnum(text).chars().count() >= 4)?;
            let is_a_paper = |field: &str| field == "doc_number" || field.starts_with("reference_");
            let sure = |given: &str, value: &str| same_print(value, text) && (is_a_paper(given) || pairs.iter().any(|p| same_print(&p.value, value) && is_named(given, &p.label)));
            let a_paper_s_number = !is_a_paper(field) && by_label.iter().any(|(given, value)| is_a_paper(given) && sure(given, value));
            let is_a_ship = |field: &str| matches!(field, "vessel" | "voyage_number" | "flight_number");
            let is_a_place = matches!(field.as_str(), "pol" | "pod" | "place_receipt" | "place_delivery");
            // "Vessel/Flight" has two names, and no port among them; and a ship does not go to the port it leaves
            let a_ship_s_name = is_a_place && by_label.iter().any(|(given, value)| (is_a_ship(given) || matches!((given.as_str(), field.as_str()), ("pol", "pod") | ("pod", "pol"))) && sure(given, value));
            let asked = a_paper_s_number || a_ship_s_name || detect_field_format(field) == FieldFormat::Date || field == "valid_until" || matches!(part.as_str(), "origin" | "insurance") && detect_field_format(field) != FieldFormat::Numeric;
            let claims = by_label.iter().filter(|(given, value)| sure(given, value)).count();
            let of_two = !a_ship_s_name && pairs.iter().any(|p| same_print(&p.value, text) && first_name(&p.label) != p.label.trim());
            (asked && !by_label.contains_key(field) && !of_two && claims > 0 && page.lines().filter(|line| stands_in(line, text)).count() <= claims).then(|| field.clone())
        }).collect();
        for field in copied {
            emit_term(&format!("    🚫 [COPIED VALUE] {field}={} 는 라벨이 다른 칸에 준 값이고 이 쪽에 한 번만 인쇄되어 있어 받지 않습니다.", fields[&field]));
            fields.remove(&field);
        }
    }
}

/// An amount of money: with its currency, or with two digits behind the point
fn is_money(text: &str) -> bool {
    let decimals = text.trim().rsplit(['.', ',']).next().is_some_and(|rest| rest.len() == 2 && rest.chars().all(|c| c.is_ascii_digit())) && text.contains(['.', ',']);
    text.chars().any(|c| c.is_ascii_digit()) && (decimals || !currencies_beside_numbers(text).is_empty())
}

/// A number with its currency and nothing else: "EUR 2,500.00", "750,00 €"
fn is_only_money(text: &str) -> bool {
    text.split_whitespace().count() <= 2 && !currencies_beside_numbers(text).is_empty()
}

/// Whether the field holds an amount of money
fn of_money(field: &str) -> bool {
    !field.contains("weight") && !field.starts_with("reference_") && ["amount", "price", "charge", "premium", "fee", "tax", "insurance", "discount", "duty", "duti", "value", "balance", "credit", "debit", "loss", "cost"].iter().any(|part| field.contains(part))
        && !field.ends_with("_number") && !field.ends_with("_rate")
}

/// An amount with its currency is no weight and no number of an article. A rate has a currency too: "Exchange rate: KRW 1,350.50"
fn is_money_for_another(field: &str, value: &str) -> bool {
    is_only_money(value) && !of_money(field) && !field.ends_with("_rate")
}

/// Currencies that the app has no code for. They count here, so that "$1,250.00 CAD" is not read as US dollars.
const OTHER_CURRENCIES: [&str; 32] = [
    "AED", "AUD", "BRL", "CAD", "CHF", "CLP", "COP", "DKK", "EGP", "HKD", "HUF", "IDR", "ILS", "INR", "KWD", "MAD", "MXN", "MYR", "NOK", "NZD", "PHP", "PLN", "QAR", "RON", "SAR", "SEK", "SGD", "THB", "TRY", "TWD", "VND", "ZAR",
];

/// The code of a word or sign, also of a currency that the app does not know
fn currency_of(word: &str) -> Option<&'static str> {
    OTHER_CURRENCIES.into_iter().find(|code| *code == word).or_else(|| crate::utils::ai_utils::currency_code_of(word))
}

/// "Total USD" is the total, and "Freight (EUR)" the freight
fn without_currency(label: &str) -> String {
    label.split_whitespace().filter(|word| currency_of(word.trim_matches(|c: char| !c.is_alphanumeric())).is_none()).collect::<Vec<_>>().join(" ")
}

/// The currencies that stand beside a number: "EUR 12,500.00", "12.500,00 €", "1,200원"
fn currencies_beside_numbers(text: &str) -> std::collections::BTreeSet<&'static str> {
    let words: Vec<&str> = text.split_whitespace().map(|word| word.trim_matches(|c: char| matches!(c, '(' | ')' | ',' | ';' | ':' | '.'))).collect();
    let number = |word: &str| word.chars().any(|c| c.is_ascii_digit());
    let mut found = std::collections::BTreeSet::new();
    for (at, word) in words.iter().enumerate().filter(|(_, word)| number(word)) {
        let beside: Vec<&str> = [at.checked_sub(1), Some(at + 1)].into_iter().flatten().filter_map(|at| words.get(at)).filter(|word| !number(word)).filter_map(|word| currency_of(word)).collect();
        let glued: String = word.chars().filter(|c| !c.is_ascii_digit() && !matches!(c, '.' | ',' | '-' | '+' | '\'')).collect();
        if beside.is_empty() { found.extend(currency_of(&glued)); }
        found.extend(beside);
    }
    found
}

/// What the model read out of the table of goods, checked with the table: an amount with its currency is no number of an article, and the price of a line is not
/// that of a piece when the table prints the product of quantity and price ("10 | 750.00 | 7,500.00" had become 750 twice).
fn check_the_lines_of_goods(paper: &mut serde_json::Map<String, Value>, pug_lines: &[String], doc_lang: &str, emit_term: &(dyn Fn(&str) + Send + Sync)) {
    use crate::utils::canonical::{decimal_comma_lang, parse_number_run};
    let lines: Vec<&str> = pug_lines.iter().map(String::as_str).collect();
    let number = |text: &str| parse_number_run(text, decimal_comma_lang(doc_lang));
    let printed: Vec<f64> = crate::utils::ai_utils::collect_record_pairs(&lines).iter().filter(|pair| pair.under_header).filter_map(|pair| number(&pair.value)).collect();
    let read = |row: &serde_json::Map<String, Value>, field: &str| row.get(field).and_then(|v| v.as_f64().or_else(|| v.as_str().and_then(number)));
    let same = |a: f64, b: f64| (a - b).abs() < 0.005;
    for row in paper.get_mut("line_items").and_then(|v| v.as_array_mut()).into_iter().flatten().filter_map(|row| row.as_object_mut()) {
        row.retain(|field, value| !value.as_str().is_some_and(|text| is_money_for_another(field, text)));
        let (Some(count), price) = (read(row, "quantity").filter(|count| *count > 0.0), read(row, "unit_price")) else { continue };
        // The other way round, where the model lost the price of a piece: 500.00 for two is 250.00, and the table prints that
        let of_a_piece = read(row, "total_price").map(|said| said / count).filter(|piece| *piece > 0.0 && !same(count, 1.0) && printed.iter().any(|&cell| same(cell, *piece)));
        let Some(price) = price.or(of_a_piece) else { continue };
        if of_a_piece.is_some_and(|piece| same(piece, price)) && read(row, "unit_price").is_none() {
            row.insert("unit_price".to_string(), json!(price));
        }
        let (product, said) = (count * price, read(row, "total_price"));
        let wrong = said.is_none_or(|said| !same(said, product) && (same(said, price) || !printed.iter().any(|&cell| same(cell, said))));
        if product > 0.0 && wrong && printed.iter().any(|&cell| same(cell, product)) {
            emit_term(&format!("    🧮 [PRICE OF A LINE] {count} × {price} = {product} 이 표에 인쇄되어 있어 줄의 금액으로 적습니다. (읽은 값 {said:?})"));
            row.insert("total_price".to_string(), json!(product));
        }
    }
}

/// The one currency that a page prints beside its amounts. An English invoice in euros was saved in dollars, the currency of its language. What the model read is
/// kept if the page prints it anywhere: "Montant USD" is the name of a column, and "SAS au capital de 40 000 €" the foot of the same page. Says whether the
/// page prints the currency that the paper has now; if not, a later page may know better.
fn take_the_printed_currency(paper: &mut serde_json::Map<String, Value>, pug_lines: &[String], emit_term: &(dyn Fn(&str) + Send + Sync)) -> bool {
    let texts: Vec<String> = pug_lines.iter().map(|line| crate::utils::ai_utils::pug_line_parts(line).3).collect();
    let printed: std::collections::BTreeSet<&str> = texts.iter().flat_map(|text| currencies_beside_numbers(text)).collect();
    let Some(money) = paper.get_mut("financials").and_then(|v| v.as_object_mut()) else { return false };
    let said = money.get("currency").and_then(|v| v.as_str()).unwrap_or("").trim().to_string();
    let on_the_page = !said.is_empty() && texts.iter().any(|text| {
        let as_it_is = text.split(|c: char| !c.is_alphanumeric()).any(|word| word.eq_ignore_ascii_case(&said));
        as_it_is || currency_of(&said).is_some_and(|code| text.split(|c: char| c.is_whitespace() || c.is_ascii_digit() || matches!(c, '(' | ')' | ':' | '/' | '.' | ',')).any(|word| !word.is_empty() && currency_of(word) == Some(code)))
    });
    if on_the_page { return true }
    // The names of the amounts come before what stands beside a number: "Montant USD", and "40 000 €" in the foot of the page
    let lines: Vec<&str> = pug_lines.iter().map(String::as_str).collect();
    let of_an_amount = |value: &str| value.chars().any(|c| c.is_ascii_digit()) && !value.chars().any(char::is_alphabetic);
    let named: std::collections::BTreeSet<&str> = crate::utils::ai_utils::collect_record_pairs(&lines).iter().filter(|pair| of_an_amount(&pair.value)).flat_map(|pair| pair.label.split(|c: char| !c.is_alphanumeric()).filter(|word| word.len() == 3).filter_map(currency_of).collect::<Vec<_>>()).collect();
    if let [one] = (if named.is_empty() { &printed } else { &named }).iter().collect::<Vec<_>>()[..] {
        if currency_of(&said) != Some(*one) {
            emit_term(&format!("    💱 [PRINTED CURRENCY] 금액 옆에 인쇄된 통화는 {one} 하나입니다. (읽은 값 {said:?})"));
            money.insert("currency".to_string(), json!(one));
        }
    }
    money.get("currency").and_then(|v| v.as_str()).and_then(currency_of).is_some_and(|code| printed.contains(code) || named.contains(code))
}

/// A ship and its voyage are printed. Asked for them on an invoice without any, the model gave the word "Voyage" and the number of the invoice.
fn drop_an_invented_voyage(paper: &mut serde_json::Map<String, Value>, page: &str, emit_term: &(dyn Fn(&str) + Send + Sync)) {
    use crate::utils::ai_utils::lower_alnum;
    let own: Vec<String> = paper.get("header").and_then(|v| v.as_object()).into_iter().flatten().filter(|(field, _)| *field == "doc_number" || field.starts_with("reference_")).filter_map(|(_, v)| v.as_str()).map(lower_alnum).collect();
    let (page, Some(trip)) = (lower_alnum(page), paper.get_mut("logistics").and_then(|v| v.as_object_mut())) else { return };
    for field in ["vessel", "voyage_number", "flight_number"] {
        let said = trip.get(field).and_then(|v| v.as_str()).map(lower_alnum).unwrap_or_default();
        if !said.is_empty() && (!page.contains(&said) || own.contains(&said)) {
            emit_term(&format!("    🚫 [VOYAGE NOT PRINTED] {field}={} 는 이 쪽에 배나 항차로 인쇄된 값이 아니라 받지 않습니다.", trip[field]));
            trip.remove(field);
        }
    }
}

/// A ship is no company, though the model named one with its port among the parties of a certificate: "STELLA DEL TIRRENO V.330E, Genova, Italia".
fn drop_a_ship_among_the_parties(paper: &mut serde_json::Map<String, Value>, by_label: &std::collections::HashMap<String, String>, emit_term: &(dyn Fn(&str) + Send + Sync)) {
    let sails = |name: &str| by_label.iter().any(|(given, value)| matches!(given.as_str(), "vessel" | "voyage_number" | "flight_number" | "means_of_conveyance" | "pol" | "pod") && same_print(value, name));
    if let Some(rows) = paper.get_mut("other_parties").and_then(|v| v.as_array_mut()) {
        rows.retain(|row| {
            let ship = row.get("party_name").and_then(|v| v.as_str()).filter(|name| !name.trim().is_empty() && sails(name));
            ship.inspect(|name| emit_term(&format!("    🚫 [NO PARTY] {name:?} 는 배나 항구로 인쇄된 이름이라 당사자로 받지 않습니다."))).is_none()
        });
    }
}

/// Goods are exported from the seller's side and go to the buyer's. Asked for the country of export, which the invoice does not name, the model gave the one of
/// the buyer. A country that stands only on the other side is not taken.
fn drop_a_country_of_the_other_side(paper: &mut serde_json::Map<String, Value>, by_label: &std::collections::HashMap<String, String>, emit_term: &(dyn Fn(&str) + Send + Sync)) {
    let text = |part: &str, field: &str| paper.get(part).and_then(|v| v.get(field)).and_then(|v| v.as_str()).map(crate::utils::ai_utils::lower_alnum).unwrap_or_default();
    let (seller, buyer) = (text("parties", "sender_address") + &text("logistics", "pol"), text("parties", "recipient_address") + &text("logistics", "pod"));
    let elsewhere = [("country_of_export", &seller, &buyer), ("country_of_destination", &buyer, &seller)].into_iter().filter(|(field, own, other)| {
        let said = text("logistics", field);
        said.chars().count() > 1 && !by_label.contains_key(*field) && other.contains(&said) && !own.contains(&said)
    });
    for (field, _, _) in elsewhere.collect::<Vec<_>>() {
        if let Some(said) = paper.get_mut("logistics").and_then(|v| v.as_object_mut()).and_then(|trip| trip.remove(field)) {
            emit_term(&format!("    🚫 [COUNTRY OF THE OTHER SIDE] {field}={said} 는 상대편의 주소와 항구에만 인쇄된 나라라 받지 않습니다."));
        }
    }
}

fn is_an_invoice(doc_type: &str) -> bool {
    matches!(doc_type, "CI" | "PI" | "TI" | "FI" | "CINV" | "CSI")
}

/// "Spett.le Elm S.r.l.", "株式会社ひなた工房 御中": a company that a letter is addressed to
fn is_addressed(text: &str) -> bool {
    const TO: [&str; 14] = ["spett.le", "spettabile", "messrs", "messrs.", "m/s", "to", "an", "attn", "attn.", "à", "a", "firma", "kunde", "aan"];
    let first = text.split_whitespace().next().unwrap_or_default().trim_end_matches(':').to_lowercase();
    TO.contains(&first.as_str()) || ["御中", "様", "귀중", "귀하", "台启"].iter().any(|end| text.trim().ends_with(end))
}

/// Who writes an invoice or a packing list stands at its head, often without a label: "Oak Ltd." and "1 Dock Road, Felixstowe" above "INVOICE". The model left the
/// seller out or gave his address to the buyer. Only where one company alone stands above the first label, under no heading, and nobody is the seller yet.
fn take_the_seller_of_the_letterhead(paper: &mut serde_json::Map<String, Value>, pug_lines: &[String], pairs: &[crate::utils::ai_utils::DetailPair], doc_type: &str, doc_lang: &str, by_label: &std::collections::HashMap<String, String>, emit_term: &(dyn Fn(&str) + Send + Sync)) {
    use crate::utils::ai_utils::{lower_alnum, pug_line_parts};
    if !(is_an_invoice(doc_type) || doc_type == "PL") || by_label.contains_key("sender_name") { return }
    let rows = rows_of_cells(&pug_lines.iter().map(String::as_str).collect::<Vec<_>>()); // every line of a paper is a table of its own, so only rows of several cells tell
    let first_label = pairs.iter().map(|pair| pair.label_line.min(pair.cell_start)).min().unwrap_or(pug_lines.len());
    let head: Vec<String> = pug_lines.iter().zip(&rows).take(first_label).take_while(|(_, row)| row.is_none()).map(|(line, _)| pug_line_parts(line).3.trim().to_string()).filter(|text| !text.is_empty()).collect();
    let companies: Vec<usize> = (0..head.len()).filter(|&at| has_a_legal_form(&head[at])).collect();
    let [at] = companies[..] else { return };
    let headed = at > 0 && (head[at - 1].ends_with([':', '：']) || is_a_role(&head[at - 1], doc_lang, doc_type) || HEADS_THE_BUYER.contains(&head[at - 1].to_lowercase().as_str()) || HEADS_THE_GOODS_WAY.contains(&head[at - 1].to_lowercase().as_str()));
    let company = lower_alnum(&head[at]);
    let said = |paper: &serde_json::Map<String, Value>, field: &str| paper.get("parties").and_then(|v| v.get(field)).and_then(|v| v.as_str()).map(lower_alnum).unwrap_or_default();
    let (seller, buyer) = (said(paper, "sender_name"), by_label.get("recipient_name").map(|name| lower_alnum(name)).unwrap_or_else(|| said(paper, "recipient_name")));
    // Without a buyer who is another company the one at the head may be he: the window of an envelope
    if headed || is_addressed(&head[at]) || !(seller.is_empty() || seller == company) || buyer.is_empty() || buyer.contains(&company) || company.contains(&buyer) { return }
    let home: Vec<&str> = head[at + 1..].iter().take(4).take_while(|text| is_a_line_of_an_address(text)).map(|text| text.trim_end_matches(',')).collect();
    let (street, home) = (home.first().map(|line| lower_alnum(line)).unwrap_or_default(), home.join(", "));
    let Some(parties) = paper.entry("parties").or_insert_with(|| json!({})).as_object_mut() else { return };
    if seller.is_empty() {
        emit_term(&format!("    🏢 [LETTERHEAD] 머리글에 라벨 없이 선 회사 {:?} 를 보내는 쪽으로 적습니다.", head[at]));
        parties.insert("sender_name".to_string(), json!(head[at]));
    }
    if home.is_empty() { return }
    let key = lower_alnum(&home);
    let is_home = |value: Option<&Value>| value.and_then(|v| v.as_str()).map(lower_alnum).is_some_and(|text| text.contains(&key) || text.chars().count() > 5 && text.chars().any(|c| c.is_ascii_digit()) && key.contains(&text)); // the town alone may be that of both
    if !by_label.contains_key("recipient_address") && is_home(parties.get("recipient_address")) { parties.remove("recipient_address"); }
    // What the model read may go on where these lines end ("Felixstowe", "United Kingdom"), and stays
    if !by_label.contains_key("sender_address") && !parties.get("sender_address").and_then(|v| v.as_str()).is_some_and(|said| lower_alnum(said).contains(&street) || key.contains(&lower_alnum(said)) && said.chars().any(|c| c.is_ascii_digit())) { parties.insert("sender_address".to_string(), json!(home)); }
    for row in paper.get_mut("other_parties").and_then(|v| v.as_array_mut()).into_iter().flatten().filter_map(|row| row.as_object_mut()) {
        if is_home(row.get("party_name")) { row.remove("party_name"); }
    }
}

/// "Oak Ltd." at the head of a paper and "Address: 1 Dock Rd" below it: the address is that company's, and nothing else says so. The model gave it to the buyer.
/// Only the first line below the company counts: below "Bill to: Elm GmbH" it is the buyer's.
fn give_a_letterhead_its_address(paper: &mut serde_json::Map<String, Value>, pairs: &[crate::utils::ai_utils::DetailPair], names: &std::collections::HashSet<String>, by_label: &std::collections::HashMap<String, String>, emit_term: &(dyn Fn(&str) + Send + Sync)) {
    use crate::utils::ai_utils::lower_alnum;
    let Some(parties) = paper.get_mut("parties").and_then(|v| v.as_object_mut()) else { return };
    let said = |parties: &serde_json::Map<String, Value>, field: &str| parties.get(field).and_then(|v| v.as_str()).map(lower_alnum).unwrap_or_default();
    for (side, other) in [("sender", "recipient"), ("recipient", "sender")] {
        let company = said(parties, &format!("{side}_name"));
        let below = pairs.iter().find(|p| !company.is_empty() && lower_alnum(&p.section) == company).filter(|p| is_own_name(&p.label, names));
        let (Some(line), own, theirs) = (below, format!("{side}_address"), format!("{other}_address")) else { continue };
        if by_label.contains_key(&own) || said(parties, &own) == lower_alnum(&line.value) { continue }
        emit_term(&format!("    🏠 [LETTERHEAD ADDRESS] '{}' 아래에 인쇄된 주소를 {own} 로 적습니다.", line.section));
        if !by_label.contains_key(&theirs) && said(parties, &theirs) == lower_alnum(&line.value) {
            parties.remove(&theirs);
        }
        parties.insert(own, json!(line.value.trim()));
    }
}

/// The unit of the packages is a word of the paper. Asked for it, the model gave back the example in the question ("CTN, PLT, PKG"): cartons, where the
/// paper prints pallets.
fn drop_an_invented_unit(paper: &mut serde_json::Map<String, Value>, page: &str, emit_term: &(dyn Fn(&str) + Send + Sync)) {
    use crate::utils::ai_utils::lower_alnum;
    let Some(cargo) = paper.get_mut("cargo").and_then(|v| v.as_object_mut()) else { return };
    let unit = cargo.get("package_unit").and_then(|v| v.as_str()).map(lower_alnum).unwrap_or_default();
    let of_words = cargo.get("package_unit").and_then(|v| v.as_str()).is_some_and(|unit| unit.trim().contains(char::is_whitespace)); // "wooden cases"
    let printed = if of_words { lower_alnum(page).contains(&unit) } else { page.split_whitespace().any(|word| lower_alnum(word).contains(&unit)) };
    if !unit.is_empty() && !printed {
        emit_term(&format!("    🚫 [PACKAGE UNIT NOT PRINTED] {} 는 이 쪽에 인쇄된 낱말이 아니라 받지 않습니다.", cargo["package_unit"]));
        cargo.remove("package_unit");
    }
}

/// The model reads "106.178,69" and writes 106.17869: the right digits with the point in another place. The printed number is taken for it.
fn take_the_printed_point(value: &mut Value, page: &str, doc_lang: &str) {
    use crate::utils::canonical::{decimal_comma_lang, kind_of, parse_number_run, CanonKind};
    fn walk(value: &mut Value, printed: &std::collections::HashMap<String, Vec<f64>>, numbers: &[f64]) {
        match value {
            Value::Array(rows) => rows.iter_mut().for_each(|row| walk(row, printed, numbers)),
            Value::Object(map) => {
                for (key, value) in map.iter_mut() {
                    let said = match &*value {
                        // 7500 is no 7500.0: with that nought it had the digits of "750.00", and the right price of a line became the price of a piece
                        Value::Number(number) if number.is_f64() => match number.as_f64().filter(|said| numbers.iter().all(|real| (real - said).abs() > 0.005)) {
                            Some(said) => said.to_string(),
                            None => continue,
                        },
                        Value::String(text) if text.contains('.') => text.trim().to_string(),
                        _ => { walk(value, printed, numbers); continue }
                    };
                    let digits: String = said.chars().filter(char::is_ascii_digit).collect();
                    let (Ok(number), Some(reals), true) = (said.parse::<f64>(), printed.get(&digits), matches!(kind_of(key), CanonKind::Numeric)) else { continue };
                    if reals.iter().all(|real| *real == reals[0] && (real - number).abs() > 0.005) {
                        println!("  🔢 [PRINTED POINT] {key} {number} 는 서류의 {} 와 점의 자리만 다릅니다. 인쇄된 수로 읽습니다.", reals[0]);
                        *value = json!(reals[0]);
                    }
                }
            }
            _ => {}
        }
    }
    let mut printed: std::collections::HashMap<String, Vec<f64>> = std::collections::HashMap::new();
    let mut numbers = Vec::new();
    for run in page.split(|c: char| !(c.is_ascii_digit() || matches!(c, '.' | ','))).map(|run| run.trim_matches(['.', ','])).filter(|run| !run.is_empty()) {
        let digits: String = run.chars().filter(char::is_ascii_digit).collect();
        let Some(real) = parse_number_run(run, decimal_comma_lang(doc_lang)) else { continue };
        numbers.push(real);
        if digits.len() >= 5 && run.contains(['.', ',']) {
            printed.entry(digits).or_default().push(real);
        }
    }
    walk(value, &printed, &numbers);
}

/// The number of another paper is no date, and neither is a place: "Cover commences 11 Jun 2026" had become the invoice an insurance policy refers to, and
/// "Deliver by: 30 June 2026" the place of delivery
/// ("PO-2026-08" is a number: its letters are no month)
fn is_a_date_for_a_number(field: &str, value: &str) -> bool {
    let is_time = |word: &str| crate::utils::ai_utils::month_from_name(word).is_some() || crate::utils::ai_utils::time_unit_exact(word).is_some() || word.chars().all(|c| "年月日年월일号號".contains(c));
    let of_letters = value.split(|c: char| !c.is_alphabetic()).filter(|word| !word.is_empty());
    let is_none = field.starts_with("reference_") || matches!(field, "pol" | "pod" | "place_receipt" | "place_delivery");
    is_none && crate::utils::ai_utils::has_date_shape(value) && of_letters.into_iter().all(is_time)
}

/// A sentence is nobody's name: the declaration of a certificate ("Certifica-se que as mercadorias…") lay next to the name of the one who signs it. And a volume
/// has a number: "Druh obalu: bedny" (kind of package: crates) became that of a container.
fn says_something_else(field: &str, value: &str) -> bool {
    let value = value.trim();
    match field {
        "signatory_name" => value.ends_with('。') || value.ends_with("니다.") || value.split(',').next().unwrap_or_default().split_whitespace().filter(|word| !matches!(*word, "de" | "del" | "la" | "las" | "los" | "da" | "dos" | "di" | "van" | "von" | "der" | "den" | "bin" | "بن" | "y" | "e")).count() > 6,
        "container_measurement" | "item_volume" | "volume" => !value.chars().any(char::is_numeric),
        _ => false,
    }
}

/// A name as it is compared: without case and signs, and with one sign for every way to write "number". The dictionary says "Artikel-Nr."
/// and "nº de modelo", the paper "Artikelnummer" and "número de modelo".
fn name_key(name: &str) -> String {
    const NUMBER: [&str; 13] = ["n", "no", "nr", "nº", "num", "nummer", "number", "numero", "número", "numéro", "č", "číslo", "رقم"];
    let lower = name.to_lowercase().replace(['#', '№'], " no "); // "Invoice #"
    let words = lower.split(|c: char| !c.is_alphanumeric()).filter(|word| !word.is_empty() && *word != "º");
    words.map(|word| match word.strip_suffix("nummer").or_else(|| word.strip_suffix("nr")) {
        _ if NUMBER.contains(&word) => "#".to_string(),
        Some(what) if what.chars().count() > 2 => format!("{what}#"),
        _ => word.to_string(),
    }).collect()
}

fn name_keys(names: &[String]) -> std::collections::HashSet<String> {
    names.iter().map(|name| name_key(name)).collect()
}

/// The label stands among the names of the field
fn is_own_name(label: &str, names: &std::collections::HashSet<String>) -> bool {
    names.contains(&name_key(label))
}

/// "Rechnung Nr.", "Faktura č.", "发票号码", "Invoice": the column of the number of an invoice or a bill, in a spelling that no dictionary has
fn numbers_this_paper(label: &str) -> bool {
    const PAPER: [&str; 20] = ["rechnung", "faktur", "factur", "fattur", "fatur", "invoice", "beleg", "doklad", "发票", "發票", "請求", "請求書", "インボイス", "송장", "인보이스", "提单", "提單", "船荷証券", "선하증권", "فاتورة"];
    let key = name_key(label);
    PAPER.iter().any(|word| key.contains(word)) && !["datum", "date", "日", "일자", "betrag", "amount", "total"].iter().any(|other| key.contains(other))
}

/// A label in two languages is each of them: "Rechnungs-Nr. / Invoice No.", "日期 Date". The whole comes first
fn parts_of_a_label(label: &str) -> Vec<String> {
    let mut parts = vec![label.trim().to_string()];
    let first = first_name(label);
    if first.len() < label.trim().len() {
        parts.push(first.to_string());
        parts.push(label.trim()[first.len()..].trim_start_matches(|c: char| !c.is_alphanumeric()).to_string());
    }
    let eastern = |c: char| c >= '\u{0600}';
    if label.chars().any(|c| c.is_alphabetic() && eastern(c)) && label.chars().any(|c| c.is_alphabetic() && !eastern(c)) {
        for side in [true, false] { parts.push(label.chars().map(|c| if c.is_alphabetic() && eastern(c) != side { ' ' } else { c }).collect::<String>().trim().to_string()) }
    }
    parts.retain(|part| part.chars().any(char::is_alphanumeric));
    parts
}

/// The same words as in a name, in whatever order: "Factura n.º" and "Nº factura" for "número de factura". Only for asking whether a column says anything
/// about the paper; which field it is, the label decides later.
fn is_named_in_any_order(label: &str, names: &std::collections::HashSet<String>) -> bool {
    const LINKS: [&str; 16] = ["", "de", "del", "dela", "della", "dell", "di", "da", "do", "du", "des", "of", "ofthe", "van", "vande", "der"];
    if is_own_name(label, names) { return true }
    let words: Vec<String> = label.split(|c: char| !c.is_alphanumeric()).filter(|word| !word.is_empty()).map(name_key).filter(|word| !word.is_empty() && !LINKS.contains(&word.as_str()) && !matches!(word.as_str(), "la" | "le" | "les" | "el" | "il" | "the" | "l" | "d")).collect();
    let [a, b] = &words[..] else { return false };
    LINKS.iter().any(|link| names.contains(&format!("{a}{link}{b}")) || names.contains(&format!("{b}{link}{a}")))
}

/// A label that is a name of one field, and of no other that could take the value, is that field's. By meaning alone "陸揚港" (port of
/// discharge) lies as near to the port of loading, and what is left open is asked of a small model, which mixed the two up.
fn field_of_own_name(label: &str, names: &[std::collections::HashSet<String>], could: impl Fn(usize) -> bool) -> Option<usize> {
    let mut owners = (0..names.len()).filter(|&f| could(f) && is_own_name(label, &names[f]));
    let owner = owners.next()?;
    owners.next().is_none().then_some(owner)
}

/// A label with two names ("선명 / 항차") is first of all the field that is named first. "B/L" and "L/C" are one name
fn first_name(label: &str) -> &str {
    let letters: Vec<char> = label.chars().collect();
    let cut = label.char_indices().enumerate().find(|&(i, (_, c))| matches!(c, '/' | '／' | '・' | '·' | '|') && !logis_schema::text::is_abbreviation_slash(&letters, i));
    cut.map_or(label, |(_, (at, _))| &label[..at]).trim()
}

/// What the number is called under which a company pays its taxes. The dictionary has it only together with whose it is ("partita IVA dell'esportatore"), but
/// in the block of a party it stands alone.
const TAX_NUMBER: [&str; 40] = [
    "VAT No.", "VAT number", "VAT ID", "VAT Reg. No.", "VAT registration number", "Tax ID", "Tax ID No.", "Tax No.", "Tax number", "TIN", "USt-IdNr.", "USt-ID", "Umsatzsteuer-ID", "Steuernummer", "NIF", "CIF", "RFC",
    "N° de TVA", "Numéro de TVA", "TVA intracommunautaire", "Partita IVA", "P. IVA", "Codice fiscale", "NIPC", "CNPJ", "Contribuinte", "DIČ", "Btw-nummer", "Btw-nr.", "الرقم الضريبي", "رقم التسجيل الضريبي",
    "登録番号", "税務番号", "사업자등록번호", "사업자번호", "납세자번호", "纳税人识别号", "税号", "统一社会信用代码", "税務登録番号",
];

/// Whether a line belongs to the field because it carries its name. What the dictionary lists under many fields are values: the kinds of paper
/// ("commercial invoice", "B/L"), the parts a company can play ("carrier"), units, currencies, ways to pay ("letter of credit"). A line
/// "B/L: HLCUHAM123456" gives the number of a bill and "Carrier: Maersk Line" a company. "Name" and "Address" are for the heading above them to decide,
/// the paper's own number for its code, and an "order reference" is rather the number of the order.
fn goes_by_name(field: &str) -> bool {
    use crate::utils::ai_utils::{detect_field_format, FieldFormat};
    let of_values = detect_field_format(field) == FieldFormat::Enum && field != "incoterms";
    !of_values && !matches!(field, "doc_type" | "party_role" | "party_name" | "party_address" | "item_package_type" | "doc_number" | "reference_number")
}

/// A field of the rows of a paper: of its goods or its containers
fn is_of_a_row(field: &str) -> bool {
    matches!(crate::logic::trade_field_category(field), "items" | "containers")
}

/// The label is a name of a field of the goods or containers, and of no other. They are numbered too: "Artikelnummer: SR20041" began like a
/// shipping request, so the invoice's second page became a paper of its own and its goods were lost. The number of a policy or of a
/// certificate is the paper's own ("رقم الوثيقة").
fn numbers_something_else(label: &str, fields: &[String], names: &[std::collections::HashSet<String>]) -> bool {
    if says_too_little(label) { return false }
    let mut owners = (0..names.len()).filter(|&f| is_own_name(label, &names[f])).peekable();
    owners.peek().is_some() && owners.all(|f| is_of_a_row(&fields[f]))
}

/// "Reference: CI-GB-2606-899" says that this is a number, and not whose. The dictionary has the word for goods only.
fn says_too_little(label: &str) -> bool {
    const REFERENCE: [&str; 13] = ["reference", "ref", "referenz", "référence", "réf", "referencia", "referência", "riferimento", "rif", "referentie", "المرجع", "参考号", "参照番号"];
    REFERENCE.contains(&name_key(label).trim_end_matches('#'))
}

/// "Netto" and "Brutto" alone are words of weights and of money: "Brutto: 1.785,00 EUR"
fn is_net_or_gross(label: &str) -> bool {
    matches!(name_key(label).as_str(), "netto" | "brutto" | "net" | "gross" | "neto" | "bruto" | "lordo" | "líquido" | "brut" | "صافي" | "إجمالي")
}

/// The text gives a unit of weight, behind a label ("Brutto (kg)") or a value ("900 kg")
fn in_kilograms(text: &str) -> bool {
    const UNITS: [&str; 13] = ["kg", "kgs", "lb", "lbs", "mt", "t", "ton", "tons", "tonnes", "公斤", "千克", "吨", "톤"];
    let unit: String = text.to_lowercase().chars().filter(|c| c.is_alphabetic()).collect();
    UNITS.contains(&unit.as_str())
}

/// A label without what stands in brackets behind it: "Poids brut (kg)"
fn without_unit(label: &str) -> &str {
    let label = label.trim();
    if !label.ends_with([')', '）']) { return label }
    label.rfind(['(', '（']).map_or(label, |at| label[..at].trim())
}

/// What a total is the total of: "Nettogewicht gesamt" and "총순중량" without the word for it. Scripts without spaces have it at either end.
fn without_total(label: &str) -> Vec<String> {
    let lower = label.to_lowercase();
    let words: Vec<&str> = lower.split_whitespace().collect();
    let mut out: Vec<String> = Vec::new();
    for marker in crate::model::merge::AGGREGATE_LABEL_MARKERS.split(',').map(|marker| marker.trim().to_lowercase()).filter(|marker| !marker.is_empty()) {
        let said: Vec<&str> = marker.split(' ').collect();
        let at = words.windows(said.len()).position(|part| part == said.as_slice());
        let rest = match at {
            Some(at) => Some([&words[..at], &words[at + said.len()..]].concat().join(" ")),
            None if marker.chars().all(|c| c >= '\u{2E80}') => lower.strip_prefix(marker.as_str()).or_else(|| lower.strip_suffix(marker.as_str())).map(|rest| rest.trim().to_string()),
            None => None,
        };
        out.extend(rest.filter(|rest| !rest.is_empty()));
    }
    out
}

/// The field whose name a line carries, also with a unit behind it, with a second name, or as a total. Fields of a row and of the whole paper
/// share names ("Gross weight"): in a row it is the row's, outside the paper's own comes first, and a total is never that of a row. Left to
/// their distance in meaning, the two tied, and the weight of the shipment was lost in five languages.
fn own_field(label: &str, value: &str, fields: &[String], names: &[std::collections::HashSet<String>], in_a_row: bool, could: impl Fn(usize) -> bool) -> Option<usize> {
    let (label, bare) = (label.trim(), without_unit(label));
    if !in_a_row && says_too_little(label) { return None }
    let of_weight = in_kilograms(&label[bare.len()..]) || in_kilograms(value);
    if !of_weight && (is_net_or_gross(bare) || without_total(bare).iter().any(|rest| is_net_or_gross(rest))) { return None }
    // Below the goods "Gesamtpreis" and "Total price" are the sum of the paper, though the dictionary has them for a line of the goods
    let of_the_paper = !in_a_row && crate::model::merge::label_has_aggregate_marker(label);
    let bare_of_money = without_currency(bare);
    let plain = [label, bare, first_name(label), bare_of_money.as_str()].into_iter().find_map(|name| {
        let own = field_of_own_name(name, names, |f| could(f) && is_of_a_row(&fields[f]) == in_a_row);
        own.or_else(|| if of_the_paper { None } else { field_of_own_name(name, names, &could) })
    });
    let of_a_total = || without_total(bare).iter().find_map(|name| field_of_own_name(name, names, |f| could(f) && !is_of_a_row(&fields[f])));
    plain.or_else(|| if in_a_row { None } else { of_a_total() }).filter(|&f| goes_by_name(&fields[f]))
}

/// The label is a name of a field that never holds the number of a paper: "Flight No.: CI 5061" is no invoice
fn names_no_paper(label: &str, fields: &[String], names: &[std::collections::HashSet<String>]) -> bool {
    const NO_PAPER: [&str; 14] = ["flight_number", "voyage_number", "vessel", "means_of_conveyance", "container_number", "seal_number", "account_number", "swift_code", "marks_numbers", "party_address",
        "sender_address", "recipient_address", "country_of_manufacture", "party_contact"];
    if says_too_little(label) { return false }
    let mut owners = (0..names.len()).filter(|&f| is_own_name(label, &names[f]) || is_own_name(first_name(label), &names[f])).peekable();
    owners.peek().is_some() && owners.all(|f| is_of_a_row(&fields[f]) || NO_PAPER.contains(&fields[f].as_str()))
}

/// A part that a company plays in a trade, by the dictionary: "Carrier", "Versicherer". Not the words for the field itself ("Party role", "구분").
fn is_a_role(label: &str, doc_lang: &str, doc_type: &str) -> bool {
    const FIELD: [&str; 5] = ["role", "역할", "구분", "당사자", "관계자"];
    let (label, mut said) = (name_key(label), ["en", doc_lang].into_iter().flat_map(|lang| { let (names, weights) = crate::utils::ai_utils::label_phrase_bank(lang, doc_type, "party_role"); names.into_iter().zip(weights) }));
    !FIELD.contains(&label.as_str()) && said.any(|(name, weight)| weight < 1.0 && name_key(&name) == label)
}

/// Letters that can be a name: neither an amount nor a date, and no whole sentence
fn names_a_company(text: &str) -> bool {
    use crate::utils::ai_utils::{has_date_shape, value_matches_format, FieldFormat};
    value_matches_format(FieldFormat::Text, text) && !value_matches_format(FieldFormat::Numeric, text) && !is_money(text) && !has_date_shape(text) && text.chars().count() <= 80
}

/// The name of a company with its legal form: "Oak Ltd.", "Corcho Norte S.L.", "株式会社ひなた工房"
fn has_a_legal_form(text: &str) -> bool {
    const FORMS: [&str; 36] = [
        "ltd", "limited", "inc", "llc", "corp", "corporation", "co", "plc", "gmbh", "ag", "kg", "ohg", "ug", "sarl", "sas", "sasu", "eurl", "sa", "sl", "slu", "srl", "spa", "snc", "lda", "ltda", "bv", "nv", "vof", "sro", "as", "pty", "pte", "llp", "kft", "ab", "oy",
    ];
    const EASTERN: [&str; 9] = ["株式会社", "有限会社", "合同会社", "有限公司", "주식회사", "(주)", "㈜", "유한회사", "شركة"];
    let last = text.trim().trim_end_matches([',', '.']).split_whitespace().last().unwrap_or_default();
    let form: String = last.chars().filter(|c| c.is_alphanumeric()).flat_map(char::to_lowercase).collect();
    // "s.r.o." is cut into three by its blanks in Czech papers: "Novák s. r. o."
    let spaced = text.to_lowercase().replace([' ', '.', ','], "").ends_with("sro");
    names_a_company(text) && text.split_whitespace().count() > 1 && (FORMS.contains(&form.as_str()) || spaced) || names_a_company(text) && EASTERN.iter().any(|form| text.contains(form))
}

/// A company is no place, and an address nobody's name. Asked for what a paper does not say, the model wrote the buyer into the port of loading, a line of the
/// seller's address into the port of discharge, and among the other parties the address of a side as a company whose address is its name. What a label gave stays.
fn keep_names_and_places_apart(paper: &mut serde_json::Map<String, Value>, pug_lines: &[String], by_label: &std::collections::HashMap<String, String>, emit_term: &(dyn Fn(&str) + Send + Sync)) {
    use crate::utils::ai_utils::{lower_alnum, pug_line_parts};
    let texts: Vec<String> = pug_lines.iter().map(|line| lower_alnum(&pug_line_parts(line).3)).filter(|text| !text.is_empty()).collect();
    let (title, page) = (texts.first().cloned().unwrap_or_default(), texts.concat());
    let said = |part: Option<&Value>, field: &str| part.and_then(|v| v.get(field)).and_then(|v| v.as_str()).map(lower_alnum).filter(|text| text.chars().count() > 3);
    let sides = ["sender", "recipient"];
    let names: Vec<String> = sides.iter().filter_map(|side| said(paper.get("parties"), &format!("{side}_name"))).collect();
    let others: Vec<String> = paper.get("other_parties").and_then(|v| v.as_array()).into_iter().flatten().filter_map(|row| said(Some(row), "party_name")).collect();
    let is_a_party = |text: &str| { let parts: Vec<String> = text.split(',').map(lower_alnum).filter(|part| !part.is_empty()).collect(); !parts.is_empty() && parts.iter().all(|part| names.contains(part) || others.contains(part)) };
    let mut wrong: Vec<(&str, String)> = Vec::new();
    for side in sides {
        let home = format!("{side}_address");
        if !by_label.contains_key(&home) && paper.get("parties").and_then(|v| v.get(&home)).and_then(|v| v.as_str()).is_some_and(is_a_party) { wrong.push(("parties", home)); }
    }
    let homes: Vec<String> = sides.iter().map(|side| format!("{side}_address")).filter(|home| !wrong.iter().any(|(_, field)| field == home)).filter_map(|home| said(paper.get("parties"), &home)).collect();
    // A line of the address of a side, by its number; a town may be the port and the home of both, and goods may well go to the door of the buyer
    let is_at_home = |text: &str| text.chars().any(|c| c.is_ascii_digit()) && homes.iter().any(|home| home.contains(&lower_alnum(text)));
    let ships: Vec<String> = ["vessel", "means_of_conveyance", "voyage_number", "flight_number"].iter().filter_map(|field| said(paper.get("logistics"), field).or_else(|| by_label.get(*field).map(|text| lower_alnum(text)))).filter(|text| text.chars().count() > 3).collect();
    let issued = by_label.get("issue_date").and_then(|_| paper.get("header")?.get("issue_date")?.as_str()).unwrap_or("").to_string();
    for (part, field) in [("logistics", "pol"), ("logistics", "pod"), ("logistics", "place_receipt"), ("logistics", "place_delivery"), ("logistics", "departure_date"), ("logistics", "arrival_date"), ("logistics", "means_of_conveyance"),
        ("financials", "valid_until"), ("conditions", "expiry_date"), ("header", "expiry_date")] {
        let Some(text) = paper.get(part).and_then(|v| v.get(field)).and_then(|v| v.as_str()).filter(|text| !text.trim().is_empty() && !by_label.contains_key(field)) else { continue };
        let elsewhere = match field {
            "pol" | "pod" => is_a_party(text) || is_at_home(text),
            "place_receipt" | "place_delivery" => is_a_party(text),
            // A day may be printed in many ways ("7月31日", "on or about 15 June"); the ship and its voyage are none of them
            "departure_date" | "arrival_date" => !text.chars().any(char::is_numeric) || ships.iter().any(|ship| ship.contains(&lower_alnum(text)) || lower_alnum(text).contains(ship.as_str())),
            "means_of_conveyance" => lower_alnum(text) == title,
            _ => issued == text, // the day of issue once more
        };
        if elsewhere { wrong.push((part, field.to_string())); }
    }
    for (part, field) in wrong {
        if let Some(gone) = paper.get_mut(part).and_then(|v| v.as_object_mut()).and_then(|part| part.remove(&field)) {
            emit_term(&format!("    🚫 [SAID ELSEWHERE] {field}={gone} 는 다른 것으로 인쇄된 값이라 받지 않습니다."));
        }
    }
    let Some(rows) = paper.get_mut("other_parties").and_then(|v| v.as_array_mut()) else { return };
    rows.retain_mut(|row| {
        let Some(row) = row.as_object_mut() else { return true };
        let key = |row: &serde_json::Map<String, Value>, field: &str| row.get(field).and_then(|v| v.as_str()).map(lower_alnum).unwrap_or_default();
        let (a_home, a_name) = (homes.contains(&key(row, "party_name")), names.contains(&key(row, "party_address")));
        if a_home { row.remove("party_name"); }
        if a_name { row.remove("party_address"); }
        // "Corcho Norte S.L. (address block, no signatory name printed next to it)": the name is printed, and what the model says about it is not
        let name = row.get("party_name").and_then(|v| v.as_str()).unwrap_or("").trim().to_string();
        if let Some((printed, remark)) = name.split_once(" (").filter(|_| !page.contains(&lower_alnum(&name))) {
            if !printed.trim().is_empty() && page.contains(&lower_alnum(printed)) && !page.contains(&lower_alnum(remark)) { row.insert("party_name".to_string(), json!(printed.trim())); }
        }
        // A role alone says nothing, and here it was that of a row which had mixed up a side
        !((a_home || a_name) && ["party_name", "party_address", "party_contact", "signatory_name"].iter().all(|field| key(row, field).is_empty()))
    });
}

/// The number of the note that came with the goods is one that the paper refers to. It takes the place only if no reference of the paper's own stands there, and
/// only as a number: "Delivery note: 1 original, 2 copies" is in the list of what is enclosed.
fn take_the_note_of_delivery(paper: &mut serde_json::Map<String, Value>, pairs: &[crate::utils::ai_utils::DetailPair], emit_term: &(dyn Fn(&str) + Send + Sync)) {
    const NOTE: [&str; 22] = ["delivery note", "delivery note no", "lieferschein", "lieferschein nr", "lieferscheinnummer", "albarán", "número de albarán", "bon de livraison", "n° de bon de livraison", "ddt", "numero ddt", "bolla di consegna", "guia de remessa", "número da guia de remessa",
        "pakbon", "pakbonnummer", "dodací list", "číslo dodacího listu", "納品書番号", "送货单号", "납품서 번호", "رقم إشعار التسليم"];
    let notes: std::collections::BTreeSet<&str> = pairs.iter().filter(|pair| NOTE.iter().any(|name| name_key(name) == name_key(&pair.label))).filter_map(|pair| one_number(&pair.value)).collect();
    let Some(header) = paper.entry("header").or_insert_with(|| json!({})).as_object_mut() else { return };
    let stands = |field: &str| header.get(field).is_some_and(|value| !is_empty_value(value));
    let own = header.get("doc_number").and_then(|v| v.as_str()).map(crate::utils::ai_utils::lower_alnum).unwrap_or_default();
    let notes: Vec<&str> = notes.into_iter().filter(|note| crate::utils::ai_utils::lower_alnum(note) != own).collect();
    if let (&[note], false) = (&notes.into_iter().collect::<Vec<_>>()[..], ["reference_number", "reference_do", "reference_pod"].into_iter().any(stands)) {
        emit_term(&format!("    📎 [DELIVERY NOTE] 납품서 번호 {note:?} 를 참조 번호로 적습니다."));
        header.insert("reference_number".to_string(), json!(note));
    }
}

/// "For and on behalf of Oak Ltd.": what follows is signed for that company. "Signed for the Carrier" names none, and the line below it may be the carrier
fn is_signed_for(text: &str) -> bool {
    const FOR: [&str; 18] = ["for and on behalf of", "signed for and on behalf of", "signed for", "signed on behalf of", "im namen und auftrag von", "im namen von", "im auftrag von", "en nombre de", "en nombre y representación de", "pour le compte de", "au nom de", "per conto di", "in nome e per conto di",
        "em nome de", "namens", "jménem", "za společnost", "代表"];
    let text = text.trim();
    FOR.iter().any(|phrase| text.to_lowercase().starts_with(phrase) && text.char_indices().nth(phrase.chars().count()).is_some_and(|(at, _)| has_a_legal_form(&text[at..])))
}

/// The name below "For and on behalf of Oak Ltd.", without a label: the paper does not call him anything
fn take_who_signs_for_a_company(paper: &mut serde_json::Map<String, Value>, pug_lines: &[String], pairs: &[crate::utils::ai_utils::DetailPair], emit_term: &(dyn Fn(&str) + Send + Sync)) {
    const NO_NAME: [&str; 52] = ["sign", "unterschrift", "firma", "handtekening", "podpis", "assin", "stamp", "stempel", "razítko", "cachet", "timbro", "sello", "carimbo", "manager", "director", "directeur", "direttore", "leiter", "geschäftsführer", "gérant", "officer", "department", "abteilung",
        "date", "datum", "company", "authori", "represent", "agent", "president", "carrier", "accept", "bank", "detail", "terms", "page", "original", "bevollmächtigt", "représentant", "rappresentant", "vertret", "thank", "please", "total", "conditions", "receiv", "approv", "prepared", "seite", "master", "shipper", "copy"];
    let texts: Vec<(usize, String)> = pug_lines.iter().enumerate().map(|(at, line)| (at, crate::utils::ai_utils::pug_line_parts(line).3.trim().to_string())).filter(|(_, text)| !text.is_empty()).collect();
    let rows = rows_of_cells(&pug_lines.iter().map(String::as_str).collect::<Vec<_>>());
    let taken = |at: usize| rows[at].is_some() || pairs.iter().any(|pair| (pair.cell_start..=pair.cell_end).contains(&at) || pair.label_line == at);
    let a_person = |text: &str| {
        let lower = text.to_lowercase();
        (2..=4).contains(&text.split_whitespace().count()) && text.split_whitespace().all(|word| word.chars().next().is_some_and(char::is_uppercase)) && !text.chars().any(|c| c.is_numeric() || matches!(c, ':' | '：' | '_' | ',')) && !has_a_legal_form(text) && !NO_NAME.iter().any(|word| lower.contains(word))
    };
    let Some(signer) = texts.windows(2).find(|two| is_signed_for(&two[0].1) && !taken(two[0].0) && !taken(two[1].0) && a_person(&two[1].1)).map(|two| two[1].1.clone()) else { return };
    let Some(rows) = paper.entry("other_parties").or_insert_with(|| json!([])).as_array_mut() else { return };
    let key = crate::utils::ai_utils::lower_alnum(&signer);
    let is_he = |row: &Value| row.get("party_name").and_then(|v| v.as_str()).map(crate::utils::ai_utils::lower_alnum).as_ref() == Some(&key);
    let has = |row: &Value, field: &str| row.get(field).is_some_and(|value| !is_empty_value(value));
    // Somebody signed already, or the name is that of a party with a part and an address of its own
    if rows.iter().any(|row| has(row, "signatory_name") || is_he(row) && (has(row, "party_role") || has(row, "party_address"))) { return }
    emit_term(&format!("    ✒️ [WHO SIGNS] 회사를 대신해 서명한 {signer:?} 를 서명한 사람으로 적습니다."));
    rows.retain(|row| !is_he(row));
    rows.push(json!({ "signatory_name": signer }));
}

/// Who signs is no company in the trade. "Name: John Smith" stands under "For and on behalf of Oak Ltd." or under the line for the signature, and the model
/// listed Smith among the parties. He is the one who signed.
fn who_signs_is_no_party(paper: &mut serde_json::Map<String, Value>, pairs: &[crate::utils::ai_utils::DetailPair], names: &std::collections::HashSet<String>, emit_term: &(dyn Fn(&str) + Send + Sync)) {
    use crate::utils::ai_utils::lower_alnum;
    let sides: Vec<String> = ["sender_name", "recipient_name"].iter().filter_map(|side| paper.get("parties")?.get(side)?.as_str()).map(lower_alnum).filter(|name| name.chars().count() > 3).collect();
    let signs = |section: &str| { let key = lower_alnum(section); key.is_empty() && section.contains("__") || is_signed_for(section) || sides.iter().any(|side| key.contains(side.as_str())) };
    let signers: Vec<&str> = pairs.iter().filter(|p| !p.section.trim().is_empty() && is_own_name(&p.label, names) && signs(&p.section) && !has_a_legal_form(&p.value)).map(|p| p.value.trim()).collect();
    let Some(rows) = paper.get_mut("other_parties").and_then(|v| v.as_array_mut()) else { return };
    for row in rows.iter_mut().filter_map(|row| row.as_object_mut()) {
        let said = row.get("party_name").and_then(|v| v.as_str()).map(lower_alnum).unwrap_or_default();
        if let Some(signer) = signers.iter().find(|signer| lower_alnum(signer) == said && !said.is_empty()) {
            emit_term(&format!("    ✒️ [WHO SIGNS] {signer:?} 는 서명한 사람이라 당사자의 회사로 받지 않습니다."));
            ["party_name", "party_address", "party_role"].iter().for_each(|field| { row.remove(*field); });
            row.insert("signatory_name".to_string(), json!(signer));
        }
    }
}

/// How much the name of its own lifts a field above the others. More than the widest noise margin (0.042) that was seen.
const OWN_NAME: f32 = 0.1;

/// Of every line, the table it stands in, by the line where that begins
fn tables_of(pug_lines: &[String]) -> Vec<Option<usize>> {
    let mut open: Vec<(usize, usize)> = Vec::new();
    pug_lines.iter().enumerate().map(|(at, line)| {
        let depth = line.len() - line.trim_start().len();
        open.retain(|(table, _)| *table < depth);
        if crate::utils::ai_utils::pug_line_parts(line).1 == "table" { open.push((depth, at)) }
        open.last().map(|(_, table)| *table)
    }).collect()
}

/// `cells`: lines of tables with column names. Nothing in such a table heads what stands outside it: with the last price or a column for their heading,
/// "VAT", "Total" and "Payable until" went to the goods or nowhere.
fn recover_pair_sections(anchors: &[(usize, usize)], cells: &[usize], pug_lines: &[String]) -> Vec<String> {
    let tables = tables_of(pug_lines);
    let of_goods: std::collections::HashSet<usize> = cells.iter().filter_map(|&line| tables.get(line).copied().flatten()).collect();
    let mut consumed: std::collections::HashSet<usize> = std::collections::HashSet::new();
    for (label_line, primary_line) in anchors.iter() {
        consumed.insert(*label_line);
        consumed.insert(*primary_line);
    }
    let mut out: Vec<String> = Vec::with_capacity(anchors.len());
    for (label_line, _) in anchors.iter() {
        let li = (*label_line).min(pug_lines.len().saturating_sub(1));
        let mut sec = String::new();
        let mut i = li;
        while i > 0 {
            i -= 1;
            if consumed.contains(&i) { continue; }
            if pug_lines[i].trim().is_empty() { continue; }
            if tables[i].is_some_and(|table| of_goods.contains(&table) && tables[li] != Some(table)) { continue; }
            let (_, tag, _, txt) = crate::utils::ai_utils::pug_line_parts(&pug_lines[i]);
            if matches!(
                tag.as_str(),
                "table" | "thead" | "tbody" | "tfoot" | "tr" | "colgroup" | "col"
            ) {
                continue;
            }
            let t = txt.trim().trim_end_matches(':').trim().to_string();
            // "7.500,00" and "10.06.2026" head nothing; "1." may count a row
            let a_number = !t.chars().any(char::is_alphabetic) && t.chars().filter(char::is_ascii_digit).count() > 3;
            if t.chars().count() < 2 || a_number { continue; }
            sec = t;
            break;
        }
        out.push(sec);
    }
    out
}
fn prune_absent_keys(
    v: &mut Value,
    absent: &std::collections::HashSet<String>,
    dropped: &mut Vec<String>,
) {
    match v {
        Value::Object(map) => {
            let ks: Vec<String> = logis_schema::json_order::sorted_keys(map).cloned().collect();
            for k in ks {
                if absent.contains(&k) {
                    let was_filled = map.get(&k).map(|v| match v {
                        Value::Null => false,
                        Value::String(s) => !crate::model::merge::is_schema_echo(s),
                        Value::Array(a) => !a.is_empty(),
                        Value::Object(o) => !o.is_empty(),
                        _ => true,
                    }).unwrap_or(false);
                    map.remove(&k);
                    if was_filled && !dropped.iter().any(|e| e == &k) { dropped.push(k); }
                    continue;
                }
                if let Some(child) = map.get_mut(&k) {
                    if child.is_object() || child.is_array() {
                        prune_absent_keys(child, absent, dropped);
                    }
                }
            }
        }
        Value::Array(arr) => {
            for it in arr.iter_mut() {
                prune_absent_keys(it, absent, dropped);
            }
        }
        _ => {}
    }
}
fn merge_trading_page_map(
    target: &mut serde_json::Map<String, Value>,
    source: &serde_json::Map<String, Value>,
) {
    fn is_empty_val(v: &Value) -> bool {
        match v {
            Value::Null => true,
            Value::String(s) => crate::model::merge::is_schema_echo(s),
            Value::Array(a) => a.is_empty(),
            // 품목이 없는 쪽에 품목을 물으면 모델은 칸이 모두 빈 행을 하나 냅니다. 그것은 품목이 아닙니다
            Value::Object(o) => logis_schema::json_order::sorted_values(o).all(is_empty_val),
            _ => false,
        }
    }

    // 🌟 [ROW FRAGMENT MERGE] 축이 겹치지 않는 인접 조각 행을 한 행으로 접습니다.
    //
    //  ── 실측 사고 (SA-2026-0828) ──
    //   line_items: [
    //     { "description": "Cotton T-Shirts ..." },      ← 설명만 있는 행
    //     { "quantity": 1 }                              ← 수치만 있는 행
    //   ]
    //   PLINKO 가 arr[0] 에 한 축을 넣고, 그 뒤 LLM 이 다른 축만 담은 배열을 돌려주면
    //   merge_json_manual 이 그것을 원소로 '추가' 하기 때문에 한 품목이 두 행이 됩니다.
    //
    //  ── 판정 규칙 (전부 구조) ──
    //   R1 두 행이 함께 가진 축의 값은 모두 같아야 합니다.
    //      (같은 축에 다른 값을 갖고 있으면 서로 다른 품목이므로 절대 합치지 않습니다)
    //   R2 두 행 모두 '행 정체성 축'(description / item_code / container_number)을
    //      동시에 갖고 있으면 합치지 않습니다. 정체성이 둘이면 품목도 둘입니다.
    //   R3 인접한 행끼리만 봅니다. 표의 행 순서가 곧 품목 순서이기 때문입니다.
    fn row_identity_keys() -> [&'static str; 4] {
        ["description", "item_code", "container_number", "charge_code"]
    }
    fn filled_keys(v: &Value) -> Vec<String> {
        match v.as_object() {
            Some(o) => o
                .iter()
                .filter(|(_, val)| !is_empty_val(val))
                .map(|(k, _)| k.clone())
                .collect(),
            None => Vec::new(),
        }
    }
    fn lower_alnum_of(value: &Value) -> String {
        crate::utils::ai_utils::trade_title_key(&value.as_str().map_or_else(|| value.to_string(), str::to_string))
    }
    fn try_fold_fragment_rows(arr: &mut Vec<Value>) -> usize {
        if arr.len() < 2 { return 0; }
        let ident = row_identity_keys();
        let mut folded = 0usize;
        let mut i = 0usize;
        while i + 1 < arr.len() {
            let a_keys = filled_keys(&arr[i]);
            let b_keys = filled_keys(&arr[i + 1]);
            if a_keys.is_empty() || b_keys.is_empty() { i += 1; continue; }
            // 같은 축에 같은 값이면 같은 품목의 조각일 수 있습니다: 한 쪽에 이름과 관세 번호, 다음 쪽에 관세 번호와 수량
            let conflict = a_keys.iter().any(|k| b_keys.contains(k) && lower_alnum_of(&arr[i][k]) != lower_alnum_of(&arr[i + 1][k]));
            if conflict { i += 1; continue; }
            let a_ident = a_keys.iter().any(|k| ident.iter().any(|x| x == k));
            let b_ident = b_keys.iter().any(|k| ident.iter().any(|x| x == k));
            if a_ident && b_ident { i += 1; continue; }
            let src = arr[i + 1].clone();
            if let (Some(tgt_obj), Some(src_obj)) = (arr[i].as_object_mut(), src.as_object()) {
                for (k, v) in logis_schema::json_order::sorted_iter(src_obj) {
                    if is_empty_val(v) { continue; }
                    tgt_obj.insert(k.clone(), v.clone());
                }
            }
            arr.remove(i + 1);
            folded += 1;
        }
        folded
    }

    // 🌟 [SECTION CARRY] 연속 페이지 첫머리 줄(앞 페이지 마지막 섹션의 값)은 지금까지 쌓인 마지막 행의 빈 칸을 채웁니다.
    //    새 행으로 붙이면 한 품목의 값이 두 행으로 갈라지고, 다른 품목 행에 섞이면 값이 틀립니다.
    if let Some(carry) = source.get(CARRY_ROWS_KEY).and_then(|v| v.as_object()) {
        for (arr_key, row) in logis_schema::json_order::sorted_iter(carry) {
            let row = match row.as_object() { Some(r) => r, None => continue };
            let entry = target.entry(arr_key.clone()).or_insert_with(|| json!([]));
            if !entry.is_array() { *entry = json!([]); }
            if let Some(arr) = entry.as_array_mut() {
                match arr.last_mut().and_then(|v| v.as_object_mut()) {
                    Some(last) => {
                        for (k, v) in logis_schema::json_order::sorted_iter(row) {
                            if is_empty_val(v) { continue; }
                            let need = last.get(k).map_or(true, |cur| is_empty_val(cur));
                            if need { last.insert(k.clone(), v.clone()); }
                        }
                    }
                    None => arr.push(Value::Object(row.clone())),
                }
            }
        }
    }

    let names_of = |map: &serde_json::Map<String, Value>| -> std::collections::HashSet<String> {
        map.get(SURE_KEY).and_then(|v| v.as_array()).into_iter().flatten().filter_map(|v| v.as_str().map(str::to_string)).collect()
    };
    // 뒤쪽에서 라벨과 함께 읽은 값은, 그 라벨이 없던 앞쪽에서 모델이 넘겨짚은 값보다 낫습니다
    let better: std::collections::HashSet<String> = if source.contains_key(GOES_ON_KEY) { names_of(source).difference(&names_of(target)).cloned().collect() } else { Default::default() };
    for (cat, src_val) in logis_schema::json_order::sorted_iter(source) {
        if cat == CARRY_ROWS_KEY || cat == GOES_ON_KEY { continue; }

        if let Some(src_arr) = src_val.as_array() {
            let entry = target.entry(cat.clone()).or_insert_with(|| json!([]));
            if !entry.is_array() { *entry = json!([]); }
            if let Some(tgt_arr) = entry.as_array_mut() {
                for item in src_arr {
                    if is_empty_val(item) { continue; }
                    if tgt_arr.iter().any(|ex| ex == item) { continue; }
                    tgt_arr.push(item.clone());
                }
                let folded = try_fold_fragment_rows(tgt_arr);
                if folded > 0 {
                    println!(
                        "  🧬 [ROW FRAGMENT MERGE] '{}' 배열에서 축이 겹치지 않는 조각 행 {}개를 접었습니다. (잔존 {}행)",
                        cat, folded, tgt_arr.len()
                    );
                }
            }
            continue;
        }

        
        if let Some(src_obj) = src_val.as_object() {
            let entry = target.entry(cat.clone()).or_insert_with(|| json!({}));
            if !entry.is_object() { *entry = json!({}); }
            if let Some(tgt_obj) = entry.as_object_mut() {
                for (k, v) in logis_schema::json_order::sorted_iter(src_obj) {
                    if is_empty_val(v) { continue; }
                    let need = match tgt_obj.get(k) {
                        None => true,
                        Some(cur) => is_empty_val(cur) || better.contains(k),
                    };
                    if need { tgt_obj.insert(k.clone(), v.clone()); }
                }
            }
            continue;
        }

        
        if is_empty_val(src_val) { continue; }
        let need = match target.get(cat) {
            None => true,
            Some(cur) => is_empty_val(cur),
        };
        if need { target.insert(cat.clone(), src_val.clone()); }
    }
}

/// The printed numbers of a paper as numbers, before they are added and compared. "3.730,0" in a German paper is 3730; the checks read 3.73, took
/// the right weight of a shipment for too small and removed it. With a currency or a unit behind it ("1 702,80 EUR", "860,5 kg") it is a number as
/// well: left as text beside the others, the right total was removed. Only a count ("20 PLTS") stays as it is, as the word is still needed.
pub(crate) fn numbers_in_one_form(paper: &mut serde_json::Map<String, Value>, doc_lang: &str) {
    use crate::utils::{ai_utils::numeric_run_count, canonical::{decimal_comma_lang, kind_of, number_text, parse_number_run, point_decimal_currency, CanonKind}};
    fn walk(value: &mut Value, decimal_comma: bool) {
        match value {
            Value::Object(map) => {
                for (key, value) in map.iter_mut() {
                    let counts = matches!(kind_of(key), CanonKind::Numeric) && !key.ends_with("_date") && !key.ends_with("_at");
                    let needs_its_word = ["count", "quantity", "qty", "package"].iter().any(|part| key.contains(part));
                    let one = |text: &str| !text.chars().any(char::is_alphabetic) || !needs_its_word && numeric_run_count(&number_text(text)) == 1;
                    let number = value.as_str().filter(|text| counts && one(text)).and_then(|text| parse_number_run(text, decimal_comma));
                    match number {
                        Some(number) => *value = json!(number),
                        None => walk(value, decimal_comma),
                    }
                }
            }
            Value::Array(rows) => rows.iter_mut().for_each(|row| walk(row, decimal_comma)),
            _ => {}
        }
    }
    let currency = paper.get("currency").or_else(|| paper.get("financials")?.get("currency")).and_then(|v| v.as_str()).unwrap_or("");
    let decimal_comma = decimal_comma_lang(doc_lang) && !point_decimal_currency(&crate::utils::ai_utils::normalize_currency_value(currency, doc_lang));
    let mut whole = Value::Object(std::mem::take(paper));
    walk(&mut whole, decimal_comma);
    if let Value::Object(map) = whole { *paper = map; }
}

pub(crate) fn normalize_trading_data(item: &mut Value, doc_lang: &str) {
    // 🌟 [NUMERIC KEY / RULE-BASED] 이름 화이트리스트를 규칙 판정으로 대체합니다.
    //
    //  ── 실측 사고 ──
    //   SR 결과에 container_gross_weight: "1000.0", item_gross_weight: "1500.0" 이
    //   문자열로 남았습니다. 아래 배열이 15개 이름만 손으로 나열하고 있어
    //   container_* / item_* 계열이 전부 누락되었기 때문입니다.
    //   문자열로 저장되면 canonicalize_data 의 CanonKind::Numeric 판정에는 걸리지만,
    //   그 전에 json_to_natural_language 가 "Its container gross weight is 1000.0" 으로
    //   문장을 만들고, Dexie 의 belowOrEqual 비교가 문자열 비교로 떨어집니다.
    //
    //  ── 왜 canonical::kind_of 를 재사용하는가 ──
    //   utils/canonical.rs 는 NUM_SUFFIX 에 "_weight" / "_volume" / "_count" 를,
    //   NUM_CONTAINS 에 "price" / "amount" / "measurement" / "tare_weight" 를 이미 갖고 있어
    //   container_gross_weight / item_net_weight / item_package_count 를 전부 잡습니다.
    //   같은 규칙을 두 벌 유지하면 반드시 어긋나므로 진실의 원천 하나에 위임합니다.
    //
    //  ── DATE 도 동일 ──
    //   trade_schema 는 declaration_date / clearance_date / inspection_date /
    //   treatment_date / weighing_date / claim_date / effective_date / transaction_date /
    //   maturity_date / valid_until / departure_date / arrival_date /
    //   latest_shipment_date / cargo_closing_date 등 20축 이상의 날짜를 갖는데
    //   아래 배열은 6개뿐이었습니다.
    //   canonical 의 NUM_SUFFIX 는 "_at" 만 날짜로 보므로, 여기서는
    //   '_date 로 끝나거나 date 를 포함' 이라는 구조 규칙을 별도로 적용합니다.
    const DATE_EXACT: [&str; 8] = [
        "etd", "eta", "valid_until", "due_date",
        "maturity_date", "expiry_date", "issue_date", "registration_date",
    ];

    fn is_numeric_key(k: &str) -> bool {
        use crate::utils::canonical::{kind_of, CanonKind};
        // 날짜가 우선입니다. registration_date 는 canonical 규칙상 Free 이지만 날짜입니다.
        if is_date_key(k) { return false; }
        matches!(kind_of(k), CanonKind::Numeric)
    }

    fn is_date_key(k: &str) -> bool {
        let lower = k.to_lowercase();
        if DATE_EXACT.iter().any(|d| *d == lower) { return true; }
        lower.ends_with("_date") || lower.starts_with("date_") || lower.ends_with("_at")
    }

    fn to_number(v: &Value, decimal_comma: bool) -> Option<f64> {
        match v {
            Value::Number(n) => n.as_f64(),
            Value::String(s) => crate::utils::canonical::parse_number_run(s, decimal_comma),
            _ => None,
        }
    }

    /// 🌟 [MONTH TOKEN] 영문 월 약어를 숫자로 환원합니다.
    ///
    ///  ── 왜 필요한가 ──
    ///   기존 to_iso_date 는 정규식 \d+ 로 숫자만 뽑습니다.
    ///   "Apr-19-2022" 에서는 [19, 2022] 두 개만 얻어 nums.len() < 3 으로 즉시 포기하고,
    ///   CI 이미지의 issue_date 가 원문 그대로 남았습니다.
    ///   무역 서식은 숫자 날짜의 월/일 순서 모호성(03/04)을 피하려고
    ///   영문 월 약어를 쓰는 것이 국제 관행이므로 이 경로가 오히려 다수입니다.
    ///
    ///  ── 왜 어휘 하드코딩이 아닌가 ──
    ///   12개월 약어는 ISO 8601 / IATA / SWIFT 가 공유하는 국제 표준 표기이며
    ///   언어별 사전이 아니라 서식 규약입니다.
    ///   (컨테이너 번호가 '영문 4자 + 숫자 7자' 인 것과 같은 성격입니다)
    fn month_token_to_num(t: &str) -> Option<u32> {
        if let Some(m) = crate::utils::ai_utils::month_from_name(t) {
            return Some(m);
        }
        let s: String = t.chars().filter(|c| c.is_ascii_alphabetic()).collect();
        if s.chars().count() < 3 { return None; }
        let head: String = s.chars().take(3).map(|c| c.to_ascii_uppercase()).collect();
        let n = match head.as_str() {
            "JAN" => 1, "FEB" => 2, "MAR" => 3, "APR" => 4,
            "MAY" => 5, "JUN" => 6, "JUL" => 7, "AUG" => 8,
            "SEP" => 9, "OCT" => 10, "NOV" => 11, "DEC" => 12,
            _ => return None,
        };
        Some(n)
    }

    fn to_iso_date(v: &Value, doc_lang: &str) -> Option<String> {
        let s = match v {
            Value::String(s) => s.trim().to_string(),
            Value::Number(n) => n.to_string(),
            _ => return None,
        };
        if crate::model::merge::is_schema_echo(&s) { return None; }
        if s.contains('T') && s.chars().count() >= 19 { return Some(s); }

        // 🌟 [ALPHA MONTH PATH] 영문 월 약어가 있으면 그것을 월로 확정하고,
        //    남은 숫자에서 일/연을 크기로 가릅니다. (일 <= 31 < 연)
        //    'Apr-19-2022' / '19 Apr 2022' / 'APRIL 19, 2022' 를 한 경로로 처리합니다.
        {
            let mut alpha_month: Option<u32> = None;
            for tok in s.split(|c: char| !c.is_alphanumeric()) {
                if tok.is_empty() { continue; }
                if let Some(m) = month_token_to_num(tok) {
                    alpha_month = Some(m);
                    break;
                }
            }
            if let Some(month) = alpha_month {
                let re_n = regex::Regex::new(r"\d+").ok()?;
                let nums: Vec<u32> = re_n
                    .find_iter(&s)
                    .filter_map(|m| m.as_str().parse().ok())
                    .collect();
                let mut year: Option<u32> = None;
                let mut day: Option<u32> = None;
                for n in nums.iter() {
                    if *n > 31 {
                        if year.is_none() { year = Some(*n); }
                    } else if day.is_none() {
                        day = Some(*n);
                    }
                }
                // 두 자리 연도('22')만 있는 경우: 일이 이미 잡혔으면 남은 값을 연으로 봅니다.
                if year.is_none() {
                    let leftover: Vec<u32> = nums
                        .iter()
                        .cloned()
                        .filter(|n| Some(*n) != day)
                        .collect();
                    if let Some(y) = leftover.first() { year = Some(*y); }
                }
                if let (Some(mut y), Some(d)) = (year, day) {
                    if y < 100 { y += if y > 50 { 1900 } else { 2000 }; }
                    let dd = d.clamp(1, 31);
                    return Some(format!("{:04}-{:02}-{:02}T00:00:00", y, month, dd));
                }
            }
        }

        crate::utils::canonical::numeric_date_to_iso(&s, doc_lang)
    }

    fn walk(v: &mut Value, doc_lang: &str, decimal_comma: bool) {
        match v {
            Value::Object(map) => {
                let keys: Vec<String> = logis_schema::json_order::sorted_keys(map).cloned().collect();
                for k in keys {
                    if is_date_key(&k) {
                        let converted = map.get(&k).and_then(|x| to_iso_date(x, doc_lang));
                        if let Some(iso) = converted {
                            map.insert(k.clone(), json!(iso));
                        }
                        continue;
                    }
                    if is_numeric_key(&k) {
                        let converted = map.get(&k).and_then(|x| to_number(x, decimal_comma));
                        if let Some(num) = converted {
                            map.insert(k.clone(), json!(num));
                        }
                        continue;
                    }
                    if let Some(child) = map.get_mut(&k) {
                        if child.is_object() || child.is_array() {
                            walk(child, doc_lang, decimal_comma);
                        }
                    }
                }
            },
            Value::Array(arr) => {
                for it in arr.iter_mut() { walk(it, doc_lang, decimal_comma); }
            },
            _ => {}
        }
    }
    let currency_hint = item
        .get("currency")
        .or_else(|| item.get("financials").and_then(|f| f.get("currency")))
        .and_then(|v| v.as_str())
        .map(|s| crate::utils::ai_utils::normalize_currency_value(s, doc_lang))
        .unwrap_or_default();
    let decimal_comma = crate::utils::canonical::decimal_comma_lang(doc_lang)
        && !crate::utils::canonical::point_decimal_currency(&currency_hint);
    let dropped = crate::utils::canonical::drop_placeholder_values(item);
    if !dropped.is_empty() {
        crate::utils::score_dynamics::record_baseline("vision.placeholder_drop", dropped.len() as f32);
        println!(
            "  🧽 [PLACEHOLDER DROP] 값 자리에 다른 곳을 가리키는 안내문·미확정 표지가 들어온 축 {:?} 를 비웁니다. 비워 두면 복구·검색이 '값 없음' 으로 다루고, 남겨 두면 그 글자가 값처럼 색인됩니다.",
            dropped
        );
    }
    walk(item, doc_lang, decimal_comma);

    fn split_party_blocks(map: &mut serde_json::Map<String, Value>, scope: &str) {
        for (name_key, addr_key) in [
            ("sender_name", "sender_address"),
            ("recipient_name", "recipient_address"),
        ] {
            let raw = map.get(name_key).and_then(|v| v.as_str()).unwrap_or("").trim().to_string();
            if !raw.contains(" / ") { continue; }
            let parts: Vec<String> = raw
                .split(" / ")
                .map(|p| p.trim().to_string())
                .filter(|p| !p.is_empty())
                .collect();
            if parts.len() < 2 { continue; }
            let addr_empty = map
                .get(addr_key)
                .map_or(true, |v| v.is_null() || v.as_str().map_or(false, |s| s.trim().is_empty()));
            map.insert(name_key.to_string(), json!(parts[0].clone()));
            if addr_empty {
                map.insert(addr_key.to_string(), json!(parts[1..].join(", ")));
            }
            println!(
                "  🧱 [PARTY BLOCK SPLIT] {}{} 에 여러 줄 블록이 들어와 첫 줄 '{}' 을 이름으로, 나머지 {}줄을 {} 로 나눕니다.",
                scope, name_key, parts[0], parts.len() - 1, if addr_empty { addr_key } else { "(이미 채워진 주소는 유지)" }
            );
        }
    }
    if let Some(obj) = item.as_object_mut() {
        split_party_blocks(obj, "");
        if let Some(parties) = obj.get_mut("parties").and_then(|v| v.as_object_mut()) {
            split_party_blocks(parties, "parties.");
        }
        let cur = obj.get("currency").and_then(|v| v.as_str()).unwrap_or("").trim().to_string();
        if (cur.is_empty() || crate::model::merge::is_schema_echo(&cur)) && !holds_money(obj) {
            // A bill of lading or a packing list has no amount and names no currency. It was given that of its language
            obj.remove("currency");
        } else if crate::model::merge::is_schema_echo(&cur) {
            obj.insert("currency".to_string(), json!(crate::utils::ai_utils::default_currency_for_lang(doc_lang)));
        } else {
            obj.insert("currency".to_string(), json!(crate::utils::ai_utils::normalize_currency_value(&cur, doc_lang)));
        }

        if obj.get("started_at").is_none() {
            if let Some(v) = obj.get("etd").cloned() {
                obj.insert("started_at".to_string(), v);
            }
        }
        if obj.get("expired_at").is_none() {
            let v = obj.get("eta").cloned().or_else(|| obj.get("expiry_date").cloned());
            if let Some(v) = v {
                obj.insert("expired_at".to_string(), v);
            }
        }
    }
}


/// Whether a paper says an amount of money anywhere
fn holds_money(paper: &serde_json::Map<String, Value>) -> bool {
    paper.iter().any(|(key, value)| match value {
        Value::Object(map) => holds_money(map),
        Value::Array(rows) => rows.iter().filter_map(|row| row.as_object()).any(holds_money),
        Value::Number(number) => of_money(key) && number.as_f64().is_some_and(|number| number != 0.0),
        Value::String(text) => of_money(key) && text.chars().any(|c| c.is_numeric() && c != '0'),
        _ => false,
    })
}

/// 🌟 [TRADE LABEL BANKS] 첫 페이지 PLINKO 와 연속 페이지가 같은 라벨 · 편견 뱅크를 쓰도록 한 곳에서 만듭니다.
struct TradeLabelBanks {
    names: Vec<String>,
    own_names: Vec<std::collections::HashSet<String>>,
    label_texts: Vec<Vec<String>>,
    label_weights: Vec<Vec<f32>>,
    label_embs: Vec<Vec<Vec<f32>>>,
    prej_raw: Vec<Vec<Vec<f32>>>,
    prej_embs: Vec<Vec<Vec<f32>>>,
}

/// 뱅크의 텍스트 부분(필드 · 라벨 구 · 가중치 · 편견 구 · 보강표 적용 필드 수).
struct TradeLabelBankTexts {
    names: Vec<String>,
    /// How this paper may call the field: the names in its own language and in English. "VAT" is a tax, and a barrel in Dutch
    own_names: Vec<std::collections::HashSet<String>>,
    label_texts: Vec<Vec<String>>,
    label_weights: Vec<Vec<f32>>,
    prej_texts: Vec<Vec<String>>,
    supplemented: usize,
}

fn trade_label_bank_texts(
    doc_lang: &str,
    doc_type: &str,
    trade_fields: &[(String, String, String, String)],
) -> TradeLabelBankTexts {
    let mut t = TradeLabelBankTexts {
        names: Vec::new(),
        own_names: Vec::new(),
        label_texts: Vec::new(),
        label_weights: Vec::new(),
        prej_texts: Vec::new(),
        supplemented: 0,
    };
    for (fname, _, _, _) in trade_fields {
        let (lp, lw) = crate::model::merge::owner_label_bank(doc_lang, doc_type, fname);
        if lp.is_empty() { continue; }
        if !crate::logic::trade_label_supplement(fname).is_empty() { t.supplemented += 1; }
        let pp = crate::utils::ai_utils::prejudice_phrase_bank_multilingual(doc_lang, doc_type, fname);
        let mut own = crate::logic::trade_label_supplement(fname); // the names added by hand, in twelve languages
        ["en", doc_lang].iter().for_each(|lang| own.extend(crate::utils::ai_utils::label_phrase_bank(lang, doc_type, fname).0));
        let mut own = name_keys(&own);
        // An invoice is due and does not expire: "Scadenza", "Vencimento" and "Vervaldatum" are words for both
        if fname == "expiry_date" && matches!(doc_type, "CI" | "PI" | "TI" | "FI" | "CINV" | "CSI" | "DN") {
            let due = trade_label_bank_texts(doc_lang, doc_type, &trade_fields.iter().filter(|field| field.0 == "due_date").cloned().collect::<Vec<_>>());
            own.retain(|name| !due.own_names.iter().any(|names| names.contains(name)));
        }
        t.names.push(fname.clone());
        t.own_names.push(own);
        t.label_texts.push(lp);
        t.label_weights.push(lw);
        t.prej_texts.push(pp);
    }
    t
}

async fn build_trade_label_banks(
    model: &LogisModel,
    doc_lang: &str,
    doc_type: &str,
    trade_fields: &[(String, String, String, String)],
    emit_term: &(dyn Fn(&str) + Send + Sync),
    verbose: bool,
) -> TradeLabelBanks {
    let texts = trade_label_bank_texts(doc_lang, doc_type, trade_fields);
    let label_embs: Vec<Vec<Vec<f32>>> = model.ship_embed_phrase_groups(&texts.label_texts).await;
    let prej_raw: Vec<Vec<Vec<f32>>> = model.ship_embed_phrase_groups(&texts.prej_texts).await;
    finish_trade_label_banks(texts, label_embs, prej_raw, emit_term, verbose)
}

/// 임베딩된 뱅크에서 편견 구의 자기오염(자기 대표보다 다른 필드 대표에 가까운 구)을 걸러 마무리합니다.
fn finish_trade_label_banks(
    texts: TradeLabelBankTexts,
    label_embs: Vec<Vec<Vec<f32>>>,
    prej_raw: Vec<Vec<Vec<f32>>>,
    emit_term: &(dyn Fn(&str) + Send + Sync),
    verbose: bool,
) -> TradeLabelBanks {
    let TradeLabelBankTexts { names, own_names, label_texts, label_weights, prej_texts, supplemented } = texts;
    emit_term(&format!(
        "  📖 [TRADING LABEL BANK / ML] 필드 {}개 | 12개 언어 라벨 구 {}개 + 편견 구 {}개를 배치 2회로 임베딩 (다국어 보강표 적용 {}축)",
        names.len(),
        label_texts.iter().map(|v| v.len()).sum::<usize>(),
        prej_texts.iter().map(|v| v.len()).sum::<usize>(),
        supplemented
    ));

    let label_heads: Vec<Vec<Vec<f32>>> = label_embs
        .iter()
        .map(|bank| {
            let c = crate::model::merge::bank_centroid(bank);
            if c.is_empty() { Vec::new() } else { vec![c] }
        })
        .collect();

    let mut prej_embs: Vec<Vec<Vec<f32>>> = Vec::with_capacity(names.len());
    for f in 0..names.len() {
        let mask = crate::utils::ai_utils::self_poisoned_prejudice_mask(
            &label_heads[f], &prej_raw[f], &label_heads, f
        );
        let mut kept: Vec<Vec<f32>> = Vec::new();
        let mut dropped = 0usize;
        for (pi, poisoned) in mask.iter().enumerate() {
            if *poisoned {
                dropped += 1;
                if verbose && dropped <= 4 {
                    emit_term(&format!("    🧪 [SELF-POISON DROP] '{}' 의 편견 구 '{}' 박탈",
                        names[f], prej_texts[f].get(pi).cloned().unwrap_or_default()));
                }
            } else {
                kept.push(prej_raw[f][pi].clone());
            }
        }
        if verbose {
            emit_term(&format!("  🏷️ [TRADING LABEL BANK] '{}' | 라벨 구 {}개 | 편견 구 {}개 (자기오염 {}개 제거)",
                names[f], label_embs[f].len(), kept.len(), dropped));
        }
        prej_embs.push(kept);
    }
    TradeLabelBanks { names, own_names, label_texts, label_weights, label_embs, prej_raw, prej_embs }
}

/// 🌟 [CONTINUATION PARITY] 연속 페이지를 첫 페이지 PLINKO 와 같은 규칙으로 배정합니다.
///
///  ── 실측 (SR-2026-0820 2페이지) ──
///   예전 경로는 행렬을 이중 센터링(필드별 페이지 평균 차감)해 여러 라벨에 고르게 맞는 필드를 깎았고,
///   첫 페이지에 있는 편견 · 열거형 수치 게이트와 수량-단위 분해가 없었습니다. 그 결과
///   SKU-B200(item_code↔hs_code +0.0071) · 품목 총중량 1000.0 · 문서 총중량 2500.0 이 동률 보류로 사라지고,
///   total_measurement_cbm "15.0" 은 열거형 payment_terms 로 밀렸다가 폐기됐으며, measurement_cbm "6.0" 은
///   품목 unit 으로, "20 PLTS" · "2000 PCS" · "50 PLTS" 는 분해 없이 저장됐습니다.
///   쪽 첫 줄의 measurement_cbm 9.0 은 앞 페이지 [ Item 1 ] 의 값인데 섹션이 없어 문서 수준 라벨로 겨뤘습니다.
///
///  ── 무엇을 맞췄나 ──
///   ① 첫 페이지와 같은 원점수(가중 max-pool) · 바닥 0.50 · 편견 · 형식 · 열거형 수치 게이트 · 중복 라벨의 섹션 보정
///   ② 행 섹션([ Item N ])마다 따로 배타 배정합니다. 한 품목 행 안에서만 필드가 겹치지 않으면 되기 때문입니다.
///      동률은 첫 페이지와 같이 혼동 사전의 역사 승자만 받아들입니다.
///   ③ 이탈 검사를 '행 범위 밖 원시 1위' 까지 넣어 봅니다. 행 섹션 라벨인데 가장 잘 맞는 축이 행 축이 아니면
///      (measurement_cbm → volume) 그 품목 행에는 맞는 축이 없는 것이므로 억지로 넣지 않고 버립니다.
///   ④ 수량-단위 분해와 짝 기록(첫 페이지와 같은 규칙)
///   ⑤ 쪽 첫머리의 섹션 없는 줄은 앞 페이지 마지막 섹션을 이어받고, 그 행 값은 앞 페이지 마지막 행을 채웁니다.
///   ⑥ 행 섹션 밖 총계 라벨(total · 합계 · 総計 …)은 같은 양의 문서 축이 후보에 있으면 행 축과 겨루지 않습니다.
///      첫 페이지는 이 동률을 LLM 패스로 넘기지만, 연속 페이지에는 그 패스가 없어 값이 사라졌기 때문입니다.
///   LLM 호출은 예전처럼 없습니다.
async fn extract_continuation_page(
    model: &LogisModel,
    clean_html: &str,
    url: &str,
    doc_type: &str,
    doc_lang: &str,
    task_id: &str,
    page_idx: usize,
    carry_section: &str,
    cancellation_token: &Arc<AtomicBool>,
    app_handle: &crate::sink::Sink,
    emit_term: &(dyn Fn(&str) + Send + Sync),
) -> anyhow::Result<(serde_json::Map<String, Value>, String)> {
    let _ = (task_id, app_handle);
    let mut out = serde_json::Map::new();
    out.insert("header".to_string(), json!({}));
    out.insert("parties".to_string(), json!({}));
    out.insert("logistics".to_string(), json!({}));
    out.insert("conditions".to_string(), json!({}));
    out.insert("financials".to_string(), json!({}));
    out.insert("cargo".to_string(), json!({}));
    out.insert("line_items".to_string(), json!([]));
    out.insert("containers".to_string(), json!([]));
    let carry_section = carry_section.trim();
    if cancellation_token.load(Ordering::Relaxed) {
        return Ok((out, carry_section.to_string()));
    }
    let content_pug = {
        let full_pug =
            parsing::convert_to_clean_pug(clean_html, PugMode::ListMode, Some(url));
        model.truncate_pug_context(&full_pug, true, 2000, None).await
    };
    let pug_lines: Vec<String> = content_pug.lines().map(|s| s.to_string()).collect();
    let pug_lines_ref: Vec<&str> = pug_lines.iter().map(|s| s.as_str()).collect();
    let (mut detail_pairs, recovered) = page_pairs(&pug_lines);
    if recovered > 0 {
        emit_term(&format!(
            "  🧭 [SECTION RECOVERY / CONTINUATION] {}페이지 섹션 {}개 복원",
            page_idx + 1, recovered
        ));
    }
    let trade_fields = crate::parsing::get_detail_schema_fields(doc_type, url, doc_lang);
    let names = trade_label_bank_texts(doc_lang, doc_type, &trade_fields);
    let names_of = |field: &str| names.names.iter().position(|name| name == field).map(|f| names.own_names[f].clone());
    let unsaid = said_without_a_colon(&pug_lines, &detail_pairs, doc_type, &names.names, &names_of);
    detail_pairs.extend(unsaid);
    detail_pairs.sort_by_key(|p| p.primary_line);
    // ⑤ 쪽 첫머리의 섹션 없는 줄은 앞 페이지의 마지막 섹션에 속합니다.
    let mut carried_pair: Vec<bool> = vec![false; detail_pairs.len()];
    if !carry_section.is_empty() {
        let mut n = 0usize;
        for (i, p) in detail_pairs.iter_mut().enumerate() {
            if !p.section.trim().is_empty() { break; }
            p.section = carry_section.to_string();
            carried_pair[i] = true;
            n += 1;
        }
        if n > 0 {
            emit_term(&format!(
                "  🧷 [SECTION CARRY / CONTINUATION] {}페이지 첫머리의 섹션 없는 줄 {}개가 앞 페이지 마지막 섹션 '{}' 를 이어받습니다. 행 섹션이면 그 값은 앞 페이지 마지막 행을 채웁니다.",
                page_idx + 1, n, carry_section
            ));
        }
    }
    let last_section = Some(heading_at_the_end(&pug_lines, &detail_pairs)).filter(|s| !s.is_empty()).unwrap_or_else(|| carry_section.to_string());
    emit_term(&format!(
        "  🧷 [CONTINUATION PAIR] {}페이지 구조적 라벨-값 페어 {}개 확보 (doc_type='{}')",
        page_idx + 1, detail_pairs.len(), doc_type
    ));
    if detail_pairs.is_empty() {
        return Ok((out, last_section));
    }
    let banks = build_trade_label_banks(model, doc_lang, doc_type, &trade_fields, emit_term, false).await;
    if banks.names.is_empty() {
        return Ok((out, last_section));
    }

    // 라벨/값 준비 (같은 라벨·값이라도 섹션이 다르면 다른 품목의 값입니다)
    let mut labels: Vec<String> = Vec::new();
    let mut vals: Vec<String> = Vec::new();
    let mut lines: Vec<usize> = Vec::new();
    let mut sections: Vec<String> = Vec::new();
    let mut carried: Vec<bool> = Vec::new();
    for (pi, p) in detail_pairs.iter().enumerate() {
        if p.value.trim().is_empty() { continue; }
        let sec = p.section.trim().to_string();
        if labels.iter().zip(vals.iter()).zip(sections.iter()).any(|((l, v), s)| *l == p.label && *v == p.value && *s == sec) {
            continue;
        }
        labels.push(p.label.clone());
        vals.push(p.value.clone());
        lines.push(p.primary_line);
        sections.push(sec);
        carried.push(carried_pair[pi]);
    }
    if labels.is_empty() {
        return Ok((out, last_section));
    }
    let nl = labels.len();
    // 🌟 [LABEL SURFACE] 'measurement_cbm' 같은 식별자 라벨은 단어 표기로 펼쳐 임베딩합니다.
    let leaf_surfaces: Vec<String> = labels.iter().map(|l| crate::utils::ai_utils::label_embed_surface(l)).collect();
    let leaf_embs = model.get_embedding_batch(leaf_surfaces).await
        .unwrap_or_else(|_| vec![vec![0.0; logis_schema::embed_space::EMBED_DIM]; nl]);
    let section_texts: Vec<String> = sections.iter()
        .map(|s| if s.is_empty() { " ".to_string() } else { s.clone() })
        .collect();
    let section_embs = model.get_embedding_batch(section_texts).await
        .unwrap_or_else(|_| vec![vec![0.0; logis_schema::embed_space::EMBED_DIM]; nl]);
    let assigned = assign_continuation_pairs(
        &banks, &labels, &vals, &lines, &sections, &carried, &leaf_embs, &section_embs, &mut out, emit_term,
    );
    emit_term(&format!(
        "  ✅ [CONTINUATION] {}페이지에서 {}개 필드를 앞 문서 '{}' 에 병합합니다. (LLM 호출 0회)",
        page_idx + 1, assigned, doc_type
    ));
    if out["financials"].get("currency").is_none() {
        take_the_printed_currency(&mut out, &pug_lines, emit_term);
    }
    let sure: Vec<String> = logis_schema::json_order::sorted_values(&out).filter_map(|v| v.as_object()).flat_map(|o| logis_schema::json_order::sorted_keys(o).cloned().collect::<Vec<_>>()).collect();
    out.insert(SURE_KEY.to_string(), json!(sure));
    out.insert(GOES_ON_KEY.to_string(), json!(true));
    Ok((out, last_section))
}

/// 🌟 [CONTINUATION PARITY] 연속 페이지 라벨-값 쌍의 축 배정 본체(임베딩은 호출부가 준비합니다).
/// 배정한 필드 수를 돌려주고, 결과는 `out` 의 카테고리 · 행 배열 · CARRY_ROWS_KEY 에 씁니다.
/// 🌟 [LABEL TOKEN EVIDENCE] 라벨 낱말 중 `band` 후보 하나의 라벨 뱅크에만 있는 낱말이 있고, 그런 낱말이 모두 같은
/// 후보를 가리키면 그 후보의 band 안 위치와 근거 낱말을 돌려줍니다. 숫자 · 짧은 낱말(kg 같은 단위 약어)은 근거로 쓰지 않고,
/// '/' · ',' 로 나뉘는 다중 속성 라벨은 다루지 않습니다.
fn label_token_evidence(label: &str, band: &[usize], label_texts: &[Vec<String>]) -> Option<(usize, Vec<String>)> {
    if band.len() < 2 || crate::utils::ai_utils::split_bias_phrases_full(label).len() >= 2 { return None; }
    let words = |s: &str| -> Vec<String> {
        s.to_lowercase()
            .split(|c: char| !c.is_alphanumeric())
            .filter(|t| !t.chars().all(|c| c.is_ascii_digit()))
            .filter(|t| {
                let min = if t.is_ascii() { 3 } else { 2 };
                t.chars().count() >= min
            })
            .map(|t| t.to_string())
            .collect()
    };
    let vocab: Vec<std::collections::HashSet<String>> = band
        .iter()
        .map(|&g| label_texts.get(g).map_or_else(Default::default, |ps| ps.iter().flat_map(|p| words(p)).collect()))
        .collect();
    let mut owner: Option<usize> = None;
    let mut hits: Vec<String> = Vec::new();
    for t in words(label) {
        let owners: Vec<usize> = (0..band.len()).filter(|&i| vocab[i].contains(&t)).collect();
        if owners.len() != 1 { continue; }
        if owner.map_or(false, |o| o != owners[0]) { return None; }
        owner = Some(owners[0]);
        if !hits.contains(&t) { hits.push(t); }
    }
    owner.map(|o| (o, hits))
}

fn assign_continuation_pairs(
    banks: &TradeLabelBanks,
    labels: &[String],
    vals: &[String],
    lines: &[usize],
    sections: &[String],
    carried: &[bool],
    leaf_embs: &[Vec<f32>],
    section_embs: &[Vec<f32>],
    out: &mut serde_json::Map<String, Value>,
    emit_term: &(dyn Fn(&str) + Send + Sync),
) -> usize {
    let nf = banks.names.len();
    let nl = labels.len();
    let own_names = &banks.own_names;
    let mut label_count: std::collections::HashMap<&str, usize> = std::collections::HashMap::new();
    for l in labels.iter() { *label_count.entry(l.as_str()).or_insert(0) += 1; }
    let row_index_section: Vec<bool> = sections.iter().map(|s| is_row_index_section(s)).collect();
    {
        let hits: Vec<String> = (0..nl)
            .filter(|&h| row_index_section[h])
            .map(|h| format!("{}('{}')", labels[h], sections[h]))
            .collect();
        if !hits.is_empty() {
            emit_term(&format!(
                "  🧾 [ROW SECTION SCOPE / CONTINUATION] 행 인덱스 섹션 라벨 {}개는 items/containers 에만 배정합니다: {:?}",
                hits.len(), hits.iter().take(8).collect::<Vec<_>>()
            ));
        }
    }

    // ① 첫 페이지와 같은 원점수 · 게이트. unscoped 는 행 범위 제한 전(이탈 검사용)입니다.
    let pair_abs_floor = 0.50f32;
    let mut unscoped: Vec<Vec<f32>> = vec![vec![-1.0f32; nl]; nf];
    let mut leaf_raw: Vec<Vec<f32>> = vec![vec![-1.0f32; nl]; nf];
    let mut sec_raw: Vec<Vec<f32>> = vec![vec![-1.0f32; nl]; nf];
    for f in 0..nf {
        let fname = &banks.names[f];
        let f_fmt = crate::utils::ai_utils::detect_field_format(fname);
        let f_row_cat = {
            let c = crate::logic::trade_field_category(fname);
            c == "items" || c == "containers"
        };
        let f_cohesion = crate::utils::ai_utils::bank_internal_cohesion(&banks.label_embs[f]);
        for h in 0..nl {
            if leaf_embs[h].iter().all(|&v| v == 0.0) { continue; }
            let own = crate::utils::ai_utils::weighted_max_pool_sim(
                &leaf_embs[h], &banks.label_embs[f], &banks.label_weights[f]
            );
            if own < pair_abs_floor { continue; }
            let prej = if banks.prej_embs[f].is_empty() {
                0.0
            } else {
                crate::utils::ai_utils::max_pool_sim(&leaf_embs[h], &banks.prej_embs[f])
            };
            if crate::utils::ai_utils::prejudice_dominates(own, prej, f_cohesion) && !(goes_by_name(fname) && is_own_name(&labels[h], &own_names[f])) { continue; }
            if is_a_date_for_a_number(fname, &vals[h]) || says_something_else(fname, &vals[h]) || !crate::utils::ai_utils::field_value_matches(fname, f_fmt, &vals[h]) { continue; }
            if f_fmt == crate::utils::ai_utils::FieldFormat::Enum
                && crate::utils::ai_utils::is_pure_numeric_value(&vals[h]) {
                continue;
            }
            unscoped[f][h] = own;
            // 🌟 [ROW SECTION SCOPE] '[ Item N ]' 안의 라벨은 문서 수준 축과 겨루지 않습니다.
            if row_index_section[h] && !f_row_cat { continue; }
            leaf_raw[f][h] = own;
            if sections[h].is_empty() || section_embs[h].iter().all(|&v| v == 0.0) { continue; }
            sec_raw[f][h] = crate::utils::ai_utils::weighted_max_pool_sim(
                &section_embs[h], &banks.label_embs[f], &banks.label_weights[f]
            );
        }
    }
    const SECTION_WEIGHT: f32 = 0.5f32;
    let mut matrix: Vec<Vec<f32>> = vec![vec![-1.0f32; nl]; nf];
    for h in 0..nl {
        let qualified = label_count.get(labels[h].as_str()).copied().unwrap_or(0) > 1;
        let (mut sec_sum, mut sec_cnt) = (0.0f32, 0usize);
        for f in 0..nf {
            if leaf_raw[f][h] < 0.0 || sec_raw[f][h] < 0.0 { continue; }
            sec_sum += sec_raw[f][h];
            sec_cnt += 1;
        }
        let sec_mean = if sec_cnt > 0 { sec_sum / (sec_cnt as f32) } else { 0.0 };
        for f in 0..nf {
            if leaf_raw[f][h] < 0.0 { continue; }
            let sec_term = if qualified && sec_cnt > 1 && sec_raw[f][h] >= 0.0 { sec_raw[f][h] - sec_mean } else { 0.0 };
            matrix[f][h] = leaf_raw[f][h] + SECTION_WEIGHT * sec_term;
        }
        // The name of a party stands in several blocks, so there the heading decides. The rows of a table repeat their labels too
        if !qualified || row_index_section[h] {
            if let Some(f) = own_field(&labels[h], &vals[h], &banks.names, own_names, row_index_section[h], |f| matrix[f][h] >= 0.0) {
                matrix[f][h] += OWN_NAME;
            }
        }
    }

    // 🌟 [AGGREGATE LABEL SCOPE] 행 섹션 밖에서 총계 표지(total · 합계 · 総計 …)를 단 라벨은 문서 총계입니다.
    //    그 라벨이 행 축(item_gross_weight)과 같은 양의 문서 축(weight_gross)에 함께 걸리면 행 축은 겨루지 않습니다.
    //    첫 페이지는 이 평탄 동률을 보류해 LLM 패스로 넘기지만, 연속 페이지에는 LLM 패스가 없어 값이 그대로
    //    사라졌습니다(SR 2페이지 'total_gross_weight_kg 2500.0'). 이미지 경로의 미뤄진 쌍 재라우팅
    //    ([DEFERRED PAIR / ROW LABEL])과 같은 규칙으로, 표 열이 argmax 를 가져가 막힌 문서 총계만 되살립니다.
    let mut closed_row: Vec<Vec<bool>> = vec![vec![false; nl]; nf];
    {
        let row_cat: Vec<bool> = banks
            .names
            .iter()
            .map(|n| matches!(crate::logic::trade_field_category(n), "items" | "containers"))
            .collect();
        for h in 0..nl {
            if row_index_section[h] || !crate::model::merge::label_has_aggregate_marker(&labels[h]) { continue; }
            let mut closed: Vec<String> = Vec::new();
            for f in 0..nf {
                if !row_cat[f] || matrix[f][h] < 0.0 { continue; }
                // 행 섹션 밖(gkey == "")의 총계 라벨(total_quantity 등)은 행 배열(items/containers)에 절대 배정하지 않습니다.
                closed_row[f][h] = true;
                matrix[f][h] = -1.0;
                closed.push(banks.names[f].clone());
            }
            if !closed.is_empty() {
                crate::utils::score_dynamics::record_baseline("trading.continuation_aggregate_scope", closed.len() as f32);
                emit_term(&format!(
                    "  🧮 [AGGREGATE LABEL SCOPE] 행 섹션 밖 총계 라벨 '{}' 은 같은 양의 문서 축이 후보에 있으므로 행 축 {:?} 과 겨루지 않습니다.",
                    labels[h], closed
                ));
            }
        }
    }

    // ② 행 섹션마다(문서 수준 라벨은 한 묶음) 따로 배타 배정합니다.
    let mut group_keys: Vec<(String, bool)> = Vec::new();
    let mut group_of: Vec<usize> = vec![0; nl];
    for h in 0..nl {
        let key = if row_index_section[h] { (sections[h].clone(), carried[h]) } else { (String::new(), false) };
        group_of[h] = match group_keys.iter().position(|k| *k == key) {
            Some(g) => g,
            None => {
                group_keys.push(key);
                group_keys.len() - 1
            }
        };
    }
    let tie_names = banks.names.clone();
    let allow_tie = move |f: usize, rival: usize, kind: crate::utils::ai_utils::TieKind| -> bool {
        if kind == crate::utils::ai_utils::TieKind::Flat { return false; }
        let (a, b) = match (tie_names.get(f), tie_names.get(rival)) {
            (Some(x), Some(y)) => (x.as_str(), y.as_str()),
            _ => return false,
        };
        crate::utils::score_dynamics::tie_break_allows(a, b)
    };

    use crate::logic::trade_field_category;
    let mut assigned = 0usize;
    // (행 묶음 키, 앞 페이지에서 이어받았는지, items 행, containers 행)
    let mut rows: Vec<(bool, bool, serde_json::Map<String, Value>, serde_json::Map<String, Value>)> = Vec::new();
    for (gi, (gkey, gcarried)) in group_keys.iter().enumerate() {
        let members: Vec<usize> = (0..nl).filter(|&h| group_of[h] == gi).collect();
        // 🌟 [ROW TABLE VOTE] 행 섹션 하나는 한 표의 한 행입니다. 섹션 라벨마다 가장 잘 맞는 행 축의 표(items /
        //    containers)를 세어 다수인 표로 정하고, 다른 표의 열은 이 행에서 겨루지 않게 합니다.
        //    품목 행의 'gross_weight_kg' 는 첫 페이지에서도 item_gross_weight ↔ container_gross_weight 평탄 동률이라
        //    LLM 패스로 넘기는 값인데, 연속 페이지에는 LLM 패스가 없어 그대로 사라졌습니다. 같은 섹션의
        //    item_code · description · quantity 가 이 행이 품목 표의 행이라는 것을 이미 말해 줍니다.
        let mut row_is_items: Option<bool> = None;
        if !gkey.is_empty() {
            let (mut item_votes, mut container_votes) = (0usize, 0usize);
            for &h in members.iter() {
                let mut best: Option<(f32, bool)> = None;
                for f in 0..nf {
                    if matrix[f][h] < 0.0 { continue; }
                    let is_items = match trade_field_category(&banks.names[f]) {
                        "items" => true,
                        "containers" => false,
                        _ => continue,
                    };
                    if best.map_or(true, |(v, _)| matrix[f][h] > v) { best = Some((matrix[f][h], is_items)); }
                }
                match best {
                    Some((_, true)) => item_votes += 1,
                    Some((_, false)) => container_votes += 1,
                    None => {}
                }
            }
            if item_votes != container_votes {
                row_is_items = Some(item_votes > container_votes);
                emit_term(&format!(
                    "    🧾 [ROW TABLE VOTE] '{}' 섹션 라벨 {}개 중 품목 표 {}표 · 컨테이너 표 {}표 → 이 행은 {} 표의 행으로 배정합니다.",
                    gkey, members.len(), item_votes, container_votes,
                    if item_votes > container_votes { "items" } else { "containers" }
                ));
            }
        }
        let sub: Vec<Vec<f32>> = (0..nf)
            .map(|f| {
                let other_table = match (row_is_items, trade_field_category(&banks.names[f])) {
                    (Some(true), "containers") | (Some(false), "items") => true,
                    _ => false,
                };
                members.iter().map(|&h| if other_table { -1.0 } else { matrix[f][h] }).collect()
            })
            .collect();
        let (mut assign, diags) = crate::utils::ai_utils::exclusive_assign_by_score_adaptive(&sub, 0.0, 0.0, &allow_tie);
        for d in diags.iter() {
            if d.tie == crate::utils::ai_utils::TieKind::Decisive { continue; }
            let fname = banks.names.get(d.field).cloned().unwrap_or_default();
            let rname = banks.names.get(d.rival).cloned().unwrap_or_default();
            emit_term(&format!(
                "    ⚖️ [CONTINUATION TIE] {}'{}' | '{}' vs '{}' | 마진 {:+.4} < 잡음 마진 {:.4} ({:?}) → {}",
                if gkey.is_empty() { String::new() } else { format!("[{}] ", gkey) },
                members.get(d.line).map(|&h| labels[h].clone()).unwrap_or_default(),
                fname, rname, d.margin, d.noise_margin, d.tie,
                if d.accepted { "혼동 사전의 역사 승자로 확정" } else { "보류" }
            ));
            if d.tie == crate::utils::ai_utils::TieKind::PairConfusion && !d.accepted && d.margin > f32::EPSILON {
                crate::utils::score_dynamics::record_confusion(&fname, &rname, d.margin);
            } else if !d.accepted {
                crate::utils::score_dynamics::record_confusion_tie(&fname, &rname, d.margin);
            }
        }
        // 🌟 [LABEL TOKEN EVIDENCE] 보류된 동률에서, 라벨의 낱말이 잡음 폭 안 후보 하나의 라벨 뱅크에만 있으면 그 후보로 둡니다.
        //    첫 페이지는 동률을 LLM 패스로 넘기지만 연속 페이지에는 그 패스가 없어 값이 사라집니다.
        //    'total_gross_weight_kg' 은 weight_gross ↔ weight_net 이 코사인으로는 평탄하지만 'gross' 는 weight_gross
        //    뱅크에만 있는 낱말입니다. 이미지 경로 [PAIR EXACT LABEL] 의 근거(인쇄된 글자)를 낱말 단위로 쓴 것이고,
        //    낱말들이 서로 다른 후보를 가리키거나 아무 후보도 가리키지 않으면 그대로 보류합니다.
        let mut token_assigned: std::collections::HashSet<usize> = std::collections::HashSet::new();
        for d in diags.iter() {
            if d.accepted { continue; }
            let line = d.line;
            if assign.iter().any(|a| a.map_or(false, |(l, _, _)| l == line)) { continue; }
            let h = members[line];
            let is_doc_aggregate = gkey.is_empty() && crate::model::merge::label_has_aggregate_marker(&labels[h]);
            let band: Vec<usize> = (0..nf)
                .filter(|&g| {
                    sub[g][line] >= 0.0
                        && sub[g][line] >= d.own - d.noise_margin
                        && (!is_doc_aggregate || !matches!(trade_field_category(&banks.names[g]), "items" | "containers"))
                })
                .collect();
            let (bi, words) = match label_token_evidence(&labels[h], &band, &banks.label_texts) {
                Some(v) => v,
                None => continue,
            };
            let c = band[bi];
            if assign[c].is_some() { continue; }
            let next = band.iter().filter(|&&g| g != c).map(|&g| sub[g][line]).fold(f32::MIN, f32::max);
            let margin = sub[c][line] - next;
            emit_term(&format!(
                "    🔤 [LABEL TOKEN EVIDENCE] {}'{}' | 잡음 폭 안 후보 {:?} 중 라벨 낱말 {:?} 를 라벨 뱅크에 가진 축은 '{}' 하나뿐 → 그 축으로 둡니다 (코사인 {:+.4}, 다음 후보 대비 {:+.4}).",
                if gkey.is_empty() { String::new() } else { format!("[{}] ", gkey) },
                labels[h],
                band.iter().map(|&g| banks.names[g].as_str()).collect::<Vec<_>>(),
                words, banks.names[c], sub[c][line], margin
            ));
            assign[c] = Some((line, sub[c][line], margin));
            token_assigned.insert(c);
        }
        let mut item_row = serde_json::Map::new();
        let mut container_row = serde_json::Map::new();
        let mut row_written: std::collections::HashSet<String> = std::collections::HashSet::new();
        for (f, a) in assign.iter().enumerate() {
            let (lh, score, margin) = match a { Some(v) => *v, None => continue };
            let h = members[lh];
            let fname = banks.names[f].clone();
            if crate::utils::ai_utils::is_id_link_field(&fname) { continue; }
            // ③ 이탈 검사: 행 범위 밖까지 포함한 원시 1위와 비교합니다.
            {
                let mut best_f = usize::MAX;
                let mut best_v = f32::MIN;
                let (mut sum, mut sq, mut cnt) = (0.0f64, 0.0f64, 0usize);
                for ff in 0..nf {
                    let v = unscoped[ff][h];
                    if v < 0.0 { continue; }
                    sum += v as f64;
                    sq += (v as f64) * (v as f64);
                    cnt += 1;
                    if v > best_v { best_v = v; best_f = ff; }
                }
                if cnt >= 2 && best_f != f && unscoped[f][h] >= 0.0 {
                    let mu = sum / cnt as f64;
                    let sd = ((sq / cnt as f64 - mu * mu).max(0.0)).sqrt() as f32;
                    let gap = best_v - unscoped[f][h];
                    let best_other_table = match (row_is_items, trade_field_category(&banks.names[best_f])) {
                        (Some(true), "containers") | (Some(false), "items") => true,
                        _ => false,
                    };
                    let out_of_scope = leaf_raw[best_f][h] < 0.0 || best_other_table || closed_row[best_f][h];
                    // 행 섹션 라벨의 원시 1위가 범위 밖 축이어도, 배정된 행 축이 그 축의 행 판본이면
                    // (weight_gross ↔ item_gross_weight · package_count ↔ item_package_count) 행 안의 값이 맞습니다.
                    // 섹션 밖 총계 라벨은 거꾸로, 닫힌 행 축의 문서 총계 판본이 맞습니다.
                    let row_counterpart = out_of_scope
                        && crate::model::merge::row_axis_aggregate_related(&fname, &banks.names[best_f]);
                    if gap > sd && row_counterpart {
                        if row_index_section[h] {
                            emit_term(&format!(
                                "    🔗 [ROW COUNTERPART] Label '{}' ('{}') 의 원시 1위는 범위 밖 '{}'({:.4}) 이지만, 이 행에는 같은 양을 가리키는 행 축 '{}'({:.4}) 가 있어 그 축으로 둡니다.",
                                labels[h], sections[h], banks.names[best_f], best_v, fname, unscoped[f][h]
                            ));
                        } else {
                            emit_term(&format!(
                                "    🔗 [AGGREGATE COUNTERPART] Label '{}' 의 원시 1위는 행 축 '{}'({:.4}) 이지만, 행 섹션 밖 총계 라벨이라 같은 양의 문서 축 '{}'({:.4}) 로 둡니다.",
                                labels[h], banks.names[best_f], best_v, fname, unscoped[f][h]
                            ));
                        }
                    } else if gap > sd {
                        if out_of_scope && !row_index_section[h] {
                            emit_term(&format!(
                                "    🚫 [CONTINUATION DRIFT] 총계 라벨 '{}' 의 원시 1위는 행 축 '{}'({:.4}) 이고, 배정된 문서 축 '{}'({:.4}) 는 같은 양이 아닙니다. 격차 {:+.4} > 표준편차 {:.4} → 배정을 폐기합니다.",
                                labels[h], banks.names[best_f], best_v, fname, unscoped[f][h], gap, sd
                            ));
                        } else if out_of_scope {
                            emit_term(&format!(
                                "    🚫 [CONTINUATION NO ROW AXIS] Label '{}' ('{}') 의 원시 1위는 행 축이 아닌 '{}'({:.4}) 이고, 행 축 '{}'({:.4}) 는 격차 {:+.4} > 표준편차 {:.4} 로 밀립니다. 이 품목 행에는 맞는 축이 없으므로 넣지 않습니다.",
                                labels[h], sections[h], banks.names[best_f], best_v, fname, unscoped[f][h], gap, sd
                            ));
                        } else {
                            emit_term(&format!(
                                "    🚫 [CONTINUATION DRIFT] Label '{}' 의 원시 1위는 '{}'({:.4}) 인데 '{}'({:.4}) 로 밀렸습니다. 격차 {:+.4} > 분포 표준편차 {:.4} → 배정을 폐기합니다.",
                                labels[h], banks.names[best_f], best_v, fname, unscoped[f][h], gap, sd
                            ));
                        }
                        continue;
                    }
                }
            }
            if is_money_for_another(&fname, &vals[h]) {
                emit_term(&format!("    🚧 [MONEY FOR ANOTHER] '{}' 의 {:?} 는 금액이라 '{fname}' 에 넣지 않습니다.", labels[h], vals[h]));
                continue;
            }
            // ④ 수량-단위 분해 (첫 페이지와 같은 규칙)
            let mut val = vals[h].clone();
            let mut companion: Option<(String, String)> = None;
            if let Some((cnt_f, unit_f)) = crate::utils::ai_utils::count_unit_pair_of(&fname) {
                if let Some((num, unit)) = crate::utils::ai_utils::split_count_and_unit(&val) {
                    if fname == unit_f && !unit_f.is_empty() {
                        emit_term(&format!(
                            "    ✂️ [COUNT-UNIT SPLIT] '{}' 값 \"{}\" 을 분해합니다 → {}={} / {}={}",
                            fname, val, cnt_f, num, unit_f, unit
                        ));
                        companion = Some((cnt_f.to_string(), num));
                        val = unit;
                    } else if fname == cnt_f {
                        emit_term(&format!(
                            "    ✂️ [COUNT-UNIT SPLIT] '{}' 값 \"{}\" 을 분해합니다 → {}={} / {}={}",
                            fname, val, cnt_f, num, if unit_f.is_empty() { "(단위축 없음)" } else { unit_f }, unit
                        ));
                        if !unit_f.is_empty() {
                            companion = Some((unit_f.to_string(), unit));
                        }
                        val = num;
                    }
                }
            }
            let mut writes: Vec<(String, String)> = vec![(fname.clone(), val.clone())];
            if let Some((cf, cv)) = companion {
                if banks.names.iter().any(|n| *n == cf) && !cv.trim().is_empty() {
                    writes.push((cf, cv));
                }
            }
            for (wi, (wf, wv)) in writes.into_iter().enumerate() {
                let cat = trade_field_category(&wf);
                if cat.is_empty() { continue; }
                // 짝은 이미 이 행·문서에 그 축이 있으면 덮지 않습니다.
                let taken = match cat {
                    "items" | "containers" => row_written.contains(&wf),
                    _ => out.get(cat).and_then(|v| v.get(&wf)).map_or(false, |v| !v.is_null()),
                };
                if wi > 0 && taken { continue; }
                let wrote = match cat {
                    "items" => { item_row.insert(wf.clone(), json!(wv.clone())); row_written.insert(wf.clone()); true }
                    "containers" => { container_row.insert(wf.clone(), json!(wv.clone())); row_written.insert(wf.clone()); true }
                    // Who signed stands at the end of a paper, and is a row of its own
                    "other_parties" if wf == "signatory_name" => match out.entry(cat).or_insert_with(|| json!([])).as_array_mut() {
                        Some(rows) => { rows.push(json!({ "signatory_name": wv.clone() })); true }
                        None => false,
                    },
                    _ => match out.get_mut(cat).and_then(|v| v.as_object_mut()) {
                        Some(slot) => { slot.insert(wf.clone(), json!(wv.clone())); true }
                        None => false,
                    },
                };
                if !wrote {
                    emit_term(&format!(
                        "    ⚠️ [CONTINUATION WRITE MISS] Label '{}' → Field '{}' (cat: '{}') 를 기록할 슬롯이 없어 폐기합니다.",
                        labels[h], wf, cat
                    ));
                    continue;
                }
                assigned += 1;
                if wi == 0 {
                    emit_term(&format!(
                        "    ✨ [CONTINUATION ASSIGN] Label '{}' → Field '{}' (cat: {}) | Score: {:+.4} | Margin: {:+.4} | Line {} | Value: \"{}\"{}",
                        labels[h], wf, cat, score, margin, lines[h] + 1, wv,
                        if *gcarried { format!(" | 앞 페이지 '{}' 행", gkey) } else { String::new() }
                    ));
                    crate::utils::score_dynamics::record_field_seen(&wf);
                    if token_assigned.contains(&f) {
                        // 코사인 순위가 아니라 낱말 근거로 둔 배정이라 마진 분포에는 넣지 않습니다.
                        crate::utils::score_dynamics::record_field_assigned(&wf, 0.0);
                        crate::utils::score_dynamics::record_baseline("trading.continuation_token_evidence", 1.0);
                    } else {
                        crate::utils::score_dynamics::record_field_assigned(&wf, margin);
                        crate::utils::score_dynamics::record_baseline("trading.continuation_margin", margin);
                    }
                } else {
                    crate::utils::score_dynamics::record_baseline("trading.count_unit_companion", 1.0);
                    emit_term(&format!(
                        "    ✨ [COUNT-UNIT COMPANION] '{}' 를 분해한 짝 '{}' = \"{}\" 도 같은 라벨 칸의 값으로 확정합니다 (Line {}).",
                        fname, wf, wv, lines[h] + 1
                    ));
                }
            }
        }
        rows.push((*gcarried, gkey.is_empty(), item_row, container_row));
    }
    // 행 출력: 이어받은 행은 '__carry_rows' 로 따로 넘겨 앞 페이지 마지막 행을 채웁니다(merge_trading_page_map).
    let mut carry_rows = serde_json::Map::new();
    for (is_carry, is_doc_level, item_row, container_row) in rows.into_iter() {
        for (arr_key, row) in [("line_items", item_row), ("containers", container_row)] {
            if row.is_empty() { continue; }
            let n = row.len();
            if is_carry {
                let slot = carry_rows.entry(arr_key.to_string()).or_insert_with(|| json!({}));
                if let Some(o) = slot.as_object_mut() {
                    for (k, v) in row.into_iter() { o.entry(k).or_insert(v); }
                }
                emit_term(&format!(
                    "    🧾 [CONTINUATION CARRY ROW] {} 필드 {}개를 앞 페이지 마지막 행에 채웁니다.", arr_key, n
                ));
            } else if is_doc_level && n < 2 && !["description", "item_code"].iter().any(|name| row.contains_key(*name)) {
                // 행 섹션 밖(문서 수준)에서 1개 필드만 남은 경우는 총계 오배정 유령 행을 막기 위해 추가하지 않습니다.
                // 이름이나 번호는 총계가 아닙니다: 선하증권과 보험증권은 화물을 "Description of goods" 한 줄로만 말합니다.
                continue;
            } else if let Some(arr) = out.get_mut(arr_key).and_then(|v| v.as_array_mut()) {
                arr.push(Value::Object(row));
                emit_term(&format!(
                    "    🧾 [CONTINUATION ROW] {} 행 1개(필드 {}개)를 추가했습니다.", arr_key, n
                ));
            }
        }
    }
    if !carry_rows.is_empty() {
        out.insert(CARRY_ROWS_KEY.to_string(), Value::Object(carry_rows));
    }
    assigned
}

/// 연속 페이지 맵에서 '앞 페이지 마지막 행을 채울 값' 을 담는 키입니다(merge_trading_page_map 이 소비).
const CARRY_ROWS_KEY: &str = "__carry_rows";
/// 쪽의 맵에서 모델이 아니라 인쇄된 라벨로 정한 필드의 이름들입니다. 저장하기 전에 뺍니다.
const SURE_KEY: &str = "__sure";
/// 앞 서류를 잇는 쪽의 표시입니다. 제 서류인 쪽은 앞 서류의 값을 고치지 못합니다: 한 파일의 송장 두 장이 한 서류로 섞였습니다
const GOES_ON_KEY: &str = "__goes_on";
pub async fn process_trading_task(
    task: Task,
    store_mutex: &Arc<Mutex<Option<VectorStore>>>,
    model_mutex: &Arc<Mutex<Option<LogisModel>>>,
    cancellation_token: &Arc<AtomicBool>,
    app_handle: &crate::sink::Sink,
    device_preference: Option<String>,
) -> anyhow::Result<()> {
    let app_handle_clone = app_handle.clone();
    let tid_clone = task.id.clone();
    let emit_term = move |msg: &str| {
        println!("{}", msg);
        let _ = app_handle_clone.emit("task-console-log", serde_json::json!({"task_id": tid_clone, "text": format!("{}\n", msg)}));
    };

    let zero_addr = "0x0000000000000000000000000000000000000000";
    let from_addr = if task.from.is_empty() { zero_addr.to_string() } else { task.from.clone() };
    let team_id = if task.to.is_empty() || task.to == zero_addr {
        crate::utils::hash::hash_id(&from_addr)
    } else {
        task.to.clone()
    };

    emit_term("\n=======================================");
    emit_term(&format!("[TRADING] ⚙️ Task {} started trading extraction.", task.id));
    // 🌟 [SDS SCOPE / 필수] 계측 스코프를 여기서 세웁니다.
    //
    //  ── 왜 여기여야 하는가 (실측 사고) ──
    //   Phase 0 에서는 scheduler.rs::process_task 의 resolve_absolute_url 직후에
    //   enter_scope 를 두었습니다. 그런데 process_task 는 그보다 훨씬 앞에서
    //     if search_mode == "shipping" && (html_extraction || document_extraction) {
    //         return process_trading_task(...).await;
    //     }
    //   로 이탈합니다. 즉 무역 경로는 enter_scope 에 영원히 도달하지 못합니다.
    //   그 결과 current_scope() 가 None 이 되어 모든 record_* 가 즉시 반환하고,
    //   DIRTY 가 false 로 남아 flush() 가 파일을 쓰지 않았습니다.
    //   score_dynamics.json 이 생성되지 않은 유일한 원인입니다.
    //
    //  ── 1차 키를 'shipping' 으로 시작하는 이유 ──
    //   이 시점에는 doc_type 을 모릅니다. STEP A 가 코드를 확정한 뒤
    //   refine_primary('SA') 가 키를 교체하므로, 그 전 관측만 잠시 'shipping' 에
    //   들어갔다가 이후 관측이 정확한 서식 스코프로 흘러갑니다.
    // 🌟 [2차 스코프] task.cc 는 이 시점에 비어 있습니다.
    //
    //  ── 실측 ──
    //   score_dynamics.json 의 키가 'trading|sa|' 로 secondary 가 공백이었습니다.
    //   로그의 cc='0xa276...' 는 파이프라인 후반의 [TRADING ENVELOPE] 에서
    //   산출되는 값이라 진입 시점에는 존재하지 않습니다.
    //   그 결과 key_secondary() 와 key_primary() 가 같아져
    //   폴백 3단이 1단으로 붕괴하고, ASE 가 1차 임계(12건)가 아니라
    //   2차 임계(30건)를 요구하게 됩니다.
    //
    //  ── 대체 축 ──
    //   문서의 출처(파일명 또는 도메인)를 2차 키로 씁니다.
    //   같은 벤더가 보낸 서식은 레이아웃이 같으므로
    //   '발행처별 격리' 라는 기획 2-3 의 의도와도 일치합니다.
    //   추출할 수 없으면 빈 문자열로 두고 1차 스코프만 씁니다.
    {
        // 🌟 [위치 의존성 제거] task_data 대신 task.data_json 을 그 자리에서 파싱합니다.
        //
        //  ── 왜 이렇게 바꾸는가 ──
        //   task_data 는 이 함수의 더 아래에서
        //     let mut task_data: Value = serde_json::from_str(&task.data_json)...
        //   로 선언됩니다. 그보다 앞에서 참조하면 E0425 가 납니다.
        //   블록을 아래로 옮겨도 되지만, 그러면 이 코드가 다시 '특정 줄 아래' 라는
        //   위치 조건에 묶입니다. 실제로 그 조건을 세 번 연속으로 틀렸습니다.
        //   여기서 직접 파싱하면 함수 어느 지점에 두어도 컴파일되고 동작합니다.
        //
        //  ── 비용 ──
        //   태스크당 JSON 파싱 1회입니다. data_json 은 수 KB 수준이고
        //   이 함수는 문서 1건에 한 번만 실행되므로 무시할 수 있습니다.
        //
        //  ── 2차 스코프를 origin 으로 두는 이유 ──
        //   task.cc 는 이 시점에 비어 있습니다.
        //   (로그의 cc='0xa276...' 는 후반의 [TRADING ENVELOPE] 산출값입니다)
        //   그대로 두면 key_secondary() 와 key_primary() 가 같아져
        //   폴백 3단이 1단으로 붕괴합니다.
        //   같은 벤더가 보낸 서식은 레이아웃이 같으므로 발행처를 2차 키로 씁니다.
        let scope_src: Value = serde_json::from_str(&task.data_json).map(logis_schema::json_order::sorted).unwrap_or(json!({}));
        let origin_key = scope_src
            .get("origin")
            .or_else(|| scope_src.get("domain"))
            .and_then(|v| v.as_str())
            .map(|s| s.to_string())
            .or_else(|| {
                scope_src
                    .get("image_path")
                    .and_then(|v| v.as_str())
                    .and_then(|p| {
                        std::path::Path::new(p)
                            .file_stem()
                            .and_then(|s| s.to_str())
                            .map(|s| s.to_string())
                    })
            })
            .map(|s| {
                // 파일명 뒤의 페이지/일련 번호는 제거해 같은 벤더가 한 스코프로 모이게 합니다.
                // 예) "Shipping_Advice_Part14" → "Shipping_Advice_Part"
                s.chars()
                    .filter(|c| c.is_alphanumeric() || *c == '_' || *c == '-' || *c == '.')
                    .collect::<String>()
                    .trim_end_matches(|c: char| c.is_ascii_digit() || c == '_' || c == '-')
                    .to_string()
            })
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| task.cc.clone());
        crate::utils::score_dynamics::enter_scope(
            &team_id,
            crate::utils::score_dynamics::Track::Trading,
            "shipping",
            &origin_key,
        );
    }
    let payload = json!({
        "task_id": task.id,
        "task_type": task.r#type,
        "category": "Processing", "summary": "Starting trading extraction...", "spinner": "⠋"
    });
    let _ = app_handle.emit("extraction-progress", &payload);
    log_task_progress(app_handle, &task.id, &payload);

    if cancellation_token.load(Ordering::Relaxed) { return Err(anyhow::anyhow!("Task cancelled")); }

    let mut task_data: Value = serde_json::from_str(&task.data_json).map(logis_schema::json_order::sorted).unwrap_or(json!({}));
    let language = "english";
    let mut doc_lang = "en".to_string();

    
    let model = {
        println!("[TRADING] 🛡️ Attempting to acquire Model Lock...");
        let mut model_lock = model_mutex.lock().await;
        println!("[TRADING] ✅ Model Lock acquired.");
        if cancellation_token.load(Ordering::Relaxed) { return Err(anyhow::anyhow!("Task cancelled")); }
        if let Some(m) = model_lock.as_ref() {
            let wants_cpu = device_preference.as_deref() == Some("cpu");
            if m.is_cpu_mode != wants_cpu {
                println!("[TRADING] Device preference mismatch. Reloading model...");
                m.deep_purge_resources().await;
                *model_lock = None;
            }
        }
        if model_lock.is_none() {
            println!("[TRADING] Model not initialized. Starting LogisModel::new...");
            log_task_progress(app_handle, &task.id, &json!({ "category": "Loading Model", "summary": "Initializing AI Core..." }));
            match LogisModel::new(app_handle.clone(), device_preference.as_deref()).await {
                Ok(m) => {
                    println!("[TRADING] LogisModel::new successful.");
                    *model_lock = Some(m);
                },
                Err(e) => {
                    println!("[TRADING] ❌ LogisModel::new failed: {}", e);
                    return Err(anyhow::anyhow!("Model Load Failed: {}", e));
                }
            }
        }
        model_lock.as_ref().unwrap().clone()
    };

    let page_htmls: Vec<String> = if let Some(raw_html) = task_data.get("html").and_then(|s| s.as_str()) {
        let content = raw_html.to_string();
        if let Some(obj) = task_data.as_object_mut() {
            obj.remove("html");
        }
        vec![content]
    } else if task.r#type == "document_extraction" {
        let file_path = task_data.get("image_path").and_then(|s| s.as_str()).unwrap_or("");
        let ext = task_data.get("document_ext").and_then(|s| s.as_str()).unwrap_or("");
        let payload = json!({
            "task_id": task.id,
            "category": "Document Parsing",
            "summary": format!("Splitting {} file into pages...", ext.to_uppercase()),
            "spinner": "📄"
        });
        let _ = app_handle.emit("extraction-progress", &payload);
        log_task_progress(app_handle, &task.id, &payload);

        // 일반 문서와 같은 리더(louis-vision)가 쪽마다 읽습니다. 표는 표로, `라벨: 값` 줄은 라벨과 값으로 옵니다.
        let pages = crate::parsers::document_pages_html(file_path)
            .map_err(|e| anyhow::anyhow!("Trading document parsing failed: {}", e))?;

        let mut out: Vec<String> = Vec::with_capacity(pages.len());
        let mut total_pairs = 0usize;
        for (pi, page) in pages.into_iter().enumerate() {
            if page.is_empty() {
                emit_term(&format!("[TRADING] ⚪ {}페이지는 추출 가능한 텍스트가 없어 건너뜁니다.", pi + 1));
                continue;
            }
            let pug = parsing::convert_to_clean_pug(&page, PugMode::ListMode, None);
            total_pairs += page_pairs(&pug.lines().map(str::to_string).collect::<Vec<_>>()).0.len();
            out.push(page);
        }
        if out.is_empty() {
            return Err(anyhow::anyhow!(
                "Trading document '{}' produced no usable page after splitting.",
                file_path
            ));
        }
        emit_term(&format!(
            "[TRADING] 📄 문서를 {}개 페이지로 분해했습니다. 라벨-값 행 {}개를 구조로 복원했습니다.",
            out.len(), total_pairs
        ));
        out
    } else {
        return Err(anyhow::anyhow!(
            "Trading extraction requires HTML content or a document file in task data"
        ));
    };

    let (url, _origin_candidate) = crate::utils::url_utils::resolve_absolute_url(&task_data).await;

    let total_pages = page_htmls.len();
    let mut page_results: Vec<(String, String, serde_json::Map<String, Value>)> = Vec::new();
    // 🌟 [SECTION CARRY] 앞 페이지의 마지막 섹션. 다음 페이지가 연속이면 첫머리 줄이 이 섹션을 이어받습니다.
    let mut carry_section: String = String::new();

    
    
    for (page_idx, page_html) in page_htmls.iter().enumerate() {
    let raw_html_content: &str = page_html.as_str();
    let page_label = format!("p{}", page_idx + 1);

    emit_term(&format!("\n[TRADING PAGE {}/{}] ▶ 페이지 단위 추출 시작", page_idx + 1, total_pages));
    let payload_page = json!({
        "task_id": task.id,
        "category": format!("Page {}/{}", page_idx + 1, total_pages),
        "summary": "Classifying and extracting this page...",
        "spinner": "📄"
    });
    let _ = app_handle.emit("extraction-progress", &payload_page);
    log_task_progress(app_handle, &task.id, &payload_page);

    if cancellation_token.load(Ordering::Relaxed) {
        return Err(anyhow::anyhow!("Task cancelled"));
    }

    let clean_html_content = parsing::pre_clean_html(&raw_html_content);

    
    
    let raw_pug =
        parsing::convert_to_clean_pug(&clean_html_content, PugMode::NoAttributesMode, Some(&url));
    let light_pug = model
        .truncate_pug_context(&raw_pug, false, 2000, None)
        .await;

    
    doc_lang = crate::utils::lang_utils::detect_document_language(&crate::utils::lang_utils::text_of_pug(&light_pug));
    println!("[TRADING] Detected document language (page {}): {}", page_idx + 1, doc_lang);
    // 🌟 [VOCAB TRIM] 텍스트 맥락: 이 쪽의 문서 언어(현지 언어 + 영어)의 행만 출력 투영에 남깁니다.
    let _vocab_scope = crate::models::common::vocab_trim::DocLangScope::text(&doc_lang, &light_pug);
    if page_idx == 0 {
        if let Some(line) = crate::model::lang_llm::prefetch(&doc_lang, app_handle, &task.id) {
            emit_term(&format!("[TRADING] {}", line));
        }
    }
    emit_term("[TRADING STEP A] Classifying trade document type (2-depth)...");
    log_task_progress(app_handle, &task.id, &json!({
        "category": "Classification", "summary": "Identifying trade document group...", "spinner": "⠋"
    }));
    
    model.check_embedding_downloaded().await?;
    model.ensure_embedding().await?;
    if page_idx > 0 && !page_results.is_empty() {
        let humanize_c = |raw: &str| -> String {
            let h = crate::utils::ai_utils::humanize_url_token(raw);
            if h.trim().is_empty() { raw.trim().to_string() } else { h }
        };
        let mut title_top = f32::MIN;
        {
            let vals = resolve_title_values(&model, &light_pug, 0.30, &emit_term, false).await;
            if !vals.is_empty() {
                // 🌟 [DUPLICATE EMBED FIX] 같은 배치를 두 번 부르던 중복 호출을 제거합니다.
                let ve = model.get_embedding_batch(vals.clone()).await
                    .unwrap_or_else(|_| vec![vec![0.0; logis_schema::embed_space::EMBED_DIM]; vals.len()]);
                let (tb, tp) = crate::logic::trade_title_bank_defs("title");
                let mut uq: Vec<String> = Vec::new();
                for (_, _, p) in tb.iter().chain(tp.iter()) {
                    if !uq.iter().any(|e| e == p) { uq.push(p.clone()); }
                }
                let ue = model.get_embedding_batch(uq.clone()).await
                    .unwrap_or_else(|_| vec![vec![0.0; logis_schema::embed_space::EMBED_DIM]; uq.len()]);
                let te = |p: &str| -> Vec<f32> {
                    match uq.iter().position(|e| e == p) {
                        Some(i) => ue[i].clone(),
                        None => vec![0.0f32; logis_schema::embed_space::EMBED_DIM],
                    }
                };
                let tbb: Vec<(String, String, Vec<f32>)> =
                    tb.iter().map(|(c, k, p)| (c.clone(), k.clone(), te(p))).collect();
                let tpb: Vec<(String, String, Vec<f32>)> =
                    tp.iter().map(|(c, k, p)| (c.clone(), k.clone(), te(p))).collect();
                let (t_keys, t_net, _) = crate::utils::ai_utils::bank_neutral_key_matrix(
                    &ve, &tbb, &tpb,
                );
                if !t_keys.is_empty() {
                    let q = ve.len();
                    // ── ① net 전체의 표준편차로 단위를 z 로 통일 ──
                    let net_sd = {
                        let mut sum = 0.0f64;
                        let mut sq = 0.0f64;
                        let mut cnt = 0usize;
                        for ki in 0..t_keys.len() {
                            for qi in 0..q {
                                let v = t_net[ki][qi];
                                if v == f32::MIN { continue; }
                                sum += v as f64;
                                sq += (v as f64) * (v as f64);
                                cnt += 1;
                            }
                        }
                        if cnt < 2 {
                            1.0f32
                        } else {
                            let mu = sum / cnt as f64;
                            let var = (sq / cnt as f64 - mu * mu).max(0.0);
                            (var.sqrt() as f32).max(1e-6)
                        }
                    };
                    // ── ② Spherical-Beta B(K, Q) 극값 기대치 차감 ──
                    let base = crate::utils::ai_utils::spherical_expected_max(
                        t_keys.len(),
                        logis_schema::embed_space::EMBED_DIM,
                    );
                    let mut best = f32::MIN;
                    for ki in 0..t_keys.len() {
                        for qi in 0..q {
                            let v = t_net[ki][qi];
                            if v == f32::MIN { continue; }
                            if v > best { best = v; }
                        }
                    }
                    if best != f32::MIN {
                        title_top = best / net_sd - base;
                        emit_term(&format!(
                            "     📐 [PAGE CONTINUITY / B(K,Q)] 표제 후보 {}개 | 키 {}개(B({}, {}) 기대 최댓값 {:.4}) | net {:+.4} → z {:+.4} → 보정 {:+.4}",
                            q, t_keys.len(), t_keys.len(), logis_schema::embed_space::EMBED_DIM, base, best, best / net_sd, title_top
                        ));
                    }
                }
            }
        }
        // ── ② 자기 문서번호 라벨 축 ──
        let mut self_id_top = f32::MIN;
        {
            let (dp, _) = page_pairs(&light_pug.lines().map(str::to_string).collect::<Vec<_>>());
            let sections: Vec<String> = dp.iter().map(|p| p.section.clone()).collect();
            let first_row_line: Option<usize> = dp
                .iter()
                .enumerate()
                .filter(|(i, _)| is_row_index_section(&sections[*i]))
                .map(|(_, p)| p.label_line)
                .min();
            let mut labels: Vec<String> = Vec::new();
            let mut skipped: Vec<String> = Vec::new();
            let known = {
                let form = page_results.last().map(|(form, _, _)| form.clone()).unwrap_or_default();
                trade_label_bank_texts(&doc_lang, &form, &crate::parsing::get_detail_schema_fields(&form, &url, &doc_lang))
            };
            for (i, p) in dp.iter().enumerate() {
                if p.label.trim().is_empty() { continue; }
                let in_row = is_row_index_section(&sections[i]);
                let below_rows = first_row_line.map_or(false, |r| p.label_line > r);
                let id_shaped = crate::utils::ai_utils::value_matches_format(
                    crate::utils::ai_utils::FieldFormat::Identifier,
                    &p.value,
                ) && carries_doc_code(&p.value) && !numbers_something_else(&p.label, &known.names, &known.own_names);
                if in_row || below_rows || !id_shaped {
                    skipped.push(format!("{}='{}'", p.label, p.value));
                    continue;
                }
                let t = humanize_c(&p.label);
                if !labels.iter().any(|e| e == &t) { labels.push(t); }
            }
            if !skipped.is_empty() {
                crate::utils::score_dynamics::record_baseline(
                    "trading.continuation_selfid_skipped",
                    skipped.len() as f32,
                );
                emit_term(&format!(
                    "     🧾 [PAGE CONTINUITY / SELF-ID SCOPE] 자기 문서번호 후보에서 뺀 라벨 {}개: {:?} | 문서번호는 품목 행보다 위의 머리 영역에 서식 코드로 시작하는 값으로 인쇄됩니다. 행 번호 구역('[ Item N ]' 등) 안이나 첫 행 구역보다 아래에 있는 라벨, 서식 코드로 시작하지 않는 값(중량 · 금액 · 계좌번호 · 봉인번호 등)은 이 페이지가 새 문서라는 근거가 되지 않습니다.",
                    skipped.len(),
                    skipped.iter().take(8).collect::<Vec<_>>()
                ));
            }
            if !labels.is_empty() {
                let sid = trade_anchor_banks(
                    &model,
                    &[
                        (TRADE_SELF_ID_LABEL_ANCHOR, crate::logic::TRADE_SELF_ID_LABEL_ANCHOR_ML),
                        (TRADE_REFERENCE_LABEL_ANCHOR, crate::logic::TRADE_REFERENCE_LABEL_ANCHOR_ML),
                    ],
                )
                .await;
                let le = model.get_embedding_batch(labels.clone()).await
                    .unwrap_or_else(|_| vec![vec![0.0; logis_schema::embed_space::EMBED_DIM]; labels.len()]);
                for (i, l) in labels.iter().enumerate() {
                    let ss = crate::utils::ai_utils::max_pool_sim(&le[i], &sid[0]);
                    let rs = crate::utils::ai_utils::max_pool_sim(&le[i], &sid[1]);
                    if ss > rs && ss > self_id_top {
                        self_id_top = ss;
                        let _ = l;
                    }
                }
            }
        }
        let goes_on = ends_before_a_row(&page_htmls[page_idx - 1]);
        let verdict = PageIdentityVerdict {
            title_top,
            self_id_top,
            is_standalone: !goes_on && (title_top > 0.0 || self_id_top > f32::MIN),
        };
        emit_term(&format!(
            "  🧭 [PAGE CONTINUITY] 표제 축: {} | 자기번호 축: {} → {}",
            if verdict.title_top == f32::MIN { "없음".to_string() } else { format!("{:+.4}", verdict.title_top) },
            if verdict.self_id_top == f32::MIN { "없음".to_string() } else { format!("{:+.4}", verdict.self_id_top) },
            if verdict.is_standalone { "독립 문서" } else { "앞 문서의 연속" }
        ));
        {
            if verdict.title_top != f32::MIN {
                crate::utils::score_dynamics::record_baseline("trading.continuation_title_top", verdict.title_top);
            }
            if verdict.self_id_top != f32::MIN {
                crate::utils::score_dynamics::record_baseline("trading.continuation_selfid_top", verdict.self_id_top);
            }
            crate::utils::score_dynamics::record_baseline(
                "trading.continuation_standalone",
                if verdict.is_standalone { 1.0 } else { 0.0 },
            );
            let a = if verdict.title_top == f32::MIN { 0.0 } else { verdict.title_top };
            let b = if verdict.self_id_top == f32::MIN { 0.0 } else { verdict.self_id_top };
            crate::utils::score_dynamics::record_decay(
                "trading.page_identity",
                &[a.max(b), a.min(b)],
            );
        }
        if !verdict.is_standalone {
            let prev_type = page_results.last().map(|(t, _, _)| t.clone()).unwrap_or_default();
            let prev_lang = page_results.last().map(|(_, l, _)| l.clone()).unwrap_or_else(|| doc_lang.clone());
            emit_term(&format!(
                "  🔗 [PAGE CONTINUATION] {}페이지는 표제도 자기 문서번호도 없어 독립 문서가 될 수 없습니다. 앞 문서 '{}' 의 연속으로 처리하며 STEP A(문서분류)를 건너뜁니다.",
                page_idx + 1, prev_type
            ));
            let carry_type = prev_type.clone();
            let carry_lang = prev_lang.clone();
            let (cont_map, cont_last_section) = extract_continuation_page(
                &model, &clean_html_content, &url, &carry_type, &carry_lang,
                &task.id, page_idx, &carry_section, cancellation_token, app_handle, &emit_term,
            ).await?;
            carry_section = cont_last_section;
            page_results.push((carry_type, carry_lang, cont_map));
            continue;
        }
    }
    
    use crate::logic::{TRADE_GROUPS, TRADE_GROUP_CODES as GROUP_CODES, TRADE_DOC_TITLES, trade_code_anchor};

    let doc_lines: Vec<String> = {
        let mut seen: std::collections::HashSet<String> = std::collections::HashSet::new();
        let mut out: Vec<String> = Vec::new();
        let lines: Vec<&str> = light_pug.lines().collect();
        let columns = names_of_columns(&lines);
        for (at, line) in lines.iter().enumerate() {
            let t = match (columns.get(&at), line.find('|')) {
                (Some(names), _) => names.as_str(),
                (None, Some(p)) => line[p + 1..].trim(),
                (None, None) => continue,
            };
            if t.chars().count() < 2 { continue; }
            let key = t.to_string();
            if !seen.insert(key.clone()) { continue; }
            out.push(key);
            if out.len() >= 200 { break; }
        }
        if out.is_empty() {
            out.push(light_pug.chars().take(2000).collect::<String>());
        }
        out
    };
    emit_term(&format!("  🧱 [TRADE QUERY LINES] 판정 대상 라인 {}개", doc_lines.len()));

    let line_embs = model.get_embedding_batch(doc_lines.clone()).await
        .unwrap_or_else(|_| vec![vec![0.0; logis_schema::embed_space::EMBED_DIM]; doc_lines.len()]);

    
    let (has_trade_marker, trade_markers) = trade_structural_evidence(&light_pug);
    if has_trade_marker {
        emit_term(&format!("  🔩 [TRADE STRUCTURE] 국제 표준 포맷 증거 발견: {:?}", trade_markers));
    } else {
        emit_term("  ⚪ [TRADE STRUCTURE] 국제 표준 포맷 증거가 없습니다. (택배 라벨 가능성 열림)");
    }

    let group_phrases: Vec<(String, Vec<String>)> = TRADE_GROUPS
        .iter()
        .map(|(gname, raw)| {
            let mut own: Vec<String> = crate::utils::ai_utils::split_bias_phrases_full(raw);
            for t in crate::utils::ai_utils::trade_group_title_phrases(gname) {
                if !own.iter().any(|e| e.eq_ignore_ascii_case(&t)) { own.push(t); }
            }
            (gname.to_string(), own)
        })
        .collect();
    let mut g_bias_defs: Vec<(String, String, String)> = Vec::new();
    let mut g_prej_defs: Vec<(String, String, String)> = Vec::new();
    let mut g_shared_skipped = 0usize;
    for (gname, phrases) in group_phrases.iter() {
        for p in phrases.iter() {
            g_bias_defs.push(("group".to_string(), gname.clone(), p.clone()));
        }
        for (other, other_phrases) in group_phrases.iter() {
            if other == gname { continue; }
            for p in other_phrases.iter() {
                if phrases.iter().any(|x| x.eq_ignore_ascii_case(p)) { g_shared_skipped += 1; continue; }
                g_prej_defs.push(("group".to_string(), gname.clone(), p.clone()));
            }
        }
    }
    if g_shared_skipped > 0 {
        emit_term(&format!(
            "  🧹 [GROUP SELF-PREJUDICE DROP] 두 그룹이 같은 구를 공유해 자기 판정 구가 자기 편견으로 들어가려 한 자리 {}건을 제외했습니다.",
            g_shared_skipped
        ));
    }

    let mut uniq_group_phrases: Vec<String> = Vec::new();
    for (_, _, p) in g_bias_defs.iter().chain(g_prej_defs.iter()) {
        if !uniq_group_phrases.iter().any(|e| e == p) { uniq_group_phrases.push(p.clone()); }
    }
    let uniq_group_embs = model.get_embedding_batch(uniq_group_phrases.clone()).await
        .unwrap_or_else(|_| vec![vec![0.0; logis_schema::embed_space::EMBED_DIM]; uniq_group_phrases.len()]);
    let group_phrase_emb = |p: &str| -> Vec<f32> {
        match uniq_group_phrases.iter().position(|e| e == p) {
            Some(i) => uniq_group_embs[i].clone(),
            None => vec![0.0f32; logis_schema::embed_space::EMBED_DIM],
        }
    };

    let g_bias_bank: Vec<(String, String, Vec<f32>)> = g_bias_defs.iter()
        .map(|(c, k, p)| (c.clone(), k.clone(), group_phrase_emb(p))).collect();
    let g_prej_bank: Vec<(String, String, Vec<f32>)> = g_prej_defs.iter()
        .map(|(c, k, p)| (c.clone(), k.clone(), group_phrase_emb(p))).collect();
    let group_scores_raw = crate::utils::ai_utils::bank_neutral_key_scores(
        &line_embs, &g_bias_bank, &g_prej_bank,
    );
    let mut group_scores: Vec<(String, f32)> = group_scores_raw;
    if group_scores.is_empty() {
        group_scores.push(("shipping".to_string(), 0.0));
    }
    for (g, s) in group_scores.iter() {
        emit_term(&format!("  📐 [TRADE GROUP] {} | Score(bank-neutral): {:+.4}", g, s));
    }

    let mut best_group = group_scores[0].0.clone();
    let group_margin = group_scores[0].1
        - group_scores.get(1).map(|x| x.1).unwrap_or(group_scores[0].1);

    
    
    
    if best_group == "parcel" && has_trade_marker {
        if let Some((alt, alt_s)) = group_scores.iter().find(|(g, _)| g != "parcel").cloned() {
            emit_term(&format!(
                "  🚫 [TRACKING VETO] 구조 증거 {:?} 가 존재하므로 parcel 을 거부하고 '{}'({:+.4}) 로 교체합니다.",
                trade_markers, alt, alt_s
            ));
            best_group = alt;
        }
    }

    emit_term(&format!("  👑 [TRADE GROUP SELECTED] '{}' | Top: {:+.4} | Margin: {:+.4}",
        best_group, group_scores[0].1, group_margin));

    let mut codes: Vec<&str> = GROUP_CODES.iter()
        .find(|(g, _)| *g == best_group)
        .map(|(_, c)| c.to_vec())
        .unwrap_or_else(|| vec!["Unknown"]);
    // 🌟 [LEAVE-TOP-1-OUT + BACKGROUND SNR] 1위 그룹이 참조 코드 누적 등으로 급등해
    //    평균+표준편차를 팽창시켜 2위 유효 그룹을 가리는 자기 마스킹(z1 > 2.0381)을 방지합니다.
    let (expand_gate, bg_mean, bg_sd) = {
        let mut pos: Vec<f32> = group_scores.iter().map(|(_, s)| *s).filter(|s| *s > 0.0).collect();
        pos.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
        if pos.len() < 4 {
            (0.0f32, 0.0f32, 0.0f32)
        } else {
            let tail = &pos[1..];
            let nt = tail.len() as f32;
            let mu_t = tail.iter().sum::<f32>() / nt;
            let sd_t = (tail.iter().map(|s| (s - mu_t) * (s - mu_t)).sum::<f32>() / nt).sqrt();
            let bg = &pos[2..];
            let nb = bg.len() as f32;
            let mu_b = bg.iter().sum::<f32>() / nb;
            let sd_b = (bg.iter().map(|s| (s - mu_b) * (s - mu_b)).sum::<f32>() / nb).sqrt();
            (mu_t + 1.50 * sd_t, mu_b, sd_b)
        }
    };
    emit_term(&format!(
        "  🚧 [GROUP EXPANSION GATE] Top-1 제외 임계 = {:+.4} (배경 μ={:+.4}, σ={:.4}, SNR>3.0 보조 개방)",
        expand_gate, bg_mean, bg_sd
    ));
    let mut rank_idx = 0usize;
    for (g, s) in group_scores.iter() {
        if g == &best_group { continue; }
        rank_idx += 1;
        let snr_pass = rank_idx == 1 && bg_sd > 1e-4 && ((*s - bg_mean) / bg_sd) > 3.00;
        if *s <= expand_gate && !snr_pass {
            emit_term(&format!(
                "    ⚪ [GROUP EXPANSION SKIP] '{}' ({:+.4}) 는 임계 이하라 코드 후보를 열지 않습니다.",
                g, s
            ));
            continue;
        }
        if g == "parcel" && has_trade_marker { continue; }
        if let Some((_, extra)) = GROUP_CODES.iter().find(|(gn, _)| gn == g) {
            for c in extra.iter() {
                if !codes.iter().any(|x| x == c) { codes.push(c); }
            }
        }
    }

    let mut title_scores: Vec<(String, f32)> = Vec::new();
    let mut declared: Option<String> = None;
    {
        let cands = collect_title_candidates(&light_pug, 0.30);
        emit_term(&format!("  🪪 [TITLE CANDIDATES] 상단 밴드 표제 후보 {}개 수집", cands.len()));
        if !cands.is_empty() {
            let humanize = |raw: &str| -> String {
                let h = crate::utils::ai_utils::humanize_url_token(raw);
                if h.trim().is_empty() { raw.trim().to_string() } else { h }
            };
            let mut label_texts: Vec<String> = Vec::new();
            for c in cands.iter() {
                if c.label.trim().is_empty() { continue; }
                let t = humanize(&c.label);
                if !label_texts.iter().any(|e| e == &t) { label_texts.push(t); }
            }
            let anchor_embs = trade_anchor_banks(
                &model,
                &[
                    (TRADE_TITLE_LABEL_ANCHOR, crate::logic::TRADE_TITLE_LABEL_ANCHOR_ML),
                    (TRADE_REFERENCE_LABEL_ANCHOR, crate::logic::TRADE_REFERENCE_LABEL_ANCHOR_ML),
                    (TRADE_ITEM_ATTRIBUTE_ANCHOR, crate::logic::TRADE_ITEM_ATTRIBUTE_ANCHOR_ML),
                    (TRADE_ROW_MARKER_ANCHOR, crate::logic::TRADE_ROW_MARKER_ANCHOR_ML),
                    (SITE_CHROME_ANCHOR, crate::logic::SITE_CHROME_ANCHOR_ML),
                    (crate::logic::UI_ACTION_ANCHOR, crate::logic::UI_ACTION_ANCHOR_ML),
                ],
            )
            .await;
            let label_embs = if label_texts.is_empty() {
                Vec::new()
            } else {
                model.get_embedding_batch(label_texts.clone()).await
                    .unwrap_or_else(|_| vec![vec![0.0; logis_schema::embed_space::EMBED_DIM]; label_texts.len()])
            };
            let mut label_is_title: std::collections::HashMap<String, bool> =
                std::collections::HashMap::new();
            for (li, lt) in label_texts.iter().enumerate() {
                let ts = crate::utils::ai_utils::max_pool_sim(&label_embs[li], &anchor_embs[0]);
                let rs = crate::utils::ai_utils::max_pool_sim(&label_embs[li], &anchor_embs[1]);
                let is = crate::utils::ai_utils::max_pool_sim(&label_embs[li], &anchor_embs[2]);
                let ch = crate::utils::ai_utils::max_pool_sim(&label_embs[li], &anchor_embs[4]);
                let ac = crate::utils::ai_utils::max_pool_sim(&label_embs[li], &anchor_embs[5]);
                let rival = rs.max(is).max(ch).max(ac);
                let keep = ts > rival;
                label_is_title.insert(lt.clone(), keep);
                emit_term(&format!(
                    "     🏷️ [TITLE LABEL GATE] '{}' | 자기선언 {:.4} vs 경쟁축 {:.4} (참조 {:.4}) → {}",
                    lt, ts, rival, rs,
                    if keep { "표제 후보 유지" } else { "참조/비표제 라벨 → 제외" }
                ));
            }
            // A paper that names its own form is that form. Compared by meaning, a Japanese "marine cargo insurance policy" was a bill of lading.
            let said: Vec<&str> = cands
                .iter()
                .filter(|c| !c.label.trim().is_empty() && label_is_title.get(&humanize(&c.label)).copied().unwrap_or(false))
                .map(|c| c.value.as_str())
                .collect();
            // Most papers say it by their title only. Compared by meaning, "BILL OF LADING" was dropped as a word of the page's frame and the paper read as a
            // packing list
            let heads: Vec<&str> = cands.iter().filter(|c| c.label.trim().is_empty() && c.alone).map(|c| c.value.as_str()).collect();
            declared = crate::utils::ai_utils::declared_trade_code(&said).or_else(|| crate::utils::ai_utils::form_by_title(&heads)).filter(|code| code != "TRACKING");
            // 🌟 [T-1] 값 축 후보를 강가중군과 약가중군으로 나눕니다.
            let mut raw_value_texts: Vec<String> = Vec::new();
            let mut raw_value_is_headless: Vec<bool> = Vec::new();
            for c in cands.iter() {
                let keep = if c.label.trim().is_empty() {
                    true
                } else {
                    label_is_title.get(&humanize(&c.label)).copied().unwrap_or(false)
                };
                if !keep { continue; }
                if !raw_value_texts.iter().any(|e| e == &c.value) {
                    raw_value_texts.push(c.value.clone());
                    raw_value_is_headless.push(c.label.trim().is_empty());
                }
            }
            // 라벨 없는 후보는 6축 경쟁(껍데기·UI액션·품목속성·행구분자·참조)을 통과한 것만 표제 축에 넣습니다.
            let raw_val_embs = if raw_value_texts.is_empty() {
                Vec::new()
            } else {
                model.get_embedding_batch(raw_value_texts.clone()).await
                    .unwrap_or_else(|_| vec![vec![0.0; logis_schema::embed_space::EMBED_DIM]; raw_value_texts.len()])
            };
            let mut value_texts: Vec<String> = Vec::new();
            let mut value_is_headless: Vec<bool> = Vec::new();
            let mut val_embs: Vec<Vec<f32>> = Vec::new();
            for (vi, vt) in raw_value_texts.iter().enumerate() {
                if raw_value_is_headless[vi] && !raw_val_embs[vi].iter().all(|&x| x == 0.0) {
                    let ts = crate::utils::ai_utils::max_pool_sim(&raw_val_embs[vi], &anchor_embs[0]);
                    let rs = crate::utils::ai_utils::max_pool_sim(&raw_val_embs[vi], &anchor_embs[1]);
                    let is = crate::utils::ai_utils::max_pool_sim(&raw_val_embs[vi], &anchor_embs[2]);
                    let rw = crate::utils::ai_utils::max_pool_sim(&raw_val_embs[vi], &anchor_embs[3]);
                    let ch = crate::utils::ai_utils::max_pool_sim(&raw_val_embs[vi], &anchor_embs[4]);
                    let ac = crate::utils::ai_utils::max_pool_sim(&raw_val_embs[vi], &anchor_embs[5]);
                    if ts <= rs.max(is).max(rw).max(ch).max(ac) {
                        emit_term(&format!(
                            "     🧹 [HEADLESS DROP] '{}' | 자기선언 {:.4} <= 경쟁축(껍데기 {:.4} / 액션 {:.4}) → 사이트 껍데기/비표제",
                            vt, ts, ch, ac
                        ));
                        continue;
                    }
                }
                value_texts.push(vt.clone());
                value_is_headless.push(raw_value_is_headless[vi]);
                val_embs.push(raw_val_embs[vi].clone());
            }
            if value_texts.is_empty() {
                emit_term("  ⚪ [TITLE AXIS] 표제 후보가 전부 참조/껍데기 라벨로 판정되어 제목 축을 사용하지 않습니다.");
            } else {
                emit_term(&format!(
                    "  🪪 [TITLE AXIS] 표제 후보 값 {}개: {:?}",
                    value_texts.len(),
                    value_texts.iter().take(8).collect::<Vec<_>>()
                ));
                let (t_bias, t_prej) = crate::logic::trade_title_bank_defs("title");
                emit_term(&format!(
                    "  📖 [TITLE BANK / ML] 서식 전문 {}구 · 교차 편견 {}구 — 12개 언어 전문을 합치고, 같은 전문을 공유하는 쌍둥이 코드(BC↔BK, CA↔COA, PHYTO↔PC, INS↔IP)에서 자기 전문이 자기 편견으로도 들어가 상쇄되던 결함을 함께 막았습니다.",
                    t_bias.len(), t_prej.len()
                ));
                let mut uniq_t: Vec<String> = Vec::new();
                for (_, _, p) in t_bias.iter().chain(t_prej.iter()) {
                    if !uniq_t.iter().any(|e| e == p) { uniq_t.push(p.clone()); }
                }
                let uniq_t_embs = model.get_embedding_batch(uniq_t.clone()).await
                    .unwrap_or_else(|_| vec![vec![0.0; logis_schema::embed_space::EMBED_DIM]; uniq_t.len()]);
                let t_emb = |p: &str| -> Vec<f32> {
                    match uniq_t.iter().position(|e| e == p) {
                        Some(i) => uniq_t_embs[i].clone(),
                        None => vec![0.0f32; logis_schema::embed_space::EMBED_DIM],
                    }
                };
                let t_bias_bank: Vec<(String, String, Vec<f32>)> = t_bias.iter()
                    .map(|(c, k, p)| (c.clone(), k.clone(), t_emb(p))).collect();
                let t_prej_bank: Vec<(String, String, Vec<f32>)> = t_prej.iter()
                    .map(|(c, k, p)| (c.clone(), k.clone(), t_emb(p))).collect();
                // 🌟 [T-1] 라벨 없는 후보의 바닥 판정을 여기서도 가중치로 전환합니다.
                //
                //  ── 판정 근거는 resolve_title_values_weighted 와 동일합니다 ──
                //   자기선언 앵커와의 코사인 분포에서 평균을 바닥으로 삼고,
                //   미달분은 min-max 백분위를 가중치로 부여합니다.
                //   새 상수를 만들지 않기 위해 두 곳이 같은 규칙을 씁니다.
                let title_anchor_bank = &anchor_embs[0];
                let mut self_decl: Vec<f32> = Vec::with_capacity(value_texts.len());
                for (vi, _) in value_texts.iter().enumerate() {
                    if val_embs[vi].iter().all(|&x| x == 0.0) {
                        self_decl.push(f32::MIN);
                    } else {
                        self_decl.push(crate::utils::ai_utils::max_pool_sim(
                            &val_embs[vi], title_anchor_bank,
                        ));
                    }
                }
                let live: Vec<f32> = self_decl.iter().cloned().filter(|s| *s > f32::MIN).collect();
                let t_floor = if live.len() < 4 {
                    0.0f32
                } else {
                    live.iter().sum::<f32>() / (live.len() as f32)
                };
                let (t_min, t_max) = if live.is_empty() {
                    (0.0f32, 0.0f32)
                } else {
                    (
                        live.iter().cloned().fold(f32::MAX, f32::min),
                        live.iter().cloned().fold(f32::MIN, f32::max),
                    )
                };

                let mut strong_embs: Vec<Vec<f32>> = Vec::new();
                let mut weak_embs: Vec<Vec<f32>> = Vec::new();
                let mut weak_w_max = 0.0f32;
                let mut weak_names: Vec<String> = Vec::new();
                for (vi, v) in value_texts.iter().enumerate() {
                    // 라벨이 표제로 확정된 후보는 바닥 판정 대상이 아니므로 항상 강가중입니다.
                    if !value_is_headless[vi] || self_decl[vi] == f32::MIN || self_decl[vi] >= t_floor {
                        strong_embs.push(val_embs[vi].clone());
                        continue;
                    }
                    let span = (t_max - t_min).max(1e-6);
                    let w = ((self_decl[vi] - t_min) / span).clamp(0.0, 1.0);
                    if w > weak_w_max { weak_w_max = w; }
                    weak_embs.push(val_embs[vi].clone());
                    weak_names.push(format!("{}(w{:.2})", v, w));
                }

                if !strong_embs.is_empty() {
                    title_scores = crate::utils::ai_utils::bank_neutral_key_scores(
                        &strong_embs, &t_bias_bank, &t_prej_bank,
                    );
                }
                // 🌟 [T-1 / 약가중 합성] 약가중군을 독립 채점한 뒤 가중 합산합니다.
                //
                //  ── 실측 표적 ──
                //   SA 문서에서 'Shipping Advice' 가 이 경로로 되살아납니다.
                //   그 값은 TRADE_DOC_TITLES 의 ("SA", "shipping advice") 와
                //   사실상 동일 문자열이므로 약가중이어도 SA 코드 점수를
                //   본문 축이 뒤집을 수 없는 수준으로 끌어올립니다.
                if !weak_embs.is_empty() && weak_w_max > 0.0 {
                    let weak_scores = crate::utils::ai_utils::bank_neutral_key_scores(
                        &weak_embs, &t_bias_bank, &t_prej_bank,
                    );
                    emit_term(&format!(
                        "  🪶 [TITLE WEAK MERGE] 바닥({:.4}) 미달 후보 {}개를 가중치 {:.3} 로 표제 축에 합류시킵니다: {:?}",
                        t_floor, weak_embs.len(), weak_w_max,
                        weak_names.iter().take(6).collect::<Vec<_>>()
                    ));
                    if title_scores.is_empty() {
                        title_scores = weak_scores
                            .into_iter()
                            .map(|(c, s)| (c, s * weak_w_max))
                            .collect();
                    } else {
                        for (c, s) in weak_scores.into_iter() {
                            match title_scores.iter_mut().find(|(tc, _)| *tc == c) {
                                Some(slot) => slot.1 += s * weak_w_max,
                                None => title_scores.push((c, s * weak_w_max)),
                            }
                        }
                    }
                    title_scores.sort_by(|a, b| {
                        b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal)
                    });
                }
                for (c, s) in title_scores.iter().take(6) {
                    emit_term(&format!("     📐 [TITLE AXIS] {} | Score: {:+.4}", c, s));
                }
                // 🌟 [SDS 계측] 표제 축의 감쇠 곡선과 바닥을 남깁니다.
                {
                    let arr: Vec<f32> = title_scores.iter().map(|(_, s)| *s).collect();
                    if arr.len() >= 2 {
                        crate::utils::score_dynamics::record_decay("trading.title_axis", &arr);
                    }
                    crate::utils::score_dynamics::record_baseline("trading.title_floor", t_floor);
                }
            }
        }
    }
    // 🌟 [TITLE RESCUE] 제목 축 승자가 그룹 후보 밖이면 후보로 편입합니다.
    //    그룹 판정이 틀렸을 때의 유일한 복구 경로입니다.
    if let Some((tc, ts)) = title_scores.first().cloned() {
        let second = title_scores.get(1).map(|x| x.1).unwrap_or(ts);
        if ts > 0.0 && ts > second && !codes.iter().any(|x| *x == tc.as_str()) {
            if let Some(entry) = TRADE_DOC_TITLES.iter().find(|(c, _)| *c == tc.as_str()) {
                emit_term(&format!(
                    "  🛟 [TITLE RESCUE] 제목 축 승자 '{}' ({:+.4}, 2위 대비 {:+.4}) 가 그룹 후보에 없어 편입합니다.",
                    tc, ts, ts - second
                ));
                codes.push(entry.0);
            }
        }
    }
    emit_term(&format!("  🎯 [TRADE CODE CANDIDATES] {}개 {:?}", codes.len(), codes));

    
    let code_phrases: Vec<(String, Vec<String>)> = codes
        .iter()
        .map(|c| {
            let mut own: Vec<String> = crate::utils::ai_utils::split_bias_phrases_full(trade_code_anchor(c));
            for t in crate::utils::ai_utils::trade_code_title_phrases(c) {
                if !own.iter().any(|e| e.eq_ignore_ascii_case(&t)) { own.push(t); }
            }
            (c.to_string(), own)
        })
        .collect();
    let mut c_bias_defs: Vec<(String, String, String)> = Vec::new();
    let mut c_prej_defs: Vec<(String, String, String)> = Vec::new();
    let mut c_shared_skipped = 0usize;
    for (c, phrases) in code_phrases.iter() {
        for p in phrases.iter() {
            c_bias_defs.push(("code".to_string(), c.clone(), p.clone()));
        }
        for (other, other_phrases) in code_phrases.iter() {
            if other == c { continue; }
            for p in other_phrases.iter() {
                if phrases.iter().any(|x| x.eq_ignore_ascii_case(p)) { c_shared_skipped += 1; continue; }
                c_prej_defs.push(("code".to_string(), c.clone(), p.clone()));
            }
        }
    }
    if c_shared_skipped > 0 {
        emit_term(&format!(
            "  🧹 [CODE SELF-PREJUDICE DROP] 같은 전문을 공유하는 코드 쌍에서 자기 판정 구가 자기 편견으로 들어가려 한 자리 {}건을 제외했습니다.",
            c_shared_skipped
        ));
    }

    let mut uniq_code_phrases: Vec<String> = Vec::new();
    for (_, _, p) in c_bias_defs.iter().chain(c_prej_defs.iter()) {
        if !uniq_code_phrases.iter().any(|e| e == p) { uniq_code_phrases.push(p.clone()); }
    }
    let uniq_code_embs = model.get_embedding_batch(uniq_code_phrases.clone()).await
        .unwrap_or_else(|_| vec![vec![0.0; logis_schema::embed_space::EMBED_DIM]; uniq_code_phrases.len()]);
    let code_phrase_emb = |p: &str| -> Vec<f32> {
        match uniq_code_phrases.iter().position(|e| e == p) {
            Some(i) => uniq_code_embs[i].clone(),
            None => vec![0.0f32; logis_schema::embed_space::EMBED_DIM],
        }
    };

    let c_bias_bank: Vec<(String, String, Vec<f32>)> = c_bias_defs.iter()
        .map(|(c, k, p)| (c.clone(), k.clone(), code_phrase_emb(p))).collect();
    let c_prej_bank: Vec<(String, String, Vec<f32>)> = c_prej_defs.iter()
        .map(|(c, k, p)| (c.clone(), k.clone(), code_phrase_emb(p))).collect();
    let mut code_scores: Vec<(String, f32)> = crate::utils::ai_utils::bank_neutral_key_scores(
        &line_embs, &c_bias_bank, &c_prej_bank,
    );
    if code_scores.is_empty() {
        code_scores.push((codes[0].to_string(), 0.0));
    }
    if !title_scores.is_empty() {
        // 🌟 [T-1 / 역분산 융합] 고정 가중치 2.0 을 축 SNR 비율로 스케일링합니다.
        //
        //  ── 2.0 의 출처와 한계 ──
        //   기존 주석: "실측 제목 축 마진(1.3076)이 바디 축 최대 왜곡(약 1.1)보다
        //   커지도록 한 값". 즉 특정 문서 한 건에서 유도한 상수입니다.
        //   제목 축이 그 문서보다 약한 문서에서는 과대 가중이 되고,
        //   그 결과 약한 표제가 본문 축의 정당한 판정을 뒤엎을 수 있습니다.
        //
        //  ── 왜 SNR 비율인가 ──
        //   두 축의 점수는 척도가 다릅니다(본문은 bank-neutral surprisal,
        //   제목은 bank-neutral title). 절대값 비교가 불가능하므로
        //   각 축 내부에서 무차원량을 뽑아야 합니다.
        //     신호 = 1위 − 꼬리 중앙값
        //     잡음 = 꼬리(2위 이하) 표준편차
        //   두 SNR 의 비율은 척도 불변이며, 제목 축이 본문 축만큼 변별력이
        //   있을 때 1.0 이 됩니다.
        //
        //  ── 왜 상한을 1.0 으로 두는가 ──
        //   이것은 튜닝 상수가 아니라 안전 규칙입니다.
        //   '기존 동작(2.0)을 초과하지 않는다' 를 보장하면
        //   제목 축이 강한 문서(SR, CI)에서 회귀가 구조적으로 불가능해집니다.
        //   즉 이 변경은 '제목 축이 약할 때만 감쇠' 라는 단방향입니다.
        //
        //  ── SNR 을 구할 수 없으면 ──
        //   axis_snr 이 None(후보 3개 미만 또는 꼬리 균일)이면
        //   기존 상수 2.0 을 그대로 씁니다. 냉간 시작 원칙과 동일한 폴백입니다.
        let title_weight = {
            let t_arr: Vec<f32> = title_scores.iter().map(|(_, s)| *s).collect();
            let b_arr: Vec<f32> = code_scores.iter().map(|(_, s)| *s).collect();
            match (
                crate::utils::ai_utils::axis_snr(&t_arr),
                crate::utils::ai_utils::axis_snr(&b_arr),
            ) {
                (Some(t_snr), Some(b_snr)) if b_snr > 1e-6 => {
                    let ratio = (t_snr / b_snr).clamp(0.0, 1.0);
                    emit_term(&format!(
                        "  📐 [TITLE AXIS CONFIDENCE] 제목 축 SNR {:.4} / 본문 축 SNR {:.4} = 비율 {:.4} → 융합 가중치 {:.4} (상한 2.0)",
                        t_snr, b_snr, ratio, 2.0 * ratio
                    ));
                    crate::utils::score_dynamics::record_baseline("trading.title_snr", t_snr);
                    crate::utils::score_dynamics::record_baseline("trading.body_snr", b_snr);
                    crate::utils::score_dynamics::record_baseline("trading.title_weight", 2.0 * ratio);
                    2.0f32 * ratio
                }
                _ => {
                    emit_term("  📐 [TITLE AXIS CONFIDENCE] 축 SNR 을 산출할 수 없어 기존 가중치 2.0 을 유지합니다.");
                    2.0f32
                }
            }
        };
        let mut merged = 0usize;
        for (cname, cs) in code_scores.iter_mut() {
            if let Some((_, ts)) = title_scores.iter().find(|(t, _)| t == cname) {
                *cs += title_weight * ts;
                merged += 1;
            }
        }
        code_scores.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        emit_term(&format!(
            "  🪪 [TITLE AXIS MERGE] 본문 축에 제목 축(가중치 {:.4})을 합산했습니다. (코드 {}개)",
            title_weight, merged
        ));
    }
    for (c, s) in code_scores.iter() {
        emit_term(&format!("    📐 [TRADE CODE] {} | Score(bank-neutral + title): {:+.4}", c, s));
    }

    
    
    if has_trade_marker {
        let before = code_scores.len();
        code_scores.retain(|(c, _)| c != "TRACKING");
        if code_scores.len() != before {
            emit_term("    🚫 [TRACKING VETO / CODE] 구조 증거가 있어 TRACKING 을 코드 후보에서 제거했습니다.");
        }
        if code_scores.is_empty() {
            code_scores.push(("CI".to_string(), 0.0));
        }
    }

    let cosine_code = code_scores[0].0.clone();
    let code_margin = code_scores[0].1
        - code_scores.get(1).map(|x| x.1).unwrap_or(code_scores[0].1);
    emit_term(&format!("  👑 [TRADE CODE COSINE] '{}' | Top: {:+.4} | Margin: {:+.4}",
        cosine_code, code_scores[0].1, code_margin));

    
    
    
    let doc_type = if let Some(code) = declared {
        emit_term(&format!("  🪪 [TRADE CODE DECLARED] 서류가 제 종류를 '{}' 라고 밝힙니다. (코사인은 '{}')", code, cosine_code));
        code
    } else if codes.len() == 1 {
        emit_term(&format!("  ⚡ [TRADE CODE DETERMINISTIC] 그룹 '{}' 의 코드가 1개뿐이라 LLM 호출을 생략합니다.", best_group));
        cosine_code
    } else if code_margin > 0.01 {
        emit_term(&format!("  ⚡ [TRADE CODE DETERMINISTIC] 코사인 마진 {:+.4} 로 '{}' 확정. LLM 호출을 생략합니다.", code_margin, cosine_code));
        cosine_code
    } else {
        emit_term(&format!("  ⚠️ [TRADE CODE AMBIGUOUS] 코사인 마진 {:+.4} 부족. 그룹 '{}' 내 {}개 코드로 LLM 재판정합니다.",
            code_margin, best_group, codes.len()));
        model.secure_vram_relay(crate::model::ModelSize::Qwen3_5, None, Some(cancellation_token.clone()), false, None).await?;
        
        
        let base_prompt = crate::prompts::page_type_prompt("shipping");
        let scoped_prompt = {
            let mut s = String::from("[VECTOR EVIDENCE]
    The vector engine scored this document against candidate codes:
    ");
            for (c, sc) in &code_scores {
                s.push_str(&format!("- {} (vector score {:.4})
    ", c, sc));
            }
            s.push_str(&format!("
    {}", base_prompt));
            s
        };
        let picked = if let Some(gen) = model.qwen3_5_generator.lock().await.as_mut() {
            let params = crate::openai_types::ChatCompletionParameters {
                messages: vec![
                    crate::openai_types::ChatCompletionRequestMessage::System(
                        crate::openai_types::ChatCompletionRequestSystemMessage {
                            content: format!("[PUG CONTENT]
    {}", light_pug),
                            name: None,
                        },
                    ),
                    crate::openai_types::ChatCompletionRequestMessage::User(
                        crate::openai_types::ChatCompletionRequestUserMessage {
                            content: crate::openai_types::ChatCompletionRequestUserMessageContent::Text(
                                scoped_prompt,
                            ),
                            name: None,
                        },
                    ),
                ],
                model: "qwen3.5".to_string(),
                max_tokens: Some(1024),
                temperature: Some(0.0),
                top_p: Some(0.95),
                ..Default::default()
            };

            let res = gen
                .generate(
                    params,
                    Some(cancellation_token.clone()),
                    Some(format!("{}_{}_doctype", task.id, page_label)),
                    None,
                    None,
                    None,
                )
                .await?;
            let parsed = crate::parsing::parse_json_from_llm(&res);
            parsed
                .get("type")
                .or_else(|| parsed.get("doc_type"))
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .trim()
                .to_string()
        } else {
            String::new()
        };
        if !picked.is_empty() && codes.iter().any(|c| *c == picked.as_str()) {
            emit_term(&format!("  🤖 [TRADE CODE LLM] LLM 이 '{}' 로 확정했습니다.", picked));
            picked
        } else {
            if !picked.is_empty() {
                emit_term(&format!("  🚫 [TRADE CODE LLM REJECT] LLM 이 반환한 '{}' 는 그룹 '{}' 후보에 없어 폐기합니다.", picked, best_group));
            }
            cosine_code
        }
    };

    emit_term(&format!("[TRADING STEP A] ✅ Document classified as: {} (group: {})", doc_type, best_group));
    crate::utils::score_dynamics::refine_primary(&doc_type);
    emit_term("[TRADING STEP B] Running PLINKO field assignment before LLM...");

    // 🌟 [OTHER PARTIES SLOT] 스키마는 9개 카테고리인데 여기만 8개였습니다.
    //    실측: ⚠️ [PLINKO WRITE MISS] 'party_address' (cat: 'other_parties') 를 기록할 루트 슬롯을 찾지 못했습니다.
    //    forwarder / carrier / bank / agent 등 sender·recipient 가 아닌 당사자가 전부 이 버킷입니다.
    // 🌟 [CATEGORY / SINGLE SOURCE] 카테고리 목록을 logic.rs 하나로 접습니다.
    //
    //  ── 무엇이 문제였나 ──
    //   trade_field_category 는 20갈래(customs / inspection / insurance / settlement /
    //   hazmat / origin / compliance / charges / test_results / findings_and_damage /
    //   account_ledger 포함)를 돌려주는데, 이 배열은 10개만 적혀 있었습니다.
    //   그래서 그 11개 카테고리로 라우팅된 필드는
    //     ⚠️ [PLINKO WRITE MISS] '...' (cat: 'customs') 를 기록할 루트 슬롯을 찾지 못했습니다.
    //   로 전량 폐기되고, LLM 카테고리 순회 대상에서도 빠져 두 번 소실되었습니다.
    //
    //  ── insurance 버킷 오염의 정체 ──
    //   CI overlay 의 financials.insurance 는 '보험료 라인' 입니다.
    //   그런데 trade_field_category 의 명시 매핑에 'insurance' 필드명이 없어
    //   규칙 폴백의 f.contains("insur") 에 걸려 'insurance' 카테고리가 됩니다.
    //   그 카테고리가 순회 대상이 아니었으므로 값이 엉뚱한 곳으로 흘렀고,
    //   검수에서 "insurance 버킷에 cargo 값(4/20)이 중복 복제" 로 관측되었습니다.
    //   목록을 단일화하면 그 필드는 정상적으로 insurance 슬롯을 갖게 되고,
    //   아래 [FINANCIAL ALIAS GUARD] 가 이름 충돌 자체를 없앱니다.
    //
    //  ── 배열 여부 판정 ──
    //   logic::is_trade_array_category 가 이미 소유한 사실이므로 여기에 복제하지 않습니다.
    let categories: Vec<&'static str> = crate::logic::TRADE_EXTRACTION_CATEGORIES.to_vec();
    let mut final_data_map = serde_json::Map::new();
    for c in categories.iter() {
        if crate::logic::is_trade_array_category(c) {
            // items 만 레거시 소비처(merge_trading_page_map / hoist_array_identifiers)가
            // line_items 라는 이름을 읽습니다. 나머지 배열은 카테고리명을 그대로 씁니다.
            let key = if *c == "items" { "line_items" } else { *c };
            final_data_map.insert(key.to_string(), json!([]));
        } else {
            final_data_map.insert(c.to_string(), json!({}));
        }
    }
    emit_term(&format!(
        "  🗂️ [CATEGORY SLOTS] logic::TRADE_EXTRACTION_CATEGORIES 기준 {}개 슬롯 생성 (배열 {}개)",
        categories.len(),
        categories.iter().filter(|c| crate::logic::is_trade_array_category(c)).count()
    ));
    final_data_map.insert("header".to_string(), json!({"doc_type": doc_type.clone()}));

    let content_pug = {
        let full_pug =
            parsing::convert_to_clean_pug(&clean_html_content, PugMode::ListMode, Some(&url));
        model
            .truncate_pug_context(&full_pug, true, 2000, None)
            .await
    };
    let pug_lines: Vec<String> = content_pug.lines().map(|s| s.to_string()).collect();
    let pug_lines_ref: Vec<&str> = pug_lines.iter().map(|s| s.as_str()).collect();

    
    let (mut detail_pairs, recovered) = page_pairs(&pug_lines);
    if recovered > 0 {
        emit_term(&format!(
            "  🧭 [SECTION RECOVERY v2] 직전 미소비 텍스트 행으로 섹션 {}개 복원 (동일 라벨 중복 구분 가능)",
            recovered
        ));
    }
    emit_term(&format!("  🧷 [TRADING PAIR] 구조적 라벨-값 페어 {}개 확보", detail_pairs.len()));
    for p in &detail_pairs {
        emit_term(&format!(
            "    Line {} | Section: '{}' | Label: '{}' | Value: '{}'",
            p.primary_line + 1, p.section, p.label, p.value
        ));
    }

    
    
    let trade_fields = crate::parsing::get_detail_schema_fields(&doc_type, &url, &doc_lang);
    emit_term(&format!("  📐 [TRADING SCHEMA] doc_type '{}' 에 대응하는 스키마 필드 {}개 로드", doc_type, trade_fields.len()));

    let TradeLabelBanks {
        names: t_field_names,
        own_names: t_own_names,
        label_texts: t_label_texts,
        label_weights: t_label_weights,
        label_embs: t_label_embs,
        prej_raw: t_prej_raw,
        prej_embs: t_prej_embs,
    } = build_trade_label_banks(&model, &doc_lang, &doc_type, &trade_fields, &emit_term, true).await;
    let names_of = |field: &str| t_field_names.iter().position(|name| name == field).map(|f| t_own_names[f].clone());
    let unsaid = said_without_a_colon(&pug_lines, &detail_pairs, &doc_type, &t_field_names, &names_of);
    for p in &unsaid {
        emit_term(&format!("    ✍️ [SAID WITHOUT A COLON] Line {} | Section: '{}' | Label: '{}' | Value: '{}'", p.primary_line + 1, p.section, p.label, p.value));
    }
    detail_pairs.extend(unsaid);
    detail_pairs.sort_by_key(|p| p.primary_line);

    
    let mut unique_labels: Vec<String> = Vec::new();
    let mut unique_leaf: Vec<String> = Vec::new();
    let mut unique_section: Vec<String> = Vec::new();
    let mut unique_qualified: Vec<bool> = Vec::new();
    let mut label_count: std::collections::HashMap<String, usize> = std::collections::HashMap::new();
    for p in &detail_pairs { *label_count.entry(p.label.clone()).or_insert(0) += 1; }

    let mut pair_phrases: Vec<String> = Vec::with_capacity(detail_pairs.len());
    let mut qualified = 0usize;
    for p in &detail_pairs {
        let dup = label_count.get(&p.label).copied().unwrap_or(0) > 1;
        if dup && !p.section.trim().is_empty() {
            pair_phrases.push(format!("{} {}", p.section.trim(), p.label));
            qualified += 1;
        } else {
            pair_phrases.push(p.label.clone());
        }
    }
    if qualified > 0 {
        emit_term(&format!(
            "  🏷️ [SECTION-QUALIFIED] 중복 라벨 {}개를 '섹션 + 라벨' 로 한정했습니다. (동일 라벨 접합 방지)",
            qualified
        ));
    }
    for (pi, ph) in pair_phrases.iter().enumerate() {
        if unique_labels.iter().any(|e| e == ph) { continue; }
        unique_labels.push(ph.clone());
        unique_leaf.push(detail_pairs[pi].label.clone());
        unique_section.push(detail_pairs[pi].section.trim().to_string());
        unique_qualified.push(
            label_count.get(&detail_pairs[pi].label).copied().unwrap_or(0) > 1
        );
    }

    let mut assigned_fields: std::collections::HashMap<String, String> = std::collections::HashMap::new();
    let mut party_evidence: Option<PartySectionEvidence> = None;

    if !unique_labels.is_empty() && !t_field_names.is_empty() {
        // 🌟 [LABEL SURFACE] 'measurement_cbm' 같은 식별자 라벨은 단어 표기로 펼쳐 임베딩합니다.
        let leaf_surfaces: Vec<String> = unique_leaf.iter().map(|l| crate::utils::ai_utils::label_embed_surface(l)).collect();
        let leaf_embs = model.get_embedding_batch(leaf_surfaces).await
            .unwrap_or_else(|_| vec![vec![0.0; logis_schema::embed_space::EMBED_DIM]; unique_leaf.len()]);
        let section_texts: Vec<String> = unique_section.iter()
            .map(|s| if s.is_empty() { " ".to_string() } else { s.clone() })
            .collect();
        let section_embs = model.get_embedding_batch(section_texts.clone()).await
            .unwrap_or_else(|_| vec![vec![0.0; logis_schema::embed_space::EMBED_DIM]; section_texts.len()]);

        
        let mut phrase_single: Vec<String> = vec![String::new(); unique_labels.len()];
        let mut phrase_multi: Vec<String> = vec![String::new(); unique_labels.len()];
        let mut phrase_line: Vec<usize> = vec![0usize; unique_labels.len()];
        let mut multi_section: Vec<String> = vec![String::new(); unique_labels.len()];
        for (pi, ph) in pair_phrases.iter().enumerate() {
            let h = match unique_labels.iter().position(|u| u == ph) { Some(v) => v, None => continue };
            let p = &detail_pairs[pi];
            if phrase_single[h].is_empty() && !p.value.trim().is_empty() {
                phrase_single[h] = p.value.clone();
                phrase_line[h] = p.primary_line;
                multi_section[h] = p.section.trim().to_string();
            }
            let av = p.value_all.trim();
            if av.is_empty() { continue; }
            if phrase_multi[h].contains(av) { continue; }
            // 섹션이 다르면 접합하지 않습니다.
            let same_scope = multi_section[h].is_empty()
                || p.section.trim().is_empty()
                || multi_section[h] == p.section.trim();
            if !same_scope {
                continue;
            }
            if phrase_multi[h].is_empty() {
                phrase_multi[h] = av.to_string();
            } else {
                phrase_multi[h].push(' ');
                phrase_multi[h].push_str(av);
            }
        }

        let (label_self_cos, label_ref_cos) = {
            let self_phrases = crate::logic::anchor_phrases(
                TRADE_SELF_ID_LABEL_ANCHOR,
                crate::logic::TRADE_SELF_ID_LABEL_ANCHOR_ML,
            );
            let ref_phrases = crate::logic::anchor_phrases(
                TRADE_REFERENCE_LABEL_ANCHOR,
                crate::logic::TRADE_REFERENCE_LABEL_ANCHOR_ML,
            );
            let mut uniq: Vec<String> = Vec::new();
            for p in self_phrases.iter().chain(ref_phrases.iter()) {
                if !uniq.iter().any(|e| e == p) { uniq.push(p.clone()); }
            }
            let uniq_embs = model.get_embedding_batch(uniq.clone()).await
                .unwrap_or_else(|_| vec![vec![0.0; logis_schema::embed_space::EMBED_DIM]; uniq.len()]);
            let emb_of = |p: &str| -> Vec<f32> {
                match uniq.iter().position(|e| e == p) {
                    Some(i) => uniq_embs[i].clone(),
                    None => vec![0.0f32; logis_schema::embed_space::EMBED_DIM],
                }
            };
            let self_embs: Vec<Vec<f32>> = self_phrases.iter().map(|p| emb_of(p)).collect();
            let ref_embs: Vec<Vec<f32>> = ref_phrases.iter().map(|p| emb_of(p)).collect();
            let gate_surface: Vec<String> = unique_labels.iter().map(|l| {
                let s: String = l.chars()
                    .map(|c| if c == '_' || c == '-' || c == '.' || c == '/' { ' ' } else { c })
                    .collect();
                s.split_whitespace().collect::<Vec<_>>().join(" ").trim().to_lowercase()
            }).collect();
            let gate_embs = model.get_embedding_batch(gate_surface.clone()).await
                .unwrap_or_else(|_| vec![vec![0.0; logis_schema::embed_space::EMBED_DIM]; gate_surface.len()]);
            let mut sc: Vec<f32> = vec![f32::MIN; unique_labels.len()];
            let mut rc: Vec<f32> = vec![f32::MIN; unique_labels.len()];
            for h in 0..unique_labels.len() {
                // 원 라벨 임베딩과 정규화 표기 임베딩 중 '참조 신호가 살아 있는 쪽' 을 씁니다.
                // 둘 다 보되 max 를 취하므로, 표기 차이로 신호가 죽는 경우만 구제됩니다.
                let mut s_best = f32::MIN;
                let mut r_best = f32::MIN;
                if !leaf_embs[h].iter().all(|&v| v == 0.0) {
                    s_best = crate::utils::ai_utils::max_pool_sim(&leaf_embs[h], &self_embs);
                    r_best = crate::utils::ai_utils::max_pool_sim(&leaf_embs[h], &ref_embs);
                }
                if !gate_embs[h].iter().all(|&v| v == 0.0) {
                    let s2 = crate::utils::ai_utils::max_pool_sim(&gate_embs[h], &self_embs);
                    let r2 = crate::utils::ai_utils::max_pool_sim(&gate_embs[h], &ref_embs);
                    // 두 표기 중 '참조 - 자기' 격차가 큰 쪽을 채택합니다.
                    // 격차가 큰 표기가 그 라벨의 방향성을 더 선명하게 담고 있습니다.
                    let d1 = if s_best == f32::MIN { f32::MIN } else { r_best - s_best };
                    let d2 = r2 - s2;
                    if d1 == f32::MIN || d2.abs() > d1.abs() {
                        s_best = s2;
                        r_best = r2;
                    }
                }
                sc[h] = s_best;
                rc[h] = r_best;
            }
            (sc, rc)
        };
        let is_self_id_field = |name: &str| -> bool {
            let n = name.trim().to_lowercase();
            n == "doc_number" || n == "document_number"
        };
        let mut self_id_gate_logged = 0usize;
        // 🌟 [DOC-CODE PREFIX] 값의 선두 알파벳을 국제 문서코드로 해석합니다.
        //    SELF-ID ANCHOR 와 FOREIGN REF SKIP 이 같은 판정을 공유합니다.
        let leading_code = |v: &str| {
            let head: String = v.trim().chars().take_while(|c| c.is_alphabetic()).collect();
            if head.is_empty() { return None; }
            crate::utils::bias_schema::canonical_trade_doc_code(&head)
        };
        let self_id_anchor_label: Option<usize> = {
            // ── 1단계: 문서코드 접두어 일치 (결정론) ──
            let mut prefix_hits: Vec<usize> = Vec::new();
            for h in 0..unique_labels.len() {
                let v = phrase_single[h].trim();
                if v.is_empty() { continue; }
                if !crate::utils::ai_utils::value_matches_format(
                    crate::utils::ai_utils::FieldFormat::Identifier, v,
                ) { continue; }
                if let Some(code) = leading_code(v) {
                    if crate::logic::same_trade_doc(code, doc_type.as_str()) && !numbers_something_else(&unique_leaf[h], &t_field_names, &t_own_names) {
                        prefix_hits.push(h);
                    }
                }
            }
            // A bill of lading calls its own number "B/L No.", the name by which other papers refer to it. By meaning alone the number of its container had won
            let own_reference = crate::logic::trade_reference_field_of(&doc_type).and_then(|field| t_field_names.iter().position(|name| name == field));
            if let Some(f) = own_reference.filter(|_| prefix_hits.is_empty()) {
                prefix_hits.extend((0..unique_labels.len()).filter(|&h| !is_row_index_section(&unique_section[h]) && is_own_name(&unique_leaf[h], &t_own_names[f])
                    && one_number(&phrase_single[h]).is_some_and(|v| crate::utils::ai_utils::value_matches_format(crate::utils::ai_utils::FieldFormat::Identifier, v))));
            }
            // ── 2단계: 접두어 후보가 여럿이거나 없을 때만 코사인 격차로 가림 ──
            let pick_by_gap = |cands: &[usize]| -> Option<usize> {
                let mut best: Option<(usize, f32)> = None;
                for &h in cands {
                    if label_self_cos[h] == f32::MIN { continue; }
                    let gap = label_self_cos[h] - label_ref_cos[h];
                    match best {
                        Some((_, g)) if g >= gap => {}
                        _ => best = Some((h, gap)),
                    }
                }
                best.map(|(h, _)| h)
            };
            if prefix_hits.len() == 1 {
                let h = prefix_hits[0];
                emit_term(&format!(
                    "  🪪 [SELF-ID ANCHOR / DOC-CODE] '{}' 를 자기 문서번호로 확정합니다. | 값 \"{}\" 의 접두어나 라벨이 이 문서의 doc_type '{}' 와 일치합니다.",
                    unique_labels[h], phrase_single[h], doc_type
                ));
                Some(h)
            } else if prefix_hits.len() > 1 {
                let h = pick_by_gap(&prefix_hits).unwrap_or(prefix_hits[0]);
                emit_term(&format!(
                    "  🪪 [SELF-ID ANCHOR / DOC-CODE TIE] 접두어가 '{}' 인 라벨이 {}개입니다. 자기선언-타문서참조 격차가 최대인 '{}' 를 선택합니다. | Value: \"{}\"",
                    doc_type, prefix_hits.len(), unique_labels[h], phrase_single[h]
                ));
                Some(h)
            } else {
                // 접두어 규약을 따르지 않는 서식(순수 숫자 번호 등)은 코사인으로 폴백합니다.
                let mut cands: Vec<usize> = Vec::new();
                let first_row_line: Option<usize> = (0..unique_labels.len())
                    .filter(|&h| is_row_index_section(&unique_section[h]) && !phrase_single[h].trim().is_empty())
                    .map(|h| phrase_line[h])
                    .min();
                let mut row_scoped: Vec<String> = Vec::new();
                for h in 0..unique_labels.len() {
                    if label_self_cos[h] == f32::MIN { continue; }
                    if label_self_cos[h] <= label_ref_cos[h] { continue; }
                    if is_row_index_section(&unique_section[h])
                        || first_row_line.map_or(false, |r| phrase_line[h] > r)
                    {
                        row_scoped.push(unique_labels[h].clone());
                        continue;
                    }
                    let v = phrase_single[h].trim();
                    if v.is_empty() { continue; }
                    if !crate::utils::ai_utils::value_matches_format(
                        crate::utils::ai_utils::FieldFormat::Identifier, v,
                    ) { continue; }
                    // 타 문서코드 접두어를 가진 값은 명시적으로 배제합니다.
                    // (CI-, PO-, LC- 가 자기 번호로 승격되는 경로를 코사인 단계에서 차단)
                    if let Some(code) = leading_code(v) {
                        if !crate::logic::same_trade_doc(code, doc_type.as_str()) { continue; }
                    }
                    if !self_id_value_possible(&unique_labels[h], v) || numbers_something_else(&unique_leaf[h], &t_field_names, &t_own_names) { continue; }
                    cands.push(h);
                }
                if !row_scoped.is_empty() {
                    crate::utils::score_dynamics::record_baseline("trading.selfid_row_scoped", row_scoped.len() as f32);
                    emit_term(&format!(
                        "  🧾 [SELF-ID ANCHOR / ROW SCOPE] 자기선언 축이 타문서참조 축보다 높지만 품목 행 구역 안이나 첫 행 구역 아래에 인쇄된 라벨 {:?} 는 문서번호 후보에서 뺍니다. 품목 코드(SKU 등)와 합계 행은 문서 머리의 자기 번호가 아닙니다.",
                        row_scoped
                    ));
                }
                match pick_by_gap(&cands) {
                    Some(h) => {
                        emit_term(&format!(
                            "  🪪 [SELF-ID ANCHOR / COSINE] 접두어 근거가 없어 코사인으로 판정합니다. '{}' | 자기선언 {:.4} > 타문서참조 {:.4} | Value: \"{}\"",
                            unique_labels[h], label_self_cos[h], label_ref_cos[h], phrase_single[h]
                        ));
                        Some(h)
                    }
                    None => {
                        emit_term("  ⚪ [SELF-ID ANCHOR] 자기 문서번호로 볼 라벨이 없어 doc_number 를 비워 둡니다.");
                        None
                    }
                }
            }
        };
        let foreign_ref_label: Vec<bool> = (0..unique_labels.len()).map(|h| {
            if Some(h) == self_id_anchor_label { return false; }
            let v = phrase_single[h].trim();
            // A line of the goods or of a flight has numbers of its own: "Model: BL-5000", "Flight No.: CI 5061"
            if one_number(v).is_none() || is_row_index_section(&unique_section[h]) || names_no_paper(&unique_leaf[h], &t_field_names, &t_own_names) { return false; }
            if !crate::utils::ai_utils::value_matches_format(
                crate::utils::ai_utils::FieldFormat::Identifier, v,
            ) { return false; }
            match leading_code(v) {
                Some(code) => !crate::logic::same_trade_doc(code, doc_type.as_str()) && !numbers_something_else(&unique_leaf[h], &t_field_names, &t_own_names),
                None => false,
            }
        }).collect();
        for h in 0..unique_labels.len() {
            if foreign_ref_label[h] {
                // 번호의 머리가 어느 서식의 것인지 스스로 말하면(CI-GB-2606-899) 그 서식을 가리키는 칸에 그대로 넣습니다. 이 칸을 묻던 모델은 송장의
                // 칸에 날짜를 넣었습니다. 머리 뒤에 줄표가 없으면 항공편이나 회사의 번호일 수 있어("Vessel/Flight: CI5061", "Company No.: SC123456")
                // 라벨도 그 서식을 가리킬 때만 넣습니다
                let number = one_number(&phrase_single[h]).unwrap_or_default().to_string();
                let says_which = number.trim_start_matches(char::is_alphabetic).starts_with(['-', '/', '–']);
                let agrees = |f: usize| says_which || says_too_little(&unique_leaf[h]) || is_own_name(&unique_leaf[h], &t_own_names[f]);
                let field = leading_code(&number).and_then(crate::logic::trade_reference_field_of)
                    .filter(|field| !assigned_fields.contains_key(*field) && (0..t_field_names.len()).any(|f| t_field_names[f] == *field && agrees(f)));
                let written = field.filter(|field| {
                    let slot = final_data_map.get_mut(crate::logic::trade_field_category(field)).and_then(|v| v.as_object_mut());
                    slot.map(|slot| slot.insert(field.to_string(), json!(number))).is_some()
                });
                if let Some(field) = written {
                    assigned_fields.insert(field.to_string(), number);
                }
                emit_term(&format!(
                    "    🔖 [FOREIGN REF] '{}' 값 \"{}\" 은 타 문서코드 접두어를 가집니다 → {}",
                    unique_labels[h], phrase_single[h], written.unwrap_or("넣을 칸이 없거나 라벨이 다른 말을 하여 모델에 맡깁니다")
                ));
            }
        }
        let row_index_section: Vec<bool> = unique_section
            .iter()
            .map(|s| is_row_index_section(s))
            .collect();
        {
            let hits: Vec<String> = (0..unique_labels.len())
                .filter(|&h| row_index_section[h])
                .map(|h| format!("{}('{}')", unique_labels[h], unique_section[h]))
                .collect();
            if !hits.is_empty() {
                emit_term(&format!(
                    "  🧾 [ROW SECTION SCOPE] 행 인덱스 섹션의 라벨 {}개는 items/containers 에만 배정합니다: {:?}",
                    hits.len(), hits.iter().take(8).collect::<Vec<_>>()
                ));
            }
        }

        // 🌟 [ROLE PARTY ANCHOR] '역할 당사자' 와 '주요 당사자' 를 가르는 두 축을 준비합니다.
        //
        //  ── 앵커 출처 ──
        //   bias.json 의 trade_schema.base.other_parties.party_role 설명문과
        //   parties 의 sender/recipient/notify 설명문을 그대로 씁니다.
        //   어휘 목록을 코드에 복제하지 않으므로 역할이 늘어도 수정 대상이 아닙니다.
        let (role_party_embs, main_party_embs, role_party_anchor_ready) = {
            let triples = crate::utils::bias_schema::canonical_trade_triples(&doc_type);
            let mut role_phrases: Vec<String> = Vec::new();
            let mut main_phrases: Vec<String> = Vec::new();
            for (category, field, desc) in triples.iter() {
                if category == "other_parties" && field == "party_role" {
                    for p in crate::utils::ai_utils::split_bias_phrases_full(desc) {
                        if !role_phrases.iter().any(|e| e == &p) { role_phrases.push(p); }
                    }
                }
                if category == "parties"
                    && (field == "sender_name" || field == "recipient_name" || field == "notify_party_name")
                {
                    for p in crate::utils::ai_utils::split_bias_phrases_full(desc) {
                        if !main_phrases.iter().any(|e| e == &p) { main_phrases.push(p); }
                    }
                }
            }
            // 스키마에서 얻지 못한 극단 상황의 최소 방어선입니다.
            if role_phrases.is_empty() {
                for p in [
                    "carrier", "insurer", "issuing bank", "advising bank", "customs broker",
                    "warehouse operator", "surveying agency", "shipping agent", "freight forwarder",
                    "drawer", "drawee", "payee", "claimant", "applicant",
                ] { role_phrases.push(p.to_string()); }
            }
            if main_phrases.is_empty() {
                for p in [
                    "shipper", "exporter", "seller", "consignor",
                    "consignee", "importer", "buyer", "receiver", "notify party",
                ] { main_phrases.push(p.to_string()); }
            }
            {
                let (ml_role, _) = crate::model::merge::owner_label_bank(&doc_lang, &doc_type, "party_role");
                for p in ml_role.into_iter() {
                    if crate::utils::ai_utils::is_value_example_phrase(&p) { continue; }
                    if !role_phrases.iter().any(|e| e.eq_ignore_ascii_case(&p)) { role_phrases.push(p); }
                }
                for f in ["sender_name", "recipient_name", "notify_party_name"] {
                    let (ml_main, _) = crate::model::merge::owner_label_bank(&doc_lang, &doc_type, f);
                    for p in ml_main.into_iter() {
                        if crate::utils::ai_utils::is_value_example_phrase(&p) { continue; }
                        if !main_phrases.iter().any(|e| e.eq_ignore_ascii_case(&p)) { main_phrases.push(p); }
                    }
                }
            }
            let re = model.get_embedding_batch(role_phrases.clone()).await
                .unwrap_or_else(|_| vec![vec![0.0; logis_schema::embed_space::EMBED_DIM]; role_phrases.len()]);
            let me = model.get_embedding_batch(main_phrases.clone()).await
                .unwrap_or_else(|_| vec![vec![0.0; logis_schema::embed_space::EMBED_DIM]; main_phrases.len()]);
            let ready = !re.is_empty() && !me.is_empty();
            emit_term(&format!(
                "  🧑‍💼 [ROLE PARTY ANCHOR] 역할 당사자 구 {}개 | 주요 당사자 구 {}개 준비 (활성: {})",
                re.len(), me.len(), if ready { "예" } else { "아니오" }
            ));
            (re, me, ready)
        };
        if role_party_anchor_ready {
            party_evidence = party_section_evidence(
                &detail_pairs,
                &unique_section,
                &leaf_embs,
                &section_embs,
                &pair_phrases,
                &unique_labels,
                &t_field_names,
                &t_label_texts,
                &t_label_embs,
                &t_label_weights,
                &t_prej_raw,
                &role_party_embs,
                &main_party_embs,
                &emit_term,
            );
        }

        let pair_abs_floor = 0.50f32;
        let mut leaf_raw: Vec<Vec<f32>> = vec![vec![-1.0f32; unique_labels.len()]; t_field_names.len()];
        let mut sec_raw:  Vec<Vec<f32>> = vec![vec![-1.0f32; unique_labels.len()]; t_field_names.len()];
        for f in 0..t_field_names.len() {
            let f_fmt = crate::utils::ai_utils::detect_field_format(&t_field_names[f]);
            let f_multi = crate::utils::ai_utils::is_multi_value_field(&t_field_names[f]);
            // 🌟 [ROW SECTION SCOPE] 이 필드가 '행 속성' 축인가.
            let f_row_cat = {
                let c = crate::logic::trade_field_category(&t_field_names[f]);
                c == "items" || c == "containers"
            };
            let f_strict = matches!(
                f_fmt,
                crate::utils::ai_utils::FieldFormat::Date
                    | crate::utils::ai_utils::FieldFormat::TrackingCode
                    | crate::utils::ai_utils::FieldFormat::Numeric
                    | crate::utils::ai_utils::FieldFormat::Phone
                    | crate::utils::ai_utils::FieldFormat::Address
                    | crate::utils::ai_utils::FieldFormat::Text
            );
            let f_self_id = is_self_id_field(&t_field_names[f]);
            let f_cohesion = crate::utils::ai_utils::bank_internal_cohesion(&t_label_embs[f]);
            for h in 0..unique_labels.len() {
                if leaf_embs[h].iter().all(|&v| v == 0.0) { continue; }
                // 🌟 [ROW SECTION SCOPE] '[ Item N ]' 안의 라벨은 문서 수준 축과 겨루지 않습니다.
                if row_index_section[h] && !f_row_cat { continue; }
                let own = crate::utils::ai_utils::weighted_max_pool_sim(
                    &leaf_embs[h], &t_label_embs[f], &t_label_weights[f]
                );
                if own < pair_abs_floor { continue; }
                // 🌟 [SELF-ID GATE] 자기 문서번호 축에는 '남을 가리키는 라벨' 을 올리지 않습니다.
                if f_self_id
                    && label_self_cos[h] != f32::MIN
                    && label_ref_cos[h] > label_self_cos[h]
                {
                    if self_id_gate_logged < 8 {
                        self_id_gate_logged += 1;
                        emit_term(&format!(
                            "    🚫 [SELF-ID GATE] '{}' → '{}' | 자기번호 {:.4} < 타문서참조 {:.4} → 이 라벨은 남의 문서를 가리키므로 자기 문서번호 축에서 제외합니다.",
                            unique_labels[h], t_field_names[f], label_self_cos[h], label_ref_cos[h]
                        ));
                    }
                    // 🌟 [SDS 계측] 로그 상한(8건)과 무관하게 관측은 전량 기록합니다.
                    //    로그는 사람이 읽는 상한이 필요하지만 통계는 표본이 많을수록 정확합니다.
                    crate::utils::score_dynamics::record_field_reject(
                        &t_field_names[f],
                        crate::utils::score_dynamics::GateKind::SelfId,
                    );
                    continue;
                }
                // 🌟 [SDS 계측] 이 필드가 후보로 검토되었다는 사실 자체를 남깁니다.
                //    거절률의 분모가 되므로 게이트보다 먼저 기록해야 합니다.
                crate::utils::score_dynamics::record_field_seen(&t_field_names[f]);

                let prej = if t_prej_embs[f].is_empty() {
                    0.0
                } else {
                    crate::utils::ai_utils::max_pool_sim(&leaf_embs[h], &t_prej_embs[f])
                };
                if crate::utils::ai_utils::prejudice_dominates(own, prej, f_cohesion) && !(goes_by_name(&t_field_names[f]) && is_own_name(&unique_leaf[h], &t_own_names[f])) {
                    emit_term(&format!("    🚫 [TRADING PREJUDICE GATE] '{}' → '{}' | Label: {:.4} | Prej: {:.4} | Cohesion: {:.4} (상대 우위 초과)",
                        unique_labels[h], t_field_names[f], own, prej, f_cohesion));
                    // 🌟 [SDS 계측] 게이트 거절은 '판정 결과' 가 아니라
                    //    '형식·구조 사실' 이므로 학습해도 자기강화 피드백(리스크 R1)이
                    //    발생하지 않습니다. Phase 2 학습형 prejudice 의 유일한 입력입니다.
                    crate::utils::score_dynamics::record_field_reject(
                        &t_field_names[f],
                        crate::utils::score_dynamics::GateKind::Prejudice,
                    );
                    continue;
                }
                let pair_val = if f_multi { &phrase_multi[h] } else { &phrase_single[h] };
                if pair_val.trim().is_empty()
                    || is_a_date_for_a_number(&t_field_names[f], pair_val)
                    || says_something_else(&t_field_names[f], pair_val)
                    || !crate::utils::ai_utils::field_value_matches(&t_field_names[f], f_fmt, pair_val) {
                    emit_term(&format!("    🚫 [TRADING VALUE FORMAT GATE] '{}' → '{}' ({:?}) | 값 \"{}\" 형식 불일치",
                        unique_labels[h], t_field_names[f], f_fmt, pair_val));
                    crate::utils::score_dynamics::record_field_reject(
                        &t_field_names[f],
                        crate::utils::score_dynamics::GateKind::Format,
                    );
                    continue;
                }
                let _ = f_strict;
                if f_fmt == crate::utils::ai_utils::FieldFormat::Enum
                    && crate::utils::ai_utils::is_pure_numeric_value(pair_val) {
                    emit_term(&format!("    🚫 [TRADING ENUM NUMERIC GATE] '{}' → '{}' | 값 \"{}\" 은 순수 수치",
                        unique_labels[h], t_field_names[f], pair_val));
                    crate::utils::score_dynamics::record_field_reject(
                        &t_field_names[f],
                        crate::utils::score_dynamics::GateKind::Enum,
                    );
                    continue;
                }
                leaf_raw[f][h] = own;
                if unique_section[h].is_empty() { continue; }
                if section_embs[h].iter().all(|&v| v == 0.0) { continue; }
                sec_raw[f][h] = crate::utils::ai_utils::weighted_max_pool_sim(
                    &section_embs[h], &t_label_embs[f], &t_label_weights[f]
                );
            }
        }

        // The field of a line that is called "name" or "address" under the heading of a main party
        let under_heading: Vec<Option<usize>> = (0..unique_labels.len()).map(|h| {
            let position = |field: &str| t_field_names.iter().position(|name| name == field);
            let called = |field: &str| position(field).is_some_and(|f| is_own_name(&unique_leaf[h], &t_own_names[f]));
            party_evidence.as_ref().and_then(|evidence| evidence.field_under(&unique_section[h], called)).and_then(position)
        }).collect();
        const SECTION_WEIGHT: f32 = 0.5f32;
        let mut t_matrix: Vec<Vec<f32>> = vec![vec![-1.0f32; unique_labels.len()]; t_field_names.len()];
        let mut sec_applied = 0usize;
        for h in 0..unique_labels.len() {
            let qualified = unique_qualified.get(h).copied().unwrap_or(false);
            let mut sec_sum = 0.0f32;
            let mut sec_cnt = 0usize;
            for f in 0..t_field_names.len() {
                if leaf_raw[f][h] < 0.0 { continue; }
                if sec_raw[f][h] < 0.0 { continue; }
                sec_sum += sec_raw[f][h];
                sec_cnt += 1;
            }
            let sec_mean = if sec_cnt > 0 { sec_sum / (sec_cnt as f32) } else { 0.0 };
            if qualified && sec_cnt > 1 { sec_applied += 1; }
            for f in 0..t_field_names.len() {
                if leaf_raw[f][h] < 0.0 { continue; }
                let sec_term = if qualified && sec_cnt > 1 && sec_raw[f][h] >= 0.0 {
                    sec_raw[f][h] - sec_mean
                } else {
                    0.0
                };
                t_matrix[f][h] = leaf_raw[f][h] + SECTION_WEIGHT * sec_term;
            }
            if !qualified || row_index_section[h] {
                if let Some(f) = own_field(&unique_leaf[h], &phrase_single[h], &t_field_names, &t_own_names, row_index_section[h], |f| t_matrix[f][h] >= 0.0) {
                    t_matrix[f][h] += OWN_NAME;
                }
            }
            if let Some(f) = under_heading[h].filter(|&f| t_matrix[f][h] >= 0.0) {
                t_matrix[f][h] += OWN_NAME;
            }
        }
        emit_term(&format!(
            "  🧭 [SECTION SCOPE] 섹션 보정 적용 라벨 {}개 / 전체 {}개 (고유 라벨에는 라벨 축만 사용)",
            sec_applied, unique_labels.len()
        ));
        if let Some(anchor) = self_id_anchor_label {
            for f in 0..t_field_names.len() {
                if is_self_id_field(&t_field_names[f]) {
                    // doc_number 열은 앵커 라벨만 남깁니다.
                    for h in 0..unique_labels.len() {
                        if h != anchor { t_matrix[f][h] = -1.0; }
                    }
                    // 앵커 라벨이 게이트에 걸려 -1 이 되어 있었다면 되살립니다.
                    if t_matrix[f][anchor] < 0.0 {
                        t_matrix[f][anchor] = leaf_raw[f][anchor].max(1.0);
                    }
                } else {
                    // 앵커 라벨은 doc_number 이외의 필드로 새지 않습니다.
                    t_matrix[f][anchor] = -1.0;
                }
            }
        }

        // 🌟 [FOREIGN REF PIN] 타 문서 참조 라벨의 열을 전 필드에서 닫고, 그 번호가 이미 들어간 칸도 닫습니다.
        for h in 0..unique_labels.len() {
            for f in 0..t_field_names.len() {
                if foreign_ref_label[h] || assigned_fields.contains_key(&t_field_names[f]) {
                    t_matrix[f][h] = -1.0;
                }
            }
        }
        // "Carrier: Ash Lines" 한 줄은 회사와 그 역할입니다. 모델은 역할만 적고 회사를 빠뜨렸습니다
        for h in (0..unique_labels.len()).filter(|&h| !row_index_section[h] && !foreign_ref_label[h]) {
            let (label, name) = (unique_leaf[h].trim(), phrase_single[h].trim());
            let of_a_side = ["sender_name", "recipient_name", "notify_party_name"].iter().any(|side| t_field_names.iter().position(|field| field == side).is_some_and(|f| is_own_name(label, &t_own_names[f])));
            if of_a_side || !is_a_role(label, &doc_lang, &doc_type) || !names_a_company(name) || is_a_role(name, &doc_lang, &doc_type) { continue }
            for scores in t_matrix.iter_mut() { scores[h] = -1.0 }
            if let Some(rows) = final_data_map.entry("other_parties").or_insert_with(|| json!([])).as_array_mut() {
                rows.push(json!({ "party_role": label, "party_name": name }));
            }
            assigned_fields.insert(format!("party_name::{label}"), name.to_string());
            emit_term(&format!("    🏢 [PARTY ON ONE LINE] '{label}: {name}' 을 역할과 회사로 적습니다."));
        }
        // 품목이 표나 구역에 따로 있으면 그 밖의 "Total price", "Gesamtpreis" 는 서류의 합계입니다. 첫 품목의 값이 되어 진짜 합계가 지워졌습니다
        if row_index_section.iter().any(|&row| row) || has_a_table_of_goods(&pug_lines) {
            let at = |field: &str| t_field_names.iter().position(|name| name == field);
            for h in (0..unique_labels.len()).filter(|&h| !row_index_section[h] && crate::model::merge::label_has_aggregate_marker(&unique_leaf[h])) {
                let of_a_line = at("total_price").map(|f| std::mem::replace(&mut t_matrix[f][h], -1.0)).unwrap_or(-1.0);
                // "Total" alone and the names for the price of a line ("Gesamtpreis") are the sum then, if money stands behind them
                let says_no_more = crate::model::merge::AGGREGATE_LABEL_MARKERS.split(',').any(|word| name_key(word) == name_key(&without_currency(&unique_leaf[h])));
                let names_a_line = at("total_price").is_some_and(|f| is_own_name(&unique_leaf[h], &t_own_names[f]));
                if let Some(f) = at("amount").filter(|&f| t_matrix[f][h] >= 0.0 && is_money(&phrase_single[h])) {
                    t_matrix[f][h] = t_matrix[f][h].max(of_a_line) + if says_no_more || names_a_line { OWN_NAME } else { 0.0 };
                }
            }
        }
        // "서류 코드: CI" 는 이것이 어떤 서류인지 말한 줄입니다. 품목의 번호로 들어가 첫 품목이 제 번호를 잃었습니다
        for h in 0..unique_labels.len() {
            let said = phrase_single[h].trim();
            // "Country of origin: PL" 의 PL 은 포장명세서가 아니라 폴란드입니다
            if (0..t_field_names.len()).any(|f| t_field_names[f] != "doc_type" && is_own_name(&unique_leaf[h], &t_own_names[f])) { continue; }
            if said.chars().all(char::is_alphabetic) && leading_code(said).is_some_and(|code| crate::logic::same_trade_doc(code, doc_type.as_str())) {
                for f in (0..t_field_names.len()).filter(|&f| t_field_names[f] != "doc_type") {
                    t_matrix[f][h] = -1.0;
                }
            }
        }
        // 제목이 누구의 구역인지 말하면 그 구역의 줄은 다른 당사자의 자리로 가지 않습니다: 운송인의 이름이 보내는 쪽에 들어갔습니다
        if let Some(evidence) = party_evidence.as_ref() {
            for h in 0..unique_labels.len() {
                for f in 0..t_field_names.len() {
                    // "Consignee: Elm GmbH" 한 줄은 "Shipper:" 의 구역 아래에 있어도 스스로 누구인지 말합니다
                    let names_the_party = ["sender_", "recipient_", "notify_"].iter().any(|party| t_field_names[f].starts_with(party)) && is_own_name(&unique_leaf[h], &t_own_names[f]);
                    if !evidence.may_hold(&unique_section[h], &t_field_names[f]) && !names_the_party {
                        t_matrix[f][h] = -1.0;
                    }
                }
            }
        }

        // 🌟 [T-2] 잡음 마진 게이트를 적용한 배타 배정으로 교체합니다.
        //
        //  ── 실측 표적 ──
        //   ✨ [PLINKO ASSIGN] 'related_po_number' → 'marks_numbers' | Margin: +0.0001
        //   이 경로의 마진 임계값은 0.0 이라 사실상 게이트가 없습니다.
        //   그 결과 동점에 가까운 배정이 아무 저항 없이 통과했습니다.
        //
        //  ── allow_tie 의 판단 근거 ──
        //   PairConfusion(1·2위만 붙음)이면 혼동 사전을 조회해
        //   과거에 같은 쌍이 반복 충돌했고 승자가 일관되었는지 봅니다.
        //   Phase 0 관측이 부족하면 confusion_winner 가 None 을 돌려주므로
        //   보류가 되고, 그 필드는 아래 LLM 카테고리 패스가 다시 채웁니다.
        //   Flat(전체 평탄)은 다중 속성 값이거나 변별력 없음이므로
        //   역사와 무관하게 항상 보류합니다. 결정론으로 고를 근거가 없기 때문입니다.
        //
        //  ── 보류가 손실이 아닌 이유 ──
        //   PLINKO 는 'LLM 없이 확정' 하는 선행 단계일 뿐이고,
        //   확정되지 않은 필드는 PRESENCE GATE 를 거쳐 LLM 이 채웁니다.
        //   즉 잘못 확정하면 되돌릴 수 없지만, 보류하면 복구 경로가 있습니다.
        let (t_assign, t_diags) = {
            let names = t_field_names.clone();
            crate::utils::ai_utils::exclusive_assign_by_score_adaptive(
                &t_matrix,
                0.0,
                0.0,
                |f: usize, rival: usize, kind: crate::utils::ai_utils::TieKind| -> bool {
                    if kind == crate::utils::ai_utils::TieKind::Flat { return false; }
                    let (a, b) = match (names.get(f), names.get(rival)) {
                        (Some(x), Some(y)) => (x.as_str(), y.as_str()),
                        _ => return false,
                    };
                    crate::utils::score_dynamics::tie_break_allows(a, b)
                },
            )
        };
        // 🌟 [T-2 진단] 동률 판정 결과를 로그와 관측으로 남깁니다.
        for d in t_diags.iter() {
            let fname = t_field_names.get(d.field).cloned().unwrap_or_default();
            let rname = t_field_names.get(d.rival).cloned().unwrap_or_default();
            match d.tie {
                crate::utils::ai_utils::TieKind::Decisive => {}
                crate::utils::ai_utils::TieKind::PairConfusion => {
                    emit_term(&format!(
                        "    ⚖️ [TIE / PAIR CONFUSION] Label '{}' | '{}' vs '{}' | 마진 {:+.4} < 잡음 마진 {:.4} | 1·2위만 붙고 3위 이하는 떨어짐 → {}",
                        unique_labels.get(d.line).cloned().unwrap_or_default(),
                        fname, rname, d.margin, d.noise_margin,
                        if d.accepted { "혼동 사전의 역사 승자로 확정" } else { "보류 (LLM 패스로 이관)" }
                    ));
                }
                crate::utils::ai_utils::TieKind::Flat => {
                    emit_term(&format!(
                        "    ⚖️ [TIE / FLAT] Label '{}' | '{}' vs '{}' | 마진 {:+.4} < 잡음 마진 {:.4} | 경쟁 분포 전체가 평탄 → 보류 (다중 속성 값이거나 변별력 없음)",
                        unique_labels.get(d.line).cloned().unwrap_or_default(),
                        fname, rname, d.margin, d.noise_margin
                    ));
                }
            }
            if d.tie != crate::utils::ai_utils::TieKind::Decisive {
                if d.tie == crate::utils::ai_utils::TieKind::PairConfusion && !d.accepted && d.margin > f32::EPSILON {
                    crate::utils::score_dynamics::record_confusion(&fname, &rname, d.margin);
                } else if !d.accepted {
                    crate::utils::score_dynamics::record_confusion_tie(&fname, &rname, d.margin);
                }
                crate::utils::score_dynamics::record_baseline("plinko.noise_margin", d.noise_margin);
            }
        }
        {
            let held = t_diags.iter().filter(|d| !d.accepted).count();
            if held > 0 {
                emit_term(&format!(
                    "  ⚖️ [T-2 TIE GATE] 잡음 마진을 넘지 못한 배정 {}건을 보류했습니다. (잘못 확정하면 되돌릴 수 없지만, 보류는 LLM 패스가 복구합니다)",
                    held
                ));
            }
        }
        use crate::logic::trade_field_category;
        let mut drift_dropped = 0usize;
        for (f, a) in t_assign.iter().enumerate() {
            let (h, score, margin) = match a { Some(v) => *v, None => continue };
            let fname = t_field_names[f].clone();
            if crate::utils::ai_utils::is_id_link_field(&fname) { continue; }
            let pinned = match self_id_anchor_label {
                Some(a) => a == h && is_self_id_field(&fname),
                None => false,
            };
            {
                let mut best_f = usize::MAX;
                let mut best_v = f32::MIN;
                let mut sum = 0.0f64;
                let mut sq = 0.0f64;
                let mut cnt = 0usize;
                for ff in 0..t_field_names.len() {
                    let v = t_matrix[ff][h];
                    if v < 0.0 { continue; }
                    sum += v as f64;
                    sq += (v as f64) * (v as f64);
                    cnt += 1;
                    if v > best_v { best_v = v; best_f = ff; }
                }
                if !pinned && cnt >= 2 && best_f != f && t_matrix[f][h] >= 0.0 {
                    let mu = sum / cnt as f64;
                    let sd = ((sq / cnt as f64 - mu * mu).max(0.0)).sqrt() as f32;
                    let gap = best_v - t_matrix[f][h];
                    if gap > sd {
                        drift_dropped += 1;
                        emit_term(&format!(
                            "    🚫 [PREEMPTION DRIFT] Label '{}' 의 최적 필드는 '{}'({:+.4}) 인데 선점당해 '{}'({:+.4}) 로 밀렸습니다. 격차 {:+.4} > 분포 표준편차 {:.4} → 배정을 폐기합니다.",
                            unique_labels[h], t_field_names[best_f], best_v, fname, t_matrix[f][h], gap, sd
                        ));
                        continue;
                    }
                }
            }
            let f_multi = crate::utils::ai_utils::is_multi_value_field(&fname);
            let mut val = if f_multi { phrase_multi[h].clone() } else { phrase_single[h].clone() };
            if val.trim().is_empty() { continue; }
            if is_money_for_another(&fname, &val) {
                emit_term(&format!("    🚧 [MONEY FOR ANOTHER] '{}' 의 {val:?} 는 금액이라 '{fname}' 에 넣지 않고 모델에 맡깁니다.", unique_labels[h]));
                continue;
            }
            let mut split_pair: Option<(String, String, String)> = None; // (수량필드, 수량, 단위)
            if let Some((cnt_f, unit_f)) = crate::utils::ai_utils::count_unit_pair_of(&fname) {
                if let Some((num, unit)) = crate::utils::ai_utils::split_count_and_unit(&val) {
                    if fname == unit_f && !unit_f.is_empty() {
                        // 단위 축으로 배정되었는데 수량이 붙어 있는 경우
                        emit_term(&format!(
                            "    ✂️ [COUNT-UNIT SPLIT] '{}' 값 \"{}\" 을 분해합니다 → {}={} / {}={}",
                            fname, val, cnt_f, num, unit_f, unit
                        ));
                        split_pair = Some((cnt_f.to_string(), num, unit.clone()));
                        val = unit;
                    } else if fname == cnt_f {
                        // 수량 축으로 배정되었는데 단위가 붙어 있는 경우
                        emit_term(&format!(
                            "    ✂️ [COUNT-UNIT SPLIT] '{}' 값 \"{}\" 을 분해합니다 → {}={} / {}={}",
                            fname, val, cnt_f, num, if unit_f.is_empty() { "(단위축 없음)" } else { unit_f }, unit
                        ));
                        if !unit_f.is_empty() {
                            split_pair = Some((unit_f.to_string(), unit, num.clone()));
                        }
                        val = num;
                    }
                }
            }

            let cat = trade_field_category(&fname);

            // 🌟 [ROLE PARTY DIVERT] 당사자 축인데 라벨이 '역할 당사자' 를 가리키면
            //    parties 대신 other_parties 배열로 흡수합니다.
            //
            //  ── 실측 사고 (SR-2026-0820) ──
            //   recipient_name: "Pacific Ocean Lines" — 포워더가 수하인으로 배정되었습니다.
            //   bias.json 의 편견 강화(Fix J)로 recipient_name 후보에서는 탈락하지만,
            //   탈락한 값이 갈 곳이 없으면 그대로 소실되어 '운송인을 못 뽑는' 상태가 됩니다.
            //   trade_schema.base.other_parties 가 party_role / party_name 축을 이미 갖고 있으므로
            //   그쪽으로 흘려보내면 값을 잃지 않으면서 수하인 축도 오염되지 않습니다.
            //
            //  ── 판정 근거 ──
            //   라벨 임베딩과 '역할 당사자 앵커' / 'sender·recipient 앵커' 를 비교합니다.
            //   어휘를 코드에 적지 않고, bias.json 의 other_parties.party_role 설명문을
            //   그대로 앵커로 씁니다. 역할이 늘어도 이 코드는 수정 대상이 아닙니다.
            let mut cat = cat;
            let mut fname = fname;
            if (fname == "recipient_name" || fname == "sender_name" || fname == "notify_party_name")
                && role_party_anchor_ready
                && under_heading[h].is_none()
            {
                let li = match unique_labels.iter().position(|u| u == &unique_labels[h]) {
                    Some(v) => v,
                    None => h,
                };
                if !leaf_embs[li].iter().all(|&v| v == 0.0) {
                    let role_sim = crate::utils::ai_utils::max_pool_sim(&leaf_embs[li], &role_party_embs);
                    let main_sim = crate::utils::ai_utils::max_pool_sim(&leaf_embs[li], &main_party_embs);
                    if role_sim > main_sim {
                        emit_term(&format!(
                            "    🔀 [ROLE PARTY DIVERT] Label '{}' 는 역할 당사자({:.4}) 가 주요 당사자({:.4}) 보다 우세합니다. '{}' 대신 other_parties.party_name 으로 흡수합니다. | Value: \"{}\"",
                            unique_labels[h], role_sim, main_sim, fname, val
                        ));
                        // 역할 라벨 자체를 party_role 로 함께 기록해 두면 소비처가 구분할 수 있습니다.
                        let slot = final_data_map
                            .entry("other_parties".to_string())
                            .or_insert_with(|| Value::Array(Vec::new()));
                        if let Some(arr) = slot.as_array_mut() {
                            arr.push(json!({
                                "party_role": unique_labels[h].clone(),
                                "party_name": val.clone()
                            }));
                        }
                        assigned_fields.insert(format!("party_name::{}", unique_labels[h]), val.clone());
                        continue;
                    }
                }
                let _ = (&mut cat, &mut fname);
            }

            if cat.is_empty() {
                emit_term(&format!("    ⚪ [TRADING CATEGORY UNMAPPED] '{}' 는 카테고리에 매핑되지 않아 루트에만 주입합니다.", fname));
            } else if let Some(slot) = final_data_map.get_mut(cat).and_then(|v| v.as_object_mut()) {
                slot.insert(fname.clone(), json!(val.clone()));
            } else {
                let arr_key: Option<&str> = if crate::logic::is_trade_array_category(cat) {
                    Some(if cat == "items" { "line_items" } else { cat })
                } else {
                    None
                };
                if let Some(ak) = arr_key {
                    let slot = final_data_map
                        .entry(ak.to_string())
                        .or_insert_with(|| Value::Array(Vec::new()));
                    if let Some(arr) = slot.as_array_mut() {
                        if arr.is_empty() {
                            arr.push(Value::Object(serde_json::Map::new()));
                        }
                        if let Some(row) = arr[0].as_object_mut() {
                            row.insert(fname.clone(), json!(val.clone()));
                        }
                    }
                } else {
                    emit_term(&format!(
                        "    ⚠️ [PLINKO WRITE MISS] '{}' (cat: '{}') 를 기록할 루트 슬롯을 찾지 못했습니다.",
                        fname, cat
                    ));
                }
            }
            assigned_fields.insert(fname.clone(), val.clone());
            emit_term(&format!("    ✨ [TRADING PLINKO ASSIGN] Label '{}' → Field '{}' (cat: {}) | Score: {:+.4} | Margin: {:+.4} | Line {} | Value: \"{}\"",
                unique_labels[h], fname, if cat.is_empty() { "-" } else { cat }, score, margin, phrase_line[h] + 1, val));
            if let Some((comp_f, comp_v, _)) = split_pair.take() {
                let comp_cat = trade_field_category(&comp_f);
                let comp_in_schema = t_field_names.iter().any(|n| n == &comp_f);
                if comp_in_schema
                    && !comp_cat.is_empty()
                    && !comp_v.trim().is_empty()
                    && !assigned_fields.contains_key(&comp_f)
                {
                    let mut written = false;
                    if let Some(slot) = final_data_map.get_mut(comp_cat).and_then(|v| v.as_object_mut()) {
                        slot.insert(comp_f.clone(), json!(comp_v.clone()));
                        written = true;
                    } else if crate::logic::is_trade_array_category(comp_cat) {
                        let ak = if comp_cat == "items" { "line_items" } else { comp_cat };
                        let slot = final_data_map
                            .entry(ak.to_string())
                            .or_insert_with(|| Value::Array(Vec::new()));
                        if let Some(arr) = slot.as_array_mut() {
                            if arr.is_empty() {
                                arr.push(Value::Object(serde_json::Map::new()));
                            }
                            if let Some(row) = arr[0].as_object_mut() {
                                row.insert(comp_f.clone(), json!(comp_v.clone()));
                                written = true;
                            }
                        }
                    }
                    if written {
                        assigned_fields.insert(comp_f.clone(), comp_v.clone());
                        crate::utils::score_dynamics::record_baseline("trading.count_unit_companion", 1.0);
                        emit_term(&format!(
                            "    ✨ [COUNT-UNIT COMPANION] '{}' 를 분해한 짝 '{}' = \"{}\" 도 같은 라벨 칸의 값으로 확정합니다 (Line {}). 분해만 하고 기록하지 않으면 이 축은 LLM 이 다시 읽어야 하고, LLM 이 null 을 돌려주면 인쇄된 수량·단위가 저장되지 않습니다.",
                            fname, comp_f, comp_v, phrase_line[h] + 1
                        ));
                    }
                }
            }

            // 🌟 [SDS 계측] 확정 마진과 그 라벨의 전체 감쇠 곡선을 남깁니다.
            //
            //  ── 표적 사고 ──
            //   'related_po_number' → 'marks_numbers' | Margin: +0.0001
            //   현재는 이 값이 로그로만 흘러가고 아무 데도 축적되지 않습니다.
            //   그런데 이런 동률에는 두 종류가 있습니다.
            //     우연한 근접  — 다음에는 다른 필드가 이길 수 있음
            //     구조적 혼동  — 같은 쌍이 반복해서 붙음
            //   혼동 카운트를 쌓으면 Phase 1 에서 역사 승자로 결정론 해소가 됩니다.
            //
            //  ── 감쇠 곡선을 함께 남기는 이유 ──
            //   [0.85, 0.20, 0.15] 는 낮은 마진이어도 1위가 이상치이고,
            //   [0.60, 0.59, 0.58] 은 높은 마진이어도 변별력이 없습니다.
            //   두 상황을 마진만으로는 영원히 구분할 수 없습니다.
            //
            //  ── 값은 저장하지 않습니다 ──
            //   프라이버시 정책상 필드명과 수치만 남기고 val 은 기록하지 않습니다.
            crate::utils::score_dynamics::record_field_assigned(&fname, margin);
            {
                // 🌟 [정정] 이 스코프의 라벨×필드 행렬은 t_matrix 입니다.
                //    d_matrix 는 scheduler.rs 상세 경로의 변수명이며 여기에는 존재하지 않습니다.
                //    또한 무효 표식이 f32::MIN 이 아니라 -1.0 이므로
                //    필터 조건도 그에 맞춰야 합니다. (FOREIGN REF PIN 이 -1.0 으로 열을 닫습니다)
                let row: Vec<f32> = (0..t_field_names.len())
                    .map(|fi| t_matrix[fi][h])
                    .filter(|v| *v >= 0.0 && v.is_finite())
                    .collect();
                if row.len() >= 2 {
                    crate::utils::score_dynamics::record_decay("plinko.label_row", &row);
                }
                // 2위 필드를 찾아 혼동 쌍으로 남깁니다.
                let mut best2: (usize, f32) = (usize::MAX, f32::MIN);
                for fi in 0..t_field_names.len() {
                    if t_field_names[fi] == fname { continue; }
                    let v = t_matrix[fi][h];
                    if v < 0.0 || !v.is_finite() { continue; }
                    if v > best2.1 { best2 = (fi, v); }
                }
                if best2.0 != usize::MAX {
                    crate::utils::score_dynamics::record_confusion(
                        &fname,
                        &t_field_names[best2.0],
                        margin,
                    );
                    // 마진이 극소하면 니어미스로도 별도 계상합니다.
                    // '얼마나 작아야 니어미스인가' 는 Phase 1 에서 분포로 유도하므로
                    // 여기서는 판정하지 않고 마진 분포에 그대로 남깁니다.
                    crate::utils::score_dynamics::record_near_miss(&t_field_names[best2.0]);
                }
            }
        }
        emit_term(&format!(
            "  ✅ [TRADING PLINKO] LLM 없이 {}개 필드 확정 완료. (표류 폐기 {}건)",
            assigned_fields.len(), drift_dropped
        ));
    }

    let mut absent_fields: std::collections::HashSet<String> = std::collections::HashSet::new();
    {
        let mut evidence: Vec<String> = Vec::new();
        // The names of the columns say what a table holds and its cells say nothing: with prices among the evidence an invoice seemed to speak of containers
        let cells: Vec<_> = crate::utils::ai_utils::collect_record_pairs(&pug_lines_ref).into_iter().filter(|pair| pair.under_header).collect();
        for l in unique_leaf.iter().chain(cells.iter().map(|cell| &cell.label)) {
            let t = l.trim();
            if t.chars().count() < 2 { continue; }
            if !evidence.iter().any(|e| e == t) { evidence.push(t.to_string()); }
        }
        {
            let mut consumed: std::collections::HashSet<usize> = std::collections::HashSet::new();
            for p in detail_pairs.iter().chain(&cells) {
                consumed.insert(p.primary_line);
                consumed.insert(p.label_line);
            }
            for (i, line) in pug_lines.iter().enumerate() {
                if consumed.contains(&i) { continue; }
                let (_, _, _, txt) = crate::utils::ai_utils::pug_line_parts(line);
                let t = txt.trim();
                if t.chars().count() < 3 { continue; }
                if evidence.iter().any(|e| e == t) { continue; }
                evidence.push(t.to_string());
                if evidence.len() >= 200 { break; }
            }
        }
        if evidence.is_empty() || t_field_names.is_empty() {
            emit_term("  ⚪ [PRESENCE GATE] 증거 라인 또는 라벨 뱅크가 없어 전 필드를 존재로 간주합니다. (fail-open)");
        } else {
            let ev_embs = model.get_embedding_batch(evidence.clone()).await
                .unwrap_or_else(|_| vec![vec![0.0; logis_schema::embed_space::EMBED_DIM]; evidence.len()]);

            let mut bias_bank: Vec<(String, String, Vec<f32>)> = Vec::new();
            for f in 0..t_field_names.len() {
                let c = crate::logic::trade_field_category(&t_field_names[f]);
                let c = if c.is_empty() { "-".to_string() } else { c.to_string() };
                for e in t_label_embs[f].iter() {
                    if e.iter().all(|&v| v == 0.0) { continue; }
                    bias_bank.push((c.clone(), t_field_names[f].clone(), e.clone()));
                }
            }
            let no_prej: Vec<(String, String, Vec<f32>)> = Vec::new();
            let (keys, net, _) = crate::utils::ai_utils::bank_neutral_key_matrix(
                &ev_embs, &bias_bank, &no_prej,
            );
            let key_cat: Vec<String> = keys.iter().map(|k| {
                let c = crate::logic::trade_field_category(k);
                if c.is_empty() { "-".to_string() } else { c.to_string() }
            }).collect();
            let mut present: std::collections::HashSet<String> = std::collections::HashSet::new();
            let mut cat_hits: std::collections::HashMap<String, usize> = std::collections::HashMap::new();
            for ei in 0..evidence.len() {
                // ① 카테고리 argmax
                let mut best_cat = String::new();
                let mut best_score = f32::MIN;
                for ki in 0..keys.len() {
                    let v = net[ki][ei];
                    if v == f32::MIN { continue; }
                    if v > best_score { best_score = v; best_cat = key_cat[ki].clone(); }
                }
                if best_cat.is_empty() || best_score <= 0.0 { continue; }
                *cat_hits.entry(best_cat.clone()).or_insert(0) += 1;
                // ② 승리 카테고리 내부 평균 이상 필드만 존재로 인정
                let mut sum = 0.0f32;
                let mut cnt = 0usize;
                for ki in 0..keys.len() {
                    if key_cat[ki] != best_cat { continue; }
                    let v = net[ki][ei];
                    if v == f32::MIN { continue; }
                    sum += v;
                    cnt += 1;
                }
                if cnt == 0 { continue; }
                let mean = sum / cnt as f32;
                for ki in 0..keys.len() {
                    if key_cat[ki] != best_cat { continue; }
                    let v = net[ki][ei];
                    if v == f32::MIN { continue; }
                    if v >= mean { present.insert(keys[ki].clone()); }
                }
            }

            for k in assigned_fields.keys() { present.insert(k.clone()); }
            // A sum of money outside the goods says that the paper has an amount, whatever "Totale" alone lies close to. The model had not even been asked for it
            // So does money that no label gave to a field of money: "CIF value: USD 13,000.00". The table of goods does not speak for the sum any more
            let given = |value: &str| assigned_fields.iter().any(|(field, said)| of_money(field) && same_print(said, value));
            if detail_pairs.iter().any(|p| !is_row_index_section(&p.section) && is_money(&p.value) && (crate::model::merge::label_has_aggregate_marker(&p.label) || !given(&p.value))) {
                present.extend(["amount".to_string(), "currency".to_string()]);
            }
            // Two companies without a label, or one below the head: only the model can say who is who. With one alone at the head the question itself made it lose him
            let first_label = detail_pairs.iter().map(|p| p.label_line.min(p.cell_start)).min().unwrap_or(pug_lines.len());
            let unlabelled: Vec<usize> = (0..pug_lines.len()).filter(|&at| !detail_pairs.iter().any(|p| (p.cell_start..=p.cell_end).contains(&at) || p.label_line == at) && has_a_legal_form(&crate::utils::ai_utils::pug_line_parts(&pug_lines[at]).3)).collect();
            if unlabelled.len() > 1 || unlabelled.iter().any(|&at| at > first_label) {
                present.extend(["sender_name", "sender_address", "recipient_name", "recipient_address"].map(String::from).into_iter().filter(|field| unlabelled.len() > 1 || !assigned_fields.contains_key(field)));
            }
            present.insert("doc_number".to_string());
            present.insert("doc_type".to_string());
            for f in t_field_names.iter() {
                if !present.contains(f) { absent_fields.insert(f.clone()); }
            }
            // 🌟 [SDS / T-1 → 기획 T-4 입력] 카테고리별 실현 최댓값과 실효 필드 수
            //
            //  ── 무엇이 문제였나 (실측) ──
            //   이 게이트는 (필드 × 증거) 행렬 net 을 이미 만들어 두고
            //   카테고리 argmax 분포를 세는데, 그 값이 전부 emit_term 문자열로만
            //   소비되고 통계로 가지 않았습니다.
            //   그래서 trading 스코프의 category 가 {} 로 비어 있고,
            //   기획 T-4 의 N_eff 캘리브레이션은 입력이 없어 착수 자체가 불가능했습니다.
            //   같은 관측을 비전 경로(vision_encoder.rs)는 이미 남기고 있습니다.
            //
            //  ── 왜 '실현 최댓값' 인가 ──
            //   CATEGORY-NEUTRAL 은 gumbel_expected_z(N) 으로 카테고리 크기 편향을
            //   보정하는데, 이때 N 을 '스키마상 필드 수' 로 가정합니다.
            //   그런데 같은 카테고리의 필드들은 동의어로 상관되어 있어
            //   실효 드로잉 수 N_eff < N 입니다.
            //   실현 최댓값의 분포를 쌓아 두면 그 분포에서 N_eff 를 역산할 수 있고,
            //   구조가 아니라 실측이 보정치를 정하게 됩니다.
            //
            //  ── n_fields 를 keys 기준으로 세는 이유 ──
            //   t_field_names 에는 라벨 뱅크가 비어 임베딩이 만들어지지 않은 필드도 있습니다.
            //   그런 필드는 이 행렬에 열로 존재하지 않으므로 드로잉에 참여하지 않았습니다.
            //   실제로 경쟁한 키만 세야 N 과 실현 최댓값의 짝이 맞습니다.
            //
            //  ── Phase 0 원칙 ──
            //   present / absent_fields 판정에는 전혀 손대지 않습니다. 관측만 추가합니다.
            {
                let mut sds_cat_fields: std::collections::HashMap<String, std::collections::HashSet<String>> =
                    std::collections::HashMap::new();
                let mut sds_cat_max: std::collections::HashMap<String, f32> =
                    std::collections::HashMap::new();
                for ki in 0..keys.len() {
                    let c = key_cat[ki].clone();
                    if c == "-" { continue; }
                    sds_cat_fields.entry(c.clone()).or_default().insert(keys[ki].clone());
                    let mut m = f32::MIN;
                    for ei in 0..evidence.len() {
                        let v = net[ki][ei];
                        if v == f32::MIN { continue; }
                        if v > m { m = v; }
                    }
                    if m == f32::MIN { continue; }
                    let e = sds_cat_max.entry(c).or_insert(f32::MIN);
                    if m > *e { *e = m; }
                }
                for (c, m) in sds_cat_max.iter() {
                    let n = sds_cat_fields.get(c).map(|s| s.len()).unwrap_or(0);
                    if n == 0 { continue; }
                    crate::utils::score_dynamics::record_category_max(c, n, *m);
                }
                // 게이트 자체의 규모도 남깁니다.
                // 증거가 몇 개일 때 부재 판정이 얼마나 나오는지가
                // '이 게이트가 과도하게 필드를 잘라내는가' 의 유일한 근거입니다.
                crate::utils::score_dynamics::record_baseline(
                    "trading.presence_evidence",
                    evidence.len() as f32,
                );
                if !t_field_names.is_empty() {
                    crate::utils::score_dynamics::record_baseline(
                        "trading.presence_absent_ratio",
                        absent_fields.len() as f32 / t_field_names.len() as f32,
                    );
                }
            }
            let mut hit_summary: Vec<String> = cat_hits.iter()
                .map(|(c, n)| format!("{}({})", c, n)).collect();
            hit_summary.sort();
            emit_term(&format!(
                "  🧭 [PRESENCE GATE] 증거 {}개 | 카테고리 argmax 분포: {} | 존재 {}필드 / 부재 {}필드",
                evidence.len(),
                if hit_summary.is_empty() { "-".to_string() } else { hit_summary.join(" ") },
                t_field_names.len().saturating_sub(absent_fields.len()),
                absent_fields.len()
            ));
            {
                let mut by_cat: std::collections::HashMap<String, Vec<String>> =
                    std::collections::HashMap::new();
                for f in absent_fields.iter() {
                    let c = crate::logic::trade_field_category(f);
                    let c = if c.is_empty() { "-".to_string() } else { c.to_string() };
                    by_cat.entry(c).or_default().push(f.clone());
                }
                let mut cats: Vec<&String> = by_cat.keys().collect();
                cats.sort();
                for c in cats {
                    let mut fs = by_cat.get(c).cloned().unwrap_or_default();
                    fs.sort();
                    emit_term(&format!(
                        "    ⚪ [NOT PRESENT / {}] {}개: {:?}",
                        c, fs.len(), fs.iter().take(12).collect::<Vec<_>>()
                    ));
                }
            }
        }
    }

    // 🌟 [PART 1 / EARLY GATE + LPT] 모델 적재(`secure_vram_relay`) 이전에 실행 대상 카테고리를 먼저
    //    선별하고, 품목 표(가중치 3) > 당사자/조건(가중치 2) > 단답 코드(가중치 1) LPT 순으로 정렬합니다.
    //    모든 카테고리가 PLINKO/부재로 스킵되면 Qwen3.5 VRAM 전환 자체를 건너뜁니다.
    let mut pending_cats: Vec<(&str, Vec<String>, Vec<String>, String)> = Vec::new();
    for cat in &categories {
        let cat_schema_fields: Vec<String> = trade_fields.iter()
            .map(|(f, _, _, _)| f.clone())
            .filter(|f| crate::logic::trade_field_category(f) == *cat)
            .collect();
        let absent_in_cat: Vec<String> = cat_schema_fields.iter()
            .filter(|f| absent_fields.contains(*f))
            .cloned()
            .collect();
        let absent_set: std::collections::HashSet<String> = absent_in_cat.iter().cloned().collect();
        let schema_prompt = crate::parsing::get_trade_category_schema_present(cat, &doc_type, &absent_set);
        if schema_prompt.contains("SCHEMA:\n{}") || schema_prompt.contains("SCHEMA:\n[ {} ]") {
            emit_term(&format!("[TRADING STEP B] Category '{}' has no fields for {}. Skipping.", cat.to_uppercase(), doc_type));
            continue;
        }
        if !cat_schema_fields.is_empty() && absent_in_cat.len() == cat_schema_fields.len() {
            emit_term(&format!(
                "  ⚪ [PRESENCE SKIP] Category '{}' 의 필드 {}개가 이 문서에 하나도 인쇄되어 있지 않습니다. LLM 호출을 생략합니다. (빈 슬롯 창작 차단)",
                cat.to_uppercase(), cat_schema_fields.len()
            ));
            continue;
        }
        if !crate::logic::is_trade_array_category(cat) {
            let filled = final_data_map.get(*cat)
                .and_then(|v| v.as_object())
                .map(|o| o.iter().filter(|(k, _)| *k != "doc_type").count())
                .unwrap_or(0);

            let schema_field_count = schema_prompt.lines()
                .filter(|l| l.trim_start().starts_with('"'))
                .count();
            if schema_field_count > 0 && filled >= schema_field_count {
                emit_term(&format!("  ⚡ [TRADING LLM SKIP] Category '{}' 는 PLINKO 가 {}/{} 필드를 전부 확정하여 LLM 호출을 생략합니다.",
                    cat.to_uppercase(), filled, schema_field_count));
                continue;
            }

            let present_cnt = cat_schema_fields.len().saturating_sub(absent_in_cat.len());
            if present_cnt > 0 && filled >= present_cnt {
                emit_term(&format!(
                    "  ⚡ [PRESENCE LLM SKIP] Category '{}' 는 존재 필드 {}개를 PLINKO 가 전부 확정했습니다. (부재 {}개 제외) LLM 호출을 생략합니다.",
                    cat.to_uppercase(), present_cnt, absent_in_cat.len()
                ));
                continue;
            }
        }
        pending_cats.push((*cat, cat_schema_fields, absent_in_cat, schema_prompt));
    }

    pending_cats.sort_by_key(|(cat, fields, absent, _)| {
        let weight = crate::models::doc_vision::vision_crop::crop_lpt_category_weight(
            cat,
            crate::logic::TRADE_ARRAY_CATEGORIES,
        );
        let remaining = fields.len().saturating_sub(absent.len());
        (std::cmp::Reverse(weight), std::cmp::Reverse(remaining))
    });

    if !pending_cats.is_empty() {
        model.secure_vram_relay(crate::model::ModelSize::Qwen3_5, None, Some(cancellation_token.clone()), false, None).await?;
    } else {
        emit_term("  ⚡ [TRADING EARLY GATE] 모든 카테고리가 결정론/부재로 종결되어 Qwen3.5 적재·VRAM 전환을 생략합니다.");
    }
    for (cat, cat_schema_fields, absent_in_cat, schema_prompt) in pending_cats {
        if cancellation_token.load(Ordering::Relaxed) { return Err(anyhow::anyhow!("Task cancelled")); }

        
        let claimed_ctx = if assigned_fields.is_empty() {
            String::new()
        } else {
            let mut claimed: Vec<(&String, &String)> = assigned_fields.iter().collect();
            claimed.sort();
            let list: Vec<serde_json::Value> = claimed.into_iter()
                .map(|(k, v)| json!({ "target_column": k, "extracted_value": v }))
                .collect();
            format!("\n\n[ALREADY CLAIMED VALUES]\nThese values are already assigned to OTHER fields by the deterministic engine. You MUST NOT return any of them:\n{}",
                serde_json::to_string_pretty(&logis_schema::json_order::SortedSlice(&list)).unwrap_or_default())
        };

        // 🌟 [PRESENCE FILTER v2] 부재 필드는 스키마 자체에서 빠졌으므로
        //    "null 로 답하라" 는 지시문이 더는 필요 없습니다. 로그만 남깁니다.
        if !absent_in_cat.is_empty() {
            emit_term(&format!(
                "  🚧 [PRESENCE FILTER] Category '{}' | 존재 {}필드 / 부재 {}필드 (스키마에서 제거) {:?}",
                cat.to_uppercase(),
                cat_schema_fields.len().saturating_sub(absent_in_cat.len()),
                absent_in_cat.len(),
                absent_in_cat.iter().take(10).collect::<Vec<_>>()
            ));
        }
        let absent_ctx = String::new();

        emit_term(&format!("[TRADING STEP B] Extracting category '{}' for {}...", cat.to_uppercase(), doc_type));
        log_task_progress(app_handle, &task.id, &json!({
            "category": format!("Extraction ({})", cat.to_uppercase()),
            "summary": format!("Extracting {} fields...", cat),
            "spinner": "⠋"
        }));

        if let Some(gen) = model.qwen3_5_generator.lock().await.as_mut() {
            
            
            
            let params = crate::openai_types::ChatCompletionParameters {
                messages: vec![
                    crate::openai_types::ChatCompletionRequestMessage::System(
                        crate::openai_types::ChatCompletionRequestSystemMessage {
                            content: format!("[PUG CONTENT — attribute-stripped]\n{}{}{}", content_pug, claimed_ctx, absent_ctx),
                            name: None,
                        },
                    ),
                    crate::openai_types::ChatCompletionRequestMessage::User(
                        crate::openai_types::ChatCompletionRequestUserMessage {
                            content: crate::openai_types::ChatCompletionRequestUserMessageContent::Text(
                                schema_prompt,
                            ),
                            name: None,
                        },
                    ),
                ],
                model: "qwen3.5".to_string(),
                max_tokens: Some(1024),
                temperature: Some(0.0),
                top_p: Some(0.95),
                ..Default::default()
            };
            let res = gen.generate(
                params,
                Some(cancellation_token.clone()),
                
                Some(format!("{}_{}_{}", task.id, page_label, cat)),
                None, None, None
            ).await?;
            let mut tile_json = crate::parsing::parse_json_from_llm(&res);
            
            if let Some(obj) = tile_json.as_object_mut() {
                let ks: Vec<String> = logis_schema::json_order::sorted_keys(obj).cloned().collect();
                let mut protected = 0usize;
                for k in ks {
                    if assigned_fields.contains_key(&k) {
                        obj.remove(&k);
                        emit_term(&format!("    🛡️ [PLINKO PROTECT] '{}' 는 결정론 확정값을 유지하고 LLM 결과를 폐기합니다.", k));
                        crate::utils::score_dynamics::record_field_seen(&k);
                        crate::utils::score_dynamics::record_near_miss(&k);
                        protected += 1;
                    }
                }
                if protected > 0 {
                    crate::utils::score_dynamics::record_baseline(
                        "trading.llm_override_blocked",
                        protected as f32,
                    );
                }
            }
            if !absent_fields.is_empty() {
                let mut dropped: Vec<String> = Vec::new();
                prune_absent_keys(&mut tile_json, &absent_fields, &mut dropped);
                if !dropped.is_empty() {
                    emit_term(&format!(
                        "    🚫 [PRESENCE DROP] Category '{}' | LLM 이 부재 필드 {}개를 채웠으나 폐기합니다: {:?}",
                        cat.to_uppercase(), dropped.len(), dropped.iter().take(12).collect::<Vec<_>>()
                    ));
                }
            }
            crate::model::merge_json_manual(&mut final_data_map, cat, tile_json);
        }
    }

    if !assigned_fields.contains_key("doc_number") {
        drop_an_invented_number(&mut final_data_map, &content_pug, &emit_term);
    }
    drop_an_invented_unit(&mut final_data_map, &content_pug, &emit_term);
    let called = |field: &str, label: &str| t_field_names.iter().position(|name| name == field).is_some_and(|f| is_own_name(label, &t_own_names[f]) || is_own_name(first_name(label), &t_own_names[f]));
    // "Nom" under "Exportateur" is a name of the one who sends
    let of_a_side = |field: &str, label: &str| ["sender_", "recipient_", "notify_"].iter().any(|side| field.starts_with(side)) && ["name", "address"].iter().any(|what| field.ends_with(&format!("_{what}")) && called(&format!("party_{what}"), label));
    let is_named = |field: &str, label: &str| goes_by_name(field) && called(field, label) || of_a_side(field, label);
    drop_a_copy(&mut final_data_map, &assigned_fields, &detail_pairs, &content_pug, &is_named, &emit_term);
    drop_an_invented_voyage(&mut final_data_map, &content_pug, &emit_term);
    drop_a_ship_among_the_parties(&mut final_data_map, &assigned_fields, &emit_term);
    drop_a_country_of_the_other_side(&mut final_data_map, &assigned_fields, &emit_term);
    take_the_seller_of_the_letterhead(&mut final_data_map, &pug_lines, &detail_pairs, &doc_type, &doc_lang, &assigned_fields, &emit_term);
    if let Some(names) = names_of("party_name") {
        who_signs_is_no_party(&mut final_data_map, &detail_pairs, &names, &emit_term);
    }
    keep_names_and_places_apart(&mut final_data_map, &pug_lines, &assigned_fields, &emit_term);
    take_the_note_of_delivery(&mut final_data_map, &detail_pairs, &emit_term);
    if !assigned_fields.contains_key("signatory_name") {
        take_who_signs_for_a_company(&mut final_data_map, &pug_lines, &detail_pairs, &emit_term);
    }
    let currency_is_printed = !assigned_fields.contains_key("currency") && take_the_printed_currency(&mut final_data_map, &pug_lines, &emit_term);
    if let Some(names) = t_field_names.iter().position(|name| name == "party_address").map(|f| &t_own_names[f]) {
        give_a_letterhead_its_address(&mut final_data_map, &detail_pairs, names, &assigned_fields, &emit_term);
    }
    final_data_map.values_mut().for_each(|part| take_the_printed_point(part, &content_pug, &doc_lang));
    check_the_lines_of_goods(&mut final_data_map, &pug_lines, &doc_lang, &emit_term);
    reconcile_party_sections(
        &pug_lines,
        &detail_pairs,
        party_evidence.as_ref(),
        &t_field_names,
        &assigned_fields,
        &mut final_data_map,
        &emit_term,
    );
    // A row that names a role and nobody in it says nothing: "Notify party" once more, without the company
    if let Some(rows) = final_data_map.get_mut("other_parties").and_then(|v| v.as_array_mut()) {
        rows.retain(|row| ["party_name", "party_address", "party_contact", "signatory_name"].iter().any(|field| row.get(field).is_some_and(|value| !is_empty_value(value))));
    }
    emit_term(&format!(
        "[TRADING PAGE {}/{}] ✅ 페이지 추출 완료 (doc_type='{}', lang='{}')",
        page_idx + 1, total_pages, doc_type, doc_lang
    ));
    carry_section = heading_at_the_end(&pug_lines, &detail_pairs);
    let mut sure = read_from_the_page(&final_data_map, &assigned_fields, &pug_lines);
    sure.extend(currency_is_printed.then(|| "currency".to_string()));
    final_data_map.insert(SURE_KEY.to_string(), json!(sure));
    page_results.push((doc_type.clone(), doc_lang.clone(), final_data_map));
    }

    model.deep_purge_resources().await;
    crate::utils::resources::wait_for_resources_settled(1200, 800, Some(cancellation_token), model.device_config.gpu_id as u32).await?;

    if page_results.is_empty() {
        return Err(anyhow::anyhow!("Trading extraction produced no result from any page."));
    }

    let mut merged_order: Vec<String> = Vec::new();
    let mut merged_docs: std::collections::HashMap<String, (String, serde_json::Map<String, Value>, usize)> =
        std::collections::HashMap::new();

    for (dt, dl, map) in page_results.into_iter() {
        if !merged_order.iter().any(|x| x == &dt) { merged_order.push(dt.clone()); }
        let slot = merged_docs
            .entry(dt.clone())
            .or_insert_with(|| (dl.clone(), serde_json::Map::new(), 0usize));
        merge_trading_page_map(&mut slot.1, &map);
        slot.2 += 1;
    }

    emit_term(&format!(
        "[TRADING MERGE] 페이지 {}장 → 문서 {}건으로 병합: {:?}",
        total_pages,
        merged_order.len(),
        merged_order.iter()
            .map(|d| format!("{}({}p)", d, merged_docs.get(d).map(|s| s.2).unwrap_or(0)))
            .collect::<Vec<_>>()
    ));

    
    for doc_type in merged_order.into_iter() {
    let (doc_lang, mut merged_map, merged_page_count) = match merged_docs.remove(&doc_type) {
        Some(v) => v,
        None => continue,
    };
    merged_map.remove(SURE_KEY);

    if doc_type.eq_ignore_ascii_case("TRACKING") {
        emit_term(
            "  📦 [PARCEL EXIT] doc_type='TRACKING' 은 무역 서식이 아니라 택배 라벨입니다. \
             무역 스키마가 없어 청크가 생성되지 않으므로 trading 저장을 건너뜁니다. \
             (commerce 트랙에서 재추출하십시오)"
        );
        continue;
    }
    emit_term(&format!(
        "\n[TRADING DOC] ▶ doc_type='{}' (페이지 {}장 병합) 저장 파이프라인 시작",
        doc_type, merged_page_count
    ));

    let mut extracted_data = Value::Object(merged_map);
    if let Some(map) = extracted_data.as_object_mut() {
        numbers_in_one_form(map, &doc_lang);
        crate::model::merge::drop_row_echo_columns(map, &emit_term);
        crate::model::merge::reconcile_monetary_axes(map, &emit_term);
        crate::model::merge::reconcile_package_axes(map, &emit_term);
        crate::model::merge::reconcile_weight_basis(map, &emit_term);
        crate::model::merge::reroute_closed_vocab_values(map, &doc_type, &emit_term);
    }    
    {
        // 🌟 other_parties / settlement 추가. 비전 경로는 이미 party_name 을 루트에 올리고
        //    있어 두 경로의 루트 축이 어긋나 있었습니다.
        const TRADE_GROUPS_FLAT: [&str; 8] = crate::logic::TRADE_FLATTEN_GROUPS;

        fn canonical_name(raw: &str) -> String {
            crate::utils::bias_schema::canonical_field_name(raw)
        }

        let source = extracted_data.clone();
        let mut hoisted: Vec<String> = Vec::new();

        for group in TRADE_GROUPS_FLAT.iter() {
            let src = match source.get(*group).and_then(|v| v.as_object()) {
                Some(o) => o.clone(),
                None => continue,
            };
            let obj = extracted_data.as_object_mut().unwrap();
            for (k, v) in logis_schema::json_order::sorted_iter(&src) {
                if v.is_null() { continue; }
                if let Some(s) = v.as_str() {
                    if crate::model::merge::is_schema_echo(s) { continue; }
                }
                let name = canonical_name(&k);
                if obj.get(&name).map_or(false, |x| !x.is_null()) { continue; }
                obj.insert(name.clone(), v.clone());
                hoisted.push(name);
            }
        }

        
        for (arr_key, promote) in [
            ("containers", vec!["container_number", "seal_number"]),
            ("line_items", vec!["hs_code"]),
        ] {
            let arr = match source.get(arr_key).and_then(|v| v.as_array()) {
                Some(a) => a.clone(),
                None => continue,
            };
            let obj = extracted_data.as_object_mut().unwrap();
            for field in promote {
                if obj.get(field).map_or(false, |x| !x.is_null()) { continue; }
                if let Some(v) = arr.iter().find_map(|it| it.get(field)) {
                    obj.insert(field.to_string(), v.clone());
                    hoisted.push(field.to_string());
                }
            }
        }

        emit_term(&format!(
            "[TRADING STEP C] 🌟 [TRADING FLATTEN v3] data 루트로 승격한 축 {}개: {:?}",
            hoisted.len(),
            hoisted.iter().take(12).collect::<Vec<_>>()
        ));
        
        {
            let arr_hoisted = hoist_array_identifiers(&mut extracted_data);
            if arr_hoisted > 0 {
                emit_term(&format!(
                    "[TRADING STEP C] 🧬 [ARRAY FLATTEN] 배열 카테고리에서 식별자 축 {}개를 루트로 승격했습니다.",
                    arr_hoisted
                ));
            }
        }

        {
            let legacy = extracted_data.get("reference_number")
                .and_then(|v| v.as_str())
                .map(|s| s.trim().to_string())
                .filter(|s| !crate::model::merge::is_schema_echo(s));

            if let Some(val) = legacy {
                
                let prefix: String = val
                    .chars()
                    .take_while(|c| c.is_ascii_alphabetic() || *c == '_')
                    .collect::<String>()
                    .to_uppercase();

                if let Some(field) = crate::logic::trade_reference_field_of(&prefix) {
                    let already = extracted_data.get(field)
                        .and_then(|v| v.as_str())
                        .map_or(false, |s| !crate::model::merge::is_schema_echo(s));
                    if !already {
                        extracted_data.as_object_mut().unwrap()
                            .insert(field.to_string(), json!(val.clone()));
                        emit_term(&format!(
                            "  🔀 [REFERENCE PROMOTION] reference_number='{}' 를 접두어 '{}' 기준으로 '{}' 축으로 승격했습니다.",
                            val, prefix, field
                        ));
                    }
                } else if !prefix.is_empty() {
                    emit_term(&format!(
                        "  ⚪ [REFERENCE PROMOTION SKIP] reference_number='{}' 의 접두어 '{}' 는 알려진 서식 코드가 아니라 승격하지 않습니다.",
                        val, prefix
                    ));
                }
            }
        }

        {
            if let Some(self_field) = crate::logic::trade_reference_field_of(&doc_type) {
                let self_ref = extracted_data.get(self_field)
                    .and_then(|v| v.as_str())
                    .map(|s| s.trim().to_string())
                    .unwrap_or_default();
                let own = extracted_data.get("doc_number")
                    .and_then(|v| v.as_str())
                    .map(|s| s.trim().to_string())
                    .unwrap_or_default();
                if !self_ref.is_empty() && !own.is_empty()
                    && normalize_entity_key(&self_ref) == normalize_entity_key(&own)
                {
                    extracted_data.as_object_mut().unwrap().remove(self_field);
                    emit_term(&format!(
                        "  🧹 [SELF-REFERENCE DROP] '{}' 가 자기 자신({})을 가리키고 있어 릴레이 축에서 제거했습니다.",
                        self_field, own
                    ));
                }
            }
        }

        normalize_trading_data(&mut extracted_data, &doc_lang);
        if let Some(obj) = extracted_data.as_object_mut() {
            let li_non_empty = obj
                .get("line_items")
                .and_then(|v| v.as_array())
                .map_or(false, |a| !a.is_empty());
            let it_non_empty = obj
                .get("items")
                .and_then(|v| v.as_array())
                .map_or(false, |a| !a.is_empty());
            if li_non_empty && !it_non_empty {
                if let Some(cloned) = obj.get("line_items").cloned() {
                    obj.insert("items".to_string(), cloned);
                }
            } else if it_non_empty && !li_non_empty {
                if let Some(cloned) = obj.get("items").cloned() {
                    obj.insert("line_items".to_string(), cloned);
                }
            }
        }
        let extracted_containers = logis_schema::logistics_domain::extract_containers(&extracted_data);
        let primary_relay_raw = extracted_data
            .get("doc_number")
            .or_else(|| extracted_data.get("no"))
            .and_then(|v| v.as_str())
            .unwrap_or("");
        let primary_relay_key = logis_schema::hash::canonical_relay_key(&doc_type, "", primary_relay_raw);
        let natural_text = parsing::json_to_natural_language(&extracted_data);
        let masked_text = natural_text.clone();
        if let Some(obj) = extracted_data.as_object_mut() {
            obj.insert("text".to_string(), json!(natural_text));
            obj.insert("masked_text".to_string(), json!(masked_text));
            obj.insert("mode".to_string(), json!("shipping"));
            obj.insert("type".to_string(), json!(doc_type.clone()));
            if !extracted_containers.is_empty() {
                obj.entry("containers".to_string())
                    .or_insert_with(|| json!(extracted_containers));
            }
            if !primary_relay_key.is_empty() {
                obj.insert("canonical_relay_key".to_string(), json!(primary_relay_key));
            }
        }
        let track_a_report = crate::model::trade_verify::verify_and_enrich_extracted_trade_doc(
            &doc_type,
            &mut extracted_data,
            "",
        );
        if !track_a_report.repaired_codes.is_empty() {
            emit_term(&format!(
                "  🔧 [PRE-G3 CODE REPAIR] {:?}",
                track_a_report.repaired_codes
            ));
        }
        if !track_a_report.rejected_codes.is_empty() {
            emit_term(&format!(
                "  🚫 [PRE-G3 CODE REJECTED] {:?}",
                track_a_report.rejected_codes
            ));
        }
        if !track_a_report.warnings.is_empty() {
            emit_term(&format!(
                "  ⚠️ [TRADE AUDIT PRE-CHECK] {:?}",
                track_a_report.warnings
            ));
        }
        emit_term(&format!(
            "[TRADING STEP C] 🔢 [NORMALIZE + 3-TIER SCOPE] lot={} contract={:?} consol={:?}",
            track_a_report.scope.lot_key,
            track_a_report.scope.contract_key,
            track_a_report.scope.consol_key
        ));
        if let Some(obj) = extracted_data.as_object_mut() {
            let gv = logis_schema::ingest_gate::gate_ingest_record(
                obj,
                &doc_type,
                "shipping",
                logis_schema::ingest_gate::ChannelOrigin::UntrustedDocumentText,
                &[("type", doc_type.as_str())],
            );
            if gv.stripped_covert_count > 0
                || !gv.physical_anomalies.is_empty()
                || !gv.rejected_codes.is_empty()
            {
                emit_term(&format!(
                    "  🛡️ [INGEST GATE / TRADING] covert_stripped={} anomalies={:?} rejected_codes={:?}",
                    gv.stripped_covert_count, gv.physical_anomalies, gv.rejected_codes
                ));
            }
        }
    }

    let store = {
        let store_guard = store_mutex.lock().await;
        store_guard.as_ref().ok_or_else(|| anyhow::anyhow!("Store not initialized"))?.clone()
    };
    
    let doc_number = extracted_data.get("doc_number")
        .or_else(|| extracted_data.get("document_number"))
        .and_then(|s| s.as_str())
        .map(|s| s.trim().to_string())
        .filter(|s| !crate::model::merge::is_schema_echo(s))
        .or_else(|| {
            extracted_data.get("header")
                .and_then(|h| h.get("doc_number").or_else(|| h.get("document_number")))
                .and_then(|s| s.as_str())
                .map(|s| s.trim().to_string())
                .filter(|s| !crate::model::merge::is_schema_echo(s))
        })
        .unwrap_or_else(|| {
            let seed = extracted_data.get("text")
                .and_then(|v| v.as_str())
                .map(|s| s.to_string())
                .unwrap_or_else(|| serde_json::to_string(&logis_schema::json_order::Sorted(&extracted_data)).unwrap_or_default());
            let fallback = format!("AUTO-{}-{}", doc_type, crate::utils::hash::digest(&seed));
            emit_term(&format!(
                "  ⚠️ [DOC NUMBER FALLBACK] '{}' 문서에서 문서번호를 찾지 못했습니다. 내용 기반 결정론 ID '{}' 를 사용합니다. (task_id 를 쓰면 재스캔마다 중복 문서가 생깁니다)",
                doc_type, fallback
            ));
            fallback
        });

    
    let clean_no = normalize_entity_key(&doc_number);
    emit_term(&format!("[TRADING] 🔑 문서 식별자 확정: '{}' → 정규화 '{}'", doc_number, clean_no));
    let index_val = entity_index(&doc_type, &team_id, &doc_number);
    let hashed_item_id = entity_id(&team_id, index_val);

    if let Some(obj) = extracted_data.as_object_mut() {
        obj.insert("id".to_string(), json!(hashed_item_id.clone()));
        obj.insert("index".to_string(), json!(index_val));
        obj.insert("doc_type".to_string(), json!(doc_type.clone()));
        obj.insert("doc_number".to_string(), json!(doc_number.clone()));
        obj.insert("no".to_string(), json!(doc_number.clone()));
        obj.insert("updated_at".to_string(), json!(chrono::Utc::now().timestamp_millis()));
        obj.insert(crate::utils::canonical::LEDGER_KEY.to_string(), json!("count"));
    }

    let text_to_embed = extracted_data.get("text").and_then(|v| v.as_str()).map(|s| s.to_string()).unwrap_or_default();
    let item_digest = crate::utils::hash::digest(&text_to_embed);
    let item_vector = model.get_embedding(text_to_embed.clone()).await.unwrap_or(vec![0.0; logis_schema::embed_space::EMBED_DIM]);

    let (cc_val, bcc, mut ref_val) = crate::parsing::trading_envelope(
        &team_id,
        &doc_type,
        &extracted_data,
        &hashed_item_id,
    );
    let final_scope = crate::parsing::resolve_trade_scope_bundle(&doc_type, &extracted_data, &hashed_item_id);
    if let Some(obj) = extracted_data.as_object_mut() {
        obj.insert("lot_ref".to_string(), json!(final_scope.lot_key));
    }
    emit_term(&format!(
        "  🧭 [TRADING ENVELOPE] cc='{}' | bcc='{}' | ref='{}' (거래 건 축)",
        cc_val, bcc, ref_val
    ));

    
    let prev_json: Option<Value> = Box::pin(store
        .get_item_by_id("items", &hashed_item_id))
        .await
        .ok()
        .flatten()
        .and_then(|d| serde_json::from_str::<Value>(&d.json_data).map(logis_schema::json_order::sorted).ok());
    let prev_prior = crate::utils::canonical::ledger_prior(prev_json.as_ref());
    let mut carried: Vec<String> = Vec::new();
    if prev_prior == crate::utils::canonical::LedgerPrior::Placeholder {
        if let (Some(prev), Some(obj)) = (prev_json.as_ref().and_then(|v| v.as_object()), extracted_data.as_object_mut()) {
            for (k, v) in logis_schema::json_order::sorted_iter(prev) {
                if !(k.starts_with("rel_") || k.starts_with("reference_")) {
                    continue;
                }
                if crate::utils::canonical::relay_value_is_placeholder(k, v) {
                    continue;
                }
                let blank_here = obj
                    .get(k)
                    .map_or(true, |cur| crate::utils::canonical::relay_value_is_placeholder(k, cur));
                if blank_here {
                    obj.insert(k.clone(), v.clone());
                    carried.push(k.clone());
                }
            }
        }
    }
    let (item_digest, item_vector) = if carried.is_empty() {
        (item_digest, item_vector)
    } else {
        crate::utils::score_dynamics::record_baseline("trading.relay_placeholder_carry", carried.len() as f32);
        emit_term(&format!(
            "  🧷 [PLACEHOLDER CARRY] '{}' 자리에 다른 서식이 먼저 만든 자리 초안이 있었습니다. 초안이 들고 있던 연결 축 {:?} 을 원본으로 옮긴 뒤 저장합니다. 옮기지 않으면 원본 저장이 초안을 덮어 역방향 연결이 사라집니다.",
            hashed_item_id, carried
        ));
        let carried_text = parsing::json_to_natural_language(&extracted_data);
        if let Some(obj) = extracted_data.as_object_mut() {
            obj.insert("text".to_string(), json!(carried_text.clone()));
            obj.insert("masked_text".to_string(), json!(carried_text.clone()));
        }
        let carried_digest = crate::utils::hash::digest(&carried_text);
        let carried_vector = model.get_embedding(carried_text).await.unwrap_or(vec![0.0; logis_schema::embed_space::EMBED_DIM]);
        (carried_digest, carried_vector)
    };

    Box::pin(save_item(&store, "items", &hashed_item_id, &doc_type, extracted_data.clone(), Some(item_vector.clone()),
        &from_addr, &team_id, &cc_val, &bcc, &ref_val, Some(&item_digest))).await;
    let _ = Box::pin(store
        .apply_and_persist_supersede_chain(
            &team_id,
            &cc_val,
            &doc_type,
            &hashed_item_id,
            &extracted_data,
        ))
        .await;

    let relay_targets = crate::logic::related_trading(&doc_type);
    let mut relay_linked = 0usize;
    let mut relay_drafted = 0usize;
    let mut relay_skipped: Vec<String> = Vec::new();
    let mut relay_draft_types: Vec<&'static str> = Vec::new();
    let mut relay_promoted_types: Vec<&'static str> = Vec::new();

    for foreign_type in relay_targets {
        if cancellation_token.load(Ordering::Relaxed) { return Err(anyhow::anyhow!("Task cancelled")); }

        let (mine_field, foreign_field) = match crate::logic::trading_relay_pair(&doc_type, foreign_type) {
            Some(p) => p,
            None => continue,
        };
        
        let ref_raw = extracted_data.get(mine_field)
            .and_then(|v| v.as_str())
            .map(|s| s.trim().to_string())
            .filter(|s| !crate::model::merge::is_schema_echo(s));

        let ref_display = match ref_raw {
            Some(r) => r,
            None => {
                relay_skipped.push(format!("{}({})", foreign_type, mine_field));
                continue;
            }
        };

        let clean_ref = normalize_entity_key(&ref_display);
        if clean_ref.is_empty() {
            relay_skipped.push(format!("{}({})", foreign_type, mine_field));
            continue;
        }

        
        if clean_ref == clean_no {
            if !foreign_type.eq_ignore_ascii_case(&doc_type) {
                emit_term(&format!(
                    "  ⚠️ [RELAY SELF-LOOP / SUSPECT] {}.{} 가 자기 문서번호({})와 같습니다. 이 참조가 기대하는 문서 타입은 '{}' 인데 이 문서는 '{}' 입니다. doc_number 오배정으로 '{}' 갈래가 소멸할 수 있습니다.",
                    doc_type, mine_field, ref_display, foreign_type, doc_type, foreign_type
                ));
            } else {
                emit_term(&format!(
                    "  🧹 [RELAY SELF-LOOP] {}.{} 가 자기 문서번호({})와 같아 릴레이를 건너뜁니다.",
                    doc_type, mine_field, ref_display
                ));
            }
            continue;
        }

        
        
        
        let foreign_index = entity_index(foreign_type, &team_id, &ref_display);
        let mine_col = crate::logic::trading_index_column(&doc_type);
        let foreign_col = crate::logic::trading_index_column(foreign_type);

        
        extracted_data.as_object_mut().unwrap()
            .insert(foreign_col.clone(), json!(foreign_index));
        emit_term(&format!(
            "  🔑 [TRADING INDEX] {}.{} = {} (근거 {}='{}' → 정규화 '{}')",
            doc_type, foreign_col, foreign_index, mine_field, ref_display, clean_ref
        ));
        
        let mut hit: Option<(String, Value)> = None;

        {
            let idx_filter = format!(
                "type = '{}' AND data LIKE '%\"index\":{}%'",
                foreign_type,
                foreign_index
            );
                        
            if let Ok(results) = store.get_all_items("items", 1, 0, Some(idx_filter)).await {
                if let Some(doc) = results.into_iter().next() {
                    if let Ok(data) = serde_json::from_str::<Value>(&doc.json_data).map(logis_schema::json_order::sorted) {
                        hit = Some((doc.id, data));
                        emit_term(&format!(
                            "  🔍 [RELAY LOOKUP 1st] index={} 로 '{}' 문서 발견: '{}'",
                            foreign_index, foreign_type, &hit.as_ref().unwrap().0
                        ));
                    }
                }
            }
        }

        if hit.is_none() {
            if let Ok(Some((foreign_id, foreign_data))) = store.find_item_by_property("items", foreign_field, &json!(doc_number)).await {
                
                let found_type = foreign_data.get("type").and_then(|v| v.as_str()).unwrap_or("");
                if found_type == foreign_type {
                    hit = Some((foreign_id.clone(), foreign_data));
                    emit_term(&format!(
                        "  🔍 [RELAY LOOKUP 2nd] find_item_by_property('{}', '{}') 로 '{}' 문서 발견: '{}'",
                        foreign_field, doc_number, foreign_type, &foreign_id
                    ));
                } else {
                    emit_term(&format!(
                        "  ⚠️ [RELAY TYPE GUARD] '{}' 필드 매칭 문서의 type='{}' 이 기대 '{}' 와 불일치하여 스킵.",
                        foreign_field, found_type, foreign_type
                    ));
                }
            }
        }
        
        if hit.is_none() {
            if let Ok(Some((foreign_id, foreign_data))) = store.find_item_by_property("items", "doc_number", &json!(ref_display)).await {
                let found_type = foreign_data.get("type").and_then(|v| v.as_str()).unwrap_or("");
                if found_type == foreign_type {
                    hit = Some((foreign_id.clone(), foreign_data));
                    emit_term(&format!(
                        "  🔍 [RELAY LOOKUP 3rd] find_item_by_property('doc_number', '{}') 로 '{}' 문서 발견: '{}'",
                        ref_display, foreign_type, &foreign_id
                    ));
                } else {
                    emit_term(&format!(
                        "  ⚠️ [RELAY TYPE GUARD] doc_number 매칭 문서의 type='{}' 이 기대 '{}' 와 불일치하여 스킵.",
                        found_type, foreign_type
                    ));
                }
            }
        }

        if let Some((fid, fdata)) = hit.clone() {
            let found_type = fdata.get("type")
                .or_else(|| fdata.get("doc_type"))
                .and_then(|v| v.as_str())
                .unwrap_or("");
            if !found_type.is_empty() && found_type != foreign_type {
                emit_term(&format!(
                    "  🚫 [RELAY TYPE GUARD v2] '{}' 는 type='{}' 인데 '{}' 로 갱신하려 했습니다. 문서 변조를 막기 위해 이 릴레이를 폐기합니다.",
                    fid, found_type, foreign_type
                ));
                hit = None;
            }
        }

        match hit {
            Some((foreign_id, mut foreign_data)) => {
                let foreign_prior = crate::utils::canonical::ledger_prior(Some(&foreign_data));
                let was_draft = foreign_prior == crate::utils::canonical::LedgerPrior::Draft;
                let is_placeholder = foreign_prior == crate::utils::canonical::LedgerPrior::Placeholder;
                emit_term(&format!(
                    "[TRADING RELAY] Found existing {} document '{}' (state: {:?}).",
                    foreign_type, foreign_id, foreign_prior
                ));

                {
                    let o = foreign_data.as_object_mut().unwrap();

                    o.insert(mine_col.clone(), json!(index_val));                    
                    o.insert(foreign_field.to_string(), json!(doc_number.clone()));

                    if was_draft {
                        o.insert("updated_at".to_string(), json!(chrono::Utc::now().timestamp_millis()));
                        o.insert(crate::utils::canonical::LEDGER_KEY.to_string(), json!("count"));
                    }
                    if o.get("mode").is_none() {
                        o.insert("mode".to_string(), json!("shipping"));
                    }
                    if o.get("type").is_none() {
                        o.insert("type".to_string(), json!(foreign_type));
                    }
                    if o.get("doc_type").is_none() {
                        o.insert("doc_type".to_string(), json!(foreign_type));
                    }
                }

                let merged_text = parsing::json_to_natural_language(&foreign_data);
                let merged_vector = if is_placeholder {
                    None
                } else {
                    Some(model.get_embedding(merged_text.clone()).await.unwrap_or(vec![0.0; logis_schema::embed_space::EMBED_DIM]))
                };
                foreign_data.as_object_mut().unwrap().insert("text".to_string(), json!(merged_text.clone()));
                foreign_data.as_object_mut().unwrap().insert("masked_text".to_string(), json!(merged_text));

                let foreign_bcc = entity_bcc(foreign_type, &cc_val);
                save_item(&store, "items", &foreign_id, foreign_type, foreign_data, merged_vector,
                    &from_addr, &team_id, &cc_val, &foreign_bcc, &ref_val, None).await;
                relay_linked += 1;
                if was_draft {
                    relay_promoted_types.push(foreign_type);
                }
                emit_term(&format!(
                    "  ✅ [TRADING RELAY] {} '{}' 에 {}='{}' / {}={} 역주입 완료.",
                    foreign_type, foreign_id, foreign_field, doc_number, mine_col, index_val
                ));
            },
            None => {
                let draft_id = entity_id(&team_id, foreign_index);
                let mut draft_data = json!({});
                if let Some(obj) = draft_data.as_object_mut() {
                    obj.insert("id".to_string(), json!(draft_id.clone()));
                    obj.insert("type".to_string(), json!(foreign_type));
                    obj.insert("index".to_string(), json!(foreign_index));
                    obj.insert("doc_number".to_string(), json!(""));
                    obj.insert("no".to_string(), json!(""));
                    obj.insert(foreign_field.to_string(), json!(doc_number.clone()));
                    obj.insert(mine_col.clone(), json!(index_val));
                    
                    obj.insert(foreign_col.clone(), json!(foreign_index));
                    obj.insert("updated_at".to_string(), json!(0));
                    obj.insert("mode".to_string(), json!("shipping"));
                    obj.insert(crate::utils::canonical::LEDGER_KEY.to_string(), json!("placeholder"));
                    obj.insert(crate::utils::canonical::RELAY_ORIGIN_KEY.to_string(), json!([doc_type.clone()]));
                    
                    obj.insert("text".to_string(), json!(format!("{} draft (ref: {} = {})", foreign_type, foreign_field, doc_number)));
                }
                let foreign_bcc = entity_bcc(foreign_type, &cc_val);
                save_item(&store, "items", &draft_id, foreign_type, draft_data, None,
                    &from_addr, &team_id, &cc_val, &foreign_bcc, &ref_val, None).await;
                relay_drafted += 1;
                relay_draft_types.push(foreign_type);
                emit_term(&format!(
                    "  📝 [TRADING RELAY DRAFT v3] {} draft '{}' 생성 ({}='{}', index={}).",
                    foreign_type, draft_id, foreign_field, doc_number, foreign_index
                ));
            }
        }
    }

    if !relay_skipped.is_empty() {
        emit_term(&format!(
            "  ⚪ [RELAY NO EVIDENCE] 참조 값이 없어 건너뛴 관계 {}개: {:?}",
            relay_skipped.len(),
            relay_skipped.iter().take(12).collect::<Vec<_>>()
        ));
    }
    emit_term(&format!(
        "  🔗 [RELAY SUMMARY] doc_type='{}' | 기존 문서 연결 {}건 | draft 생성 {}건",
        doc_type, relay_linked, relay_drafted
    ));

    
    Box::pin(save_item(&store, "items", &hashed_item_id, &doc_type, extracted_data.clone(), Some(item_vector.clone()),
        &from_addr, &team_id, &cc_val, &bcc, &ref_val, Some(&item_digest))).await;
    if let Ok(reconciled) = Box::pin(reconcile_trade_relays_and_lots(
        &store,
        &team_id,
        &cc_val,
        &[hashed_item_id.clone()],
    ))
    .await
    {
        if let Some(updated_self) = reconciled
            .into_iter()
            .find(|v| v.get("id").and_then(|x| x.as_str()) == Some(hashed_item_id.as_str()))
        {
            if let Some(udata) = updated_self.get("data") {
                extracted_data = udata.clone();
            }
            if let Some(uref) = updated_self.get("ref").and_then(|v| v.as_str()) {
                if !uref.is_empty() {
                    ref_val = uref.to_string();
                }
            }
        }
    }

    {
        let translit_demand = crate::model::lang_llm::translit_demand(&extracted_data, &doc_lang);
        let (_translit_engine, translit_status) = crate::model::lang_llm::await_engine(
            &doc_lang,
            app_handle,
            &task.id,
            cancellation_token,
            translit_demand,
        )
        .await;
        emit_term(&format!("  {}", translit_status));
        if cancellation_token.load(Ordering::Relaxed) { return Err(anyhow::anyhow!("Task cancelled")); }
        let chunk_count = index_item_chunks(
            &store,
            &model,
            &hashed_item_id,
            &doc_type,
            &doc_lang,
            &extracted_data,
            true,
            &cc_val,
            &bcc,
            &ref_val,
            "shipping",
            &url,
            cancellation_token,
            app_handle,
            &task.id,
            false,
        ).await.unwrap_or(0);

        emit_term(&format!(
            "  🧩 [TRADING CHUNK INDEX] item_id='{}' | 청크 {}건 인덱싱 완료 (doc_type='{}')",
            hashed_item_id, chunk_count, doc_type
        ));
    }

    let mut stats_diff: std::collections::HashMap<String, (i64, i64, i64)> = std::collections::HashMap::new();

    {
        let own_delta = crate::utils::canonical::ledger_delta(prev_prior, true);
        if own_delta != (0, 0, 0) {
            let e = stats_diff.entry(doc_type.clone()).or_insert((0, 0, 0));
            e.0 += own_delta.0;
            e.1 += own_delta.1;
            e.2 += own_delta.2;
        }
        emit_term(&format!(
            "  📊 [STATS] doc_type='{}' 저장 전 상태 {:?} → 원장 변화 {:?}",
            doc_type, prev_prior, own_delta
        ));
    }

    for t in relay_draft_types.iter() {
        let d = crate::utils::canonical::LEDGER_PLACEHOLDER_DELTA;
        let e = stats_diff.entry(t.to_string()).or_insert((0, 0, 0));
        e.0 += d.0;
        e.1 += d.1;
        e.2 += d.2;
    }
    for t in relay_promoted_types.iter() {
        let d = crate::utils::canonical::ledger_delta(crate::utils::canonical::LedgerPrior::Draft, true);
        let e = stats_diff.entry(t.to_string()).or_insert((0, 0, 0));
        e.0 += d.0;
        e.1 += d.1;
        e.2 += d.2;
    }
    if !relay_draft_types.is_empty() || !relay_promoted_types.is_empty() {
        emit_term(&format!(
            "  📊 [RELAY STATS] draft 신규 {}건 {:?} | draft → 완성 {}건 {:?}",
            relay_draft_types.len(), relay_draft_types,
            relay_promoted_types.len(), relay_promoted_types
        ));
    }
    
    let now_ms_metrics = chrono::Utc::now().timestamp_millis();
    let metrics_input: Vec<Value> = vec![extracted_data.clone()].into_iter().map(|it| {
        let mut v = it;
        if let Some(o) = v.as_object_mut() {
            if o.get("type").is_none() { o.insert("type".to_string(), json!(doc_type.clone())); }
            if o.get("mode").is_none() { o.insert("mode".to_string(), json!("shipping")); }
            if o.get("updated_at").is_none() { o.insert("updated_at".to_string(), json!(now_ms_metrics)); }
            if o.get("created_at").is_none() { o.insert("created_at".to_string(), json!(now_ms_metrics)); }

            let rel_keys: Vec<String> = logis_schema::json_order::sorted_keys(o)
                .filter(|k| k.starts_with("rel_"))
                .cloned()
                .collect();
            for k in rel_keys { o.remove(&k); }
        }
        v
    }).collect();

    let _ = crate::utils::metrics::update_team_base_metrics(&store, &team_id, &cc_val, &metrics_input, stats_diff.clone()).await;
    emit_term(&format!(
        "  📊 [TEAM METRICS] doc_type='{}' 통계 반영 완료 | 집계 축: amount, amount_subtotal, amount_tax, freight_amount, insurance_amount, local_charges, package_count, weight_gross, weight_net, volume, created_at",
        doc_type
    ));

    let _ = store.update_message_status(&task.id, crate::logic::parse_status("complete"), Some("Trading Extraction Complete")).await;

    emit_term(&format!(
        "[TRADING DOC] ✅ doc_type='{}' 저장 완료 (페이지 {}장 병합)",
        doc_type, merged_page_count
    ));
    }
    

    let payload_done = json!({
        "task_id": task.id,
        "category": "Done",
        "summary": format!("Trading extraction complete. {} page(s) processed.", total_pages),
        "spinner": "✅",
        "data": null
    });
    let _ = app_handle.emit("extraction-progress", &payload_done);
    log_task_progress(app_handle, &task.id, &payload_done);
    // 🌟 [SDS] 태스크 경계에서 관측을 디스크에 확정하고 스코프를 내립니다.
    //    dirty 가 false 면 파일을 쓰지 않으므로 불필요한 I/O 가 없습니다.
    //    이 호출이 있어야 score_dynamics.json 이 처음 생성됩니다.
    emit_term(&format!("[TRADING] {}", crate::utils::score_dynamics::report()));
    crate::utils::score_dynamics::flush();
    crate::utils::score_dynamics::leave_scope();
    println!("[TRADING] Task {} completed. {} page(s) processed.", task.id, total_pages);
    Ok(())
}

/// Shared 58-doc bidirectional relay reconciliation and consolidation-firewalled Union-by-Hub-Rank
/// retroactive LOT coalescing (`lot_ref` / envelope `ref`) across all shipping items in scope.
pub async fn reconcile_trade_relays_and_lots(
    store: &VectorStore,
    team_id: &str,
    cc_val: &str,
    incoming_ids: &[String],
) -> anyhow::Result<Vec<Value>> {
    use std::collections::{BTreeSet, HashMap, HashSet};

    let scope = match (team_id.trim().is_empty(), cc_val.trim().is_empty()) {
        (true, true) => "mode = 'shipping'".to_string(),
        (false, true) => format!("`to` = '{}' AND mode = 'shipping'", team_id.trim().replace('\'', "''")),
        (true, false) => format!("cc = '{}' AND mode = 'shipping'", cc_val.trim().replace('\'', "''")),
        (false, false) => format!(
            "`to` = '{}' AND cc = '{}' AND mode = 'shipping'",
            team_id.trim().replace('\'', "''"),
            cc_val.trim().replace('\'', "''")
        ),
    };
    let docs = Box::pin(store.fetch_all_scoped_items(Some(scope))).await?;
    if docs.is_empty() {
        return Ok(Vec::new());
    }

    struct NodeState {
        doc: crate::store::TradeDocument,
        code: String,
        data: Value,
        index_val: u32,
        doc_num_norm: String,
        container_norms: Vec<String>,
        is_placeholder: bool,
        is_consol: bool,
        new_ref: String,
        dirty: bool,
    }

    let mut nodes: Vec<NodeState> = Vec::with_capacity(docs.len());
    for doc in docs {
        let data = serde_json::from_str::<Value>(&doc.json_data)
            .map(logis_schema::json_order::sorted)
            .unwrap_or_else(|_| json!({}));
        let raw_type = data
            .get("doc_type")
            .or_else(|| data.get("type"))
            .and_then(|v| v.as_str())
            .filter(|s| !s.trim().is_empty())
            .unwrap_or(&doc.r#type)
            .to_string();
        let code = crate::logic::doc_type_to_code(&raw_type);
        let is_placeholder = crate::utils::canonical::ledger_prior(Some(&data))
            == crate::utils::canonical::LedgerPrior::Placeholder;
        let is_consol = logis_schema::trade_scope::is_consolidation_doc_type(&code);
        let doc_number = parsing::find_all_relay_values(&data, "doc_number")
            .into_iter()
            .next()
            .or_else(|| parsing::find_all_relay_values(&data, "document_number").into_iter().next())
            .or_else(|| parsing::find_all_relay_values(&data, "no").into_iter().next())
            .unwrap_or_default();
        let doc_num_norm = if doc_number.is_empty() || doc_number.starts_with("AUTO-") {
            String::new()
        } else {
            crate::utils::hash::normalize_identifier(&doc_number)
        };
        let eff_team = if team_id.trim().is_empty() {
            doc.to.as_str()
        } else {
            team_id.trim()
        };
        let index_val = data
            .get("index")
            .and_then(|v| v.as_u64())
            .filter(|&n| n > 0 && n <= u64::from(u32::MAX))
            .map(|n| n as u32)
            .unwrap_or_else(|| {
                if doc_number.is_empty() {
                    0
                } else {
                    entity_index(&code, eff_team, &doc_number)
                }
            });
        let container_norms: Vec<String> = parsing::find_all_relay_values(&data, "container_number")
            .into_iter()
            .map(|s| crate::utils::hash::normalize_identifier(&s))
            .filter(|s| !s.is_empty())
            .collect();
        let new_ref = doc.r#ref.clone();
        nodes.push(NodeState {
            doc,
            code,
            data,
            index_val,
            doc_num_norm,
            container_norms,
            is_placeholder,
            is_consol,
            new_ref,
            dirty: false,
        });
    }

    let incoming_set: HashSet<&str> = incoming_ids.iter().map(|s| s.as_str()).collect();

    // ── Phase A: Consolidation-Firewalled Union-by-Hub-Rank Retroactive LOT Coalescing ──
    let mut parent: Vec<usize> = (0..nodes.len()).collect();
    fn uf_find(parent: &mut [usize], mut x: usize) -> usize {
        while parent[x] != x {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        x
    }
    fn uf_union(parent: &mut [usize], a: usize, b: usize) {
        let ra = uf_find(parent, a);
        let rb = uf_find(parent, b);
        if ra != rb {
            parent[rb] = ra;
        }
    }

    let mut anchors_per_node: Vec<Vec<(u8, String)>> = vec![Vec::new(); nodes.len()];
    let mut anchor_first_owner: HashMap<String, usize> = HashMap::new();
    for (i, n) in nodes.iter().enumerate() {
        if n.is_placeholder || n.is_consol || n.code.is_empty() {
            continue;
        }
        let anchors = logis_schema::trade_scope::lot_anchor_keys_with_rank(&n.code, &n.data);
        for (_, key) in &anchors {
            if let Some(&first_idx) = anchor_first_owner.get(key) {
                uf_union(&mut parent, first_idx, i);
            } else {
                anchor_first_owner.insert(key.clone(), i);
            }
        }
        anchors_per_node[i] = anchors;
    }

    let mut components: HashMap<usize, Vec<usize>> = HashMap::new();
    for i in 0..nodes.len() {
        if nodes[i].is_placeholder || nodes[i].is_consol || anchors_per_node[i].is_empty() {
            continue;
        }
        let root = uf_find(&mut parent, i);
        components.entry(root).or_default().push(i);
    }

    for members in components.into_values() {
        let touches_incoming = incoming_set.is_empty()
            || members.iter().any(|&i| incoming_set.contains(nodes[i].doc.id.as_str()));
        if !touches_incoming && members.len() < 2 {
            continue;
        }
        let mut best_anchor: Option<(u8, String)> = None;
        for &i in &members {
            for (rank, key) in &anchors_per_node[i] {
                let replace = match &best_anchor {
                    None => true,
                    Some((br, bk)) => (*rank, key.as_str()) < (*br, bk.as_str()),
                };
                if replace {
                    best_anchor = Some((*rank, key.clone()));
                }
            }
        }
        let Some((_, best_lot_key)) = best_anchor else {
            continue;
        };
        for &i in &members {
            let eff_team = if team_id.trim().is_empty() {
                nodes[i].doc.to.clone()
            } else {
                team_id.trim().to_string()
            };
            let eff_cc = if cc_val.trim().is_empty() {
                nodes[i].doc.cc.clone()
            } else {
                cc_val.trim().to_string()
            };
            let cur_lot = nodes[i]
                .data
                .get("lot_ref")
                .and_then(|v| v.as_str())
                .unwrap_or("");
            let cur_lot_matches = cur_lot == best_lot_key;
            if !cur_lot_matches {
                if let Some(obj) = nodes[i].data.as_object_mut() {
                    obj.insert("lot_ref".to_string(), json!(best_lot_key));
                    nodes[i].dirty = true;
                }
            }
            if !eff_cc.is_empty() && !eff_team.is_empty() {
                let target_ref = crate::parsing::trading_ref(&eff_team, &eff_cc, &best_lot_key);
                if nodes[i].new_ref != target_ref {
                    nodes[i].new_ref = target_ref;
                    nodes[i].dirty = true;
                }
            }
        }
    }

    // ── Phase B: Bidirectional 58-Doc Relay Backpatching (`rel_*`) ──
    let node_keys: Vec<Vec<parsing::TradeRelayKey>> = nodes
        .iter()
        .map(|n| {
            if n.is_placeholder || n.code.is_empty() {
                Vec::new()
            } else {
                parsing::extract_trade_relay_keys_for(&n.data, "en", &n.code)
            }
        })
        .collect();

    let active_indices: Vec<usize> = (0..nodes.len())
        .filter(|&i| {
            !nodes[i].is_placeholder
                && !nodes[i].code.is_empty()
                && (incoming_set.is_empty() || incoming_set.contains(nodes[i].doc.id.as_str()))
        })
        .collect();

    for &a in &active_indices {
        let plan = parsing::plan_trade_relays(&nodes[a].code, &nodes[a].data, "en");
        if plan.is_empty() {
            continue;
        }
        let lot_a = nodes[a]
            .data
            .get("lot_ref")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        let a_ref_axis = crate::logic::trade_reference_field_of(&nodes[a].code);
        for (target_code, relay_key) in &plan {
            for b in 0..nodes.len() {
                if b == a || nodes[b].is_placeholder || nodes[b].code != *target_code {
                    continue;
                }
                if a_ref_axis.is_some()
                    && crate::logic::trade_reference_field_of(&nodes[b].code) == a_ref_axis
                {
                    continue;
                }
                let matched = if relay_key.search_field == "doc_number" {
                    !nodes[b].doc_num_norm.is_empty()
                        && nodes[b].doc_num_norm == relay_key.normalized
                } else if relay_key.search_field == "container_number" {
                    if !nodes[b].container_norms.iter().any(|c| c == &relay_key.normalized) {
                        false
                    } else if !nodes[a].is_consol && !nodes[b].is_consol {
                        let lot_b = nodes[b]
                            .data
                            .get("lot_ref")
                            .and_then(|v| v.as_str())
                            .unwrap_or("");
                        lot_a.is_empty() || lot_b.is_empty() || lot_a == lot_b
                    } else {
                        true
                    }
                } else {
                    node_keys[b].iter().any(|k| {
                        k.source_field == relay_key.search_field
                            && k.normalized == relay_key.normalized
                    })
                };
                if !matched {
                    continue;
                }
                let a_idx = nodes[a].index_val;
                let b_idx = nodes[b].index_val;
                let col_b = crate::logic::trading_index_column(&nodes[b].code);
                let col_a = crate::logic::trading_index_column(&nodes[a].code);
                if b_idx > 0 {
                    let cur_a = nodes[a].data.get(&col_b).and_then(|v| v.as_u64()).unwrap_or(0);
                    if cur_a == 0 {
                        if let Some(obj) = nodes[a].data.as_object_mut() {
                            obj.insert(col_b, json!(b_idx));
                            nodes[a].dirty = true;
                        }
                    }
                    if nodes[b].data.get("index").and_then(|v| v.as_u64()).unwrap_or(0) == 0 {
                        if let Some(obj) = nodes[b].data.as_object_mut() {
                            obj.insert("index".to_string(), json!(b_idx));
                            nodes[b].dirty = true;
                        }
                    }
                }
                if a_idx > 0 {
                    let cur_b = nodes[b].data.get(&col_a).and_then(|v| v.as_u64()).unwrap_or(0);
                    if cur_b == 0 {
                        if let Some(obj) = nodes[b].data.as_object_mut() {
                            obj.insert(col_a, json!(a_idx));
                            nodes[b].dirty = true;
                        }
                    }
                    if nodes[a].data.get("index").and_then(|v| v.as_u64()).unwrap_or(0) == 0 {
                        if let Some(obj) = nodes[a].data.as_object_mut() {
                            obj.insert("index".to_string(), json!(a_idx));
                            nodes[a].dirty = true;
                        }
                    }
                }
            }
        }
    }

    // ── Phase C: Persist dirty items & run supersede chains ──
    let mut dirty_ids: BTreeSet<String> = BTreeSet::new();
    let mut superseded_ids: BTreeSet<String> = BTreeSet::new();
    for n in &mut nodes {
        if !n.dirty {
            continue;
        }
        if let Some(obj) = n.data.as_object_mut() {
            if obj.get("mode").is_none() {
                obj.insert("mode".to_string(), json!("shipping"));
            }
        }
        let from_opt = (!n.doc.from.is_empty()).then_some(n.doc.from.as_str());
        let to_opt = (!n.doc.to.is_empty()).then_some(n.doc.to.as_str());
        let cc_opt = (!n.doc.cc.is_empty()).then_some(n.doc.cc.as_str());
        let bcc_opt = (!n.doc.bcc.is_empty()).then_some(n.doc.bcc.as_str());
        let ref_opt = (!n.new_ref.is_empty()).then_some(n.new_ref.as_str());
        let _ = Box::pin(store.upsert_item(
            "items",
            &n.doc.id,
            &n.doc.r#type,
            n.data.clone(),
            None,
            None,
            from_opt,
            to_opt,
            cc_opt,
            bcc_opt,
            ref_opt,
            None,
        ))
        .await;
        dirty_ids.insert(n.doc.id.clone());
    }

    for &a in &active_indices {
        let eff_team = if team_id.trim().is_empty() {
            nodes[a].doc.to.as_str()
        } else {
            team_id.trim()
        };
        let eff_cc = if cc_val.trim().is_empty() {
            nodes[a].doc.cc.as_str()
        } else {
            cc_val.trim()
        };
        if let Ok(sup_list) = Box::pin(store.apply_and_persist_supersede_chain(
            eff_team,
            eff_cc,
            &nodes[a].code,
            &nodes[a].doc.id,
            &nodes[a].data,
        ))
        .await
        {
            for sid in sup_list {
                superseded_ids.insert(sid);
            }
        }
    }

    let mut out: Vec<Value> = Vec::new();
    let mut emitted: HashSet<String> = HashSet::new();
    let sup_only: Vec<String> = superseded_ids.into_iter().collect();
    if !sup_only.is_empty() {
        if let Ok(fresh) = Box::pin(store.fetch_items_by_ids(&sup_only)).await {
            for doc in fresh {
                let data = serde_json::from_str::<Value>(&doc.json_data)
                    .map(logis_schema::json_order::sorted)
                    .unwrap_or_else(|_| json!({}));
                let digest_s = data.get("digest").and_then(|v| v.as_str()).unwrap_or("").to_string();
                let status_n = data.get("status").and_then(|v| v.as_i64()).unwrap_or(9);
                emitted.insert(doc.id.clone());
                out.push(json!({
                    "id": doc.id,
                    "table": "items",
                    "type": doc.r#type,
                    "flag": doc.flag,
                    "from": doc.from,
                    "to": doc.to,
                    "cc": doc.cc,
                    "bcc": doc.bcc,
                    "ref": doc.r#ref,
                    "mode": if doc.mode.is_empty() { "shipping".to_string() } else { doc.mode },
                    "digest": digest_s,
                    "status": status_n,
                    "created_at": doc.created_at_ts,
                    "updated_at": doc.updated_at_ts,
                    "text": doc.text,
                    "masked_text": doc.masked_text,
                    "data": data,
                }));
            }
        }
    }

    for n in &nodes {
        if !dirty_ids.contains(&n.doc.id) || emitted.contains(&n.doc.id) {
            continue;
        }
        let digest_s = n.data.get("digest").and_then(|v| v.as_str()).unwrap_or("").to_string();
        let status_n = n.data.get("status").and_then(|v| v.as_i64()).unwrap_or(9);
        out.push(json!({
            "id": n.doc.id,
            "table": "items",
            "type": n.doc.r#type,
            "flag": n.doc.flag,
            "from": n.doc.from,
            "to": n.doc.to,
            "cc": n.doc.cc,
            "bcc": n.doc.bcc,
            "ref": n.new_ref,
            "mode": if n.doc.mode.is_empty() { "shipping".to_string() } else { n.doc.mode.clone() },
            "digest": digest_s,
            "status": status_n,
            "created_at": n.doc.created_at_ts,
            "updated_at": n.doc.updated_at_ts,
            "text": n.doc.text,
            "masked_text": n.doc.masked_text,
            "data": n.data,
        }));
    }

    Ok(out)
}

const ARRAY_HOIST_KEYS: &[(&[&str], &[&str])] = &[
    (&["containers"],          &["container_number", "seal_number", "type_size"]),
    (&["items", "line_items"], &["hs_code", "item_code"]),
    (&["charges"],             &["charge_code"]),
];
fn hoist_array_identifiers(data: &mut serde_json::Value) -> usize {
    let obj = match data.as_object_mut() { Some(o) => o, None => return 0 };
    let mut hoisted = 0usize;
    for (cats, keys) in ARRAY_HOIST_KEYS {
        
        let mut rows: Vec<serde_json::Value> = Vec::new();
        for cat in *cats {
            if let Some(arr) = obj.get(*cat).and_then(|v| v.as_array()) {
                rows.extend(arr.iter().cloned());
            }
        }
        if rows.is_empty() { continue; }
        for key in *keys {
            let mut vals: Vec<String> = Vec::new();
            for row in &rows {
                let v = match row.get(*key) { Some(x) => x, None => continue };
                let s = match v {
                    serde_json::Value::String(s) => s.trim().to_string(),
                    serde_json::Value::Number(n) => n.to_string(),
                    _ => continue,
                };
                if s.is_empty() { continue; }
                if vals.iter().any(|e| e == &s) { continue; }
                vals.push(s);
            }
            if vals.is_empty() { continue; }
            
            if vals.len() == 1 {
                obj.insert(key.to_string(), serde_json::json!(vals[0]));
            } else {
                obj.insert(key.to_string(), serde_json::json!(vals));
            }
            hoisted += 1;
        }
    }
    hoisted
}
#[cfg(test)]
mod continuation_tests {
    //! 🌟 [CONTINUATION PARITY] 연속 페이지 배정 · 앞 페이지 행 채우기 검증.
    use super::*;

    /// The page the app makes of a paper with these lines
    fn paper(lines: &str) -> String {
        drawn(&lines.lines().map(|line| format!("<p>{line}</p>")).collect::<String>())
    }

    /// The page the app makes of a paper that is drawn like this, with tables
    fn drawn(body: &str) -> String {
        static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let file = std::env::temp_dir().join(format!("lc_paper_{}_{}.html", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed)));
        std::fs::write(&file, format!("<html><body>{body}</body></html>")).unwrap();
        let pages = crate::parsers::document_pages_html(file.to_str().unwrap());
        std::fs::remove_file(&file).unwrap();
        pages.unwrap().remove(0)
    }

    /// 첫 품목의 제목이 쪽의 마지막 줄에 있고 그 값은 다음 쪽에서 시작했습니다. 다음 쪽의 일곱 줄이 위 구역("Shipping details")의 것이
    /// 되어 품목이 사라졌고, 첫 쪽에는 칸이 모두 빈 품목이 남았습니다
    #[test]
    fn a_heading_on_the_last_line_of_a_page_goes_on_to_the_next() {
        let shipping = "Shipping details:\nVessel: NORTHBRIDGE TRADER\nPort of loading: Felixstowe\nPort of discharge: Hamburg";
        for (end, heading) in [("Goods:\n[ Item 1 ]", "[ Item 1 ]"), ("[ 明細 1 ]\nページ 1", "[ 明細 1 ]"), ("[ Item 1 ]\nPage 1 of 2", "[ Item 1 ]"), ("发票明细:\n[ 明细 1 ]", "[ 明细 1 ]"), ("[第2页]", "Shipping details"), ("[ Rev. 3 ]", "Shipping details"), ("Goods:", "Goods"), ("[ Item 1 ]\nAuthorised signature:", "[ Item 1 ]"), ("[ Item 2 ]\nQuantity: 5\nAuthorised signature:", "[ Item 2 ]"), ("", "Shipping details"), ("Bramblewood Outfitters", "Shipping details")] {
            let lines: Vec<String> = parsing::convert_to_clean_pug(&paper(&format!("{shipping}\n{end}")), PugMode::ListMode, None).lines().map(str::to_string).collect();
            assert_eq!(heading_at_the_end(&lines, &page_pairs(&lines).0), heading, "{end}");
        }
        let object = |value: Value| value.as_object().unwrap().clone();
        let mut paper = serde_json::Map::new();
        merge_trading_page_map(&mut paper, &object(json!({ "line_items": [{ "description": null, "quantity": null }] })));
        merge_trading_page_map(&mut paper, &object(json!({ CARRY_ROWS_KEY: { "line_items": { "item_code": "KR20287", "quantity": "480" } }, "line_items": [{ "item_code": "KR20492", "quantity": "240" }] })));
        let codes: Vec<&str> = paper["line_items"].as_array().unwrap().iter().map(|row| row["item_code"].as_str().unwrap_or("-")).collect();
        assert_eq!(codes, ["KR20287", "KR20492"]);
    }

    /// 도착항이 둘째 쪽에 있는 보험증권에서, 첫 쪽을 본 모델이 도착항에 출발항을 넣었고 둘째 쪽의 인쇄된 값은 버려졌습니다
    #[test]
    fn what_is_printed_on_a_later_page_beats_a_guess_and_fragments_of_one_row_meet() {
        let object = |value: Value| value.as_object().unwrap().clone();
        let mut paper = serde_json::Map::new();
        merge_trading_page_map(&mut paper, &object(json!({ SURE_KEY: ["pol"], "logistics": { "pol": "Felixstowe", "pod": "Felixstowe" }, "line_items": [{ "description": "Pet carrier (CL20738)", "hs_code": "4201.00" }] })));
        merge_trading_page_map(&mut paper, &object(json!({ GOES_ON_KEY: true, SURE_KEY: ["pod", "pol"], "logistics": { "pol": "Osaka", "pod": "Hamburg" }, "line_items": [{ "hs_code": "4201.00", "quantity": "240" }, { "description": "Blanket", "hs_code": "4201.00", "quantity": "480" }] })));
        assert_eq!((paper["logistics"]["pod"].as_str(), paper["logistics"]["pol"].as_str()), (Some("Hamburg"), Some("Felixstowe")), "a printed value stays, a guess goes");
        assert!(!paper.contains_key(GOES_ON_KEY));
        let mut other = object(json!({ SURE_KEY: [], "financials": { "amount": "100" } }));
        merge_trading_page_map(&mut other, &object(json!({ SURE_KEY: ["amount"], "financials": { "amount": "900" } })));
        assert_eq!(other["financials"]["amount"].as_str(), Some("100"), "the second invoice of a file does not correct the first");
        assert_eq!(paper["line_items"], json!([{ "description": "Pet carrier (CL20738)", "hs_code": "4201.00", "quantity": "240" }, { "description": "Blanket", "hs_code": "4201.00", "quantity": "480" }]));
    }

    /// 뜻으로만 견주면 "荷送人" 은 주요 당사자이면서 이름 축은 음수라 판정을 미뤘고, 보내는 쪽 자리에 운송인이 들어갔습니다
    #[test]
    fn a_heading_that_names_a_party_is_that_party() {
        let set = |names: &[&str]| names.iter().map(|name| name.to_string()).collect::<std::collections::HashSet<_>>();
        let (parties, roles) = ([set(&["荷送人", "輸出者", "shipper", "exporter", "buyer"]), set(&["荷受人", "consignee", "buyer"])], set(&["運送人", "carrier", "insurer"]));
        let named = |heading: &str| party_named(heading, &parties, &roles);
        assert_eq!((named("荷送人"), named("荷送人・輸出者"), named("Shipper / Exporter"), named("Consignee")), (Some(0), Some(0), Some(0), Some(1)));
        assert_eq!((named("運送人"), named("Shipper / Carrier"), named("Buyer"), named("Documents"), named("")), (None, None, None, None, None));

        let evidence = PartySectionEvidence {
            main_roles: vec![("sender", "sender_name", Some("sender_address")), ("recipient", "recipient_name", None)],
            sections: ["荷送人", "運送人", "備考"].map(String::from).to_vec(),
            verdicts: vec![PartyRole::Main(0), PartyRole::Other, PartyRole::Undecided],
            kinds: vec![],
            named: vec![],
            calls: vec![],
            of_a_company: vec![],
        };
        let under = |section: &str, called: &str| evidence.field_under(section, |field| field == called);
        assert_eq!((under("荷送人", "party_name"), under("荷送人", "party_address"), under("荷送人", "currency")), (Some("sender_name"), Some("sender_address"), None));
        assert_eq!((under("運送人", "party_name"), under("備考", "party_name"), under("宛先", "party_name")), (None, None, None));
        for (section, field, may) in [("荷送人", "sender_name", true), ("荷送人", "recipient_address", false), ("荷送人", "party_name", false), ("荷送人", "party_contact", true), ("運送人", "sender_name", false), ("運送人", "party_name", true), ("備考", "sender_name", true), ("", "sender_name", true)] {
            assert_eq!(evidence.may_hold(section, field), may, "{section} {field}");
        }
        assert!(is_a_date_for_a_number("reference_invoice", "11 Jun 2026") && !["CI-GB-2606-899", "PO-2026-08", "SC-2026/12", "RE 2026/11"].iter().any(|number| is_a_date_for_a_number("reference_invoice", number)) && is_a_date_for_a_number("reference_invoice", "2026年6月9日") && !is_a_date_for_a_number("issue_date", "11 Jun 2026"));
    }

    #[test]
    fn a_label_that_is_a_field_s_own_name_is_that_field_s() {
        let names = [vec!["積出港".to_string(), "船積港".to_string(), "Port of Loading".to_string()], vec!["陸揚港".to_string(), "Port of Discharge".to_string(), "空港".to_string()], vec!["空港".to_string()]];
        let any = |_: usize| true;
        let names = names.map(|names| name_keys(&names));
        assert_eq!((field_of_own_name("船積港", &names, any), field_of_own_name("陸揚港", &names, any)), (Some(0), Some(1)));
        assert_eq!(field_of_own_name("PORT OF DISCHARGE", &names, any), Some(1));
        assert_eq!((field_of_own_name("空港", &names, any), field_of_own_name("船名", &names, any)), (None, None), "a name of two fields, and a name of none");
        assert_eq!(field_of_own_name("空港", &names, |f| f != 1), Some(2), "only one of the two could take the value");
    }

    /// 상품 번호의 머리가 서류의 약자와 같으면(SR20041) 송장의 둘째 쪽이 다른 서류가 되고, 그 쪽의 품목이 송장에서 사라졌습니다
    #[test]
    fn a_number_of_goods_is_no_number_of_a_paper_and_a_number_is_printed() {
        let fields = ["doc_number", "reference_po", "item_code", "vessel"].map(String::from);
        let names = [vec!["Rechnungsnummer", "Nummer"], vec!["Bestellnummer"], vec!["Artikelnummer", "품목 코드", "Nummer"], vec!["Schiff", "선명"]].map(|names| name_keys(&names.into_iter().map(String::from).collect::<Vec<_>>()));
        let goods = |label: &str| numbers_something_else(label, &fields, &names);
        for (one, other) in [("Artikel-Nr.", "Artikelnummer"), ("Modelnr.", "modelnummer"), ("n.º de modelo", "Número de modelo"), ("Nº do artigo", "número do artigo"), ("N° de pièce", "numéro de pièce"), ("č. dílu", "Číslo dílu"), ("Part No.", "part number")] {
            assert_eq!(name_key(one), name_key(other));
        }
        assert!(name_key("Artikelnummer") != name_key("Artikel") && name_key("Nummer") == "#" && name_key("Kr.") == "kr");
        assert!(carries_doc_code("SR20041") && goods("Artikelnummer") && goods("품목 코드"));
        assert!(!goods("Rechnungsnummer") && !goods("Bestellnummer") && !goods("Nummer") && !goods("Policen-Nr."), "names of a paper's number, a name of both, and an unknown one");
        let policy = [["رقم المستند"], ["رقم الوثيقة"]].map(|names| name_keys(&names.map(String::from)));
        assert!(!numbers_something_else("رقم الوثيقة", &["doc_number", "policy_number"].map(String::from), &policy), "the number of a policy is the paper's own");
        assert!(self_id_value_possible("رقم الوثيقة", "IP-SA-213792") && self_id_value_possible("No.", "INV 2026 001") && !self_id_value_possible("العنوان", "طريق الكورنيش 18، الدمام 32241، المملكة العربية السعودية"));
        assert_eq!((first_name("선명 / 항차"), first_name("船名・航海番号"), first_name("Artikelnummer")), ("선명", "船名", "Artikelnummer"));

        for (end, goes_on) in [("[ Position 1 ]", true), ("[ Position 1 ]\nArtikelnummer: SR20041", false), ("Rechnungsbetrag: 1.702,80", false), ("Unterschrift:", false), ("Item 2", true), ("Rev. 3", false), ("BL-55432219", false), ("Rechnung 2026:", false), ("(Seite 2)", false), ("[Page 1]", false), ("[ Seite 2 ]", false), ("[Copy 1]", false), ("[ Line item 2 ]", true), ("[Pág. 1]", false), ("[ 明细 1 ]", true)] {
            assert_eq!(ends_before_a_row(&paper(&format!("Rechnungsnummer: CI-DE-2608-685\nWarenpositionen:\n{end}"))), goes_on, "{end}");
        }

        let page = "p: Rechnungsnummer\np: CI-DE-2608-685";
        for (number, stays) in [("CI-DE-2608-685", true), ("CI DE 2608 685", true), ("POLICY NO. / INSURANCE POLICY NO.", false)] {
            let mut read = json!({ "header": { "doc_number": number } }).as_object().unwrap().clone();
            drop_an_invented_number(&mut read, page, &|_: &str| {});
            assert_eq!(read["header"].get("doc_number").is_some(), stays, "{number}");
        }
    }

    /// 운송인과 발급 기관은 이름 칸에 인쇄되어 있는데도, 작은 모델이 답할 때만 남았습니다. 같은 서류가 한 번은 운송사를 지키고 한 번은 잃었습니다
    #[test]
    fn a_company_printed_as_a_name_is_kept_whatever_the_model_says() {
        let html = paper("Ablader:\nName: Talwerk GmbH\nVerfrachter:\nName: Nordsee Linien GmbH\nAussteller:\nName: Kammer Neckarland\nAnschrift: Hafenstraße 9, 20457 Hamburg\nSchiff:\nName: NORDLICHT");
        let lines: Vec<String> = parsing::convert_to_clean_pug(&html, PugMode::ListMode, None).lines().map(str::to_string).collect();
        let (pairs, _) = page_pairs(&lines);
        assert_eq!(pairs.iter().map(|p| p.section.as_str()).collect::<Vec<_>>(), ["Ablader", "Verfrachter", "Aussteller", "Aussteller", "Schiff"], "{pairs:?}");
        let evidence = PartySectionEvidence {
            main_roles: vec![], sections: ["Ablader", "Verfrachter", "Aussteller", "Schiff"].map(String::from).to_vec(),
            verdicts: vec![PartyRole::Main(0), PartyRole::Undecided, PartyRole::Undecided, PartyRole::Undecided],
            kinds: pairs.iter().map(|p| Some(if p.label == "Name" { "party_name" } else { "party_address" })).collect(),
            named: pairs.iter().map(|p| p.label == "Name").collect(), calls: vec![None; pairs.len()], of_a_company: vec![true, true, true, false],
        };
        let mut read = json!({ "parties": { "sender_name": "Talwerk GmbH" }, "other_parties": [{ "party_name": "Kammer Neckarland (issuing body by context)", "party_role": "Issuer" }] }).as_object().unwrap().clone();
        for _ in 0..2 {
            keep_printed_parties(&pairs, &evidence, &|_: &str| true, &mut read, &|_: &str| {});
            assert_eq!(read["other_parties"], json!([
                { "party_name": "Kammer Neckarland", "party_role": "Issuer", "party_address": "Hafenstraße 9, 20457 Hamburg" }, { "party_name": "Nordsee Linien GmbH", "party_role": "Verfrachter" }]));
        }
    }

    /// 이름이 같은 칸을 밀어 주는 규칙이 본체가 맞히던 줄을 틀리게 했습니다: 영어 송장의 부가세("VAT", 네덜란드어로는 통)가 포장의 단위가 되고, "B/L" 의
    /// 번호가 서류의 종류가, 품목표 아래의 합계가 첫 품목의 값이, "Carrier: Maersk Line" 의 회사가 역할이 되었습니다
    #[test]
    fn the_name_of_a_value_or_of_another_language_lifts_no_field() {
        for (lang, form, open) in [("en", "CI", vec!["VAT", "B/L", "L/C", "Letter of credit", "Commercial invoice", "Carrier", "Issuing bank", "Name", "Address", "Total price", "Reference"]), ("ko", "PL", vec!["선하증권", "운송인", "상호", "주소", "성명"])] {
            let bank = trade_label_bank_texts(lang, form, &crate::parsing::get_detail_schema_fields(form, "", lang));
            let field = |label: &str, in_a_row: bool| own_field(label, "1,250.00", &bank.names, &bank.own_names, in_a_row, |_| true).map(|f| bank.names[f].as_str());
            for label in open {
                assert_eq!(field(label, false), None, "{label}");
            }
            assert_eq!((field("Gross weight", false), field("Unit price", true), field("Port of discharge", false)), (Some("weight_gross"), Some("unit_price"), Some("pod")));
        }
        let roles = |lang: &str| crate::utils::ai_utils::label_phrase_bank(lang, "CO", "party_role").0;
        assert!(roles("en").iter().any(|role| role == "issuing authority") && roles("ko").iter().any(|role| role == "발급 기관"), "who issues a certificate of origin is a role");
        let texts = trade_label_bank_texts("en", "CI", &crate::parsing::get_detail_schema_fields("CI", "", "en"));
        assert_eq!(own_field("Total price", "12,500.00", &texts.names, &texts.own_names, true, |_| true).map(|f| texts.names[f].as_str()), Some("total_price"));
        assert_eq!((first_name("B/L"), first_name("L/C No."), first_name("Vessel/Voyage")), ("B/L", "L/C No.", "Vessel"));
        for (value, number) in [("PO-4500012345 vom 12.06.2026", Some("PO-4500012345")), ("CI-GB-2606-899", Some("CI-GB-2606-899")), ("CI 5061", Some("CI 5061")), ("PO Box 17000, Dubai", None), ("PO 4500012345 / HAMBURG", None), ("PO-1, PO-2", None)] {
            assert_eq!(one_number(value), number, "{value}");
        }
    }

    /// "Dirección" 과 "Telefon" 을 뜻으로만 견주면 보류되어, 구역에 인쇄된 주소와 전화가 모델에 맡겨졌습니다. 모델은 파는 회사의 주소로 항구를 적고, 세금
    /// 번호는 한 번은 적고 한 번은 빠뜨렸습니다
    #[test]
    fn the_block_of_a_party_gives_its_address_its_phone_and_its_tax_number() {
        let html = paper("Shipper:\nName: Oak Ltd.\nAddress: 1 Dock Rd, Felixstowe\nPhone: +44 1394 555014\nVAT No.: GB 123 4567 89\nConsignee:\nName: Elm GmbH\nTax ID: 609-81-24518\nNotify party:\nName: Elm GmbH\nAddress: 5 Elm Street, Hamburg\nCarrier:\nName: Ash Lines\nShipping details:\nPort of loading: Busan, Korea");
        let lines: Vec<String> = parsing::convert_to_clean_pug(&html, PugMode::ListMode, None).lines().map(str::to_string).collect();
        let (pairs, _) = page_pairs(&lines);
        let kind = |label: &str| match label { "Name" => Some("party_name"), "Address" => Some("party_address"), "Phone" => Some("party_contact"), "VAT No." | "Tax ID" => Some("tax_number"), _ => None };
        let evidence = PartySectionEvidence {
            main_roles: vec![("sender", "sender_name", Some("sender_address")), ("recipient", "recipient_name", Some("recipient_address")), ("notify", "notify_party_name", None)],
            sections: ["Shipper", "Consignee", "Notify party", "Carrier", "Shipping details"].map(String::from).to_vec(), verdicts: vec![PartyRole::Main(0), PartyRole::Main(1), PartyRole::Main(2), PartyRole::Other, PartyRole::Undecided],
            kinds: pairs.iter().map(|p| kind(&p.label)).collect(), named: pairs.iter().map(|p| p.label == "Name").collect(), calls: vec![None; pairs.len()], of_a_company: vec![true, true, true, true, false],
        };
        let fields = ["sender_name", "sender_address", "recipient_name", "recipient_address", "sender_tax_number", "recipient_tax_number", "party_name", "party_role", "party_address", "party_contact"].map(String::from);
        let mut read = json!({ "parties": { "sender_name": "Oak Ltd.", "recipient_name": "Elm GmbH" }, "other_parties": [{ "party_name": "Oak Ltd.", "party_address": "Busan, Korea" }, { "party_name": "Ash Lines", "party_role": "Carrier", "party_address": "Busan, Korea" }, { "party_name": "Elm GmbH", "party_role": "Consignee" }] }).as_object().unwrap().clone();
        reconcile_party_sections(&[], &pairs, Some(&evidence), &fields, &std::collections::HashMap::new(), &mut read, &|_: &str| {});
        assert_eq!((read["parties"]["sender_tax_number"].as_str(), read["parties"]["recipient_tax_number"].as_str()), (Some("GB 123 4567 89"), Some("609-81-24518")));
        assert_eq!(read["other_parties"], json!([
            { "party_name": "Oak Ltd.", "party_role": "Shipper", "party_address": "1 Dock Rd, Felixstowe", "party_contact": "+44 1394 555014" }, { "party_name": "Ash Lines", "party_role": "Carrier" }, { "party_name": "Elm GmbH", "party_role": "Consignee" },
            { "party_name": "Elm GmbH", "party_role": "Notify party", "party_address": "5 Elm Street, Hamburg" }]), "the notified party has no other place for its address");
        let taxes = name_keys(&TAX_NUMBER.map(String::from));
        assert!(["Partita IVA", "USt-IdNr.", "사업자등록번호", "VAT number"].iter().all(|label| is_own_name(label, &taxes)) && !["VAT", "VAT amount", "Phone"].iter().any(|label| is_own_name(label, &taxes)));
    }

    /// 원산지 기준을 묻자 모델이 증명서의 번호를 적고, 출발일을 묻자 발행일을 적었습니다. 한 번 인쇄된 값은 라벨이 준 칸의 것입니다
    #[test]
    fn a_value_that_a_label_gave_to_another_field_is_not_copied() {
        let bank = trade_label_bank_texts("en", "CO", &crate::parsing::get_detail_schema_fields("CO", "", "en"));
        let named = |field: &str, label: &str| goes_by_name(field) && bank.names.iter().position(|name| name == field).is_some_and(|f| is_own_name(label, &bank.own_names[f]) || is_own_name(first_name(label), &bank.own_names[f]));
        let mut order = json!({ "logistics": { "place_delivery": "30 June 2026" }, "conditions": { "expected_delivery_date": "30 June 2026" }, "origin": { "origin_criterion": "Wholly obtained" } }).as_object().unwrap().clone();
        let lines: Vec<String> = parsing::convert_to_clean_pug(&paper("Deliver by: 30 June 2026\nOrigin criterion: Wholly obtained"), PugMode::ListMode, None).lines().map(str::to_string).collect();
        let nearest = [("place_delivery", "30 June 2026"), ("country_of_manufacture", "Wholly obtained")].map(|(field, value)| (field.to_string(), value.to_string())).into_iter().collect();
        drop_a_copy(&mut order, &nearest, &page_pairs(&lines).0, &lines.join("\n"), &named, &|_: &str| {});
        assert!(order["conditions"].get("expected_delivery_date").is_some() && order["origin"].get("origin_criterion").is_some(), "a field that only lies nearest is not named by the label: {order:?}");
        let left = |shipped: &str| {
            let html = paper(&format!("Certificate No.: CO-2026-DE-9666\n{shipped}: 05.09.2026\nValid until: 05.10.2026\nPort of loading: Busan"));
            let lines: Vec<String> = parsing::convert_to_clean_pug(&html, PugMode::ListMode, None).lines().map(str::to_string).collect();
            let mut read = json!({ "header": { "doc_number": "CO-2026-DE-9666", "issue_date": "05.09.2026", "expiry_date": "2026-10-05" }, "logistics": { "departure_date": "2026-09-05", "pol": "Busan", "place_receipt": "Busan" },
                "origin": { "origin_criterion": "CO-2026-DE-9666" }, "cargo": { "marks_numbers": "CO-2026-DE-9666", "description": "Ceramic mugs" }, "financials": { "due_date": "05.09.2026" } }).as_object().unwrap().clone();
            let by_label = [("doc_number", "CO-2026-DE-9666"), ("issue_date", "05.09.2026"), ("pol", "Busan")].map(|(field, value)| (field.to_string(), value.to_string())).into_iter().collect();
            drop_a_copy(&mut read, &by_label, &page_pairs(&lines).0, &lines.join("\n"), &named, &|_: &str| {});
            let mut fields: Vec<String> = read.values().flat_map(|part| part.as_object().unwrap().keys().cloned()).collect();
            fields.sort();
            fields
        };
        assert_eq!(left("Date of issue"), ["description", "doc_number", "expiry_date", "issue_date", "place_receipt", "pol"]);
        assert_eq!(left("Issued / shipped on"), ["departure_date", "description", "doc_number", "due_date", "expiry_date", "issue_date", "place_receipt", "pol"], "one line for two dates");
        let mut trip = json!({ "logistics": { "vessel": "CI5061", "flight_number": "CI5061", "pol": "CI5061", "pod": "Hamburg" } }).as_object().unwrap().clone();
        let lines: Vec<String> = parsing::convert_to_clean_pug(&paper("Vessel/Flight: CI5061\nPort of discharge: Hamburg"), PugMode::ListMode, None).lines().map(str::to_string).collect();
        drop_a_copy(&mut trip, &[("vessel".to_string(), "CI5061".to_string())].into_iter().collect(), &page_pairs(&lines).0, &lines.join("\n"), &named, &|_: &str| {});
        assert_eq!(trip["logistics"], json!({ "vessel": "CI5061", "flight_number": "CI5061", "pod": "Hamburg" }), "a flight is no port");
        let lines: Vec<String> = parsing::convert_to_clean_pug(&paper("Port of loading: Felixstowe"), PugMode::ListMode, None).lines().map(str::to_string).collect();
        let mut trip = json!({ "logistics": { "pol": "Felixstowe", "pod": "Felixstowe", "place_receipt": "Felixstowe" } }).as_object().unwrap().clone();
        drop_a_copy(&mut trip, &[("pol".to_string(), "Felixstowe".to_string())].into_iter().collect(), &page_pairs(&lines).0, &lines.join("\n"), &named, &|_: &str| {});
        assert_eq!(trip["logistics"], json!({ "pol": "Felixstowe", "place_receipt": "Felixstowe" }));
        let by_label = |fields: &[(&str, &str)]| fields.iter().map(|(field, value)| (field.to_string(), value.to_string())).collect::<std::collections::HashMap<_, _>>();
        let mut parties = json!({ "other_parties": [{ "party_name": "Stella del Tirreno V.330E", "party_address": "Genova, Italia" }, { "party_name": "Camera di Commercio", "party_address": "Milano, Italia" }, { "signatory_name": "John Smith" }] }).as_object().unwrap().clone();
        drop_a_ship_among_the_parties(&mut parties, &by_label(&[("vessel", "STELLA DEL TIRRENO V.330E"), ("pol", "Genova, Italia")]), &|_: &str| {});
        assert_eq!(parties["other_parties"], json!([{ "party_name": "Camera di Commercio", "party_address": "Milano, Italia" }, { "signatory_name": "John Smith" }]));
        for (export, sender, labels, stays) in [
            ("Corea del Sud", "Via Torino 48, 20123 Milano, Italia", vec![], false), ("Italia", "Via Torino 48, 20123 Milano, Italia", vec![], true), ("Corea del Sud", "Busan, Corea del Sud", vec![], true),
            ("Corea del Sud", "Milano, Italia", vec![("country_of_export", "Corea del Sud")], true), ("Francia", "Milano, Italia", vec![], true),
        ] {
            let mut invoice = json!({ "parties": { "sender_address": sender, "recipient_address": "112 Teheran-ro, Seul, Corea del Sud" }, "logistics": { "country_of_export": export, "pod": "Busan, Corea del Sud" } }).as_object().unwrap().clone();
            drop_a_country_of_the_other_side(&mut invoice, &by_label(&labels), &|_: &str| {});
            assert_eq!(invoice["logistics"].get("country_of_export").is_some(), stays, "{export} from {sender}");
        }
    }

    /// 앞쪽의 표에서 모델이 바르게 읽은 송장의 날짜를, 뒤쪽 서명 옆의 날짜가 덮어썼습니다. 그 쪽에 인쇄된 값은 넘겨짚은 값이 아닙니다
    #[test]
    fn what_is_printed_on_its_own_page_is_not_replaced_by_a_later_one() {
        let object = |value: Value| value.as_object().unwrap().clone();
        let html = "<table><tr><th>Invoice No.</th><th>Invoice date</th><th>Packages</th></tr><tr><td>2026-0815</td><td>10.06.2026</td><td>30</td></tr></table><p>Port of loading: Osaka</p><p>Consignee: 5 Dock Rd, Seoul</p>";
        let lines: Vec<String> = parsing::convert_to_clean_pug(html, PugMode::ListMode, None).lines().map(str::to_string).collect();
        let paper = object(json!({ "header": { "issue_date": "2026-06-10", "expiry_date": "2026-07-01" }, "logistics": { "pol": "Osaka", "pod": "Seoul" }, "cargo": { "package_count": 30, "volume": null }, "line_items": [] }));
        let sure = read_from_the_page(&paper, &[("pol".to_string(), "Osaka".to_string())].into_iter().collect(), &lines);
        assert_eq!(sure.iter().map(String::as_str).collect::<Vec<_>>(), ["issue_date", "package_count", "pol"], "a city out of an address is a guess for a port");
    }

    /// 보지 않은 서류 55장에서 저장된 값 가운데 서류에 없던 것들입니다: 금액이 없는 서류의 통화 28건, 질문의 예시를 되풀이한 포장 단위, 점의 자리가 옮겨진 금액
    #[test]
    fn what_a_paper_does_not_print_is_not_saved() {
        let quiet = &|_: &str| {};
        for (unit, page, stays) in [("CTN", "td: 26 palés", false), ("CTN", "td: 40 CTNS", true), ("Paletten", "td: 12 Paletten", true), ("박스", "td: 1,200박스", true), ("wooden cases", "td: 12 wooden cases", true)] {
            let mut read = json!({ "cargo": { "package_unit": unit, "package_count": 26 } }).as_object().unwrap().clone();
            drop_an_invented_unit(&mut read, page, quiet);
            assert_eq!((read["cargo"].get("package_unit").is_some(), read["cargo"]["package_count"].as_i64()), (stays, Some(26)), "{unit} {page}");
        }
        for (said, page, lang, read) in [
            (json!(106.17869), "td: 106.178,69 EUR", "es", json!(106178.69)), (json!("72.97488"), "td: 72.974,88", "nl", json!(72974.88)), (json!(16435.25), "td: 16.435,25", "de", json!(16435.25)),
            (json!(1702.8), "td: 1.702,80", "de", json!(1702.8)), (json!(12345), "td: 123.45", "en", json!(12345)), (json!("CI-GB-2606-899"), "td: 26.06,899", "en", json!("CI-GB-2606-899")),
            (json!(12.3456), "td: 12,3456 / 1.234,56", "de", json!(12.3456)), (json!(7500.0), "td: 750.00 | td: 7,500.00", "en", json!(7500.0)), (json!(75000.0), "td: 750.00 | td: 75000", "en", json!(75000.0)),
            (json!("200.000"), "td: 200.000 | td: 200", "nl", json!(200000.0)),
        ] {
            let mut value = json!({ "insurance": { "insured_amount": said } });
            take_the_printed_point(&mut value, page, lang);
            assert_eq!(value["insurance"]["insured_amount"], read, "{page}");
        }
        let mut code = json!({ "hs_code": "8413.601" });
        take_the_printed_point(&mut code, "td: 8413.601", "de");
        assert_eq!(code["hs_code"], json!("8413.601"), "a tariff number is no amount");
        for (paper, currency) in [
            (json!({ "cargo": { "weight_gross": 612.5 } }), None), (json!({ "currency": "", "financials": { "amount": 0 } }), None), (json!({ "currency": "USD", "cargo": {} }), Some("USD")),
            (json!({ "line_items": [{ "unit_price": 2.5 }] }), Some("EUR")), (json!({ "financials": { "amount": "1.702,80" } }), Some("EUR")),
        ] {
            let mut read = paper.clone();
            normalize_trading_data(&mut read, "de");
            assert_eq!(read.get("currency").and_then(|v| v.as_str()), currency, "{paper}");
        }
    }

    /// 글자까지 같은 이름을 믿으면서 함께 들어온 잘못들입니다: 주소와 화물 표시가 발주 번호가 되고, 송장을 가리키는 "Reference" 가 상품 번호가 되고,
    /// 돈의 "Brutto" 가 무게가 됩니다
    #[test]
    fn a_word_that_says_too_little_is_no_field_s_name() {
        for (value, one) in [("CI-GB-2606-899", true), ("PO 4500012345", true), ("INV 2026 001", true), ("PO Box 17000, Jebel Ali, Dubai", false), ("PO Box 17000", false), ("PO 4500012345 / HAMBURG", false), ("PO", false), ("", false)] {
            assert_eq!(is_one_number(value), one, "{value}");
        }
        let fields = ["item_code", "weight_gross", "weight_net", "item_gross_weight", "item_net_weight"].map(String::from);
        let names = [vec!["Referenz", "Artikel-Nr."], vec!["brutto", "Bruttogewicht"], vec!["netto", "Nettogewicht"], vec!["brutto", "Bruttogewicht"], vec!["netto", "Nettogewicht"]]
            .map(|names| name_keys(&names.into_iter().map(String::from).collect::<Vec<_>>()));
        let field = |label: &str, in_a_row: bool| own_field(label, "3.730,0", &fields, &names, in_a_row, |_| true).map(|f| fields[f].as_str());
        for (label, of_the_paper, of_a_row) in [
            ("Referenz", None, Some("item_code")), ("Artikelnummer", Some("item_code"), Some("item_code")), ("Brutto", None, None), ("Gesamt netto", None, None), ("Brutto (EUR)", None, None),
            ("Brutto (kg)", Some("weight_gross"), Some("item_gross_weight")), ("Nettogewicht", Some("weight_net"), Some("item_net_weight")),
        ] {
            assert_eq!((field(label, false), field(label, true)), (of_the_paper, of_a_row), "{label}");
        }
        assert!(numbers_something_else("Artikel-Nr.", &fields, &names) && !numbers_something_else("Referenz", &fields, &names));
        let of_the_value = |value: &str| own_field("Netto", value, &fields, &names, false, |_| true).map(|f| fields[f].as_str());
        assert_eq!((of_the_value("900 kg"), of_the_value("1.500,00 EUR"), of_the_value("900")), (Some("weight_net"), None, None));
    }

    /// 한 줄에 적힌 "Consignee: Elm GmbH" 는 앞의 "Shipper:" 구역에 든 것으로 보여 받는 쪽이 비었습니다. 한 회사가 두 제목 아래 있으면 한쪽이 사라졌습니다
    #[test]
    fn a_party_on_one_line_and_a_company_under_two_headings() {
        let set = |names: &[&str]| names.iter().map(|name| name.to_string()).collect::<std::collections::HashSet<_>>();
        let lexicon = ([set(&["shipper", "exporter"]), set(&["consignee", "importer"])], set(&["insurer", "insured", "carrier"]));
        let read_of = |lines: &str, sections: &[&str], verdicts: Vec<PartyRole>, read: Value| {
            let pug = parsing::convert_to_clean_pug(&parsing::pre_clean_html(&paper(lines)), PugMode::ListMode, None);
            let (pairs, _) = page_pairs(&pug.lines().map(str::to_string).collect::<Vec<_>>());
            let evidence = PartySectionEvidence {
                main_roles: vec![("sender", "sender_name", Some("sender_address")), ("recipient", "recipient_name", Some("recipient_address"))],
                sections: sections.iter().map(|section| section.to_string()).collect(),
                verdicts,
                kinds: pairs.iter().map(|p| match p.label.as_str() { "Name" => Some("party_name"), "Address" => Some("party_address"), _ => None }).collect(),
                named: pairs.iter().map(|p| p.label == "Name").collect(),
                calls: pairs.iter().map(|p| party_named(&p.label, &lexicon.0, &lexicon.1)).collect(),
                of_a_company: vec![],
            };
            let fields = ["sender_name", "sender_address", "recipient_name", "recipient_address", "party_role", "party_name", "party_address"].map(String::from);
            let mut read = read.as_object().unwrap().clone();
            reconcile_party_sections(&[], &pairs, Some(&evidence), &fields, &std::collections::HashMap::new(), &mut read, &|_: &str| {});
            read
        };
        let roles = |read: &serde_json::Map<String, Value>| read["other_parties"].as_array().unwrap().iter().map(|row| format!("{}: {}", row["party_role"].as_str().unwrap(), row["party_name"].as_str().unwrap())).collect::<Vec<_>>();
        let read = read_of("Shipper:\nName: Oak Ltd.\nAddress: 1 Dock Rd\nConsignee: Elm GmbH\nManufacturer: Oak Ltd.", &["Shipper"], vec![PartyRole::Main(0)], json!({ "parties": { "recipient_name": "Elm GmbH" },
            "other_parties": [{ "party_role": "Manufacturer", "party_name": "Oak Ltd." }, { "party_role": "Warehouse Operator", "party_name": "Oak Ltd." }] }));
        assert_eq!((read["parties"]["sender_name"].as_str(), read["parties"]["recipient_name"].as_str()), (Some("Oak Ltd."), Some("Elm GmbH")));
        assert_eq!(roles(&read), ["Manufacturer: Oak Ltd."], "a role is printed as a heading or as a label");
        let read = read_of("Insurer:\nName: Harrow plc\nPolicyholder:\nName: Oak Ltd.\nInsured:\nName: Oak Ltd.", &["Insurer", "Policyholder", "Insured"], vec![PartyRole::Other; 3], json!({ "parties": {}, "other_parties": [{ "party_role": "Insured", "party_name": "Oak Ltd." }] }));
        let mut found = roles(&read);
        found.sort();
        assert_eq!(found, ["Insured: Oak Ltd.", "Insurer: Harrow plc", "Policyholder: Oak Ltd."]);
    }

    /// 검산이 독일어 숫자 "3.730,0" 을 3.73 으로 읽고, 품목의 합보다 작다며 맞는 총중량을 지웠습니다
    #[test]
    fn a_right_total_stays_whatever_the_country_writes_its_numbers_like() {
        for (lang, currency, net, gross, first, second) in [
            ("de", "EUR", "3.420,0", "3.730,0", "2.880,0", "540,0"),
            ("cs", "EUR", "3 420,0", "3 730,0", "2 880,0", "540,0"),
            ("en", "GBP", "3,420.0", "3,730.0", "2,880.0", "540.0"),
        ] {
            let mut read = json!({ "financials": { "currency": currency }, "cargo": { "weight_net": net, "weight_gross": gross, "package_count": "20 PLTS" },
                "line_items": [{ "item_net_weight": first, "quantity": "6", "description": "3.5 inch" }, { "item_net_weight": second, "quantity": "12" }] }).as_object().unwrap().clone();
            numbers_in_one_form(&mut read, lang);
            assert_eq!((read["cargo"]["weight_net"].as_f64(), read["line_items"][0]["item_net_weight"].as_f64()), (Some(3420.0), Some(2880.0)), "{lang}");
            assert_eq!((read["cargo"]["package_count"].as_str(), read["line_items"][0]["description"].as_str()), (Some("20 PLTS"), Some("3.5 inch")));
            crate::model::merge::reconcile_weight_basis(&mut read, &|_: &str| {});
            assert_eq!((read["cargo"]["weight_net"].as_f64(), read["cargo"]["weight_gross"].as_f64()), (Some(3420.0), Some(3730.0)), "{lang}");
        }
        // 통화나 단위가 붙은 합계도 수입니다. 글로 남으면 수가 된 품목들과 자릿수가 달라 맞는 합계가 지워졌습니다
        for (lang, total, first, second, right) in [("fr", "1 702,80 EUR", "1 234,50", "468,30", 1702.8), ("de", "4.900,00 EUR", "1.250,00", "3.650,00", 4900.0), ("en", "GBP 1,702.80", "1,234.50", "468.30", 1702.8)] {
            let mut read = json!({ "financials": { "amount": total, "exchange_rate": "1 EUR = 1.08 USD" }, "cargo": { "weight_net": "860,5 kg" }, "line_items": [{ "total_price": first }, { "total_price": second }] }).as_object().unwrap().clone();
            numbers_in_one_form(&mut read, lang);
            assert_eq!((read["financials"]["amount"].as_f64(), read["financials"]["exchange_rate"].is_string()), (Some(right), true), "{lang}");
            crate::model::merge::reconcile_monetary_axes(&mut read, &|_: &str| {});
            assert_eq!(read["financials"]["amount"].as_f64(), Some(right), "{lang}");
        }
    }

    /// 선하증권의 "Poids brut (kg)" 는 화물의 총중량인데 품목의 총중량과 이름이 같아 보류되었고, 이어지는 쪽에는 물을 모델이 없어 사라졌습니다
    #[test]
    fn a_weight_is_the_papers_or_the_rows_by_where_it_stands() {
        let fields = ["weight_gross", "weight_net", "item_gross_weight", "item_net_weight", "quantity"].map(String::from);
        let names = [vec!["poids brut", "Bruttogewicht", "총중량"], vec!["Nettogewicht", "순중량", "peso netto totale"], vec!["poids brut", "Bruttogewicht"], vec!["Nettogewicht", "순중량"], vec!["수량", "Menge"]]
            .map(|names| name_keys(&names.into_iter().map(String::from).collect::<Vec<_>>()));
        let field = |label: &str, in_a_row: bool| own_field(label, "3.730,0", &fields, &names, in_a_row, |_| true).map(|f| fields[f].as_str());
        for (label, of_the_paper, of_a_row) in [
            ("Poids brut (kg)", Some("weight_gross"), Some("item_gross_weight")),
            ("순중량（kg）", Some("weight_net"), Some("item_net_weight")),
            ("Menge", Some("quantity"), Some("quantity")),
            ("Nettogewicht gesamt (kg)", Some("weight_net"), None),
            ("Peso netto totale (kg)", Some("weight_net"), Some("weight_net")),
            ("총순중량 (kg)", Some("weight_net"), None),
            ("총중량 합계 (kg)", Some("weight_gross"), None),
            ("총수량", None, None),
        ] {
            assert_eq!((field(label, false), field(label, true)), (of_the_paper, of_a_row), "{label}");
        }
    }

    /// 한국어 송장에서 "상호" 의 자리가 근소한 차이로 보류되자, 모델이 받는 회사와 보내는 회사의 이름을 한 이름으로 이어 적었습니다
    #[test]
    fn two_companies_written_as_one_are_taken_from_their_blocks() {
        let page = paper("송하인 / 수출자:\n상호: (주)새벽공방\n주소: 경기도 안산시 단원구 해봉로 77\n수하인:\n상호: Komorebi Co., Ltd.\n주소: 일본 도쿄도 스기나미구 아사가야키타 2-14-7\n운송인:\n상호: 한바다해운(주)");
        let pug = parsing::convert_to_clean_pug(&parsing::pre_clean_html(&page), PugMode::ListMode, None);
        let (pairs, _) = page_pairs(&pug.lines().map(str::to_string).collect::<Vec<_>>());
        let sections: Vec<String> = ["송하인 / 수출자", "수하인", "운송인"].map(String::from).to_vec();
        assert!(sections.iter().all(|section| pairs.iter().any(|p| p.section.trim() == section)), "{:?}", pairs.iter().map(|p| &p.section).collect::<Vec<_>>());
        let evidence = PartySectionEvidence {
            main_roles: vec![("sender", "sender_name", Some("sender_address")), ("recipient", "recipient_name", Some("recipient_address"))],
            sections,
            verdicts: vec![PartyRole::Main(0), PartyRole::Main(1), PartyRole::Other],
            kinds: pairs.iter().map(|p| if p.label == "상호" { Some("party_name") } else { Some("party_address") }).collect(),
            named: pairs.iter().map(|p| p.label == "상호").collect(),
            calls: vec![],
            of_a_company: vec![],
        };
        let fields = ["sender_name", "sender_address", "recipient_name", "recipient_address", "party_role", "party_name", "party_address"].map(String::from);
        let mut read = json!({ "parties": {}, "other_parties": [{ "party_role": "수하인", "party_name": "Komorebi Co., Ltd. (주)새벽공방" }, { "party_role": "출수자", "party_name": "상업송장 (주)새벽공방" },
            { "party_role": "Warehouse Operator", "party_name": "(주)새벽공방" }, { "party_role": "도쿄도 스기나미구" }, { "party_role": "Carrier", "party_name": "한바다해운 (주)" },
            { "party_role": "운송인", "party_name": "한바다해운(주)" }, { "party_role": "송하인", "party_name": "송하인 / 수출자" }] }).as_object().unwrap().clone();
        reconcile_party_sections(&[], &pairs, Some(&evidence), &fields, &std::collections::HashMap::new(), &mut read, &|_: &str| {});
        assert_eq!((read["parties"]["sender_name"].as_str(), read["parties"]["recipient_name"].as_str()), (Some("(주)새벽공방"), Some("Komorebi Co., Ltd.")));
        assert_eq!(read["other_parties"], json!([{ "party_role": "운송인", "party_name": "한바다해운(주)" }]), "인쇄된 역할과 이름이 남고, 모델이 제 말로 한 번 더 적은 줄은 빠집니다");

        // 통지처가 받는 쪽과 같은 회사이면, 모델이 그 역할을 무어라 부르든 서류에 인쇄된 당사자입니다
        let page = paper("Shipper:\nName: Oak Ltd.\nConsignee:\nName: Elm GmbH\nNotify:\nName: Elm GmbH\nSurveyor:\nAddress: 7 Quay St");
        let pug = parsing::convert_to_clean_pug(&parsing::pre_clean_html(&page), PugMode::ListMode, None);
        let (pairs, _) = page_pairs(&pug.lines().map(str::to_string).collect::<Vec<_>>());
        let evidence = PartySectionEvidence {
            main_roles: evidence.main_roles,
            sections: ["Shipper", "Consignee", "Notify", "Surveyor"].map(String::from).to_vec(),
            verdicts: vec![PartyRole::Main(0), PartyRole::Main(1), PartyRole::Other, PartyRole::Other],
            kinds: pairs.iter().map(|p| if p.label == "Name" { Some("party_name") } else { Some("party_address") }).collect(),
            named: pairs.iter().map(|p| p.label == "Name").collect(),
            calls: vec![],
            of_a_company: vec![],
        };
        let mut read = json!({ "parties": {}, "other_parties": [{ "party_role": "Notify Party", "party_name": "Elm GmbH" }, { "party_role": "Inspector", "party_address": "7 Quay St" }, { "party_role": "Warehouse Operator", "party_name": "Oak Ltd." },
            { "party_role": "Authorized signatory", "party_name": "Oak Ltd.", "signatory_name": "John Smith" }] }).as_object().unwrap().clone();
        reconcile_party_sections(&[], &pairs, Some(&evidence), &fields, &std::collections::HashMap::new(), &mut read, &|_: &str| {});
        let kept: Vec<(&str, &str)> = read["other_parties"].as_array().unwrap().iter().map(|row| (row["party_name"].as_str().unwrap_or(""), row["party_address"].as_str().unwrap_or(""))).collect();
        assert_eq!(kept, [("Elm GmbH", ""), ("", "7 Quay St"), ("Oak Ltd.", "")]);
        assert_eq!(read["other_parties"][2]["signatory_name"], "John Smith");
    }

    /// 가장 흔한 송장에서 합계와 통화와 지급 기한을 잃고, 한 줄에 적힌 운송인은 회사 없이 역할만 남았습니다. 그린 서류 83장에는 그런 줄이 하나도 없었습니다
    #[test]
    fn an_ordinary_invoice_says_its_sum_its_currency_and_when_it_is_due() {
        let currencies = |text: &str| currencies_beside_numbers(text).into_iter().collect::<Vec<_>>();
        assert_eq!((currencies("EUR 12,500.00"), currencies("12.500,00 €"), currencies("1,200원"), currencies("1 EUR = 1.08 USD")), (vec!["EUR"], vec!["EUR"], vec!["KRW"], vec!["EUR", "USD"]));
        assert!(is_money_for_another("weight_gross", "12.500,00 EUR") && is_money_for_another("item_code", "250,00 EUR") && !is_money_for_another("amount", "12.500,00 EUR") && !is_money_for_another("weight_gross", "920 kg"));
        assert!(of_money("insured_amount") && of_money("total_price") && !of_money("sender_tax_number") && !of_money("exchange_rate") && !of_money("chargeable_weight") && !of_money("reference_credit_note"));
        assert!(!is_money_for_another("exchange_rate", "KRW 1,350.50") && is_money_for_another("chargeable_weight", "45,00 EUR"));
        assert_eq!((currencies("$1,250.00 CAD"), currencies("AED 45,000.00 (USD 12,253.00)"), currencies("US$ 30.00")), (vec!["CAD"], vec!["AED", "USD"], vec!["USD"]));
        let table = drawn("<table><tr><th>Item</th><th>Quantity</th><th>Unit price</th><th>Amount</th></tr><tr><td>Pump</td><td>2</td><td>2.500,00</td><td>5.000,00</td></tr><tr><td>Seal kit</td><td>10</td><td>750,00</td><td>7.500,00</td></tr><tr><td>Valve</td><td>4</td><td>10,00</td><td>36,00</td></tr></table>");
        let table: Vec<String> = parsing::convert_to_clean_pug(&table, PugMode::ListMode, None).lines().map(str::to_string).collect();
        let mut goods = json!({ "line_items": [{ "quantity": 2, "unit_price": 2500.0 }, { "quantity": 10, "unit_price": "750,00", "total_price": 750.0, "item_code": "750,00 EUR" }, { "quantity": 4, "unit_price": 10.0, "total_price": 36.0 }, { "quantity": 10, "total_price": 7500.0 }, { "quantity": 3, "total_price": 36.0 }] }).as_object().unwrap().clone();
        check_the_lines_of_goods(&mut goods, &table, "de", &|_: &str| {});
        assert_eq!(goods["line_items"], json!([{ "quantity": 2, "unit_price": 2500.0, "total_price": 5000.0 }, { "quantity": 10, "unit_price": "750,00", "total_price": 7500.0 }, { "quantity": 4, "unit_price": 10.0, "total_price": 36.0 },
            { "quantity": 10, "unit_price": 750.0, "total_price": 7500.0 }, { "quantity": 3, "total_price": 36.0 }]), "a line with a discount stays, and 12.00 is printed nowhere");
        assert!(currencies("40 cartons").is_empty() && currencies("Euro Pallets Ltd.").is_empty() && is_money("2.500,00") && is_money("USD 30") && !is_money("40") && !is_money("12.06.2026") && !is_money("920 kg"));
        let page: Vec<String> = ["h1 | INVOICE", "td | 5,000.00", "p | Total: EUR 12,500.00"].map(String::from).to_vec();
        for (read, printed) in [(json!({ "financials": {} }), "EUR"), (json!({ "financials": { "currency": "USD" } }), "EUR"), (json!({ "financials": { "currency": "EUR" } }), "EUR")] {
            let mut paper = read.as_object().unwrap().clone();
            assert!(take_the_printed_currency(&mut paper, &page, &|_: &str| {}));
            assert_eq!(paper["financials"]["currency"], printed);
        }
        let table: Vec<String> = parsing::convert_to_clean_pug(&drawn("<h1>FACTURE</h1><table><tr><th>Chaise</th><th>Montant USD</th></tr><tr><td>10</td><td>7 500,00</td></tr></table><p>Total USD : 12 500,00</p><p>SAS au capital de 40 000 €</p>"), PugMode::ListMode, None).lines().map(str::to_string).collect();
        let mut french = json!({ "financials": {} }).as_object().unwrap().clone();
        assert!(take_the_printed_currency(&mut french, &table, &|_: &str| {}) && french["financials"]["currency"] == "USD", "{french:?}");
        assert_eq!((without_currency("Total USD").as_str(), without_currency("Freight (EUR)").as_str(), without_currency("Total")), ("Total", "Freight", "Total".to_string()));
        assert!(is_a_date_for_a_number("place_delivery", "30 June 2026") && !is_a_date_for_a_number("place_delivery", "Hamburg, 30 June 2026") && !is_a_date_for_a_number("pod", "Busan"));
        for (said, lines, stays) in [("USD", ["th | Montant USD", "td | 12 500,00", "p | SAS au capital de 40 000 €"], "USD"), ("CAD", ["h1 | INVOICE", "p | Total: $1,250.00 CAD", "p | Oak"], "CAD"), ("USD", ["h1 | FACTURE", "p | Total : 12 500,00 €", "p | Oak"], "EUR")] {
            let mut paper = json!({ "financials": { "currency": said } }).as_object().unwrap().clone();
            assert!(take_the_printed_currency(&mut paper, &lines.map(String::from), &|_: &str| {}));
            assert_eq!(paper["financials"]["currency"], stays, "{lines:?}");
        }
        let mut guessed = json!({ "financials": { "currency": "USD" } }).as_object().unwrap().clone();
        assert!(!take_the_printed_currency(&mut guessed, &page[..2], &|_: &str| {}), "the first page prints no currency, and the next one may");
        let fields = trade_label_bank_texts("en", "PL", &crate::parsing::get_detail_schema_fields("PL", "", "en"));
        let no_paper = |label: &str| names_no_paper(label, &fields.names, &fields.own_names);
        assert_eq!(["Vessel/Flight", "Vessel", "Flight No.", "Container No.", "Invoice No.", "Reference", "B/L"].into_iter().filter(|label| no_paper(label)).collect::<Vec<_>>(), ["Vessel/Flight", "Vessel", "Flight No.", "Container No."]);
        assert!(["Oak Ltd.", "Corcho Norte S.L.", "Novák s. r. o.", "株式会社ひなた工房", "(주)새벽공방", "Talwerk GmbH"].iter().all(|text| has_a_legal_form(text)) && !["INVOICE", "Thank you for your order", "Ltd.", "Port of loading", "1 Dock Road"].iter().any(|text| has_a_legal_form(text)));
        let lines: Vec<String> = parsing::convert_to_clean_pug(&drawn("<p>Buyer: Elm GmbH</p><p>For and on behalf of Oak Ltd.</p><p>Name: John Smith</p><p>Title: Export Manager</p>"), PugMode::ListMode, None).lines().map(str::to_string).collect();
        let mut signed = json!({ "parties": { "sender_name": "Oak Ltd.", "recipient_name": "Elm GmbH" }, "other_parties": [{ "party_name": "John Smith" }, { "party_name": "Ash Lines", "party_role": "Carrier" }] }).as_object().unwrap().clone();
        who_signs_is_no_party(&mut signed, &page_pairs(&lines).0, &name_keys(&["name".to_string()]), &|_: &str| {});
        assert_eq!(signed["other_parties"], json!([{ "signatory_name": "John Smith" }, { "party_name": "Ash Lines", "party_role": "Carrier" }]));
        let names = |form: &str, field: &str| { let bank = trade_label_bank_texts("en", form, &crate::parsing::get_detail_schema_fields(form, "", "en")); bank.names.iter().position(|name| name == field).map(|f| bank.own_names[f].clone()).unwrap_or_default() };
        assert!(names("LC", "expiry_date").is_superset(&name_keys(&["expiry date".to_string()])) && names("CI", "expiry_date").is_disjoint(&names("CI", "due_date")));
        assert!(is_a_role("Carrier", "en", "BL") && is_a_role("운송인", "ko", "BL") && !is_a_role("Party role", "en", "BL") && !is_a_role("구분", "ko", "BL") && !is_a_role("Shipper", "en", "BL"));
        assert!(names_a_company("Ash Lines") && !names_a_company("USD 55,000.00") && !names_a_company("12 June 2026"));
    }

    /// 회사 이름만 적힌 머리글 아래의 주소를 모델이 사는 회사의 것으로 적고, 배가 없는 송장에 "Voyage" 라는 배와 송장 번호의 항차를 적었습니다
    #[test]
    fn a_letterhead_has_its_address_and_an_invoice_without_a_ship_has_none() {
        let html = drawn("<h1>COMMERCIAL INVOICE</h1><p>Oak Ltd.</p><p>Address: 1 Dock Rd, Felixstowe IP11 3SY</p><p>Buyer: Elm GmbH</p>");
        let lines: Vec<String> = parsing::convert_to_clean_pug(&html, PugMode::ListMode, None).lines().map(str::to_string).collect();
        let mut paper = json!({ "header": { "doc_number": "OAK-2026-0815" }, "parties": { "sender_name": "Oak Ltd.", "recipient_name": "Elm GmbH", "recipient_address": "1 Dock Rd, Felixstowe IP11 3SY" },
            "logistics": { "vessel": "Voyage", "voyage_number": "OAK-2026-0815", "pol": "Felixstowe" } }).as_object().unwrap().clone();
        give_a_letterhead_its_address(&mut paper, &page_pairs(&lines).0, &name_keys(&["address".to_string()]), &Default::default(), &|_: &str| {});
        let below = parsing::convert_to_clean_pug(&drawn("<h1>COMMERCIAL INVOICE</h1><p>Oak Ltd.</p><p>Invoice No.: 2026-4711</p><p>Bill to: Elm GmbH</p><p>Address: Lindenallee 21, 04109 Leipzig</p>"), PugMode::ListMode, None);
        let mut typed = json!({ "parties": { "sender_name": "Oak Ltd.", "recipient_name": "Elm GmbH", "recipient_address": "Lindenallee 21, 04109 Leipzig" } }).as_object().unwrap().clone();
        let before = typed.clone();
        give_a_letterhead_its_address(&mut typed, &page_pairs(&below.lines().map(str::to_string).collect::<Vec<_>>()).0, &name_keys(&["address".to_string()]), &Default::default(), &|_: &str| {});
        assert_eq!(typed, before, "the address below the buyer is the buyer's");
        drop_an_invented_voyage(&mut paper, &lines.join("\n"), &|_: &str| {});
        assert_eq!(paper["parties"], json!({ "sender_name": "Oak Ltd.", "sender_address": "1 Dock Rd, Felixstowe IP11 3SY", "recipient_name": "Elm GmbH" }));
        assert_eq!(paper["logistics"], json!({ "pol": "Felixstowe" }));
    }

    /// 품목표의 칸을 서류의 줄에서 빼자, 표의 마지막 값("7.500,00")이 그 아래 줄들의 제목이 되었습니다. 숫자가 든 제목은 품목을 세는 제목이라 부가세와
    /// 합계와 지급 기한이 품목의 칸으로만 갔습니다. 제목으로만 종류를 말하는 보통의 송장이 모두 그렇습니다
    #[test]
    fn what_stands_below_the_goods_is_the_paper_s() {
        let html = drawn("<h1>HANDELSRECHNUNG</h1><p>Rechnungsnummer: 2026-077</p><table><tr><th>Beschreibung</th><th>Menge</th><th>Betrag</th></tr><tr><td>Pumpe</td><td>2</td><td>5.000,00</td></tr><tr><td>Dichtung</td><td>10</td><td>7.500,00</td></tr></table><p>Gesamtpreis: 12.500,00 EUR</p><p>Zahlbar bis: 12.07.2026</p>");
        let lines: Vec<String> = parsing::convert_to_clean_pug(&html, PugMode::ListMode, None).lines().map(str::to_string).collect();
        let (pairs, _) = page_pairs(&lines);
        let found: Vec<(&str, &str)> = pairs.iter().map(|p| (p.label.as_str(), p.section.as_str())).collect();
        assert_eq!(found, [("Rechnungsnummer", "HANDELSRECHNUNG"), ("Gesamtpreis", "HANDELSRECHNUNG"), ("Zahlbar bis", "HANDELSRECHNUNG")]);
        assert!(has_a_table_of_goods(&lines) && !has_a_table_of_goods(&lines[..3]));
    }

    /// 가장 흔한 송장의 PDF 는 쌍점을 쓰지 않습니다: 열 이름 아래의 한 줄, "Bill to:" 아래의 회사, "Total USD 12,500.00". 라벨이 하나도 없는 것으로 보여 모델이 모두
    /// 답했고, 파는 쪽과 사는 쪽이 바뀌었습니다
    #[test]
    fn what_a_paper_says_without_a_colon_is_read_as_if_it_had_one() {
        let bank = trade_label_bank_texts("en", "CI", &crate::parsing::get_detail_schema_fields("CI", "", "en"));
        let names = |field: &str| bank.names.iter().position(|name| name == field).map(|f| bank.own_names[f].clone());
        let read = |body: &str| {
            let lines: Vec<String> = parsing::convert_to_clean_pug(&drawn(body), PugMode::ListMode, None).lines().map(str::to_string).collect();
            let (pairs, _) = page_pairs(&lines);
            said_without_a_colon(&lines, &pairs, "CI", &bank.names, &names).into_iter().map(|p| (p.section, p.label, p.value)).collect::<Vec<_>>()
        };
        let pair = |section: &str, label: &str, value: &str| (section.to_string(), label.to_string(), value.to_string());
        let goods = "<table><tr><th>Description</th><th>Quantity</th><th>Unit price</th><th>Amount</th></tr><tr><td>Pump 4100</td><td>2</td><td>2,500.00</td><td>5,000.00</td></tr></table>";
        let head = "<h1>INVOICE</h1><p>Oak Ltd.</p><p>1 Dock Road, Felixstowe IP11 3SY</p><table><tr><th>Invoice No.</th><th>Date</th><th>Purchase Order</th><th>Payment terms</th></tr><tr><td>2026-4711</td><td>12 June 2026</td><td>4500012345</td><td>30 days</td></tr></table>";
        assert_eq!(read(&format!("{head}<p>Bill to:</p><p>Elm GmbH</p><p>Lindenallee 21,</p><p>04109 Leipzig, Germany</p>{goods}<p>Total USD 12,500.00</p><p>Thank you for your order</p>")), [
            pair("", "Invoice No.", "2026-4711"), pair("", "Date", "12 June 2026"), pair("", "Payment terms", "30 days"),
            pair("Buyer", "Name", "Elm GmbH"), pair("Buyer", "Address", "Lindenallee 21, 04109 Leipzig, Germany"), pair("", "Total", "USD 12500.00"),
        ]);
        assert_eq!(read(&format!("{goods}<p>Consignee</p><p>Elm GmbH</p><p>Invoice date: 12 June 2026</p>")), [pair("Consignee", "Name", "Elm GmbH")], "one line of goods is no head of the paper, and a labelled line no address");
        assert!(read("<p>Customer No.: 10234</p><p>Total 12 cartons</p><p>From Oak with love</p><p>Consignee: Elm GmbH</p><p>Buyer:</p><p>Name: Elm GmbH</p>").is_empty());
    }

    /// 열 이름을 필드의 이름과 글자 그대로 견주자 "Factura n.º" 와 "Total (USD)" 가 함께 버려졌습니다. "Bill to" 아래의 "Ship to" 와 고객 번호는 회사가 아닙니다
    #[test]
    fn a_column_is_known_in_any_order_and_a_heading_is_no_company() {
        let read = |lang: &str, body: &str| {
            let bank = trade_label_bank_texts(lang, "CI", &crate::parsing::get_detail_schema_fields("CI", "", lang));
            let names = |field: &str| bank.names.iter().position(|name| name == field).map(|f| bank.own_names[f].clone());
            let lines: Vec<String> = parsing::convert_to_clean_pug(&drawn(body), PugMode::ListMode, None).lines().map(str::to_string).collect();
            said_without_a_colon(&lines, &page_pairs(&lines).0, "CI", &bank.names, &names).into_iter().map(|p| (p.label, p.value)).collect::<Vec<_>>()
        };
        let row = |heads: &[&str], cells: &[&str]| format!("<table><tr>{}</tr><tr>{}</tr></table>", heads.iter().map(|text| format!("<th>{text}</th>")).collect::<String>(), cells.iter().map(|text| format!("<td>{text}</td>")).collect::<String>());
        let labels = |pairs: Vec<(String, String)>| pairs.into_iter().map(|(label, _)| label).collect::<Vec<_>>();
        assert_eq!(labels(read("en", &row(&["Invoice No.", "Date", "Purchase Order", "Total (USD)"], &["2026-4711", "12 June 2026", "4500012345", "12,500.00"]))), ["Invoice No.", "Date", "Total (USD)"]);
        assert_eq!(labels(read("en", &row(&["Invoice No.", "Date", "Amount"], &["2026-4711", "12 June 2026", "12,500.00"]))), ["Invoice No.", "Date", "Amount"]);
        assert!(read("en", &row(&["Service", "Amount"], &["Repair of a pump", "500.00"])).is_empty() && read("en", &row(&["Name", "Title", "Date"], &["John Smith", "Export Manager", "15 June 2026"])).is_empty());
        assert!(read("en", &row(&["Date", "Particulars", "Amount"], &["3 June 2026", "Customs clearance", "500.00"])).is_empty(), "one service");
        assert_eq!(labels(read("en", &row(&["Invoice #", "Date", "Payment due"], &["2026-4716", "12 June 2026", "12 July 2026"]))), ["Invoice #", "Date", "Payment due"], "a name that no dictionary has stays, too");
        assert_eq!(labels(read("de", &row(&["Rechnungs-Nr. / Invoice No.", "Datum / Date", "Bestellung"], &["20264711", "12.06.2026", "4500012345"]))), ["Rechnungs-Nr. / Invoice No.", "Datum / Date"]);
        assert_eq!(labels(read("en", &row(&["Place of issue", "Date of issue", "Signed by"], &["Hamburg", "12 June 2026", "John Smith"]))), ["Place of issue", "Date of issue", "Signed by"]);
        let spanish: std::collections::HashSet<String> = name_keys(&["Número de factura".to_string(), "Fecha de la factura".to_string()]);
        for label in ["Factura n.º", "Nº factura", "N.º de factura", "Fecha factura", "Fecha de factura"] { assert!(is_named_in_any_order(label, &spanish), "{label}") }
        for label in ["Factura", "Fecha", "Pedido n.º", "Fecha de pedido"] { assert!(!is_named_in_any_order(label, &spanish), "{label}") }
        assert!(read("en", "<p>Bill to</p><p>Ship to</p><p>Elm GmbH</p>").iter().all(|(_, value)| value == "Elm GmbH"));
        assert_eq!(read("en", "<p>Customer</p><p>Customer number 10234</p><p>Elm GmbH</p>"), [("Name".to_string(), "Elm GmbH".to_string())]);
        assert!(read("de", "<p>Kunde</p><p>Kundennummer 10234</p>").is_empty() && read("es", "<p>Cliente</p><p>NIF B12345678</p>").is_empty());
        assert_eq!(labels(read("de", &row(&["Rechnung Nr.", "Datum", "Bestellung"], &["20264711", "12.06.2026", "4500012345"]))), ["Rechnung Nr.", "Datum"]);
        assert_eq!(labels(read("zh", &row(&["发票号码", "开票日期", "备注"], &["25442000000012345678", "2026年6月12日", "无"]))), ["发票号码", "开票日期", "备注"]);
        assert_eq!(read("es", "<p>Dirección de facturación</p><p>Calle Mayor 5</p><p>28013 Madrid</p>"), [("Address".to_string(), "Calle Mayor 5, 28013 Madrid".to_string())]);
        for (below, home) in [("<p>5 Rothschild Blvd</p><p>Tel Aviv 6688101, Israel</p>", "5 Rothschild Blvd, Tel Aviv 6688101, Israel"), ("<p>1 Dock Road, IP11</p><p>PO No. 4500012345</p>", "1 Dock Road, IP11"), ("<p>12 rue du Port</p><p>SIRET 123 456 789 00012</p>", "12 rue du Port"), ("<p>1 Dock Road, IP11</p><p>T +44 1394 555014</p>", "1 Dock Road, IP11"),
            ("<p>Via Garibaldi n. 24</p><p>20121 Milano</p>", "Via Garibaldi n. 24, 20121 Milano"), ("<p>1 Dock Road, IP11</p><p>Tel +44 1394 555014</p>", "1 Dock Road, IP11"), ("<p>1 Dock Road, IP11</p><p>PO 4500012345 / HAMBURG</p>", "1 Dock Road, IP11")] {
            assert_eq!(read("en", &format!("<p>Bill to:</p><p>Elm GmbH</p>{below}")).last(), Some(&("Address".to_string(), home.to_string())));
        }
        assert_eq!(read("en", "<p>Bill to:</p><p>Elm FZE</p><p>PO Box 17000, Dubai</p><p>VAT No. 1002003</p>"), [("Name".to_string(), "Elm FZE".to_string()), ("Address".to_string(), "PO Box 17000, Dubai".to_string())]);
    }

    #[test]
    fn a_company_is_no_place_and_a_sentence_no_name() {
        let mut paper = json!({
            "logistics": { "pol": "Elm GmbH", "pod": "Felixstowe IP11 3SY", "place_delivery": "Hamburg" },
            "parties": { "sender_name": "Oak Ltd.", "sender_address": "1 Dock Road, Felixstowe IP11 3SY", "recipient_name": "Elm FZE", "recipient_address": "Elm GmbH, Birch Logistics BV" },
            "other_parties": [{ "party_role": "Carrier", "party_name": "1 Dock Road, Felixstowe IP11 3SY", "party_address": "Elm FZE" }, { "party_name": "Elm GmbH" }, { "party_name": "Birch Logistics BV" }, { "party_name": "Ash Lines Ltd. (no address printed)", "party_role": "Carrier" }, { "signatory_name": "John Smith", "party_address": "Oak Ltd." }],
        }).as_object().unwrap().clone();
        let drawn_as = |body: &str| parsing::convert_to_clean_pug(&drawn(body), PugMode::ListMode, None).lines().map(str::to_string).collect::<Vec<_>>();
        let page = &drawn_as("<p>Oak Ltd.</p><p>1 Dock Road, Felixstowe IP11 3SY</p><p>Elm FZE</p><p>Ash Lines Ltd.</p><p>John Smith</p>")[..];
        let mut by_label = std::collections::HashMap::from([("pod".to_string(), "Felixstowe IP11 3SY".to_string())]);
        let mut kept = paper.clone();
        keep_names_and_places_apart(&mut kept, page, &by_label, &|_: &str| {});
        assert_eq!(kept["logistics"], json!({ "pod": "Felixstowe IP11 3SY", "place_delivery": "Hamburg" }), "what a label gave stays");
        by_label.clear();
        keep_names_and_places_apart(&mut paper, page, &by_label, &|_: &str| {});
        assert_eq!(paper["logistics"], json!({ "place_delivery": "Hamburg" }));
        assert_eq!(paper["parties"], json!({ "sender_name": "Oak Ltd.", "sender_address": "1 Dock Road, Felixstowe IP11 3SY", "recipient_name": "Elm FZE" }));
        assert_eq!(paper["other_parties"], json!([{ "party_name": "Elm GmbH" }, { "party_name": "Birch Logistics BV" }, { "party_name": "Ash Lines Ltd.", "party_role": "Carrier" }, { "signatory_name": "John Smith" }]));
        for text in ["上記の貨物が日本を原産地とすることを証明する。", "위 물품의 원산지가 대한민국임을 증명합니다.", "Certifica-se que as mercadorias acima descritas são originárias de Portugal."] { assert!(says_something_else("signatory_name", text), "{text}") }
        for text in ["John Smith", "佐藤 花子", "María del Carmen López García", "J. Smith, Jr."] { assert!(!says_something_else("signatory_name", text), "{text}") }
        assert!(says_something_else("container_measurement", "bedny") && !says_something_else("container_measurement", "67.7 CBM") && !says_something_else("item_package_type", "bedny"));
        let mut policy = json!({ "header": { "issue_date": "2026-09-29" }, "logistics": { "vessel": "ATLANTICO NORTE V.091E", "departure_date": "ATLANTICO NORTE V.091E", "arrival_date": "2026-10-04", "means_of_conveyance": "CARGO INSURANCE POLICY" }, "financials": { "valid_until": "2026-09-29" } }).as_object().unwrap().clone();
        let titled = drawn_as("<h1>CARGO INSURANCE POLICY</h1><p>Policy No.: 2026-1</p>");
        let mut unsaid = policy.clone();
        keep_names_and_places_apart(&mut unsaid, &titled, &by_label, &|_: &str| {});
        assert_eq!(unsaid["financials"], policy["financials"], "without a label the day of issue may be the copy");
        by_label.insert("issue_date".to_string(), "2026-09-29".to_string());
        keep_names_and_places_apart(&mut policy, &titled, &by_label, &|_: &str| {});
        assert_eq!((&policy["logistics"], &policy["financials"]), (&json!({ "vessel": "ATLANTICO NORTE V.091E", "arrival_date": "2026-10-04" }), &json!({})));
        for kept in [json!({ "place_delivery": "Lindenallee 21, 04109 Leipzig", "pol": "Busan New Port Terminal 3", "pod": "Jeddah SA" }), json!({ "departure_date": "on or about 15 June 2026" }), json!({ "departure_date": "Hamburg, 12.06.2026" }), json!({ "departure_date": "15-Jun-26" }), json!({ "departure_date": "7月31日", "vessel": "HOKUTO MARU V.712W" })] {
            let mut paper = json!({ "logistics": kept, "parties": { "recipient_name": "Elm GmbH", "recipient_address": "Lindenallee 21, 04109 Leipzig" }, "other_parties": [{ "party_name": "Sinotrans (Shandong) Logistics Co., Ltd." }] }).as_object().unwrap().clone();
            let before = paper.clone();
            keep_names_and_places_apart(&mut paper, &drawn_as("<p>Sinotrans (Shandong)</p><p>Logistics Co., Ltd.</p>"), &Default::default(), &|_: &str| {});
            assert_eq!(paper, before);
        }
        for name in ["John Smith, Export Manager, Oak Trading Ltd.", "María del Carmen de la Fuente López"] { assert!(!says_something_else("signatory_name", name), "{name}") }
        let noted = |lines: &str, header: Value| { let mut paper = json!({ "header": header }).as_object().unwrap().clone(); take_the_note_of_delivery(&mut paper, &page_pairs(&drawn_as(lines)).0, &|_: &str| {}); paper["header"]["reference_number"].clone() };
        assert_eq!(noted("<p>Lieferschein: LS-2026-55</p>", json!({})), "LS-2026-55");
        assert_eq!(noted("<p>Lieferschein: LS-2026-55</p>", json!({ "reference_number": "MK-88-A" })), "MK-88-A");
        assert_eq!(noted("<p>Lieferschein-Nr.: LS-2026-55</p>", json!({ "doc_number": "LS-2026-55" })), Value::Null, "the paper's own number");
        assert_eq!(noted("<p>Delivery note: 1 original, 2 copies</p>", json!({})), Value::Null);
        assert!(!says_something_else("declaration", "The goods are of Portuguese origin, as is declared here."));
    }

    /// 파는 쪽은 머리글에 이름과 주소만 적습니다. 모델은 그를 빠뜨리거나 그 주소를 사는 쪽에 적었습니다. 회사를 대신해 서명한 사람도 라벨이 없습니다
    #[test]
    fn the_seller_of_a_letterhead_and_who_signs_for_him() {
        let read = |doc_type: &str, body: &str, paper: Value| {
            let lines: Vec<String> = parsing::convert_to_clean_pug(&drawn(body), PugMode::ListMode, None).lines().map(str::to_string).collect();
            let (pairs, mut paper) = (page_pairs(&lines).0, paper.as_object().unwrap().clone());
            take_the_seller_of_the_letterhead(&mut paper, &lines, &pairs, doc_type, "en", &Default::default(), &|_: &str| {});
            take_who_signs_for_a_company(&mut paper, &lines, &pairs, &|_: &str| {});
            Value::Object(paper)
        };
        let head = "<p>Oak Ltd.</p><p>1 Dock Road, Felixstowe IP11 3SY</p><h1>INVOICE</h1><p>Invoice No.: 2026-4711</p><p>Buyer: Elm GmbH</p>";
        let mixed = || json!({ "parties": { "recipient_name": "Elm GmbH", "recipient_address": "1 Dock Road, Felixstowe IP11 3SY" }, "other_parties": [{ "party_name": "1 Dock Road, Felixstowe IP11 3SY" }] });
        assert_eq!(read("CI", head, mixed())["parties"], json!({ "sender_name": "Oak Ltd.", "sender_address": "1 Dock Road, Felixstowe IP11 3SY", "recipient_name": "Elm GmbH" }));
        assert_eq!(read("PO", head, mixed()), mixed(), "an order is written by the buyer");
        let whole = json!({ "parties": { "sender_name": "Oak Ltd.", "sender_address": "1 Dock Road, Felixstowe IP11 3SY, United Kingdom", "recipient_name": "Elm GmbH", "recipient_address": "Felixstowe" } });
        assert_eq!(read("CI", head, whole.clone()), whole, "a longer address stays, and the town of the other side");
        for body in ["<p>株式会社ひなた工房 御中</p><p>Invoice No.: 2026-4711</p>", "<p>Spett.le Aurora S.r.l.</p><p>Invoice No.: 2026-4711</p>", "<p>Elm GmbH</p><p>Invoice No.: 2026-4711</p>", "<p>Oak Ltd.</p><p>Ash Lines Ltd.</p><p>Invoice No.: 2026-4711</p>", "<p>Carrier</p><p>Ash Lines Ltd.</p><p>Invoice No.: 2026-4711</p>"] {
            let paper = json!({ "parties": { "recipient_name": "Elm GmbH" } });
            assert_eq!(read("CI", body, paper.clone()), paper, "{body}");
        }
        let signed = |below: &str| read("CI", &format!("<p>Invoice No.: 2026-4711</p><p>For and on behalf of Oak Ltd.</p><p>{below}</p>"), json!({}))["other_parties"].clone();
        assert_eq!(signed("John Smith"), json!([{ "signatory_name": "John Smith" }]));
        for below in ["Authorised Signature", "Accepted By", "Oak Ltd.", "Export Manager", "15 June 2026", "Thank you for your order", "Authorized Representative", "AS AGENT", "Bank Details", "Vice President"] { assert_eq!(signed(below), Value::Null, "{below}") }
    }

    #[test]
    fn who_signs_for_a_carrier_is_not_known() {
        assert!(is_signed_for("For and on behalf of Oak Ltd.") && is_signed_for("Im Namen und Auftrag von Elm GmbH"));
        for text in ["Signed for the Carrier", "Signed for and on behalf of", "Im Namen und Auftrag von", "For Oak"] { assert!(!is_signed_for(text), "{text}") }
    }

    /// 무역 서류는 표가 아니라 `라벨: 값` 줄로 적혀 있습니다. 앱이 만드는 두 꼴의 글 모두에서 줄마다 제 라벨을 지키고, 이름과 주소는
    /// 보내는 쪽과 받는 쪽 가운데 제 제목 아래에 있어야 합니다
    #[test]
    fn the_lines_of_a_paper_keep_their_label_and_their_heading() {
        let page = paper("貨物海上保険証券\n書類の種類: 貨物海上保険証券\n書類コード: IP\n当事者:\n荷送人:\n名称: 株式会社ひなた工房\n住所: 大阪府東大阪市高井田元町1-3-9\n荷受人:\n名称: Copperleaf Goods Inc.\n住所: 1220 Larkspur Ave, Boise");
        for mode in [PugMode::ListMode, PugMode::NoAttributesMode] {
            let pug = parsing::convert_to_clean_pug(&parsing::pre_clean_html(&page), mode, None);
            let (pairs, _) = page_pairs(&pug.lines().map(str::to_string).collect::<Vec<_>>());
            let found: Vec<(&str, &str, &str)> = pairs.iter().map(|p| (p.section.as_str(), p.label.as_str(), p.value.as_str())).collect();
            assert_eq!(found.len(), 6, "{found:?}");
            for line in [("荷送人", "名称", "株式会社ひなた工房"), ("荷受人", "名称", "Copperleaf Goods Inc."), ("荷受人", "住所", "1220 Larkspur Ave, Boise")] {
                assert!(found.contains(&line), "{line:?} is not among {found:?}");
            }
            let titles: Vec<(String, String)> = collect_title_candidates(&pug, 0.5).into_iter().map(|c| (c.label, c.value)).collect();
            assert!(titles.contains(&("書類コード".to_string(), "IP".to_string())), "{titles:?}");
        }
        // "Purchase Order" is the name of a column here; as a title it had made a purchase order of the invoice
        let invoice = drawn("<h1>INVOICE</h1><p>Oak Ltd.</p><table><tr><th>Invoice No.</th><th>Date</th><th>Purchase Order</th><th>Terms</th></tr><tr><td>2026-4711</td><td>12 June 2026</td><td>4500012345</td><td>30 days</td></tr></table><p>Bill to:</p>");
        let titles = collect_title_candidates(&parsing::convert_to_clean_pug(&invoice, PugMode::ListMode, None), 1.0);
        let heads: Vec<&str> = titles.iter().filter(|c| c.label.is_empty() && c.alone).map(|c| c.value.as_str()).collect();
        assert!(heads.contains(&"INVOICE") && !heads.contains(&"Purchase Order") && titles.iter().any(|c| c.value == "Invoice No. Date Purchase Order Terms"), "{titles:?}");
        assert_eq!(crate::utils::ai_utils::form_by_title(&heads), None);
        // The label of a value has its value beside it and is no name of a column: as a title, "Invoice date" had made a debit note of a plain invoice
        let plain = parsing::convert_to_clean_pug(&drawn("<h1>INVOICE</h1><p>Invoice No.: 2026-4711</p><p>Invoice date: 12 June 2026</p><table><tr><td>BILL OF LADING</td><td>B/L No. ASHL-889123</td></tr></table>"), PugMode::ListMode, None);
        let titles = collect_title_candidates(&plain, 1.0);
        assert!(!titles.iter().any(|c| c.label.is_empty() && c.value.contains("Invoice")), "{titles:?}");
        assert!(names_of_columns(&plain.lines().collect::<Vec<_>>()).is_empty(), "{plain}");
        assert!(titles.iter().any(|c| c.value == "BILL OF LADING" && c.alone), "a title in a box beside its number: {titles:?}");
    }

    #[test]
    fn carried_rows_fill_the_previous_last_row_without_overwriting() {
        let mut target = serde_json::Map::new();
        target.insert(
            "line_items".to_string(),
            json!([{ "item_code": "SKU-A100", "description": "Industrial Microcontrollers", "unit": "" }]),
        );
        let mut source = serde_json::Map::new();
        source.insert(
            CARRY_ROWS_KEY.to_string(),
            json!({ "line_items": { "item_gross_weight": "1500.0", "description": "다른 값", "unit": "PCS" } }),
        );
        source.insert("line_items".to_string(), json!([{ "item_code": "SKU-B200", "description": "Sensor Modules" }]));
        merge_trading_page_map(&mut target, &source);
        assert!(target.get(CARRY_ROWS_KEY).is_none(), "이어받기 키는 문서에 남지 않습니다");
        let rows = target["line_items"].as_array().unwrap();
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0]["item_gross_weight"], "1500.0", "앞 페이지 마지막 행의 빈 축을 채웁니다");
        assert_eq!(rows[0]["description"], "Industrial Microcontrollers", "있는 값은 덮지 않습니다");
        assert_eq!(rows[0]["unit"], "PCS", "빈 문자열 칸도 채웁니다");
        assert_eq!(rows[1]["item_code"], "SKU-B200");

        // 앞 페이지에 행이 없으면 이어받은 값으로 새 행을 만듭니다.
        let mut empty = serde_json::Map::new();
        let mut src2 = serde_json::Map::new();
        src2.insert(CARRY_ROWS_KEY.to_string(), json!({ "containers": { "seal_number": "SL-1" } }));
        merge_trading_page_map(&mut empty, &src2);
        assert_eq!(empty["containers"][0]["seal_number"], "SL-1");
    }

    /// (필드, 라벨 구, 라벨(e0)과의 코사인) 으로 만든 단일 벡터 뱅크들.
    fn synthetic_banks(spec: &[(&str, &[&str], f32)]) -> TradeLabelBanks {
        let dim = spec.len() + 1;
        let axis = |k: usize, c: f32| -> Vec<f32> {
            let mut v = vec![0.0f32; dim];
            v[0] = c;
            v[k + 1] = (1.0 - c * c).max(0.0).sqrt();
            v
        };
        TradeLabelBanks {
            names: spec.iter().map(|s| s.0.to_string()).collect(),
            own_names: spec.iter().map(|s| name_keys(&s.1.iter().map(|p| p.to_string()).collect::<Vec<_>>())).collect(),
            label_texts: spec.iter().map(|s| s.1.iter().map(|p| p.to_string()).collect()).collect(),
            label_weights: spec.iter().map(|_| vec![1.0]).collect(),
            label_embs: spec.iter().enumerate().map(|(k, s)| vec![axis(k, s.2)]).collect(),
            prej_raw: spec.iter().map(|_| Vec::new()).collect(),
            prej_embs: spec.iter().map(|_| Vec::new()).collect(),
        }
    }

    /// 섹션 밖 라벨 하나를 배정해 (배정 수, 결과 맵) 을 돌려줍니다. 라벨 임베딩은 e0 입니다.
    fn assign_one(banks: &TradeLabelBanks, label: &str, value: &str) -> (usize, serde_json::Map<String, Value>) {
        let dim = banks.names.len() + 1;
        let mut leaf = vec![0.0f32; dim];
        leaf[0] = 1.0;
        let mut out = serde_json::Map::new();
        out.insert("cargo".to_string(), json!({}));
        out.insert("line_items".to_string(), json!([]));
        out.insert("containers".to_string(), json!([]));
        let emit = |s: &str| println!("{}", s);
        let n = assign_continuation_pairs(
            banks,
            &[label.to_string()],
            &[value.to_string()],
            &[0],
            &[String::new()],
            &[false],
            &[leaf],
            &[vec![0.0f32; dim]],
            &mut out,
            &emit,
        );
        (n, out)
    }

    #[test]
    fn aggregate_label_outside_row_sections_takes_the_document_axis() {
        // 문서 총중량 · 품목 총중량이 붙고(1·2위 +0.01) 3위 이하는 떨어진 PairConfusion 형상.
        let banks = synthetic_banks(&[
            ("weight_gross", &["gross weight"], 0.80),
            ("item_gross_weight", &["item gross weight"], 0.79),
            ("container_gross_weight", &["container gross weight"], 0.70),
            ("weight_net", &["net weight"], 0.60),
        ]);
        let (n, total) = assign_one(&banks, "total_gross_weight_kg", "2500.0");
        assert_eq!(n, 1);
        assert_eq!(total["cargo"].get("weight_gross").cloned(), Some(json!("2500.0")));
        assert!(total["line_items"].as_array().unwrap().is_empty());
        assert!(total["containers"].as_array().unwrap().is_empty());

        // 총계 표지가 없고 낱말도 두 후보 모두에 있으면 고를 근거가 없으므로 첫 페이지처럼 보류합니다.
        let (n, plain) = assign_one(&banks, "gross_weight_kg", "2500.0");
        assert_eq!(n, 0);
        assert!(plain["cargo"].as_object().unwrap().is_empty());
        assert!(plain["line_items"].as_array().unwrap().is_empty());
    }

    #[test]
    fn label_words_break_a_held_tie_only_when_they_name_one_candidate() {
        // 문서 총중량 · 순중량이 코사인으로 붙은 동률(코사인 1위는 weight_gross).
        let banks = synthetic_banks(&[
            ("weight_gross", &["gross weight", "total gross weight"], 0.80),
            ("weight_net", &["net weight", "total net weight"], 0.79),
            ("volume", &["volume", "measurement"], 0.70),
            ("chargeable_weight", &["chargeable weight"], 0.60),
        ]);
        let (n, gross) = assign_one(&banks, "total_gross_weight_kg", "2500.0");
        assert_eq!(n, 1);
        assert_eq!(gross["cargo"].get("weight_gross").cloned(), Some(json!("2500.0")));

        // 'net' 은 weight_net 뱅크에만 있으므로 코사인 2위여도 잡음 폭 안이면 그 축입니다.
        let (n, net) = assign_one(&banks, "Total Net Weight (KG)", "2300.0");
        assert_eq!(n, 1);
        assert_eq!(net["cargo"].get("weight_net").cloned(), Some(json!("2300.0")));
        assert!(net["cargo"].get("weight_gross").is_none());

        // 낱말이 서로 다른 후보를 가리키면 보류합니다.
        let (n, mixed) = assign_one(&banks, "gross_net_weight", "2500.0");
        assert_eq!(n, 0);
        assert!(mixed["cargo"].as_object().unwrap().is_empty());

        // 순수 함수: 숫자 · 2글자 단위 약어는 근거가 아닙니다.
        let texts: Vec<Vec<String>> = vec![vec!["kg 10".to_string()], vec!["net weight".to_string()]];
        assert_eq!(label_token_evidence("kg 10", &[0, 1], &texts), None);
        assert_eq!(label_token_evidence("net kg", &[0, 1], &texts), Some((1, vec!["net".to_string()])));
    }

    /// SR-2026-0820 2페이지(pdftotext). 첫 줄은 앞 페이지 [ Item 1 ] 의 값입니다.
    const SR_PAGE2: [(&str, &str, &str, bool); 10] = [
        ("measurement_cbm", "9.0", "[ Item 1 ]", true),
        ("item_code", "SKU-B200", "[ Item 2 ]", false),
        ("description", "Sensor Modules", "[ Item 2 ]", false),
        ("quantity", "2000 PCS", "[ Item 2 ]", false),
        ("packages", "20 PLTS", "[ Item 2 ]", false),
        ("gross_weight_kg", "1000.0", "[ Item 2 ]", false),
        ("measurement_cbm", "6.0", "[ Item 2 ]", false),
        ("total_packages", "50 PLTS", "summary", false),
        ("total_gross_weight_kg", "2500.0", "summary", false),
        ("total_measurement_cbm", "15.0", "summary", false),
    ];

    #[test]
    #[ignore = "실모델: 로컬 granite 가중치 필요 (LOGIS_EMBED_MODEL_DIR 또는 앱 데이터 폴더)"]
    fn shipping_request_page_two_follows_page_one_rules() {
        use crate::models::embedding::{forward_mode, EmbeddingModel};
        let model_dir = std::env::var("LOGIS_EMBED_MODEL_DIR")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|_| logis_schema::paths::embedding_dir());
        let device = candle_core::Device::new_cuda(0).unwrap_or(candle_core::Device::Cpu);
        let m = EmbeddingModel::new_with_device_and_mode(&model_dir, &device, forward_mode()).expect("모델 적재");
        let embed = |texts: &[String]| -> Vec<Vec<f32>> { m.embed_many(texts, &m.batch_opts()).expect("embed_many") };
        let embed_groups = |groups: &[Vec<String>]| -> Vec<Vec<Vec<f32>>> {
            let flat: Vec<String> = groups.iter().flat_map(|g| g.iter().cloned()).collect();
            let mut vecs = embed(&flat).into_iter();
            groups.iter().map(|g| (0..g.len()).map(|_| vecs.next().unwrap()).collect()).collect()
        };

        let fields = crate::parsing::get_detail_schema_fields("SR", "", "en");
        let texts = trade_label_bank_texts("en", "SR", &fields);
        let label_embs = embed_groups(&texts.label_texts);
        let prej_raw = embed_groups(&texts.prej_texts);
        let emit = |s: &str| println!("{}", s);
        let banks = finish_trade_label_banks(texts, label_embs, prej_raw, &emit, false);

        let labels: Vec<String> = SR_PAGE2.iter().map(|p| p.0.to_string()).collect();
        let vals: Vec<String> = SR_PAGE2.iter().map(|p| p.1.to_string()).collect();
        let sections: Vec<String> = SR_PAGE2.iter().map(|p| p.2.to_string()).collect();
        let carried: Vec<bool> = SR_PAGE2.iter().map(|p| p.3).collect();
        let lines: Vec<usize> = (0..SR_PAGE2.len()).collect();
        let surfaces: Vec<String> = labels.iter().map(|l| crate::utils::ai_utils::label_embed_surface(l)).collect();
        let leaf_embs = embed(&surfaces);
        let section_embs = embed(&sections);

        let mut out = serde_json::Map::new();
        for c in ["header", "parties", "logistics", "conditions", "financials", "cargo"] {
            out.insert(c.to_string(), json!({}));
        }
        out.insert("line_items".to_string(), json!([]));
        out.insert("containers".to_string(), json!([]));
        let assigned = assign_continuation_pairs(
            &banks, &labels, &vals, &lines, &sections, &carried, &leaf_embs, &section_embs, &mut out, &emit,
        );
        println!("{}", serde_json::to_string_pretty(&logis_schema::json_order::Sorted(&Value::Object(out.clone()))).unwrap());
        assert!(assigned > 0);

        let rows = out["line_items"].as_array().unwrap();
        assert_eq!(rows.len(), 1, "[ Item 2 ] 는 한 행입니다");
        let r = &rows[0];
        assert_eq!(r["item_code"], "SKU-B200");
        assert_eq!(r["description"], "Sensor Modules");
        assert_eq!(r["quantity"], "2000");
        assert_eq!(r["unit"], "PCS", "measurement_cbm 6.0 이 단위 축으로 새지 않습니다");
        assert_eq!(r["item_package_count"], "20");
        assert_eq!(r["item_package_type"], "PLTS");
        assert_eq!(r["item_gross_weight"], "1000.0");
        let carry = out.get(CARRY_ROWS_KEY).cloned().unwrap_or(json!({}));
        assert!(
            carry.get("line_items").map_or(true, |row| row.get("unit").is_none()),
            "[ Item 1 ] 의 measurement_cbm 9.0 은 맞는 품목 축이 없어 넣지 않습니다: {carry}"
        );
        let cargo = out["cargo"].as_object().unwrap();
        assert_eq!(cargo.get("volume").cloned(), Some(json!("15.0")));
        assert_eq!(cargo.get("weight_gross").cloned(), Some(json!("2500.0")));
        assert_eq!(cargo.get("package_count").cloned(), Some(json!("50")));
        assert_eq!(cargo.get("package_unit").cloned(), Some(json!("PLTS")));
        assert!(
            logis_schema::json_order::sorted_values(out["conditions"].as_object().unwrap()).all(|v| v != "15.0"),
            "수치는 열거형 조건 축(payment_terms 등)으로 가지 않습니다"
        );
    }
}
