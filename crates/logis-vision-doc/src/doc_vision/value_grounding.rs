use crate::doc_vision::legibility::LegibilityMap;
use logis_pug::utils::ai_utils::gumbel_expected_z;

/// [SOURCE BLANK SURGE] 출처 여백 비율 띠의 위쪽 경계: 평균 + 이 값 × σ (verify_claims_v2 설명의 실측으로 정함).
pub const BLANK_SURGE_SIGMA: f32 = 3.0;

#[derive(Debug, Clone)]
pub struct GroundingClaim {
    pub category: String,
    pub field: String,
    pub value: String,
    /// 이 값이 나온 크롭의 픽셀 bbox
    pub bbox: (u32, u32, u32, u32),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VerdictGate {
    Format,
    Prejudice,
    Held,
}

#[derive(Debug, Clone)]
pub struct GroundingVerdict {
    pub category: String,
    pub field: String,
    pub value: String,
    pub surprisal_in: f32,
    pub surprisal_out: f32,
    pub top_patch: usize,
    pub top_legible: bool,
    pub accepted: bool,
    pub gate: VerdictGate,
    pub reason: String,
}

/// 픽셀 bbox 에 속하는 패치 인덱스 목록 (패치 중심 기준)
fn patches_in_bbox(
    bbox: (u32, u32, u32, u32),
    rows: usize,
    cols: usize,
    orig_w: u32,
    orig_h: u32,
) -> Vec<usize> {
    let mut out = Vec::new();
    if rows == 0 || cols == 0 || orig_w == 0 || orig_h == 0 {
        return out;
    }
    let cw = orig_w as f32 / cols as f32;
    let ch = orig_h as f32 / rows as f32;
    for r in 0..rows {
        for c in 0..cols {
            let cx = (c as f32 + 0.5) * cw;
            let cy = (r as f32 + 0.5) * ch;
            if cx >= bbox.0 as f32 && cx <= bbox.2 as f32
                && cy >= bbox.1 as f32 && cy <= bbox.3 as f32
            {
                out.push(r * cols + c);
            }
        }
    }
    out
}

pub fn verify_claims<F>(
    claims: &[GroundingClaim],
    patch_embs: &[Vec<f32>],
    grid_rows: usize,
    grid_cols: usize,
    orig_w: u32,
    orig_h: u32,
    legibility: &crate::doc_vision::legibility::LegibilityMap,
    encode_batch_fn: F,
    emit: &dyn Fn(&str),
) -> Vec<GroundingVerdict>
where
    F: FnOnce(&[String]) -> Vec<Vec<f32>>,
{
    use crate::doc_vision::legibility::PatchLegibility;
    use crate::doc_vision::vision_encoder::PatchPhraseDots;

    let n = patch_embs.len();
    let mut out: Vec<GroundingVerdict> = Vec::with_capacity(claims.len());
    if n == 0 || claims.is_empty() {
        return out;
    }

    // 🌟 [VISION-BATCH] 값 문자열을 한 번에 인코딩합니다(예전: 값마다 텍스트 인코더 순전파 1회, 배치 1).
    //    같은 값은 한 번만. 묶음은 encode_phrases 의 장치 정책(행 32 · CUDA/ROCm 고정 모양 · Vulkan 고정 실행
    //    모드)을 따르고, 값 × 패치 코사인은 내적 행렬 한 번 + 노름으로 cosine_similarity 와 같은 식입니다.
    let mut uniq: Vec<String> = Vec::new();
    let mut uniq_idx: std::collections::HashMap<String, usize> = std::collections::HashMap::new();
    for claim in claims.iter() {
        let v = claim.value.trim();
        if !v.is_empty() && !uniq_idx.contains_key(v) {
            uniq_idx.insert(v.to_string(), uniq.len());
            uniq.push(v.to_string());
        }
    }
    let embs: Vec<Vec<f32>> = if uniq.is_empty() { Vec::new() } else { encode_batch_fn(&uniq) };
    let d = patch_embs[0].len();
    let mut row_of: Vec<Option<usize>> = vec![None; uniq.len()];
    let mut rows: Vec<&[f32]> = Vec::new();
    for u in 0..uniq.len() {
        if let Some(e) = embs.get(u) {
            if e.len() == d && !e.iter().all(|&x| x == 0.0) {
                row_of[u] = Some(rows.len());
                rows.push(e.as_slice());
            }
        }
    }
    let cols: Vec<&[f32]> = patch_embs.iter().map(|p| p.as_slice()).collect();
    let dots = PatchPhraseDots::compute(&rows, &cols);
    let patch_norm: Vec<f32> = patch_embs.iter().map(|p| lv_kernels::l2_norm_seq(p)).collect();

    for claim in claims.iter() {
        let v = claim.value.trim();
        // 값 자체가 없으면 검증 대상이 아닙니다.
        if v.is_empty() {
            continue;
        }

        let row = row_of[uniq_idx[v]];
        if row.is_none() {
            out.push(GroundingVerdict {
                category: claim.category.clone(),
                field: claim.field.clone(),
                value: v.to_string(),
                surprisal_in: 0.0,
                surprisal_out: 0.0,
                top_patch: 0,
                top_legible: true,
                accepted: true,
                gate: VerdictGate::Held,
                reason: "임베딩 생성 실패 — 검증 보류(값 유지)".to_string(),
            });
            continue;
        }

        // 전 패치 코사인 (cosine_similarity 와 같은 식: 내적 / (‖값‖ · ‖패치‖), 노름 0 이면 0)
        let r = row.unwrap();
        let na = lv_kernels::l2_norm_seq(rows[r]);
        let sims: Vec<f32> = (0..n)
            .map(|i| {
                let nb = patch_norm[i];
                if na == 0.0 || nb == 0.0 { 0.0 } else { dots.at(r, i) / (na * nb) }
            })
            .collect();
        let mean: f32 = sims.iter().sum::<f32>() / n as f32;
        let var: f32 = sims.iter().map(|s| (s - mean) * (s - mean)).sum::<f32>() / n as f32;
        let std = var.sqrt().max(1e-6);

        let inside = patches_in_bbox(claim.bbox, grid_rows, grid_cols, orig_w, orig_h);
        if inside.is_empty() {
            out.push(GroundingVerdict {
                category: claim.category.clone(),
                field: claim.field.clone(),
                value: v.to_string(),
                surprisal_in: 0.0,
                surprisal_out: 0.0,
                top_patch: 0,
                top_legible: true,
                accepted: true,
                gate: VerdictGate::Held,
                reason: "크롭에 대응하는 패치 없음 — 검증 보류(값 유지)".to_string(),
            });
            continue;
        }

        let mut max_in = f32::MIN;
        let mut top_patch = inside[0];
        for &i in inside.iter() {
            if sims[i] > max_in {
                max_in = sims[i];
                top_patch = i;
            }
        }
        let mut max_out = f32::MIN;
        let mut n_out = 0usize;
        for i in 0..n {
            if inside.contains(&i) {
                continue;
            }
            n_out += 1;
            if sims[i] > max_out {
                max_out = sims[i];
            }
        }

        let s_in = (max_in - mean) / std - gumbel_expected_z(inside.len());
        let s_out = if n_out == 0 {
            f32::MIN
        } else {
            (max_out - mean) / std - gumbel_expected_z(n_out)
        };

        let top_state = legibility.verdict.get(top_patch).copied()
            .unwrap_or(PatchLegibility::Legible);
        let top_legible = top_state == PatchLegibility::Legible;

        // ── G-A : 접지 ──
        if s_in <= 0.0 {
            emit(&format!(
                "    🚫 [UNGROUNDED] [{}] '{}' = \"{}\" | in {:+.4} ≤ 0 (크롭 안에 근거 없음) → 폐기",
                claim.category, claim.field, v, s_in
            ));
            out.push(GroundingVerdict {
                category: claim.category.clone(),
                field: claim.field.clone(),
                value: v.to_string(),
                surprisal_in: s_in,
                surprisal_out: s_out,
                top_patch,
                top_legible,
                accepted: false,
                gate: VerdictGate::Format,
                reason: "크롭 내부 접지 실패".to_string(),
            });
            continue;
        }

        // ── G-B : 판독성 ──
        if !top_legible {
            let label = match top_state {
                PatchLegibility::Blank => "여백",
                PatchLegibility::Illegible => "블러/마스킹",
                _ => "-",
            };
            emit(&format!(
                "    🚫 [ILLEGIBLE SOURCE] [{}] '{}' = \"{}\" | 최고 일치 패치 r{} c{} 가 {} → 폐기",
                claim.category, claim.field, v,
                top_patch / grid_cols, top_patch % grid_cols, label
            ));
            out.push(GroundingVerdict {
                category: claim.category.clone(),
                field: claim.field.clone(),
                value: v.to_string(),
                surprisal_in: s_in,
                surprisal_out: s_out,
                top_patch,
                top_legible,
                accepted: false,
                gate: VerdictGate::Format,
                reason: format!("근거 패치가 {}", label),
            });
            continue;
        }

        // ── G-C : 유출 경고 (폐기하지 않음) ──
        if s_out > s_in {
            emit(&format!(
                "    ⚠️ [CROSS-CROP] [{}] '{}' = \"{}\" | in {:+.4} < out {:+.4} — 다른 영역 소유 가능",
                claim.category, claim.field, v, s_in, s_out
            ));
        }

        out.push(GroundingVerdict {
            category: claim.category.clone(),
            field: claim.field.clone(),
            value: v.to_string(),
            surprisal_in: s_in,
            surprisal_out: s_out,
            top_patch,
            top_legible,
            accepted: true,
            gate: VerdictGate::Format,
            reason: "접지 확인".to_string(),
        });
    }

    let dropped = out.iter().filter(|v| !v.accepted).count();
    emit(&format!(
        "  ✅ [VALUE GROUNDING] 검증 {}건 | 유지 {} | 폐기 {}",
        out.len(),
        out.len() - dropped,
        dropped
    ));
    out
}

/// 🌟 [NAME RESIDUE] 서명 획이 글자로 읽혀 인명 값 양끝에 붙는 잔해 문자입니다('-Jane Smith' · 'Jane Smith /').
///  하이픈 · 대시 · 빼기 · 밑줄 · 빗금 · 세로줄 · 물결만 둡니다. 마침표 · 괄호 · 따옴표 · 쉼표는 넣지 않습니다 —
///  'Daehan Fluid Power Co., Ltd.' · '(주)한빛타이어' · '"Delta" Trading' 처럼 이름 양끝에 정당하게 붙습니다.
///  (합성 평가 SyntheticData/eval/make_vision_cases.py 의 names: 양끝이 영숫자가 아니면 잔해로 보던 관측 규칙은 정당한 이름
///  42개 중 27개를 잔해로 표시했습니다.)
pub const NAME_RESIDUE_CHARS: [char; 9] = ['-', '\u{2013}', '\u{2014}', '\u{2212}', '_', '/', '\\', '|', '~'];

/// 인명 축(`*_name`) 값의 양끝 잔해([`NAME_RESIDUE_CHARS`])를 깎은 값. 깎을 것이 없거나 깎고 나면 영숫자가 남지 않으면 None.
/// 안쪽 하이픈 · 빗금('Jean-Luc Moreau' · 'A/S Nordfragt')은 그대로입니다.
pub fn trim_name_residue(field: &str, value: &str) -> Option<String> {
    if !field.ends_with("_name") {
        return None;
    }
    let t = value.trim();
    let cut = t.trim_matches(|c: char| c.is_whitespace() || NAME_RESIDUE_CHARS.contains(&c));
    if cut == t || !cut.chars().any(|c| c.is_alphanumeric()) {
        return None;
    }
    Some(cut.to_string())
}

/// 🌟 [NAME RESIDUE TRIM] 접지 검증 직전에 인명 축 주장의 양끝 잔해를 깎고, 저장본(`data` 의 루트 · 카테고리 슬롯 · 표 행)의 같은 값도
/// 함께 고칩니다. 깎은 주장 수를 돌려줍니다.
///
///  ── 왜 verify_claims_v2 의 판정이 아닌가 ──
///   판정(GroundingVerdict)은 값을 받거나 버릴 뿐 고친 값을 실을 자리가 없습니다. 잔해 때문에 값을 버리면 'Jane Smith' 까지 잃고,
///   그대로 두면 '-Jane Smith' 가 저장되어 같은 사람이 다른 이름으로 색인됩니다. 이 함수가 깎은 뒤의 값을 검증이 봅니다.
///  ── SDS ──
///   `vision.name_residue` 는 인명 주장 가운데 잔해를 깎은 비율입니다(예전에는 양끝 비영숫자 관측 — 정당한 구두점까지 셌습니다).
pub fn strip_name_residue(
    claims: &mut [GroundingClaim],
    data: &mut serde_json::Map<String, serde_json::Value>,
    emit: &dyn Fn(&str),
) -> usize {
    use serde_json::Value;
    fn fix(node: &mut Value, field: &str, old: &str, new: &str) -> usize {
        match node {
            Value::Object(o) => match o.get_mut(field) {
                Some(Value::String(s)) if s.trim() == old => {
                    *s = new.to_string();
                    1
                }
                _ => 0,
            },
            Value::Array(rows) => rows.iter_mut().map(|r| fix(r, field, old, new)).sum(),
            _ => 0,
        }
    }
    let mut trimmed = 0usize;
    for c in claims.iter_mut() {
        if !c.field.ends_with("_name") {
            continue;
        }
        let Some(cut) = trim_name_residue(&c.field, &c.value) else {
            logis_sds::record_baseline("vision.name_residue", 0.0);
            continue;
        };
        let old = c.value.trim().to_string();
        let mut hits = 0usize;
        if let Some(Value::String(s)) = data.get_mut(&c.field) {
            if s.trim() == old {
                *s = cut.clone();
                hits += 1;
            }
        }
        for node in logis_schema::json_order::sorted_values_mut(data) {
            hits += fix(node, &c.field, &old, &cut);
        }
        logis_sds::record_baseline("vision.name_residue", 1.0);
        emit(&format!(
            "    ✂️ [NAME RESIDUE TRIM] [{}] '{}' = \"{}\" → \"{}\" | 인명은 하이픈 · 빗금 · 밑줄로 시작하거나 끝나지 않습니다. 서명 획을 글자로 읽은 잔해로 보고 깎습니다(저장본 {}곳 · 주장 함께).",
            c.category, c.field, old, cut, hits
        ));
        c.value = cut;
        trimmed += 1;
    }
    trimmed
}

pub fn verify_claims_v2(
    claims: &[GroundingClaim],
    grid_rows: usize,
    grid_cols: usize,
    orig_w: u32,
    orig_h: u32,
    legibility: &LegibilityMap,
    doc_lang: &str,
    emit: &dyn Fn(&str),
) -> Vec<GroundingVerdict> {
    verify_claims_v2_with_grid(
        claims,
        grid_rows,
        grid_cols,
        orig_w,
        orig_h,
        legibility,
        doc_lang,
        None,
        emit,
    )
}

pub fn verify_claims_v2_with_grid(
    claims: &[GroundingClaim],
    grid_rows: usize,
    grid_cols: usize,
    orig_w: u32,
    orig_h: u32,
    legibility: &LegibilityMap,
    doc_lang: &str,
    patch_scores: Option<&[f32]>,
    emit: &dyn Fn(&str),
) -> Vec<GroundingVerdict> {
    // 🌟 [ROLE FIELD EXEMPT] 값 자체가 '역할 이름' 인 축은 라벨 어휘와 정당하게 겹칩니다.
    //    party_role 의 정답이 "Shipper" / "Consignee" 인데 그 둘은 인쇄 라벨이기도 합니다.
    let role_field = |f: &str| -> bool { matches!(f.trim(), "party_role") };
    let mut out = Vec::with_capacity(claims.len());
    let mut rejected = 0usize;
    // 출처 여백 비율의 평소 띠 위쪽(SDS: 이 서식 스코프에 지난 문서들이 남긴 vision.source_blank_ratio).
    // 콜드 스타트 구간(n < min_obs)에서도 NIG-Student-t 상한으로 이상치를 탐지합니다.
    let blank_bound =
        logis_sds::adaptive_upper_bound_cold_start("vision.source_blank_ratio", BLANK_SURGE_SIGMA);
    for c in claims {
        // 🌟 [LABEL ECHO GATE] 값 자리에 서식의 '박스 라벨' 이 그대로 들어온 경우를 폐기합니다.
        //    "SIGNATORY COMPANY" 는 이미지에 실제로 인쇄되어 있어 판독성 검사는 반드시 통과합니다.
        //    라벨인지 값인지는 픽셀이 아니라 어휘로만 판정할 수 있습니다.
        //    사전은 parsing.rs 의 TRADE_PRINTED_LABELS + TRADE_COLUMN_ALIASES 를 그대로 씁니다.
        // 🌟 [UNIT WORD] 단위 축 값 'PCS' · 'pieces' 는 수량 열 머리말 별칭과 글자가 같습니다. 단위 열 자기 별칭('Unit' · 'UOM')이 아니면
        //    메아리가 아니라 단위 낱말입니다. (합성 비전 평가: 포장 명세서 · 판매 계약서의 unit = PCS 가 쪽마다 버려졌습니다 — 읽히는
        //    값을 버린 24건이 모두 이것)
        let unit_word = c.field == "unit"
            && logis_pug::utils::parsing::is_column_alias_of("quantity", &c.value, doc_lang)
            && !logis_pug::utils::parsing::is_column_alias_of("unit", &c.value, doc_lang);
        if !role_field(&c.field)
            && !unit_word
            && (logis_pug::utils::parsing::is_printed_label_echo(&c.value, doc_lang)
                || logis_pug::utils::parsing::is_printed_label_fragment(&c.value, doc_lang))
        {
            rejected += 1;
            emit(&format!(
                "    🚫 [LABEL ECHO] [{}] '{}' = \"{}\" | 이 문자열은 서식의 인쇄 라벨입니다. 값이 아니므로 폐기합니다.",
                c.category, c.field, c.value
            ));
            out.push(GroundingVerdict {
                category: c.category.clone(),
                field: c.field.clone(),
                value: c.value.clone(),
                surprisal_in: 0.0,
                surprisal_out: 0.0,
                top_patch: 0,
                top_legible: true,
                accepted: false,
                gate: VerdictGate::Prejudice,
                reason: "인쇄 라벨을 값으로 읽음".to_string(),
            });
            continue;
        }
        let (lg, il, bl) = legibility.count_in_bbox(c.bbox, orig_w, orig_h);
        if lg + il + bl == 0 {
            rejected += 1;
            emit(&format!(
                "    🚫 [SOURCE UNRESOLVED] [{}] '{}' = \"{}\" | bbox px({},{})-({},{}) 에 대응하는 판독성 패치가 0개입니다. fail-closed 정책으로 출처 미확인 값을 폐기합니다.",
                c.category, c.field, c.value,
                c.bbox.0, c.bbox.1, c.bbox.2, c.bbox.3
            ));
            out.push(GroundingVerdict {
                category: c.category.clone(),
                field: c.field.clone(),
                value: c.value.clone(),
                surprisal_in: 0.0,
                surprisal_out: 0.0,
                top_patch: 0,
                top_legible: false,
                accepted: false,
                gate: VerdictGate::Format,
                reason: "대응 패치 없음 — 출처 미확인 폐기".to_string(),
            });
            continue;
        }
        // 🌟 [SOURCE BLANK SURGE] 출처 상자의 여백 비율이 이 서식(SDS 스코프)의 평소 띠 위쪽(평균 + 3σ)을 넘고 판독가능 패치가 소수이면
        //    값을 받지 않습니다. 판독성 지도는 크게 흐려진 글자를 '판독불가' 가 아니라 '여백' 으로 셉니다(먹 대비가 여백 문턱 아래로
        //    내려감). 그래서 라벨은 선명하고 값만 뭉개진 블록은 판독불가가 아니라 여백이 늘어난 모양입니다.
        //  ── 실측 (SyntheticData/eval/make_vision_cases.py, 서식 코드마다 깨끗한 쪽으로 기준선을 쌓은 뒤 평가 쪽 판정) ──
        //   기획안의 '판독불가 > 판독가능 && 판독불가 비율 > 평균 + 2σ' 는 뭉갠 값 114건 중 5 · 11건(크롭 · 좁은 출처)만 잡고 읽히는 값
        //   1258건 중 33 · 74건을 더 버렸습니다(도장 · 서명 획이 판독불가를 늘림). 여백 비율 + 3σ 는 26 · 52건을 잡고 더 버린 것은
        //   0 · 5건, 기준선이 없는 영어 서식에서는 전과 같습니다. 2σ · 2.5σ 는 더 버린 것이 많아(24 · 57건, 0 · 14건) 쓰지 않습니다.
        let total = (lg + il + bl).max(1) as f32;
        let blank_surge = blank_bound.map_or(false, |b| bl as f32 / total > b && lg < il + bl);
        let accepted = lg > 0 && !blank_surge;
        // 🌟 [SDS / V-4 입력] 출처 영역의 판독성 구성입니다.
        //
        //  ── 왜 남기는가 ──
        //   기획 V-4 는 '흐린 패치의 낮은 코사인' 과 '선명한 패치의 낮은 코사인' 을
        //   같은 값으로 취급하는 문제를 지적합니다. 그 판정을 하려면
        //   '이 값의 출처가 얼마나 읽을 만했는가' 라는 분포가 있어야 하는데,
        //   지금은 이 삼분값이 로그로만 흘러가고 통계에 남지 않았습니다.
        //
        //  ── 폐기 여부와 무관하게 남기는 이유 ──
        //   accepted 인 값의 출처 품질까지 있어야 '판독성이 낮을수록
        //   접지가 실패하는가' 를 상관으로 확인할 수 있습니다.
        //   폐기 건만 모으면 분포가 한쪽 꼬리만 남습니다.
        {
            let total = (lg + il + bl).max(1) as f32;
            let blank_ratio = bl as f32 / total;
            logis_sds::record_baseline(
                "vision.source_legible_ratio",
                lg as f32 / total,
            );
            logis_sds::record_baseline(
                "vision.source_blank_ratio.observed_all",
                blank_ratio,
            );
            if accepted {
                logis_sds::record_baseline(
                    "vision.source_blank_ratio",
                    blank_ratio,
                );
            }
            logis_sds::record_baseline(
                "vision.source_illegible_ratio",
                il as f32 / total,
            );
            let claim_fmt = logis_pug::utils::ai_utils::detect_field_format(&c.field);
            logis_sds::record_baseline(
                &format!("vision.source_illegible_ratio.{:?}", claim_fmt),
                il as f32 / total,
            );
            // 인명 축 양끝의 서명 잔해('-Jane')는 이 함수 앞에서 strip_name_residue 가 깎습니다(폐기하지 않고 고침).
            if il > 0 {
                emit(&format!(
                    "    👁️ [SOURCE BLUR OBSERVE] [{}] '{}' ({:?}) = \"{}\" | 출처 판독가능 {} / 판독불가 {} / 여백 {} (판독불가 비중 {:.0}%). 판독불가 비중은 폐기 근거로 쓰지 않고 관측만 합니다 — 도장 · 서명 획이 겹친 읽히는 값도 판독불가를 늘리고, 크게 흐려진 글자는 판독불가가 아니라 여백으로 잡힙니다([SOURCE BLANK SURGE]).",
                    c.category, c.field, claim_fmt, c.value, lg, il, bl,
                    il as f32 / total * 100.0
                ));
            }
        }
        if blank_surge {
            rejected += 1;
            logis_sds::record_baseline("vision.source_blank_surge", 1.0);
            emit(&format!(
                "    🌫️ [SOURCE BLANK SURGE] [{}] '{}' = \"{}\" | 출처 판독가능 {} / 판독불가 {} / 여백 {} — 여백 비율 {:.2} 가 이 서식의 평소 띠 위쪽 {:.2}(평균 + 3σ)를 넘고 판독가능 패치가 소수입니다. 크게 흐려지거나 지워진 글자는 여백으로 잡히므로, 라벨만 선명한 자리에서 읽힌 값으로 보고 폐기합니다.",
                c.category, c.field, c.value, lg, il, bl, bl as f32 / total, blank_bound.unwrap_or(0.0)
            ));
        } else if !accepted {
            rejected += 1;
            emit(&format!(
                "    🚫 [EMPTY SOURCE] [{}] '{}' = \"{}\" | 출처 영역 판독가능 {} / 불가 {} / 여백 {} → 폐기",
                c.category, c.field, c.value, lg, il, bl
            ));
        } else if lg > 0 {
            logis_sds::record_baseline("vision.source_blank_surge", 0.0);
        }
        let (surprisal_in, surprisal_out, top_patch) = if let Some(scores) = patch_scores {
            let in_idx = patches_in_bbox(c.bbox, grid_rows, grid_cols, orig_w, orig_h);
            if !in_idx.is_empty() && scores.len() == grid_rows * grid_cols {
                let mut best_p = in_idx[0];
                let mut best_s = f32::NEG_INFINITY;
                for &idx in &in_idx {
                    if let Some(&s) = scores.get(idx) {
                        if s > best_s {
                            best_s = s;
                            best_p = idx;
                        }
                    }
                }
                let mean_in = in_idx.iter().filter_map(|&i| scores.get(i)).sum::<f32>() / in_idx.len() as f32;
                let out_vals: Vec<f32> = scores
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| !in_idx.contains(i))
                    .map(|(_, &s)| s)
                    .collect();
                let mean_out = if out_vals.is_empty() {
                    0.0
                } else {
                    out_vals.iter().sum::<f32>() / out_vals.len() as f32
                };
                let _gz = gumbel_expected_z(scores.len().max(1));
                (mean_in, mean_out, best_p)
            } else {
                (0.0, 0.0, 0)
            }
        } else {
            (0.0, 0.0, 0)
        };
        out.push(GroundingVerdict {
            category: c.category.clone(),
            field: c.field.clone(),
            value: c.value.clone(),
            surprisal_in,
            surprisal_out,
            top_patch,
            top_legible: accepted,
            accepted,
            gate: VerdictGate::Format,
            reason: if blank_surge {
                "출처 영역이 이 서식의 평소보다 비어 있음(흐림 · 지워짐)".to_string()
            } else if accepted {
                String::new()
            } else {
                "출처 영역에 읽을 내용이 없음".to_string()
            },
        });
    }
    {
        let mut ratios: Vec<f32> = Vec::new();
        for c in claims {
            let (lg, il, bl) = legibility.count_in_bbox(c.bbox, orig_w, orig_h);
            let total = (lg + il + bl).max(1) as f32;
            ratios.push(lg as f32 / total);
        }
        if ratios.len() >= 2 {
            logis_sds::record_decay("vision.grounding", &ratios);
        }
        if !ratios.is_empty() {
            logis_sds::record_baseline(
                "vision.grounding_reject_ratio",
                rejected as f32 / claims.len().max(1) as f32,
            );
        }
    }
    emit(&format!(
        "  ✅ [VALUE GROUNDING v2] 검증 {}건 | 유지 {} | 폐기 {}",
        claims.len(), claims.len() - rejected, rejected
    ));
    out
}

fn same_claim_value(a: &str, b: &str) -> bool {
    let (a, b) = (a.trim(), b.trim());
    if a.is_empty() || b.is_empty() {
        return false;
    }
    if a.eq_ignore_ascii_case(b) {
        return true;
    }
    if let (Ok(x), Ok(y)) = (a.parse::<f64>(), b.parse::<f64>()) {
        return (x - y).abs() <= 1e-9 * x.abs().max(y.abs()).max(1.0);
    }
    let fold = |s: &str| -> String {
        s.chars()
            .filter(|c| c.is_alphanumeric())
            .flat_map(|c| c.to_lowercase())
            .collect()
    };
    let (fa, fb) = (fold(a), fold(b));
    !fa.is_empty() && fa == fb
}

pub fn retain_merged_claims(
    claims: &mut Vec<GroundingClaim>,
    data: &serde_json::Map<String, serde_json::Value>,
) -> Vec<GroundingClaim> {
    use serde_json::Value;
    fn hit(x: &Value, value: &str) -> bool {
        match x {
            Value::String(s) => same_claim_value(s, value),
            Value::Number(n) => same_claim_value(&n.to_string(), value),
            Value::Bool(b) => same_claim_value(&b.to_string(), value),
            Value::Array(xs) => xs.iter().any(|e| !e.is_object() && hit(e, value)),
            _ => false,
        }
    }
    fn holds(node: &Value, field: &str, value: &str) -> bool {
        match node {
            Value::Object(o) => o.get(field).map(|x| hit(x, value)).unwrap_or(false),
            Value::Array(rows) => rows.iter().any(|r| {
                r.as_object()
                    .and_then(|o| o.get(field))
                    .map(|x| hit(x, value))
                    .unwrap_or(false)
            }),
            _ => false,
        }
    }
    let mut dropped: Vec<GroundingClaim> = Vec::new();
    claims.retain(|c| {
        let v = c.value.trim();
        if v.is_empty() {
            return true;
        }
        let kept = data.get(&c.field).map(|x| hit(x, v)).unwrap_or(false)
            || logis_schema::json_order::sorted_values(data).any(|node| holds(node, &c.field, v));
        if !kept {
            dropped.push(c.clone());
        }
        kept
    });
    dropped
}

/// Consensus verdict between traditional OCR (`PP-OCRv5`) and Visual Language Model (`VLM`) line reading.
#[derive(Debug, Clone, PartialEq)]
pub struct LineVoteVerdict {
    pub chosen_text: String,
    pub winner: &'static str,
    pub ocr_weight: f32,
    pub vlm_weight: f32,
    pub stamp_penalty_lifted: bool,
}

/// Resolves OCR vs VLM reading for a single line crop.
/// On standard clean printed text (`!stamp_or_handwriting_overlap`), PP-OCRv5 holds `2.6 * ctc` and
/// penalizes divergent VLM (`overlap < 0.25 && ctc >= 0.50` -> `×0.25`).
/// When rubber stamps or handwritten strokes overlap the text (`stamp_or_handwriting_overlap == true`),
/// the `×0.25` VLM penalty is lifted so VLM visual-context separation is never suppressed by garbled OCR!
pub fn resolve_ocr_vlm_line_vote(
    ocr_text: &str,
    ocr_ctc_conf: f32,
    vlm_text: &str,
    stamp_or_handwriting_overlap: bool,
) -> LineVoteVerdict {
    let ocr_trim = ocr_text.trim();
    let vlm_trim = vlm_text.trim();
    if vlm_trim.is_empty() {
        return LineVoteVerdict {
            chosen_text: ocr_trim.to_string(),
            winner: "ocr",
            ocr_weight: 2.6 * ocr_ctc_conf.max(0.30),
            vlm_weight: 0.0,
            stamp_penalty_lifted: false,
        };
    }
    if ocr_trim.is_empty() {
        return LineVoteVerdict {
            chosen_text: vlm_trim.to_string(),
            winner: "vlm",
            ocr_weight: 0.0,
            vlm_weight: if stamp_or_handwriting_overlap { 2.8 } else { 1.0 },
            stamp_penalty_lifted: stamp_or_handwriting_overlap,
        };
    }

    let oa: Vec<char> = ocr_trim.to_ascii_lowercase().chars().filter(|c| c.is_alphanumeric()).collect();
    let va: Vec<char> = vlm_trim.to_ascii_lowercase().chars().filter(|c| c.is_alphanumeric()).collect();
    let matches = oa.iter().filter(|c| va.contains(c)).count();
    let denom = oa.len().max(va.len()).max(1);
    let overlap = matches as f32 / denom as f32;

    if stamp_or_handwriting_overlap {
        let ocr_weight = 0.8 * ocr_ctc_conf.clamp(0.0, 1.0);
        let vlm_weight = 2.8f32;
        return LineVoteVerdict {
            chosen_text: vlm_trim.to_string(),
            winner: "vlm",
            ocr_weight,
            vlm_weight,
            stamp_penalty_lifted: true,
        };
    }

    let ocr_weight = 2.6 * ocr_ctc_conf.max(0.30);
    let vlm_weight = if ocr_ctc_conf >= 0.50 && overlap < 0.25 {
        0.25
    } else {
        1.0
    };
    if ocr_weight >= vlm_weight {
        LineVoteVerdict {
            chosen_text: ocr_trim.to_string(),
            winner: "ocr",
            ocr_weight,
            vlm_weight,
            stamp_penalty_lifted: false,
        }
    } else {
        LineVoteVerdict {
            chosen_text: vlm_trim.to_string(),
            winner: "vlm",
            ocr_weight,
            vlm_weight,
            stamp_penalty_lifted: false,
        }
    }
}

#[cfg(test)]
mod audit_value_grounding_tests {
    use super::*;
    use crate::doc_vision::legibility::{LegibilityMap, PatchLegibility};

    #[test]
    fn verify_claims_v2_fails_closed_on_empty_bbox() {
        let leg = LegibilityMap {
            rows: 4,
            cols: 4,
            ink: vec![1.0; 16],
            sharpness: vec![1.0; 16],
            verdict: vec![PatchLegibility::Legible; 16],
            split_applied: false,
            ink_gate: 0.1,
            sharp_gate: 0.1,
        };
        let claims = vec![GroundingClaim {
            category: "header".to_string(),
            field: "doc_number".to_string(),
            value: "BL-123".to_string(),
            bbox: (0, 0, 0, 0),
        }];
        let verdicts = verify_claims_v2(&claims, 4, 4, 0, 0, &leg, "en", &|_| {});
        assert_eq!(verdicts.len(), 1);
        assert!(!verdicts[0].accepted);
    }
}
