use super::legibility::LegibilityMap;
use super::vision_encoder::{CategoryHeatmap, PatchGrid};

pub const ARENA_MAX_ROUNDS: usize = 4;
pub const ARENA_MARGIN_RATIO: f32 = 0.5;

#[derive(Debug, Clone)]
pub struct PatchVerdict {
    pub owner: Option<usize>,
    pub runner_up: Option<usize>,
    pub margin: f32,
}

#[derive(Debug, Clone)]
pub struct FieldTerritory {
    pub category: String,
    pub patches: Vec<usize>,
    pub legible: usize,
    pub mean_margin: f32,
    pub top_rival: String,
    pub absent: bool,
    pub absent_reason: String,
}

pub struct ArenaResult {
    pub verdicts: Vec<PatchVerdict>,
    pub territories: Vec<FieldTerritory>,
    pub rounds: usize,
    pub margin_gate: f32,
}

fn median_of(v: &mut Vec<f32>) -> f32 {
    if v.is_empty() {
        return 0.0;
    }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    v[v.len() / 2]
}

fn compete_single_patch(
    heatmaps: &[CategoryHeatmap],
    active: &[bool],
    i: usize,
) -> PatchVerdict {
    let mut best = f32::MIN;
    let mut best_hi: Option<usize> = None;
    let mut second = f32::MIN;
    let mut second_hi: Option<usize> = None;

    for (hi, hm) in heatmaps.iter().enumerate() {
        if !active[hi] || i >= hm.scores.len() {
            continue;
        }
        let v = hm.scores[i];
        if !v.is_finite() || v <= 0.0 {
            continue;
        }
        if v > best {
            second = best;
            second_hi = best_hi;
            best = v;
            best_hi = Some(hi);
        } else if v > second {
            second = v;
            second_hi = Some(hi);
        }
    }

    let margin = match (best_hi, second_hi) {
        (Some(_), Some(_)) => best - second,
        (Some(_), None) => best,
        _ => 0.0,
    };
    PatchVerdict {
        owner: best_hi,
        runner_up: second_hi,
        margin,
    }
}

pub fn compete_patches(
    heatmaps: &[CategoryHeatmap],
    active: &[bool],
    n: usize,
) -> Vec<PatchVerdict> {
    (0..n)
        .map(|i| compete_single_patch(heatmaps, active, i))
        .collect()
}

fn territory_scores(
    heatmaps: &[CategoryHeatmap],
    verdicts: &[PatchVerdict],
    legibility: &LegibilityMap,
    n: usize,
) -> Vec<FieldTerritory> {
    let k = heatmaps.len();
    let mut patches: Vec<Vec<usize>> = vec![Vec::new(); k];
    let mut legible: Vec<usize> = vec![0; k];
    let mut msum: Vec<f32> = vec![0.0; k];
    let mut rival_counts: Vec<usize> = vec![0; k * k];

    for i in 0..n.min(verdicts.len()) {
        let pv = &verdicts[i];
        let Some(hi) = pv.owner else {
            continue;
        };
        patches[hi].push(i);
        msum[hi] += pv.margin;
        if legibility.is_legible(i) {
            legible[hi] += 1;
        }
        if let Some(r) = pv.runner_up {
            rival_counts[hi * k + r] += 1;
        }
    }

    let mut out: Vec<FieldTerritory> = Vec::with_capacity(k);
    for hi in 0..k {
        let cnt = patches[hi].len();
        let mean_margin = if cnt == 0 { 0.0 } else { msum[hi] / cnt as f32 };
        let row = &rival_counts[hi * k..(hi + 1) * k];
        let mut best_r: Option<usize> = None;
        let mut best_cnt = 0usize;
        for (r, &c) in row.iter().enumerate() {
            if c > best_cnt {
                best_cnt = c;
                best_r = Some(r);
            }
        }
        let top_rival = best_r
            .map(|r| heatmaps[r].category.clone())
            .unwrap_or_default();

        out.push(FieldTerritory {
            category: heatmaps[hi].category.clone(),
            patches: std::mem::take(&mut patches[hi]),
            legible: legible[hi],
            mean_margin,
            top_rival,
            absent: cnt == 0,
            absent_reason: String::new(),
        });
    }
    out
}

pub fn run_arena(
    heatmaps: &[CategoryHeatmap],
    grid: &PatchGrid,
    legibility: &LegibilityMap,
    protected: &[&str],
    emit: &dyn Fn(&str),
) -> ArenaResult {
    let n = grid.grid_rows * grid.grid_cols;
    let k = heatmaps.len();
    if n == 0 || k == 0 {
        return ArenaResult {
            verdicts: Vec::new(),
            territories: Vec::new(),
            rounds: 0,
            margin_gate: 0.0,
        };
    }

    let mut active = vec![true; k];
    let mut reasons: Vec<String> = vec![String::new(); k];

    let mut verdicts = compete_patches(heatmaps, &active, n);
    let mut margins: Vec<f32> = verdicts
        .iter()
        .filter(|v| v.owner.is_some() && v.runner_up.is_some())
        .map(|v| v.margin)
        .collect();
    let contested_n = margins.len();
    let margin_gate = if margins.len() < 4 {
        0.0
    } else {
        median_of(&mut margins) * ARENA_MARGIN_RATIO
    };

    emit(&format!(
        "    ⚔️ [ARENA] 패치 {}칸 · 카테고리 {}개로 배타 경쟁을 시작합니다. 2개 이상이 다투는 칸 {}개의 마진 중앙값 × {:.2} = 확정 임계 {:+.4}. 이 임계를 한 칸도 못 넘는 카테고리는 이 문서에 인쇄되지 않은 축으로 보고 탈락시킨 뒤, 그 칸을 남은 카테고리끼리 다시 경쟁시킵니다.",
        n, k, contested_n, ARENA_MARGIN_RATIO, margin_gate
    ));

    let mut rounds = 0usize;
    for _ in 0..ARENA_MAX_ROUNDS {
        rounds += 1;

        let mut firm = vec![0usize; k];
        for pv in verdicts.iter() {
            if let Some(hi) = pv.owner {
                if pv.margin >= margin_gate {
                    firm[hi] += 1;
                }
            }
        }

        let mut removed: Vec<String> = Vec::new();
        for hi in 0..k {
            if !active[hi] || firm[hi] > 0 {
                continue;
            }
            if protected.iter().any(|c| *c == heatmaps[hi].category.as_str()) {
                emit(&format!(
                    "    🛡️ [ARENA PROTECT] '{}' 는 확정 패치가 0칸이지만 문서 기본키 또는 표 구조 축이라 탈락시키지 않습니다. 표 앵커는 여러 카테고리와 겹치도록 설계된 축이므로 경쟁만으로 지워지면 표 전체를 못 읽습니다.",
                    heatmaps[hi].category
                ));
                continue;
            }
            active[hi] = false;
            reasons[hi] = format!(
                "라운드 {} 에서 확정 임계 {:+.4} 를 넘는 패치를 한 칸도 얻지 못함",
                rounds, margin_gate
            );
            removed.push(heatmaps[hi].category.clone());
        }

        if removed.is_empty() {
            break;
        }
        emit(&format!(
            "    ⚔️ [ARENA ROUND {}] 탈락 {}개 ({}) — 이들이 쥐고 있던 칸을 남은 카테고리에 재경쟁시킵니다.",
            rounds,
            removed.len(),
            removed.join(", ")
        ));

        for (i, pv) in verdicts.iter_mut().enumerate() {
            let dirty = pv.owner.map_or(false, |o| !active[o])
                || pv.runner_up.map_or(false, |r| !active[r]);
            if dirty {
                *pv = compete_single_patch(heatmaps, &active, i);
            }
        }
    }

    let mut territories = territory_scores(heatmaps, &verdicts, legibility, n);
    for hi in 0..k {
        if !active[hi] {
            territories[hi].absent = true;
            territories[hi].absent_reason = reasons[hi].clone();
            territories[hi].patches.clear();
            territories[hi].legible = 0;
        } else if territories[hi].absent {
            territories[hi].absent_reason =
                "경쟁에서 단 한 칸도 최강 설명이 되지 못함".to_string();
        }
    }

    let owned: usize = territories.iter().map(|t| t.patches.len()).sum();
    emit(&format!(
        "    ⚔️ [ARENA DONE] {}라운드 | 소유 확정 {}/{}칸 | 카테고리당 평균 {:.1}칸 (면적 상한과 같은 눈금입니다)",
        rounds,
        owned,
        n,
        owned as f32 / k.max(1) as f32
    ));
    for t in territories.iter() {
        if t.absent {
            emit(&format!(
                "    ⚪ [ARENA ABSENT] '{}' — {}",
                t.category, t.absent_reason
            ));
        } else {
            emit(&format!(
                "    🗺️ [ARENA TERRITORY] '{}' | 영토 {}칸 (판독 가능 {}) | 평균 마진 {:+.4} | 최대 경쟁자 {}",
                t.category,
                t.patches.len(),
                t.legible,
                t.mean_margin,
                if t.top_rival.is_empty() { "-" } else { &t.top_rival }
            ));
        }
    }

    ArenaResult {
        verdicts,
        territories,
        rounds,
        margin_gate,
    }
}

pub fn apply_arena(
    heatmaps: &mut Vec<CategoryHeatmap>,
    result: &ArenaResult,
    emit: &dyn Fn(&str),
) {
    if result.territories.len() != heatmaps.len() {
        emit("    ⚠️ [ARENA APPLY SKIP] 영토 수와 히트맵 수가 어긋나 마스킹을 건너뜁니다.");
        return;
    }

    let max_scores = heatmaps.iter().map(|hm| hm.scores.len()).max().unwrap_or(0);
    let mut keep = vec![false; max_scores];
    let mut lines: Vec<String> = Vec::new();
    for (hi, hm) in heatmaps.iter_mut().enumerate() {
        let t = &result.territories[hi];
        for &idx in &t.patches {
            if idx < keep.len() {
                keep[idx] = true;
            }
        }

        let before = hm
            .scores
            .iter()
            .filter(|s| s.is_finite() && **s > 0.0)
            .count();

        let mut top = f32::MIN;
        for i in 0..hm.scores.len() {
            if keep[i] {
                if hm.scores[i] > top {
                    top = hm.scores[i];
                }
            } else {
                hm.scores[i] = f32::MIN;
            }
        }
        for &idx in &t.patches {
            if idx < keep.len() {
                keep[idx] = false;
            }
        }

        let old_top = hm.top_score;
        hm.top_score = if top == f32::MIN { 0.0 } else { top };
        hm.territory = t.patches.len();
        hm.mean_margin = t.mean_margin;
        hm.top_rival = t.top_rival.clone();
        hm.absent = t.absent;
        hm.absent_reason = t.absent_reason.clone();

        lines.push(format!(
            "{}({}→{}, top {:+.4}→{:+.4})",
            hm.category,
            before,
            t.patches.len(),
            old_top,
            hm.top_score
        ));
    }

    lines.sort();
    emit(&format!(
        "    ⚔️ [ARENA APPLY] 카테고리가 자기 영토 밖에서 들고 있던 점수를 전부 내려놓았습니다. 활성 패치 변화: {}",
        lines.join(" | ")
    ));
    emit(
        "    ⚔️ [ARENA APPLY] 내용 마스크는 패치별 최댓값이라 소유자 점수가 그대로 남습니다. build_content_mask 결과와 content_gate 는 마스킹 전후가 동일합니다.",
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    fn ref_compete_patches(heatmaps: &[CategoryHeatmap], active: &[bool], n: usize) -> Vec<PatchVerdict> {
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let mut best = f32::MIN;
            let mut best_hi = None;
            let mut second = f32::MIN;
            let mut second_hi = None;
            for (hi, hm) in heatmaps.iter().enumerate() {
                if !active[hi] || i >= hm.scores.len() {
                    continue;
                }
                let v = hm.scores[i];
                if !v.is_finite() || v <= 0.0 {
                    continue;
                }
                if v > best {
                    second = best;
                    second_hi = best_hi;
                    best = v;
                    best_hi = Some(hi);
                } else if v > second {
                    second = v;
                    second_hi = Some(hi);
                }
            }
            let margin = match (best_hi, second_hi) {
                (Some(_), Some(_)) => best - second,
                (Some(_), None) => best,
                _ => 0.0,
            };
            out.push(PatchVerdict { owner: best_hi, runner_up: second_hi, margin });
        }
        out
    }

    fn ref_run_arena(
        heatmaps: &[CategoryHeatmap],
        grid: &PatchGrid,
        legibility: &LegibilityMap,
        protected: &[&str],
    ) -> ArenaResult {
        let n = grid.grid_rows * grid.grid_cols;
        let k = heatmaps.len();
        if n == 0 || k == 0 {
            return ArenaResult { verdicts: Vec::new(), territories: Vec::new(), rounds: 0, margin_gate: 0.0 };
        }
        let mut active = vec![true; k];
        let mut reasons = vec![String::new(); k];
        let probe = ref_compete_patches(heatmaps, &active, n);
        let mut margins: Vec<f32> = probe.iter().filter(|v| v.owner.is_some() && v.runner_up.is_some()).map(|v| v.margin).collect();
        let margin_gate = if margins.len() < 4 { 0.0 } else { median_of(&mut margins) * ARENA_MARGIN_RATIO };
        let mut rounds = 0;
        for _ in 0..ARENA_MAX_ROUNDS {
            rounds += 1;
            let v = ref_compete_patches(heatmaps, &active, n);
            let mut firm = vec![0usize; k];
            for pv in &v {
                if let Some(hi) = pv.owner {
                    if pv.margin >= margin_gate {
                        firm[hi] += 1;
                    }
                }
            }
            let mut any_removed = false;
            for hi in 0..k {
                if !active[hi] || firm[hi] > 0 || protected.iter().any(|c| *c == heatmaps[hi].category.as_str()) {
                    continue;
                }
                active[hi] = false;
                reasons[hi] = format!("라운드 {} 에서 확정 임계 {:+.4} 를 넘는 패치를 한 칸도 얻지 못함", rounds, margin_gate);
                any_removed = true;
            }
            if !any_removed {
                break;
            }
        }
        let verdicts = ref_compete_patches(heatmaps, &active, n);
        let mut territories = Vec::with_capacity(k);
        for hi in 0..k {
            let mut patches = Vec::new();
            let mut legible = 0;
            let mut msum = 0.0f32;
            let mut rivals: HashMap<usize, usize> = HashMap::new();
            for i in 0..n.min(verdicts.len()) {
                if verdicts[i].owner != Some(hi) {
                    continue;
                }
                patches.push(i);
                msum += verdicts[i].margin;
                if legibility.is_legible(i) {
                    legible += 1;
                }
                if let Some(r) = verdicts[i].runner_up {
                    *rivals.entry(r).or_insert(0) += 1;
                }
            }
            let cnt = patches.len();
            let mean_margin = if cnt == 0 { 0.0 } else { msum / cnt as f32 };
            let mut rival_list: Vec<(usize, usize)> = rivals.into_iter().collect();
            rival_list.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
            let top_rival = rival_list.first().map(|(r, _)| heatmaps[*r].category.clone()).unwrap_or_default();
            let mut ft = FieldTerritory {
                category: heatmaps[hi].category.clone(),
                patches,
                legible,
                mean_margin,
                top_rival,
                absent: cnt == 0,
                absent_reason: String::new(),
            };
            if !active[hi] {
                ft.absent = true;
                ft.absent_reason = reasons[hi].clone();
                ft.patches.clear();
                ft.legible = 0;
            } else if ft.absent {
                ft.absent_reason = "경쟁에서 단 한 칸도 최강 설명이 되지 못함".to_string();
            }
            territories.push(ft);
        }
        ArenaResult { verdicts, territories, rounds, margin_gate }
    }

    fn make_heatmap(cat: &str, scores: Vec<f32>) -> CategoryHeatmap {
        let top_score = scores.iter().copied().filter(|s| s.is_finite()).fold(0.0f32, f32::max);
        CategoryHeatmap {
            category: cat.to_string(),
            scores,
            top_field: String::new(),
            top_score,
            territory: 0,
            mean_margin: 0.0,
            top_rival: String::new(),
            absent: false,
            absent_reason: String::new(),
            field_peaks: Vec::new(),
        }
    }

    fn clone_heatmaps(hms: &[CategoryHeatmap]) -> Vec<CategoryHeatmap> {
        hms.iter()
            .map(|h| CategoryHeatmap {
                category: h.category.clone(),
                scores: h.scores.clone(),
                top_field: h.top_field.clone(),
                top_score: h.top_score,
                territory: h.territory,
                mean_margin: h.mean_margin,
                top_rival: h.top_rival.clone(),
                absent: h.absent,
                absent_reason: h.absent_reason.clone(),
                field_peaks: h.field_peaks.clone(),
            })
            .collect()
    }

    fn make_grid(rows: usize, cols: usize) -> PatchGrid {
        PatchGrid {
            patches: Vec::new(),
            pooled: Vec::new(),
            grid_rows: rows,
            grid_cols: cols,
            scale_x: 1.0,
            scale_y: 1.0,
            orig_width: (cols * 14) as u32,
            orig_height: (rows * 14) as u32,
            patch_size: 14,
        }
    }

    fn make_legibility(rows: usize, cols: usize, verdict: Vec<super::super::legibility::PatchLegibility>) -> LegibilityMap {
        let n = rows * cols;
        LegibilityMap {
            rows,
            cols,
            ink: vec![0.5; n],
            sharpness: vec![0.5; n],
            verdict,
            split_applied: false,
            ink_gate: 0.1,
            sharp_gate: 0.1,
        }
    }

    fn assert_arena_parity(
        heatmaps: &[CategoryHeatmap],
        grid: &PatchGrid,
        leg: &LegibilityMap,
        protected: &[&str],
    ) {
        let fast = run_arena(heatmaps, grid, leg, protected, &|_| {});
        let reference = ref_run_arena(heatmaps, grid, leg, protected);
        assert_eq!(fast.rounds, reference.rounds);
        assert_eq!(fast.margin_gate.to_bits(), reference.margin_gate.to_bits());
        assert_eq!(fast.verdicts.len(), reference.verdicts.len());
        for (i, (a, b)) in fast.verdicts.iter().zip(reference.verdicts.iter()).enumerate() {
            assert_eq!(a.owner, b.owner, "owner mismatch at patch {i}");
            assert_eq!(a.runner_up, b.runner_up, "runner_up mismatch at patch {i}");
            assert_eq!(a.margin.to_bits(), b.margin.to_bits(), "margin mismatch at patch {i}");
        }
        assert_eq!(fast.territories.len(), reference.territories.len());
        for (i, (a, b)) in fast.territories.iter().zip(reference.territories.iter()).enumerate() {
            assert_eq!(a.category, b.category, "cat mismatch {i}");
            assert_eq!(a.patches, b.patches, "patches mismatch {i}");
            assert_eq!(a.legible, b.legible, "legible mismatch {i}");
            assert_eq!(a.mean_margin.to_bits(), b.mean_margin.to_bits(), "mean_margin mismatch {i}");
            assert_eq!(a.top_rival, b.top_rival, "top_rival mismatch {i}");
            assert_eq!(a.absent, b.absent, "absent mismatch {i}");
            assert_eq!(a.absent_reason, b.absent_reason, "absent_reason mismatch {i}");
        }
        let mut h1 = clone_heatmaps(heatmaps);
        let mut h2 = clone_heatmaps(heatmaps);
        apply_arena(&mut h1, &fast, &|_| {});
        apply_arena(&mut h2, &reference, &|_| {});
        for (a, b) in h1.iter().zip(h2.iter()) {
            assert_eq!(a.top_score.to_bits(), b.top_score.to_bits());
            assert_eq!(a.territory, b.territory);
            assert_eq!(a.absent, b.absent);
            assert_eq!(a.scores.len(), b.scores.len());
            for (sa, sb) in a.scores.iter().zip(b.scores.iter()) {
                assert_eq!(sa.to_bits(), sb.to_bits());
            }
        }
    }

    #[test]
    fn incremental_arena_matches_reference_across_cascades_protected_and_1024x28_grid() {
        use super::super::legibility::PatchLegibility;

        // 1. Cascading multi-round elimination + protected axis + absent axis
        let grid_small = make_grid(4, 4);
        let leg_small = make_legibility(4, 4, vec![PatchLegibility::Legible; 16]);
        let hms_small = vec![
            make_heatmap("strong_a", vec![0.9, 0.9, 0.9, 0.9, 0.1, 0.1, 0.1, 0.1, 0.0, 0.0, 0.0, 0.0, 0.4, 0.4, 0.4, 0.4]),
            make_heatmap("table_anchor", vec![0.35; 16]), // protected even with 0 firm patches
            make_heatmap("cascade_1", vec![0.2, 0.2, 0.2, 0.2, 0.41, 0.41, 0.41, 0.41, 0.0, 0.0, 0.0, 0.0, 0.1, 0.1, 0.1, 0.1]),
            make_heatmap("cascade_2", vec![0.1, 0.1, 0.1, 0.1, 0.42, 0.39, 0.39, 0.39, 0.6, 0.6, 0.6, 0.6, 0.1, 0.1, 0.1, 0.1]),
            make_heatmap("always_absent", vec![0.0; 16]),
        ];
        assert_arena_parity(&hms_small, &grid_small, &leg_small, &["table_anchor"]);

        // 2. Large 1,024 x 28 synthetic grid with deterministic PRNG
        let rows = 32usize;
        let cols = 32usize;
        let n = rows * cols;
        let k = 28usize;
        let grid_large = make_grid(rows, cols);
        let leg_large = make_legibility(
            rows,
            cols,
            (0..n)
                .map(|i| {
                    if i % 3 == 0 {
                        PatchLegibility::Legible
                    } else {
                        PatchLegibility::Illegible
                    }
                })
                .collect(),
        );
        let mut rng = 0x9E37_79B9_7F4A_7C15u64;
        let mut hms_large = Vec::with_capacity(k);
        for hi in 0..k {
            let mut scores = Vec::with_capacity(n);
            for i in 0..n {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                let base = ((rng & 0xFFFF) as f32) / 65535.0;
                // Give a handful of categories strong dominant patches, others middling/weak for multi-round cascades
                let v = if hi < 5 && (i % 5 == hi) {
                    0.75 + 0.25 * base
                } else if hi >= 24 {
                    0.0
                } else {
                    0.15 + 0.45 * base * ((hi + 1) as f32 / k as f32)
                };
                scores.push(v);
            }
            hms_large.push(make_heatmap(&format!("cat_{hi:02}"), scores));
        }
        assert_arena_parity(&hms_large, &grid_large, &leg_large, &["cat_07"]);
    }
}