//! logis-center 의 SDS(점수 동역학) 원장: 점수를 신호로 보고 스코프(팀 · 트랙 · 1차 · 2차 키)마다 기준선 · 감쇠 형상 · 필드 거절 ·
//! 혼동 · 카테고리 · 공간 통계를 모아 실행 파일과 원장(recipe `sds-v3`)에 남깁니다. 예전 utils/score_dynamics.rs.
//!
//! 통계 레코드(Welford · 감쇠 형상 · 혼동 · 동률 판정)와 배타 배정은 premium-discount-sds 를 씁니다. 스코프 · 원장 API 와
//! logis 고유 레코드는 여기 남습니다 (PD 의 `Ledger` 는 recipe `zena-sds-v1` 이라 저장 단위가 다릅니다).
//! 모델 계층을 모르도록, 비전 트랙 키의 정밀도 꼬리표는 앱이 [`set_vision_precision`] 으로 등록합니다.

use once_cell::sync::Lazy;
use premium_discount_distill::causal_distill::{
    check_safe_learn_gates, recycle_confusion_to_gdr1, SafeLearnCandidate, SafeLearnConfig,
    SafeLearnDecision, SafeLearnPromotionState,
};
use premium_discount_distill::shards::{Gdr1Record, NegKind};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::RwLock;

pub const SDS_RECIPE: &str = "sds-v4:welford+ring/run-files/ledger-split/presence/gemma2-768/bias-json";

/// Dialect selector distinguishing `sds-v3` forwarding/trade invariants from legacy v4 ledgers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum SdsDialect {
    LogisSdsV3,
    LegacyV4,
}

impl SdsDialect {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::LogisSdsV3 => "sds-v3",
            Self::LegacyV4 => "sds-v4",
        }
    }
}

/// Adaptive demurrage/detention free-time backoff using EWMA + tail variance margin.
pub fn adaptive_free_time_backoff(observed_dwell_days: &[f64], contract_free_days: f64) -> f64 {
    if observed_dwell_days.is_empty() {
        return contract_free_days.max(0.0);
    }
    let mut ewma = observed_dwell_days[0].max(0.0);
    let mut m2 = 0.0f64;
    let alpha = 0.3f64;
    for &x in &observed_dwell_days[1..] {
        let val = x.max(0.0);
        let diff = val - ewma;
        ewma = alpha * val + (1.0 - alpha) * ewma;
        m2 = (1.0 - alpha) * m2 + alpha * diff * diff;
    }
    let sigma = m2.sqrt();
    (ewma + 1.28 * sigma).max(contract_free_days.max(0.0))
}

/// Appends and verifies a SHA-256 WORM `lv_sds::audit_chain::AuditChain` for trade lot events.
pub fn build_verified_audit_chain(
    events: &[(i64, &str, &str, Option<serde_json::Value>)],
) -> lv_sds::audit_chain::AuditChain {
    let mut chain = lv_sds::audit_chain::AuditChain::default();
    for &(ts, cat, msg, ref data) in events {
        chain.append(ts, cat, msg, data.clone());
    }
    chain
}

// 🌟 [PRECISION HOOK] 비전 트랙 스코프 키의 정밀도 꼬리표(`vision@…`)를 주는 함수. 앱이 embeddinggemma-2 양자화 지문
//    (`models::doc_vision::quant_fingerprint_suffix`)을 등록합니다 (앱의 enter_scope 가 스코프에 들어가기 전에 부름).
//    등록하지 않으면 꼬리표 없이 트랙 이름만 씁니다.
static VISION_PRECISION: std::sync::OnceLock<fn() -> Option<String>> = std::sync::OnceLock::new();

/// 비전 트랙 키의 정밀도 꼬리표 함수를 등록합니다 (처음 한 번만 적용).
pub fn set_vision_precision(f: fn() -> Option<String>) {
    let _ = VISION_PRECISION.set(f);
}

fn vision_precision() -> Option<String> {
    VISION_PRECISION.get().and_then(|f| f())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Track {
    Vision,
    Trading,
    Commerce,
    Analytic,
    Search,
    Index,
}

impl Track {
    pub fn as_str(&self) -> &'static str {
        match self {
            Track::Vision => "vision",
            Track::Trading => "trading",
            Track::Commerce => "commerce",
            Track::Analytic => "analytic",
            Track::Search => "search",
            Track::Index => "index",
        }
    }
    pub fn from_name(name: &str) -> Option<Track> {
        // 스코프 키의 트랙 칸에는 정밀도 꼬리표가 붙을 수 있습니다 (`vision@q8-…`, [`Scope::track_key`]).
        match name.split('@').next().unwrap_or(name) {
            "vision" => Some(Track::Vision),
            "trading" => Some(Track::Trading),
            "commerce" => Some(Track::Commerce),
            "analytic" => Some(Track::Analytic),
            "search" => Some(Track::Search),
            "index" => Some(Track::Index),
            _ => None,
        }
    }
    pub fn min_obs(&self) -> (u64, u64, u64) {
        match self {
            Track::Vision => (20, 8, 30),
            Track::Trading => (30, 12, 40),
            Track::Commerce => (50, 20, 60),
            Track::Analytic => (40, 15, 0),
            Track::Search => (20, 8, 30),
            Track::Index => (20, 8, 30),
        }
    }
    pub fn ring_len(&self) -> usize {
        self.min_obs().1 as usize
    }
    pub fn ledger(&self) -> Ledger {
        match self {
            Track::Vision | Track::Trading | Track::Commerce => Ledger::Extract,
            Track::Analytic => Ledger::Analytic,
            Track::Search => Ledger::Search,
            Track::Index => Ledger::Index,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Ledger {
    Extract,
    Search,
    Analytic,
    Index,
}

impl Ledger {
    pub fn as_str(&self) -> &'static str {
        match self {
            Ledger::Extract => "extract",
            Ledger::Search => "search",
            Ledger::Analytic => "analytic",
            Ledger::Index => "index",
        }
    }
    pub fn file_name(&self) -> &'static str {
        match self {
            Ledger::Extract => "extract.json",
            Ledger::Search => "search.json",
            Ledger::Analytic => "analytic.json",
            Ledger::Index => "index.json",
        }
    }
    pub fn all() -> [Ledger; 4] {
        [Ledger::Extract, Ledger::Search, Ledger::Analytic, Ledger::Index]
    }
    pub fn from_name(name: &str) -> Option<Ledger> {
        match name {
            "extract" => Some(Ledger::Extract),
            "search" => Some(Ledger::Search),
            "analytic" => Some(Ledger::Analytic),
            "index" => Some(Ledger::Index),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct Scope {
    pub team: String,
    pub track_name: String,
    pub primary: String,
    pub secondary: String,
}

impl Scope {
    /// 🌟 [WEIGHTS FINGERPRINT] 키의 트랙 칸. 비전 트랙은 SigLIP2 가 예전 정밀도(GPU BF16 · CPU F32)가 아닐 때(ROCm 기본 q8 ·
    /// F32 강제 · 양자화 계획) 그 꼬리표를 붙여(`vision@<계획>`) 다른 정밀도에서 쌓은 기준선 · 적응 임계치와 섞이지 않게 합니다.
    /// 예전 정밀도의 키는 그대로입니다.
    pub fn track_key(&self) -> String {
        if self.track_name == Track::Vision.as_str() {
            if let Some(s) = vision_precision() {
                return format!("{}@{}", self.track_name, s);
            }
        }
        self.track_name.clone()
    }
    pub fn key_secondary(&self) -> String {
        format!("{}|{}|{}", self.track_key(), self.primary, self.secondary)
    }
    pub fn key_primary(&self) -> String {
        format!("{}|{}|", self.track_key(), self.primary)
    }
    pub fn key_global(&self) -> String {
        format!("{}||", self.track_key())
    }
    pub fn is_empty(&self) -> bool {
        self.track_name.is_empty()
    }
}

static ACTIVE_SCOPE: Lazy<RwLock<Scope>> = Lazy::new(|| RwLock::new(Scope::default()));

pub fn enter_scope(team: &str, track: Track, primary: &str, secondary: &str) {
    if let Ok(mut w) = ACTIVE_SCOPE.write() {
        *w = Scope {
            team: team.to_string(),
            track_name: track.as_str().to_string(),
            primary: primary.trim().to_lowercase(),
            secondary: secondary.trim().to_lowercase(),
        };
    }
}

pub fn refine_primary(primary: &str) {
    let new_primary = primary.trim().to_lowercase();
    let (old_key, new_key, ring) = {
        let s = match ACTIVE_SCOPE.read() { Ok(v) => v.clone(), Err(_) => return };
        if s.is_empty() { return; }
        if s.primary == new_primary { return; }
        let mut ns = s.clone();
        ns.primary = new_primary.clone();
        let ring = match current_track() { Some(t) => t.ring_len(), None => 12 };
        (s.key_secondary(), ns.key_secondary(), ring)
    };

    let ledger = current_ledger();

    if let Ok(mut w) = ACTIVE_SCOPE.write() {
        w.primary = new_primary.clone();
    }

    if old_key == new_key { return; }
    let moved = {
        match RUNS.write() {
            Ok(mut runs) => match runs.get_mut(&ledger) {
                Some(run) => match run.scopes.remove(&old_key) {
                    Some(prev) => {
                        let has = !prev.baseline.is_empty()
                            || !prev.decay.is_empty()
                            || !prev.axis_variance.is_empty()
                            || !prev.field.is_empty()
                            || !prev.confusion.is_empty()
                            || !prev.category.is_empty()
                            || !prev.spatial.is_empty()
                            || !prev.transition.is_empty()
                            || !prev.search_field.is_empty();
                        if has {
                            let cnt = prev.baseline.len()
                                + prev.decay.len()
                                + prev.field.len()
                                + prev.confusion.len();
                            run.scopes
                                .entry(new_key.clone())
                                .or_insert_with(ScopeStat::default)
                                .absorb(prev, ring);
                            cnt
                        } else {
                            0
                        }
                    }
                    None => 0,
                },
                None => 0,
            },
            Err(_) => 0,
        }
    };
    if moved > 0 {
        mark_dirty(ledger);
        println!(
            "[SDS] 🔀 스코프 정밀화: '{}' → '{}' | 이전 관측 {}축을 이번 실행 안에서 새 스코프로 이관했습니다. (같은 문서의 관측이므로 귀속이 정확합니다)",
            old_key, new_key, moved
        );
    }
}

pub fn leave_scope() {
    if let Ok(mut w) = ACTIVE_SCOPE.write() {
        *w = Scope::default();
    }
}

/// 지금 스코프를 그대로 돌려줍니다(비어 있을 수 있음). 남이 연 스코프 안에서 잠시 다른 스코프로 관측하는 함수는
/// 끝날 때 leave_scope 대신 restore_scope 로 되돌립니다. leave_scope 는 호출자의 스코프까지 지워, 그 뒤 호출자의
/// 관측이 'unscoped' 로 떨어집니다.
pub fn scope_snapshot() -> Scope {
    ACTIVE_SCOPE.read().map(|s| s.clone()).unwrap_or_default()
}

pub fn restore_scope(s: Scope) {
    if let Ok(mut w) = ACTIVE_SCOPE.write() {
        *w = s;
    }
}

fn current_scope() -> Option<Scope> {
    let s = ACTIVE_SCOPE.read().ok()?.clone();
    if s.is_empty() { None } else { Some(s) }
}

static UNSCOPED_WARNED: Lazy<RwLock<bool>> = Lazy::new(|| RwLock::new(false));

fn effective_scope_key() -> (String, usize) {
    match (current_scope(), current_track()) {
        (Some(s), Some(t)) => (s.key_secondary(), t.ring_len()),
        _ => {
            let already = UNSCOPED_WARNED.read().map(|w| *w).unwrap_or(true);
            if !already {
                if let Ok(mut w) = UNSCOPED_WARNED.write() { *w = true; }
                println!(
                    "[SDS] ⚠️ 활성 스코프 없이 관측이 들어왔습니다. 'unscoped' 로 기록합니다. \
                     enter_scope 호출부가 누락된 경로가 있습니다 — 통계는 남지만 서식별 격리가 되지 않습니다. \
                     (이 경고는 프로세스당 1회만 출력됩니다)"
                );
            }
            ("unscoped||".to_string(), 12usize)
        }
    }
}

fn current_track() -> Option<Track> {
    let s = current_scope()?;
    Track::from_name(s.track_name.as_str())
}

// 🌟 [PD-SDS] Welford(합치고 뺄 수 있는 모멘트 + 최근 값 고리) · 감쇠 형상 · 혼동 장부 · 동률 판정은 premium-discount-sds 와
//    같은 코드라 그쪽을 씁니다 (logis 에서 옮겨 간 코드). 필드 이름 · serde 기본값이 같아 기존 장부 파일을 그대로 읽습니다.
//    다른 점은 표본분산이 반올림으로 음수가 되면 0 으로 자르는 것 하나입니다 (감쇠 형상 · 혼동 · 동률 판정은 토큰 단위로 같음).
//    logis 고유 레코드(FieldRejectStat · CategoryStat · SpatialStat · SearchFieldStat · ScopeStat(updated_at))와
//    스코프 · 원장 API(recipe sds-v3) 는 여기 남습니다. PD 의 Ledger 는 recipe(zena-sds-v1) 와 저장 단위가 달라 바꾸지 않습니다.
pub use premium_discount_sds::{
    decay_shape, tie_verdict, ConfusionStat, DecayShape, DecayStat, Welford, TIE_SPECIFICITY_SLACK, TIE_WIN_RATE,
};

// =====================================================================
// 🌟 [저장 레코드] 기획 6-1 의 통계 레코드 정의를 그대로 옮긴 구조입니다.
// =====================================================================

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct FieldRejectStat {
    /// 후보로 검토된 횟수
    pub seen: u64,
    pub reject_format: u64,
    pub reject_prejudice: u64,
    pub reject_enum: u64,
    pub reject_self_id: u64,
    /// 니어미스(CONFIRM FLAG) 발생 횟수
    pub near_miss: u64,
    /// 최종 확정 횟수
    pub assigned: u64,
    /// 확정 시 마진 분포
    pub assign_margin: Welford,
}


#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CategoryStat {
    /// 스키마상 필드 수 (구조가 가정한 드로잉 수 N)
    pub n_fields: u64,
    /// 실현 최댓값 분포. 여기서 N_eff 를 역산합니다(Phase 2).
    pub realized_max: Welford,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SpatialStat {
    /// 활성 패치 / 전체 패치
    pub active_ratio: Welford,
    /// 크롭 밖으로 밀려난 활성 패치 비율
    pub coverage_loss: Welford,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ScopeStat {
    /// 축별 베이스라인 (TITLE FLOOR, 잡음대, pooled σ 등)
    #[serde(default)]
    pub baseline: HashMap<String, Welford>,
    /// 축별 감쇠 형상
    #[serde(default)]
    pub decay: HashMap<String, DecayStat>,
    /// 축별 후보 분산 (역분산 융합의 입력, Phase 1)
    #[serde(default)]
    pub axis_variance: HashMap<String, Welford>,
    /// 필드별 거절/확정 트레이스
    #[serde(default)]
    pub field: HashMap<String, FieldRejectStat>,
    /// 필드 쌍 혼동 사전
    #[serde(default)]
    pub confusion: HashMap<String, ConfusionStat>,
    /// 카테고리별 실현 최댓값
    #[serde(default)]
    pub category: HashMap<String, CategoryStat>,
    /// 비전 공간 통계
    #[serde(default)]
    pub spatial: HashMap<String, SpatialStat>,
    /// analytic 도메인 전이 카운트 ("from>to" → 횟수)
    #[serde(default)]
    pub transition: HashMap<String, u64>,
    #[serde(default)]
    pub search_field: HashMap<String, SearchFieldStat>,
    pub updated_at: i64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SdsFile {
    pub recipe: String,
    pub team: String,
    pub updated_at: i64,
    #[serde(default)]
    pub scopes: HashMap<String, ScopeStat>,
}

// 🌟 [MERGE / ENTRY] 항목 하나의 병합 규칙. absorb(스코프 전체)와 resolve_entry(질의한 항목 하나)가
//    같은 규칙을 쓰도록 항목 타입마다 한 곳에 둡니다.

impl FieldRejectStat {
    pub fn merge_from(&mut self, v: &FieldRejectStat, ring: usize) {
        self.seen += v.seen;
        self.reject_format += v.reject_format;
        self.reject_prejudice += v.reject_prejudice;
        self.reject_enum += v.reject_enum;
        self.reject_self_id += v.reject_self_id;
        self.near_miss += v.near_miss;
        self.assigned += v.assigned;
        self.assign_margin.merge(&v.assign_margin, ring);
    }
}


impl CategoryStat {
    pub fn merge_from(&mut self, v: &CategoryStat, ring: usize) {
        if self.n_fields == 0 { self.n_fields = v.n_fields; }
        self.realized_max.merge(&v.realized_max, ring);
    }
}

impl SpatialStat {
    pub fn merge_from(&mut self, v: &SpatialStat, ring: usize) {
        self.active_ratio.merge(&v.active_ratio, ring);
        self.coverage_loss.merge(&v.coverage_loss, ring);
    }
}

impl ScopeStat {
    /// 🌟 [MERGE] 다른 스코프의 통계를 흡수합니다. (refine_primary 이관용)
    pub fn absorb(&mut self, other: ScopeStat, ring: usize) {
        for (k, v) in other.baseline {
            self.baseline.entry(k).or_insert_with(Welford::default).merge(&v, ring);
        }
        for (k, v) in other.decay {
            self.decay.entry(k).or_insert_with(DecayStat::default).merge_from(&v, ring);
        }
        for (k, v) in other.axis_variance {
            self.axis_variance.entry(k).or_insert_with(Welford::default).merge(&v, ring);
        }
        for (k, v) in other.field {
            self.field.entry(k).or_insert_with(FieldRejectStat::default).merge_from(&v, ring);
        }
        for (k, v) in other.confusion {
            self.confusion.entry(k).or_insert_with(ConfusionStat::default).merge_from(&v, ring);
        }
        for (k, v) in other.category {
            self.category.entry(k).or_insert_with(CategoryStat::default).merge_from(&v, ring);
        }
        for (k, v) in other.spatial {
            self.spatial.entry(k).or_insert_with(SpatialStat::default).merge_from(&v, ring);
        }
        for (k, v) in other.transition {
            *self.transition.entry(k).or_insert(0) += v;
        }
        for (k, v) in other.search_field {
            self.search_field.entry(k).or_insert_with(SearchFieldStat::default).merge_from(&v, ring);
        }
        self.updated_at = chrono::Utc::now().timestamp_millis();
    }
}

static TEAM: Lazy<RwLock<String>> = Lazy::new(|| RwLock::new(String::new()));
static BASES: Lazy<RwLock<HashMap<Ledger, SdsFile>>> = Lazy::new(|| RwLock::new(HashMap::new()));
static RUNS: Lazy<RwLock<HashMap<Ledger, RunBuf>>> = Lazy::new(|| RwLock::new(HashMap::new()));
static DIRTY: Lazy<RwLock<HashMap<Ledger, bool>>> = Lazy::new(|| RwLock::new(HashMap::new()));
static INDEXING_DEPTH: Lazy<RwLock<u32>> = Lazy::new(|| RwLock::new(0));
/// load() 로 디스크의 원장을 바탕에 올렸는지. 올리지 않은 프로세스는 저장하지 않습니다.
static LOADED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// 🌟 [SDS TEAM HOLD] 로그인 전(로컬 기본 팀)으로 부팅했을 때 읽은 실제 팀의 원장 · 보유 현황.
///   판정에 쓰지 않고 파일도 덮어쓰지 않은 채 rebind_team 을 기다립니다. 같은 팀으로 로그인하면 바탕으로 되살리고
///   다른 팀이면 그때 버립니다. 예전에는 load() 가 이 원장을 '팀 불일치' 로 버린 뒤 곧바로 빈 원장으로 덮어써서,
///   로그인한 사용자의 누적 통계가 앱을 다시 켤 때마다 사라졌습니다(부팅은 언제나 로컬 기본 팀으로 load 합니다).
static HELD: Lazy<RwLock<HashMap<Ledger, SdsFile>>> = Lazy::new(|| RwLock::new(HashMap::new()));
static HELD_PRESENCE: Lazy<RwLock<Option<PresenceIndex>>> = Lazy::new(|| RwLock::new(None));
/// 🌟 [SDS RUN RETIRE] report() 가 닫기로 표시한 뒤 저장되기 전에 새 관측이 들어와 새 실행으로 바뀐 실행들.
///   관측은 바뀌는 즉시 원장 바탕에 합쳤고, 실행 파일만 다음 저장에서 씁니다.
static RETIRED: Lazy<RwLock<Vec<(Ledger, RunBuf)>>> = Lazy::new(|| RwLock::new(Vec::new()));

#[derive(Debug, Clone, Default)]
struct RunBuf {
    stamp: String,
    label: String,
    file: String,
    started_ms: i64,
    closing: bool,
    observations: u64,
    scopes: HashMap<String, ScopeStat>,
    /// 라벨이 바뀌기 전 이름들. 그 이름으로 이미 쓴 파일은 다음 저장에서 지웁니다.
    stale_files: Vec<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct RunFile {
    recipe: String,
    team: String,
    ledger: String,
    label: String,
    started_at: i64,
    updated_at: i64,
    observations: u64,
    #[serde(default)]
    scopes: HashMap<String, ScopeStat>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PresenceDoc {
    pub doc_type: String,
    pub fields: Vec<String>,
    pub updated_at: i64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PresenceIndex {
    pub recipe: String,
    pub team: String,
    pub updated_at: i64,
    #[serde(default)]
    pub docs: HashMap<String, PresenceDoc>,
}

static PRESENCE: Lazy<RwLock<PresenceIndex>> = Lazy::new(|| RwLock::new(PresenceIndex::default()));
static PRESENCE_DIRTY: Lazy<RwLock<bool>> = Lazy::new(|| RwLock::new(false));

fn sds_dir() -> std::path::PathBuf {
    logis_schema::paths::get_app_dir().join("score_dynamics")
}

fn legacy_sds_path() -> std::path::PathBuf {
    logis_schema::paths::get_app_dir().join("score_dynamics.json")
}

/// 🌟 [EMBED SPACE] 원장은 임베딩 공간(`score_dynamics/spaces/<space_tag>/`)마다 따로 쌓습니다.
///   보유 현황(presence.json)은 임베딩과 무관해 공간과 상관없이 하나입니다.
fn ledger_root() -> std::path::PathBuf {
    sds_dir().join("spaces").join(logis_schema::embed_space::forward_mode().space_tag())
}

fn ledger_path(l: Ledger) -> std::path::PathBuf {
    ledger_root().join(l.file_name())
}

fn runs_dir(l: Ledger) -> std::path::PathBuf {
    ledger_root().join("runs").join(l.as_str())
}

/// 새 공간(예: `gemma2-distill-768-v1`)의 원장 폴더만 준비합니다.
/// 384d 레거시 코사인 기준선은 등방성 768d 공간과 눈금이 다르므로 복사하지 않고 0에서 새로 관측합니다.
fn seed_space_ledgers() {
    let _ = std::fs::create_dir_all(ledger_root());
}

fn presence_path() -> std::path::PathBuf {
    sds_dir().join("presence.json")
}

fn mark_dirty(l: Ledger) {
    if let Ok(mut d) = DIRTY.write() { d.insert(l, true); }
}

fn is_dirty(l: Ledger) -> bool {
    DIRTY.read().map(|d| *d.get(&l).unwrap_or(&false)).unwrap_or(false)
}

pub struct IndexingGuard;

impl Drop for IndexingGuard {
    fn drop(&mut self) {
        if let Ok(mut d) = INDEXING_DEPTH.write() {
            *d = d.saturating_sub(1);
        }
    }
}

pub fn indexing_guard() -> IndexingGuard {
    if let Ok(mut d) = INDEXING_DEPTH.write() { *d = d.saturating_add(1); }
    IndexingGuard
}

fn indexing_active() -> bool {
    INDEXING_DEPTH.read().map(|d| *d > 0).unwrap_or(false)
}

fn current_ledger() -> Ledger {
    if indexing_active() { return Ledger::Index; }
    match current_track() {
        Some(t) => t.ledger(),
        None => Ledger::Extract,
    }
}

fn ledger_for_axis(axis: &str) -> Ledger {
    let head = axis.split('.').next().unwrap_or("");
    match Track::from_name(head) {
        Some(Track::Index) => Ledger::Index,
        Some(t) => {
            let by_track = t.ledger();
            if indexing_active() && by_track != Ledger::Index {
                return Ledger::Index;
            }
            by_track
        }
        None => match head {
            "indexing" => Ledger::Index,
            "extract" => Ledger::Extract,
            _ => current_ledger(),
        },
    }
}

fn ring_for_key(key: &str) -> usize {
    let head = key.split('|').next().unwrap_or("");
    match Track::from_name(head) {
        Some(t) => t.ring_len(),
        None => 12,
    }
}

fn sanitize_label(raw: &str) -> String {
    let mut out = String::new();
    for ch in raw.trim().chars() {
        if out.chars().count() >= 48 { break; }
        if ch.is_ascii_alphanumeric() || ch == '-' || ch == '_' {
            out.push(ch);
        } else if !out.ends_with('_') {
            out.push('_');
        }
    }
    let t = out.trim_matches('_').to_string();
    if t.is_empty() { "run".to_string() } else { t }
}

fn unique_run_file(l: Ledger, stamp: &str, label: &str) -> String {
    let dir = runs_dir(l);
    let stem = format!("{}_{}", stamp, label);
    let first = format!("{}.json", stem);
    if !dir.join(&first).exists() { return first; }
    for i in 2..1000u32 {
        let c = format!("{}-{}.json", stem, i);
        if !dir.join(&c).exists() { return c; }
    }
    format!("{}-{}.json", stem, chrono::Utc::now().timestamp_millis())
}

fn fresh_run(l: Ledger, label: &str) -> RunBuf {
    let now = chrono::Local::now();
    let stamp = now.format("%Y%m%d-%H%M%S").to_string();
    let file = unique_run_file(l, &stamp, label);
    RunBuf {
        stamp,
        label: label.to_string(),
        file,
        started_ms: now.timestamp_millis(),
        closing: false,
        observations: 0,
        scopes: HashMap::new(),
        stale_files: Vec::new(),
    }
}

/// 이 원장의 열린 실행을 돌려줍니다. 두 번째 값은 report() 가 닫기로 표시했지만 아직 저장(finalize)되지 않아
/// 새 실행으로 바꾼 예전 실행입니다. 호출자는 RUNS 잠금을 놓은 뒤 retire_run 에 넘깁니다
/// (resolve_entry 가 BASES → RUNS 순으로 잠그므로 RUNS 를 쥔 채 BASES 를 잠그면 안 됩니다).
fn open_run<'a>(runs: &'a mut HashMap<Ledger, RunBuf>, l: Ledger, label: &str) -> (&'a mut RunBuf, Option<RunBuf>) {
    let run = runs.entry(l).or_insert_with(|| fresh_run(l, label));
    // 🌟 [SDS RUN RETIRE] 예전에는 닫는 실행을 그 자리에서 새 실행으로 덮어썼습니다. report() 와 flush() 의 finalize
    //    사이에 다른 스레드(백그라운드 색인 등)의 관측이 들어오면 닫는 실행의 관측이 원장에 합쳐지지 못하고 사라졌습니다.
    let retired = if run.closing { Some(std::mem::replace(run, fresh_run(l, label))) } else { None };
    (run, retired)
}

/// open_run 이 바꾼 예전 실행의 관측을 원장 바탕에 합치고, 실행 파일은 다음 저장에서 쓰도록 줄 세웁니다.
fn retire_run(l: Ledger, run: RunBuf) {
    absorb_run_into_base(l, &run.scopes);
    println!(
        "[SDS] 🧾 [RUN RETIRED] {} | 닫는 중이던 '{}' 관측 {}건을 저장 전에 원장에 합쳤습니다. (그 사이 새 관측이 들어와 새 실행을 열었습니다)",
        l.as_str(), run.file, run.observations
    );
    if let Ok(mut q) = RETIRED.write() { q.push((l, run)); }
    mark_dirty(l);
}

fn absorb_run_into_base(l: Ledger, scopes: &HashMap<String, ScopeStat>) {
    let team = TEAM.read().map(|t| t.clone()).unwrap_or_default();
    if let Ok(mut b) = BASES.write() {
        let base = b.entry(l).or_insert_with(|| SdsFile {
            recipe: SDS_RECIPE.to_string(),
            team,
            updated_at: 0,
            scopes: HashMap::new(),
        });
        for (k, v) in scopes.iter() {
            base.scopes.entry(k.clone()).or_insert_with(ScopeStat::default).absorb(v.clone(), ring_for_key(k));
        }
        base.updated_at = chrono::Utc::now().timestamp_millis();
    }
}

/// 실행의 라벨을 바꿉니다. 🌟 [SDS RUN RELABEL] 예전 이름은 stale_files 에 남겨 다음 저장에서 그 파일을 지웁니다.
/// 예전에는 이미 저장된 예전 이름의 파일이 남아, 같은 관측이 두 실행 파일(예: '_search' 와 '_<질의>')에 겹쳐 보였습니다.
fn relabel_run(run: &mut RunBuf, l: Ledger, label: &str) {
    if run.label == label { return; }
    let file = unique_run_file(l, &run.stamp, label);
    let prev = std::mem::replace(&mut run.file, file);
    if !run.stale_files.contains(&prev) { run.stale_files.push(prev); }
    run.label = label.to_string();
}

pub fn set_run_label(label: &str) {
    let l = sanitize_label(label);
    let ledger = current_ledger();
    let mut retired = None;
    if let Ok(mut runs) = RUNS.write() {
        let (run, old) = open_run(&mut runs, ledger, &l);
        retired = old;
        relabel_run(run, ledger, &l);
    }
    if let Some(old) = retired { retire_run(ledger, old); }
}

pub fn run_stamp() -> String {
    let ledger = current_ledger();
    RUNS.read()
        .ok()
        .and_then(|r| r.get(&ledger).map(|x| x.stamp.clone()))
        .unwrap_or_default()
}


fn merged_file(l: Ledger) -> SdsFile {
    let team = TEAM.read().map(|t| t.clone()).unwrap_or_default();
    let mut out = BASES
        .read()
        .ok()
        .and_then(|b| b.get(&l).cloned())
        .unwrap_or_else(|| SdsFile {
            recipe: SDS_RECIPE.to_string(),
            team: team.clone(),
            updated_at: 0,
            scopes: HashMap::new(),
        });
    out.recipe = SDS_RECIPE.to_string();
    out.team = team;
    if let Ok(runs) = RUNS.read() {
        if let Some(run) = runs.get(&l) {
            for (k, v) in run.scopes.iter() {
                out.scopes
                    .entry(k.clone())
                    .or_insert_with(ScopeStat::default)
                    .absorb(v.clone(), ring_for_key(k));
            }
        }
    }
    out.updated_at = chrono::Utc::now().timestamp_millis();
    out
}

pub fn load(team: &str) {
    let _flush_guard = FLUSH_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if let Ok(mut w) = TEAM.write() { *w = team.to_string(); }
    let dir = sds_dir();
    let _ = std::fs::create_dir_all(&dir);
    archive_legacy_ledger(team);
    seed_space_ledgers();

    let mut loaded = 0usize;
    let mut scopes_total = 0usize;
    let mut bases: HashMap<Ledger, SdsFile> = HashMap::new();
    let mut held: HashMap<Ledger, SdsFile> = HashMap::new();
    let local = local_default_team();
    for l in Ledger::all() {
        let path = ledger_path(l);
        let mut fresh = SdsFile {
            recipe: SDS_RECIPE.to_string(),
            team: team.to_string(),
            updated_at: chrono::Utc::now().timestamp_millis(),
            scopes: HashMap::new(),
        };
        if path.exists() {
            match std::fs::read_to_string(&path) {
                Ok(txt) => match serde_json::from_str::<SdsFile>(&txt) {
                    Ok(f) => {
                        if f.recipe != SDS_RECIPE {
                            println!(
                                "[SDS] 🧹 [{}] 레시피 세대 불일치 (저장 '{}' vs 현재 '{}'). 이 원장을 폐기하고 새로 시작합니다.",
                                l.as_str(), f.recipe, SDS_RECIPE
                            );
                        } else {
                            match team_fate(&f.team, team, &local) {
                                TeamFate::Migrate => {
                                    let n = f.scopes.len();
                                    let prev_team = f.team.clone();
                                    fresh = f;
                                    fresh.team = team.to_string();
                                    println!(
                                        "[SDS] 🚚 [TEAM MIGRATE / {}] 로컬 기본 팀 '{}' 의 스코프 {}개를 실제 팀 '{}' 로 이관했습니다.",
                                        l.as_str(), prev_team, n, team
                                    );
                                }
                                TeamFate::Hold => {
                                    println!(
                                        "[SDS] ⏸️ [TEAM HOLD / {}] 저장 원장은 실제 팀 '{}' 의 것(스코프 {}개)입니다. 로그인 전이라 판정에 쓰지 않고 파일도 그대로 둡니다. 같은 팀으로 로그인하면 되살립니다.",
                                        l.as_str(), f.team, f.scopes.len()
                                    );
                                    held.insert(l, f);
                                }
                                TeamFate::Discard => {
                                    println!(
                                        "[SDS] 🧹 [{}] 팀 불일치 (저장 '{}' vs 현재 '{}'). 이 원장을 폐기합니다. (스코프 격리 원칙)",
                                        l.as_str(), f.team, team
                                    );
                                }
                                TeamFate::Keep => {
                                    scopes_total += f.scopes.len();
                                    loaded += 1;
                                    fresh = f;
                                    fresh.team = team.to_string();
                                }
                            }
                        }
                    }
                    Err(e) => println!("[SDS] ⚠️ [{}] 원장 파싱 실패({}). 새로 시작합니다.", l.as_str(), e),
                },
                Err(e) => println!("[SDS] ⚠️ [{}] 원장 읽기 실패({}). 새로 시작합니다.", l.as_str(), e),
            }
        }
        bases.insert(l, fresh);
    }
    if let Ok(mut w) = BASES.write() { *w = bases; }
    if let Ok(mut w) = HELD.write() { *w = held; }
    if let Ok(mut w) = RUNS.write() { w.clear(); }
    if let Ok(mut q) = RETIRED.write() { q.clear(); }
    if let Ok(mut d) = DIRTY.write() { d.clear(); }
    presence_load(team);
    LOADED.store(true, std::sync::atomic::Ordering::Release);

    if loaded == 0 {
        println!("[SDS] 🆕 저장된 원장이 없습니다. 냉간 시작합니다. (현행 판정 그대로)");
    } else {
        println!(
            "[SDS] ✅ 원장 {}종을 불러왔습니다. 스코프 {}개 | 저장 보유 문서 {}건.",
            loaded,
            scopes_total,
            PRESENCE.read().map(|p| p.docs.len()).unwrap_or(0)
        );
    }
    for l in Ledger::all() { mark_dirty(l); }
    flush_locked();
    println!("[SDS] 📍 원장 디렉터리: {}", ledger_root().display());
    println!("[SDS] 📍 실행별 파일: {}", ledger_root().join("runs").join("<종류>").join("<시작시각>_<라벨>.json").display());
}

fn archive_legacy_ledger(team: &str) {
    let legacy = legacy_sds_path();
    if !legacy.exists() { return; }
    let archive_dir = sds_dir().join("legacy");
    let _ = std::fs::create_dir_all(&archive_dir);
    let stamp = chrono::Local::now().format("%Y%m%d-%H%M%S").to_string();
    let target = archive_dir.join(format!("score_dynamics.{}.json", stamp));
    match std::fs::rename(&legacy, &target) {
        Ok(_) => println!(
            "[SDS] 📦 [LEGACY ARCHIVE] 단일 누적 파일을 '{}' 로 보관했습니다. 전처리·인덱싱·검색 관측이 한 스코프에 섞여 있어 새 원장에 합산하지 않습니다. (팀 '{}')",
            target.display(), team
        ),
        Err(e) => println!("[SDS] ⚠️ [LEGACY ARCHIVE] 단일 누적 파일 보관 실패({}). 그대로 두고 진행합니다.", e),
    }
}

fn presence_load(team: &str) {
    let path = presence_path();
    let mut fresh = PresenceIndex {
        recipe: SDS_RECIPE.to_string(),
        team: team.to_string(),
        updated_at: chrono::Utc::now().timestamp_millis(),
        docs: HashMap::new(),
    };
    let mut held: Option<PresenceIndex> = None;
    if path.exists() {
        if let Ok(txt) = std::fs::read_to_string(&path) {
            if let Ok(p) = serde_json::from_str::<PresenceIndex>(&txt) {
                let fate = team_fate(&p.team, team, &local_default_team());
                if p.recipe != SDS_RECIPE || fate == TeamFate::Discard {
                    println!("[SDS] 🧹 [PRESENCE] 세대 또는 팀 불일치로 저장 보유 현황을 새로 시작합니다.");
                } else if fate == TeamFate::Hold {
                    println!(
                        "[SDS] ⏸️ [PRESENCE HOLD] 저장 보유 현황 {}건은 실제 팀의 것입니다. 로그인 전이라 쓰지 않고 파일도 그대로 둡니다.",
                        p.docs.len()
                    );
                    held = Some(p);
                } else {
                    fresh = p;
                    fresh.team = team.to_string();
                }
            }
        }
    }
    let holding = held.is_some();
    if let Ok(mut w) = HELD_PRESENCE.write() { *w = held; }
    if let Ok(mut w) = PRESENCE.write() { *w = fresh; }
    // 보류 중이면 파일을 다시 쓰지 않습니다(빈 현황으로 실제 팀의 파일을 덮지 않도록).
    if let Ok(mut d) = PRESENCE_DIRTY.write() { *d = !holding; }
}

pub fn presence_record(doc_type: &str, id: &str, fields: &[String]) {
    let t = doc_type.trim().to_lowercase();
    let key = id.trim().to_string();
    if t.is_empty() || key.is_empty() { return; }
    let mut sorted: Vec<String> = Vec::with_capacity(fields.len());
    for f in fields.iter() {
        let n = f.trim().to_string();
        if n.is_empty() { continue; }
        if !sorted.iter().any(|x| *x == n) { sorted.push(n); }
    }
    sorted.sort();
    let now = chrono::Utc::now().timestamp_millis();
    let changed = match PRESENCE.write() {
        Ok(mut p) => {
            let prev = p.docs.insert(
                key,
                PresenceDoc { doc_type: t, fields: sorted.clone(), updated_at: now },
            );
            match prev {
                Some(old) => old.fields != sorted,
                None => true,
            }
        }
        Err(_) => false,
    };
    if changed {
        if let Ok(mut d) = PRESENCE_DIRTY.write() { *d = true; }
    }
}

pub fn presence_forget(id: &str) {
    let key = id.trim();
    if key.is_empty() { return; }
    let removed = PRESENCE.write().map(|mut p| p.docs.remove(key).is_some()).unwrap_or(false);
    if removed {
        if let Ok(mut d) = PRESENCE_DIRTY.write() { *d = true; }
    }
}

fn presence_flush() {
    let dirty = PRESENCE_DIRTY.read().map(|d| *d).unwrap_or(false);
    if !dirty { return; }
    // 🌟 [SDS TEAM HOLD] 실제 팀의 보유 현황을 보류하는 동안(로그인 전)은 파일을 덮어쓰지 않습니다.
    //    그동안의 기록은 메모리에 남아 rebind_team 에서 합쳐진 뒤 저장됩니다.
    if HELD_PRESENCE.read().map(|h| h.is_some()).unwrap_or(false) { return; }
    let snapshot = match PRESENCE.read() { Ok(p) => p.clone(), Err(_) => return };
    let mut snapshot = snapshot;
    snapshot.recipe = SDS_RECIPE.to_string();
    snapshot.updated_at = chrono::Utc::now().timestamp_millis();
    let txt = match serde_json::to_string_pretty(&snapshot) { Ok(t) => t, Err(_) => return };
    let path = presence_path();
    if let Some(dir) = path.parent() { let _ = std::fs::create_dir_all(dir); }
    if write_atomic(&path, txt.as_bytes()).is_ok() {
        if let Ok(mut d) = PRESENCE_DIRTY.write() { *d = false; }
    }
}

/// 🌟 [SDS ATOMIC WRITE] 임시 파일에 다 쓴 뒤 이름을 바꿔 원장을 교체합니다.
///   자동 저장이 백그라운드로 옮겨 가면서 앱 종료와 쓰기가 겹칠 수 있습니다. 덮어쓰기 도중 끊기면
///   원장이 잘린 JSON 이 되고, 다음 load 가 '원장 파싱 실패 → 새로 시작' 으로 누적 통계 전체를 버립니다.
///   이름 바꾸기가 실패하면(다른 프로세스가 파일을 연 경우 등) 예전처럼 직접 씁니다.
fn write_atomic(path: &std::path::Path, bytes: &[u8]) -> std::io::Result<()> {
    let mut tmp = path.as_os_str().to_owned();
    tmp.push(".tmp");
    let tmp = std::path::PathBuf::from(tmp);
    match std::fs::write(&tmp, bytes).and_then(|_| std::fs::rename(&tmp, path)) {
        Ok(()) => Ok(()),
        Err(_) => {
            let _ = std::fs::remove_file(&tmp);
            std::fs::write(path, bytes)
        }
    }
}

fn local_default_team() -> String {
    logis_schema::hash::hash_id("0x0000000000000000000000000000000000000000")
}

/// 저장된 원장 · 보유 현황의 팀(stored)을 지금 팀(current)에서 어떻게 다룰지.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TeamFate {
    /// 같은 팀이거나 어느 한쪽 팀을 모름 — 그대로 씁니다.
    Keep,
    /// 로그인 전 로컬 기본 팀에서 쌓인 것 — 지금 팀으로 이관합니다.
    Migrate,
    /// 지금이 로그인 전(로컬 기본 팀)인데 저장본은 실제 팀의 것 — 쓰지도 덮지도 않고 rebind_team 을 기다립니다.
    Hold,
    /// 다른 실제 팀의 것 — 버립니다(스코프 격리 원칙).
    Discard,
}

fn team_fate(stored: &str, current: &str, local: &str) -> TeamFate {
    if current.is_empty() || stored.is_empty() || stored == current {
        TeamFate::Keep
    } else if stored == local {
        TeamFate::Migrate
    } else if current == local {
        TeamFate::Hold
    } else {
        TeamFate::Discard
    }
}

pub fn rebind_team(team: &str) {
    let prev = TEAM.read().map(|t| t.clone()).unwrap_or_default();
    if prev.is_empty() || prev == team {
        if let Ok(mut w) = TEAM.write() { *w = team.to_string(); }
        if let Ok(mut b) = BASES.write() {
            for f in b.values_mut() { f.team = team.to_string(); }
        }
        if let Ok(mut p) = PRESENCE.write() { p.team = team.to_string(); }
        return;
    }
    let local = local_default_team();
    if prev == local {
        // 보류를 풀고 다시 저장하기까지 백그라운드 저장이 끼어들지 않게 한 번에 잠급니다.
        // (끼어들면 보류가 풀린 뒤 · 되살리기 전의 바탕으로 실제 팀의 원장 파일을 덮어씁니다)
        let _flush_guard = FLUSH_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let held = HELD.write().map(|mut h| std::mem::take(&mut *h)).unwrap_or_default();
        let held_presence = HELD_PRESENCE.write().ok().and_then(|mut h| h.take());
        let scopes: usize = BASES.read().map(|b| b.values().map(|f| f.scopes.len()).sum()).unwrap_or(0);
        let docs = PRESENCE.read().map(|p| p.docs.len()).unwrap_or(0);
        let (mut restored, mut dropped) = (0usize, 0usize);
        if let Ok(mut b) = BASES.write() {
            for (l, h) in held {
                // 🌟 [SDS TEAM HOLD] 부팅 때 보류한 원장이 이 팀의 것이면 바탕으로 되살리고, 로그인 전에 쌓인
                //    관측(지금 바탕)을 그 위에 합칩니다. 다른 팀의 것이면 버립니다.
                if team_fate(&h.team, team, &local) != TeamFate::Keep {
                    dropped += h.scopes.len();
                    continue;
                }
                restored += h.scopes.len();
                let mut base = h;
                if let Some(cur) = b.remove(&l) {
                    for (k, v) in cur.scopes {
                        let ring = ring_for_key(&k);
                        base.scopes.entry(k).or_insert_with(ScopeStat::default).absorb(v, ring);
                    }
                }
                b.insert(l, base);
            }
            for f in b.values_mut() { f.team = team.to_string(); }
        }
        let mut docs_restored = 0usize;
        if let Ok(mut p) = PRESENCE.write() {
            if let Some(h) = held_presence.filter(|h| team_fate(&h.team, team, &local) == TeamFate::Keep) {
                docs_restored = h.docs.len();
                let newer = std::mem::take(&mut p.docs);
                p.docs = h.docs;
                p.docs.extend(newer);
            }
            p.team = team.to_string();
        }
        if let Ok(mut w) = TEAM.write() { *w = team.to_string(); }
        for l in Ledger::all() { mark_dirty(l); }
        if let Ok(mut d) = PRESENCE_DIRTY.write() { *d = true; }
        flush_locked();
        println!(
            "[SDS] 🚚 [TEAM MIGRATE] 로컬 기본 팀의 스코프 {}개 · 저장 보유 문서 {}건을 실제 팀 '{}' 로 이관했습니다. (부팅 때 보류한 이 팀의 스코프 {}개 · 보유 문서 {}건을 되살림, 다른 팀 것 {}개 폐기)",
            scopes, docs, team, restored, docs_restored, dropped
        );
        return;
    }
    println!("[SDS] 🔄 팀 전환 감지. 이전 팀 통계를 폐기하고 새 팀으로 재바인딩합니다.");
    purge();
    load(team);
}

/// 원장·실행 파일을 지금 저장합니다. 진행 중인 백그라운드 저장이 있으면 끝날 때까지 기다립니다.
pub fn flush() {
    let _flush_guard = FLUSH_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    flush_locked();
}

fn flush_locked() {
    // 단위 테스트(cfg(test))는 사용자 앱 데이터 폴더의 원장을 쓰지 않습니다. 테스트 프로세스는 load() 를 거치지 않아
    // 원장 바탕이 비어 있으므로, 여기서 쓰면 누적된 원장을 테스트 관측만으로 덮어씁니다.
    // (crate 로 나눈 뒤 cfg!(test) 는 이 crate 의 단위 시험에만 참입니다. 앱 · 다른 crate 의 시험은 아래 LOAD GUARD 가 막습니다.)
    if cfg!(test) {
        return;
    }
    // 🌟 [SDS LOAD GUARD] load() 를 거치지 않은 프로세스의 관측은 저장하지 않습니다.
    //    통합 테스트(tests/it)는 cfg(test) 가 아니어서 위 가드를 지나가고, 바탕이 빈 채로 저장하면 원장이 그 프로세스의
    //    관측만으로 덮입니다. 2026-10-14 실제로 extract.json 의 trading · commerce 스코프가 이렇게 사라졌습니다.
    if !LOADED.load(std::sync::atomic::Ordering::Acquire) {
        return;
    }
    presence_flush();
    let retired: Vec<(Ledger, RunBuf)> = RETIRED.write().map(|mut q| std::mem::take(&mut *q)).unwrap_or_default();
    let open: Vec<Ledger> = RUNS.read().map(|r| r.keys().cloned().collect()).unwrap_or_default();
    let held: Vec<Ledger> = HELD.read().map(|h| h.keys().cloned().collect()).unwrap_or_default();
    let mut targets: Vec<Ledger> = Vec::new();
    for l in Ledger::all() {
        if is_dirty(l) || open.contains(&l) || retired.iter().any(|(r, _)| *r == l) { targets.push(l); }
    }
    if targets.is_empty() {
        println!("[SDS] ⏭️ 새 관측이 없어 저장을 건너뜁니다. (열린 실행 0건)");
        return;
    }

    let team = TEAM.read().map(|t| t.clone()).unwrap_or_default();
    let mut finalize: Vec<Ledger> = Vec::new();
    let mut lines: Vec<String> = Vec::new();

    for (l, run) in retired.iter() {
        if let Some(line) = write_run_file(*l, run, &team) { lines.push(line); }
    }

    for l in targets {
        let run_meta = RUNS.read().ok().and_then(|r| r.get(&l).cloned());
        if let Some(run) = run_meta.as_ref() {
            if let Some(line) = write_run_file(l, run, &team) { lines.push(line); }
            if run.closing { finalize.push(l); }
        }
        if held.contains(&l) {
            // 🌟 [SDS TEAM HOLD] 로그인 전에는 실제 팀의 원장 파일을 덮어쓰지 않습니다(실행 파일만 씁니다).
            lines.push(format!("{}.json=보류(로그인 대기)", l.as_str()));
            continue;
        }

        let snapshot = merged_file(l);
        let mut txt = match serde_json::to_string_pretty(&snapshot) { Ok(t) => t, Err(_) => continue };
        const CAP_BYTES: usize = 2 * 1024 * 1024;
        if txt.len() > CAP_BYTES {
            let mut keys: Vec<(String, u64, i64)> = snapshot
                .scopes
                .iter()
                .map(|(k, v)| {
                    let obs: u64 = v.baseline.values().map(|w| w.n).sum::<u64>()
                        + v.field.values().map(|f| f.seen).sum::<u64>();
                    (k.clone(), obs, v.updated_at)
                })
                .collect();
            keys.sort_by(|a, b| a.1.cmp(&b.1).then(a.2.cmp(&b.2)));
            let mut trimmed = snapshot.clone();
            for (k, _, _) in keys {
                if txt.len() <= CAP_BYTES { break; }
                trimmed.scopes.remove(&k);
                txt = serde_json::to_string_pretty(&trimmed).unwrap_or(txt);
            }
            println!("[SDS] ✂️ [{}] 상한 초과로 저관측 스코프를 절삭했습니다. (잔존 {}개)", l.as_str(), trimmed.scopes.len());
        }

        let path = ledger_path(l);
        if let Some(dir) = path.parent() { let _ = std::fs::create_dir_all(dir); }
        match write_atomic(&path, txt.as_bytes()) {
            Ok(_) => {
                if let Ok(mut d) = DIRTY.write() { d.insert(l, false); }
                lines.push(format!("{}.json={}바이트", l.as_str(), txt.len()));
            }
            Err(e) => println!("[SDS] ⚠️ [{}] 원장 저장 실패: {}", l.as_str(), e),
        }
    }

    for l in finalize {
        // 저장하는 사이 새 관측이 닫는 실행을 바꿨다면(open_run → retire_run) 그 실행은 이미 바탕에 합쳐졌고,
        // 지금 자리의 실행은 새로 열린 것이라 닫지 않습니다.
        let run = RUNS
            .write()
            .ok()
            .and_then(|mut r| if r.get(&l).map_or(false, |x| x.closing) { r.remove(&l) } else { None });
        if let Some(run) = run {
            if let Ok(mut b) = BASES.write() {
                let base = b.entry(l).or_insert_with(|| SdsFile {
                    recipe: SDS_RECIPE.to_string(),
                    team: team.clone(),
                    updated_at: 0,
                    scopes: HashMap::new(),
                });
                for (k, v) in run.scopes.into_iter() {
                    let ring = ring_for_key(&k);
                    base.scopes.entry(k).or_insert_with(ScopeStat::default).absorb(v, ring);
                }
                base.updated_at = chrono::Utc::now().timestamp_millis();
            }
            println!(
                "[SDS] 🧾 [RUN CLOSED] {} | '{}' 관측 {}건을 원장에 합산했습니다. 다음 관측부터 새 실행 파일이 만들어집니다.",
                l.as_str(), run.file, run.observations
            );
        }
    }

    if let Ok(mut t) = WRITE_TICK.write() { *t = 0; }
    if !lines.is_empty() {
        println!("[SDS] 💾 저장 완료: {}", lines.join(" | "));
    }
}

/// 실행 파일 하나를 씁니다. 라벨이 바뀌며 남은 예전 이름의 파일(stale_files)은 지웁니다.
fn write_run_file(l: Ledger, run: &RunBuf, team: &str) -> Option<String> {
    let rf = RunFile {
        recipe: SDS_RECIPE.to_string(),
        team: team.to_string(),
        ledger: l.as_str().to_string(),
        label: run.label.clone(),
        started_at: run.started_ms,
        updated_at: chrono::Utc::now().timestamp_millis(),
        observations: run.observations,
        scopes: run.scopes.clone(),
    };
    let txt = serde_json::to_string_pretty(&rf).ok()?;
    let dir = runs_dir(l);
    let _ = std::fs::create_dir_all(&dir);
    match write_atomic(&dir.join(&run.file), txt.as_bytes()) {
        Ok(_) => {
            for stale in run.stale_files.iter().filter(|s| **s != run.file) {
                let _ = std::fs::remove_file(dir.join(stale));
            }
            Some(format!("{}={}건→{}", l.as_str(), run.observations, run.file))
        }
        Err(e) => {
            println!("[SDS] ⚠️ [{}] 실행 파일 저장 실패: {}", l.as_str(), e);
            None
        }
    }
}

pub fn purge() {
    let _flush_guard = FLUSH_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let team = TEAM.read().map(|t| t.clone()).unwrap_or_default();
    if let Ok(mut b) = BASES.write() { b.clear(); }
    if let Ok(mut h) = HELD.write() { h.clear(); }
    if let Ok(mut h) = HELD_PRESENCE.write() { *h = None; }
    if let Ok(mut r) = RUNS.write() { r.clear(); }
    if let Ok(mut q) = RETIRED.write() { q.clear(); }
    if let Ok(mut d) = DIRTY.write() { d.clear(); }
    if let Ok(mut p) = PRESENCE.write() {
        *p = PresenceIndex {
            recipe: SDS_RECIPE.to_string(),
            team: team.clone(),
            updated_at: chrono::Utc::now().timestamp_millis(),
            docs: HashMap::new(),
        };
    }
    if let Ok(mut d) = PRESENCE_DIRTY.write() { *d = false; }
    let _ = std::fs::remove_dir_all(sds_dir());
    let _ = std::fs::remove_file(legacy_sds_path());
    println!("[SDS] 🗑️ 점수 동역학 원장·실행 파일·저장 보유 현황을 전량 삭제했습니다. 판정은 즉시 현행 상수로 복귀합니다.");
}

fn with_scope_mut<F: FnOnce(&mut ScopeStat, usize)>(f: F) {
    with_scope_mut_in(current_ledger(), f);
}

fn with_scope_mut_in<F: FnOnce(&mut ScopeStat, usize)>(ledger: Ledger, f: F) {
    let (key, ring) = effective_scope_key();
    let mut retired = None;
    if let Ok(mut runs) = RUNS.write() {
        let (run, old) = open_run(&mut runs, ledger, ledger.as_str());
        retired = old;
        run.observations = run.observations.saturating_add(1);
        let e = run.scopes.entry(key).or_insert_with(ScopeStat::default);
        f(e, ring);
        e.updated_at = chrono::Utc::now().timestamp_millis();
    }
    if let Some(old) = retired { retire_run(ledger, old); }
    mark_dirty(ledger);
    bump_and_maybe_flush();
}

static WRITE_TICK: Lazy<RwLock<u32>> = Lazy::new(|| RwLock::new(0));
static LAST_FLUSH: Lazy<RwLock<Option<std::time::Instant>>> = Lazy::new(|| RwLock::new(None));
const AUTO_FLUSH_EVERY: u32 = 8;
const AUTO_FLUSH_MIN_GAP_MS: u128 = 5_000;

// 🌟 [SDS ASYNC FLUSH] 자동 저장을 관측 경로 밖(백그라운드 스레드)으로 옮깁니다.
//
//  ── 무엇이 문제였나 ──
//   자동 저장은 관측을 기록한 스레드에서 그대로 실행되었습니다. 저장 한 번이
//   원장 전체 복제(merged_file) + pretty JSON 직렬화 2회 + 파일 쓰기 2회라, 쌍 라우팅 · 히트맵처럼
//   관측이 몰리는 구간에서 5초마다 판정 루프가 디스크를 기다렸습니다(원장이 클수록 길어집니다).
//
//  ── 해결 ──
//   관측 경로는 '저장 필요' 만 표시하고 저장은 백그라운드 스레드가 합니다. 이미 저장이 진행 중이면
//   새로 띄우지 않고 합칩니다(그 사이 관측은 다음 저장에 실립니다).
//   수동 flush · load · purge 는 FLUSH_LOCK 으로 백그라운드 저장과 직렬화되므로,
//   작업 끝의 flush 는 진행 중인 백그라운드 저장이 끝난 뒤 최신 상태를 씁니다.
static FLUSH_LOCK: Lazy<std::sync::Mutex<()>> = Lazy::new(|| std::sync::Mutex::new(()));
static FLUSH_PENDING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

fn flush_in_background() {
    use std::sync::atomic::Ordering;
    if FLUSH_PENDING.swap(true, Ordering::AcqRel) {
        return;
    }
    let spawned = std::thread::Builder::new()
        .name("sds-flush".to_string())
        .spawn(|| {
            flush();
            FLUSH_PENDING.store(false, Ordering::Release);
        });
    if spawned.is_err() {
        // 스레드를 못 띄우면 예전처럼 이 자리에서 저장합니다.
        flush();
        FLUSH_PENDING.store(false, Ordering::Release);
    }
}

fn bump_and_maybe_flush() {
    let tick_ok = match WRITE_TICK.write() {
        Ok(mut t) => {
            *t = t.saturating_add(1);
            *t >= AUTO_FLUSH_EVERY
        }
        Err(_) => false,
    };
    if !tick_ok { return; }

    let time_ok = match LAST_FLUSH.read() {
        Ok(g) => match *g {
            Some(inst) => inst.elapsed().as_millis() >= AUTO_FLUSH_MIN_GAP_MS,
            None => true,
        },
        Err(_) => false,
    };
    if !time_ok { return; }

    if let Ok(mut g) = LAST_FLUSH.write() { *g = Some(std::time::Instant::now()); }
    flush_in_background();
}

// =====================================================================
// 🌟 [SSR] 관측 기록 API
// ---------------------------------------------------------------------
//  전부 반환값이 없고 실패해도 조용히 무시합니다.
//  계측이 판정을 방해하면 안 되기 때문입니다.
// =====================================================================

/// 축 베이스라인. TITLE FLOOR, 잡음대, pooled σ, net 표준편차 등.
pub fn record_baseline(axis: &str, value: f32) {
    if !value.is_finite() { return; }
    with_scope_mut_in(ledger_for_axis(axis), |s, ring| {
        s.baseline
            .entry(axis.to_string())
            .or_insert_with(Welford::default)
            .push(value as f64, ring);
    });
}

/// 순위 감쇠 곡선. 후보 점수 배열 전체를 넘기면 형상만 압축해 저장합니다.
pub fn record_decay(axis: &str, scores: &[f32]) {
    let shape = match decay_shape(scores) { Some(s) => s, None => return };
    let ledger = ledger_for_axis(axis);
    with_scope_mut_in(ledger, |s, ring| {
        let d = s.decay.entry(axis.to_string()).or_insert_with(DecayStat::default);
        d.margin.push(shape.margin, ring);
        d.top_gap_ratio.push(shape.top_gap_ratio, ring);
        d.tail_flatness.push(shape.tail_flatness, ring);
        d.entropy_norm.push(shape.entropy_norm, ring);
        d.positive_ratio.push(shape.positive_ratio, ring);
    });
    let var = {
        let v: Vec<f64> = scores.iter().filter(|x| x.is_finite()).map(|x| *x as f64).collect();
        if v.len() < 2 { 0.0 } else {
            let m = v.iter().sum::<f64>() / (v.len() as f64);
            v.iter().map(|x| (x - m).powi(2)).sum::<f64>() / ((v.len() - 1) as f64)
        }
    };
    if var > 0.0 {
        with_scope_mut_in(ledger, |s, ring| {
            s.axis_variance
                .entry(axis.to_string())
                .or_insert_with(Welford::default)
                .push(var, ring);
        });
    }
}

#[derive(Debug, Clone, Copy)]
pub enum GateKind {
    Format,
    Prejudice,
    Enum,
    SelfId,
}

/// 필드가 후보로 검토되었음을 기록합니다.
pub fn record_field_seen(field: &str) {
    with_scope_mut(|s, _| {
        s.field.entry(field.to_string()).or_insert_with(FieldRejectStat::default).seen += 1;
    });
}

/// 게이트 거절. 학습형 prejudice(Phase 2)의 유일한 입력입니다.
///
/// ⚠️ 이 신호가 중요한 이유: 게이트 거절률은 '판정 결과' 가 아니라
///    '판정과 독립된 형식·구조 사실' 입니다. 판정 결과를 학습하면
///    자기강화 피드백(R1)에 걸리지만, 거절률은 그 위험이 없습니다.
pub fn record_field_reject(field: &str, kind: GateKind) {
    with_scope_mut(|s, _| {
        let e = s.field.entry(field.to_string()).or_insert_with(FieldRejectStat::default);
        match kind {
            GateKind::Format => e.reject_format += 1,
            GateKind::Prejudice => e.reject_prejudice += 1,
            GateKind::Enum => e.reject_enum += 1,
            GateKind::SelfId => e.reject_self_id += 1,
        }
    });
}

/// 필드 확정. 마진 분포를 함께 남겨 적응형 마진(Phase 1)의 기준선으로 씁니다.
pub fn record_field_assigned(field: &str, margin: f32) {
    with_scope_mut(|s, ring| {
        let e = s.field.entry(field.to_string()).or_insert_with(FieldRejectStat::default);
        e.assigned += 1;
        if margin.is_finite() && margin != 0.0 {
            e.assign_margin.push(margin as f64, ring);
        }
    });
}

pub fn record_near_miss(field: &str) {
    with_scope_mut(|s, _| {
        s.field.entry(field.to_string()).or_insert_with(FieldRejectStat::default).near_miss += 1;
    });
}

/// 혼동 쌍. 값은 저장하지 않고 필드명만 남깁니다(프라이버시 정책).
pub fn record_confusion(winner: &str, loser: &str, margin: f32) {
    if winner.is_empty() || loser.is_empty() || winner == loser { return; }
    // 키 순서를 사전순으로 고정해 (A,B) 와 (B,A) 가 같은 레코드를 쓰게 합니다.
    let (a, b, winner_is_a) = if winner <= loser {
        (winner.to_string(), loser.to_string(), true)
    } else {
        (loser.to_string(), winner.to_string(), false)
    };
    let key = format!("{}|{}", a, b);
    with_scope_mut(|s, ring| {
        let e = s.confusion.entry(key).or_insert_with(ConfusionStat::default);
        e.ties += 1;
        if winner_is_a { e.a_wins += 1; } else { e.b_wins += 1; }
        if margin.is_finite() { e.margin.push(margin as f64, ring); }
    });
}

pub fn record_confusion_tie(a: &str, b: &str, margin: f32) {
    if a.is_empty() || b.is_empty() || a == b {
        return;
    }
    let key = if a <= b { format!("{}|{}", a, b) } else { format!("{}|{}", b, a) };
    with_scope_mut(|s, ring| {
        let e = s.confusion.entry(key).or_insert_with(ConfusionStat::default);
        e.ties += 1;
        if margin.is_finite() {
            e.margin.push(margin as f64, ring);
        }
    });
}

/// 카테고리 실현 최댓값. CATEGORY-NEUTRAL 의 N_eff 캘리브레이션(Phase 2) 입력.
pub fn record_category_max(category: &str, n_fields: usize, realized_max: f32) {
    if !realized_max.is_finite() { return; }
    with_scope_mut(|s, ring| {
        let e = s.category.entry(category.to_string()).or_insert_with(CategoryStat::default);
        e.n_fields = n_fields as u64;
        e.realized_max.push(realized_max as f64, ring);
    });
}

/// 비전 히트맵 확산도. V-1 공간 잔차화(Phase 1)의 판정 기준선.
pub fn record_spatial(category: &str, active: usize, total: usize) {
    if total == 0 { return; }
    let ratio = active as f64 / total as f64;
    with_scope_mut(|s, ring| {
        s.spatial
            .entry(category.to_string())
            .or_insert_with(SpatialStat::default)
            .active_ratio
            .push(ratio, ring);
    });
}

/// 크롭 커버리지 손실률. V-2(Phase 2) 입력.
pub fn record_coverage_loss(category: &str, lost_ratio: f32) {
    if !lost_ratio.is_finite() { return; }
    with_scope_mut(|s, ring| {
        s.spatial
            .entry(category.to_string())
            .or_insert_with(SpatialStat::default)
            .coverage_loss
            .push(lost_ratio as f64, ring);
    });
}

/// analytic 도메인 전이 기록 ("from>to").
pub fn record_transition(from: &str, to: &str) {
    let f = from.trim();
    let t = to.trim();
    if f.is_empty() || t.is_empty() { return; }
    let key = format!("{}>{}", f, t);
    with_scope_mut(|s, _| {
        *s.transition.entry(key).or_insert(0) += 1;
    });
}


/// 🌟 [SDS RESOLVE / ENTRY] 질의한 항목 하나만 병합해서 읽습니다.
///
///  ── 무엇이 문제였나 ──
///   예전 resolve 는 스코프 키(세부 → 서식 → 트랙 → unscoped)마다 merged_scope 로
///   원장 스코프와 실행 중 스코프를 '통째로' 복제·병합한 뒤 항목 하나만 읽었습니다.
///   스코프에는 축 수백 개의 Welford(링 포함)와 필드·혼동 사전이 들어 있어, 쌍마다 혼동 사전
///   (confusion_winner)이나 적응 기준선(adaptive_baseline)을 물을 때마다 스코프 전체가 최대 4번
///   복제되었습니다. 관측이 쌓일수록 질의 한 번이 무거워지는 구조입니다.
///
///  ── 해결 ──
///   absorb 는 항목끼리 독립으로 병합하므로(같은 merge 규칙), 질의한 항목만 그 규칙으로 병합하면
///   결과가 같습니다. 두 쪽 중 한쪽에만 있으면 복제 없이 그 항목을 그대로 읽습니다.
///   (한쪽에만 있는 항목은 absorb 에서 기본값에 병합되어 그 항목 그대로가 되므로 같은 값입니다)
fn resolve_entry<E, T, G, M, P>(get: G, merge: M, pick: P) -> Option<T>
where
    E: Clone,
    G: Fn(&ScopeStat) -> Option<&E>,
    M: Fn(&mut E, &E, usize),
    P: Fn(&E) -> Option<(T, u64)>,
{
    let scope = current_scope()?;
    let track = current_track()?;
    let ledger = current_ledger();
    let (m2, m1, mg) = track.min_obs();
    let bases = BASES.read().ok()?;
    let runs = RUNS.read().ok()?;
    for (key, need) in [
        (scope.key_secondary(), m2),
        (scope.key_primary(), m1),
        (scope.key_global(), mg),
        ("unscoped||".to_string(), mg.max(m1)),
    ] {
        if need == 0 { continue; }
        let base = bases.get(&ledger).and_then(|f| f.scopes.get(&key)).and_then(|s| get(s));
        let run = runs.get(&ledger).and_then(|r| r.scopes.get(&key)).and_then(|s| get(s));
        let picked = match (base, run) {
            (Some(b), Some(r)) => {
                let mut m = b.clone();
                merge(&mut m, r, ring_for_key(&key));
                pick(&m)
            }
            (Some(e), None) | (None, Some(e)) => pick(e),
            (None, None) => None,
        };
        if let Some((val, n)) = picked {
            if n >= need { return Some(val); }
        }
    }
    None
}

/// 적응형 베이스라인. (평균, 표준편차) 를 돌려줍니다.
/// TITLE FLOOR / 잡음대 / dedup_floor 를 대체할 때 씁니다(Phase 1).
pub fn adaptive_baseline(axis: &str) -> Option<(f32, f32)> {
    resolve_entry(
        |st| st.baseline.get(axis),
        Welford::merge,
        |w| Some(((w.mean as f32, w.sd() as f32), w.n)),
    )
}

pub fn adaptive_baseline_n(axis: &str) -> Option<(f32, f32, u64)> {
    resolve_entry(
        |st| st.baseline.get(axis),
        Welford::merge,
        |w| Some(((w.mean as f32, w.sd() as f32, w.n), w.n)),
    )
}

/// 🌟 [SDS BAND / UPPER] 축 분포의 위쪽 경계: 평균 + k·σ. 표본이 트랙 하한에 못 미치면 None (상수 대신 이 스코프의 평소 띠).
pub fn adaptive_upper_bound(axis: &str, k: f32) -> Option<f32> {
    adaptive_baseline(axis).map(|(m, sd)| m + k * sd)
}

/// 콜드 스타트 구간(n < min_obs, 최소 n >= 2)에서도 NIG-Student-t(q=0.99865) 예측 상한을 반환합니다.
/// 표본이 트랙 하한 이상이면 [`adaptive_upper_bound`] 와 동일합니다.
pub fn adaptive_upper_bound_cold_start(axis: &str, k: f32) -> Option<f32> {
    if let Some(v) = adaptive_upper_bound(axis, k) {
        return Some(v);
    }
    let scope = current_scope()?;
    let bases = BASES.read().ok()?;
    let runs = RUNS.read().ok()?;
    let ledger = current_track()?.ledger();
    for key in [
        scope.key_secondary(),
        scope.key_primary(),
        scope.key_global(),
        "unscoped||".to_string(),
    ] {
        let base = bases.get(&ledger).and_then(|f| f.scopes.get(&key)).and_then(|s| s.baseline.get(axis));
        let run = runs.get(&ledger).and_then(|r| r.scopes.get(&key)).and_then(|s| s.baseline.get(axis));
        let merged = match (base, run) {
            (Some(b), Some(r)) => {
                let mut m = b.clone();
                m.merge(r, ring_for_key(&key));
                Some(m)
            }
            (Some(e), None) | (None, Some(e)) => Some(e.clone()),
            (None, None) => None,
        };
        if let Some(w) = merged {
            if w.n >= 2 {
                let df = (w.n - 1) as usize;
                // One-sided Student-t quantile at q = 0.99865 (matching Φ(3.0))
                let t_q: f32 = match df {
                    1 => 235.8,
                    2 => 19.21,
                    3 => 9.22,
                    4 => 6.62,
                    5 => 5.51,
                    6 => 4.90,
                    7 => 4.53,
                    8 => 4.28,
                    9 => 4.09,
                    10..=12 => 3.85,
                    13..=16 => 3.58,
                    17..=24 => 3.35,
                    _ => k.max(3.0),
                };
                let scale = t_q.max(k);
                let pred_sd = (w.sd() as f32).max(1e-3) * (1.0f32 + 1.0f32 / (w.n as f32)).sqrt();
                return Some(w.mean as f32 + scale * pred_sd);
            }
        }
    }
    None
}

pub fn adaptive_recent(axis: &str) -> Option<(f32, f32, u64)> {
    resolve_entry(
        |st| st.baseline.get(axis),
        Welford::merge,
        |w| Some(((w.recent_mean() as f32, w.mean as f32, w.n), w.n)),
    )
}

/// 축 신뢰도. 역분산 융합의 가중치로 씁니다(Phase 1).
/// 분산이 작을수록(변별력 없음) 낮은 값을 돌려줍니다.
pub fn axis_confidence(axis: &str) -> Option<f32> {
    resolve_entry(
        |st| st.axis_variance.get(axis),
        Welford::merge,
        |w| {
            let v = w.mean.max(1e-9);
            Some(((1.0 / v) as f32, w.n))
        },
    )
}

/// 이 축의 통상 감쇠 형상. 적응형 마진 판정의 기준선입니다(Phase 1).
/// (평탄도 평균, 평탄도 표준편차, 마진 평균, 마진 표준편차)
pub fn decay_baseline(axis: &str) -> Option<(f32, f32, f32, f32)> {
    resolve_entry(
        |st| st.decay.get(axis),
        DecayStat::merge_from,
        |d| {
            Some((
                (
                    d.tail_flatness.mean as f32,
                    d.tail_flatness.sd() as f32,
                    d.margin.mean as f32,
                    d.margin.sd() as f32,
                ),
                d.margin.n,
            ))
        },
    )
}

/// 학습형 특이도. prejudice 뱅크가 빈 필드의 대체 페널티입니다(Phase 2).
/// 거절률이 높은 필드일수록 큰 값을 돌려줍니다.
pub fn learned_specificity(field: &str) -> Option<f32> {
    resolve_entry(
        |st| st.field.get(field),
        FieldRejectStat::merge_from,
        |f| {
            let rejected = f.reject_format + f.reject_prejudice + f.reject_enum + f.reject_self_id;
            let denom = f.seen.max(rejected).max(1) as f64;
            Some(((rejected as f64 / denom) as f32, f.seen))
        },
    )
}

pub fn confusion_winner(a: &str, b: &str) -> Option<(String, f32)> {
    if a.is_empty() || b.is_empty() || a == b { return None; }
    let (x, y) = if a <= b { (a, b) } else { (b, a) };
    let key = format!("{}|{}", x, y);
    resolve_entry(
        |st| st.confusion.get(&key),
        ConfusionStat::merge_from,
        |c| {
            let total = c.ties.max(1) as f32;
            if c.a_wins >= c.b_wins {
                Some(((x.to_string(), c.a_wins as f32 / total), c.ties))
            } else {
                Some(((y.to_string(), c.b_wins as f32 / total), c.ties))
            }
        },
    )
}



/// 배정 동률에서 `field` 가 `rival` 을 이기게 둘지: 혼동 사전의 역사 승자(confusion_winner) + 학습형 특이도 대조 ([`tie_verdict`]).
/// 세 배정 호출부의 allow_tie 가 같이 씁니다 (Flat 동률은 호출부가 먼저 거릅니다).
pub fn tie_break_allows(field: &str, rival: &str) -> bool {
    let history = confusion_winner(field, rival).map(|(winner, rate)| (winner == field, rate));
    tie_verdict(history, learned_specificity(field), learned_specificity(rival))
}

pub fn effective_draws(category: &str) -> Option<f32> {
    resolve_entry(
        |st| st.category.get(category),
        CategoryStat::merge_from,
        |c| {
            let m = c.realized_max.mean.max(0.0);
            let n_eff = (m * m / 2.0).exp().max(1.0);
            let cap = c.n_fields.max(1) as f64;
            Some((n_eff.min(cap) as f32, c.realized_max.n))
        },
    )
}

/// 🌟 [SDS BAND / COVERAGE] 카테고리 크롭의 커버리지 손실률 띠 (평균, σ, n). record_coverage_loss 가 1차 크롭마다 쌓은 분포입니다.
/// 이 스코프(서식 코드)의 표본이 트랙 하한에 못 미치면 None.
pub fn spatial_coverage_band(category: &str) -> Option<(f32, f32, u64)> {
    resolve_entry(
        |st| st.spatial.get(category),
        SpatialStat::merge_from,
        |s| {
            let w = &s.coverage_loss;
            Some(((w.mean as f32, w.sd() as f32, w.n), w.n))
        },
    )
}

/// 비전 확산도 드리프트. V-1 폴백 판정에 씁니다(Phase 1).
pub fn spatial_drift(category: &str) -> Option<f32> {
    resolve_entry(
        |st| st.spatial.get(category),
        SpatialStat::merge_from,
        |s| Some((s.active_ratio.drift_z() as f32, s.active_ratio.n)),
    )
}


// =====================================================================
// 🌟 [진단] 현재 축적 상태 한 줄 요약. 태스크 종료 시 로그로 남깁니다.
// =====================================================================
pub fn report() -> String {
    let mut closed: Vec<String> = Vec::new();
    if let Ok(mut runs) = RUNS.write() {
        for (l, run) in runs.iter_mut() {
            if run.observations == 0 { continue; }
            run.closing = true;
            closed.push(format!("{}:{}건", l.as_str(), run.observations));
        }
    }
    let mut parts: Vec<String> = Vec::new();
    let mut docs_total = 0usize;
    for l in Ledger::all() {
        let f = merged_file(l);
        if f.scopes.is_empty() { continue; }
        let baseline_obs: u64 = f.scopes.values().flat_map(|s| s.baseline.values()).map(|w| w.n).sum();
        let decay_obs: u64 = f.scopes.values().flat_map(|s| s.decay.values()).map(|d| d.margin.n).sum();
        let field_obs: u64 = f.scopes.values().flat_map(|s| s.field.values()).map(|x| x.seen).sum();
        let confusion_obs: u64 = f.scopes.values().flat_map(|s| s.confusion.values()).map(|c| c.ties).sum();
        let category_obs: u64 = f.scopes.values().flat_map(|s| s.category.values()).map(|c| c.realized_max.n).sum();
        let spatial_obs: u64 = f.scopes.values().flat_map(|s| s.spatial.values()).map(|s| s.active_ratio.n + s.coverage_loss.n).sum();
        let transition_obs: u64 = f.scopes.values().flat_map(|s| s.transition.values()).sum();
        let axis_obs: u64 = f.scopes.values().flat_map(|s| s.axis_variance.values()).map(|w| w.n).sum();
        let search_obs: u64 = f.scopes.values().flat_map(|s| s.search_field.values()).map(|x| x.proposed).sum();
        let search_eval: u64 = f.scopes.values().flat_map(|s| s.search_field.values()).map(|x| x.evaluated).sum();
        docs_total = PRESENCE.read().map(|p| p.docs.len()).unwrap_or(0);
        parts.push(format!(
            "{}(스코프 {} | 베이스라인 {} | 감쇠 {} | 축분산 {} | 필드 {} | 혼동 {} | 카테고리 {} | 공간 {} | 전이 {} | 검색조건 {} | 검색결과평가 {})",
            l.as_str(), f.scopes.len(), baseline_obs, decay_obs, axis_obs, field_obs,
            confusion_obs, category_obs, spatial_obs, transition_obs, search_obs, search_eval
        ));
    }
    if parts.is_empty() { parts.push("관측 없음".to_string()); }
    format!(
        "[SDS REPORT] {} | 저장 보유 문서 {}건 | 닫는 실행 [{}]",
        parts.join(" | "),
        docs_total,
        if closed.is_empty() { "-".to_string() } else { closed.join(", ") }
    )
}
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SearchFieldStat {
    pub proposed: u64,
    pub hard: u64,
    pub hint: u64,
    pub evaluated: u64,
    pub satisfied_any: u64,
    pub killed_all: u64,
    pub sole_blocker: u64,
    pub demoted: u64,
}

impl SearchFieldStat {
    pub fn merge_from(&mut self, v: &SearchFieldStat, _ring: usize) {
        self.proposed += v.proposed;
        self.hard += v.hard;
        self.hint += v.hint;
        self.evaluated += v.evaluated;
        self.satisfied_any += v.satisfied_any;
        self.killed_all += v.killed_all;
        self.sole_blocker += v.sole_blocker;
        self.demoted += v.demoted;
    }
}

pub fn search_scope_key(types: &[String]) -> String {
    let mut codes: Vec<String> = Vec::new();
    for t in types.iter() {
        let c = t.trim().to_lowercase();
        if c.is_empty() { continue; }
        if !codes.contains(&c) { codes.push(c); }
    }
    codes.sort();
    if codes.is_empty() || codes.len() > Track::Search.ring_len() {
        return "all".to_string();
    }
    codes.join("+")
}

pub fn record_search_proposal(field: &str, hard: bool) {
    if field.is_empty() { return; }
    with_scope_mut(|s, _| {
        let e = s.search_field.entry(field.to_string()).or_insert_with(SearchFieldStat::default);
        e.proposed += 1;
        if hard { e.hard += 1; } else { e.hint += 1; }
    });
}

pub fn record_search_outcome(field: &str, satisfied_any: bool, sole_blocker: bool) {
    if field.is_empty() { return; }
    with_scope_mut(|s, _| {
        let e = s.search_field.entry(field.to_string()).or_insert_with(SearchFieldStat::default);
        e.evaluated += 1;
        if satisfied_any { e.satisfied_any += 1; } else { e.killed_all += 1; }
        if sole_blocker { e.sole_blocker += 1; }
    });
}

pub fn record_search_demotion(field: &str) {
    if field.is_empty() { return; }
    with_scope_mut(|s, _| {
        s.search_field.entry(field.to_string()).or_insert_with(SearchFieldStat::default).demoted += 1;
    });
}

pub fn search_kill_rate(field: &str) -> Option<f32> {
    resolve_entry(
        |st| st.search_field.get(field),
        SearchFieldStat::merge_from,
        |f| Some(((f.killed_all as f64 / f.evaluated.max(1) as f64) as f32, f.evaluated)),
    )
}

pub fn storage_fill_prior(doc_types: &[String], field: &str) -> Option<(f32, u64, u64)> {
    let wanted: Vec<String> = doc_types
        .iter()
        .map(|t| t.trim().to_lowercase())
        .filter(|t| !t.is_empty())
        .collect();
    if wanted.is_empty() || field.is_empty() { return None; }
    let p = PRESENCE.read().ok()?;
    let mut docs = 0u64;
    let mut filled = 0u64;
    for d in p.docs.values() {
        if !wanted.iter().any(|t| *t == d.doc_type) { continue; }
        docs += 1;
        if d.fields.iter().any(|f| f == field) { filled += 1; }
    }
    if docs < Track::Vision.min_obs().1 { return None; }
    Some((((filled as f64 + 0.5) / (docs as f64 + 1.0)) as f32, filled, docs))
}

pub fn storage_doc_count(doc_types: &[String]) -> u64 {
    let wanted: Vec<String> = doc_types
        .iter()
        .map(|t| t.trim().to_lowercase())
        .filter(|t| !t.is_empty())
        .collect();
    if wanted.is_empty() { return 0; }
    PRESENCE
        .read()
        .map(|p| p.docs.values().filter(|d| wanted.iter().any(|t| *t == d.doc_type)).count() as u64)
        .unwrap_or(0)
}

#[cfg(test)]
mod entry_merge_tests {
    //! 🌟 [SDS RESOLVE / ENTRY] 질의한 항목 하나만 병합한 값이 스코프 전체를 absorb 한 뒤 읽은 값과 같은지,
    //! 🌟 [SDS ATOMIC WRITE] 임시 파일 교체가 내용을 바꾸고 임시 파일을 남기지 않는지 검증합니다.
    //! (전역 원장 · 앱 디렉터리를 건드리지 않는 순수 검증입니다)
    use super::*;

    const RING: usize = 8;

    fn welford(xs: &[f64]) -> Welford {
        let mut w = Welford::default();
        for x in xs {
            w.push(*x, RING);
        }
        w
    }

    fn same_welford(a: &Welford, b: &Welford) -> bool {
        a.n == b.n
            && a.mean.to_bits() == b.mean.to_bits()
            && a.m2.to_bits() == b.m2.to_bits()
            && a.ring.len() == b.ring.len()
            && a.ring.iter().zip(b.ring.iter()).all(|(x, y)| x.to_bits() == y.to_bits())
    }

    /// resolve_entry 와 같은 규칙: 양쪽에 있으면 원장 항목을 복제해 실행 항목을 병합하고, 한쪽만 있으면 그대로.
    fn entry<E: Clone>(b: Option<&E>, r: Option<&E>, merge: impl Fn(&mut E, &E, usize)) -> Option<E> {
        match (b, r) {
            (Some(b), Some(r)) => {
                let mut m = b.clone();
                merge(&mut m, r, RING);
                Some(m)
            }
            (Some(e), None) | (None, Some(e)) => Some(e.clone()),
            (None, None) => None,
        }
    }

    fn scopes() -> (ScopeStat, ScopeStat) {
        let mut base = ScopeStat::default();
        let mut run = ScopeStat::default();
        base.baseline.insert("both".into(), welford(&[0.1, 0.4, 0.2, 0.9, 1.3]));
        run.baseline.insert("both".into(), welford(&[0.7, 0.3, 0.8, 0.2, 0.6, 0.5, 0.4]));
        base.baseline.insert("base_only".into(), welford(&[1.0, 2.0, 4.0]));
        run.baseline.insert("run_only".into(), welford(&[3.0, 5.0]));
        for (st, salt) in [(&mut base, 1.0f64), (&mut run, 2.0)] {
            let d = st.decay.entry("axis".into()).or_default();
            for k in 0..6 {
                let x = salt * 0.1 + k as f64 * 0.07;
                d.margin.push(x, RING);
                d.top_gap_ratio.push(x * 0.5, RING);
                d.tail_flatness.push(1.0 - x, RING);
                d.entropy_norm.push(x * x, RING);
                d.positive_ratio.push(0.3 + x, RING);
            }
            let f = st.field.entry("doc_number".into()).or_default();
            f.seen += 3 + salt as u64;
            f.reject_format += 1;
            f.near_miss += salt as u64;
            f.assigned += 2;
            f.assign_margin.push(0.2 * salt, RING);
            let c = st.confusion.entry("amount|total_price".into()).or_default();
            c.ties += 4;
            c.a_wins += salt as u64;
            c.b_wins += 4 - salt as u64;
            c.margin.push(0.05 * salt, RING);
            let s = st.spatial.entry("items".into()).or_default();
            s.active_ratio.push(0.3 * salt, RING);
            s.coverage_loss.push(0.1 * salt, RING);
            let q = st.search_field.entry("amount".into()).or_default();
            q.proposed += 5;
            q.evaluated += salt as u64;
            q.killed_all += 1;
        }
        base.category.insert("header".into(), CategoryStat { n_fields: 0, realized_max: welford(&[2.1, 2.4]) });
        run.category.insert("header".into(), CategoryStat { n_fields: 12, realized_max: welford(&[2.9]) });
        (base, run)
    }

    #[test]
    fn entry_merge_matches_whole_scope_absorb() {
        let (base, run) = scopes();
        let mut merged = base.clone();
        merged.absorb(run.clone(), RING);

        for k in ["both", "base_only", "run_only"] {
            let e = entry(base.baseline.get(k), run.baseline.get(k), Welford::merge).unwrap();
            assert!(same_welford(&e, &merged.baseline[k]), "baseline {k}");
        }
        let d = entry(base.decay.get("axis"), run.decay.get("axis"), DecayStat::merge_from).unwrap();
        let m = &merged.decay["axis"];
        assert!(same_welford(&d.margin, &m.margin));
        assert!(same_welford(&d.top_gap_ratio, &m.top_gap_ratio));
        assert!(same_welford(&d.tail_flatness, &m.tail_flatness));
        assert!(same_welford(&d.entropy_norm, &m.entropy_norm));
        assert!(same_welford(&d.positive_ratio, &m.positive_ratio));

        let f = entry(base.field.get("doc_number"), run.field.get("doc_number"), FieldRejectStat::merge_from).unwrap();
        let mf = &merged.field["doc_number"];
        assert_eq!((f.seen, f.reject_format, f.near_miss, f.assigned), (mf.seen, mf.reject_format, mf.near_miss, mf.assigned));
        assert!(same_welford(&f.assign_margin, &mf.assign_margin));

        let c = entry(base.confusion.get("amount|total_price"), run.confusion.get("amount|total_price"), ConfusionStat::merge_from).unwrap();
        let mc = &merged.confusion["amount|total_price"];
        assert_eq!((c.ties, c.a_wins, c.b_wins), (mc.ties, mc.a_wins, mc.b_wins));
        assert!(same_welford(&c.margin, &mc.margin));

        let cat = entry(base.category.get("header"), run.category.get("header"), CategoryStat::merge_from).unwrap();
        assert_eq!(cat.n_fields, merged.category["header"].n_fields);
        assert!(same_welford(&cat.realized_max, &merged.category["header"].realized_max));

        let s = entry(base.spatial.get("items"), run.spatial.get("items"), SpatialStat::merge_from).unwrap();
        assert!(same_welford(&s.active_ratio, &merged.spatial["items"].active_ratio));
        assert!(same_welford(&s.coverage_loss, &merged.spatial["items"].coverage_loss));

        let q = entry(base.search_field.get("amount"), run.search_field.get("amount"), SearchFieldStat::merge_from).unwrap();
        let mq = &merged.search_field["amount"];
        assert_eq!((q.proposed, q.evaluated, q.killed_all), (mq.proposed, mq.evaluated, mq.killed_all));
    }

    #[test]
    fn write_atomic_replaces_the_file_without_leaving_a_temp() {
        let dir = std::env::temp_dir().join(format!("sds_atomic_{}_{}", std::process::id(), chrono::Utc::now().timestamp_nanos_opt().unwrap_or(0)));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("extract.json");
        write_atomic(&path, b"{\"a\":1}").unwrap();
        write_atomic(&path, b"{\"a\":2}").unwrap();
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "{\"a\":2}");
        let leftovers: Vec<_> = std::fs::read_dir(&dir).unwrap().flatten().map(|e| e.file_name()).collect();
        assert_eq!(leftovers.len(), 1, "{leftovers:?}");
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[cfg(test)]
mod team_and_run_tests {
    //! 🌟 [SDS TEAM HOLD] · [RUN RETIRE] · [RUN RELABEL] 판정 검증. 전역 원장을 바꾸거나 파일을 쓰지 않습니다
    //! (실행 파일 이름을 고를 때 runs 폴더에 같은 이름이 있는지만 봅니다).
    use super::*;

    #[test]
    fn team_fate_holds_a_real_team_ledger_at_boot() {
        let (local, a, b) = ("L", "A", "B");
        assert_eq!(team_fate(a, a, local), TeamFate::Keep);
        assert_eq!(team_fate(local, local, local), TeamFate::Keep);
        assert_eq!(team_fate("", a, local), TeamFate::Keep);
        assert_eq!(team_fate(a, "", local), TeamFate::Keep);
        // 로그인 전 로컬 기본 팀에서 쌓인 것은 로그인한 팀으로 이관
        assert_eq!(team_fate(local, a, local), TeamFate::Migrate);
        // 부팅(언제나 로컬 기본 팀으로 load)에 읽은 실제 팀 원장: 예전에는 폐기 + 즉시 덮어쓰기였다
        assert_eq!(team_fate(a, local, local), TeamFate::Hold);
        // 다른 실제 팀은 폐기(스코프 격리 원칙)
        assert_eq!(team_fate(a, b, local), TeamFate::Discard);
        // 보류한 원장을 rebind_team 에서 다시 판정: 같은 팀이면 되살리고 다른 팀이면 버림
        assert_eq!(team_fate(a, a, local), TeamFate::Keep);
        assert_ne!(team_fate(a, b, local), TeamFate::Keep);
    }

    fn run_with(observations: u64, closing: bool) -> RunBuf {
        let mut r = RunBuf {
            stamp: "20261108-000000".into(),
            label: "extract".into(),
            file: "20261108-000000_extract.json".into(),
            started_ms: 1,
            closing,
            observations,
            ..Default::default()
        };
        r.scopes.insert("vision|commerce|".into(), ScopeStat::default());
        r
    }

    #[test]
    fn closing_run_is_retired_instead_of_overwritten() {
        let mut runs = HashMap::new();
        runs.insert(Ledger::Extract, run_with(7, true));
        let (run, retired) = open_run(&mut runs, Ledger::Extract, "extract");
        assert_eq!((run.observations, run.closing), (0, false));
        let old = retired.expect("닫는 실행은 돌려받아 원장에 합쳐야 한다");
        assert_eq!((old.observations, old.scopes.len()), (7, 1));

        // 열린 실행은 그대로 쓴다
        let (run, retired) = open_run(&mut runs, Ledger::Extract, "extract");
        run.observations += 1;
        assert!(retired.is_none());
        assert_eq!(runs[&Ledger::Extract].observations, 1);
    }

    #[test]
    fn relabel_remembers_the_old_file_for_cleanup() {
        let mut run = run_with(3, false);
        relabel_run(&mut run, Ledger::Search, "query_a");
        assert_eq!(run.label, "query_a");
        assert!(run.file.starts_with("20261108-000000_query_a"), "{}", run.file);
        assert_eq!(run.stale_files, vec!["20261108-000000_extract.json".to_string()]);

        let file_a = run.file.clone();
        relabel_run(&mut run, Ledger::Search, "query_a");
        assert_eq!((run.file.as_str(), run.stale_files.len()), (file_a.as_str(), 1));

        relabel_run(&mut run, Ledger::Search, "query_b");
        assert_eq!(run.stale_files.len(), 2);
        assert!(run.stale_files.contains(&file_a));
        assert!(!run.stale_files.contains(&run.file));
    }

    #[test]
    fn sds_v3_dialect_backoff_and_audit_chain_verify() {
        assert_eq!(SdsDialect::LogisSdsV3.as_str(), "sds-v3");
        let rec = adaptive_free_time_backoff(&[4.0, 5.0, 9.0, 8.0], 7.0);
        assert!(rec >= 7.0);
        let chain = build_verified_audit_chain(&[
            (1000, "trade.scope", "lot=PO1", None),
            (2000, "trade.interlock", "bonded passed", None),
        ]);
        assert!(chain.verify());
        assert_eq!(chain.entries().len(), 2);
    }

    #[test]
    fn gate_kind_gdr1_safe_learn_bridge_enforces_pii_quorum_and_revocation() {
        let mut state = SafeLearnPromotionState::default();
        let cfg = SafeLearnConfig::default();
        let y = vec![0.1f32; 768];

        // 1. PII / airgap violation (6+ consecutive digits / URL) must be rejected without GDR1 emission.
        let pii_cand = SafeLearnCandidate {
            session_id: "s1",
            raw_text: "contact 12345678 at https://evil.example",
            score: 0.95,
            margin: 0.30,
            benign_mismatch: false,
            rejected_in_audit: false,
        };
        let (d0, r0) = record_gate_confusion_to_gdr1(
            "invoice_no",
            GateKind::Prejudice,
            &pii_cand,
            &mut state,
            &cfg,
            42,
            &y,
            10,
            [11, 12, 13, 14],
        )
        .unwrap();
        assert_eq!(d0, SafeLearnDecision::RejectedPiiOrAirGap);
        assert!(r0.is_none());

        // 2. Clean candidate promotes only on 3rd independent session and emits GDR1 with NegKind::StalePriorOverride.
        for (idx, sid) in ["s1", "s2", "s3"].iter().enumerate() {
            let clean_cand = SafeLearnCandidate {
                session_id: sid,
                raw_text: "vessel bill of lading reference key mismatch",
                score: 0.88,
                margin: 0.25,
                benign_mismatch: false,
                rejected_in_audit: false,
            };
            let (dec, rec) = record_gate_confusion_to_gdr1(
                "doc_type",
                GateKind::Prejudice,
                &clean_cand,
                &mut state,
                &cfg,
                99,
                &y,
                100,
                [101, 102, 103, 104],
            )
            .unwrap();
            if idx < 2 {
                assert_eq!(dec, SafeLearnDecision::StagedForSessionQuorum);
                assert!(rec.is_none());
            } else {
                assert_eq!(dec, SafeLearnDecision::Promoted);
                let gdr = rec.expect("promoted session must emit GDR1 record");
                assert_eq!(gdr.crops[0].neg_kinds[0], NegKind::StalePriorOverride as u8);
            }
        }

        // 3. Two audit rejections revoke future promotion permanently.
        for sid in ["s4", "s5"] {
            let bad_audit = SafeLearnCandidate {
                session_id: sid,
                raw_text: "clean trade token",
                score: 0.90,
                margin: 0.20,
                benign_mismatch: false,
                rejected_in_audit: true,
            };
            let _ = record_gate_confusion_to_gdr1(
                "doc_type",
                GateKind::SelfId,
                &bad_audit,
                &mut state,
                &cfg,
                100,
                &y,
                10,
                [1, 2, 3, 4],
            )
            .unwrap();
        }
        assert!(state.revoked);
    }
}

/// Maps `logis-sds` `GateKind` into counterfactual shard `NegKind`.
pub fn gate_kind_to_neg_kind(kind: GateKind) -> NegKind {
    match kind {
        GateKind::Prejudice => NegKind::StalePriorOverride,
        GateKind::Format => NegKind::ValueCF,
        GateKind::Enum => NegKind::SiblingField,
        GateKind::SelfId => NegKind::LabelEcho,
    }
}

/// Safe-learn bridge converting verified `GateKind` confusion events into `Gdr1Record` shards
/// only after passing benign/PII/quality/3-session-quorum & 2-reject revocation gates.
pub fn record_gate_confusion_to_gdr1(
    field: &str,
    kind: GateKind,
    cand: &SafeLearnCandidate<'_>,
    state: &mut SafeLearnPromotionState,
    cfg: &SafeLearnConfig,
    doc_id_hash: u64,
    y_crop_768: &[f32],
    pos_phrase_id: u32,
    hard_neg_phrase_ids: [u32; 4],
) -> anyhow::Result<(SafeLearnDecision, Option<Gdr1Record>)> {
    record_field_reject(field, kind);
    let decision = check_safe_learn_gates(cand, state, cfg);
    if decision != SafeLearnDecision::Promoted {
        return Ok((decision, None));
    }
    let nk = gate_kind_to_neg_kind(kind);
    let rec = recycle_confusion_to_gdr1(
        doc_id_hash,
        y_crop_768,
        pos_phrase_id,
        hard_neg_phrase_ids,
        [nk; 4],
        1,
    )?;
    Ok((decision, Some(rec)))
}

/// Configuration for PD-Verdict v2 time-decay & drift-contracted half-life evaluation (`LC-PD-03`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VerdictV2DecayConfig {
    pub base_half_life_ms: f64,
    pub drift_z_trigger: f64,
    pub drift_gamma: f64,
    pub min_drift_half_life_ms: f64,
}

impl Default for VerdictV2DecayConfig {
    fn default() -> Self {
        Self {
            base_half_life_ms: 14.0 * 86_400_000.0,
            drift_z_trigger: 1.5,
            drift_gamma: 1.2,
            min_drift_half_life_ms: 2.0 * 86_400_000.0,
        }
    }
}

/// Evaluates time-decayed PD-Verdict v2 tier with drift-contracted half-life (`LC-PD-03`):
/// rapid recent downvotes contract half-life so stale +20 votes from 45 days ago flip promptly to `Discount`.
pub fn evaluate_verdict_v2_decay(
    obs: &[premium_discount_verdict::Obs],
    now_ms: i64,
    drift_z: f64,
) -> premium_discount_verdict::Tier {
    let cfg = VerdictV2DecayConfig::default();
    let half_cfg = premium_discount_verdict::AdaptiveHalfLifeCfg {
        drift_z_trigger: cfg.drift_z_trigger,
        drift_gamma: cfg.drift_gamma,
        min_drift_half_life_ms: cfg.min_drift_half_life_ms,
        max_dormant_half_life_ms: 45.0 * 86_400_000.0,
    };
    let eff_hl = premium_discount_verdict::effective_half_life_ms(
        cfg.base_half_life_ms,
        Some(drift_z),
        1.0,
        &half_cfg,
    )
    .max(1.0);
    let mut params = premium_discount_verdict::Params::v2();
    let mut track = *params.track("web").expect("v2 web track");
    track.half_life_ms = eff_hl;
    let (e, v) = premium_discount_verdict::evidence(obs, now_ms, &track, &params);
    if e < params.min_evidence {
        return premium_discount_verdict::Tier::Unrated;
    }
    if v >= params.floor {
        premium_discount_verdict::Tier::Premium
    } else if v <= -params.floor {
        premium_discount_verdict::Tier::Discount
    } else {
        premium_discount_verdict::Tier::Neutral
    }
}

#[cfg(test)]
mod verdict_v2_decay_tests {
    use super::*;

    #[test]
    fn stale_positive_votes_flip_to_discount_under_recent_drift() {
        const DAY_MS: i64 = 86_400_000;
        let now_ms = 60 * DAY_MS;
        let mut obs = Vec::new();
        for i in 0..20 {
            obs.push(premium_discount_verdict::Obs {
                kind: "vote".into(),
                sign: 1,
                weight: 1.0,
                credit: 1.0,
                at_ms: now_ms - 45 * DAY_MS + i * 1_000,
            });
        }
        for i in 0..8 {
            obs.push(premium_discount_verdict::Obs {
                kind: "vote".into(),
                sign: -1,
                weight: 1.0,
                credit: 1.0,
                at_ms: now_ms - 2 * DAY_MS + i * 1_000,
            });
        }
        assert_eq!(
            evaluate_verdict_v2_decay(&obs, now_ms, -3.5),
            premium_discount_verdict::Tier::Discount
        );
    }
}

#[cfg(test)]
mod audit_sds_cold_start_tests {
    use super::*;

    #[test]
    fn cold_start_upper_bound_and_transition_work() {
        let snap = scope_snapshot();
        enter_scope("t", Track::Vision, "BL", "");
        record_transition("commerce", "shipping");
        record_baseline("vision.test_cold_start", 0.01);
        record_baseline("vision.test_cold_start", 0.03);
        let bound = adaptive_upper_bound_cold_start("vision.test_cold_start", 3.0);
        assert!(bound.is_some());
        assert!(bound.unwrap() > 0.03);
        restore_scope(snap);
    }
}
