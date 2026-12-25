use once_cell::sync::{Lazy, OnceCell};
use serde_json::{json, Value};
use std::collections::{HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};

// 🌟 [SINGLE 4B] 언어 엔진은 원본 Qwen/Qwen3.5-4B 하나입니다. 언어마다 다른 것은 출력 투영의 남긴 행이고
//    (`models::common::vocab_trim`, 문서 언어 = 현지 언어 + 영어), 예전의 언어별 alphaedge-ai 4B(어휘 16,384, 언어당 약 10 GB)는 쓰지 않습니다.
//    그래서 언어 코드 대신 엔진 이름 하나([`LANG_ENGINE`])가 다운로드 · 상주 · 바인딩의 열쇠입니다.
pub const LANG_LLM_OWNER: &str = "Qwen";
pub const LANG_ENGINE: &str = "Qwen3.5-4B";
/// 받는 커밋 (저장소가 바뀌어도 같은 가중치)
pub const LANG_LLM_REVISION: &str = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a";
pub const LANG_LLM_FILES: [&str; 11] = [
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "merges.txt",
    "vocab.json",
    "preprocessor_config.json",
    "video_preprocessor_config.json",
    "model.safetensors.index.json",
    "model.safetensors-00001-of-00002.safetensors",
    "model.safetensors-00002-of-00002.safetensors",
];
pub const LANG_LLM_REQUIRED: [&str; 5] = [
    "config.json",
    "tokenizer.json",
    "model.safetensors.index.json",
    "model.safetensors-00001-of-00002.safetensors",
    "model.safetensors-00002-of-00002.safetensors",
];
pub const LANG_LLM_MIN_WEIGHT_BYTES: u64 = 400_000_000;
pub const LANG_LLM_RESIDENT_RATIO: f64 = 0.30;

const WEIGHT_EXTS: [&str; 5] = ["safetensors", "bin", "pt", "pth", "gguf"];
const FAIL_RETRY_SECS: i64 = 600;
const CHUNK_TIMEOUT_SECS: u64 = 60;
const FILE_ATTEMPTS: u32 = 4;
const PROGRESS_STEP: u64 = 5;
const PROGRESS_MIN_BYTES: u64 = 64 * 1024 * 1024;
const CONVERT_LABEL: &str = "Q4_K_M 변환";
const WAIT_TICK_MS: u64 = 1000;
const WAIT_HEARTBEAT_SECS: u64 = 30;
const WAIT_RETRIES: u32 = 3;

/// 언어 엔진 런타임 로더. config.json 으로 아키텍처를 판별해 Qwen3.5(Q4_K_M GGUF) 또는 Qwen4-Exp(safetensors) 생성기를
/// 돌려줍니다 (`models::qwen4_exp::registry::load_lang_runtime`).
pub type LangLlmLoader = fn(
    &Path,
    &candle_core::Device,
) -> anyhow::Result<crate::models::qwen4_exp::TextGenerator>;

static LOADER: OnceCell<LangLlmLoader> = OnceCell::new();

pub fn register_loader(f: LangLlmLoader) -> bool {
    LOADER.set(f).is_ok()
}

pub fn loader() -> Option<LangLlmLoader> {
    LOADER.get().copied()
}

/// Phase 3-2 D1: Artifact variant & script coverage policy (`LOGIS_LANG_VARIANT`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EngineVariant {
    Full,
    TrimmedCore12,
    Custom(String),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScriptCoverage {
    Full,
    Core12,
}

pub fn active_variant() -> EngineVariant {
    match std::env::var("LOGIS_LANG_VARIANT")
        .unwrap_or_default()
        .trim()
        .to_ascii_lowercase()
        .as_str()
    {
        "" => {
            let manifest = model_dir(LANG_ENGINE).join("trim_manifest.json");
            if let Ok(raw) = std::fs::read_to_string(&manifest) {
                if let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw) {
                    let bundle = val
                        .get("lang_bundle")
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .to_ascii_lowercase();
                    let trimmed_v = val
                        .get("trimmed_vocab_size")
                        .and_then(|v| v.as_u64())
                        .unwrap_or(u64::MAX);
                    if bundle == "core12" || bundle == "all12" || trimmed_v <= 70_000 {
                        return EngineVariant::TrimmedCore12;
                    }
                }
            }
            EngineVariant::Full
        }
        "full" | "default" => EngineVariant::Full,
        "core12" | "trimmed_core12" | "trimmed" => EngineVariant::TrimmedCore12,
        other => EngineVariant::Custom(other.to_string()),
    }
}

pub fn active_coverage() -> ScriptCoverage {
    match active_variant() {
        EngineVariant::TrimmedCore12 => ScriptCoverage::Core12,
        EngineVariant::Full => ScriptCoverage::Full,
        EngineVariant::Custom(ref s) if s.contains("core12") || s.contains("12") => ScriptCoverage::Core12,
        EngineVariant::Custom(_) => ScriptCoverage::Full,
    }
}

/// Deterministic short fingerprint of the currently active 4B engine artifact (for SDS pass-key isolation).
pub fn engine_fp(code: &str) -> String {
    let dir = model_dir(code);
    let gguf = crate::model::lang_gguf::runtime_gguf(&dir);
    let bytes = std::fs::metadata(&gguf).map(|m| m.len()).unwrap_or(0);
    let var_tag = match active_variant() {
        EngineVariant::Full => "full",
        EngineVariant::TrimmedCore12 => "core12",
        EngineVariant::Custom(_) => "custom",
    };
    format!("{var_tag}_{:x}", bytes ^ (LANG_LLM_REVISION.len() as u64 * 0x9e37_79b9))
}

/// 문서 언어의 3 글자 코드 (Phase 3-2 D1: `logis_pug::scripts::lang_spec` 단일 원천 사용 → `ar` 포함 12개 Core + Extended).
pub fn lang3_code(doc_lang: &str) -> Option<&'static str> {
    let spec = logis_pug::scripts::lang_spec(doc_lang)?;
    if active_coverage() == ScriptCoverage::Core12 && spec.tier != logis_pug::scripts::LangTier::Core12 {
        return None;
    }
    Some(spec.iso3)
}

/// 🌟 [SINGLE 4B] 이 문서 언어를 언어 엔진이 맡는가 → 맡으면 엔진 이름([`LANG_ENGINE`]). 모든 대상 언어가 같은 엔진입니다.
pub fn engine_code(doc_lang: &str) -> Option<&'static str> {
    lang3_code(doc_lang).map(|_| LANG_ENGINE)
}

pub fn needs_lang_engine(doc_lang: &str) -> bool {
    let Some(spec) = logis_pug::scripts::lang_spec(doc_lang) else {
        return false;
    };
    engine_code(doc_lang).is_some() && !spec.latin_dominant
}

pub fn repo_name(_code: &str) -> String {
    LANG_ENGINE.to_string()
}

pub fn repo_id(code: &str) -> String {
    format!("{}/{}", LANG_LLM_OWNER, repo_name(code))
}

/// 언어 엔진의 폴더. 전체 언어판(원본)과 어휘를 잘라 낸 판은 나란히 있고 서로 덮어쓰지 않는다.
///  · `LOGIS_LANG_MODEL_DIR`: 폴더를 직접 정한다
///  · `LOGIS_LANG_VARIANT=core12`: `lc_trim_artifact` 로 만든 12개 언어판(`Qwen3.5-4B-lc-trim-all12-…`). 없으면 알리고 원본을 쓴다
///  · 그 밖: 원본. 문서 언어만 남기는 trimming 은 파일을 바꾸지 않고 실행할 때 한다 (`models::common::vocab_trim`)
pub fn model_dir(code: &str) -> PathBuf {
    if let Some(dir) = std::env::var_os("LOGIS_LANG_MODEL_DIR").filter(|v| !v.is_empty()) {
        return PathBuf::from(dir);
    }
    if wants_trimmed(&std::env::var("LOGIS_LANG_VARIANT").unwrap_or_default()) {
        let own = crate::utils::get_app_dir().join("models");
        let store = premium_discount_manifest::models::Store::open();
        if let Some(dir) = std::iter::once(own.as_path()).chain(store.roots()).find_map(|root| trimmed_dir(root, &repo_name(code))) {
            return dir;
        }
        static TOLD: std::sync::Once = std::sync::Once::new();
        TOLD.call_once(|| println!("[LANG-LLM] LOGIS_LANG_VARIANT=core12 이지만 12개 언어판이 없어 전체 언어 원본을 씁니다"));
    }
    crate::utils::paths::model_dir(&[&repo_name(code)], |dir| weight_bytes(dir) >= LANG_LLM_MIN_WEIGHT_BYTES)
}

fn wants_trimmed(variant: &str) -> bool {
    matches!(variant.trim().to_ascii_lowercase().as_str(), "core12" | "trimmed_core12" | "trimmed")
}

/// `root` 에서 `model` 의 12개 언어판. 여러 판이면 이름이 가장 나중인 것.
fn trimmed_dir(root: &Path, model: &str) -> Option<PathBuf> {
    let prefix = format!("{model}-lc-trim-");
    let mut found: Vec<PathBuf> = std::fs::read_dir(root)
        .ok()?
        .flatten()
        .filter(|e| e.file_name().to_string_lossy().strip_prefix(&prefix).is_some_and(|rest| rest.starts_with("all12-") || rest.starts_with("core12-")))
        .map(|e| e.path())
        .filter(|dir| dir.join("trim_manifest.json").is_file())
        .collect();
    found.sort();
    found.pop()
}

fn file_url(code: &str, file: &str) -> String {
    format!("https://huggingface.co/{}/resolve/{}/{}", repo_id(code), LANG_LLM_REVISION, file)
}

fn weight_bytes(dir: &Path) -> u64 {
    let rd = match std::fs::read_dir(dir) {
        Ok(rd) => rd,
        Err(_) => return 0,
    };
    rd.flatten()
        .filter_map(|e| {
            let p = e.path();
            if !p.is_file() {
                return None;
            }
            let ext = p
                .extension()
                .and_then(|x| x.to_str())
                .unwrap_or("")
                .to_lowercase();
            if !WEIGHT_EXTS.contains(&ext.as_str()) {
                return None;
            }
            e.metadata().ok().map(|m| m.len())
        })
        .sum()
}

pub fn files_ready(code: &str) -> bool {
    let dir = model_dir(code);
    if !dir.is_dir() {
        return false;
    }
    // Phase 2-2 D2: if READY.json + converted runtime GGUF is valid, shards may have been reclaimed (`LOGIS_KEEP_SAFETENSORS=0`).
    if crate::model::lang_gguf::runtime_ready(&dir) {
        return true;
    }
    for f in LANG_LLM_REQUIRED.iter() {
        match std::fs::metadata(dir.join(f)) {
            Ok(m) if m.len() > 0 => {}
            _ => return false,
        }
    }
    weight_bytes(&dir) >= LANG_LLM_MIN_WEIGHT_BYTES
}

pub fn is_ready(code: &str) -> bool {
    crate::model::lang_gguf::runtime_ready(&model_dir(code))
}

/// Phase 3-2 D2: Mapped-aware resident VRAM estimate (`backbone + active_k * embd_row_bytes`, excluding mmap-only cold rows).
pub fn resident_estimate_mb(code: &str) -> u64 {
    let dir = model_dir(code);
    let runtime = crate::model::lang_gguf::runtime_bytes(&dir);
    let bytes = if runtime > 0 {
        // When `LOGIS_VOCAB_TRIM != off`, `token_embd.weight` (~670 MB for 248k Q8_0) is mmap-only (0 B GPU)
        // and only active K (~12k, ~33 MB under Track M) resides in VRAM. Subtract cold table share so VRAM gating isn't overly conservative.
        let trim_on = logis_llm::models::common::vocab_trim::rule_from_env()
            != logis_llm::models::common::vocab_trim::TrimRule::Off;
        if trim_on {
            if let Some(m) = crate::model::lang_gguf::read_ready_manifest(&dir) {
                if m.backbone_bytes > 0 && m.embd_row_bytes > 0 {
                    m.backbone_bytes.saturating_add(12_288u64.saturating_mul(m.embd_row_bytes)) as f64
                } else if runtime > 2_000_000_000 {
                    let cold_saved = 520.0 * 1024.0 * 1024.0;
                    (runtime as f64 - cold_saved).max(1_800.0 * 1024.0 * 1024.0)
                } else {
                    runtime as f64
                }
            } else if runtime > 2_000_000_000 {
                let cold_saved = 520.0 * 1024.0 * 1024.0;
                (runtime as f64 - cold_saved).max(1_800.0 * 1024.0 * 1024.0)
            } else {
                runtime as f64
            }
        } else {
            runtime as f64
        }
    } else {
        weight_bytes(&dir) as f64 * LANG_LLM_RESIDENT_RATIO
    };
    (bytes / (1024.0 * 1024.0)).ceil() as u64
}

/// Reclaim legacy per-language AlphaEdge 4B directories and unused `granite-4.0-h-350m` directory.
pub fn cleanup_legacy_models() -> Vec<String> {
    let root = crate::utils::get_app_dir().join("models");
    let mut removed = Vec::new();
    let Ok(rd) = std::fs::read_dir(&root) else { return removed };
    for entry in rd.flatten() {
        let path = entry.path();
        if !path.is_dir() {
            continue;
        }
        let name = entry.file_name().to_string_lossy().to_string();
        let is_legacy = name == "granite-4.0-h-350m"
            || logis_llm::models::common::reflection_gate::is_retired_or_forbidden_model(&name).is_some()
            || (name.starts_with("Qwen3.5-4B-") && (name.contains("-16384") || name.contains("-32768")));
        if is_legacy && std::fs::remove_dir_all(&path).is_ok() {
            removed.push(name);
        }
    }
    removed
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DlPhase {
    Absent,
    Queued,
    Downloading,
    Ready,
    Failed,
    Unavailable,
}

#[derive(Clone, Debug)]
pub struct DlState {
    pub phase: DlPhase,
    pub file: String,
    pub done: u64,
    pub total: u64,
    pub bytes_per_sec: f64,
    pub error: String,
    pub retry_at_ms: i64,
    pub updated_ms: i64,
}

impl DlState {
    fn new(phase: DlPhase) -> Self {
        Self {
            phase,
            file: String::new(),
            done: 0,
            total: 0,
            bytes_per_sec: 0.0,
            error: String::new(),
            retry_at_ms: 0,
            updated_ms: now_ms(),
        }
    }
}

static STATES: Lazy<Mutex<HashMap<String, DlState>>> = Lazy::new(|| Mutex::new(HashMap::new()));
static RUNTIME_FAIL: Lazy<Mutex<HashMap<String, String>>> = Lazy::new(|| Mutex::new(HashMap::new()));
static QUEUE: Lazy<Mutex<VecDeque<(String, crate::sink::Sink, String)>>> =
    Lazy::new(|| Mutex::new(VecDeque::new()));
static WORKER: AtomicBool = AtomicBool::new(false);
static BOUND: Lazy<Mutex<Option<(String, usize)>>> = Lazy::new(|| Mutex::new(None));
static WAITERS: Lazy<Mutex<Vec<String>>> = Lazy::new(|| Mutex::new(Vec::new()));

fn now_ms() -> i64 {
    chrono::Utc::now().timestamp_millis()
}

fn set_state<F: FnOnce(&mut DlState)>(code: &str, f: F) {
    if let Ok(mut m) = STATES.lock() {
        let e = m
            .entry(code.to_string())
            .or_insert_with(|| DlState::new(DlPhase::Absent));
        f(e);
        e.updated_ms = now_ms();
    }
}

pub fn state(code: &str) -> DlState {
    let mut s = STATES
        .lock()
        .ok()
        .and_then(|m| m.get(code).cloned())
        .unwrap_or_else(|| DlState::new(DlPhase::Absent));
    let ready = is_ready(code);
    if s.phase != DlPhase::Downloading && s.phase != DlPhase::Queued && ready {
        s.phase = DlPhase::Ready;
    } else if s.phase == DlPhase::Ready && !ready {
        s.phase = DlPhase::Absent;
    }
    s
}

pub fn mark_runtime_failure(code: &str, why: &str) {
    if let Ok(mut m) = RUNTIME_FAIL.lock() {
        m.insert(code.to_string(), why.to_string());
    }
}

pub fn runtime_failure(code: &str) -> Option<String> {
    RUNTIME_FAIL.lock().ok().and_then(|m| m.get(code).cloned())
}

// 지금 올라 있는 언어 엔진 변형은 Qwen3.5 모델도 로그에 쓰므로 crates/logis-llm 에 둡니다.
pub use logis_llm::lang_resident::{resident_variant, set_resident_variant};

pub struct TranslitBinding {
    code: Option<String>,
}

impl TranslitBinding {
    pub fn none() -> Self {
        Self { code: None }
    }

    pub fn is_bound(&self) -> bool {
        self.code.is_some()
    }
}

impl Drop for TranslitBinding {
    fn drop(&mut self) {
        let code = match self.code.take() {
            Some(c) => c,
            None => return,
        };
        if let Ok(mut b) = BOUND.lock() {
            let clear = match b.as_mut() {
                Some((c, n)) if *c == code => {
                    *n = n.saturating_sub(1);
                    *n == 0
                }
                _ => false,
            };
            if clear {
                *b = None;
            }
        }
    }
}

pub fn bind_translit(code: &str) -> TranslitBinding {
    if let Ok(mut b) = BOUND.lock() {
        match b.as_mut() {
            None => {
                *b = Some((code.to_string(), 1));
                return TranslitBinding { code: Some(code.to_string()) };
            }
            Some((c, n)) if c.as_str() == code => {
                *n += 1;
                return TranslitBinding { code: Some(code.to_string()) };
            }
            _ => {}
        }
    }
    TranslitBinding::none()
}

pub fn bound_translit_code() -> Option<String> {
    BOUND.lock().ok().and_then(|b| b.as_ref().map(|(c, _)| c.clone()))
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TranslitEngine {
    Lang4B { code: String },
    Base2B,
}

impl TranslitEngine {
    pub fn is_lang(&self) -> bool {
        matches!(self, TranslitEngine::Lang4B { .. })
    }

    pub fn code(&self) -> Option<&str> {
        match self {
            TranslitEngine::Lang4B { code } => Some(code.as_str()),
            TranslitEngine::Base2B => None,
        }
    }

    pub fn label(&self) -> String {
        match self {
            TranslitEngine::Lang4B { code } => format!("{} (원본 · 문서 언어 어휘)", code),
            TranslitEngine::Base2B => "Qwen3.5-2B".to_string(),
        }
    }
}

fn gb(bytes: u64) -> String {
    format!("{:.2}GB", bytes as f64 / 1_000_000_000.0)
}

fn eta(remaining: u64, bps: f64) -> String {
    if bps < 1.0 {
        return "계산 중".to_string();
    }
    let secs = (remaining as f64 / bps).round() as u64;
    if secs >= 3600 {
        format!("{}시간 {}분", secs / 3600, (secs % 3600) / 60)
    } else if secs >= 60 {
        format!("{}분 {}초", secs / 60, secs % 60)
    } else {
        format!("{}초", secs)
    }
}

fn percent(done: u64, total: u64) -> u64 {
    if total == 0 {
        0
    } else {
        (done.min(total) * 100) / total
    }
}

fn progress_line(code: &str, st: &DlState) -> String {
    format!(
        "📥 [LANG-LLM] {} · {} {}% ({} / {}) · {:.1}MB/s · 남은 약 {}",
        repo_name(code),
        st.file,
        percent(st.done, st.total),
        gb(st.done),
        gb(st.total),
        st.bytes_per_sec / 1_000_000.0,
        eta(st.total.saturating_sub(st.done), st.bytes_per_sec)
    )
}

pub fn resolve_engine(
    doc_lang: &str,
    app: &crate::sink::Sink,
    task_id: &str,
    fetch: bool,
) -> (TranslitEngine, String) {
    let code = match engine_code(doc_lang) {
        Some(c) => c,
        None => {
            return (
                TranslitEngine::Base2B,
                format!(
                    "🔤 [TRANSLIT ENGINE] 문서 언어 '{}' 는 Qwen3.5-4B 언어 엔진의 대상 언어가 아니어서 Qwen3.5-2B + 발음 게이트로 음차합니다.",
                    doc_lang
                ),
            )
        }
    };
    if let Some(why) = runtime_failure(code) {
        return (
            TranslitEngine::Base2B,
            format!(
                "⚠️ [TRANSLIT ENGINE] {} 는 이번 세션에서 쓸 수 없습니다 ({}). 앱을 다시 시작하기 전까지 Qwen3.5-2B + 발음 게이트로 음차합니다.",
                code, why
            ),
        );
    }
    if let Some(why) = transient_shortage(code) {
        return (
            TranslitEngine::Base2B,
            format!(
                "⏳ [TRANSLIT ENGINE] {} 는 방금 VRAM 이 모자라 잠시 쉬고 있습니다 ({}). 이번 호출만 Qwen3.5-2B + 발음 게이트로 음차하고, 세션 전체를 2B 로 묶지 않습니다.",
                code, why
            ),
        );
    }
    if !is_ready(code) {
        let phase = if fetch {
            request_download(code, app, task_id)
        } else {
            state(code).phase
        };
        let st = state(code);
        let converting = files_ready(code);
        let line = match phase {
            DlPhase::Unavailable => format!(
                "🚫 [TRANSLIT ENGINE] {} 저장소에서 필수 파일을 받을 수 없습니다 ({}). 이 언어는 이번 세션 동안 Qwen3.5-2B + 발음 게이트로 음차합니다.",
                repo_id(code),
                st.error
            ),
            DlPhase::Failed => format!(
                "⚠️ [TRANSLIT ENGINE] {} 다운로드가 실패해 대기 중입니다 ({}). 약 {}분 뒤 다음 태스크에서 받은 곳부터 이어받습니다. 그동안 Qwen3.5-2B + 발음 게이트로 음차합니다.",
                repo_id(code),
                st.error,
                ((st.retry_at_ms - now_ms()).max(0) / 60_000) + 1
            ),
            DlPhase::Downloading if st.file == CONVERT_LABEL && st.total > 0 => format!(
                "🔧 [TRANSLIT ENGINE] {} 실행용 변환 {}% ({} / {}) — 변환하는 동안 음차는 Qwen3.5-2B + 발음 게이트로 진행하며, 끝나면 다음 캐시 미스부터 자동으로 4B 로 전환합니다.",
                repo_id(code),
                percent(st.done, st.total),
                gb(st.done),
                gb(st.total)
            ),
            DlPhase::Downloading if st.total > 0 => format!(
                "{} — 받는 동안 음차는 Qwen3.5-2B + 발음 게이트로 진행하며, 완료되면 다음 캐시 미스부터 자동으로 4B 로 전환합니다.",
                progress_line(code, &st)
            ),
            DlPhase::Ready => format!(
                "✅ [TRANSLIT ENGINE] {} 파일 준비를 방금 마쳤습니다. 다음 태스크부터 4B 를 검토합니다.",
                repo_id(code)
            ),
            DlPhase::Absent if converting => format!(
                "⚪ [TRANSLIT ENGINE] {} 파일은 받아 두었지만 실행용 변환(Q4_K_M GGUF)이 아직입니다. LLM 음차가 실제로 필요해지는 순간 백그라운드로 변환합니다. 지금은 Qwen3.5-2B + 발음 게이트로 진행합니다.",
                repo_id(code)
            ),
            DlPhase::Absent => format!(
                "⚪ [TRANSLIT ENGINE] {} 은 아직 받지 않았습니다. 이 문서 언어는 라틴 문자라 LLM 음차가 드물어, LLM 음차가 실제로 필요해지는 순간 백그라운드로 받습니다. 지금은 Qwen3.5-2B + 발음 게이트로 진행합니다.",
                repo_id(code)
            ),
            _ if converting => format!(
                "🔧 [TRANSLIT ENGINE] {} 파일은 준비되어 있어 실행용 변환(Q4_K_M GGUF, 첫 준비에 한 번)을 백그라운드로 진행합니다. 저장 위치 {}. 그동안 음차는 Qwen3.5-2B + 발음 게이트로 진행하며 작업을 멈출 필요가 없습니다.",
                repo_id(code),
                crate::model::lang_gguf::runtime_dir(&model_dir(code)).display()
            ),
            _ => format!(
                "📥 [TRANSLIT ENGINE] {} 가 설치되어 있지 않아 백그라운드 다운로드를 시작했습니다 (약 7.9GB · 저장 위치 {}). 받는 동안 음차는 Qwen3.5-2B + 발음 게이트로 진행하며 작업을 멈출 필요가 없습니다.",
                repo_id(code),
                model_dir(code).display()
            ),
        };
        return (TranslitEngine::Base2B, line);
    }
    if loader().is_none() {
        return (
            TranslitEngine::Base2B,
            format!(
                "🔌 [TRANSLIT ENGINE] {} 는 준비되었지만 Qwen3.5-4B 로더가 등록되지 않았습니다 (run() 의 register_loader). 이번 태스크는 Qwen3.5-2B + 발음 게이트로 음차합니다.",
                repo_id(code)
            ),
        );
    }
    (
        TranslitEngine::Lang4B { code: code.to_string() },
        format!(
            "🧠 [TRANSLIT ENGINE] 음차 엔진: {} (원본 · 출력 투영은 문서 언어의 행만) | 상주 예상 {}MB",
            code,
            resident_estimate_mb(code)
        ),
    )
}

pub fn lang_engine_available(doc_lang: &str) -> bool {
    match engine_code(doc_lang) {
        Some(c) => loader().is_some() && runtime_failure(c).is_none() && transient_shortage(c).is_none() && is_ready(c),
        None => false,
    }
}

pub fn engine_tag(doc_lang: &str) -> String {
    match engine_code(doc_lang) {
        Some(c) if lang_engine_available(doc_lang) => c.to_string(),
        _ => "2B".to_string(),
    }
}

pub fn prefetch(doc_lang: &str, app: &crate::sink::Sink, task_id: &str) -> Option<String> {
    if !needs_lang_engine(doc_lang) {
        return None;
    }
    let code = engine_code(doc_lang)?;
    if runtime_failure(code).is_some() {
        return None;
    }
    if is_ready(code) {
        return Some(format!(
            "🧠 [TRANSLIT ENGINE / PREFETCH] 문서 언어 '{}' 의 음차 엔진 {} 이 준비되어 있습니다. 음차 단계에서 바로 씁니다.",
            doc_lang,
            repo_id(code)
        ));
    }
    let phase = request_download(code, app, task_id);
    let st = state(code);
    let line = match phase {
        DlPhase::Queued => format!(
            "📥 [TRANSLIT ENGINE / PREFETCH] 문서 언어 '{}' 의 음차 엔진 {} 이 아직 없어 지금부터 백그라운드로 받습니다 (저장 위치 {}). 추출과 음차는 Qwen3.5-2B + 발음 게이트로 즉시 진행하며, 4B 준비가 끝나면 다음 캐시 미스부터 자동으로 4B 로 전환합니다.",
            doc_lang,
            repo_id(code),
            model_dir(code).display()
        ),
        DlPhase::Downloading if st.file == CONVERT_LABEL => format!(
            "🔧 [TRANSLIT ENGINE / PREFETCH] {} 실행용 변환이 진행 중입니다 ({}%). 음차는 Qwen3.5-2B 로 즉시 진행하며 완료 시 자동 전환합니다.",
            repo_id(code),
            percent(st.done, st.total)
        ),
        DlPhase::Downloading => format!(
            "{} — 음차는 Qwen3.5-2B 로 즉시 진행하며 완료 시 자동 전환합니다.",
            progress_line(code, &st)
        ),
        DlPhase::Failed => format!(
            "⚠️ [TRANSLIT ENGINE / PREFETCH] {} 이전 다운로드가 실패했습니다 ({}). 음차 단계에서 받은 곳부터 다시 이어받습니다.",
            repo_id(code),
            st.error
        ),
        DlPhase::Unavailable => format!(
            "🚫 [TRANSLIT ENGINE / PREFETCH] {} 저장소에서 필수 파일을 받을 수 없습니다 ({}). 이 언어는 이번 세션 동안 Qwen3.5-2B + 발음 게이트로 음차합니다.",
            repo_id(code),
            st.error
        ),
        DlPhase::Ready | DlPhase::Absent => format!(
            "⚪ [TRANSLIT ENGINE / PREFETCH] {} 상태 {:?}. 음차 단계에서 다시 확인합니다.",
            repo_id(code),
            phase
        ),
    };
    Some(line)
}

/// 🌟 [TRANSLIT ENGINE / VALUE] 음차할 값 하나를 언어별 4B 로 읽을지, 다국어 2B 로 읽을지 가립니다.
///
///  ── 왜 값마다 가르나 ──
///   (이 판단은 예전 언어별 4B(alphaedge-ai · 어휘 16,384)의 실측입니다. 지금 4B 는 원본 하나이고 출력 투영을 문서 언어
///   (현지 언어 + 영어)의 행만 남겨 같은 두 언어 음차를 합니다.) 언어별 4B 는 영어 기반에 문서 언어 하나를 더한 모델이라, 영어 단어를 문서 언어로
///   옮기는 두 언어 음차는 2B 보다 가볍고(임베딩 84MB vs 1,017MB) 정확했습니다. 예전에는 모든 값을 4B 로 읽고
///   게이트를 못 넘은 값만 2B 로 다시 읽었는데(SECOND READ), 그 2B 적재가 이미지 문서 한 건에 11초를 넘겼고
///   단일 언어 값에서는 2B 가 4B 보다 낫다는 근거가 없었습니다('Shorts' → 2B '스카우트' 도 발음 게이트에서 폐기).
///   그래서 엔진은 '4B 가 틀렸는가' 가 아니라 '값에 몇 개 언어가 섞였는가' 로 정합니다.
///
///  ── 무엇을 제3 언어로 보나 (LLM 이 실제로 읽는 글자만) ──
///   ① 문서 언어로 옮길 라틴 단어에 영어 알파벳 밖의 라틴 글자(é ü ñ ß ø …)가 있음 — 영어가 아닌 라틴 언어의 발음입니다.
///      문서 언어가 라틴 문자이면 그 글자는 문서 언어 자신의 것일 수 있어 보지 않습니다.
///   ② 비라틴 단어 중 any_ascii 로 읽지 못해 LLM 에 맡길 단어가 문서 언어도 라틴도 아닌 문자 체계입니다.
///      any_ascii 로 읽히는 비라틴 단어(키릴 · 가나 …)는 LLM 이 보지 않으므로 4B 를 막지 않습니다.
///   돌려주는 값은 2B 로 보내는 이유이고, None 이면 4B 하나로 끝냅니다.
pub fn translit_third_language(src: &str, doc_lang: &str) -> Option<String> {
    let native = native_scripts(doc_lang);
    let (non_latin, latin) = crate::nl_convert::split_words_by_script(src);
    if !native.contains(&ScriptKind::Latin) {
        let mut accented: Vec<char> = Vec::new();
        for c in latin.iter().flat_map(|w| w.chars()) {
            if !c.is_ascii() && script_kind(c) == Some(ScriptKind::Latin) && !accented.contains(&c) {
                accented.push(c);
            }
        }
        if !accented.is_empty() {
            return Some(format!(
                "영어 알파벳 밖의 라틴 글자 '{}' 가 있어 영어가 아닌 라틴 언어의 발음입니다",
                accented.iter().collect::<String>()
            ));
        }
    }
    if !non_latin.is_empty()
        && crate::nl_convert::try_any_ascii_transliteration(&non_latin.join(" ")).is_none()
        && crate::nl_convert::try_any_ascii_transliteration_words(&non_latin).is_none()
    {
        let foreign: std::collections::BTreeSet<ScriptKind> = non_latin
            .iter()
            .flat_map(|w| w.chars())
            .filter_map(script_kind)
            .filter(|k| *k != ScriptKind::Latin && !native.contains(k))
            .collect();
        if !foreign.is_empty() {
            return Some(format!("any_ascii 로 읽지 못한 제3 문자 체계 {:?} 가 있습니다", foreign));
        }
    }
    None
}

/// 이 아이템에서 언어별 4B 가 음차할 값의 수. 제3 언어가 섞인 값은 다국어 2B 가 맡으므로 세지 않습니다
/// (그런 값만 있는 문서는 4B 다운로드를 기다리거나 4B 를 음차 단계까지 붙잡아 둘 이유가 없습니다).
pub fn translit_demand(item: &Value, doc_lang: &str) -> usize {
    fn skip_key(k: &str) -> bool {
        let l = k.to_lowercase();
        l == "id" || l == "link" || l == "index" || l == "type" || l == "detail" || l == "digest"
            || l == "text" || l == "masked_text" || l == "mode" || l == "updated_at" || l == "created_at"
            || l.contains("url") || l.contains("link") || l.contains("image")
            || l.starts_with("rel_") || l.starts_with("reference_") || l.starts_with('_')
            || l.contains("insight") || l.contains("summary") || l.contains("analysis")
    }
    fn walk(v: &Value, doc_lang: &str, out: &mut usize) {
        match v {
            Value::Object(m) => {
                for (k, x) in logis_schema::json_order::sorted_iter(m) {
                    if skip_key(k) {
                        continue;
                    }
                    match x {
                        Value::String(s) => {
                            let t = s.trim();
                            let n = t.chars().count();
                            if n < 2 || n > 150 || t.contains("://") {
                                continue;
                            }
                            let digits = t.chars().filter(|c| c.is_ascii_digit()).count();
                            if digits * 2 >= n {
                                continue;
                            }
                            let (_, latin) = crate::nl_convert::split_words_by_script(t);
                            if latin.iter().any(|w| w.chars().filter(|c| c.is_ascii_alphabetic()).count() >= 2)
                                && translit_third_language(t, doc_lang).is_none()
                            {
                                *out += 1;
                            }
                        }
                        Value::Array(_) | Value::Object(_) => walk(x, doc_lang, out),
                        _ => {}
                    }
                }
            }
            Value::Array(a) => {
                for x in a.iter() {
                    walk(x, doc_lang, out);
                }
            }
            _ => {}
        }
    }
    let mut n = 0usize;
    walk(item, doc_lang, &mut n);
    n
}

pub async fn await_engine(
    doc_lang: &str,
    app: &crate::sink::Sink,
    task_id: &str,
    cancel: &std::sync::Arc<AtomicBool>,
    demand: usize,
) -> (TranslitEngine, String) {
    if !needs_lang_engine(doc_lang) {
        return resolve_engine(doc_lang, app, task_id, false);
    }
    let code = match engine_code(doc_lang) {
        Some(c) => c,
        None => return resolve_engine(doc_lang, app, task_id, false),
    };
    if is_ready(code) || runtime_failure(code).is_some() {
        return resolve_engine(doc_lang, app, task_id, true);
    }
    if demand == 0 {
        let phase = request_download(code, app, task_id);
        return (
            TranslitEngine::Base2B,
            format!(
                "⚪ [TRANSLIT ENGINE / WAIT SKIP] 이 문서의 값에는 라틴 문자 단어가 없어 LLM 음차가 필요하지 않습니다. {} 은 백그라운드로 계속 받고({:?}) 이번 태스크는 기다리지 않습니다.",
                repo_id(code),
                phase
            ),
        );
    }
    let started = Instant::now();
    // Phase 3-2 D4: Non-blocking default (`LOGIS_LANG4B_WAIT_SECS=0` → download in background, use Base2B now,
    // upgrade 1-time via `translit_cache.engine` once 4B is ready).
    let wait_budget_secs: u64 = std::env::var("LOGIS_LANG4B_WAIT_SECS")
        .ok()
        .and_then(|s| s.trim().parse::<u64>().ok())
        .unwrap_or(0);
    if wait_budget_secs == 0 {
        let phase = request_download(code, app, task_id);
        return (
            TranslitEngine::Base2B,
            format!(
                "⚡ [TRANSLIT ENGINE / NON-BLOCKING] {} 가 아직 준비되지 않았습니다({:?}). 백그라운드로 받고 이번 태스크는 Qwen3.5-2B 로 즉시 진행하며, 4B 준비 후 캐시를 1회 업그레이드합니다.",
                repo_id(code),
                phase
            ),
        );
    }
    let mut retries = 0u32;
    let mut last_beat = Instant::now();
    let _waiting = WaitGuard::new(task_id);
    announce(
        app,
        task_id,
        &format!(
            "⏸️ [TRANSLIT ENGINE / WAIT] 음차 단계에 도달했지만 {} 이 아직 준비되지 않았습니다 (라틴 단어를 가진 값 {}개 · 최대 대기 {}초).",
            repo_id(code),
            demand,
            wait_budget_secs
        ),
    );
    progress_card(app, task_id, "Model Download", &format!("Waiting for {}...", repo_name(code)));
    loop {
        if started.elapsed().as_secs() >= wait_budget_secs {
            return (
                TranslitEngine::Base2B,
                format!(
                    "⏱️ [TRANSLIT ENGINE / WAIT TIMEOUT] {}초 대기 상한 도달 → Qwen3.5-2B 로 즉시 진행합니다 ({} 백그라운드 계속).",
                    wait_budget_secs,
                    repo_id(code)
                ),
            );
        }
        if cancel.load(Ordering::Relaxed) {
            return (
                TranslitEngine::Base2B,
                format!(
                    "🛑 [TRANSLIT ENGINE / WAIT] 태스크가 취소되어 {} 대기를 중단합니다. 다운로드는 백그라운드에서 계속됩니다.",
                    repo_id(code)
                ),
            );
        }
        if is_ready(code) {
            break;
        }
        let st = state(code);
        match st.phase {
            DlPhase::Unavailable => {
                return (
                    TranslitEngine::Base2B,
                    format!(
                        "🚫 [TRANSLIT ENGINE / WAIT] {} 저장소에서 필수 파일을 받을 수 없습니다 ({}). 기다려도 해결되지 않으므로 이번 태스크는 Qwen3.5-2B + 발음 게이트로 음차합니다.",
                        repo_id(code),
                        st.error
                    ),
                );
            }
            DlPhase::Failed => {
                if runtime_failure(code).is_some() {
                    break;
                }
                if retries >= WAIT_RETRIES {
                    return (
                        TranslitEngine::Base2B,
                        format!(
                            "⚠️ [TRANSLIT ENGINE / WAIT] {} 다운로드를 {}번 다시 시도했지만 이어받지 못했습니다 ({}). 이번 태스크는 Qwen3.5-2B + 발음 게이트로 음차하고, 받은 부분(.part)은 다음 태스크가 이어받습니다.",
                            repo_id(code),
                            retries,
                            st.error
                        ),
                    );
                }
                retries += 1;
                set_state(code, |s| {
                    s.retry_at_ms = 0;
                });
                announce(
                    app,
                    task_id,
                    &format!(
                        "🔁 [TRANSLIT ENGINE / WAIT] 다운로드가 끊겨({}) 받은 곳부터 바로 이어받습니다 ({}/{}).",
                        st.error, retries, WAIT_RETRIES
                    ),
                );
                request_download(code, app, task_id);
            }
            DlPhase::Absent | DlPhase::Ready => {
                request_download(code, app, task_id);
            }
            DlPhase::Queued | DlPhase::Downloading => {}
        }
        if last_beat.elapsed().as_secs() >= WAIT_HEARTBEAT_SECS {
            last_beat = Instant::now();
            let st = state(code);
            let line = if st.file == CONVERT_LABEL {
                format!(
                    "🔧 [LANG-LLM] {} · {} {}% ({} / {})",
                    repo_name(code),
                    CONVERT_LABEL,
                    percent(st.done, st.total),
                    gb(st.done),
                    gb(st.total)
                )
            } else if st.total > 0 {
                progress_line(code, &st)
            } else {
                format!("📥 [LANG-LLM] {} · 연결 중 ({:?})", repo_name(code), st.phase)
            };
            announce(
                app,
                task_id,
                &format!("⏳ [TRANSLIT ENGINE / WAIT] {} · 대기 {}초", line, started.elapsed().as_secs()),
            );
            progress_card(
                app,
                task_id,
                "Model Download",
                &format!("{} {}%", if st.file == CONVERT_LABEL { CONVERT_LABEL } else { "Downloading" }, percent(st.done, st.total)),
            );
        }
        tokio::time::sleep(Duration::from_millis(WAIT_TICK_MS)).await;
    }
    let waited = started.elapsed().as_secs();
    crate::utils::score_dynamics::record_baseline("indexing.translit_engine_wait_secs", waited as f32);
    let (engine, status) = resolve_engine(doc_lang, app, task_id, true);
    announce(
        app,
        task_id,
        &format!("▶️ [TRANSLIT ENGINE / RESUME] {}초 기다린 뒤 음차를 같은 자리에서 이어 갑니다. {}", waited, status),
    );
    progress_card(app, task_id, "Handover", "Resuming transliteration...");
    (engine, status)
}

fn console_targets(task_id: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    if !task_id.is_empty() {
        out.push(task_id.to_string());
    }
    if let Ok(w) = WAITERS.lock() {
        for t in w.iter() {
            if !out.iter().any(|x| x == t) {
                out.push(t.clone());
            }
        }
    }
    out
}

fn announce(app: &crate::sink::Sink, task_id: &str, msg: &str) {
    println!("{}", msg);
    for t in console_targets(task_id) {
        let _ = app.emit(
            "task-console-log",
            json!({"task_id": t, "text": format!("{}\n", msg)}),
        );
    }
}

fn announce_fresh_line(app: &crate::sink::Sink, task_id: &str, msg: &str) {
    println!("\n{}", msg);
    for t in console_targets(task_id) {
        let _ = app.emit(
            "task-console-log",
            json!({"task_id": t, "text": format!("{}\n", msg)}),
        );
    }
}

struct WaitGuard(String);

impl WaitGuard {
    fn new(task_id: &str) -> Self {
        if !task_id.is_empty() {
            if let Ok(mut w) = WAITERS.lock() {
                w.push(task_id.to_string());
            }
        }
        WaitGuard(task_id.to_string())
    }
}

impl Drop for WaitGuard {
    fn drop(&mut self) {
        if let Ok(mut w) = WAITERS.lock() {
            if let Some(i) = w.iter().position(|x| *x == self.0) {
                w.remove(i);
            }
        }
    }
}

fn progress_card(app: &crate::sink::Sink, task_id: &str, category: &str, summary: &str) {
    if task_id.is_empty() {
        return;
    }
    let payload = json!({
        "task_id": task_id,
        "category": category,
        "summary": summary,
        "spinner": "📥"
    });
    let _ = app.emit("extraction-progress", &payload);
    crate::utils::logger::log_task_progress(app, task_id, &payload);
}

fn publish(app: &crate::sink::Sink, code: &str) {
    let _ = app.emit("lang-llm-status", status_json(code));
}

pub fn request_download(code: &str, app: &crate::sink::Sink, task_id: &str) -> DlPhase {
    if is_ready(code) {
        return DlPhase::Ready;
    }
    let st = state(code);
    match st.phase {
        DlPhase::Unavailable | DlPhase::Queued | DlPhase::Downloading => return st.phase,
        DlPhase::Failed if now_ms() < st.retry_at_ms => return DlPhase::Failed,
        _ => {}
    }
    set_state(code, |s| {
        s.phase = DlPhase::Queued;
        s.error.clear();
    });
    if let Ok(mut q) = QUEUE.lock() {
        if !q.iter().any(|(c, _, _)| c.as_str() == code) {
            q.push_back((code.to_string(), app.clone(), task_id.to_string()));
        }
    }
    spawn_worker_if_idle();
    DlPhase::Queued
}

fn spawn_worker_if_idle() {
    if WORKER.swap(true, Ordering::SeqCst) {
        return;
    }
    tokio::spawn(async {
        loop {
            let next = QUEUE.lock().ok().and_then(|mut q| q.pop_front());
            match next {
                Some((code, app, task_id)) => download_repo(&code, &app, &task_id).await,
                None => {
                    WORKER.store(false, Ordering::SeqCst);
                    let pending = QUEUE.lock().map(|q| !q.is_empty()).unwrap_or(false);
                    if pending && !WORKER.swap(true, Ordering::SeqCst) {
                        continue;
                    }
                    break;
                }
            }
        }
    });
}

enum DlError {
    Missing(u16),
    Failed(String),
}

fn content_range_total(res: &reqwest::Response) -> Option<u64> {
    res.headers()
        .get(reqwest::header::CONTENT_RANGE)
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.rsplit('/').next())
        .and_then(|t| t.trim().parse::<u64>().ok())
}

fn backoff_secs(attempt: u32) -> u64 {
    match attempt {
        0 | 1 => 0,
        2 => 3,
        3 => 10,
        _ => 30,
    }
}

async fn download_file(
    client: &reqwest::Client,
    code: &str,
    file: &str,
    dir: &Path,
    app: &crate::sink::Sink,
    task_id: &str,
) -> Result<u64, DlError> {
    use futures::StreamExt;
    use tokio::io::AsyncWriteExt;

    let dst = dir.join(file);
    if let Ok(m) = std::fs::metadata(&dst) {
        if m.len() > 0 {
            return Ok(m.len());
        }
    }
    let part = dir.join(format!("{}.part", file));
    let url = file_url(code, file);
    let mut last_err = String::new();

    for attempt in 1..=FILE_ATTEMPTS {
        let wait = backoff_secs(attempt);
        if wait > 0 {
            tokio::time::sleep(Duration::from_secs(wait)).await;
        }
        let have = std::fs::metadata(&part).map(|m| m.len()).unwrap_or(0);
        let mut req = client.get(&url);
        if have > 0 {
            req = req.header(reqwest::header::RANGE, format!("bytes={}-", have));
        }
        let res = match tokio::time::timeout(Duration::from_secs(CHUNK_TIMEOUT_SECS), req.send()).await {
            Ok(Ok(r)) => r,
            Ok(Err(e)) => {
                last_err = e.to_string();
                continue;
            }
            Err(_) => {
                last_err = format!("{}초 동안 응답 헤더가 오지 않았습니다", CHUNK_TIMEOUT_SECS);
                continue;
            }
        };
        let status = res.status().as_u16();
        if matches!(status, 401 | 403 | 404) {
            return Err(DlError::Missing(status));
        }
        if status == 416 {
            let remote = match client
                .get(&url)
                .header(reqwest::header::RANGE, "bytes=0-0")
                .send()
                .await
            {
                Ok(r) => content_range_total(&r),
                Err(_) => None,
            };
            if remote == Some(have) {
                if dst.exists() {
                    let _ = std::fs::remove_file(&dst);
                }
                if std::fs::rename(&part, &dst).is_ok() {
                    return Ok(have);
                }
            }
            let _ = std::fs::remove_file(&part);
            last_err = "HTTP 416 (이어받기 범위가 서버 파일과 맞지 않아 처음부터 다시 받습니다)".to_string();
            continue;
        }
        if !(200..300).contains(&status) {
            last_err = format!("HTTP {}", status);
            continue;
        }
        let resumed = status == 206 && have > 0;
        let total = if resumed {
            content_range_total(&res).unwrap_or(0)
        } else {
            res.content_length().unwrap_or(0)
        };
        let loud = total >= PROGRESS_MIN_BYTES;
        let mut done = if resumed { have } else { 0 };
        let opened = if resumed {
            tokio::fs::OpenOptions::new().append(true).open(&part).await
        } else {
            tokio::fs::File::create(&part).await
        };
        let mut f = match opened {
            Ok(f) => f,
            Err(e) => {
                last_err = format!("임시 파일 열기 실패: {}", e);
                continue;
            }
        };
        set_state(code, |s| {
            s.phase = DlPhase::Downloading;
            s.file = file.to_string();
            s.done = done;
            s.total = total;
            s.bytes_per_sec = 0.0;
        });
        if resumed && loud {
            announce(
                app,
                task_id,
                &format!(
                    "↪️ [LANG-LLM] {} 이어받기: 이미 받은 {} 다음부터 계속합니다.",
                    file,
                    gb(have)
                ),
            );
        }
        let started = Instant::now();
        let mut session_bytes: u64 = 0;
        let mut next_mark = if total > 0 {
            (percent(done, total) / PROGRESS_STEP) * PROGRESS_STEP + PROGRESS_STEP
        } else {
            u64::MAX
        };
        let mut stream = res.bytes_stream();
        let mut broken: Option<String> = None;
        loop {
            match tokio::time::timeout(Duration::from_secs(CHUNK_TIMEOUT_SECS), stream.next()).await {
                Err(_) => {
                    broken = Some(format!("{}초 동안 데이터가 오지 않았습니다", CHUNK_TIMEOUT_SECS));
                    break;
                }
                Ok(None) => break,
                Ok(Some(Err(e))) => {
                    broken = Some(e.to_string());
                    break;
                }
                Ok(Some(Ok(chunk))) => {
                    if let Err(e) = f.write_all(&chunk).await {
                        broken = Some(format!("디스크 기록 실패: {}", e));
                        break;
                    }
                    done += chunk.len() as u64;
                    session_bytes += chunk.len() as u64;
                    let bps = session_bytes as f64 / started.elapsed().as_secs_f64().max(0.001);
                    set_state(code, |s| {
                        s.done = done;
                        s.bytes_per_sec = bps;
                    });
                    if loud && percent(done, total) >= next_mark {
                        next_mark = (percent(done, total) / PROGRESS_STEP) * PROGRESS_STEP + PROGRESS_STEP;
                        announce_fresh_line(app, task_id, &progress_line(code, &state(code)));
                        publish(app, code);
                    }
                }
            }
        }
        let _ = f.flush().await;
        drop(f);
        if let Some(e) = broken {
            last_err = e;
            continue;
        }
        let written = std::fs::metadata(&part).map(|m| m.len()).unwrap_or(0);
        if total > 0 && written != total {
            last_err = format!("크기 불일치 {} / {}", written, total);
            continue;
        }
        if dst.exists() {
            let _ = std::fs::remove_file(&dst);
        }
        if let Err(e) = std::fs::rename(&part, &dst) {
            last_err = format!("파일 이름 확정 실패: {}", e);
            continue;
        }
        return Ok(written);
    }
    Err(DlError::Failed(last_err))
}

fn fail(code: &str, app: &crate::sink::Sink, task_id: &str, why: &str) {
    set_state(code, |s| {
        s.phase = DlPhase::Failed;
        s.error = why.to_string();
        s.retry_at_ms = now_ms() + FAIL_RETRY_SECS * 1000;
    });
    publish(app, code);
    announce(
        app,
        task_id,
        &format!(
            "⚠️ [LANG-LLM] {} 다운로드 실패: {} — 받은 부분은 .part 로 남겨 둡니다. 음차 단계에서 기다리는 태스크는 바로 이어받기를 다시 시도하고, 기다리는 태스크가 없으면 {}분 뒤 다음 태스크에서 이어받습니다.",
            repo_id(code),
            why,
            FAIL_RETRY_SECS / 60
        ),
    );
}

async fn download_repo(code: &str, app: &crate::sink::Sink, task_id: &str) {
    let dir = model_dir(code);
    if files_ready(code) {
        finish_repo(code, app, task_id).await;
        return;
    }
    if let Err(e) = std::fs::create_dir_all(&dir) {
        fail(code, app, task_id, &format!("모델 폴더를 만들 수 없습니다: {}", e));
        return;
    }
    let client = reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(20))
        .build()
        .unwrap_or_else(|_| reqwest::Client::new());
    set_state(code, |s| {
        s.phase = DlPhase::Downloading;
        s.error.clear();
    });
    publish(app, code);
    announce(
        app,
        task_id,
        &format!(
            "📥 [LANG-LLM] {} 백그라운드 다운로드를 시작합니다. 저장 위치: {} | 필수 파일 {:?} | 추출 및 음차는 Qwen3.5-2B + 발음 게이트로 즉시 진행되며, 다운로드와 변환이 끝나면 다음 음차부터 자동으로 4B 로 전환합니다. 직접 받을 필요는 없습니다.",
            repo_id(code),
            dir.display(),
            LANG_LLM_REQUIRED
        ),
    );
    for file in LANG_LLM_FILES.iter() {
        let required = LANG_LLM_REQUIRED.contains(file);
        match download_file(&client, code, file, &dir, app, task_id).await {
            Ok(_) => {}
            Err(DlError::Missing(status)) if !required => {
                announce(
                    app,
                    task_id,
                    &format!(
                        "⚪ [LANG-LLM] 선택 파일 {} 이 저장소에 없습니다 (HTTP {}). 필수 파일이 아니므로 건너뜁니다.",
                        file, status
                    ),
                );
            }
            Err(DlError::Missing(status)) => {
                set_state(code, |s| {
                    s.phase = DlPhase::Unavailable;
                    s.error = format!("{} HTTP {}", file, status);
                });
                publish(app, code);
                announce(
                    app,
                    task_id,
                    &format!(
                        "🚫 [LANG-LLM] {} 의 필수 파일 {} 을 받을 수 없습니다 (HTTP {}). 이 언어는 이번 세션 동안 Qwen3.5-2B + 발음 게이트로 음차합니다.",
                        repo_id(code),
                        file,
                        status
                    ),
                );
                return;
            }
            Err(DlError::Failed(e)) if !required => {
                announce(
                    app,
                    task_id,
                    &format!(
                        "⚠️ [LANG-LLM] 선택 파일 {} 을 받지 못했습니다 ({}). 필수 파일이 아니므로 계속합니다.",
                        file, e
                    ),
                );
            }
            Err(DlError::Failed(e)) => {
                fail(code, app, task_id, &format!("{}: {}", file, e));
                return;
            }
        }
    }
    if !files_ready(code) {
        fail(code, app, task_id, "필수 파일 또는 가중치 용량 검증에 실패했습니다");
        return;
    }
    finish_repo(code, app, task_id).await;
}

async fn finish_repo(code: &str, app: &crate::sink::Sink, task_id: &str) {
    if !convert_runtime(code, app, task_id).await {
        return;
    }
    let dir = model_dir(code);
    // Optional disk reclamation: when `LOGIS_KEEP_SAFETENSORS=0` and READY.json + runtime GGUF are verified,
    // delete original BF16 `.safetensors` shards (~7.9 GB) to free disk space.
    let keep_shards = std::env::var("LOGIS_KEEP_SAFETENSORS")
        .map(|v| !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "false" | "off" | "no"))
        .unwrap_or(true);
    if !keep_shards && crate::model::lang_gguf::runtime_ready(&dir) {
        if let Ok(rd) = std::fs::read_dir(&dir) {
            for e in rd.flatten() {
                let p = e.path();
                if p.extension().and_then(|s| s.to_str()) == Some("safetensors") {
                    let _ = std::fs::remove_file(&p);
                }
            }
        }
    }
    set_state(code, |s| {
        s.phase = DlPhase::Ready;
        s.error.clear();
    });
    publish(app, code);
    let next = if loader().is_some() {
        "다음 음차 캐시 미스부터 이 모델로 전환합니다."
    } else {
        "Qwen3.5-4B 로더가 등록되기 전까지는 Qwen3.5-2B + 발음 게이트로 진행합니다."
    };
    announce(
        app,
        task_id,
        &format!(
            "✅ [LANG-LLM] {} 준비 완료 (원본 가중치 {} → 실행 파일 {}). {}",
            repo_id(code),
            gb(weight_bytes(&dir)),
            gb(crate::model::lang_gguf::runtime_bytes(&dir)),
            next
        ),
    );
}

async fn convert_runtime(code: &str, app: &crate::sink::Sink, task_id: &str) -> bool {
    let dir = model_dir(code);
    if crate::model::lang_gguf::runtime_ready(&dir) {
        return true;
    }
    announce(
        app,
        task_id,
        &format!(
            "🔧 [LANG-LLM] {} 를 Qwen3.5 런타임이 읽는 GGUF(Q4_K_M 규칙)로 변환합니다. 저장 위치: {} | 원본 safetensors 는 그대로 두고 첫 준비에 한 번만 수행합니다. 음차 단계에서 기다리는 태스크는 변환이 끝나는 즉시 4B 로 이어 갑니다.",
            repo_id(code),
            crate::model::lang_gguf::runtime_dir(&dir).display()
        ),
    );
    set_state(code, |s| {
        s.phase = DlPhase::Downloading;
        s.file = CONVERT_LABEL.to_string();
        s.done = 0;
        s.total = 0;
        s.bytes_per_sec = 0.0;
    });
    publish(app, code);
    let (c, a, t) = (code.to_string(), app.clone(), task_id.to_string());
    let started = Instant::now();
    let joined = tokio::task::spawn_blocking(move || {
        let next_mark = std::sync::atomic::AtomicU64::new(PROGRESS_STEP);
        crate::model::lang_gguf::prepare(&model_dir(&c), &|done, total| {
            let bps = done as f64 / started.elapsed().as_secs_f64().max(0.001);
            set_state(&c, |s| {
                s.done = done;
                s.total = total;
                s.bytes_per_sec = bps;
            });
            let pct = percent(done, total);
            if total > 0 && pct >= next_mark.load(Ordering::SeqCst) {
                next_mark.store((pct / PROGRESS_STEP) * PROGRESS_STEP + PROGRESS_STEP, Ordering::SeqCst);
                announce_fresh_line(
                    &a,
                    &t,
                    &format!(
                        "🔧 [LANG-LLM] {} · {} {}% ({} / {}) · 남은 약 {}",
                        repo_name(&c),
                        CONVERT_LABEL,
                        pct,
                        gb(done),
                        gb(total),
                        eta(total.saturating_sub(done), bps)
                    ),
                );
                publish(&a, &c);
            }
        })
    })
    .await;
    let err = match joined {
        Ok(Ok(_)) => {
            announce(
                app,
                task_id,
                &format!(
                    "✅ [LANG-LLM] {} 변환 완료 ({} · {}초).",
                    repo_name(code),
                    gb(crate::model::lang_gguf::runtime_bytes(&dir)),
                    started.elapsed().as_secs()
                ),
            );
            return true;
        }
        Ok(Err(e)) => format!("{:#}", e),
        Err(e) => e.to_string(),
    };
    let why = format!("Q4_K_M 변환 실패: {}", err);
    mark_runtime_failure(code, &why);
    set_state(code, |s| {
        s.phase = DlPhase::Failed;
        s.error = why.clone();
        s.retry_at_ms = now_ms() + FAIL_RETRY_SECS * 1000;
    });
    publish(app, code);
    announce(
        app,
        task_id,
        &format!(
            "⚠️ [LANG-LLM] {} {} — 받은 원본 파일은 그대로 두었습니다. 이번 세션 동안은 Qwen3.5-2B + 발음 게이트로 음차하고, 앱을 다시 시작하면 변환을 다시 시도합니다.",
            repo_id(code),
            why
        ),
    );
    false
}

fn installed_codes() -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    if model_dir(LANG_ENGINE).is_dir() {
        out.push(LANG_ENGINE.to_string());
    }
    if let Ok(m) = STATES.lock() {
        for k in m.keys() {
            if !out.iter().any(|c| c == k) {
                out.push(k.clone());
            }
        }
    }
    out.sort();
    out
}

pub fn status_json(code: &str) -> Value {
    let st = state(code);
    json!({
        "code": code,
        "repo": repo_id(code),
        "dir": model_dir(code).to_string_lossy(),
        "phase": format!("{:?}", st.phase),
        "ready": is_ready(code),
        "files_ready": files_ready(code),
        "runtime_file": crate::model::lang_gguf::runtime_gguf(&model_dir(code)).to_string_lossy(),
        "runtime_bytes": crate::model::lang_gguf::runtime_bytes(&model_dir(code)),
        "file": st.file,
        "done": st.done,
        "total": st.total,
        "percent": percent(st.done, st.total),
        "bytes_per_sec": st.bytes_per_sec,
        "error": st.error,
        "loader_linked": loader().is_some(),
        "runtime_failure": runtime_failure(code),
    })
}

pub fn status_report(doc_lang: Option<&str>) -> Value {
    if let Some(code) = doc_lang.and_then(engine_code) {
        return status_json(code);
    }
    let langs: Vec<Value> = installed_codes().iter().map(|c| status_json(c)).collect();
    json!({
        "languages": langs,
        "loader_linked": loader().is_some(),
    })
}

const ROUTE_MIN_LETTERS: usize = 8;
const ROUTE_MIN_NATIVE: f32 = 0.60;
const ROUTE_MAX_OTHER: f32 = 0.02;
const ROUTE_MAX_EXPANSION: f32 = 1.50;
const ROUTE_MAX_LOST: usize = 0;
const ROUTE_PASS_FLOOR: f32 = 0.55;
const ROUTE_BASE_MARGIN: f32 = 0.10;
const ROUTE_PROBE_EVERY: u64 = 10;
const ROUTE_SAMPLE_CHARS: usize = 4000;
const SHORTAGE_COOLDOWN_SECS: i64 = 120;

static SHORTAGE: Lazy<Mutex<HashMap<String, (i64, String)>>> = Lazy::new(|| Mutex::new(HashMap::new()));
static ROUTE_TOKENIZERS: Lazy<Mutex<HashMap<String, Option<std::sync::Arc<tokenizers::Tokenizer>>>>> =
    Lazy::new(|| Mutex::new(HashMap::new()));
static ROUTE_SKIPS: Lazy<Mutex<HashMap<String, u64>>> = Lazy::new(|| Mutex::new(HashMap::new()));
static QUERY_ROUTE: Lazy<Mutex<Option<String>>> = Lazy::new(|| Mutex::new(None));

pub fn mark_transient_shortage(code: &str, why: &str) {
    if let Ok(mut m) = SHORTAGE.lock() {
        m.insert(code.to_string(), (now_ms() + SHORTAGE_COOLDOWN_SECS * 1000, why.to_string()));
    }
}

pub fn transient_shortage(code: &str) -> Option<String> {
    let mut m = SHORTAGE.lock().ok()?;
    let now = now_ms();
    let active = m.get(code).map(|(until, why)| (*until, why.clone()));
    match active {
        Some((until, why)) if until > now => Some(format!(
            "{} · 약 {}초 뒤 다시 시도합니다",
            why,
            ((until - now) / 1000).max(1)
        )),
        Some(_) => {
            m.remove(code);
            None
        }
        None => None,
    }
}

pub use logis_pug::scripts::{ScriptKind, script_kind, native_scripts, ScriptMix, script_mix};






fn route_tokenizer(path: &Path) -> Option<std::sync::Arc<tokenizers::Tokenizer>> {
    let key = path.to_string_lossy().to_string();
    if let Ok(m) = ROUTE_TOKENIZERS.lock() {
        if let Some(t) = m.get(&key) {
            return t.clone();
        }
    }
    let loaded = tokenizers::Tokenizer::from_file(path).ok().map(std::sync::Arc::new);
    if let Ok(mut m) = ROUTE_TOKENIZERS.lock() {
        m.insert(key, loaded.clone());
    }
    loaded
}

fn char_loss(expected: &str, got: &str) -> usize {
    let mut counts: HashMap<char, i64> = HashMap::new();
    for c in expected.chars().filter(|c| !c.is_whitespace()) {
        *counts.entry(c).or_insert(0) += 1;
    }
    for c in got.chars().filter(|c| !c.is_whitespace()) {
        *counts.entry(c).or_insert(0) -= 1;
    }
    counts.values().filter(|v| **v > 0).map(|v| *v as usize).sum()
}

#[derive(Clone, Copy, Debug)]
pub struct TokenFit {
    pub lang_tokens: usize,
    pub ref_tokens: usize,
    pub lost_chars: usize,
}

impl TokenFit {
    pub fn expansion(&self) -> f32 {
        self.lang_tokens as f32 / self.ref_tokens.max(1) as f32
    }
}

pub fn token_fit_with(lang_tok: &tokenizers::Tokenizer, ref_tok: &tokenizers::Tokenizer, sample: &str) -> Result<TokenFit, String> {
    let text: String = sample.chars().take(ROUTE_SAMPLE_CHARS).collect();
    let enc = lang_tok
        .encode(text.as_str(), false)
        .map_err(|e| format!("4B 토크나이저 인코딩 실패: {}", e))?;
    let ids: Vec<u32> = enc.get_ids().to_vec();
    let back = lang_tok
        .decode(&ids, false)
        .map_err(|e| format!("4B 토크나이저 디코딩 실패: {}", e))?;
    let enc_ref = ref_tok
        .encode(text.as_str(), false)
        .map_err(|e| format!("기준 토크나이저 인코딩 실패: {}", e))?;
    let ref_ids: Vec<u32> = enc_ref.get_ids().to_vec();
    let ref_back = ref_tok
        .decode(&ref_ids, false)
        .map_err(|e| format!("기준 토크나이저 디코딩 실패: {}", e))?;
    Ok(TokenFit {
        lang_tokens: ids.len(),
        ref_tokens: ref_ids.len(),
        lost_chars: char_loss(&ref_back, &back),
    })
}

static TOK_SHA_CACHE: Lazy<Mutex<HashMap<PathBuf, Option<String>>>> =
    Lazy::new(|| Mutex::new(HashMap::new()));

fn tokenizer_sha256(path: &Path) -> Option<String> {
    if let Ok(m) = TOK_SHA_CACHE.lock() {
        if let Some(v) = m.get(path) {
            return v.clone();
        }
    }
    let sha = std::fs::read(path)
        .ok()
        .map(|b| logis_llm::lang_gguf::sha256_bytes(&b));
    if let Ok(mut m) = TOK_SHA_CACHE.lock() {
        m.insert(path.to_path_buf(), sha.clone());
    }
    sha
}

pub fn token_fit(code: &str, sample: &str, reference: &Path) -> Result<TokenFit, String> {
    let lang_path = model_dir(code).join("tokenizer.json");
    // Phase 3-2 D3: When 4B and reference share byte-identical tokenizer.json, skip BPE round-trip!
    if let (Some(h1), Some(h2)) = (tokenizer_sha256(&lang_path), tokenizer_sha256(reference)) {
        if h1 == h2 {
            return Ok(TokenFit {
                lang_tokens: 1,
                ref_tokens: 1,
                lost_chars: 0,
            });
        }
    }
    let lang_tok = route_tokenizer(&lang_path)
        .ok_or_else(|| format!("{} 를 읽지 못했습니다", lang_path.display()))?;
    let ref_tok = route_tokenizer(reference)
        .ok_or_else(|| format!("기준 토크나이저 {} 를 읽지 못했습니다", reference.display()))?;
    token_fit_with(&lang_tok, &ref_tok, sample)
}

#[derive(Clone, Debug)]
pub struct RouteVerdict {
    pub code: Option<String>,
    pub line: String,
    /// SDS 통과율로 닫힌 경로를 관측용으로 한 번 연 판정인지 (`ROUTE_PROBE_EVERY` 번째마다)
    pub probe: bool,
}

fn bump_skip(axis: &str) -> u64 {
    match ROUTE_SKIPS.lock() {
        Ok(mut m) => {
            let e = m.entry(axis.to_string()).or_insert(0);
            *e += 1;
            *e
        }
        Err(_) => 1,
    }
}

pub fn closed_verdict(track: &str, step: &str, code: Option<&str>, why: &str) -> RouteVerdict {
    crate::utils::score_dynamics::record_baseline(&format!("{}.lang4b_route.{}", track, step), 0.0);
    RouteVerdict {
        code: None,
        line: format!(
            "🧭 [LANG ROUTE] {}.{} | 기존 모델 유지 ({}) — {}",
            track,
            step,
            code.map(|c| format!("{} 후보", c)).unwrap_or_else(|| "대응 4B 없음".to_string()),
            why
        ),
        probe: false,
    }
}

/// Phase 3-2 D3: Re-enable `search.commerce_verify` when ASCII identifiers are intact (full-vocab or verified Core12).
/// Only blocks if explicitly opted out (`LOGIS_COMMERCE_VERIFY_4B=0`).
pub fn step_contract_block(track: &str, step: &str) -> Option<&'static str> {
    match (track, step) {
        ("search", "commerce_verify") => {
            let blocked = std::env::var("LOGIS_COMMERCE_VERIFY_4B")
                .map(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "false" | "off" | "no"))
                .unwrap_or(false);
            if blocked {
                Some("LOGIS_COMMERCE_VERIFY_4B=0 으로 닫혀 있습니다.")
            } else {
                None
            }
        }
        _ => None,
    }
}

fn latin_4b_synthesis_enabled() -> bool {
    !matches!(
        std::env::var("LOGIS_LATIN_4B_ROUTE")
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase()
            .as_str(),
        "0" | "false" | "off" | "no"
    )
}

pub fn route_verdict(track: &str, step: &str, doc_lang: &str, sample: &str, reference: &Path) -> RouteVerdict {
    let code = match engine_code(doc_lang) {
        Some(c) => c,
        None => {
            return closed_verdict(track, step, None, &format!("문서 언어 '{}' 는 현재 4B 언어 엔진 커버리지({:?})의 대상 언어가 아닙니다", doc_lang, active_coverage()))
        }
    };
    if let Some(why) = step_contract_block(track, step) {
        return closed_verdict(track, step, Some(code), why);
    }
    let native = native_scripts(doc_lang);
    if native.is_empty() {
        return closed_verdict(track, step, Some(code), "이 언어의 문자 체계 정보를 찾을 수 없어 단일 언어를 판정할 수 없습니다");
    }
    let is_latin = native.contains(&ScriptKind::Latin);
    if is_latin {
        // Phase 3-2 D1: Open `*_synthesis` on Latin Core12 languages when `LOGIS_LATIN_4B_ROUTE` is enabled
        // and `whatlang` detects reliable Latin text.
        let allow_latin_synth = step.ends_with("_synthesis")
            && latin_4b_synthesis_enabled()
            && logis_pug::scripts::lang_spec(doc_lang)
                .is_some_and(|s| s.tier == logis_pug::scripts::LangTier::Core12);
        if !allow_latin_synth {
            return closed_verdict(
                track,
                step,
                Some(code),
                &format!("문서 언어 '{}' 는 라틴 문자를 쓰므로 non-synthesis 단계는 기존 모델로 둡니다", doc_lang),
            );
        }
    }
    if let Some(why) = runtime_failure(code) {
        return closed_verdict(track, step, Some(code), &format!("이번 세션에서 쓸 수 없는 모델입니다 ({})", why));
    }
    if let Some(why) = transient_shortage(code) {
        return closed_verdict(track, step, Some(code), &format!("직전 적재가 VRAM 부족으로 물러났습니다 ({})", why));
    }
    if loader().is_none() || !is_ready(code) {
        return closed_verdict(track, step, Some(code), "모델 파일·실행용 변환이 준비되지 않았습니다. 이 단계는 모델을 받거나 기다리지 않습니다");
    }
    let mix = script_mix(sample, &native);
    if mix.letters < ROUTE_MIN_LETTERS {
        return closed_verdict(track, step, Some(code), &format!("판정할 글자가 {}자뿐입니다 (기준 {}자)", mix.letters, ROUTE_MIN_LETTERS));
    }
    if mix.other_share() > ROUTE_MAX_OTHER {
        return closed_verdict(
            track,
            step,
            Some(code),
            &format!("문서 언어도 라틴도 아닌 제3 문자 체계가 {:.1}% 섞였습니다 (기준 {:.1}%)", mix.other_share() * 100.0, ROUTE_MAX_OTHER * 100.0),
        );
    }
    if !is_latin && mix.native_share() < ROUTE_MIN_NATIVE {
        return closed_verdict(
            track,
            step,
            Some(code),
            &format!("문서 언어 문자 비율 {:.1}% 가 기준 {:.1}% 미만입니다 (라틴 {:.1}%)", mix.native_share() * 100.0, ROUTE_MIN_NATIVE * 100.0, mix.latin_share() * 100.0),
        );
    }
    let fit = match token_fit(code, sample, reference) {
        Ok(f) => f,
        Err(why) => return closed_verdict(track, step, Some(code), &why),
    };
    if fit.lost_chars > ROUTE_MAX_LOST {
        return closed_verdict(
            track,
            step,
            Some(code),
            &format!("4B 토크나이저가 이 문서 글자 {}자를 원래대로 되돌리지 못합니다 (토크나이저에 없는 글자)", fit.lost_chars),
        );
    }
    crate::utils::score_dynamics::record_baseline(&format!("{}.lang4b_expansion", track), fit.expansion());
    let sheet_like: String = sample
        .lines()
        .map(|l| l.trim())
        .filter(|l| !l.is_empty())
        .take(9)
        .collect::<Vec<_>>()
        .join("\n");
    let prompt_probe = crate::prompts::extract_synthesis_field_prompt_native("", "general_insight", "", doc_lang, &sheet_like);
    let prompt_fit = token_fit(code, &prompt_probe, reference).ok();
    if let Some(pf) = prompt_fit.as_ref() {
        crate::utils::score_dynamics::record_baseline(&format!("{}.lang4b_prompt_expansion", track), pf.expansion());
    }
    if fit.expansion() > ROUTE_MAX_EXPANSION {
        return closed_verdict(
            track,
            step,
            Some(code),
            &format!(
                "같은 글을 4B 는 {}토큰, 기준 토크나이저는 {}토큰으로 읽습니다 ({:.2}배 > {:.2}배). 라틴 단어가 잘게 쪼개지는 문서라 4B 의 약점 구간입니다",
                fit.lang_tokens,
                fit.ref_tokens,
                fit.expansion(),
                ROUTE_MAX_EXPANSION
            ),
        );
    }
    // Phase 3-2 D3: Isolate SDS pass keys by `engine_fp` so stale legacy AlphaEdge failures never poison the current engine.
    let fp = engine_fp(code);
    let pass_axis = format!("{}.lang4b@{}_pass.{}", track, fp, step);
    let base_axis = format!("{}.qwen3_pass.{}", track, step);
    let mut probe = String::new();
    if let Some((recent, _, n)) = crate::utils::score_dynamics::adaptive_recent(&pass_axis) {
        let (floor, basis) = match crate::utils::score_dynamics::adaptive_recent(&base_axis) {
            Some((_, base_mean, base_n)) => (
                base_mean - ROUTE_BASE_MARGIN,
                format!("같은 검증을 거친 Qwen3 통과율 {:.2} (관측 {}건) - {:.2}", base_mean, base_n, ROUTE_BASE_MARGIN),
            ),
            None => (ROUTE_PASS_FLOOR, format!("Qwen3 비교 관측이 아직 없어 고정 하한 {:.2}", ROUTE_PASS_FLOOR)),
        };
        if recent < floor {
            let k = bump_skip(&pass_axis);
            if k % ROUTE_PROBE_EVERY != 0 {
                return closed_verdict(
                    track,
                    step,
                    Some(code),
                    &format!(
                        "SDS {} 최근 통과율 {:.2} < 기준 {:.2} ({}) · 관측 {}건. 관측용 재시도까지 {}회 남았습니다",
                        pass_axis,
                        recent,
                        floor,
                        basis,
                        n,
                        ROUTE_PROBE_EVERY - k % ROUTE_PROBE_EVERY
                    ),
                );
            }
            probe = format!(" | SDS 통과율 {:.2} < 기준 {:.2} 로 닫힌 경로를 관측용으로 한 번 엽니다", recent, floor);
        }
    }
    let prompt_note = prompt_fit
        .map(|pf| {
            format!(
                " | 요약 프롬프트 모양(영문 지시문 + 값 9줄) 기준 4B {} / 기준 {} = {:.2}배 (관측만)",
                pf.lang_tokens,
                pf.ref_tokens,
                pf.expansion()
            )
        })
        .unwrap_or_default();
    RouteVerdict {
        code: Some(code.to_string()),
        probe: !probe.is_empty(),
        line: format!(
            "🧭 [LANG ROUTE] {}.{} | {} 로 보냅니다 | 문자 비율 문서언어 {:.1}% · 라틴 {:.1}% · 기타 {:.1}% (글자 {}자) | 토큰 4B {} / 기준 {} = {:.2}배 · 왕복 손실 0자{}{}",
            track,
            step,
            code,
            mix.native_share() * 100.0,
            mix.latin_share() * 100.0,
            mix.other_share() * 100.0,
            mix.letters,
            fit.lang_tokens,
            fit.ref_tokens,
            fit.expansion(),
            prompt_note,
            probe
        ),
    }
}

pub fn record_engine_outcome(track: &str, step: &str, lang: bool, pass: bool) {
    let key = if lang {
        format!("{}.lang4b@{}_pass.{}", track, engine_fp(LANG_ENGINE), step)
    } else {
        format!("{}.qwen3_pass.{}", track, step)
    };
    crate::utils::score_dynamics::record_baseline(&key, if pass { 1.0 } else { 0.0 });
}

pub fn record_route_outcome(track: &str, step: &str, pass: bool) {
    record_engine_outcome(track, step, true, pass);
}

pub fn synthesis_drop_axis(lang: bool) -> &'static str {
    if lang {
        "commerce.synthesis_sentence_drop.lang4b"
    } else {
        "commerce.synthesis_sentence_drop"
    }
}

/// 🌟 [SYNTHESIS PRE-LOAD GATE] SDS 폐기율 게이트가 닫힌 요약 패스를 생성 모델을 올리기 전에 어떻게 처리할지.
///
///  ── 무엇이 문제였나 ──
///   요약 패스는 엔진을 올린 뒤에야(임베딩 반환 · 생성 모델 적재) 게이트를 보고, 닫혀 있으면 첫 요약 하나만
///   관측용으로 만들고 나머지를 비웠습니다. 엔진이 내려가 있던 목록은 요약 한 건을 위해 전환 비용을 그대로 냈습니다.
///  ── 왜 관측을 없애지 않는가 ──
///   그 한 건이 이 게이트를 다시 여는 유일한 입력입니다(최근 폐기율 링). 아예 건너뛰면 게이트는 영원히 닫힙니다.
///   그래서 엔진이 이미 올라와 있으면 예전처럼 관측하고, 내려가 있으면 LANG ROUTE 와 같은 주기
///   (`ROUTE_PROBE_EVERY` 번째마다)로만 올려 관측합니다. 경로 판정 자체가 관측용으로 연 것이면 그 차례를 존중합니다.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SynthesisEntry {
    /// 엔진이 이미 상주 중 → 전환 없이 첫 요약 하나를 관측용으로 만듭니다
    ObserveResident,
    /// 엔진은 없지만 관측 차례(경로 관측 또는 주기) → 올려서 첫 요약 하나를 만듭니다
    ObserveProbe,
    /// 엔진을 올리지 않고 이번 목록의 요약을 모두 비워 둡니다
    Skip,
}

/// 게이트가 닫힌 요약 패스의 진입 판정. `probe_axis` 의 닫힌 판정 횟수는 엔진이 없고 경로 관측도 아닐 때만 셉니다.
/// 돌려주는 두 번째 값은 Skip 일 때 다음 관측용 적재까지 남은 횟수입니다.
pub fn synthesis_entry(engine_resident: bool, route_probe: bool, probe_axis: &str) -> (SynthesisEntry, u64) {
    if engine_resident {
        return (SynthesisEntry::ObserveResident, 0);
    }
    if route_probe {
        return (SynthesisEntry::ObserveProbe, 0);
    }
    let k = bump_skip(probe_axis);
    if k % ROUTE_PROBE_EVERY == 0 {
        (SynthesisEntry::ObserveProbe, 0)
    } else {
        (SynthesisEntry::Skip, ROUTE_PROBE_EVERY - k % ROUTE_PROBE_EVERY)
    }
}

/// 모델 적재(`HoldGate::hold()` / VRAM 전환) 이전에 SDS 폐기율 게이트를 조기 평가합니다.
/// 반환값이 `Some((SynthesisEntry::Skip, ..))` 이면 호출부는 모델을 적재하지 않고 즉시 반환해야 합니다.
pub fn evaluate_sds_preload_gate(
    routed_lang: bool,
    step: &str,
    skip_drop: f32,
    engine_resident: bool,
    route_probe: bool,
) -> Option<(SynthesisEntry, u64, f32, u64)> {
    let axis = synthesis_drop_axis(routed_lang);
    let (recent, _, n) = crate::utils::score_dynamics::adaptive_recent(axis)?;
    if recent < skip_drop {
        return None;
    }
    let probe_axis = format!("{axis}|{step}");
    let (entry, left) = synthesis_entry(engine_resident, route_probe, &probe_axis);
    Some((entry, left, recent, n))
}

pub struct LangSession {
    code: String,
    _binding: TranslitBinding,
}

impl LangSession {
    pub fn code(&self) -> &str {
        &self.code
    }

    pub fn label(&self) -> String {
        format!("{} (원본 · 문서 언어 어휘)", self.code)
    }
}

pub fn open_session(code: &str) -> Option<LangSession> {
    let binding = bind_translit(code);
    if !binding.is_bound() {
        return None;
    }
    Some(LangSession {
        code: code.to_string(),
        _binding: binding,
    })
}

pub struct QueryRoute {
    _session: Option<LangSession>,
}

impl QueryRoute {
    pub fn open(code: Option<String>) -> QueryRoute {
        let session = code.as_deref().and_then(open_session);
        if let Ok(mut g) = QUERY_ROUTE.lock() {
            *g = session.as_ref().map(|s| s.code.clone());
        }
        QueryRoute { _session: session }
    }
}

impl Drop for QueryRoute {
    fn drop(&mut self) {
        if let Ok(mut g) = QUERY_ROUTE.lock() {
            *g = None;
        }
    }
}

pub fn query_route() -> Option<String> {
    QUERY_ROUTE.lock().ok().and_then(|g| g.clone())
}

pub fn close_query_route(why: &str) {
    if let Ok(mut g) = QUERY_ROUTE.lock() {
        if let Some(code) = g.take() {
            println!(
                "[LANG ROUTE] ⚠️ 이번 질의의 {} 검증 경로를 닫고 Qwen3 로 이어 갑니다: {}",
                code, why
            );
        }
    }
}

pub fn record_query_value(pass: bool) {
    record_engine_outcome("search", "commerce_verify", query_route().is_some(), pass);
}

pub fn query_engine_label() -> String {
    match query_route() {
        Some(code) => code.to_string(),
        None => "Qwen3".to_string(),
    }
}

fn key_distance(a: &str, b: &str) -> usize {
    let a: Vec<char> = a.trim().to_lowercase().chars().collect();
    let b: Vec<char> = b.trim().to_lowercase().chars().collect();
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    let mut cur: Vec<usize> = vec![0; b.len() + 1];
    for i in 1..=a.len() {
        cur[0] = i;
        for j in 1..=b.len() {
            let sub = prev[j - 1] + usize::from(a[i - 1] != b[j - 1]);
            cur[j] = sub.min(prev[j] + 1).min(cur[j - 1] + 1);
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    prev[b.len()]
}

fn key_tolerance(expected: &str) -> usize {
    let n = expected.chars().count();
    if n >= 10 {
        2
    } else if n >= 4 {
        1
    } else {
        0
    }
}

fn repair_keys_into(v: &mut Value, expected: &[String], fixed: &mut Vec<(String, String)>) {
    match v {
        Value::Object(map) => {
            let keys: Vec<String> = logis_schema::json_order::sorted_keys(map).cloned().collect();
            for k in keys {
                if expected.iter().any(|e| e == &k) {
                    continue;
                }
                let mut best: Option<(usize, &String)> = None;
                let mut tie = false;
                for e in expected.iter() {
                    if map.contains_key(e) {
                        continue;
                    }
                    let d = key_distance(&k, e);
                    if d > key_tolerance(e) {
                        continue;
                    }
                    match best {
                        Some((bd, _)) if d > bd => {}
                        Some((bd, _)) if d == bd => tie = true,
                        _ => {
                            best = Some((d, e));
                            tie = false;
                        }
                    }
                }
                if let (Some((_, e)), false) = (best, tie) {
                    if let Some(val) = map.remove(&k) {
                        map.insert(e.clone(), val);
                        fixed.push((k.clone(), e.clone()));
                    }
                }
            }
            for (_, child) in logis_schema::json_order::sorted_iter_mut(map) {
                repair_keys_into(child, expected, fixed);
            }
        }
        Value::Array(items) => {
            for child in items.iter_mut() {
                repair_keys_into(child, expected, fixed);
            }
        }
        _ => {}
    }
}

pub fn repair_json_keys(v: &mut Value, expected: &[String]) -> Vec<(String, String)> {
    let mut fixed: Vec<(String, String)> = Vec::new();
    repair_keys_into(v, expected, &mut fixed);
    fixed
}

pub fn prompt_json_keys(prompt: &str) -> Vec<String> {
    let re = match regex::Regex::new(r#""([A-Za-z_][A-Za-z0-9_]{0,48})"\s*:"#) {
        Ok(r) => r,
        Err(_) => return Vec::new(),
    };
    let mut out: Vec<String> = Vec::new();
    for cap in re.captures_iter(prompt) {
        let k = cap[1].to_string();
        if !out.contains(&k) {
            out.push(k);
        }
    }
    out
}

pub fn json_structured(v: &Value) -> bool {
    match v {
        Value::Object(m) => !m.is_empty(),
        Value::Array(a) => !a.is_empty(),
        _ => false,
    }
}

pub fn normalize_lang_json(raw: &str, expected: &[String]) -> (String, Vec<(String, String)>) {
    let mut v = crate::parsing::parse_json_from_llm(raw);
    if !json_structured(&v) {
        return (raw.to_string(), Vec::new());
    }
    let fixed = if expected.is_empty() { Vec::new() } else { repair_json_keys(&mut v, expected) };
    let text = serde_json::to_string(&logis_schema::json_order::Sorted(&v)).unwrap_or_else(|_| raw.to_string());
    (text, fixed)
}


#[cfg(test)]
mod translit_engine_tests {
    //! 🌟 [TRANSLIT ENGINE / VALUE] 값마다 언어별 4B · 다국어 2B 를 가르는 규칙.
    use super::*;

    #[test]
    fn english_and_the_document_language_stay_on_the_language_model() {
        for (v, lang) in [
            ("Goods Sold", "ko"),
            ("360 Footwear", "ko"),
            ("T-Shirt", "korean"),
            ("삼성 Electronics", "ko"),
            ("John Smith", "ja"),
        ] {
            assert_eq!(translit_third_language(v, lang), None, "'{}' ({})", v, lang);
        }
    }

    #[test]
    fn a_third_language_goes_to_the_multilingual_model() {
        for (v, lang) in [("Müller GmbH", "ko"), ("Nestlé Korea", "korean"), ("Société Générale", "ja")] {
            assert!(translit_third_language(v, lang).is_some(), "'{}' ({})", v, lang);
        }
        // 문서 언어가 라틴 문자면 악센트는 그 언어 자신의 글자일 수 있습니다.
        assert_eq!(translit_third_language("Société Générale", "fr"), None);
        // any_ascii 로 읽히는 키릴 단어는 LLM 이 보지 않으므로 4B 를 막지 않습니다(LLM 은 'Trading' 만 읽습니다).
        assert_eq!(translit_third_language("Москва Trading", "ko"), None);
    }

    #[test]
    fn demand_counts_only_values_the_language_model_reads() {
        let item = json!({
            "description": "T-Shirt",
            "maker": "Müller GmbH",
            "origin": "독일",
            "hs_code": "6109100000"
        });
        assert_eq!(translit_demand(&item, "ko"), 1);
    }
}

#[cfg(test)]
mod variant_dir_tests {
    use super::*;

    #[test]
    fn the_twelve_language_build_lies_beside_the_original() {
        let since = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let root = std::env::temp_dir().join(format!("logis-variant-{}-{since}", std::process::id()));
        for name in ["Qwen3.5-4B", "Qwen3.5-4B-lc-trim-ko+en-k32768-v1", "Qwen3.5-4B-lc-trim-all12-k65536-v1", "Qwen3.5-4B-lc-trim-all12-k65536-v2"] {
            std::fs::create_dir_all(root.join(name)).unwrap();
        }
        assert_eq!(trimmed_dir(&root, LANG_ENGINE), None, "검증표가 없는 폴더는 쓰지 않는다");
        for name in ["Qwen3.5-4B-lc-trim-ko+en-k32768-v1", "Qwen3.5-4B-lc-trim-all12-k65536-v1", "Qwen3.5-4B-lc-trim-all12-k65536-v2"] {
            std::fs::write(root.join(name).join("trim_manifest.json"), "{}").unwrap();
        }
        assert_eq!(trimmed_dir(&root, LANG_ENGINE), Some(root.join("Qwen3.5-4B-lc-trim-all12-k65536-v2")));
        assert_eq!(trimmed_dir(&root, "Qwen3.5-2B"), None);
        assert!(wants_trimmed("core12") && !wants_trimmed("") && !wants_trimmed("full"));
    }
}
