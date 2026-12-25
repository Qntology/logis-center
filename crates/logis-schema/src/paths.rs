//! 앱 데이터 폴더와 그 아래 작업 폴더 (Tauri 없이 정함: LOGIS_APP_DIR 또는 OS 의 로컬 데이터 폴더/logis-center).
//! 예전 앱 utils/paths.rs 를 통째로 옮겼고, 모델 생성 루프가 보는 중단 신호(예전 utils/sync_utils.rs)도 여기 둡니다.

use std::fs;
use std::path::{Path, PathBuf};

/// 🌟 [misc_utils.rs에서 이동] 앱 데이터 루트 디렉토리 반환
///   LOGIS_APP_DIR 이 있으면 그 폴더를 씁니다. 합성 데이터 평가가 사용자의 DB · SDS 원장을 건드리지 않게 합니다.
pub fn get_app_dir() -> std::path::PathBuf {
    if let Some(dir) = std::env::var_os("LOGIS_APP_DIR").filter(|v| !v.is_empty()) {
        let path = std::path::PathBuf::from(dir);
        let _ = std::fs::create_dir_all(&path);
        return path;
    }
    if let Some(mut path) = dirs::data_local_dir() {
        path.push("logis-center");
        let _ = std::fs::create_dir_all(&path);
        path
    } else {
        let path = std::path::PathBuf::from("logis-center-data");
        let _ = std::fs::create_dir_all(&path);
        path
    }
}

/// 모델 폴더의 이름: 지금 이름(원본 저장소 이름), 예전 판이 완성된 GGUF 를 받아 두던 이름
pub const QWEN3_DIRS: [&str; 2] = ["Qwen3-0.6B", "Qwen3-0.6B-Instruct-gguf"];
pub const QWEN35_DIRS: [&str; 2] = ["Qwen3.5-2B", "Qwen3.5-2B-Instruct-gguf"];

/// 모델 하나의 폴더. 원본은 premium-discount · louis-vision 과 함께 쓰는 폴더에 한 번만 받는다
/// (`premium_discount_manifest::models`). DB · KV 캐시 · 원장 · 설정은 [`get_app_dir`] 에 따로 있다.
///
/// `LOGIS_APP_DIR` 로 평가할 때는 그 폴더의 `models` 를 먼저 본다.
pub fn model_dir(names: &[&str], complete: impl Fn(&Path) -> bool) -> PathBuf {
    if std::env::var_os("LOGIS_APP_DIR").is_some_and(|v| !v.is_empty()) {
        let own = get_app_dir().join("models");
        if let Some(dir) = names.iter().map(|name| own.join(name)).find(|dir| complete(dir)) {
            return dir;
        }
    }
    premium_discount_manifest::models::Store::open().place(names, complete)
}

/// 가중치가 폴더 바로 아래에 있는가: 원본 safetensors, 또는 예전 판이 받은 GGUF
pub fn has_weights(dir: &Path) -> bool {
    let weights = |p: &Path| p.extension().is_some_and(|e| e == "safetensors" || e == "gguf") && !p.to_string_lossy().contains("mmproj");
    fs::read_dir(dir).is_ok_and(|files| files.flatten().any(|e| weights(&e.path()) && e.metadata().is_ok_and(|m| m.len() > 10_000_000)))
}

pub fn embedding_dir() -> PathBuf {
    model_dir(&[crate::embed_space::EMBED_MODEL_DIR_NAME], |dir| ["model.safetensors", "config.json", "tokenizer.json"].iter().all(|f| dir.join(f).is_file()))
}

/// Qwen3-0.6B 의 대화 틀 · 토크나이저 설정. 앱이 고친 것이 앱 폴더에 있으면 그것을, 없으면 원본을 쓴다. 함께 쓰는 원본 폴더에는
/// 앱의 설정을 쓰지 않는다.
pub fn qwen3_settings_dir(model: &Path) -> PathBuf {
    let own = get_app_dir().join("models").join(QWEN3_DIRS[1]);
    if own.join("tokenizer_config.json").is_file() && own.join("tokenizer.json").is_file() && own.join("config.json").is_file() {
        own
    } else {
        model.to_path_buf()
    }
}

pub fn get_app_tmp_root() -> PathBuf {
    // [STRICT] All temporary files must be collected in the "tmp" folder in the project root
    let path = get_app_dir().join("tmp");
    if !path.exists() {
        let _ = fs::create_dir_all(&path);
    }
    path
}

pub fn get_kv_dir() -> PathBuf {
    let path = get_app_tmp_root().join("kv");
    if !path.exists() { let _ = fs::create_dir_all(&path); }
    path
}

pub fn get_task_data_dir() -> PathBuf {
    let path = get_app_tmp_root().join("task_data");
    if !path.exists() { let _ = fs::create_dir_all(&path); }
    path
}

pub fn get_task_specific_dir(task_id: &str) -> PathBuf {
    let path = get_task_data_dir().join(task_id);
    if !path.exists() { let _ = fs::create_dir_all(&path); }
    path
}

pub fn get_logs_dir() -> PathBuf {
    let path = get_app_tmp_root().join("logs");
    if !path.exists() { let _ = fs::create_dir_all(&path); }
    path
}

pub fn get_pug_logs_dir(task_id: &str) -> PathBuf {
    let path = get_logs_dir().join("pug").join(task_id);
    if !path.exists() { let _ = fs::create_dir_all(&path); }
    path
}

pub fn get_task_log_file(task_id: &str) -> PathBuf {
    let path = get_logs_dir().join("tasks");
    if !path.exists() { let _ = fs::create_dir_all(&path); }
    path.join(format!("{}.jsonl", task_id))
}

pub fn get_stop_signal_file() -> PathBuf {
    get_app_tmp_root().join("EXTRACTION_STOPPED")
}

// --- GLOBAL EXTRACTION CONTROL (예전 앱 utils/sync_utils.rs, 그 전엔 misc_utils.rs) ---
pub fn is_extraction_stopped() -> bool {
    get_stop_signal_file().exists()
}

pub fn set_extraction_stop_signal(stopped: bool) {
    let file = get_stop_signal_file();
    if stopped {
        let _ = std::fs::File::create(file);
    } else {
        let _ = std::fs::remove_file(file);
    }
}

/// Initialize all necessary directories
pub fn init_directories() {
    let _ = get_kv_dir();
    let _ = get_task_data_dir();
    let _ = get_logs_dir();
}

/// 끝난 작업의 중간 계산(KV)을 지웁니다. 서류 한 장이 220MB 를 남기고 앱을 끌 때까지 아무도 지우지 않아, 100장을 읽으면 디스크 22GB 가 찼습니다.
/// 아직 열려 있어 지우지 못한 것은 다음 작업이 끝날 때 다시 지웁니다.
pub fn remove_task_kv(task_id: &str) {
    static LEFT: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());
    let Ok(mut left) = LEFT.lock() else { return };
    if !task_id.is_empty() && !left.iter().any(|known| known == task_id) {
        left.push(task_id.to_string());
    }
    let root = get_kv_dir();
    left.retain(|id| !remove_sessions(&root, id));
}

/// The sessions of a task are called after it: `T-1`, `T-1_base`, `T-1_p2_items`, `T-1.safetensors`, but not `T-10`. True when nothing is left.
fn remove_sessions(root: &Path, task_id: &str) -> bool {
    let of_the_task = |name: &str| name.strip_prefix(task_id).is_some_and(|rest| rest.is_empty() || rest.starts_with(['_', '.']));
    let Ok(entries) = fs::read_dir(root) else { return true };
    let mut gone = true;
    for entry in entries.flatten().filter(|entry| of_the_task(&entry.file_name().to_string_lossy())) {
        let path = entry.path();
        gone &= if path.is_dir() { fs::remove_dir_all(&path) } else { fs::remove_file(&path) }.is_ok();
    }
    gone
}

/// Cleanup temporary directories (called on startup or shutdown)
pub fn cleanup_temp_dirs() {
    let kv = get_kv_dir();
    let data = get_task_data_dir();
    let logs = get_logs_dir();

    let _ = fs::remove_dir_all(&kv);
    let _ = fs::remove_dir_all(&data);
    let _ = fs::remove_dir_all(&logs);

    let _ = fs::create_dir_all(&kv);
    let _ = fs::create_dir_all(&data);
    let _ = fs::create_dir_all(&logs);
}

/// Copy model configuration files (excluding .gguf) from source to destination
pub fn copy_model_configs(src: &std::path::Path, dst: &std::path::Path) -> std::io::Result<()> {
    if !src.exists() {
        return Ok(());
    }
    std::fs::create_dir_all(dst)?;
    for entry in std::fs::read_dir(src)? {
        let entry = entry?;
        let path = entry.path();
        let dest_path = dst.join(entry.file_name());

        if path.is_dir() {
            copy_model_configs(&path, &dest_path)?;
        } else {
            let file_name = entry.file_name().to_string_lossy().to_string();
            // .gguf 파일은 용량이 크므로 제외 (config, json, jinja, txt 등만 복사)
            if !file_name.ends_with(".gguf") && !dest_path.exists() {
                let _ = std::fs::copy(&path, &dest_path);
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_finished_task_leaves_no_calculations_behind() {
        let root = std::env::temp_dir().join(format!("logis_kv_{}", std::process::id()));
        for name in ["T-1", "T-1_base", "T-1_p2_items", "T-10", "T-10_p1_header", "other"] {
            fs::create_dir_all(root.join(name).join("inference")).unwrap();
        }
        fs::write(root.join("T-1.safetensors"), b"x").unwrap();
        assert!(remove_sessions(&root, "T-1"));
        let mut left: Vec<String> = fs::read_dir(&root).unwrap().flatten().map(|entry| entry.file_name().to_string_lossy().into_owned()).collect();
        left.sort();
        assert_eq!(left, ["T-10", "T-10_p1_header", "other"], "T-10 is another task");
        fs::remove_dir_all(&root).unwrap();
        assert!(remove_sessions(&root, "T-10"), "nothing to remove is no failure");
    }
}
