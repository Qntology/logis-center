//! 원본 모델 내려받기. 세 앱이 함께 쓰는 폴더(`premium_discount_manifest::models`)에 한 번만 받는다.
//!
//! 커밋 · 크기 · SHA-256 을 고정한다. embeddinggemma-2 는 premium-discount · louis-vision 과 같은 커밋이어야 한다: 다르면 한쪽이 잘못된
//! 파일로 보고 다시 받는다. 받는 중에는 `<파일>.part` 에 쓰고 끊기면 이어받으며, 해시가 맞을 때만 제 이름으로 옮긴다.

use anyhow::{bail, Context, Result};
use futures::StreamExt;
use premium_discount_manifest::{hash_prefix, hex, models, part_path, Digest, Sha256};
use std::path::{Path, PathBuf};
use tokio::io::AsyncWriteExt;

use crate::utils::paths;

pub struct Pinned {
    pub repo: &'static str,
    pub revision: &'static str,
    /// (이름, 바이트 수, SHA-256)
    pub files: &'static [(&'static str, u64, &'static str)],
}

/// Qwen/Qwen3-0.6B @ c1899de (2026-12-24, Hugging Face 의 해시)
const QWEN3: Pinned = Pinned {
    repo: "Qwen/Qwen3-0.6B",
    revision: "c1899de289a04d12100db370d81485cdf75e47ca",
    files: &[
        ("config.json", 726, "660db3b73d788119c04535e48cf9be5f55bc3100841a718637ae695b442f27dd"),
        ("generation_config.json", 239, "2325da0f15bb848e018c5ae071b7943332e9f871d6b60e2ed22ca97d4cb993d2"),
        ("tokenizer.json", 11_422_654, "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"),
        ("tokenizer_config.json", 9_732, "d5d09f07b48c3086c508b30d1c9114bd1189145b74e982a265350c923acd8101"),
        ("model.safetensors", 1_503_300_328, "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"),
    ],
};

/// Qwen/Qwen3.5-2B @ 15852e8 (2026-12-24, Hugging Face 의 해시)
const QWEN35: Pinned = Pinned {
    repo: "Qwen/Qwen3.5-2B",
    revision: "15852e8c16360a2fea060d615a32b45270f8a8fc",
    files: &[
        ("config.json", 2_908, "ed1c1723241f23f7f4e23430759cbd7dcfb4103cbdfe052bfe7626b57c2615b4"),
        ("tokenizer.json", 12_807_982, "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42"),
        ("tokenizer_config.json", 16_709, "49e2b6e395f959f077f1e992b338919c0d4a9732fc6e613995e06557f843500c"),
        ("chat_template.jinja", 7_755, "273d8e0e683b885071fb17e08d71e5f2a5ddfb5309756181681de4f5a1822d80"),
        ("preprocessor_config.json", 390, "27225450ac9c6529872ee1924fcb0962ff5634834f817040f444118116f4e516"),
        ("model.safetensors.index.json", 64_460, "aca8afed9da75b0f050b408d270766fd77627f1af401e240f61c3b47d0db02f9"),
        ("model.safetensors-00001-of-00001.safetensors", 4_548_221_488, "aa33250c4fc64891ddfaba3a314fd9542ea371843c387178b425fbcc5ed680b1"),
    ],
};

/// google/embeddinggemma-2 @ f9972ac (2026-12-24, Hugging Face 의 해시)
const EMBEDDING: Pinned = Pinned {
    repo: "google/embeddinggemma-2",
    revision: "f9972ac22e696a105c482202646979e33e4b5a1e",
    files: &[
        ("config.json", 4_455, "b8f1e9931b57fbc054acdb445c41765d55b0074c58d145fa82839941ad1b5bb3"),
        ("tokenizer.json", 32_170_510, "4d777ef5bdc1aa36227abdfb77c3e49e7b9c892d16e1b6bda41c393504828be4"),
        ("model.safetensors", 1_488_915_288, "197a32965d4b1105faf060417baa899e193fb73cd401f42ec9295234d5553d79"),
    ],
};

/// 화면이 쓰는 이름의 원본과 그것을 두는 폴더. 예전 판이 GGUF 를 받아 둔 폴더에는 받지 않는다.
pub fn original(name: &str) -> Option<(&'static Pinned, PathBuf)> {
    Some(match name {
        "Qwen3" => (&QWEN3, paths::model_dir(&paths::QWEN3_DIRS[..1], paths::has_weights)),
        "Qwen3.5" => (&QWEN35, paths::model_dir(&paths::QWEN35_DIRS[..1], paths::has_weights)),
        "Embedding" => (&EMBEDDING, paths::embedding_dir()),
        _ => return None,
    })
}

/// `dir` 에 없는 파일을 받는다. `on_bytes(받은 바이트, 전체)`.
pub async fn fetch(model: &'static Pinned, dir: &Path, on_bytes: impl Fn(u64, u64)) -> Result<()> {
    let folder = dir.to_path_buf();
    // 다른 앱이 같은 모델을 받고 있으면 끝나기를 기다린다
    let _guard = tokio::task::spawn_blocking(move || models::lock(&folder)).await??;
    let total = model.files.iter().map(|f| f.1).sum();
    let mut before = 0;
    let client = reqwest::Client::new();
    for (name, size, sha256) in model.files {
        let target = dir.join(name);
        if std::fs::metadata(&target).map(|m| m.len()).ok() != Some(*size) {
            fetch_file(&client, model, &target, name, *size, sha256, &|have| on_bytes(before + have, total)).await.with_context(|| format!("{} {name}", model.repo))?;
        }
        before += size;
        on_bytes(before, total);
    }
    Ok(())
}

async fn fetch_file(client: &reqwest::Client, model: &Pinned, target: &Path, name: &str, size: u64, sha256: &str, on_bytes: &impl Fn(u64)) -> Result<()> {
    let part = part_path(target);
    let mut have = std::fs::metadata(&part).map(|m| m.len()).unwrap_or(0);
    let mut hasher = Sha256::new();
    if have > size {
        have = 0;
    }
    if have > 0 {
        let (path, n) = (part.clone(), have);
        hasher = tokio::task::spawn_blocking(move || {
            let mut h = Sha256::new();
            hash_prefix(&path, n, &mut h).map(|()| h)
        })
        .await??;
    }
    if have < size {
        let mut request = client.get(format!("https://huggingface.co/{}/resolve/{}/{name}", model.repo, model.revision));
        if have > 0 {
            request = request.header(reqwest::header::RANGE, format!("bytes={have}-"));
        }
        let response = request.send().await?.error_for_status()?;
        let resumed = have > 0 && response.status() == reqwest::StatusCode::PARTIAL_CONTENT;
        if !resumed {
            (have, hasher) = (0, Sha256::new());
        }
        let mut file = tokio::fs::OpenOptions::new().create(true).write(true).append(resumed).truncate(!resumed).open(&part).await?;
        let mut stream = response.bytes_stream();
        while let Some(chunk) = stream.next().await {
            let chunk = chunk?;
            have += chunk.len() as u64;
            if have > size {
                break;
            }
            file.write_all(&chunk).await?;
            hasher.update(&chunk);
            on_bytes(have);
        }
        file.sync_all().await?;
    }
    if have < size {
        bail!("연결이 끊겼습니다 ({have} / {size} 바이트). 다시 받으면 이어서 받습니다");
    }
    if have != size || hex(&hasher.finalize()) != sha256 {
        // 다음에는 처음부터 받도록 비운다
        std::fs::File::create(&part)?;
        bail!("받은 파일이 고정한 원본과 다릅니다");
    }
    std::fs::rename(&part, target)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn originals_are_pinned_and_nothing_ready_made_is_fetched() {
        for (name, repo) in [("Qwen3", "Qwen/Qwen3-0.6B"), ("Qwen3.5", "Qwen/Qwen3.5-2B"), ("Embedding", "google/embeddinggemma-2")] {
            let (model, _) = original(name).unwrap();
            assert_eq!((model.repo, model.revision.len()), (repo, 40));
            assert!(model.files.iter().any(|f| f.0.ends_with(".safetensors")));
            for (file, size, sha256) in model.files {
                assert!(!file.ends_with(".gguf") && *size > 0 && premium_discount_manifest::is_sha256_hex(sha256), "{file}");
                premium_discount_manifest::safe_relative(file).unwrap();
            }
        }
        assert!(original("unknown").is_none());
    }
}
