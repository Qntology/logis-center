//! Unified `GM2P` (v2, 768d, BLAKE3 Role-isolated) phrase anchor cache for `doc_vision`.

use once_cell::sync::Lazy;
use premium_discount_distill::role::{gm2p_cache_key_u64, EmbedRoleId};
use std::collections::HashMap;
use std::io::{Read, Write};
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, RwLock};

pub use logis_schema::embed_space::{EMBED_DIM, EMBED_SPACE_TAG};

const CACHE_MAGIC: u32 = 0x474D_3250; // "GM2P"
const CACHE_VERSION: u32 = 2;
const MAX_RECORDS: usize = 50_000;

pub struct PhraseCache {
    dim: usize,
    path: PathBuf,
    mem: RwLock<HashMap<u64, Arc<Vec<f32>>>>,
    hits: AtomicUsize,
    misses: AtomicUsize,
    loaded: RwLock<bool>,
}

impl PhraseCache {
    fn new(path: PathBuf, dim: usize) -> Self {
        Self {
            dim,
            path,
            mem: RwLock::new(HashMap::new()),
            hits: AtomicUsize::new(0),
            misses: AtomicUsize::new(0),
            loaded: RwLock::new(false),
        }
    }

    pub fn key_of(phrase: &str) -> u64 {
        Self::key_with(phrase, crate::doc_vision::quant_fingerprint_suffix().as_deref())
    }

    /// Vision-heatmap anchor phrases use `EmbedRoleId::Query` (`task: search result | query: {phrase}`),
    /// isolated via BLAKE3 from symmetric (`Similarity`) and `Document` spaces.
    pub fn key_with(phrase: &str, suffix: Option<&str>) -> u64 {
        Self::key_with_role(phrase, EmbedRoleId::Query, suffix)
    }

    pub fn key_with_role(phrase: &str, role: EmbedRoleId, suffix: Option<&str>) -> u64 {
        let plan = suffix.unwrap_or("default");
        gm2p_cache_key_u64(EMBED_SPACE_TAG, plan, role, phrase)
    }

    fn ensure_loaded(&self) {
        {
            if *self.loaded.read().unwrap() {
                return;
            }
        }
        let mut loaded = self.loaded.write().unwrap();
        if *loaded {
            return;
        }
        *loaded = true;

        let mut f = match std::fs::File::open(&self.path) {
            Ok(f) => f,
            Err(_) => return,
        };
        let mut head = [0u8; 16];
        if f.read_exact(&mut head).is_err() {
            return;
        }
        let magic = u32::from_le_bytes([head[0], head[1], head[2], head[3]]);
        let ver = u32::from_le_bytes([head[4], head[5], head[6], head[7]]);
        let dim = u32::from_le_bytes([head[8], head[9], head[10], head[11]]) as usize;
        if magic != CACHE_MAGIC || ver != CACHE_VERSION || dim != self.dim {
            let _ = std::fs::remove_file(&self.path);
            println!("[DOC-VISION-PHRASE] Cache schema mismatch; resetting anchors_768.bin.");
            return;
        }

        let rec = 8 + self.dim * 4;
        let mut buf = Vec::new();
        if f.read_to_end(&mut buf).is_err() {
            return;
        }
        let mut map = self.mem.write().unwrap();
        let mut n = 0usize;
        let mut off = 0usize;
        while off + rec <= buf.len() {
            let key = u64::from_le_bytes([
                buf[off], buf[off + 1], buf[off + 2], buf[off + 3],
                buf[off + 4], buf[off + 5], buf[off + 6], buf[off + 7],
            ]);
            let mut v = Vec::with_capacity(self.dim);
            let base = off + 8;
            for k in 0..self.dim {
                let p = base + k * 4;
                v.push(f32::from_le_bytes([buf[p], buf[p + 1], buf[p + 2], buf[p + 3]]));
            }
            map.insert(key, Arc::new(v));
            n += 1;
            off += rec;
        }
        println!(
            "[DOC-VISION-PHRASE] Restored {} anchors ({:.1} MB) from {:?}",
            n,
            (n * rec) as f64 / 1e6,
            self.path
        );
    }

    pub fn get(&self, phrase: &str) -> Option<Arc<Vec<f32>>> {
        self.ensure_loaded();
        let k = Self::key_of(phrase);
        let hit = self.mem.read().unwrap().get(&k).cloned();
        match hit {
            Some(v) => {
                self.hits.fetch_add(1, Ordering::Relaxed);
                Some(v)
            }
            None => {
                self.misses.fetch_add(1, Ordering::Relaxed);
                None
            }
        }
    }

    pub fn put_batch(&self, items: &[(String, Arc<Vec<f32>>)]) {
        if items.is_empty() {
            return;
        }
        self.ensure_loaded();

        let mut fresh: Vec<(u64, &Arc<Vec<f32>>)> = Vec::with_capacity(items.len());
        {
            let mut map = self.mem.write().unwrap();
            if map.len() >= MAX_RECORDS {
                println!(
                    "[DOC-VISION-PHRASE] Reached max limit {} anchors; skipping disk write.",
                    MAX_RECORDS
                );
                return;
            }
            for (p, v) in items.iter() {
                if v.len() != self.dim {
                    continue;
                }
                let k = Self::key_of(p);
                if map.contains_key(&k) {
                    continue;
                }
                map.insert(k, v.clone());
                fresh.push((k, v));
            }
        }
        if fresh.is_empty() {
            return;
        }

        if let Some(parent) = self.path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let is_new = !self.path.exists();
        let mut f = match std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.path)
        {
            Ok(f) => f,
            Err(e) => {
                println!("[DOC-VISION-PHRASE] Disk append failed (in-memory preserved): {}", e);
                return;
            }
        };
        if is_new {
            let mut head = [0u8; 16];
            head[0..4].copy_from_slice(&CACHE_MAGIC.to_le_bytes());
            head[4..8].copy_from_slice(&CACHE_VERSION.to_le_bytes());
            head[8..12].copy_from_slice(&(self.dim as u32).to_le_bytes());
            let _ = f.write_all(&head);
        }
        let mut buf: Vec<u8> = Vec::with_capacity(fresh.len() * (8 + self.dim * 4));
        for (k, v) in fresh.iter() {
            buf.extend_from_slice(&k.to_le_bytes());
            for x in v.iter() {
                buf.extend_from_slice(&x.to_le_bytes());
            }
        }
        let _ = f.write_all(&buf);
        println!(
            "[DOC-VISION-PHRASE] Persisted {} new 768d anchors ({:.1} KB)",
            fresh.len(),
            buf.len() as f64 / 1024.0
        );
    }

    pub fn all_cached(&self, phrases: &[String]) -> bool {
        self.ensure_loaded();
        let map = self.mem.read().unwrap();
        phrases.iter().all(|p| map.contains_key(&Self::key_of(p)))
    }

    pub fn stats(&self) -> (usize, usize, usize) {
        (
            self.hits.load(Ordering::Relaxed),
            self.misses.load(Ordering::Relaxed),
            self.mem.read().unwrap().len(),
        )
    }

    pub fn clear_all(&self) {
        self.mem.write().unwrap().clear();
        let _ = std::fs::remove_file(&self.path);
        println!("[DOC-VISION-PHRASE] Cleared 768d anchor phrase cache.");
    }
}

pub static DOC_VISION_PHRASE_CACHE: Lazy<PhraseCache> = Lazy::new(|| {
    let p = logis_schema::paths::get_app_dir()
        .join("cache")
        .join("gemma2_phrases")
        .join("anchors_768.bin");
    PhraseCache::new(p, EMBED_DIM)
});
