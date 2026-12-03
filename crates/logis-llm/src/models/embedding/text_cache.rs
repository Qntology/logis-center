// =====================================================================
// Process-wide Role-isolated text embedding cache (`GM2P`, 768d)
// for `google/embeddinggemma-2`.
// Isolates cache spaces by `(model_fingerprint, device_class, forward_tag, EmbedRoleId)`
// so asymmetric `Query`, `Document`, `Similarity`, and `FactCheckQuery` vectors never collide.
// =====================================================================
use candle_core::Device;
use once_cell::sync::Lazy;
use premium_discount_distill::role::gm2p_cache_key_u64;
pub use premium_discount_distill::role::EmbedRoleId;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

pub const FORWARD_TAG_PER_TEXT: &str = "gemma2-768/fwd-pertext/v1";
pub const FORWARD_TAG_BATCHED: &str = "gemma2-768/fwd-canonical/v1";
pub const FORWARD_TAG_BATCHED_DYN: &str = "gemma2-768/fwd-canonical-dyn/v1";

pub use logis_schema::embed_space::{DEFAULT_LRU_CAP, EMBED_SPACE_TAG};
pub const DEFAULT_PINNED_CAP: usize = 16_384;

pub fn is_cacheable(v: &[f32]) -> bool {
    !v.is_empty() && v.iter().all(|x| x.is_finite()) && v.iter().any(|&x| x != 0.0)
}

struct Entry {
    vec: Arc<[f32]>,
    tick: u64,
    pinned: bool,
}

#[derive(Default)]
struct Inner {
    spaces: HashMap<u64, HashMap<String, Entry>>,
    tick: u64,
    lru_len: usize,
    pinned_len: usize,
    hits: u64,
    misses: u64,
    evicted: u64,
    rejected: u64,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CacheStats {
    pub entries: usize,
    pub pinned: usize,
    pub lru: usize,
    pub hits: u64,
    pub misses: u64,
    pub evicted: u64,
    pub rejected: u64,
}

pub struct TextEmbedCache {
    inner: Mutex<Inner>,
    lru_cap: usize,
    pinned_cap: usize,
}

impl TextEmbedCache {
    pub fn new(lru_cap: usize, pinned_cap: usize) -> Self {
        Self {
            inner: Mutex::new(Inner::default()),
            lru_cap: lru_cap.max(1),
            pinned_cap,
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Inner> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub fn get(&self, space: u64, text: &str) -> Option<Arc<[f32]>> {
        let mut g = self.lock();
        g.tick += 1;
        let tick = g.tick;
        let hit = g
            .spaces
            .get_mut(&space)
            .and_then(|m| m.get_mut(text))
            .map(|e| {
                e.tick = tick;
                e.vec.clone()
            });
        if hit.is_some() {
            g.hits += 1;
        } else {
            g.misses += 1;
        }
        hit
    }

    pub fn get_many(&self, space: u64, texts: &[String], pin: bool) -> Vec<Option<Arc<[f32]>>> {
        let mut g = self.lock();
        let pinned_cap = self.pinned_cap;
        let mut out = Vec::with_capacity(texts.len());
        let (mut hits, mut misses, mut promoted) = (0u64, 0u64, 0usize);
        g.tick += 1;
        let tick = g.tick;
        let mut pinned_len = g.pinned_len;
        if let Some(m) = g.spaces.get_mut(&space) {
            for t in texts {
                match m.get_mut(t.as_str()) {
                    Some(e) => {
                        e.tick = tick;
                        if pin && !e.pinned && pinned_len < pinned_cap {
                            e.pinned = true;
                            pinned_len += 1;
                            promoted += 1;
                        }
                        hits += 1;
                        out.push(Some(e.vec.clone()));
                    }
                    None => {
                        misses += 1;
                        out.push(None);
                    }
                }
            }
        } else {
            misses = texts.len() as u64;
            out.resize(texts.len(), None);
        }
        g.pinned_len = pinned_len;
        g.lru_len -= promoted;
        g.hits += hits;
        g.misses += misses;
        out
    }

    pub fn insert_many<I>(&self, space: u64, items: I, pinned: bool) -> usize
    where
        I: IntoIterator<Item = (String, Arc<[f32]>)>,
    {
        let mut g = self.lock();
        g.tick += 1;
        let tick = g.tick;
        let pinned_cap = self.pinned_cap;
        let mut inserted = 0usize;
        let mut rejected = 0u64;
        let (mut lru_len, mut pinned_len) = (g.lru_len, g.pinned_len);
        {
            let m = g.spaces.entry(space).or_default();
            for (text, vec) in items {
                if !is_cacheable(&vec) {
                    rejected += 1;
                    continue;
                }
                match m.get_mut(text.as_str()) {
                    Some(e) => {
                        e.tick = tick;
                        if pinned && !e.pinned && pinned_len < pinned_cap {
                            e.pinned = true;
                            pinned_len += 1;
                            lru_len -= 1;
                        }
                    }
                    None => {
                        let as_pinned = pinned && pinned_len < pinned_cap;
                        if as_pinned {
                            pinned_len += 1;
                        } else {
                            lru_len += 1;
                        }
                        m.insert(text, Entry { vec, tick, pinned: as_pinned });
                        inserted += 1;
                    }
                }
            }
        }
        g.spaces.retain(|_, m| !m.is_empty());
        g.lru_len = lru_len;
        g.pinned_len = pinned_len;
        g.rejected += rejected;
        if g.lru_len > self.lru_cap {
            Self::evict_locked(&mut g, self.lru_cap);
        }
        inserted
    }

    pub fn insert(&self, space: u64, text: String, vec: Arc<[f32]>, pinned: bool) -> bool {
        self.insert_many(space, std::iter::once((text, vec)), pinned) == 1
    }

    fn evict_locked(g: &mut Inner, lru_cap: usize) {
        let target = lru_cap - lru_cap / 10;
        if g.lru_len <= target {
            return;
        }
        let need = g.lru_len - target;
        let mut ticks: Vec<u64> = Vec::with_capacity(g.lru_len);
        for m in g.spaces.values() {
            ticks.extend(m.values().filter(|e| !e.pinned).map(|e| e.tick));
        }
        if ticks.is_empty() {
            return;
        }
        let need = need.min(ticks.len());
        let (_, cut, _) = ticks.select_nth_unstable(need - 1);
        let cut = *cut;
        let older = ticks.iter().filter(|&&t| t < cut).count();
        drop(ticks);
        let mut ties_left = need - older;
        let mut removed = 0usize;
        for m in g.spaces.values_mut() {
            m.retain(|_, e| {
                if e.pinned || e.tick > cut {
                    return true;
                }
                if e.tick == cut {
                    if ties_left == 0 {
                        return true;
                    }
                    ties_left -= 1;
                }
                removed += 1;
                false
            });
        }
        g.spaces.retain(|_, m| !m.is_empty());
        g.lru_len -= removed;
        g.evicted += removed as u64;
    }

    pub fn drop_lru_tier(&self) -> usize {
        let mut g = self.lock();
        let mut removed = 0usize;
        for m in g.spaces.values_mut() {
            let before = m.len();
            m.retain(|_, e| e.pinned);
            removed += before - m.len();
        }
        g.spaces.retain(|_, m| !m.is_empty());
        g.lru_len = 0;
        g.evicted += removed as u64;
        removed
    }

    pub fn forget_space(&self, space: u64) -> usize {
        let mut g = self.lock();
        let Some(m) = g.spaces.remove(&space) else {
            return 0;
        };
        let pinned = m.values().filter(|e| e.pinned).count();
        let n = m.len();
        g.pinned_len -= pinned;
        g.lru_len -= n - pinned;
        n
    }

    pub fn clear_all(&self) {
        let mut g = self.lock();
        *g = Inner::default();
    }

    pub fn len(&self) -> usize {
        let g = self.lock();
        g.lru_len + g.pinned_len
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn contains(&self, space: u64, text: &str) -> bool {
        let g = self.lock();
        g.spaces.get(&space).map_or(false, |m| m.contains_key(text))
    }

    pub fn is_pinned(&self, space: u64, text: &str) -> bool {
        let g = self.lock();
        g.spaces.get(&space).and_then(|m| m.get(text)).map_or(false, |e| e.pinned)
    }

    pub fn stats(&self) -> CacheStats {
        let g = self.lock();
        CacheStats {
            entries: g.lru_len + g.pinned_len,
            pinned: g.pinned_len,
            lru: g.lru_len,
            hits: g.hits,
            misses: g.misses,
            evicted: g.evicted,
            rejected: g.rejected,
        }
    }
}

/// Process-wide unified `embeddinggemma-2` text embedding cache (Role-isolated).
pub static EMBED_TEXT_CACHE: Lazy<TextEmbedCache> =
    Lazy::new(|| TextEmbedCache::new(DEFAULT_LRU_CAP, DEFAULT_PINNED_CAP));

pub fn note_purge(reason: &str) {
    let s = EMBED_TEXT_CACHE.stats();
    if s.entries > 0 {
        println!(
            "[EMBED-CACHE] {} — preserving text embedding cache across purge ({} total / {} pinned / {} LRU / {} hits / {} misses)",
            reason, s.entries, s.pinned, s.lru, s.hits, s.misses
        );
    }
}

fn fnv1a(mut h: u64, bytes: &[u8]) -> u64 {
    for b in bytes {
        h ^= *b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}
const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;

pub fn device_class(device: &Device) -> &'static str {
    if device.is_cuda() {
        "cuda-tiered-f32acc"
    } else if device.is_rocm() {
        "rocm-tiered-f32acc"
    } else if device.is_vulkan() {
        "vulkan-f32"
    } else if device.is_metal() {
        "metal-f32"
    } else if device.is_cpu() && lv_core::quant::Kernel::for_device(device) == lv_core::quant::Kernel::CpuPacked {
        "cpu-packed-q8"
    } else if device.is_cpu() {
        "cpu-f32"
    } else {
        "other"
    }
}

fn file_sig(h: u64, path: &Path) -> u64 {
    let name = path.file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    let mut h = fnv1a(h, name.as_bytes());
    match std::fs::metadata(path) {
        Ok(m) => {
            h = fnv1a(h, &m.len().to_le_bytes());
            if let Ok(t) = m.modified() {
                if let Ok(d) = t.duration_since(std::time::UNIX_EPOCH) {
                    h = fnv1a(h, &d.as_nanos().to_le_bytes());
                }
            }
            h
        }
        Err(_) => fnv1a(h, b"<missing>"),
    }
}

pub fn model_fingerprint(dir: &Path, device_class: &str) -> u64 {
    let mut h = FNV_OFFSET;
    h = fnv1a(h, dir.to_string_lossy().as_bytes());
    match std::fs::read(dir.join("config.json")) {
        Ok(b) => h = fnv1a(h, &b),
        Err(_) => h = fnv1a(h, b"<no-config>"),
    }
    h = file_sig(h, &dir.join("model.safetensors"));
    h = file_sig(h, &dir.join("tokenizer.json"));
    fnv1a(h, device_class.as_bytes())
}

pub fn space_id(fingerprint: u64, forward_tag: &str) -> u64 {
    space_id_with_role(fingerprint, forward_tag, EmbedRoleId::Similarity)
}

pub fn space_id_with_role(fingerprint: u64, forward_tag: &str, role: EmbedRoleId) -> u64 {
    let plan = format!("{forward_tag}:fp={fingerprint:016x}");
    gm2p_cache_key_u64(EMBED_SPACE_TAG, &plan, role, "space-root")
}

static FINGERPRINTS: Lazy<Mutex<HashMap<(PathBuf, &'static str), u64>>> =
    Lazy::new(|| Mutex::new(HashMap::new()));

pub fn fingerprint_for(dir: &Path, class: &'static str) -> u64 {
    let key = (dir.to_path_buf(), class);
    if let Some(v) = FINGERPRINTS.lock().unwrap_or_else(|e| e.into_inner()).get(&key) {
        return *v;
    }
    let fp = model_fingerprint(dir, class);
    FINGERPRINTS.lock().unwrap_or_else(|e| e.into_inner()).insert(key, fp);
    fp
}

pub fn refresh_fingerprint(dir: &Path, class: &'static str) -> u64 {
    let fp = model_fingerprint(dir, class);
    let old = FINGERPRINTS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert((dir.to_path_buf(), class), fp);
    if let Some(old) = old {
        if old != fp {
            let mut dropped = 0usize;
            for role in [
                EmbedRoleId::MediaUnprefixed,
                EmbedRoleId::Query,
                EmbedRoleId::Document,
                EmbedRoleId::Similarity,
                EmbedRoleId::FactCheckQuery,
            ] {
                for tag in [FORWARD_TAG_PER_TEXT, FORWARD_TAG_BATCHED, FORWARD_TAG_BATCHED_DYN] {
                    dropped += EMBED_TEXT_CACHE.forget_space(space_id_for_mode_and_role(old, tag, role));
                }
            }
            println!(
                "[EMBED-CACHE] Model files changed; dropped {} stale cached text vectors.",
                dropped
            );
        }
    }
    fp
}

pub fn forward_tag(device: &Device) -> &'static str {
    if !super::batched_enabled(device) {
        FORWARD_TAG_PER_TEXT
    } else if super::BatchOpts::for_device(device).fixed_shape {
        FORWARD_TAG_BATCHED
    } else {
        FORWARD_TAG_BATCHED_DYN
    }
}

fn space_id_for_mode_and_role(fingerprint: u64, tag: &str, role: EmbedRoleId) -> u64 {
    let mode_tag = match super::forward_mode().tag_suffix() {
        None => tag.to_string(),
        Some(sfx) => format!("{tag}{sfx}"),
    };
    space_id_with_role(fingerprint, &mode_tag, role)
}

/// Role-isolated cache space ID for `(model_dir, device, role)`.
pub fn space_for_role(dir: &Path, device: &Device, role: EmbedRoleId) -> u64 {
    space_id_for_mode_and_role(fingerprint_for(dir, device_class(device)), forward_tag(device), role)
}

/// Default symmetric cache space ID (`EmbedRoleId::Similarity`).
pub fn space_for(dir: &Path, device: &Device) -> u64 {
    space_for_role(dir, device, EmbedRoleId::Similarity)
}

const DISK_MAGIC: u32 = 0x474D_3250; // "GM2P"
const DISK_VERSION: u32 = 2;
const DISK_HEAD: usize = 16;

fn disk_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| match std::env::var("LOGIS_EMBED_DISK_CACHE") {
        Ok(v) => !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "false" | "off" | "no"),
        Err(_) => true,
    })
}

#[derive(Default)]
struct DiskSpace {
    restored: bool,
    keys: std::collections::HashSet<String>,
}

static DISK: Lazy<Mutex<HashMap<u64, DiskSpace>>> = Lazy::new(|| Mutex::new(HashMap::new()));

fn disk_path(space: u64) -> PathBuf {
    crate::utils::get_app_dir()
        .join("cache")
        .join("gemma2_text")
        .join(format!("{:016x}.bin", space))
}

fn record_checksum(text: &[u8], vec: &[f32]) -> u64 {
    let mut h = fnv1a(FNV_OFFSET, text);
    for x in vec {
        h = fnv1a(h, &x.to_le_bytes());
    }
    h
}

pub fn read_disk_records(path: &Path) -> (Vec<(String, Vec<f32>)>, usize, bool) {
    let buf = match std::fs::read(path) {
        Ok(b) => b,
        Err(_) => return (Vec::new(), 0, false),
    };
    if buf.len() < DISK_HEAD {
        return (Vec::new(), 0, !buf.is_empty());
    }
    let u32_at = |o: usize| u32::from_le_bytes([buf[o], buf[o + 1], buf[o + 2], buf[o + 3]]);
    if u32_at(0) != DISK_MAGIC || u32_at(4) != DISK_VERSION {
        return (Vec::new(), 0, true);
    }
    let mut out: Vec<(String, Vec<f32>)> = Vec::new();
    let mut off = DISK_HEAD;
    let mut broken = false;
    while off < buf.len() {
        let parsed = (|| -> Option<(String, Vec<f32>, usize)> {
            let mut o = off;
            if o + 4 > buf.len() { return None; }
            let tl = u32_at(o) as usize;
            o += 4;
            if o + tl > buf.len() { return None; }
            let text = std::str::from_utf8(&buf[o..o + tl]).ok()?.to_string();
            o += tl;
            if o + 4 > buf.len() { return None; }
            let dim = u32_at(o) as usize;
            o += 4;
            if dim == 0 || dim > 65_536 || o + dim * 4 + 8 > buf.len() { return None; }
            let vec: Vec<f32> = (0..dim)
                .map(|k| {
                    let p = o + k * 4;
                    f32::from_le_bytes([buf[p], buf[p + 1], buf[p + 2], buf[p + 3]])
                })
                .collect();
            o += dim * 4;
            let mut ck = [0u8; 8];
            ck.copy_from_slice(&buf[o..o + 8]);
            o += 8;
            if u64::from_le_bytes(ck) != record_checksum(text.as_bytes(), &vec) { return None; }
            Some((text, vec, o))
        })();
        match parsed {
            Some((text, vec, next)) => {
                out.push((text, vec));
                off = next;
            }
            None => {
                broken = true;
                break;
            }
        }
    }
    (out, off, broken)
}

fn encode_disk_records(items: &[(String, Arc<[f32]>)]) -> Vec<u8> {
    let mut buf: Vec<u8> = Vec::new();
    for (text, vec) in items {
        let t = text.as_bytes();
        buf.extend_from_slice(&(t.len() as u32).to_le_bytes());
        buf.extend_from_slice(t);
        buf.extend_from_slice(&(vec.len() as u32).to_le_bytes());
        for x in vec.iter() {
            buf.extend_from_slice(&x.to_le_bytes());
        }
        buf.extend_from_slice(&record_checksum(t, vec).to_le_bytes());
    }
    buf
}

fn disk_head() -> Vec<u8> {
    let mut h = Vec::with_capacity(DISK_HEAD);
    h.extend_from_slice(&DISK_MAGIC.to_le_bytes());
    h.extend_from_slice(&DISK_VERSION.to_le_bytes());
    h.extend_from_slice(&0u64.to_le_bytes());
    h
}

pub fn append_disk_records(path: &Path, items: &[(String, Arc<[f32]>)]) -> std::io::Result<()> {
    use std::io::Write;
    if items.is_empty() {
        return Ok(());
    }
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let is_new = std::fs::metadata(path).map(|m| m.len() == 0).unwrap_or(true);
    let mut f = std::fs::OpenOptions::new().create(true).append(true).open(path)?;
    let mut buf = if is_new { disk_head() } else { Vec::new() };
    buf.extend_from_slice(&encode_disk_records(items));
    f.write_all(&buf)
}

pub fn restore_pinned(space: u64) -> usize {
    if !disk_enabled() {
        return 0;
    }
    let mut disk = DISK.lock().unwrap_or_else(|e| e.into_inner());
    let entry = disk.entry(space).or_default();
    if entry.restored {
        return 0;
    }
    entry.restored = true;
    let path = disk_path(space);
    let (records, good_len, broken) = read_disk_records(&path);
    if broken {
        let items: Vec<(String, Arc<[f32]>)> = records
            .iter()
            .map(|(t, v)| (t.clone(), Arc::from(v.as_slice())))
            .collect();
        let mut bytes = disk_head();
        bytes.extend_from_slice(&encode_disk_records(&items));
        let tmp = path.with_extension("bin.tmp");
        let ok = std::fs::write(&tmp, &bytes).and_then(|_| std::fs::rename(&tmp, &path)).is_ok();
        if !ok {
            let _ = std::fs::remove_file(&tmp);
            let _ = std::fs::remove_file(&path);
        }
        println!(
            "[EMBED-CACHE] Repaired truncated checkpoint {} (kept {} records / {} bytes)",
            path.display(),
            records.len(),
            good_len
        );
    }
    if records.is_empty() {
        return 0;
    }
    let mut items: Vec<(String, Arc<[f32]>)> = Vec::with_capacity(records.len());
    for (t, v) in records.into_iter() {
        entry.keys.insert(t.clone());
        items.push((t, Arc::from(v.as_slice())));
    }
    drop(disk);
    let n = items.len();
    let inserted = EMBED_TEXT_CACHE.insert_many(space, items, true);
    println!(
        "[EMBED-CACHE] Restored {} pinned bank phrases ({} new) from {}",
        n,
        inserted,
        path.display()
    );
    inserted
}

pub fn persist_pinned<'a, I>(space: u64, items: I)
where
    I: IntoIterator<Item = (&'a str, &'a [f32])>,
{
    if !disk_enabled() {
        return;
    }
    let fresh: Vec<(String, Arc<[f32]>)> = {
        let mut disk = DISK.lock().unwrap_or_else(|e| e.into_inner());
        let entry = disk.entry(space).or_default();
        let mut fresh: Vec<(String, Arc<[f32]>)> = Vec::new();
        for (t, v) in items {
            if entry.keys.len() >= DEFAULT_PINNED_CAP {
                break;
            }
            if entry.keys.contains(t) || !is_cacheable(v) || !EMBED_TEXT_CACHE.is_pinned(space, t) {
                continue;
            }
            entry.keys.insert(t.to_string());
            fresh.push((t.to_string(), Arc::from(v)));
        }
        fresh
    };
    if fresh.is_empty() {
        return;
    }
    if let Err(e) = append_disk_records(&disk_path(space), &fresh) {
        println!("[EMBED-CACHE] Failed to append {} pinned phrases (in-memory cache preserved): {}", fresh.len(), e);
    }
}

#[cfg(test)]
mod disk_checkpoint_tests {
    use super::*;

    #[test]
    fn records_roundtrip_and_a_torn_tail_is_cut() {
        let dir = std::env::temp_dir().join(format!(
            "gm2p_{}_{}",
            std::process::id(),
            chrono::Utc::now().timestamp_nanos_opt().unwrap_or(0)
        ));
        let path = dir.join("space.bin");
        let a: Vec<(String, Arc<[f32]>)> = vec![
            ("issue date".to_string(), Arc::from(vec![0.25f32, -1.5, 3.0].as_slice())),
            ("발행일".to_string(), Arc::from(vec![1.0f32, 0.0, -0.125].as_slice())),
        ];
        append_disk_records(&path, &a).unwrap();
        append_disk_records(&path, &[("B/L No.".to_string(), Arc::from(vec![9.0f32, 8.0, 7.0].as_slice()))]).unwrap();
        let (recs, good, broken) = read_disk_records(&path);
        assert!(!broken);
        assert_eq!(good as u64, std::fs::metadata(&path).unwrap().len());
        assert_eq!(recs.len(), 3);
        assert_eq!(recs[1].0, "발행일");
        assert_eq!(recs[2].1, vec![9.0f32, 8.0, 7.0]);

        {
            use std::io::Write;
            let mut f = std::fs::OpenOptions::new().append(true).open(&path).unwrap();
            f.write_all(&[7, 0, 0, 0, b'x']).unwrap();
        }
        let (recs2, good2, broken2) = read_disk_records(&path);
        assert!(broken2);
        assert_eq!(recs2.len(), 3);
        assert_eq!(good2, good);

        let mut bytes = std::fs::read(&path).unwrap();
        let last_f32 = good - 8 - 4;
        bytes[last_f32] ^= 0x01;
        std::fs::write(&path, &bytes[..good]).unwrap();
        let (recs3, _, broken3) = read_disk_records(&path);
        assert!(broken3);
        assert_eq!(recs3.len(), 2);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
