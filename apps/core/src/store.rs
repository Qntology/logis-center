use anyhow::Result;
use lancedb::{Connection, connect};
use lancedb::query::{ExecutableQuery, QueryBase};
use lancedb::arrow::arrow_array::{RecordBatch, StringArray, StringViewArray, Int64Array, Float32Array, FixedSizeListArray, Array, Int32Array, BooleanArray};
use lancedb::arrow::arrow_schema::{DataType, Field, Schema};
use std::sync::Arc;
use serde::{Serialize, Deserialize};
use serde_json::{Value, json};
use futures::TryStreamExt;

const DB_URI: &str = "data/lancedb";

#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct Task {
    pub id: String,
    pub r#type: String,
    pub from: String, 
    pub to: String,     
    pub cc: String,
    pub bcc: String,
    #[serde(rename = "ref")]
    pub r#ref: String,
    #[serde(rename = "data")]
    pub data_json: String,   
    pub created_at: i64,
    pub updated_at: i64,
    pub status: i32,      
}

/// [`VectorStore::upsert_chunks_bulk`] 용 단일 청크 행 페이로드.
#[derive(Debug, Clone)]
pub struct ChunkUpsertRow {
    pub chunk_id: String,
    pub item_id: String,
    pub item_type: String,
    pub chunk_text: String,
    pub property: String,
    pub property_format: String,
    pub value_part: String,
    pub vector: Option<Vec<f32>>,
    pub cc: Option<String>,
    pub bcc: Option<String>,
    pub ref_val: Option<String>,
    pub mode: Option<String>,
}

#[derive(Clone)]
pub struct VectorStore {
    conn: Connection,
    base_path: String,
    sparse_index: Arc<std::sync::RwLock<logis_search::sparse::SparseIndex>>,
}

#[derive(Serialize, Deserialize, Debug, Clone, Default)]
pub struct AppConfig {
    pub is_logged_in: bool,
    pub auth_token: Option<String>,
}

// 봉투 물리 컬럼은 logis-schema 에 있습니다 (자연어 변환도 씁니다).
pub use logis_schema::envelope::ENVELOPE_COLUMNS;

/// 웹 분석(analytic) 트랙의 이벤트 · 리포트 유형. 트랙은 premium-discount 로 옮겼고 이 앱은 더 만들지 않지만, 기존 DB 에 남은 행이
/// mode 'analytic' 으로 격리된 채 검색 · 임베딩 · 도메인 시딩에 섞이지 않도록 유형 구분은 남겨 둡니다. 프런트엔드(modes/types.ts)는 이 유형을 더 모르고 커머스로 읽지만, 그런 행은 mode 를 달고 오지 않으면 생기지 않습니다.
pub const ANALYTIC_TYPES: [&str; 7] = [
    "click", "hover", "change", "touch", "report", "question", "answer",
];
pub const TALK_TYPES: [&str; 3] = ["talk", "prompt", "ai_search"];
pub const COMMERCE_TYPES: [&str; 13] = [
    "sales", "goods", "order", "tracking", "event", "coupon", "review",
    "receiving", "shipping", "claim", "settlement", "cs_memo", "order_line",
];
pub const USER_TYPES: [&str; 3] = ["member", "team", "user"];

pub fn is_analytic_type(type_: &str) -> bool {
    let t = type_.trim().to_lowercase();
    ANALYTIC_TYPES.iter().any(|x| *x == t)
}
pub fn is_talk_type(type_: &str) -> bool {
    let t = type_.trim().to_lowercase();
    TALK_TYPES.iter().any(|x| *x == t)
}
pub fn is_user_type(type_: &str) -> bool {
    let t = type_.trim().to_lowercase();
    USER_TYPES.iter().any(|x| *x == t)
}
pub fn is_reserved_type(type_: &str) -> bool {
    let t = type_.trim().to_lowercase();
    t == "unknown"
        || t == "users" || t == "pages" || t == "page"
        || is_user_type(&t)
        || is_talk_type(&t)
        || is_analytic_type(&t)
        || COMMERCE_TYPES.iter().any(|x| *x == t)
}
pub fn infer_mode(type_: &str) -> &'static str {
    if crate::utils::bias_schema::is_trade_doc_type(type_) {
        "shipping"
    } else if is_analytic_type(type_) {
        "analytic"
    } else {
        "commerce"
    }
}
pub fn resolve_table_for(table_or_type: &str) -> &'static str {
    let t = if table_or_type.starts_with("commerce_") {
        &table_or_type[9..]
    } else {
        table_or_type
    };
    match t {
        // 사용자/팀 : 라이프사이클이 달라 물리 분리 유지
        "users" | "member" | "team" | "user" => "users",
        // 페이지 셀렉터 캐시 : 검색 대상이 아니라 물리 분리 유지
        "pages" | "page" => "pages",
        // 그 외 전부 items (sales/tracking/event/goods/order/coupon/review/talk/...)
        _ => "items",
    }
}

/// 커머스 도메인 조회 축 기본값(canonicalize_data 의 SEED_KEYS)을 시딩해야 하는가.
/// ⚠️ main.ts 의 NON_SEED_TYPES 와 반드시 같은 집합이어야 두 저장소가 일치합니다.
pub fn needs_domain_seed(target_table: &str, type_: &str) -> bool {
    if matches!(target_table, "users" | "pages") { return false; }
    if is_user_type(type_) { return false; }
    if is_analytic_type(type_) { return false; }
    true
}

/// 로컬 임베딩(reindex_pending_embeddings) 대상에서 제외할 타입인가.
pub fn is_embed_excluded_type(type_: &str) -> bool {
    let t = type_.trim().to_lowercase();
    if t == "pages" || t == "page" { return true; }
    if is_talk_type(&t) { return true; }
    if t == "users" || is_user_type(&t) { return true; }
    // question / answer 는 관리자 채팅 말풍선입니다.
    if t == "question" || t == "answer" { return true; }
    false
}

pub fn is_relay_draft(doc: &Value) -> bool {
    let updated_zero = doc.get("updated_at").and_then(|v| v.as_i64()) == Some(0);
    let digest_empty = doc
        .get("digest")
        .and_then(|v| v.as_str())
        .map_or(false, |s| s.trim().is_empty());
    let embedded = doc
        .get("embed")
        .map_or(false, |v| v.as_i64() == Some(1) || v.as_bool() == Some(true));
    updated_zero && digest_empty && !embedded
}

pub fn draft_named_by_query(doc: &Value, query_text: &str) -> bool {
    let keep = |c: char| c.is_alphanumeric() || c == '-' || c == '_';
    let tokens: Vec<String> = query_text
        .split(|c: char| !keep(c))
        .filter(|t| t.chars().count() >= 5 && t.chars().any(|c| c.is_ascii_digit()))
        .map(|t| t.to_lowercase())
        .collect();
    if tokens.is_empty() {
        return false;
    }
    let mut names: Vec<String> = Vec::new();
    for key in ["no", "doc_number", "tracking_number", "code"] {
        let raw = match doc.get(key) {
            Some(Value::String(s)) => s.trim().to_lowercase(),
            Some(Value::Number(n)) => n.to_string(),
            _ => continue,
        };
        if !raw.is_empty() {
            names.push(raw);
        }
    }
    if let Some(text) = doc.get("text").and_then(|v| v.as_str()) {
        for w in text.split_whitespace().skip(1) {
            let t = w.trim_matches(|c: char| !keep(c)).to_lowercase();
            if !t.is_empty() {
                names.push(t);
            }
        }
    }
    tokens.iter().any(|t| names.iter().any(|n| n == t))
}

pub fn drop_unnamed_drafts(
    combined: &mut std::collections::HashMap<String, (String, f32)>,
    query_text: &str,
) -> usize {
    if query_text.trim().is_empty() {
        return 0;
    }
    let before = combined.len();
    combined.retain(|_, (txt, _)| match serde_json::from_str::<Value>(txt.as_str()).map(logis_schema::json_order::sorted) {
        Ok(doc) => !is_relay_draft(&doc) || draft_named_by_query(&doc, query_text),
        Err(_) => true,
    });
    before - combined.len()
}

/// 봉투 값 1개를 확정합니다. 인자 → data → 빈 문자열 순으로 우선합니다.
/// upsert_item 이 물리 컬럼과 data 양쪽에 '같은 값' 을 쓰기 위한 단일 판정기입니다.
pub fn resolve_envelope_field(arg: Option<&str>, data: &Value, key: &str) -> String {
    if let Some(v) = arg {
        let t = v.trim();
        if !t.is_empty() { return t.to_string(); }
    }
    data.get(key)
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .trim()
        .to_string()
}

/// 🌟 [STABLE RANK] LanceDB 결과 행의 순서: `key` 열(벡터 검색 `_distance` 오름차순 · 전문 검색 `_score` 내림차순) → 첫 열(id) 오름차순.
///
/// LanceDB 는 거리 · 점수가 같은 행(여러 주문의 같은 청크 글 "Its sender name is Taylor Marsh" 등)을 병렬로 모은 순서대로 돌려주므로
/// 동점의 순서와 `limit` 경계에서 잘리는 행이 실행마다 같다는 보장이 없습니다. 그 순서는 청크 트랙의 속성별 상한에 남는 문서와
/// 순위 점수(1 − 순위 × 0.001)를 바꾸므로 여기서 정해 둡니다 (실행마다 결과가 달랐던 주원인은 `search_chunks` 의 문서별 묶기였음).
/// `key` 열이 없는 결과는 `None` (원래 순서를 그대로 둡니다).
#[derive(Clone, Copy)]
enum ArrowStrCol<'a> {
    Utf8(&'a StringArray),
    Utf8View(&'a StringViewArray),
}

impl<'a> ArrowStrCol<'a> {
    fn from_col(arr: &'a dyn Array) -> Option<Self> {
        if let Some(s) = arr.as_any().downcast_ref::<StringArray>() {
            Some(Self::Utf8(s))
        } else {
            arr.as_any().downcast_ref::<StringViewArray>().map(Self::Utf8View)
        }
    }

    #[inline]
    fn value(self, idx: usize) -> &'a str {
        match self {
            Self::Utf8(a) => a.value(idx),
            Self::Utf8View(a) => a.value(idx),
        }
    }
}

fn stable_rows_top_k(
    batches: &[RecordBatch],
    key: &str,
    descending: bool,
    limit: usize,
) -> Option<(Vec<(usize, usize, f32)>, usize, bool)> {
    let mut rows: Vec<(usize, usize, f32, &str)> = Vec::new();
    for (bi, b) in batches.iter().enumerate() {
        if b.num_rows() == 0 {
            continue;
        }
        let k = b.column_by_name(key)?.as_any().downcast_ref::<Float32Array>()?;
        let ids = ArrowStrCol::from_col(b.column(0).as_ref())?;
        for r in 0..b.num_rows() {
            let v = k.value(r);
            rows.push((bi, r, if descending { -v } else { v }, ids.value(r)));
        }
    }
    let total = rows.len();
    let cmp_rows = |a: &(usize, usize, f32, &str), b: &(usize, usize, f32, &str)| {
        a.2.total_cmp(&b.2).then_with(|| a.3.cmp(b.3))
    };
    let mut tie_beyond_limit = false;
    if total > limit && limit > 0 {
        // Zero-copy partial O(N) partition via select_nth_unstable_by before sorting top-K slice.
        rows.select_nth_unstable_by(limit - 1, cmp_rows);
        let pivot_val = rows[limit - 1].2;
        tie_beyond_limit = rows[limit..].iter().any(|r| !(pivot_val < r.2));
        rows.truncate(limit);
    }
    rows.sort_by(cmp_rows);
    Some((
        rows.into_iter().map(|(bi, r, v, _)| (bi, r, v)).collect(),
        total,
        tie_beyond_limit,
    ))
}

async fn fetch_stable<F, Fut>(limit: usize, key: &str, descending: bool, run: F) -> Result<(Vec<RecordBatch>, Vec<(usize, usize)>)>
where
    F: Fn(usize) -> Fut,
    Fut: std::future::Future<Output = Result<Vec<RecordBatch>>>,
{
    if limit == 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    let cap = limit.saturating_mul(32);
    let mut window = limit.saturating_mul(2).max(limit + 16);
    loop {
        let batches = run(window).await?;
        let Some((rows, n, tie_beyond_limit)) = stable_rows_top_k(&batches, key, descending, limit) else {
            // 정렬 열이 없으면 받은 순서 그대로 (창을 넓히지 않음)
            let batches = run(limit).await?;
            let order = batches.iter().enumerate().flat_map(|(bi, b)| (0..b.num_rows()).map(move |r| (bi, r))).take(limit).collect();
            return Ok((batches, order));
        };
        if n < window || n <= limit || !tie_beyond_limit || window >= cap {
            let order = rows.into_iter().take(limit).map(|(b, r, _)| (b, r)).collect();
            return Ok((batches, order));
        }
        window = window.saturating_mul(2).min(cap);
    }
}

impl VectorStore {
    pub async fn new(base_path: &str) -> Result<Self> {
        let low_ram = crate::utils::resources::total_ram_bytes() <= 10 * 1024 * 1024 * 1024;
        let parse_mb = |key: &str, default_mb: usize| -> usize {
            std::env::var(key)
                .ok()
                .and_then(|v| v.trim().parse::<usize>().ok())
                .filter(|&mb| mb >= 4)
                .unwrap_or(default_mb)
        };
        let index_cache_mb = parse_mb("LOGIS_LANCEDB_INDEX_CACHE_MB", if low_ram { 36 } else { 64 });
        let meta_cache_mb = parse_mb("LOGIS_LANCEDB_META_CACHE_MB", if low_ram { 12 } else { 16 });
        let session = std::sync::Arc::new(lancedb::Session::new(
            index_cache_mb << 20,
            meta_cache_mb << 20,
            std::sync::Arc::new(lancedb::ObjectStoreRegistry::default()),
        ));
        let conn = connect(base_path).session(session).execute().await?;
        let sparse_dir = std::path::Path::new(base_path).join("sparse_index");
        let idx = logis_search::sparse::SparseIndex::open(&sparse_dir)
            .unwrap_or_else(|_| logis_search::sparse::SparseIndex::new());
        Ok(Self {
            conn,
            base_path: base_path.to_string(),
            sparse_index: Arc::new(std::sync::RwLock::new(idx)),
        })
    }

    fn sparse_dir(&self) -> std::path::PathBuf {
        std::path::Path::new(&self.base_path).join("sparse_index")
    }

    /// Phase 4-2 D3: Rank items via Q8 sparse inverted index (`MaxScore` pruning).
    /// Lazily hydrates from LanceDB `items` if index is empty on first search.
    pub async fn rank_items_sparse(
        &self,
        query: &str,
        limit: usize,
        mode_filter: Option<&str>,
        cc_filter: Option<&str>,
        type_filter: Option<&[String]>,
    ) -> Result<Vec<(String, String, f32)>> {
        if query.trim().is_empty() || limit == 0 {
            return Ok(Vec::new());
        }
        let empty = self
            .sparse_index
            .read()
            .map(|g| g.active_doc_count() == 0)
            .unwrap_or(true);
        if empty {
            if let Ok(rows) = self.fetch_all_scoped_items(None).await {
                if !rows.is_empty() {
                    if let Ok(mut g) = self.sparse_index.write() {
                        for row in &rows {
                            let val_txt = logis_search::fusion::value_text(&row.json_data);
                            g.upsert_text(&row.id, &row.mode, &row.cc, &row.r#type, &val_txt);
                        }
                        let _ = g.save(&self.sparse_dir());
                    }
                }
            }
        }
        let hits = self
            .sparse_index
            .read()
            .map(|g| g.search_text(query, limit, mode_filter, cc_filter, type_filter))
            .unwrap_or_default();
        if hits.is_empty() {
            return Ok(Vec::new());
        }
        // Fetch JSON payloads for matched IDs in one batch
        let mut out = Vec::with_capacity(hits.len());
        let id_list = hits
            .iter()
            .map(|(id, _)| format!("'{}'", id.replace('\'', "''")))
            .collect::<Vec<_>>()
            .join(", ");
        let mut payload_map: std::collections::HashMap<String, String> = std::collections::HashMap::new();
        if let Ok(table) = self.conn.open_table("items").execute().await {
            if let Ok(mut stream) = table
                .query()
                .only_if(format!("id IN ({id_list})"))
                .limit(hits.len())
                .execute()
                .await
            {
                while let Ok(Some(batch)) = stream.try_next().await {
                    let ids = batch.column_by_name("id").and_then(|c| ArrowStrCol::from_col(c.as_ref()));
                    let datas = batch.column_by_name("data").and_then(|c| ArrowStrCol::from_col(c.as_ref()));
                    if let (Some(ids), Some(datas)) = (ids, datas) {
                        for i in 0..batch.num_rows() {
                            payload_map.insert(ids.value(i).to_string(), datas.value(i).to_string());
                        }
                    }
                }
            }
        }
        for (id, score) in hits {
            if let Some(data) = payload_map.remove(&id) {
                out.push((id, data, score));
            }
        }
        Ok(out)
    }

    pub fn load_config(&self) -> AppConfig {
        let path = std::path::Path::new(&self.base_path).join("settings.json");
        if path.exists() {
            if let Ok(content) = std::fs::read_to_string(path) {
                if let Ok(config) = serde_json::from_str(&content) { return config; }
            }
        }
        AppConfig::default()
    }

    pub fn save_config(&self, config: &AppConfig) -> Result<()> {
        let path = std::path::Path::new(&self.base_path).join("settings.json");
        let json = serde_json::to_string_pretty(config)?;
        std::fs::write(path, json)?;
        Ok(())
    }

    pub async fn init_task_table(&self) -> Result<()> {
        let task_schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Utf8, false),
            Field::new("type", DataType::Utf8, false),
            Field::new("from", DataType::Utf8, false),
            Field::new("to", DataType::Utf8, false),
            Field::new("cc", DataType::Utf8, false),
            Field::new("bcc", DataType::Utf8, false),
            Field::new("ref", DataType::Utf8, false),
            Field::new("data", DataType::Utf8, false), 
            Field::new("created_at", DataType::Int64, false),
            Field::new("updated_at", DataType::Int64, false),
            Field::new("status", DataType::Int32, false), 
        ]));

        let uri = self.base_path.clone();
        let existing = self.conn.table_names().execute().await?;
        
        if existing.contains(&"tasks".to_string()) {
            match self.conn.open_table("tasks").execute().await {
                Ok(table) => {
                    let current_schema = table.schema().await.unwrap_or_else(|_| Arc::new(Schema::new(Vec::<Field>::new())));
                    let has_ref = current_schema.field_with_name("ref").is_ok();
                    let status_is_int = if let Ok(field) = current_schema.field_with_name("status") {
                        field.data_type() == &DataType::Int32
                    } else { false };

                    if !has_ref || !status_is_int {
                        println!("[Store] tasks table schema mismatch. Dropping for recreation.");
                        let _ = self.conn.drop_table("tasks", &[]).await;
                    }
                },
                Err(_) => {
                    
                    println!("[Store] Corrupted tasks table detected. Force dropping.");
                    let _ = self.conn.drop_table("tasks", &[]).await;
                    let _ = std::fs::remove_dir_all(format!("{}/tasks.lance", uri));
                }
            }
        }
        
        let existing = self.conn.table_names().execute().await?;
        if !existing.contains(&"tasks".to_string()) {
            if let Err(_) = self.conn.create_empty_table("tasks", task_schema.clone()).execute().await {
                println!("[Store] tasks create failed, cleaning up dir and retrying...");
                let _ = std::fs::remove_dir_all(format!("{}/tasks.lance", uri));
                let _ = self.conn.create_empty_table("tasks", task_schema).execute().await;
            }
        }

        let msg_schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Utf8, false),
            Field::new("type", DataType::Utf8, false),
            Field::new("role", DataType::Utf8, false), 
            Field::new("from", DataType::Utf8, true),
            Field::new("to", DataType::Utf8, true),
            Field::new("cc", DataType::Utf8, true),
            Field::new("bcc", DataType::Utf8, true),
            Field::new("ref", DataType::Utf8, true),
            Field::new("text", DataType::Utf8, false),
            Field::new("data", DataType::Utf8, true), 
            Field::new("task_id", DataType::Utf8, true),
            Field::new("status", DataType::Int32, true), 
            Field::new("created_at", DataType::Int64, false),
            Field::new("updated_at", DataType::Int64, false),
        ]));

        let existing = self.conn.table_names().execute().await?;
        if existing.contains(&"talks".to_string()) {
            match self.conn.open_table("talks").execute().await {
                Ok(table) => {
                    let current_schema = table.schema().await.unwrap_or_else(|_| Arc::new(Schema::new(Vec::<Field>::new())));
                    let needs_recreate = current_schema.field_with_name("text").is_err();
                    if needs_recreate {
                        println!("[Store] talks table schema outdated. Dropping for migration.");
                        let _ = self.conn.drop_table("talks", &[]).await;
                    }
                },
                Err(_) => {
                    println!("[Store] Corrupted talks table detected. Force dropping.");
                    let _ = self.conn.drop_table("talks", &[]).await;
                    let _ = std::fs::remove_dir_all(format!("{}/talks.lance", uri));
                }
            }
        }
        
        let existing = self.conn.table_names().execute().await?;
        if !existing.contains(&"talks".to_string()) {
            if let Err(_) = self.conn.create_empty_table("talks", msg_schema.clone()).execute().await {
                let _ = std::fs::remove_dir_all(format!("{}/talks.lance", uri));
                let _ = self.conn.create_empty_table("talks", msg_schema).execute().await;
            }
        }
        Ok(())
    }

    pub async fn has_active_task(&self, cc: &str, r#ref: &str) -> Result<bool> {
        let table = self.conn.open_table("tasks").execute().await?;
        // [FIX] Use backticks for 'ref' to avoid reserved keyword conflicts in LanceDB/DataFusion
        let filter = format!("cc = '{}' AND `ref` = '{}' AND (status = 10 OR status = 1)", quoted(cc), quoted(r#ref));
        let results = table.query()
            .only_if(filter)
            .limit(1).execute().await?.try_collect::<Vec<_>>().await?;
        Ok(!results.is_empty())
    }

    pub async fn add_message(
        &self, id: &str, role: &str, text: &str, task_id: Option<&str>, status: Option<i32>,
        cc: Option<&str>, bcc: Option<&str>, r#ref: Option<&str>,
        from: Option<&str>, to: Option<&str>, type_: Option<&str>, data: Option<&str>
    ) -> Result<()> {
        // 🌟 [DELEGATE] 삽입 로직을 add_message_at 한 곳으로 모읍니다.
        //    기존 구현은 updated_at 을 0 으로 고정했는데,
        //    main.ts 의 loadMoreChat 이 `updated_at > latestUpdateTime` 으로
        //    델타 동기화를 시도하므로 그 경로가 영구히 죽어 있었습니다.
        //    (매 폴링마다 전량을 다시 가져오고 있었습니다)
        self.add_message_at(
            id, role, text, task_id, status,
            cc, bcc, r#ref, from, to, type_, data,
            None
        ).await
    }

    /// 🌟 [MESSAGE UPDATE HELPER] created_at 을 명시적으로 지정할 수 있는 삽입 함수입니다.
    ///  update_message_status 가 '삭제 후 재삽입' 방식이라,
    ///  기존 add_message 를 그대로 쓰면 created_at 이 매번 현재 시각으로 갱신되어
    ///  main.ts 가 유지하던 '질문 → 작업' 정렬이 흔들립니다.
    ///  updated_at 도 0 대신 현재 시각을 넣어 프론트엔드의 델타 동기화
    ///  (`updated_at > latestUpdateTime`)가 실제로 동작하게 합니다.
    pub async fn add_message_at(
        &self, id: &str, role: &str, text: &str, task_id: Option<&str>, status: Option<i32>,
        cc: Option<&str>, bcc: Option<&str>, r#ref: Option<&str>,
        from: Option<&str>, to: Option<&str>, type_: Option<&str>, data: Option<&str>,
        created_at: Option<i64>
    ) -> Result<()> {
        let table = self.conn.open_table("talks").execute().await?;
        let schema = table.schema().await?;
        let now = chrono::Utc::now().timestamp_millis();
        let created = created_at.filter(|v| *v > 0).unwrap_or(now);
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(StringArray::from(vec![id.to_string()])),
                Arc::new(StringArray::from(vec![type_.unwrap_or("talk").to_string()])),
                Arc::new(StringArray::from(vec![role.to_string()])),
                Arc::new(StringArray::from(vec![from.unwrap_or("").to_string()])),
                Arc::new(StringArray::from(vec![to.unwrap_or("").to_string()])),
                Arc::new(StringArray::from(vec![cc.unwrap_or("")])),
                Arc::new(StringArray::from(vec![bcc.unwrap_or("")])),
                Arc::new(StringArray::from(vec![r#ref.unwrap_or("")])),
                Arc::new(StringArray::from(vec![text.to_string()])),
                Arc::new(StringArray::from(vec![data.unwrap_or("").to_string()])),
                Arc::new(StringArray::from(vec![task_id.unwrap_or("").to_string()])),
                Arc::new(Int32Array::from(vec![status.unwrap_or(0)])),
                Arc::new(Int64Array::from(vec![created])),
                Arc::new(Int64Array::from(vec![now])),
            ],
        )?;
        table.add(vec![batch]).execute().await?;
        Ok(())
    }

    pub async fn get_all_messages(&self, limit: usize, offset: usize, filter: Option<String>) -> Result<Vec<Value>> {
        let table = self.conn.open_table("talks").execute().await?;
        let mut q = table.query();
        if let Some(f) = filter { 
            if !f.trim().is_empty() {
                q = q.only_if(f); 
            }
        }
        
        // [FIX] Fetch all matching rows first to sort them accurately before applying limit/offset
        // Since local chat logs are typically small (<10k rows), this is safe and reliable.
        let results: Vec<RecordBatch> = q.execute().await?.try_collect::<Vec<_>>().await?;
            
        let mut msgs = Vec::new();
        for batch in results {
            let ids = batch.column(0).as_any().downcast_ref::<StringArray>().unwrap();
            let types = batch.column(1).as_any().downcast_ref::<StringArray>().unwrap();
            let roles = batch.column(2).as_any().downcast_ref::<StringArray>().unwrap();
            let froms = batch.column(3).as_any().downcast_ref::<StringArray>().unwrap();
            let tos = batch.column(4).as_any().downcast_ref::<StringArray>().unwrap();
            let ccs = batch.column(5).as_any().downcast_ref::<StringArray>().unwrap();
            let bccs = batch.column(6).as_any().downcast_ref::<StringArray>().unwrap();
            let refs = batch.column(7).as_any().downcast_ref::<StringArray>().unwrap();
            let texts = batch.column(8).as_any().downcast_ref::<StringArray>().unwrap();
            let datas = batch.column(9).as_any().downcast_ref::<StringArray>().unwrap();
            let task_ids = batch.column(10).as_any().downcast_ref::<StringArray>().unwrap();
            let statuses = batch.column(11).as_any().downcast_ref::<Int32Array>().unwrap();
            let createds = batch.column(12).as_any().downcast_ref::<Int64Array>().unwrap();
            let updateds = batch.column(13).as_any().downcast_ref::<Int64Array>().unwrap();

            for i in 0..batch.num_rows() {
                msgs.push(json!({
                    "id": ids.value(i), "type": types.value(i), "role": roles.value(i), 
                    "from": froms.value(i), "to": tos.value(i), "cc": ccs.value(i), 
                    "bcc": bccs.value(i), "ref": refs.value(i), "text": texts.value(i), 
                    "data": datas.value(i), "task_id": task_ids.value(i), "status": statuses.value(i), 
                    "created_at": createds.value(i), "updated_at": updateds.value(i)
                }));
            }
        }
        
        // [ORDER] Sort by created_at DESC (Latest messages first)
        msgs.sort_by(|a, b| b["created_at"].as_i64().unwrap_or(0).cmp(&a["created_at"].as_i64().unwrap_or(0)));
        
        // [PAGING] Apply limit and offset in memory
        let start = offset.min(msgs.len());
        let end = (start + limit).min(msgs.len());
        let paged_msgs = msgs[start..end].to_vec();
        
        Ok(paged_msgs)
    }

    pub async fn add_task(&self, task: Task) -> Result<()> {
        let table = self.conn.open_table("tasks").execute().await?;
        let schema = table.schema().await?;
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(StringArray::from(vec![task.id])),
                Arc::new(StringArray::from(vec![task.r#type])),
                Arc::new(StringArray::from(vec![task.from])),
                Arc::new(StringArray::from(vec![task.to])),
                Arc::new(StringArray::from(vec![task.cc])),
                Arc::new(StringArray::from(vec![task.bcc])),
                Arc::new(StringArray::from(vec![task.r#ref])),
                Arc::new(StringArray::from(vec![task.data_json])),
                Arc::new(Int64Array::from(vec![task.created_at])),
                Arc::new(Int64Array::from(vec![task.updated_at])),
                Arc::new(Int32Array::from(vec![task.status])),
            ],
        )?;
        table.add(vec![batch]).execute().await?;
        Ok(())
    }

    pub async fn get_pending_tasks(&self, limit: usize) -> Result<Vec<Task>> {
        let table = self.conn.open_table("tasks").execute().await?;
        
        let filter = "status = 10"; 
        let results = table.query().only_if(filter).limit(limit).execute().await?.try_collect::<Vec<_>>().await?;
        let mut tasks = Vec::new();
        for batch in results {
            let ids = batch.column(0).as_any().downcast_ref::<StringArray>().unwrap();
            let types = batch.column(1).as_any().downcast_ref::<StringArray>().unwrap();
            let froms = batch.column(2).as_any().downcast_ref::<StringArray>().unwrap();
            let tos = batch.column(3).as_any().downcast_ref::<StringArray>().unwrap();
            let ccs = batch.column(4).as_any().downcast_ref::<StringArray>().unwrap();
            let bccs = batch.column(5).as_any().downcast_ref::<StringArray>().unwrap();
            let refs = batch.column(6).as_any().downcast_ref::<StringArray>().unwrap();
            let datas = batch.column(7).as_any().downcast_ref::<StringArray>().unwrap();
            let crs = batch.column(8).as_any().downcast_ref::<Int64Array>().unwrap();
            let ups = batch.column(9).as_any().downcast_ref::<Int64Array>().unwrap();
            let sts = batch.column(10).as_any().downcast_ref::<Int32Array>().unwrap();
            for i in 0..batch.num_rows() {
                tasks.push(Task {
                    id: ids.value(i).to_string(), r#type: types.value(i).to_string(), from: froms.value(i).to_string(), 
                    to: tos.value(i).to_string(), cc: ccs.value(i).to_string(), bcc: bccs.value(i).to_string(), 
                    r#ref: refs.value(i).to_string(), data_json: datas.value(i).to_string(), 
                    created_at: crs.value(i), updated_at: ups.value(i), status: sts.value(i),
                });
            }
        }
        tasks.sort_by_key(|t| t.created_at);
        Ok(tasks)
    }

    
    pub async fn get_processing_tasks(&self, limit: usize) -> Result<Vec<Task>> {
        let table = self.conn.open_table("tasks").execute().await?;
        let filter = "status = 1"; 
        let results = table.query().only_if(filter).limit(limit).execute().await?.try_collect::<Vec<_>>().await?;
        let mut tasks = Vec::new();
        for batch in results {
            let ids = batch.column(0).as_any().downcast_ref::<StringArray>().unwrap();
            let types = batch.column(1).as_any().downcast_ref::<StringArray>().unwrap();
            let froms = batch.column(2).as_any().downcast_ref::<StringArray>().unwrap();
            let tos = batch.column(3).as_any().downcast_ref::<StringArray>().unwrap();
            let ccs = batch.column(4).as_any().downcast_ref::<StringArray>().unwrap();
            let bccs = batch.column(5).as_any().downcast_ref::<StringArray>().unwrap();
            let refs = batch.column(6).as_any().downcast_ref::<StringArray>().unwrap();
            let datas = batch.column(7).as_any().downcast_ref::<StringArray>().unwrap();
            let crs = batch.column(8).as_any().downcast_ref::<Int64Array>().unwrap();
            let ups = batch.column(9).as_any().downcast_ref::<Int64Array>().unwrap();
            let sts = batch.column(10).as_any().downcast_ref::<Int32Array>().unwrap();
            for i in 0..batch.num_rows() {
                tasks.push(Task {
                    id: ids.value(i).to_string(), r#type: types.value(i).to_string(), from: froms.value(i).to_string(), 
                    to: tos.value(i).to_string(), cc: ccs.value(i).to_string(), bcc: bccs.value(i).to_string(), 
                    r#ref: refs.value(i).to_string(), data_json: datas.value(i).to_string(), 
                    created_at: crs.value(i), updated_at: ups.value(i), status: sts.value(i),
                });
            }
        }
        tasks.sort_by_key(|t| t.created_at);
        Ok(tasks)
    }

    pub async fn update_message_status(&self, task_id: &str, status: i32, text: Option<&str>) -> Result<()> {
        let table = self.conn.open_table("talks").execute().await?;

        // 🌟 [SCOPE PRESERVE]
        //  ── 무엇이 문제였나 ──
        //   기존에는 삭제 후 cc / bcc / ref / from / to 를 전부 None 으로 재삽입했습니다.
        //   ai_search_complex 는 최초 add_message 에 스코프를 담아 넣는데,
        //   첫 상태 전환(10 → 1)에서 그 값이 통째로 사라집니다.
        //   main.ts 의 loadMoreChat 은 ref / bcc / cc 로 채팅을 조회하므로,
        //   그 순간부터 작업 말풍선이 필터에서 탈락해 화면에서 사라졌습니다.
        //   created_at 도 현재 시각으로 덮여 '질문 → 작업' 정렬이 흔들렸습니다.
        //  ── 해결 ──
        //   삭제 '전' 에 기존 행의 봉투와 created_at 을 읽어 두고 그대로 복원합니다.
        let mut prev_type = "talk".to_string();
        let mut prev_from = String::new();
        let mut prev_to = String::new();
        let mut prev_cc = String::new();
        let mut prev_bcc = String::new();
        let mut prev_ref = String::new();
        let mut prev_created: i64 = 0;

        // The question of the user carries the same task: it stays, and only the bubble of the task is written anew. Without a bubble yet, the
        // scope is that of the question, and the bubble comes right after it.
        let bubble = format!("task_id = '{}' AND role = 'system_task'", quoted(task_id));
        for (of_the_task, after) in [(bubble.clone(), 0), (format!("task_id = '{}'", quoted(task_id)), 1)] {
            if prev_created > 0 { break; }
            let Ok(res) = table.query().only_if(of_the_task).limit(1).execute().await else { continue };
            if let Ok(batches) = res.try_collect::<Vec<_>>().await {
                for b in batches {
                    if b.num_rows() == 0 { continue; }
                    // 컬럼 순서는 init_task_table 의 msg_schema 와 1:1 대응입니다.
                    // 0 id / 1 type / 2 role / 3 from / 4 to / 5 cc / 6 bcc / 7 ref
                    // 8 text / 9 data / 10 task_id / 11 status / 12 created_at / 13 updated_at
                    let types = b.column(1).as_any().downcast_ref::<StringArray>().unwrap();
                    let froms = b.column(3).as_any().downcast_ref::<StringArray>().unwrap();
                    let tos   = b.column(4).as_any().downcast_ref::<StringArray>().unwrap();
                    let ccs   = b.column(5).as_any().downcast_ref::<StringArray>().unwrap();
                    let bccs  = b.column(6).as_any().downcast_ref::<StringArray>().unwrap();
                    let refs  = b.column(7).as_any().downcast_ref::<StringArray>().unwrap();
                    let crs   = b.column(12).as_any().downcast_ref::<Int64Array>().unwrap();
                    prev_type    = types.value(0).to_string();
                    prev_from    = froms.value(0).to_string();
                    prev_to      = tos.value(0).to_string();
                    prev_cc      = ccs.value(0).to_string();
                    prev_bcc     = bccs.value(0).to_string();
                    prev_ref     = refs.value(0).to_string();
                    prev_created = crs.value(0) + after;
                    break;
                }
            }
        }

        table.delete(&bubble).await?;

        if let Some(t) = text {
            self.add_message_at(
                &uuid::Uuid::new_v4().to_string(), "system_task", t,
                Some(task_id), Some(status),
                Some(&prev_cc), Some(&prev_bcc), Some(&prev_ref),
                Some(&prev_from), Some(&prev_to), Some(&prev_type), None,
                Some(prev_created)
            ).await?;
        }
        Ok(())
    }

    pub async fn delete_message_by_task_id(&self, task_id: &str) -> Result<()> {
        let table = self.conn.open_table("talks").execute().await?;
        // The question of a task has an id of its own ("search_1_query"), and that is what the page names when somebody deletes it
        table.delete(&format!("task_id = '{0}' OR id = '{0}'", quoted(task_id))).await?;
        Ok(())
    }

    pub async fn update_task_status(&self, id: &str, status: i32) -> Result<()> {
        let table = self.conn.open_table("tasks").execute().await?;
        if status == 9 || status == 6 || status == 3 {
            table.delete(&format!("id = '{}'", quoted(id))).await?;
        } else {
            // [FIX] 실제로 DB의 status 값을 업데이트하여 중복 실행 방지
            table.update()
                .only_if(format!("id = '{}'", quoted(id)))
                .column("status", status.to_string())
                .execute()
                .await?;
        }
        Ok(())
    }

    
    pub async fn cleanup_unfinished_tasks_on_startup(&self) -> Result<()> {
        let tasks_table = self.conn.open_table("tasks").execute().await?;
        let talks_table = self.conn.open_table("talks").execute().await?;

        println!("[Store] Initializing zombie task recovery process...");

        
        // 안전한 대기열(10) 상태로 돌려놓아 백그라운드 스케줄러가 [RESUME-LOGIC]을 타도록 유도합니다!
        // (기존 대기 중이던 10번 작업은 건드리지 않고 자연스럽게 이어서 실행되게 둡니다.)
        let _ = tasks_table.update()
            .only_if("status = 1")
            .column("status", "10") 
            .execute()
            .await;

        
        let _ = talks_table.update()
            .only_if("status = 1")
            .column("status", "10")
            .column("text", "'App restarted. Task is queued for auto-resumption...'")
            .execute()
            .await;

        println!("[Store] CRITICAL: Zombie recovery complete. (Interrupted tasks reverted to Pending for Auto-Resume)");
        Ok(())
    }

    // 🌟 [SINGLE ROUTER] 테이블 라우팅은 모듈 전역 함수 resolve_table_for 하나뿐입니다.
    //    lib.rs 의 upsert_items 도 같은 함수를 호출하므로,
    //    '저장 테이블과 조회 테이블이 어긋나는' 경로가 구조적으로 사라집니다.
    fn resolve_table(table_or_type: &str) -> &'static str {
        resolve_table_for(table_or_type)
    }

    pub async fn delete_item(&self, table_name: &str, id: &str) -> Result<()> {
        let target = Self::resolve_table(table_name);
        let table = self.conn.open_table(target).execute().await?;
        table.delete(&format!("id = '{}'", quoted(id))).await?;
        crate::utils::score_dynamics::presence_forget(id);

        // 🌟 [PHASE D] 연관 청크 동시 삭제 + Sparse 인덱스 tombstone
        let _ = self.delete_chunks_by_item(id).await;
        if let Ok(mut g) = self.sparse_index.write() {
            g.delete(id);
            let _ = g.save(&self.sparse_dir());
        }

        Ok(())
    }

    pub async fn delete_items(&self, table_name: &str, ids: Vec<String>) -> Result<()> {
        if ids.is_empty() { return Ok(()); }

        let target = Self::resolve_table(table_name);
        let table = self.conn.open_table(target).execute().await?;
        let id_list = ids.iter().map(|id| format!("'{}'", id)).collect::<Vec<_>>().join(",");
        table.delete(&format!("id IN ({})", id_list)).await?;
        for id in ids.iter() {
            crate::utils::score_dynamics::presence_forget(id);
        }

        // 🌟 [PHASE D] 연관 청크 동시 삭제 + Sparse 인덱스 tombstone
        for id in &ids {
            let _ = self.delete_chunks_by_item(id).await;
        }
        if let Ok(mut g) = self.sparse_index.write() {
            for id in &ids {
                g.delete(id);
            }
            let _ = g.save(&self.sparse_dir());
        }

        Ok(())
    }
    
    // 🌟 [SCHEMA v4 / UNIFIED ENVELOPE]
    //  물리 컬럼을 '봉투(Envelope) 12개 + 검색 부품 3개' 로 확정합니다.
    //    봉투 : id, type, flag, from, to, cc, bcc, ref, mode, data, created_at, updated_at
    //    검색 : vector(ANN), text(FTS), masked_text(FTS)
    //  status / amount / is_masked / digest 는 전부 data JSON 으로 하강합니다.
    //  → LanceDB 는 '벡터 + FTS + 스코프 프리필터' 만 담당하고,
    //    도메인 조건(가격/수량/송장번호/상태...)은 Dexie 가 data.* 인덱스로 처리합니다.
    //  → 도메인 필드가 늘어나도 이 스키마는 영원히 그대로입니다. (Rust 재빌드 불필요)
    pub const SCHEMA_VERSION: &'static str = "v6:gemma2-768";

    pub async fn init_all_tables(&self) -> Result<()> {
        // 🌟 [TABLE COLLAPSE] sales / tracking / event 물리 테이블을 폐기합니다.
        //    scheduler 가 어차피 items 에 이중 upsert 하고 있었고,
        //    lib.rs 의 target_table match 와 어긋나 'review 는 items 에 저장되는데
        //    event 에서 조회' 같은 구조적 0건 버그를 만들던 원인입니다.
        //    items 단일 테이블 + type 컬럼 파티셔닝으로 대체합니다.
        let tables = vec!["items", "users", "pages"];

        // 🌟 [LEGACY DROP] 이전 버전이 만든 '도메인 분할' 테이블만 정리합니다.
        //    talks 는 도메인 분할이 아니라 별도 스키마(role/task_id/status)를 가진
        //    메시지 테이블이므로 절대 포함시키면 안 됩니다.
        //    (init_task_table 이 별도로 관리합니다)
        for legacy in ["sales", "tracking", "event"] {
            let existing_legacy = self.conn.table_names().execute().await.unwrap_or_default();
            if existing_legacy.contains(&legacy.to_string()) {
                println!("[Store] Dropping legacy partition table: {}", legacy);
                let _ = self.conn.drop_table(legacy, &[]).await;
                let _ = std::fs::remove_dir_all(format!("{}/{}.lance", self.base_path, legacy));
            }
        }

        let item_field = Field::new("item", DataType::Float32, true);
        let vision_field = Field::new("item", DataType::Float32, true);
        let schema = Arc::new(Schema::new(vec![
            // ── 봉투(Envelope) : 3개 저장소(D1 / LanceDB / Dexie) 공통 계약 ──
            Field::new("id", DataType::Utf8, false),
            Field::new("type", DataType::Utf8, false),
            Field::new("flag", DataType::Utf8, true),
            Field::new("from", DataType::Utf8, true),
            Field::new("to", DataType::Utf8, true),
            Field::new("cc", DataType::Utf8, true),
            Field::new("bcc", DataType::Utf8, true),
            Field::new("ref", DataType::Utf8, true),
            Field::new("mode", DataType::Utf8, true),
            Field::new("data", DataType::Utf8, false),
            Field::new("created_at", DataType::Int64, false),
            Field::new("updated_at", DataType::Int64, false),
            // ── 검색 부품 : LanceDB 전용. 도메인 컬럼이 아님 ──
            Field::new("vector", DataType::FixedSizeList(Arc::new(item_field), logis_schema::embed_space::EMBED_DIM as i32), true),
            // 🌟 [비전 벡터] DocVision (Slot V / unified 768d) 풀링 벡터.
            //    이미지 추출 문서에만 실제 값이 들어가고,
            //    텍스트 전용 문서는 0 벡터입니다.
            //    컬럼 순서: 12=vector, 13=vision_vec, 14=text, 15=masked_text, 16=schema_v4
            Field::new("vision_vec", DataType::FixedSizeList(Arc::new(vision_field), logis_schema::embed_space::VISION_EMBED_DIM as i32), true),
            Field::new("text", DataType::Utf8, false),
            Field::new("masked_text", DataType::Utf8, true),
            // ── 스키마 세대 각인 : 세대가 바뀌면 전량 재생성 ──
            Field::new("schema_v4", DataType::Utf8, true),
        ]));

        let uri = self.base_path.clone();
        let existing = self.conn.table_names().execute().await?;

        for name in tables {
            if existing.contains(&name.to_string()) {
                match self.conn.open_table(name).execute().await {
                    Ok(table) => {
                        let current_schema = table.schema().await.unwrap_or_else(|_| Arc::new(Schema::new(Vec::<Field>::new())));
                        let is_v4 = current_schema.field_with_name("schema_v4").is_ok();
                        let has_vision_vec = current_schema.field_with_name("vision_vec").is_ok();
                        let vector_dim_ok = matches!(
                            current_schema.field_with_name("vector").map(|f| f.data_type()),
                            Ok(DataType::FixedSizeList(_, n)) if *n == logis_schema::embed_space::EMBED_DIM as i32
                        );
                        let vision_dim_ok = matches!(
                            current_schema.field_with_name("vision_vec").map(|f| f.data_type()),
                            Ok(DataType::FixedSizeList(_, n)) if *n == logis_schema::embed_space::VISION_EMBED_DIM as i32
                        );

                        let mut version_ok = true;
                        if is_v4 {
                            if let Ok(res) = table.query().limit(1).execute().await {
                                if let Ok(batches) = res.try_collect::<Vec<_>>().await {
                                    for b in batches {
                                        if b.num_rows() == 0 { continue; }
                                        if let Some(col) = b.column(16).as_any().downcast_ref::<StringArray>() {
                                            if col.value(0) != Self::SCHEMA_VERSION {
                                                println!(
                                                    "[Store] Schema version drift on {}: stored='{}' expected='{}'",
                                                    name, col.value(0), Self::SCHEMA_VERSION
                                                );
                                                version_ok = false;
                                            }
                                        }
                                        break;
                                    }
                                }
                            }
                        }
                        // 🌟 도메인 컬럼 잔재가 있으면 구세대입니다.
                        let has_legacy_domain = current_schema.field_with_name("status").is_ok()
                            || current_schema.field_with_name("amount").is_ok()
                            || current_schema.field_with_name("is_masked").is_ok();

                        if !is_v4 || !has_vision_vec || !vector_dim_ok || !vision_dim_ok || has_legacy_domain || !version_ok {
                            println!("[Store] Schema generation mismatch for {} (v4: {}, vec_ok: {}, vis_ok: {}, legacy_domain: {}). Recreating...", name, is_v4, vector_dim_ok, vision_dim_ok, has_legacy_domain);
                            let _ = self.conn.drop_table(name, &[]).await;
                            let _ = std::fs::remove_dir_all(format!("{}/{}.lance", uri, name));
                        } else {
                            continue;
                        }
                    },
                    Err(_) => {
                        println!("[Store] Corrupted table {} detected. Force dropping.", name);
                        let _ = self.conn.drop_table(name, &[]).await;
                        let _ = std::fs::remove_dir_all(format!("{}/{}.lance", uri, name));
                    }
                }
            }

            if let Err(_) = self.conn.create_empty_table(name, schema.clone()).execute().await {
                let _ = std::fs::remove_dir_all(format!("{}/{}.lance", uri, name));
                let _ = self.conn.create_empty_table(name, schema.clone()).execute().await;
            }

            // 🌟 [FTS] items 만 마스터 검색 대상입니다.
            //    data 컬럼 FTS 는 그대로 유지합니다. 도메인 값이 전부 data 로 내려오므로
            //    오히려 이 인덱스의 가치가 올라갑니다. (송장번호/코드 substring 매칭)
            if let Ok(table) = self.conn.open_table(name).execute().await {
                if name == "items" {
                    let _ = table.create_index(&["text"], lancedb::index::Index::FTS(
                        lancedb::index::scalar::FtsIndexBuilder::default()
                            .with_position(true)
                            .base_tokenizer("ngram".to_string())
                            .ngram_min_length(2)
                            .ngram_max_length(3)
                    )).execute().await;

                    let _ = table.create_index(&["masked_text"], lancedb::index::Index::FTS(
                        lancedb::index::scalar::FtsIndexBuilder::default()
                            .with_position(true)
                            .base_tokenizer("ngram".to_string())
                            .ngram_min_length(2)
                            .ngram_max_length(3)
                    )).execute().await;

                    let _ = table.create_index(&["data"], lancedb::index::Index::FTS(
                        lancedb::index::scalar::FtsIndexBuilder::default()
                            .with_position(true)
                            .base_tokenizer("ngram".to_string())
                            .ngram_min_length(2)
                            .ngram_max_length(3)
                    )).execute().await;

                    println!("[Store] FTS Master Index verified/created exclusively for table: {}", name);
                }
            }
        }

        // 🌟 [PHASE D] item_chunks 테이블 초기화 (변경 없음 — 순수 벡터 테이블)
        self.init_chunks_table().await?;

        match self.migrate_embedding_space().await {
            Ok(Some((from, to, pending))) => println!(
                "[Store] 🔁 [EMBED SPACE] 저장 벡터 공간 '{}' → '{}': 문서 {}건을 재임베딩 대기열로 돌리고 청크를 비웠습니다. 벡터 검색은 다시 임베딩된 문서부터 돌아오고, 그동안 FTS 는 그대로 찾습니다.",
                from, to, pending
            ),
            Ok(None) => {}
            Err(e) => println!("[Store] ⚠️ [EMBED SPACE] 저장 벡터 공간 확인 실패: {}", e),
        }

        self.ensure_scalar_indexes().await?;

        Ok(())
    }

    /// 🌟 [EMBED SPACE MIGRATION] 저장된 granite 벡터의 공간(임베딩 순전파 판본)이 이 프로세스와 다르면 다시 만들게 합니다.
    ///
    ///  ── 무엇을 하나 ──
    ///   ① items · users · pages 의 `"embed":1`(또는 true) 표식을 0 으로 돌립니다. 벡터 트랙은 `"embed":1`
    ///      행만 보므로(search_items) 예전 공간 벡터는 그 순간 검색에서 빠지고, FTS 는 그대로 찾습니다.
    ///      백그라운드 재색인(lib.rs reindex_pending_embeddings)이 대기 문서를 새 공간으로 다시 임베딩합니다.
    ///   ② item_chunks 를 비웁니다. 재색인이 청크 없는 문서의 청크를 새로 만듭니다.
    ///   ③ db/embed_space.json 에 현재 공간을 적습니다. 표식이 없는 DB 에 임베딩된 행이 있으면 그 벡터는
    ///      예전 순전파('legacy')가 만든 것입니다(표식은 ModernBERT 판본 전환과 함께 생겼습니다).
    ///  돌려주는 값: 공간을 옮겼으면 (이전 공간, 현재 공간, 대기열로 돌린 문서 수).
    pub async fn migrate_embedding_space(&self) -> Result<Option<(String, String, usize)>> {
        const EMBEDDED: &str = "data LIKE '%\"embed\":1%' OR data LIKE '%\"embed\":true%'";
        const UNMARK: &str = "replace(replace(replace(replace(data, '\"embed\":1,', '\"embed\":0,'), '\"embed\":1}', '\"embed\":0}'), '\"embed\":true,', '\"embed\":0,'), '\"embed\":true}', '\"embed\":0}')";
        let current = crate::models::embedding::forward_mode().space_tag();
        let marker = std::path::Path::new(&self.base_path).join("embed_space.json");
        let write_marker = |space: &str| -> Result<()> {
            let tmp = marker.with_extension("json.tmp");
            std::fs::write(&tmp, json!({ "space": space }).to_string())?;
            std::fs::rename(&tmp, &marker)?;
            Ok(())
        };
        let names = self.conn.table_names().execute().await?;
        let doc_tables: Vec<&str> = ["items", "users", "pages"]
            .into_iter()
            .filter(|t| names.iter().any(|n| n == t))
            .collect();
        let stored = std::fs::read_to_string(&marker)
            .ok()
            .and_then(|s| serde_json::from_str::<Value>(&s).map(logis_schema::json_order::sorted).ok())
            .and_then(|v| v.get("space").and_then(|x| x.as_str()).map(|x| x.to_string()));
        let stored = match stored {
            Some(s) => s,
            None => {
                let mut embedded = 0usize;
                for t in doc_tables.iter() {
                    let table = self.conn.open_table(*t).execute().await?;
                    embedded += table.count_rows(Some(EMBEDDED.to_string())).await?;
                }
                if embedded == 0 {
                    write_marker(current)?;
                    return Ok(None);
                }
                "legacy".to_string()
            }
        };
        if stored == current {
            return Ok(None);
        }
        let mut pending = 0usize;
        for t in doc_tables.iter() {
            let table = self.conn.open_table(*t).execute().await?;
            let n = table.count_rows(Some(EMBEDDED.to_string())).await?;
            if n == 0 {
                continue;
            }
            table.update().only_if(EMBEDDED).column("data", UNMARK).execute().await?;
            pending += n;
        }
        if names.iter().any(|n| n == "item_chunks") {
            let chunks = self.conn.open_table("item_chunks").execute().await?;
            chunks.delete("chunk_id IS NOT NULL").await?;
        }
        write_marker(current)?;
        Ok(Some((stored, current.to_string(), pending)))
    }

    fn canonicalize_data(mut v: Value, seed_defaults: bool) -> Value {
        use crate::utils::canonical::{kind_of, iso_to_epoch_ms, CanonKind};
        const SEED_KEYS: &[(&str, CanonKind)] = &[
            // ── 식별자 ──
            ("id", CanonKind::Identifier),
            ("no", CanonKind::Identifier),
            ("code", CanonKind::Identifier),
            ("tracking_number", CanonKind::Identifier),
            ("stock_keeping_unit", CanonKind::Identifier),
            ("barcode", CanonKind::Identifier),
            ("digest", CanonKind::Identifier),
            // ── 수치 ──
            ("index", CanonKind::Numeric),
            ("goods", CanonKind::Numeric),
            ("order", CanonKind::Numeric),
            ("tracking", CanonKind::Numeric),
            ("status", CanonKind::Numeric),
            ("created_at", CanonKind::Numeric),
            ("updated_at", CanonKind::Numeric),
            // ── 불리언 ──
            ("embed", CanonKind::Boolean),
            // ── 배열 ──
            ("tags", CanonKind::Tags),
        ];

        let obj = match v.as_object_mut() {
            Some(o) => o,
            None => return json!({}),
        };
        let existing: Vec<String> = logis_schema::json_order::sorted_keys(obj).cloned().collect();
        for k in existing {
            let kind = kind_of(&k);
            if kind == CanonKind::Free { continue; }

            match kind {
                CanonKind::Identifier => {
                    let s = match obj.get(&k) {
                        Some(Value::Null) | None => continue,
                        Some(Value::String(s)) => s.clone(),
                        Some(Value::Number(n)) => n.to_string(),
                        Some(Value::Bool(b)) => if *b { "1".to_string() } else { "0".to_string() },
                        // 배열/객체는 식별자가 될 수 없으므로 건드리지 않습니다.
                        Some(Value::Array(_)) | Some(Value::Object(_)) => continue,
                    };
                    obj.insert(k, json!(s));
                },
                CanonKind::Numeric => {
                    let n: f64 = match obj.get(&k) {
                        None | Some(Value::Null) => continue,
                        Some(Value::Number(num)) => num.as_f64().unwrap_or(0.0),
                        Some(Value::Bool(b)) => if *b { 1.0 } else { 0.0 },
                        Some(Value::String(s)) => {
                            let t = s.trim();
                            if t.is_empty() || t == "null" || t == "N/A" { continue; }
                            if crate::utils::canonical::is_relay_index_key(&k)
                                && crate::utils::canonical::relay_text_is_content(t)
                            {
                                continue;
                            }
                            if k == "status" {
                                crate::logic::parse_status(t) as f64
                            } else if k == "rating" {
                                match crate::utils::canonical::rating_of(t) {
                                    Some(v) => v,
                                    None => continue,
                                }
                            } else if let Some(ms) = iso_to_epoch_ms(t) {
                                ms as f64
                            } else if crate::utils::ai_utils::numeric_run_count(&crate::utils::canonical::number_text(t)) > 1 {
                                continue;
                            } else {
                                match crate::utils::canonical::parse_number_run(t, false) {
                                    Some(v) => v,
                                    None => continue,
                                }
                            }
                        },
                        Some(Value::Array(_)) | Some(Value::Object(_)) => continue,
                    };
                    if n.fract() == 0.0 && n.abs() < 9e15 {
                        obj.insert(k, json!(n as i64));
                    } else {
                        obj.insert(k, json!(n));
                    }
                },
                CanonKind::Boolean => {
                    let b = match obj.get(&k) {
                        Some(Value::Bool(x)) => *x,
                        Some(Value::Number(n)) => n.as_i64().unwrap_or(0) != 0,
                        Some(Value::String(s)) => {
                            let t = s.trim();
                            if t.is_empty() { continue; }
                            t == "1" || t.eq_ignore_ascii_case("true") || crate::utils::canonical::truthy_word(t)
                        },
                        Some(Value::Array(_)) | Some(Value::Object(_)) => continue,
                        None | Some(Value::Null) => continue,
                    };
                    obj.insert(k, json!(if b { 1 } else { 0 }));
                },
                CanonKind::Tags => {
                    // 🌟 [MISSING PARITY] main.ts 는 null 을 건너뜁니다.
                    //    `_ => Vec::new()` 는 '태그 없음' 을 '빈 배열' 로 확정하는데,
                    //    Dexie 의 멀티엔트리 인덱스('*data.tags')는 빈 배열도
                    //    키를 만들지 않으므로 조회 결과는 같지만
                    //    문서 본문이 두 저장소에서 달라져 digest 비교가 어긋납니다.
                    let tags: Vec<Value> = match obj.get(&k) {
                        Some(Value::Array(arr)) => arr.iter().map(|t| {
                            if let Some(o) = t.as_object() {
                                json!(o.get("tag").and_then(|x| x.as_str()).unwrap_or(""))
                            } else if let Some(s) = t.as_str() {
                                json!(s)
                            } else {
                                json!(logis_schema::json_order::to_string_sorted(&t).trim_matches('"'))
                            }
                        }).filter(|t| t.as_str().map_or(false, |s| !s.is_empty())).collect(),
                        Some(Value::String(s)) if !s.is_empty() => vec![json!(s.clone())],
                        None | Some(Value::Null) => continue,
                        _ => Vec::new(),
                    };
                    obj.insert(k, json!(tags));
                },
                CanonKind::Free => {},
            }
        }

        // ── ② 조회 축 기본값 시딩 ──
        if seed_defaults {
            for (k, kind) in SEED_KEYS.iter() {
                if obj.get(*k).is_some() { continue; }
                let d = match kind {
                    CanonKind::Identifier => json!(""),
                    CanonKind::Numeric => json!(0),
                    CanonKind::Boolean => json!(0),
                    CanonKind::Tags => json!([]),
                    CanonKind::Free => continue,
                };
                obj.insert(k.to_string(), d);
            }
        }

        v
    }

    /// 🌟 [VECTOR CARRY] 기존 행의 벡터 2개를 그대로 읽어옵니다.
    ///
    ///  ── 왜 batch_to_docs 를 쓰지 않는가 ──
    ///   batch_to_docs 는 vector / vision_vec 을 항상 Vec::new() 로 비웁니다.
    ///   그 함수가 get_all_items 의 상시 경로이기 때문이며,
    ///   거기서 벡터를 채우면 목록 조회 한 번에 행당 1536 float 이 왕복합니다.
    ///   벡터 승계는 단건 upsert 에서만 필요하므로 전용 리더를 둡니다.
    async fn read_existing_vectors(&self, target: &str, id: &str)
        -> (Option<Vec<f32>>, Option<Vec<f32>>)
    {
        let table = match self.conn.open_table(target).execute().await {
            Ok(t) => t,
            Err(_) => return (None, None),
        };
        let batches = match table.query().only_if(format!("id = '{}'", quoted(id))).limit(1).execute().await {
            Ok(r) => r.try_collect::<Vec<_>>().await.unwrap_or_default(),
            Err(_) => return (None, None),
        };
        let read_fsl = |b: &RecordBatch, col: usize, dim: usize| -> Option<Vec<f32>> {
            let arr = b.column(col).as_any().downcast_ref::<FixedSizeListArray>()?;
            if arr.is_null(0) { return None; }
            let vals = arr.value(0);
            let f = vals.as_any().downcast_ref::<Float32Array>()?;
            if f.len() != dim { return None; }
            let v: Vec<f32> = (0..dim).map(|i| f.value(i)).collect();
            if v.iter().all(|&x| x == 0.0) { return None; }
            Some(v)
        };
        for b in batches {
            if b.num_rows() == 0 { continue; }
            // 컬럼 순서: 9 = data, 12 = vector(768), 13 = vision_vec(768)
            // 🌟 [EMBED SPACE] 텍스트 벡터는 저장 행이 embed=1 일 때만 승계합니다. 실벡터를 쓰는 행은 언제나
            //    embed=1 로 기록되므로, embed=0 인데 벡터가 남은 행은 migrate_embedding_space 가 대기열로 돌린
            //    예전 공간 벡터입니다. 그 벡터를 승계하면 동기화 한 번에 embed=1 로 되살아나 재색인에서 빠집니다.
            //    비전 벡터(SigLIP2)는 임베딩 공간과 무관하므로 그대로 승계합니다.
            let embedded = b
                .column(9)
                .as_any()
                .downcast_ref::<StringArray>()
                .map_or(true, |d| {
                    let s = d.value(0);
                    s.contains("\"embed\":1") || s.contains("\"embed\":true")
                });
            let text_vec = if embedded { read_fsl(&b, 12, logis_schema::embed_space::EMBED_DIM) } else { None };
            return (text_vec, read_fsl(&b, 13, logis_schema::embed_space::VISION_EMBED_DIM));
        }
        (None, None)
    }

    const STORE_STAMPED_KEYS: [&'static str; 15] = [
        "id", "type", "mode", "created_at", "updated_at",
        "from", "to", "cc", "bcc", "ref",
        "digest", "has_vision", "embed", "text", "masked_text",
    ];

    fn collect_filled_fields(v: &Value, depth: usize, out: &mut Vec<String>) {
        let obj = match v.as_object() { Some(o) => o, None => return };
        for (k, val) in logis_schema::json_order::sorted_iter(obj) {
            if Self::STORE_STAMPED_KEYS.iter().any(|s| *s == k.as_str()) { continue; }
            let filled = match val {
                Value::Null => false,
                Value::String(s) => !s.trim().is_empty(),
                Value::Array(a) => !a.is_empty(),
                Value::Object(o) => !o.is_empty(),
                _ => true,
            };
            if filled && !out.iter().any(|x| x == k) { out.push(k.clone()); }
            if depth == 0 { continue; }
            match val {
                Value::Object(_) => Self::collect_filled_fields(val, depth - 1, out),
                Value::Array(a) => {
                    for e in a.iter() {
                        if e.is_object() { Self::collect_filled_fields(e, depth - 1, out); }
                    }
                }
                _ => {}
            }
        }
    }

    pub async fn upsert_item(
        &self, table_name: &str, id: &str, type_: &str, mut data_val: Value, vector: Option<Vec<f32>>,
        vision_vec: Option<Vec<f32>>,
        from: Option<&str>, to: Option<&str>, cc: Option<&str>, bcc: Option<&str>, r#ref: Option<&str>, digest: Option<&str>
    ) -> Result<()> {
        let target = Self::resolve_table(if table_name.is_empty() { "items" } else { table_name });
        let table = self.conn.open_table(target).execute().await?;

        // 🌟 [ID FIRST] id 해석을 가장 먼저 확정합니다.
        //    기존에는 read_existing_vectors 안에서 id 해석 로직이 한 번 더 복제되어 있었고,
        //    그 복제본이 final_id 계산과 어긋나면 벡터 승계가 조용히 실패했습니다.
        let final_id = if id.is_empty() {
            data_val.get("id").and_then(|v| v.as_str()).unwrap_or("").to_string()
        } else { id.to_string() };
        if final_id.is_empty() { return Ok(()); }

        // 🌟 [VECTOR PRESERVE]
        //
        //  ── 무엇이 문제였나 ──
        //   syncData / pullTradingData 는 벡터를 들고 오지 않으므로 vector = None 입니다.
        //   그런데 아래에서 None 은 vec![0.0; 384] 로 덮이고,
        //   동시에 old_embedded 분기가 data.embed = 1 을 강제 주입합니다.
        //   결과는 '0 벡터 + embed=1' 이며,
        //   runLocalEmbeddingSync 는 embed != 1 만 후보로 삼으므로
        //   그 문서의 벡터 검색이 영구히 죽습니다.
        //   (migrate_team_identity 는 이 함정을 알고 embed 를 제거하는데,
        //    3초마다 도는 상시 경로가 반대로 하고 있었습니다)
        //
        //  ── 왜 '승계' 인가 ──
        //   서버 동기화는 봉투(cc/bcc/ref)와 도메인 값만 갱신합니다.
        //   text 가 그대로면 벡터도 그대로여야 하고,
        //   text 가 바뀌었으면 reindex 가 다시 만들어야 합니다.
        //   어느 쪽이든 '0 으로 지우기' 가 정답인 경우는 없습니다.
        let (stored_vec, stored_vision) = self.read_existing_vectors(target, &final_id).await;
        let vector_gain = stored_vec.is_none()
            && vector.as_ref().map_or(false, |v| v.len() == logis_schema::embed_space::EMBED_DIM && v.iter().any(|&x| x != 0.0));
        let vision_gain = stored_vision.is_none()
            && vision_vec.as_ref().map_or(false, |v| v.len() == logis_schema::embed_space::VISION_EMBED_DIM && v.iter().any(|&x| x != 0.0));
        let vector = vector.filter(|v| !v.is_empty()).or(stored_vec);
        let vision_vec = vision_vec.filter(|v| !v.is_empty()).or(stored_vision);
        // 🌟 [SKIP GUARD v2] digest 는 이제 물리 컬럼이 아니라 data.digest 입니다.
        //    기존 문서의 digest 를 읽으려면 json_data 를 파싱해야 합니다.
        //
        //  ── v1 의 결함 ①: 봉투 변경을 무시했습니다 ──
        //   digest 는 text 만으로 만들어집니다. 그래서 서버가 cc / bcc / ref / to 만 바꿔
        //   내려보내면 old_digest == new_digest 가 되어 return Ok(()) 로 빠지고,
        //   봉투가 영구히 옛 값으로 남습니다.
        //   '봉투는 LanceDB 담당' 이라는 v4 계약과 정면으로 충돌합니다.
        //   (team 마이그레이션 / 사이트 재스코프 이후 목록·검색이 어긋나는 직접 원인)
        //
        //  ── v1 의 결함 ②: 압축 페이로드에서 updated_at 을 0 으로 읽었습니다 ──
        //   updated_at 이 gzip/base64 블롭 안에 있으면 여기서는 0 이 됩니다.
        //   그러면 doc.updated_at_ts >= 0 이 항상 참이 되어 정상 갱신이 스킵될 수 있습니다.
        //   블롭이 미해제 상태이면 아예 스킵 판정을 하지 않습니다.
        let new_digest = digest.unwrap_or("").to_string();
        let new_updated_at = data_val.get("updated_at").and_then(|v| v.as_i64()).unwrap_or(0);
        let has_pending_blob = data_val
            .get("data")
            .and_then(|v| v.as_str())
            .map_or(false, |s| s.len() > 50);
        let mut first_seen: i64 = 0;
        if let Some(doc) = self.get_item_by_id(target, &final_id).await? {
            // The same content under another envelope is as old as it was, and so is one that comes without a digest: nothing says that it is new. A
            // paper that takes the place of the stub another one left for its number, or that was read anew, is new: the page asks for the ten newest
            // records when a reading is done, and would not find it.
            let stored_digest = serde_json::from_str::<Value>(&doc.json_data).ok().and_then(|v| v.get("digest").and_then(|d| d.as_str()).map(str::to_string));
            if new_digest.is_empty() || stored_digest.as_deref() == Some(new_digest.as_str()) {
                first_seen = doc.created_at_ts;
            }
            let envelope_same = doc.r#type == type_
                && doc.from == resolve_envelope_field(from, &data_val, "from")
                && doc.to == resolve_envelope_field(to, &data_val, "to")
                && doc.cc == resolve_envelope_field(cc, &data_val, "cc")
                && doc.bcc == resolve_envelope_field(bcc, &data_val, "bcc")
                && doc.r#ref == resolve_envelope_field(r#ref, &data_val, "ref");
            if !has_pending_blob
                && envelope_same
                && doc.updated_at_ts >= new_updated_at
                && !new_digest.is_empty()
            {
                let old_json = serde_json::from_str::<Value>(&doc.json_data).map(logis_schema::json_order::sorted).ok();
                let old_digest = old_json
                    .as_ref()
                    .and_then(|v| v.get("digest").and_then(|d| d.as_str()).map(|s| s.to_string()))
                    .unwrap_or_default();
                if old_digest == new_digest {
                    let repair_keys = ["index", "goods", "order", "tracking", "event", "no", "code", "tracking_number"];
                    let incoming = {
                        let mut part = serde_json::Map::new();
                        for k in repair_keys.iter() {
                            if let Some(v) = data_val.get(*k) {
                                part.insert(k.to_string(), v.clone());
                            }
                        }
                        Self::canonicalize_data(Value::Object(part), false)
                    };
                    let stored_of = |k: &str| old_json.as_ref().and_then(|v| v.get(k));
                    let mut key_repair: Vec<String> = Vec::new();
                    if let Some(inc) = incoming.get("index") {
                        let stored = stored_of("index");
                        if stored != Some(inc) {
                            let team = resolve_envelope_field(to, &data_val, "to");
                            let proves = |v: Option<&Value>| -> bool {
                                v.and_then(|x| x.as_u64())
                                    .filter(|n| *n <= u64::from(u32::MAX))
                                    .map_or(false, |n| crate::scheduler::entity_id(&team, n as u32) == final_id)
                            };
                            if !proves(stored) && proves(Some(inc)) {
                                key_repair.push("index".to_string());
                            }
                        }
                    }
                    for k in repair_keys.iter().skip(1) {
                        let stored_empty = stored_of(k).map_or(false, crate::utils::canonical::relay_key_is_empty);
                        let incoming_real = incoming
                            .get(*k)
                            .map_or(false, |v| !crate::utils::canonical::relay_key_is_empty(v));
                        if stored_empty && incoming_real {
                            key_repair.push(k.to_string());
                        }
                    }
                    let mut rel_repair: Vec<(String, Value)> = Vec::new();
                    if let Some(obj) = data_val.as_object() {
                        let mut rel_part = serde_json::Map::new();
                        for (k, v) in obj.iter() {
                            let is_lineage_key = k.starts_with("rel_")
                                || matches!(
                                    k.as_str(),
                                    "superseded_by"
                                        | "supersedes"
                                        | "supersede_reason"
                                        | "lot_ref"
                                        | "contract_ref"
                                        | "consol_ref"
                                        | "canonical_relay_key"
                                        | "order_lines"
                                        | "trade_lines"
                                        | "containers"
                                        | "handling_unit_refs"
                                        | "logistics_events"
                                        | "ucp600_audit"
                                        | "lot_audit"
                                );
                            if is_lineage_key {
                                rel_part.insert(k.clone(), v.clone());
                            }
                        }
                        if !rel_part.is_empty() {
                            let canon_rel = Self::canonicalize_data(Value::Object(rel_part), false);
                            if let Some(canon_obj) = canon_rel.as_object() {
                                for (k, v) in canon_obj.iter() {
                                    let non_empty = match v {
                                        Value::Array(a) => !a.is_empty(),
                                        Value::Object(m) => !m.is_empty(),
                                        _ => !crate::utils::canonical::relay_key_is_empty(v),
                                    };
                                    if non_empty && stored_of(k) != Some(v) {
                                        rel_repair.push((k.clone(), v.clone()));
                                    }
                                }
                            }
                        }
                    }
                    if !key_repair.is_empty() || !rel_repair.is_empty() {
                        if let Some(mut patched) = old_json.clone() {
                            if let Some(dst) = patched.as_object_mut() {
                                if let Some(src) = incoming.as_object() {
                                    for k in key_repair.iter() {
                                        if let Some(v) = src.get(k.as_str()) {
                                            dst.insert(k.clone(), v.clone());
                                        }
                                    }
                                }
                                for (k, v) in rel_repair.iter() {
                                    dst.insert(k.clone(), v.clone());
                                }
                            }
                            data_val = patched;
                        }
                        println!(
                            "[STORE] 🧭 [KEY REPAIR] id='{}' digest 동일하지만 식별/릴레이/계보 키 {:?} + rel {:?} 를 갱신 기록합니다.",
                            final_id,
                            key_repair,
                            rel_repair.iter().map(|(k, _)| k.as_str()).collect::<Vec<_>>()
                        );
                    } else if vector_gain || vision_gain {
                        println!(
                            "[STORE] 🧲 [VECTOR GAIN] id='{}' digest 는 동일하지만 저장본에 없던 벡터를 이번 호출이 들고 왔습니다. (text={} / vision={}) 스킵을 취소하고 기록합니다.",
                            final_id, vector_gain, vision_gain
                        );
                    } else {
                        return Ok(());
                    }
                }
            }
            if !envelope_same {
                println!(
                    "[STORE] ✉️ [ENVELOPE CHANGED] id='{}' 의 봉투가 변경되어 digest 가 같아도 재기록합니다. (from/to/cc/bcc/ref/type)",
                    final_id
                );
            }
            let old_data = serde_json::from_str::<Value>(&doc.json_data).map(logis_schema::json_order::sorted).ok();
            let old_embedded = old_data.as_ref()
                .and_then(|v| v.get("embed"))
                .map(|v| v.as_i64().unwrap_or(0) == 1 || v.as_bool().unwrap_or(false))
                .unwrap_or(false);
            if old_embedded {
                if let Some(obj) = data_val.as_object_mut() {
                    if obj.get("embed").map_or(true, |v| v.as_i64().unwrap_or(0) != 1) {
                        obj.insert("embed".to_string(), json!(1));
                    }
                }
            }
        }

        println!("[DEBUG] store.upsert_item (v4) - Table: {}, ID: {}, Type: {}", target, final_id, type_);

        let has_real_vision = vision_vec
            .as_ref()
            .map(|v| v.len() == logis_schema::embed_space::VISION_EMBED_DIM && v.iter().any(|&x| x != 0.0))
            .unwrap_or(false);
        let has_real_vector = vector
            .as_ref()
            .map(|v| v.len() == logis_schema::embed_space::EMBED_DIM && v.iter().any(|&x| x != 0.0))
            .unwrap_or(false);
        let presence_id = final_id.clone();

        let _ = table.delete(&format!("id = '{}'", quoted(&final_id))).await;
        let mut final_data = data_val.clone();
        if let Some(blob_base64) = final_data.get("data").and_then(|v| v.as_str()) {
            if blob_base64.len() > 50 {
                use base64::prelude::BASE64_STANDARD;
                use base64::Engine;
                if let Ok(decoded) = BASE64_STANDARD.decode(blob_base64) {
                    if let Ok(decompressed) = crate::utils::compression::decompress_to_value(&decoded) {
                        if let Some(base_obj) = final_data.as_object_mut() {
                            if let Some(inner_obj) = decompressed.as_object() {
                                for (k, v) in logis_schema::json_order::sorted_iter(inner_obj) {
                                    // 봉투 필드는 덮어쓰지 않습니다.
                                    if !base_obj.contains_key(k) || k == "action" || k == "summary" || k == "relate" || k == "text" || k == "masked_text" || k == "embed" || k == "href" || k == "link" || k == "origin" {
                                        base_obj.insert(k.clone(), v.clone());
                                    }
                                }
                            }
                            base_obj.remove("data");
                        }
                    }
                }
            }
        }

        let src = &final_data;
        let mode_str = match src.get("mode").and_then(|v| v.as_str()) {
            Some(m) if !m.trim().is_empty() => m.trim().to_string(),
            _ => {
                let inferred = infer_mode(type_);
                if inferred != "commerce" {
                    println!(
                        "[STORE] 🧭 [MODE INFER] id='{}' type='{}' 에 mode 가 없어 '{}' 로 확정합니다.",
                        final_id, type_, inferred
                    );
                }
                inferred.to_string()
            }
        };
        let has_updated_key = src.get("updated_at").is_some();
        let new_updated_at = src.get("updated_at").and_then(|v| v.as_i64()).unwrap_or(new_updated_at);
        let wall_now = chrono::Utc::now().timestamp_millis();
        let is_domain_item = matches!(target, "items");
        let updated_ts = if has_updated_key {
            new_updated_at
        } else if is_domain_item {
            0
        } else {
            wall_now
        };
        let created_at = src.get("created_at")
            .and_then(|v| v.as_i64())
            .filter(|v| *v > 0)
            .unwrap_or(if first_seen > 0 { first_seen } else { wall_now });
        let env_from = resolve_envelope_field(from, &final_data, "from");
        let env_to   = resolve_envelope_field(to,   &final_data, "to");
        let env_cc   = resolve_envelope_field(cc,   &final_data, "cc");
        let env_bcc  = resolve_envelope_field(bcc,  &final_data, "bcc");
        let env_ref  = resolve_envelope_field(r#ref, &final_data, "ref");

        if let Some(obj) = final_data.as_object_mut() {
            if let Some(p) = obj.get("price").cloned() {
                if obj.get("sale_price").is_none() { obj.insert("sale_price".to_string(), p); }
            }
            obj.insert("id".to_string(), json!(final_id.clone()));
            obj.insert("type".to_string(), json!(type_));
            obj.insert("mode".to_string(), json!(mode_str.clone()));
            obj.insert("created_at".to_string(), json!(created_at));
            obj.insert("updated_at".to_string(), json!(updated_ts));
            obj.insert("from".to_string(), json!(env_from.clone()));
            obj.insert("to".to_string(), json!(env_to.clone()));
            obj.insert("cc".to_string(), json!(env_cc.clone()));
            obj.insert("bcc".to_string(), json!(env_bcc.clone()));
            obj.insert("ref".to_string(), json!(env_ref.clone()));
            if !new_digest.is_empty() {
                obj.insert("digest".to_string(), json!(new_digest.clone()));
            }
            if has_real_vision {
                obj.insert("has_vision".to_string(), json!(1));
            }
            if has_real_vector {
                obj.insert("embed".to_string(), json!(1));
            } else if obj.get("embed").map_or(false, |v| v.as_i64().unwrap_or(0) == 1 || v.as_bool().unwrap_or(false)) {
                println!(
                    "[STORE] 🧹 [EMBED CLAIM DROP] id='{}' 의 embed=1 표식을 내립니다. 이번에 기록되는 텍스트 벡터가 0 벡터입니다. 다음 임베딩 회차의 후보로 되돌립니다.",
                    final_id
                );
                obj.insert("embed".to_string(), json!(0));
            }
        }
        let seed_defaults = needs_domain_seed(target, type_);
        let final_data = Self::canonicalize_data(final_data, seed_defaults);

        let json_str = logis_schema::json_order::to_string_sorted(&final_data);
        // Phase 4-2 D3: Keep sparse inverted index synchronized on item upsert.
        if target == "items" {
            let val_txt = logis_search::fusion::value_text(&json_str);
            if let Ok(mut g) = self.sparse_index.write() {
                g.upsert_text(&final_id, &mode_str, &env_cc, type_, &val_txt);
                let _ = g.save(&self.sparse_dir());
            }
        }
        let text_content = final_data.get("text").and_then(|s| s.as_str()).unwrap_or("").to_string();
        let masked_text_content = final_data.get("masked_text").and_then(|s| s.as_str()).unwrap_or(&text_content).to_string();
        let flag_str = final_data.get("flag").and_then(|v| v.as_str()).unwrap_or("").to_string();

        let schema = table.schema().await?;

        let safe_vector = match vector {
            Some(v) if v.len() == logis_schema::embed_space::EMBED_DIM => v,
            _ => vec![0.0; logis_schema::embed_space::EMBED_DIM],
        };
        let values_builder = Float32Array::from(safe_vector);
        let list_field = Field::new("item", DataType::Float32, true);
        let list_array = FixedSizeListArray::try_new(Arc::new(list_field), logis_schema::embed_space::EMBED_DIM as i32, Arc::new(values_builder), None)?;
        let safe_vision_vec = match vision_vec {
            Some(v) if v.len() == logis_schema::embed_space::VISION_EMBED_DIM => v,
            _ => vec![0.0; logis_schema::embed_space::VISION_EMBED_DIM],
        };
        let vision_values_builder = Float32Array::from(safe_vision_vec);
        let vision_list_field = Field::new("item", DataType::Float32, true);
        let vision_list_array = FixedSizeListArray::try_new(Arc::new(vision_list_field), logis_schema::embed_space::VISION_EMBED_DIM as i32, Arc::new(vision_values_builder), None)?;
        let batch = RecordBatch::try_new(schema.clone(), vec![
            Arc::new(StringArray::from(vec![final_id])),
            Arc::new(StringArray::from(vec![type_])),
            Arc::new(StringArray::from(vec![flag_str])),
            Arc::new(StringArray::from(vec![env_from])),
            Arc::new(StringArray::from(vec![env_to])),
            Arc::new(StringArray::from(vec![env_cc])),
            Arc::new(StringArray::from(vec![env_bcc])),
            Arc::new(StringArray::from(vec![env_ref])),
            Arc::new(StringArray::from(vec![mode_str])),
            Arc::new(StringArray::from(vec![json_str])),
            Arc::new(Int64Array::from(vec![created_at])),
            Arc::new(Int64Array::from(vec![updated_ts])),
            Arc::new(list_array),
            Arc::new(vision_list_array),
            Arc::new(StringArray::from(vec![text_content])),
            Arc::new(StringArray::from(vec![masked_text_content])),
            Arc::new(StringArray::from(vec![Self::SCHEMA_VERSION])),
        ])?;
        table.add(vec![batch]).execute().await?;
        let is_relay_draft = (updated_ts == 0 && new_digest.is_empty())
            || matches!(
                crate::utils::canonical::ledger_prior(Some(&final_data)),
                crate::utils::canonical::LedgerPrior::Draft | crate::utils::canonical::LedgerPrior::Placeholder
            );
        if is_relay_draft {
            println!(
                "[STORE] 🧾 [PRESENCE SKIP] id='{}' type='{}' 은 릴레이가 만든 빈 초안입니다. 저장 사전에 넣지 않습니다. 초안은 '이 서식이 그 축을 보통 갖는가' 라는 관측에 기여할 수 없는데, 문서 1건을 추출할 때마다 10건 이상 생기므로 그대로 두면 껍데기가 다수를 이뤄 실제 문서의 축 보유율을 0 에 가깝게 끌어내립니다.",
                presence_id, type_
            );
        } else if !is_domain_item {
            crate::utils::score_dynamics::presence_forget(&presence_id);
        } else {
            let mut present_fields: Vec<String> = Vec::new();
            Self::collect_filled_fields(&final_data, 1, &mut present_fields);
            crate::utils::score_dynamics::presence_record(type_, &presence_id, &present_fields);
        }
        Ok(())
    }

    pub async fn initialize_user_profiles(&self, user_address: &str, user_email: &str, flag: &str) -> Result<()> {
        let team_id = crate::utils::hash::hash_id(user_address);
        let user_name = user_email.split('@').next().unwrap_or("user");
        let mut base = json!({"pages": {}, "goods": {"draft": 0, "count": 0}, "order": {"draft": 0, "count": 0}, "event": {"draft": 0, "count": 0}, "coupon": {"draft": 0, "count": 0}, "tracking": {"draft": 0, "count": 0}, "search": {"draft": 0, "count": 0}, "review": {"draft": 0, "count": 0}, "member": {"draft": 0, "count": 0}});
        let properties = vec!["price", "quantity", "width", "height", "length", "weight", "shipping_fee", "shipping_duration", "sale_price", "supply_price", "low_stock_threshold", "discount", "min_order_amount", "max_discount_amount", "usage_limit", "usage_per", "started_at", "expired_at"];
        if let Some(base_obj) = base.as_object_mut() {
            for (table_name, table_val) in logis_schema::json_order::sorted_iter_mut(base_obj) {
                if table_name != "pages" {
                    if let Some(table_obj) = table_val.as_object_mut() {
                        for prop in &properties { table_obj.insert(prop.to_string(), json!({"max": 0, "min": 0})); }
                    }
                }
            }
        }

        let team_data = json!({
            "flag": flag,
            "mode": "commerce",
            "name": format!("{}'s team", user_name),
            "title": "",
            "region": null,
            "page_count": 0,
            "favicon": null,
            "text": format!("{}'s team", user_name),
            "base": base
        });
        let user_data = json!({
            "flag": flag,
            "mode": "commerce",
            "name": user_name,
            "title": "",
            "region": null,
            "page_count": 0,
            "favicon": null,
            "text": user_name
        });

        self.upsert_item("users", &team_id, "team", team_data, None, None, Some(user_address), Some(&team_id), None, None, None, None).await?;
        self.upsert_item("users", user_address, "user", user_data, None, None, Some(user_address), Some(&team_id), None, None, None, None).await?;
        Ok(())
    }

    pub async fn migrate_team_identity(
        &self,
        old_to: &str,
        new_to: &str,
        new_from: &str,
    ) -> Result<usize> {
        if old_to == new_to { return Ok(0); }
        let mut migrated = 0usize;
        let tables = ["items", "users", "pages"];
        for table in tables {
            let filter = format!("`to` = '{}'", quoted(old_to));
            let docs = self.get_all_items(table, 5000, 0, Some(filter)).await.unwrap_or_default();
            for doc in docs {
                let mut data: Value = serde_json::from_str(&doc.json_data).map(logis_schema::json_order::sorted).unwrap_or(json!({}));
                if let Some(obj) = data.as_object_mut() {
                    obj.insert("to".to_string(), json!(new_to));
                    obj.insert("from".to_string(), json!(new_from));
                }
                if let Some(obj) = data.as_object_mut() {
                    obj.remove("embed");
                }
                let _ = self.delete_chunks_by_item(&doc.id).await;
                let _ = self.upsert_item(
                    table,
                    &doc.id,
                    &doc.r#type,
                    data,
                    None, // 벡터는 reindex 가 재생성합니다 (embed 마커 제거로 후보 복귀)
                    None,
                    Some(new_from),
                    Some(new_to),
                    Some(&doc.cc),
                    Some(&doc.bcc),
                    Some(&doc.r#ref),
                    None,
                ).await;
                migrated += 1;
            }
        }
        if migrated > 0 {
            println!("[MIGRATE] team identity '{}' → '{}' : {} docs migrated", old_to, new_to, migrated);
        }
        Ok(migrated)
    }

    pub async fn migrate_mode_by_type(&self) -> Result<usize> {
        use crate::utils::bias_schema::TRADE_DOC_TYPES;

        const LOWER_COLLIDE: [&str; 4] = ["co", "id", "ca", "pc"];
        let type_in = TRADE_DOC_TYPES
            .iter()
            .flat_map(|t| {
                let up = t.to_uppercase();
                let low = t.to_lowercase();
                if LOWER_COLLIDE.iter().any(|c| *c == low) {
                    vec![up]
                } else {
                    vec![up, low]
                }
            })
            .collect::<std::collections::BTreeSet<_>>()
            .into_iter()
            .map(|t| format!("'{}'", t.replace('\'', "''")))
            .collect::<Vec<_>>()
            .join(", ");
        // 🌟 mode 조건을 SQL 에서 빼고 Rust 에서 판정합니다.
        //    type 대소문자 교정 대상(mode 는 맞지만 type 이 소문자인 행)까지
        //    같은 순회로 처리하기 위함입니다.
        let filter = format!("type IN ({})", type_in);
        let docs = match self.get_all_items("items", 5000, 0, Some(filter)).await {
            Ok(d) => d,
            Err(e) => {
                println!("[MIGRATE] ⚠️ mode 마이그레이션 조회 실패(무시하고 진행): {}", e);
                return Ok(0);
            }
        };
        if docs.is_empty() {
            return Ok(0);
        }
        println!(
            "[MIGRATE] 🚢 mode 오태깅 무역 문서 {}건 발견. 'shipping' 으로 교정하고 재인덱싱 대상으로 되돌립니다.",
            docs.len()
        );
                let mut migrated = 0usize;
        for doc in docs {
            // 🌟 표준형(대문자)과 다르면 type 도 함께 교정합니다.
            let canon_type = crate::utils::bias_schema::canonical_trade_doc_code(&doc.r#type)
                .map(|c| c.to_string())
                .unwrap_or_else(|| doc.r#type.clone());
            let mode_wrong = doc.mode != "shipping";
            let type_wrong = doc.r#type != canon_type;
            if !mode_wrong && !type_wrong { continue; }
            let mut data: Value = serde_json::from_str(&doc.json_data).map(logis_schema::json_order::sorted).unwrap_or(json!({}));
            if let Some(obj) = data.as_object_mut() {
                obj.insert("mode".to_string(), json!("shipping"));
                obj.insert("type".to_string(), json!(canon_type.clone()));
                // 벡터·청크를 다시 만들어야 하므로 완료 마커를 지웁니다.
                obj.remove("embed");
            }
            if type_wrong {
                println!(
                    "[MIGRATE] 🚢 type 표준형 교정: id='{}' '{}' → '{}'",
                    doc.id, doc.r#type, canon_type
                );
            }
            let _ = self.delete_chunks_by_item(&doc.id).await;
            let _ = self.upsert_item(
                "items",
                &doc.id,
                &canon_type,
                data,
                None,
                None,
                Some(&doc.from),
                Some(&doc.to),
                Some(&doc.cc),
                Some(&doc.bcc),
                Some(&doc.r#ref),
                None,
            ).await;
            migrated += 1;
        }
        if migrated == 0 {
            return Ok(0);
        }
        println!("[MIGRATE] ✅ mode 교정 완료: {}건. 다음 reindex 폴링에서 shipping 트랙으로 재인덱싱됩니다.", migrated);
        Ok(migrated)
    }

    fn batch_to_docs(batch: &RecordBatch) -> Vec<TradeDocument> {
        let ids         = batch.column(0).as_any().downcast_ref::<StringArray>().unwrap();
        let types       = batch.column(1).as_any().downcast_ref::<StringArray>().unwrap();
        let flags       = batch.column(2).as_any().downcast_ref::<StringArray>().unwrap();
        let froms       = batch.column(3).as_any().downcast_ref::<StringArray>().unwrap();
        let tos         = batch.column(4).as_any().downcast_ref::<StringArray>().unwrap();
        let ccs         = batch.column(5).as_any().downcast_ref::<StringArray>().unwrap();
        let bccs        = batch.column(6).as_any().downcast_ref::<StringArray>().unwrap();
        let refs        = batch.column(7).as_any().downcast_ref::<StringArray>().unwrap();
        let modes       = batch.column(8).as_any().downcast_ref::<StringArray>().unwrap();
        let jsons       = batch.column(9).as_any().downcast_ref::<StringArray>().unwrap();
        let createds    = batch.column(10).as_any().downcast_ref::<Int64Array>().unwrap();
        let updateds    = batch.column(11).as_any().downcast_ref::<Int64Array>().unwrap();
        let texts       = batch.column(14).as_any().downcast_ref::<StringArray>().unwrap();
        let masked      = batch.column(15).as_any().downcast_ref::<StringArray>().unwrap();

        let mut out = Vec::with_capacity(batch.num_rows());
        for i in 0..batch.num_rows() {
            out.push(TradeDocument {
                id: ids.value(i).to_string(),
                r#type: types.value(i).to_string(),
                flag: flags.value(i).to_string(),
                from: froms.value(i).to_string(),
                to: tos.value(i).to_string(),
                cc: ccs.value(i).to_string(),
                bcc: bccs.value(i).to_string(),
                r#ref: refs.value(i).to_string(),
                mode: modes.value(i).to_string(),
                json_data: jsons.value(i).to_string(),
                created_at_ts: createds.value(i),
                updated_at_ts: updateds.value(i),
                text: texts.value(i).to_string(),
                masked_text: masked.value(i).to_string(),
                vector: Vec::new(),
                // 🌟 비전 벡터는 조회 시점에는 비워 둡니다.
                //    검색 트랙에서 ANN 질의에만 쓰고, 응답에는 싣지 않습니다.
                vision_vec: Vec::new(),
            });
        }
        out
    }

    /// Creates scalar BTree (`id`, `ref`, `created_at`) and Bitmap (`mode`, `type`, `cc`) indexes on `items`.
    pub async fn ensure_scalar_indexes(&self) -> Result<()> {
        let Ok(table) = self.conn.open_table("items").execute().await else {
            return Ok(());
        };
        for col in ["id", "ref", "created_at"] {
            let _ = table
                .create_index(
                    &[col],
                    lancedb::index::Index::BTree(lancedb::index::scalar::BTreeIndexBuilder::default()),
                )
                .replace(true)
                .execute()
                .await;
        }
        for col in ["mode", "type", "cc"] {
            let _ = table
                .create_index(
                    &[col],
                    lancedb::index::Index::Bitmap(lancedb::index::scalar::BitmapIndexBuilder::default()),
                )
                .replace(true)
                .execute()
                .await;
        }
        Ok(())
    }

    /// Streams ALL matching rows from `items` without any fixed cap (no 4,000 / 20,000 truncation),
    /// sorted deterministically by `created_at DESC, id ASC`.
    pub async fn fetch_all_scoped_items(&self, filter: Option<String>) -> Result<Vec<TradeDocument>> {
        let table = self.conn.open_table("items").execute().await?;
        let mut q = table.query();
        if let Some(f) = filter {
            if !f.trim().is_empty() {
                q = q.only_if(f);
            }
        }
        let results = q.execute().await?.try_collect::<Vec<_>>().await?;
        let mut docs = Vec::new();
        for batch in results {
            docs.extend(Self::batch_to_docs(&batch));
        }
        docs.sort_by(|a, b| b.created_at_ts.cmp(&a.created_at_ts).then_with(|| a.id.cmp(&b.id)));
        Ok(docs)
    }

    /// Appends a batch of prepared `TradeDocument` items in a single Arrow `RecordBatch` commit
    /// and syncs `sparse_index` once at the end (avoids N individual table commits).
    pub async fn bulk_append_items(&self, docs: &[TradeDocument]) -> Result<usize> {
        if docs.is_empty() {
            return Ok(0);
        }
        let table = self.conn.open_table("items").execute().await?;
        let schema = table.schema().await?;
        let n = docs.len();
        let emb_dim = logis_schema::embed_space::EMBED_DIM;
        let vis_dim = logis_schema::embed_space::VISION_EMBED_DIM;

        let mut flat_vec = vec![0.0f32; n * emb_dim];
        let mut flat_vis = vec![0.0f32; n * vis_dim];
        let mut ids = Vec::with_capacity(n);
        let mut types = Vec::with_capacity(n);
        let mut flags = Vec::with_capacity(n);
        let mut froms = Vec::with_capacity(n);
        let mut tos = Vec::with_capacity(n);
        let mut ccs = Vec::with_capacity(n);
        let mut bccs = Vec::with_capacity(n);
        let mut refs = Vec::with_capacity(n);
        let mut modes = Vec::with_capacity(n);
        let mut jsons = Vec::with_capacity(n);
        let mut createds = Vec::with_capacity(n);
        let mut updateds = Vec::with_capacity(n);
        let mut texts = Vec::with_capacity(n);
        let mut maskeds = Vec::with_capacity(n);
        let mut vers = Vec::with_capacity(n);

        for (idx, d) in docs.iter().enumerate() {
            ids.push(d.id.as_str());
            types.push(d.r#type.as_str());
            flags.push(d.flag.as_str());
            froms.push(d.from.as_str());
            tos.push(d.to.as_str());
            ccs.push(d.cc.as_str());
            bccs.push(d.bcc.as_str());
            refs.push(d.r#ref.as_str());
            modes.push(if d.mode.is_empty() { "commerce" } else { d.mode.as_str() });
            jsons.push(d.json_data.as_str());
            createds.push(d.created_at_ts);
            updateds.push(d.updated_at_ts);
            texts.push(d.text.as_str());
            maskeds.push(if d.masked_text.is_empty() { d.text.as_str() } else { d.masked_text.as_str() });
            vers.push(Self::SCHEMA_VERSION);
            if d.vector.len() == emb_dim {
                flat_vec[idx * emb_dim..(idx + 1) * emb_dim].copy_from_slice(&d.vector);
            }
            if d.vision_vec.len() == vis_dim {
                flat_vis[idx * vis_dim..(idx + 1) * vis_dim].copy_from_slice(&d.vision_vec);
            }
        }

        let vec_arr = FixedSizeListArray::try_new(
            Arc::new(Field::new("item", DataType::Float32, true)),
            emb_dim as i32,
            Arc::new(Float32Array::from(flat_vec)),
            None,
        )?;
        let vis_arr = FixedSizeListArray::try_new(
            Arc::new(Field::new("item", DataType::Float32, true)),
            vis_dim as i32,
            Arc::new(Float32Array::from(flat_vis)),
            None,
        )?;
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(StringArray::from(ids)),
                Arc::new(StringArray::from(types)),
                Arc::new(StringArray::from(flags)),
                Arc::new(StringArray::from(froms)),
                Arc::new(StringArray::from(tos)),
                Arc::new(StringArray::from(ccs)),
                Arc::new(StringArray::from(bccs)),
                Arc::new(StringArray::from(refs)),
                Arc::new(StringArray::from(modes)),
                Arc::new(StringArray::from(jsons)),
                Arc::new(Int64Array::from(createds)),
                Arc::new(Int64Array::from(updateds)),
                Arc::new(vec_arr),
                Arc::new(vis_arr),
                Arc::new(StringArray::from(texts)),
                Arc::new(StringArray::from(maskeds)),
                Arc::new(StringArray::from(vers)),
            ],
        )?;
        table.add(vec![batch]).execute().await?;

        if let Ok(mut g) = self.sparse_index.write() {
            for d in docs {
                let m = if d.mode.is_empty() { "commerce" } else { d.mode.as_str() };
                let val_txt = logis_search::fusion::value_text(&d.json_data);
                g.upsert_text(&d.id, m, &d.cc, &d.r#type, &val_txt);
            }
            let _ = g.save(&self.sparse_dir());
        }
        Ok(n)
    }

    /// Fetches specific items by ID in bounded chunks (200 per IN-clause).
    pub async fn fetch_items_by_ids(&self, ids: &[String]) -> Result<Vec<TradeDocument>> {
        if ids.is_empty() {
            return Ok(Vec::new());
        }
        let table = self.conn.open_table("items").execute().await?;
        let mut unique: Vec<String> = Vec::with_capacity(ids.len());
        let mut seen = std::collections::HashSet::new();
        for id in ids {
            if !id.trim().is_empty() && seen.insert(id.as_str()) {
                unique.push(id.clone());
            }
        }
        let mut docs = Vec::new();
        for chunk in unique.chunks(200) {
            let id_list = chunk
                .iter()
                .map(|id| format!("'{}'", id.replace('\'', "''")))
                .collect::<Vec<_>>()
                .join(", ");
            let results = table
                .query()
                .only_if(format!("id IN ({})", id_list))
                .execute()
                .await?
                .try_collect::<Vec<_>>()
                .await?;
            for batch in results {
                docs.extend(Self::batch_to_docs(&batch));
            }
        }
        docs.sort_by(|a, b| b.created_at_ts.cmp(&a.created_at_ts).then_with(|| a.id.cmp(&b.id)));
        Ok(docs)
    }

    /// Fetches items sharing an exact `ref` key (with optional limit when `limit > 0`).
    pub async fn fetch_items_by_ref(&self, ref_val: &str, limit: usize) -> Result<Vec<TradeDocument>> {
        let trimmed = ref_val.trim();
        if trimmed.is_empty() {
            return Ok(Vec::new());
        }
        let table = self.conn.open_table("items").execute().await?;
        let escaped = trimmed.replace('\'', "''");
        let mut q = table.query().only_if(format!("`ref` = '{}'", escaped));
        if limit > 0 {
            q = q.limit(limit);
        }
        let results = q.execute().await?.try_collect::<Vec<_>>().await?;
        let mut docs = Vec::new();
        for batch in results {
            docs.extend(Self::batch_to_docs(&batch));
        }
        docs.sort_by(|a, b| b.created_at_ts.cmp(&a.created_at_ts).then_with(|| a.id.cmp(&b.id)));
        Ok(docs)
    }

    /// Detects superseded prior trade documents (e.g. Switch B/L, MT707 L/C amendments, explicit `supersedes`,
    /// or revised same-type/same-number revisions) and persists `"superseded_by": new_doc_id` on those records.
    pub async fn apply_and_persist_supersede_chain(
        &self,
        team_id: &str,
        _cc: &str,
        doc_type: &str,
        new_doc_id: &str,
        new_data: &Value,
    ) -> Result<Vec<String>> {
        if new_doc_id.trim().is_empty() {
            return Ok(Vec::new());
        }
        let norm_new_type = logis_schema::logic::doc_type_to_code(doc_type);
        let new_doc_no = new_data
            .get("doc_number")
            .or_else(|| new_data.get("no"))
            .or_else(|| new_data.get("lc_number"))
            .and_then(|v| v.as_str())
            .map(logis_schema::hash::normalize_identifier)
            .unwrap_or_default();
        let ref_val = new_data
            .get("ref")
            .and_then(|v| v.as_str())
            .map(|s| s.trim().to_string())
            .unwrap_or_default();
        let mut explicit_targets: std::collections::HashSet<String> = std::collections::HashSet::new();
        for k in [
            "supersedes",
            "supersedes_doc",
            "supersede_target",
            "replaces_doc_id",
            "amendment_of",
            "reference_original_bl",
            "reference_amended_lc",
        ] {
            if let Some(s) = new_data.get(k).and_then(|v| v.as_str()) {
                let t = s.trim();
                if !t.is_empty() {
                    explicit_targets.insert(t.to_string());
                    let norm = logis_schema::hash::normalize_identifier(t);
                    if !norm.is_empty() {
                        explicit_targets.insert(norm);
                    }
                }
            } else if let Some(arr) = new_data.get(k).and_then(|v| v.as_array()) {
                for v in arr {
                    if let Some(s) = v.as_str() {
                        let t = s.trim();
                        if !t.is_empty() {
                            explicit_targets.insert(t.to_string());
                            let norm = logis_schema::hash::normalize_identifier(t);
                            if !norm.is_empty() {
                                explicit_targets.insert(norm);
                            }
                        }
                    }
                }
            }
        }
        let is_switch_bl = new_data.get("switch_bl").and_then(|v| v.as_bool()).unwrap_or(false)
            || new_data.get("is_switch_bl").and_then(|v| v.as_bool()).unwrap_or(false)
            || new_data
                .get("supersede_reason")
                .and_then(|v| v.as_str())
                .map_or(false, |s| s.to_ascii_lowercase().contains("switch"))
            || new_data
                .get("text")
                .and_then(|v| v.as_str())
                .map_or(false, |s| s.to_ascii_lowercase().contains("switch b/l"));
        let is_mt707 = new_data.get("mt707").is_some()
            || new_data.get("amendment_no").and_then(|v| v.as_u64()).unwrap_or(0) > 0
            || new_data.get("amendment_number").and_then(|v| v.as_u64()).unwrap_or(0) > 0
            || norm_new_type == "LLC";
        let reason = new_data
            .get("supersede_reason")
            .and_then(|v| v.as_str())
            .filter(|s| !s.trim().is_empty())
            .map(|s| s.to_string())
            .unwrap_or_else(|| {
                if is_switch_bl {
                    "switch_bl".to_string()
                } else if is_mt707 {
                    "mt707_amendment".to_string()
                } else {
                    "superseded".to_string()
                }
            });

        if explicit_targets.is_empty() && !is_switch_bl && !is_mt707 && new_doc_no.is_empty() {
            return Ok(Vec::new());
        }

        let scope = if team_id.trim().is_empty() {
            "mode = 'shipping'".to_string()
        } else {
            format!("`to` = '{}' AND mode = 'shipping'", team_id.replace('\'', "''"))
        };
        let candidates = Box::pin(self.fetch_all_scoped_items(Some(scope))).await?;
        let mut superseded_ids = Vec::new();
        let new_created_at = new_data.get("created_at").and_then(|v| v.as_i64()).unwrap_or(i64::MAX);

        for cand in candidates {
            if cand.id == new_doc_id {
                continue;
            }
            let Ok(mut c_json) = serde_json::from_str::<Value>(&cand.json_data) else {
                continue;
            };
            if c_json.get("superseded_by").and_then(|v| v.as_str()) == Some(new_doc_id) {
                continue;
            }
            let cand_type_code = logis_schema::logic::doc_type_to_code(
                c_json
                    .get("doc_type")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.trim().is_empty())
                    .unwrap_or(&cand.r#type),
            );
            let cand_no_raw = c_json
                .get("doc_number")
                .or_else(|| c_json.get("no"))
                .or_else(|| c_json.get("lc_number"))
                .and_then(|v| v.as_str())
                .unwrap_or("");
            let cand_no_norm = logis_schema::hash::normalize_identifier(cand_no_raw);
            let same_ref = !ref_val.is_empty() && cand.r#ref == ref_val;
            let explicit_hit = explicit_targets.contains(&cand.id)
                || (!cand_no_raw.is_empty() && explicit_targets.contains(cand_no_raw))
                || (!cand_no_norm.is_empty() && explicit_targets.contains(&cand_no_norm));
            let same_doc_no_rev = !norm_new_type.is_empty()
                && !new_doc_no.is_empty()
                && cand_type_code == norm_new_type
                && cand_no_norm == new_doc_no
                && cand.created_at_ts <= new_created_at;
            let switch_bl_hit = is_switch_bl
                && same_ref
                && matches!(cand_type_code.as_str(), "BL" | "HBL" | "SWB")
                && cand.created_at_ts <= new_created_at;
            let mt707_lc_hit = is_mt707
                && same_ref
                && matches!(cand_type_code.as_str(), "LC" | "LLC")
                && (new_doc_no.is_empty() || cand_no_norm == new_doc_no || c_json.get("reference_lc").and_then(|v| v.as_str()).map(logis_schema::hash::normalize_identifier).as_deref() == Some(new_doc_no.as_str()))
                && cand.created_at_ts <= new_created_at;

            if !(explicit_hit || same_doc_no_rev || switch_bl_hit || mt707_lc_hit) {
                continue;
            }
            if let Some(obj) = c_json.as_object_mut() {
                obj.insert("superseded_by".to_string(), json!(new_doc_id));
                obj.insert("supersede_reason".to_string(), json!(reason));
            }
            let cand_id = cand.id.clone();
            let _ = Box::pin(self
                .upsert_item(
                    "items",
                    &cand_id,
                    &cand.r#type,
                    c_json,
                    None,
                    None,
                    Some(&cand.from),
                    Some(&cand.to),
                    Some(&cand.cc),
                    Some(&cand.bcc),
                    Some(&cand.r#ref),
                    None,
                ))
                .await;
            superseded_ids.push(cand_id);
        }

        Ok(superseded_ids)
    }

    pub async fn get_all_items(&self, table_name: &str, limit: usize, offset: usize, filter: Option<String>) -> Result<Vec<TradeDocument>> {
        let target = Self::resolve_table(table_name);
        let table = self.conn.open_table(target).execute().await?;
        let mut q = table.query();
        if let Some(f) = filter {
            if !f.trim().is_empty() { q = q.only_if(f); }
        }
        const SCAN_CEILING: usize = 20_000;
        let scan_cap = std::cmp::max(offset + limit, SCAN_CEILING);
        let results = q.limit(scan_cap).execute().await?.try_collect::<Vec<_>>().await?;
        let mut docs = Vec::new();
        for batch in results {
            docs.extend(Self::batch_to_docs(&batch));
        }
        docs.sort_by_key(|d| std::cmp::Reverse(d.created_at_ts));

        let start = offset.min(docs.len());
        let end = (start + limit).min(docs.len());
        Ok(docs[start..end].to_vec())
    }

    pub async fn get_item_by_id(&self, table_name: &str, id: &str) -> Result<Option<TradeDocument>> {
        let target = Self::resolve_table(table_name);
        let table = self.conn.open_table(target).execute().await?;
        let results = table.query().only_if(format!("id = '{}'", quoted(id))).limit(1).execute().await?.try_collect::<Vec<_>>().await?;
        if results.is_empty() || results[0].num_rows() == 0 { return Ok(None); }

        let docs = Self::batch_to_docs(&results[0]);
        Ok(docs.into_iter().next())
    }

    pub async fn search_items(&self, table_name: &str, query_text: &str, query_vec: Vec<f32>, vision_query_vec: Option<Vec<f32>>, limit: usize, offset: usize, filter: Option<String>, use_fts: bool) -> Result<Vec<(String, String, f32)>> {
         const FUSION_K: f32 = 20.0;
         let target = Self::resolve_table(if table_name.is_empty() { "items" } else { table_name });
         let table = self.conn.open_table(target).execute().await?;

         let mut combined: std::collections::HashMap<String, (String, f32)> = std::collections::HashMap::new();
         let fetch_limit = std::cmp::max(200, (limit + offset) * 4);
         let scope: Option<String> = filter.as_ref().and_then(|f| {
             let t = f.trim();
             if t.is_empty() { None } else { Some(t.to_string()) }
         });
         let include_superseded = logis_search::relation::wants_superseded_history(query_text);
         if !query_text.trim().is_empty() {
             let has_fts_index = target == "items"; // FTS 인덱스는 items 에만 존재

             // 🌟 [STABLE RANK] 전문 검색은 점수(_score) → id 순으로 잘라, 점수가 같은 문서가 실행마다 바뀌지 않게 합니다 (fetch_stable).
             let text_rows: Option<Vec<(String, String)>> = if use_fts && has_fts_index {
                 let fts_query_str = query_text
                     .split_whitespace()
                     .map(|w| format!("\"{}\"", w.replace("\"", "\\\"")))
                     .collect::<Vec<_>>()
                     .join(" ");
                 let run = |w: usize| {
                     let mut q = table.query().full_text_search(lancedb::index::scalar::FullTextSearchQuery::new(fts_query_str.clone()));
                     if let Some(ref f) = scope { q = q.only_if(f.clone()); }
                     let q = q.limit(w);
                     async move { Ok(q.execute().await?.try_collect::<Vec<_>>().await?) }
                 };
                 fetch_stable(fetch_limit, "_score", true, run).await.ok().map(|(batches, order)| Self::ordered_id_data(&batches, &order))
             } else {
                 let mut q = table.query();
                 let sql_clean = query_text.replace("'", "''");
                 let mut ilike_conditions = Vec::new();
                 for w in sql_clean.split_whitespace() {
                     ilike_conditions.push(format!("(masked_text ILIKE '%{}%' OR text ILIKE '%{}%' OR data ILIKE '%{}%')", w, w, w));
                 }
                 let text_filter = ilike_conditions.join(" AND ");
                 let final_filter = match (&scope, text_filter.is_empty()) {
                     (Some(f), false) => format!("({}) AND ({})", f, text_filter),
                     (Some(f), true)  => f.clone(),
                     (None, false)    => text_filter,
                     (None, true)     => String::new(),
                 };
                 if !final_filter.is_empty() { q = q.only_if(final_filter); }
                 match q.limit(fetch_limit).execute().await {
                     Ok(res) => res.try_collect::<Vec<_>>().await.ok().map(|batches| {
                         let order: Vec<(usize, usize)> = batches.iter().enumerate().flat_map(|(bi, b)| (0..b.num_rows()).map(move |r| (bi, r))).collect();
                         Self::ordered_id_data(&batches, &order)
                     }),
                     Err(_) => None,
                 }
             };
             for (rank, (id, tx)) in text_rows.unwrap_or_default().into_iter().enumerate() {
                 let score = 1.2 / (FUSION_K + (rank as f32) + 1.0);
                 if let Some((_, s)) = combined.get_mut(&id) { *s += score; }
                 else { combined.insert(id, (tx, score)); }
             }

             if has_fts_index {
                 if let Ok(mut sparse_rows) = self.rank_items_sparse(query_text, fetch_limit, None, None, None).await {
                     if let (Some(ref f), false) = (&scope, sparse_rows.is_empty()) {
                         let mut allowed_ids = std::collections::HashSet::new();
                         for chunk in sparse_rows.chunks(200) {
                             let id_list = chunk
                                 .iter()
                                 .map(|(id, _, _)| format!("'{}'", id.replace('\'', "''")))
                                 .collect::<Vec<_>>()
                                 .join(", ");
                             if let Ok(stream) = table
                                 .query()
                                 .only_if(format!("({}) AND id IN ({})", f, id_list))
                                 .execute()
                                 .await
                             {
                                 if let Ok(batches) = stream.try_collect::<Vec<_>>().await {
                                     for b in batches {
                                         if let Some(ids) = ArrowStrCol::from_col(b.column(0).as_ref()) {
                                             for i in 0..b.num_rows() {
                                                 allowed_ids.insert(ids.value(i).to_string());
                                             }
                                         }
                                     }
                                 }
                             }
                         }
                         sparse_rows.retain(|(id, _, _)| allowed_ids.contains(id));
                     }
                     for (rank, (id, tx, _raw_sparse)) in sparse_rows.into_iter().enumerate() {
                         let score = 1.4 / (FUSION_K + (rank as f32) + 1.0);
                         if let Some((_, s)) = combined.get_mut(&id) { *s += score; }
                         else { combined.insert(id, (tx, score)); }
                     }
                 }
             }
         }

         let is_empty_vec = query_vec.is_empty() || query_vec.iter().all(|&x| x == 0.0);

         if !is_empty_vec {
             let embed_scope = match &scope {
                 Some(f) => format!("({}) AND data LIKE '%\"embed\":1%'", f),
                 None => "data LIKE '%\"embed\":1%'".to_string(),
             };
             // 🌟 [STABLE RANK] RRF 단단계 퓨전 점수 (1.0 / (K + rank + 1)) — 거리 → id 순서로 매깁니다 (fetch_stable).
             let run = |w: usize| {
                 let q = table.query().only_if(embed_scope.clone()).limit(w).nearest_to(query_vec.clone());
                 async move { Ok(q?.column("vector").execute().await?.try_collect::<Vec<_>>().await?) }
             };
             match fetch_stable(fetch_limit, "_distance", false, run).await {
                 Ok((batches, order)) => {
                     for (rank, (id, tx)) in Self::ordered_id_data(&batches, &order).into_iter().enumerate() {
                         let vec_score = 1.0 / (FUSION_K + (rank as f32) + 1.0);
                         if let Some((_, s)) = combined.get_mut(&id) { *s += vec_score; }
                         else { combined.insert(id, (tx, vec_score)); }
                     }
                 }
                 Err(_) => println!("[STORE] ⚠️ Text vector track failed to execute (column='vector')."),
             }
         }
        if let Some(ref vvec) = vision_query_vec {
            let is_empty_vvec = vvec.iter().all(|&x| x == 0.0);
            let dim_ok = vvec.len() == logis_schema::embed_space::VISION_EMBED_DIM;
            if !dim_ok {
                println!(
                    "[STORE] ⚠️ Vision query vector dim {} != {}. Vision track skipped.",
                    vvec.len(),
                    logis_schema::embed_space::VISION_EMBED_DIM
                );
            }
            if !is_empty_vvec && dim_ok {
                let vision_scope = match &scope {
                    Some(f) => format!("({}) AND data LIKE '%\"has_vision\":1%'", f),
                    None => "data LIKE '%\"has_vision\":1%'".to_string(),
                };
                let run = |w: usize| {
                    let q = table.query().only_if(vision_scope.clone()).limit(w).nearest_to(vvec.clone());
                    async move { Ok(q?.column("vision_vec").execute().await?.try_collect::<Vec<_>>().await?) }
                };
                match fetch_stable(fetch_limit, "_distance", false, run).await {
                    Ok((vbatches, order)) => {
                        let rows = Self::ordered_id_data(&vbatches, &order);
                        let vrank = rows.len();
                        for (r, (id, tx)) in rows.into_iter().enumerate() {
                            let v_score = 1.1 / (FUSION_K + (r as f32) + 1.0);
                            if let Some((_, s)) = combined.get_mut(&id) { *s += v_score; }
                            else { combined.insert(id, (tx, v_score)); }
                        }
                        if vrank > 0 {
                            println!("[STORE] 👁️ Vision track hit {} row(s) on column 'vision_vec' (scope: {}).", vrank, vision_scope);
                        } else {
                            println!("[STORE] ⚪ Vision track matched 0 rows. 이미지 추출 문서가 없거나, 마커 도입 이전에 저장되어 재추출이 필요합니다.");
                        }
                    }
                    Err(_) => println!("[STORE] ⚠️ Vision vector track failed to execute (column='vision_vec')."),
                }
            }
        }
        let mut drafts_dropped = drop_unnamed_drafts(&mut combined, query_text);
        if !include_superseded {
            combined.retain(|_, (json_str, _)| {
                serde_json::from_str::<Value>(json_str)
                    .ok()
                    .and_then(|v| v.get("superseded_by").and_then(|s| s.as_str()).map(|s| !s.trim().is_empty()))
                    != Some(true)
            });
        }
        if combined.is_empty() {
             let mut q = table.query();
             if let Some(ref f) = scope { q = q.only_if(f.clone()); }
             if let Ok(res) = q.limit(fetch_limit).execute().await {
                 if let Ok(batches) = res.try_collect::<Vec<_>>().await {
                     for b in batches {
                         let ids = b.column(0).as_any().downcast_ref::<StringArray>().unwrap();
                         let txs = b.column(9).as_any().downcast_ref::<StringArray>().unwrap();
                         let createds = b.column(10).as_any().downcast_ref::<Int64Array>().unwrap();
                         for i in 0..b.num_rows() {
                             let recency = (createds.value(i) as f64 / 1.0e13) as f32;
                             combined.insert(ids.value(i).to_string(), (txs.value(i).to_string(), recency));
                         }
                     }
                 }
             }
         }

         drafts_dropped += drop_unnamed_drafts(&mut combined, query_text);
         if !include_superseded {
             combined.retain(|_, (json_str, _)| {
                 serde_json::from_str::<Value>(json_str)
                     .ok()
                     .and_then(|v| v.get("superseded_by").and_then(|s| s.as_str()).map(|s| !s.trim().is_empty()))
                     != Some(true)
             });
         }
         if drafts_dropped > 0 {
             println!(
                 "[STORE] 🧾 [RECALL DRAFT DROP] 릴레이가 만든 빈 초안 {}건을 리콜에서 뺍니다. 초안은 벡터도 digest 도 없는 껍데기라 n-gram FTS 의 우연 일치와 0 벡터의 L2 거리(1.0)로 실문서보다 앞에 섭니다. 질의가 초안의 번호를 직접 적은 경우만 남깁니다.",
                 drafts_dropped
             );
         }
         let mut final_list: Vec<_> = combined.into_iter().map(|(id, (txt, s))| (id, txt, s)).collect();
         // 🌟 [STABLE RANK] combined 는 HashMap 이라 점수가 같은 문서의 순서가 프로세스마다 달랐습니다 → 점수 동점은 id 순
         final_list.sort_by(|a, b| b.2.partial_cmp(&a.2).unwrap_or(std::cmp::Ordering::Equal).then_with(|| a.0.cmp(&b.0)));

         let start = offset.min(final_list.len());
         let end = (start + limit).min(final_list.len());
         let result_slice = final_list[start..end].to_vec();

         if !is_empty_vec {
             let json_log = serde_json::json!({
                 "target_table": target,
                 "query_text": query_text,
                 "scope_filter": scope,
                 "use_fts": use_fts,
                 "fetch_limit": fetch_limit,
                 "total_found": final_list.len(),
                 "returned": result_slice.len(),
                 "results": result_slice.iter().map(|(id, text, score)| {
                     let parsed_text: serde_json::Value = serde_json::from_str(text).map(logis_schema::json_order::sorted).unwrap_or_else(|_| serde_json::json!(text));
                     serde_json::json!({ "id": id, "text": parsed_text, "score": score })
                 }).collect::<Vec<_>>()
             });
             println!("\n=======================================");
             println!("[STORE] 🔎 2-Track Recall Search (FTS + Vector) — precision filtering delegated to Dexie:");
             println!("{}", serde_json::to_string_pretty(&logis_schema::json_order::Sorted(&json_log)).unwrap_or_default());
             println!("=======================================\n");
         }

         Ok(result_slice)
    }
    /// 🌟 [WHOLE QUERY FUSION] 질의 벡터에 가까운 순서 그대로 (id, data) 를 돌려줍니다.
    ///   search_items 는 트랙 점수를 더하므로 트랙별 순위가 남지 않습니다.
    pub async fn rank_items_vector(&self, query_text: &str, query_vec: &[f32], limit: usize, scope: &str) -> Result<Vec<(String, String)>> {
        if query_vec.is_empty() || query_vec.iter().all(|&x| x == 0.0) {
            return Ok(Vec::new());
        }
        let table = self.conn.open_table("items").execute().await?;
        let filter = format!("({}) AND data LIKE '%\"embed\":1%'", scope);
        let run = |w: usize| {
            let q = table.query().only_if(filter.clone()).limit(w).nearest_to(query_vec.to_vec());
            async move { Ok(q?.column("vector").execute().await?.try_collect::<Vec<_>>().await?) }
        };
        let (batches, order) = fetch_stable(limit, "_distance", false, run).await?;
        Ok(Self::named_rows(&batches, &order, query_text))
    }

    /// 🌟 [WHOLE QUERY FUSION] FTS 순서 그대로 (id, data) 를 돌려줍니다.
    pub async fn rank_items_fts(&self, query_text: &str, limit: usize, scope: &str) -> Result<Vec<(String, String)>> {
        if query_text.trim().is_empty() {
            return Ok(Vec::new());
        }
        let table = self.conn.open_table("items").execute().await?;
        let fts_query = query_text
            .split_whitespace()
            .map(|w| format!("\"{}\"", w.replace('"', "\\\"")))
            .collect::<Vec<_>>()
            .join(" ");
        let run = |w: usize| {
            let q = table
                .query()
                .full_text_search(lancedb::index::scalar::FullTextSearchQuery::new(fts_query.clone()))
                .only_if(scope.to_string())
                .limit(w);
            async move { Ok(q.execute().await?.try_collect::<Vec<_>>().await?) }
        };
        let (batches, order) = fetch_stable(limit, "_score", true, run).await?;
        Ok(Self::named_rows(&batches, &order, query_text))
    }

    /// `order` (배치, 행) 순서의 (id, data) (첫 열 · 10 번째 열)
    fn ordered_id_data(batches: &[RecordBatch], order: &[(usize, usize)]) -> Vec<(String, String)> {
        order
            .iter()
            .filter_map(|&(bi, r)| {
                let b = &batches[bi];
                let ids = b.column(0).as_any().downcast_ref::<StringArray>()?;
                let txs = b.column(9).as_any().downcast_ref::<StringArray>()?;
                Some((ids.value(r).to_string(), txs.value(r).to_string()))
            })
            .collect()
    }

    fn named_rows(batches: &[RecordBatch], order: &[(usize, usize)], query_text: &str) -> Vec<(String, String)> {
        Self::ordered_id_data(batches, order)
            .into_iter()
            .filter(|(_, tx)| match serde_json::from_str::<Value>(tx).map(logis_schema::json_order::sorted) {
                Ok(doc) => !is_relay_draft(&doc) || draft_named_by_query(&doc, query_text),
                Err(_) => true,
            })
            .collect()
    }

    /// 🌟 [CONDITION GROUNDING] 범위 안에서 data 에 이 글자가 든 행의 저장 JSON 을 돌려줍니다.
    pub async fn rows_mentioning(&self, scope: &str, value: &str, limit: usize) -> Result<Vec<String>> {
        let table = self.conn.open_table("items").execute().await?;
        let pattern = value.replace('\'', "''");
        let batches = table
            .query()
            .only_if(format!("({}) AND data LIKE '%{}%'", scope, pattern))
            .limit(limit)
            .execute()
            .await?
            .try_collect::<Vec<_>>()
            .await?;
        let mut out = Vec::new();
        for b in batches.iter() {
            let txs = b.column(9).as_any().downcast_ref::<StringArray>().unwrap();
            for i in 0..b.num_rows() {
                out.push(txs.value(i).to_string());
            }
        }
        Ok(out)
    }

    /// 🌟 [REROUTE DATA GUARD] 이 조건에 맞는 행이 하나라도 있는가.
    pub async fn has_rows(&self, filter: &str) -> bool {
        let Ok(table) = self.conn.open_table("items").execute().await else { return false };
        match table.query().only_if(filter.to_string()).limit(1).execute().await {
            Ok(stream) => stream.try_collect::<Vec<_>>().await.map_or(false, |b| b.iter().any(|x| x.num_rows() > 0)),
            Err(_) => false,
        }
    }

    pub async fn find_item_by_property(&self, table_name: &str, property: &str, value: &Value) -> Result<Option<(String, Value)>> {
        self.find_item_within(table_name, "", property, value).await
    }

    /// 한 팀이 한 사이트에서 모은 기록에서만 찾습니다. `/admin/event/view?id=ev303` 같은 주소의 뒷부분은 같은 쇼핑몰 프로그램을
    /// 쓰는 가게마다 똑같아서, 사이트를 가리지 않으면 두 가게의 기록이 하나로 합쳐집니다.
    pub async fn find_item_of_site(&self, table_name: &str, team: &str, site: &str, property: &str, value: &Value) -> Result<Option<(String, Value)>> {
        let within = format!("`to` = '{}' AND cc = '{}' AND ", team.replace('\'', "''"), site.replace('\'', "''"));
        self.find_item_within(table_name, &within, property, value).await
    }

    async fn find_item_within(&self, table_name: &str, within: &str, property: &str, value: &Value) -> Result<Option<(String, Value)>> {
        let target = Self::resolve_table(table_name);
        let table = self.conn.open_table(target).execute().await?;

        let target_str = match value {
            Value::String(s) => s.clone(),
            Value::Number(n) => n.to_string(),
            Value::Bool(b) => if *b { "1".to_string() } else { "0".to_string() },
            _ => logis_schema::json_order::to_string_sorted(&value).trim_matches('"').to_string(),
        };
        if target_str.is_empty() { return Ok(None); }
        use crate::utils::canonical::{kind_of, CanonKind};
        let escaped_prop = property.replace('\'', "''");
        let escaped_val = target_str.replace('\'', "''");
        let needle = match kind_of(property) {
            CanonKind::Identifier => format!("\"{}\":\"{}\"", escaped_prop, escaped_val),
            CanonKind::Numeric | CanonKind::Boolean => format!("\"{}\":{}", escaped_prop, escaped_val),
            _ => escaped_val.clone(),
        };

        let prefilter = format!("{}data LIKE '%{}%'", within, needle);

        let batches = match table.query().only_if(prefilter.clone()).limit(500).execute().await {
            Ok(res) => res.try_collect::<Vec<_>>().await.unwrap_or_default(),
            Err(_) => {
                println!("[STORE] ⚠️ key-scoped prefilter failed ({}). Falling back to value-only ILIKE.", prefilter);
                let loose = format!("{}data ILIKE '%{}%'", within, escaped_val);
                match table.query().only_if(loose).limit(500).execute().await {
                    Ok(res) => res.try_collect::<Vec<_>>().await.unwrap_or_default(),
                    Err(_) if within.is_empty() => table.query().limit(2000).execute().await?.try_collect::<Vec<_>>().await?,
                    Err(e) => return Err(e.into()),
                }
            }
        };

        for batch in batches {
            let ids = batch.column(0).as_any().downcast_ref::<StringArray>().unwrap();
            let datas = batch.column(9).as_any().downcast_ref::<StringArray>().unwrap();
            for i in 0..batch.num_rows() {
                if let Ok(data) = serde_json::from_str::<Value>(datas.value(i)).map(logis_schema::json_order::sorted) {
                    if let Some(f_val) = data.get(property) {
                        let f_val_str = match f_val {
                            Value::String(s) => s.clone(),
                            Value::Number(n) => n.to_string(),
                            Value::Bool(b) => if *b { "1".to_string() } else { "0".to_string() },
                            _ => logis_schema::json_order::to_string_sorted(&f_val).trim_matches('"').to_string(),
                        };
                        if f_val_str == target_str {
                            return Ok(Some((ids.value(i).to_string(), data)));
                        }
                    }
                }
            }
        }
        Ok(None)
    }

    pub async fn reset_database(&self) -> Result<()> {
        let tables = vec!["tasks", "talks", "items", "sales", "tracking", "event", "users", "pages", "item_chunks"];
        for name in tables {
            let _ = self.conn.drop_table(name, &[]).await;
            let _ = std::fs::remove_dir_all(format!("{}/{}.lance", self.base_path, name));
        }
        if let Ok(mut g) = self.sparse_index.write() {
            *g = logis_search::sparse::SparseIndex::new();
        }
        let _ = std::fs::remove_dir_all(self.sparse_dir());
        println!("[Store] LanceDB all tables dropped for factory reset.");
        self.init_task_table().await?;
        self.init_all_tables().await?;

        Ok(())
    }

    pub async fn init_chunks_table(&self) -> Result<()> {
        let uri = self.base_path.clone();
        let existing = self.conn.table_names().execute().await?;

        if existing.contains(&"item_chunks".to_string()) {
            match self.conn.open_table("item_chunks").execute().await {
                Ok(table) => {
                    let current_schema = table.schema().await.unwrap_or_else(|_| {
                        Arc::new(Schema::new(Vec::<Field>::new()))
                    });
                    let has_chunk_id = current_schema.field_with_name("chunk_id").is_ok();
                    let has_vector = current_schema.field_with_name("vector").is_ok();
                    let has_property = current_schema.field_with_name("property").is_ok();
                    let has_recipe_v3 = current_schema.field_with_name("embed_recipe_v3").is_ok();
                    let vector_dim_ok = matches!(
                        current_schema.field_with_name("vector").map(|f| f.data_type()),
                        Ok(DataType::FixedSizeList(_, n)) if *n == logis_schema::embed_space::EMBED_DIM as i32
                    );
                    if !has_chunk_id || !has_vector || !has_property || !has_recipe_v3 || !vector_dim_ok {
                        println!("[Store] item_chunks schema mismatch (vec_ok: {}). Dropping for recreation.", vector_dim_ok);
                        let _ = self.conn.drop_table("item_chunks", &[]).await;
                        let _ = std::fs::remove_dir_all(format!("{}/item_chunks.lance", uri));
                    } else {
                        return Ok(());
                    }
                },
                Err(_) => {
                    println!("[Store] Corrupted item_chunks table detected. Force dropping.");
                    let _ = self.conn.drop_table("item_chunks", &[]).await;
                    let _ = std::fs::remove_dir_all(format!("{}/item_chunks.lance", uri));
                }
            }
        }

        let existing_after = self.conn.table_names().execute().await?;
        if !existing_after.contains(&"item_chunks".to_string()) {
            let chunk_schema = Arc::new(Schema::new(vec![
                // 청크 식별
                Field::new("chunk_id", DataType::Utf8, false),
                Field::new("item_id", DataType::Utf8, false),
                Field::new("item_type", DataType::Utf8, false),

                // 청크 내용
                Field::new("chunk_text", DataType::Utf8, false),
                Field::new("property", DataType::Utf8, false),
                Field::new("property_format", DataType::Utf8, false),
                Field::new("value_part", DataType::Utf8, true),

                // 임베딩 (embeddinggemma-2 = 768차원)
                Field::new("vector", DataType::FixedSizeList(
                    Arc::new(Field::new("item", DataType::Float32, true)), logis_schema::embed_space::EMBED_DIM as i32
                ), true),

                // 메타데이터
                Field::new("cc", DataType::Utf8, true),
                Field::new("bcc", DataType::Utf8, true),
                Field::new("ref", DataType::Utf8, true),
                Field::new("mode", DataType::Utf8, true),

                // 타임스탬프
                Field::new("created_at", DataType::Int64, false),
                Field::new("updated_at", DataType::Int64, false),

                // 🌟 [EMBEDDING RECIPE VERSION] 저장 벡터 합성식 버전 각인 (v3)
                Field::new("embed_recipe_v3", DataType::Utf8, true),
            ]));

            if let Err(_) = self.conn.create_empty_table("item_chunks", chunk_schema.clone()).execute().await {
                let _ = std::fs::remove_dir_all(format!("{}/item_chunks.lance", uri));
                let _ = self.conn.create_empty_table("item_chunks", chunk_schema).execute().await;
            }
            println!("[Store] item_chunks table created successfully.");
        }

        Ok(())
    }
    pub async fn upsert_chunk(
        &self,
        chunk_id: &str,
        item_id: &str,
        item_type: &str,
        chunk_text: &str,
        property: &str,
        property_format: &str,
        value_part: &str,
        vector: Option<Vec<f32>>,
        cc: Option<&str>,
        bcc: Option<&str>,
        ref_val: Option<&str>,
        mode: Option<&str>,
    ) -> Result<()> {
        let table = self.conn.open_table("item_chunks").execute().await?;
        let _ = table.delete(&format!("chunk_id = '{}'", quoted(chunk_id))).await;
        let safe_vector = match vector {
            Some(v) if v.len() == logis_schema::embed_space::EMBED_DIM => {
                let norm: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
                if norm > 0.0 {
                    v.iter().map(|x| x / norm).collect::<Vec<f32>>()
                } else {
                    v
                }
            },
            _ => vec![0.0; logis_schema::embed_space::EMBED_DIM],
        };
        let now = chrono::Utc::now().timestamp_millis();

        let values_builder = Float32Array::from(safe_vector);
        let list_field = Field::new("item", DataType::Float32, true);
        let list_array = FixedSizeListArray::try_new(
            Arc::new(list_field), logis_schema::embed_space::EMBED_DIM as i32, Arc::new(values_builder), None
        )?;

        let schema = table.schema().await?;
        let batch = RecordBatch::try_new(schema.clone(), vec![
            Arc::new(StringArray::from(vec![chunk_id.to_string()])),
            Arc::new(StringArray::from(vec![item_id.to_string()])),
            Arc::new(StringArray::from(vec![item_type.to_string()])),
            Arc::new(StringArray::from(vec![chunk_text.to_string()])),
            Arc::new(StringArray::from(vec![property.to_string()])),
            Arc::new(StringArray::from(vec![property_format.to_string()])),
            Arc::new(StringArray::from(vec![value_part.to_string()])),
            Arc::new(list_array),
            Arc::new(StringArray::from(vec![cc.unwrap_or("").to_string()])),
            Arc::new(StringArray::from(vec![bcc.unwrap_or("").to_string()])),
            Arc::new(StringArray::from(vec![ref_val.unwrap_or("").to_string()])),
            Arc::new(StringArray::from(vec![mode.unwrap_or("commerce").to_string()])),
            Arc::new(Int64Array::from(vec![now])),
            Arc::new(Int64Array::from(vec![now])),
            Arc::new(StringArray::from(vec![format!(
                "v3:format-aware(chunk+anchor+leafvalue)/{}",
                crate::models::embedding::forward_mode().space_tag()
            )])),
        ])?;

        table.add(vec![batch]).execute().await?;
        Ok(())
    }

    /// 다수의 청크 행을 단일 Arrow `RecordBatch` 와 단일 `table.add` 커밋으로 벌크 업서트합니다.
    /// 행마다 `open_table` / `delete` / `add` 를 반복하며 발생하던 LanceDB 프래그먼트 폭증을 제거합니다.
    pub async fn upsert_chunks_bulk(&self, rows: &[ChunkUpsertRow]) -> Result<()> {
        if rows.is_empty() {
            return Ok(());
        }
        let table = self.conn.open_table("item_chunks").execute().await?;
        let escaped_ids: Vec<String> = rows
            .iter()
            .map(|r| format!("'{}'", r.chunk_id.replace('\'', "''")))
            .collect();
        let _ = table
            .delete(&format!("chunk_id IN ({})", escaped_ids.join(", ")))
            .await;

        let n = rows.len();
        let now = chrono::Utc::now().timestamp_millis();
        let emb_ver = format!(
            "v3:format-aware(chunk+anchor+leafvalue)/{}",
            crate::models::embedding::forward_mode().space_tag()
        );

        let mut chunk_ids = Vec::with_capacity(n);
        let mut item_ids = Vec::with_capacity(n);
        let mut item_types = Vec::with_capacity(n);
        let mut chunk_texts = Vec::with_capacity(n);
        let mut properties = Vec::with_capacity(n);
        let mut property_formats = Vec::with_capacity(n);
        let mut value_parts = Vec::with_capacity(n);
        let mut flat_vecs = Vec::with_capacity(n * logis_schema::embed_space::EMBED_DIM);
        let mut ccs = Vec::with_capacity(n);
        let mut bccs = Vec::with_capacity(n);
        let mut refs = Vec::with_capacity(n);
        let mut modes = Vec::with_capacity(n);
        let mut ts = Vec::with_capacity(n);
        let mut vers = Vec::with_capacity(n);

        for row in rows {
            chunk_ids.push(row.chunk_id.as_str());
            item_ids.push(row.item_id.as_str());
            item_types.push(row.item_type.as_str());
            chunk_texts.push(row.chunk_text.as_str());
            properties.push(row.property.as_str());
            property_formats.push(row.property_format.as_str());
            value_parts.push(row.value_part.as_str());
            match &row.vector {
                Some(v) if v.len() == logis_schema::embed_space::EMBED_DIM => {
                    let norm: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
                    if norm > 0.0 {
                        flat_vecs.extend(v.iter().map(|x| x / norm));
                    } else {
                        flat_vecs.extend_from_slice(v);
                    }
                }
                _ => flat_vecs.extend(std::iter::repeat_n(0.0f32, logis_schema::embed_space::EMBED_DIM)),
            }
            ccs.push(row.cc.as_deref().unwrap_or(""));
            bccs.push(row.bcc.as_deref().unwrap_or(""));
            refs.push(row.ref_val.as_deref().unwrap_or(""));
            modes.push(row.mode.as_deref().unwrap_or("commerce"));
            ts.push(now);
            vers.push(emb_ver.as_str());
        }

        let values_builder = Float32Array::from(flat_vecs);
        let list_field = Field::new("item", DataType::Float32, true);
        let list_array = FixedSizeListArray::try_new(
            Arc::new(list_field),
            logis_schema::embed_space::EMBED_DIM as i32,
            Arc::new(values_builder),
            None,
        )?;
        let schema = table.schema().await?;
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(StringArray::from(chunk_ids)),
                Arc::new(StringArray::from(item_ids)),
                Arc::new(StringArray::from(item_types)),
                Arc::new(StringArray::from(chunk_texts)),
                Arc::new(StringArray::from(properties)),
                Arc::new(StringArray::from(property_formats)),
                Arc::new(StringArray::from(value_parts)),
                Arc::new(list_array),
                Arc::new(StringArray::from(ccs)),
                Arc::new(StringArray::from(bccs)),
                Arc::new(StringArray::from(refs)),
                Arc::new(StringArray::from(modes)),
                Arc::new(Int64Array::from(ts.clone())),
                Arc::new(Int64Array::from(ts)),
                Arc::new(StringArray::from(vers)),
            ],
        )?;
        table.add(vec![batch]).execute().await?;
        Ok(())
    }

    pub async fn search_chunks(
        &self,
        query_vec: &[f32],
        limit: usize,
        filter: Option<&str>,
    ) -> Result<Vec<(String, String, String, String, f32, f32)>> {
        let table = self.conn.open_table("item_chunks").execute().await?;

        // 벡터가 전부 0 이면 검색 불가
        if query_vec.iter().all(|&v| v == 0.0) {
            return Ok(Vec::new());
        }

        let property_pinned = filter
            .map(|f| f.contains("property = '"))
            .unwrap_or(false);

        let normalized_query: Vec<f32> = {
            let norm: f32 = query_vec.iter().map(|x| x * x).sum::<f32>().sqrt();
            if norm > 0.0 {
                query_vec.iter().map(|x| x / norm).collect()
            } else {
                query_vec.to_vec()
            }
        };
        let overfetch = if property_pinned { limit * 12 } else { limit * 6 };
        // 🌟 [STABLE RANK] 같은 글의 청크(여러 주문의 같은 보낸 사람 이름 등)는 거리가 정확히 같아, 받은 순서가 실행마다 달랐습니다.
        //    거리 → 청크 id 순으로 자르고(fetch_stable), 아래 속성별 상한도 그 순서로 채웁니다.
        let run = |w: usize| {
            let mut q = table.query();
            if let Some(f) = filter {
                if !f.trim().is_empty() {
                    q = q.only_if(f.to_string());
                }
            }
            let q = q.limit(w).nearest_to(normalized_query.clone());
            async move { Ok(q?.column("vector").execute().await?.try_collect::<Vec<_>>().await?) }
        };
        let (batches, order) = fetch_stable(overfetch, "_distance", false, run).await?;
        // 아래 루프는 배치를 차례로 읽으므로, 정한 순서대로 한 행짜리 조각(복사 없음)을 늘어놓습니다
        let results: Vec<RecordBatch> = order.iter().map(|&(bi, r)| batches[bi].slice(r, 1)).collect();

        let mut chunks: Vec<(String, String, String, String, f32)> = Vec::new();

        for batch in results {
            let num_rows = batch.num_rows();
            if num_rows == 0 { continue; }
            let chunk_ids = batch.column(0).as_any().downcast_ref::<StringArray>().unwrap();
            let item_ids = batch.column(1).as_any().downcast_ref::<StringArray>().unwrap();
            let chunk_texts = batch.column(3).as_any().downcast_ref::<StringArray>().unwrap();
            let properties = batch.column(4).as_any().downcast_ref::<StringArray>().unwrap();

            // LanceDB nearest_to 는 _distance 컬럼을 마지막에 추가합니다
            let dist_idx = batch.num_columns() - 1;
            let distances = batch.column(dist_idx).as_any().downcast_ref::<Float32Array>();

            for i in 0..num_rows {
                // 단위 벡터의 제곱 L2 거리 d = 2 − 2cos. 코사인은 다른 트랙과 같은 눈금(COS CALIBRATION)으로 옮깁니다.
                let score = distances
                    .map(|d| crate::models::embedding::calibrate_cos(1.0f32 - d.value(i) / 2.0f32).clamp(0.0f32, 1.0f32))
                    .unwrap_or(0.0);

                chunks.push((
                    chunk_ids.value(i).to_string(),
                    item_ids.value(i).to_string(),
                    chunk_texts.value(i).to_string(),
                    properties.value(i).to_string(),
                    score,
                ));
            }
        }
        chunks.sort_by(|a, b| b.4.partial_cmp(&a.4).unwrap_or(std::cmp::Ordering::Equal).then_with(|| a.0.cmp(&b.0)));
        if property_pinned {
            println!(
                "  🎯 [PROPERTY PINNED] property 고정 검색 감지. 다양성 캡을 적용하지 않습니다. (후보 {}행 전량 보존)",
                chunks.len()
            );
        } else {
            let per_property_cap = std::cmp::max(2usize, limit / 2);
            let group_key = |chunk_id: &str, property: &str| -> String {
                if chunk_id.ends_with("_tn") || chunk_id.ends_with("_tr") {
                    format!("{}#alias", property)
                } else {
                    property.to_string()
                }
            };
            let mut prop_count: std::collections::HashMap<String, usize> = std::collections::HashMap::new();
            let mut kept: Vec<(String, String, String, String, f32)> = Vec::with_capacity(chunks.len());
            let mut suppressed: std::collections::HashMap<String, usize> = std::collections::HashMap::new();
            for c in chunks.into_iter() {
                let k = group_key(&c.0, &c.3);
                let n = prop_count.entry(k.clone()).or_insert(0);
                if *n >= per_property_cap {
                    *suppressed.entry(k).or_insert(0) += 1;
                    continue;
                }
                *n += 1;
                kept.push(c);
            }
            if !suppressed.is_empty() {
                let mut brief: Vec<String> = suppressed
                    .iter()
                    .map(|(p, n)| format!("{}({}행)", p, n))
                    .collect();
                brief.sort();
                println!(
                    "  🎛️ [PROPERTY DIVERSIFICATION] property 당 상한 {}행 적용 (별칭은 별도 그룹). 초과 억제: {:?}",
                    per_property_cap, brief
                );
            }
            chunks = kept;
        }

        // 🌟 [ALIAS HIT LOG] 어떤 별칭 청크가 실제로 창에 들어왔는지 남깁니다.
        //    지금까지 정방향 로그에 별칭이 한 줄도 찍히지 않아
        //    "저장이 안 된 것인지 검색이 안 된 것인지" 구분이 불가능했습니다.
        {
            let mut alias_hits: Vec<String> = Vec::new();
            for (cid, _iid, ctext, prop, s) in chunks.iter() {
                if cid.ends_with("_tn") || cid.ends_with("_tr") {
                    if alias_hits.len() < 8 {
                        alias_hits.push(format!("{}[{}] '{}' ({:.4})", prop, if cid.ends_with("_tn") { "native" } else { "roman" }, ctext, s));
                    }
                }
            }
            if !alias_hits.is_empty() {
                println!("  🔤 [ALIAS CHUNK HIT] 음차 별칭 청크가 후보 창에 진입했습니다: {:?}", alias_hits);
            }
        }

        let mut item_scores: std::collections::HashMap<String, f32> = std::collections::HashMap::new();
        let mut item_best_chunk: std::collections::HashMap<String, (String, String, String, f32)> = std::collections::HashMap::new();
        for (chunk_id, item_id, chunk_text, property, score) in &chunks {
            let entry = item_scores.entry(item_id.clone()).or_insert(0.0);
            *entry += score;

            let best = item_best_chunk.entry(item_id.clone()).or_insert_with(|| {
                (chunk_id.clone(), chunk_text.clone(), property.clone(), *score)
            });
            if *score > best.3 {
                *best = (chunk_id.clone(), chunk_text.clone(), property.clone(), *score);
            }
        }

        let mut final_results: Vec<(String, String, String, String, f32, f32)> = Vec::new();
        let mut sorted_items: Vec<(String, f32, f32)> = item_scores
            .into_iter()
            .map(|(id, total)| {
                let best = item_best_chunk.get(&id).map(|b| b.3).unwrap_or(0.0);
                (id, total, best)
            })
            .collect();
        // 🌟 [STABLE RANK] item_scores 는 HashMap 이라 into_iter 순서가 프로세스마다 다릅니다. 여러 주문이 같은 청크 글
        //    ("Its sender name is Taylor Marsh")을 하나씩 가지면 최고 · 합계 점수가 똑같아, 동점의 순서와 아래 take(limit) 에
        //    남는 주문이 실행마다 바뀌었습니다 (같은 입력의 N:N 검색 96 질의 중 결과 id 가 전부 같은 것 57). 동점은 문서 id 순.
        sorted_items.sort_by(|a, b| {
            b.2.partial_cmp(&a.2)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal))
                .then_with(|| a.0.cmp(&b.0))
        });

        for (item_id, total_score, _best) in sorted_items.into_iter().take(limit) {
            if let Some((chunk_id, chunk_text, property, best_score)) = item_best_chunk.remove(&item_id) {
                final_results.push((chunk_id, item_id, chunk_text, property, total_score, best_score));
            }
        }

        Ok(final_results)
    }

    pub async fn delete_chunks_by_item(&self, item_id: &str) -> Result<()> {
        let table = self.conn.open_table("item_chunks").execute().await?;
        table.delete(&format!("item_id = '{}'", quoted(item_id))).await?;
        Ok(())
    }

    pub async fn count_chunks_by_item(&self, item_id: &str) -> Result<usize> {
        let table = self.conn.open_table("item_chunks").execute().await?;
        Ok(table.count_rows(Some(format!("item_id = '{}'", quoted(item_id)))).await?)
    }
}

/// A value inside the quotes of a filter. "o'brien-1" ended the filter at its own quote, so the row could be written but never found again.
fn quoted(value: &str) -> String {
    value.replace('\'', "''")
}

pub fn json_property_needle(property: &str, value: &Value) -> String {
    use crate::utils::canonical::{kind_of, CanonKind};
    let raw = match value {
        Value::String(s) => s.clone(),
        Value::Number(n) => n.to_string(),
        Value::Bool(b) => if *b { "1".to_string() } else { "0".to_string() },
        _ => logis_schema::json_order::to_string_sorted(&value).trim_matches('"').to_string(),
    };
    let ep = property.replace('\'', "''");
    let ev = raw.replace('\'', "''");
    match kind_of(property) {
        CanonKind::Identifier => format!("\"{}\":\"{}\"", ep, ev),
        CanonKind::Numeric | CanonKind::Boolean => format!("\"{}\":{}", ep, ev),
        _ => ev,
    }
}

#[derive(Serialize, Deserialize, Debug, Clone, Default)]
pub struct TradeDocument {
    // ── 봉투(Envelope) ──
    pub id: String,
    #[serde(rename = "type")]
    pub r#type: String,
    pub flag: String,
    pub from: String,
    pub to: String,
    pub cc: String,
    pub bcc: String,
    #[serde(rename = "ref")]
    pub r#ref: String,
    pub mode: String,
    /// 확장 영역. 모든 도메인 값이 여기에 들어 있습니다. (JSON 문자열)
    pub json_data: String,
    #[serde(rename = "created_at")]
    pub created_at_ts: i64,
    #[serde(rename = "updated_at")]
    pub updated_at_ts: i64,
    // ── 검색 부품 (LanceDB 전용) ──
    pub text: String,
    pub masked_text: String,
    pub vector: Vec<f32>,
    #[serde(default)]
    pub vision_vec: Vec<f32>,
}

#[cfg(test)]
mod stable_rank_tests {
    //! 🌟 [STABLE RANK] LanceDB 가 동점 행을 어떤 순서로 돌려주든(병렬 모으기) 같은 행을 같은 순서로 고르는지
    use super::*;

    /// 40 행: 거리 0.1 하나 · 0.5 동점 38 · 0.9 하나. 동점 묶음 안의 순서를 `seed` 로 섞어, `w` 행까지만 돌려주는 가짜 검색
    fn shuffled_db(seed: u64) -> Vec<(String, f32)> {
        let mut tie: Vec<(String, f32)> = (0..38).map(|i| (format!("t{i:02}"), 0.5)).collect();
        let mut x = seed;
        for i in (1..tie.len()).rev() {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            tie.swap(i, (x >> 33) as usize % (i + 1));
        }
        let mut rows = vec![("first".to_string(), 0.1)];
        rows.extend(tie);
        rows.push(("last".to_string(), 0.9));
        rows
    }

    fn batch(rows: &[(String, f32)]) -> RecordBatch {
        let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Utf8, false), Field::new("_distance", DataType::Float32, false)]));
        RecordBatch::try_new(
            schema,
            vec![
                Arc::new(StringArray::from(rows.iter().map(|r| r.0.clone()).collect::<Vec<_>>())),
                Arc::new(Float32Array::from(rows.iter().map(|r| r.1).collect::<Vec<_>>())),
            ],
        )
        .unwrap()
    }

    async fn pick(seed: u64, limit: usize) -> Vec<String> {
        let db = shuffled_db(seed);
        let run = |w: usize| {
            let rows = db[..w.min(db.len())].to_vec();
            async move { Ok(vec![batch(&rows)]) }
        };
        let (batches, order) = fetch_stable(limit, "_distance", false, run).await.unwrap();
        order
            .iter()
            .map(|&(bi, r)| batches[bi].column(0).as_any().downcast_ref::<StringArray>().unwrap().value(r).to_string())
            .collect()
    }

    #[tokio::test]
    async fn ties_are_cut_the_same_way_whatever_order_lancedb_returns() {
        let a = pick(1, 4).await;
        let b = pick(99, 4).await;
        assert_eq!(a, vec!["first", "t00", "t01", "t02"], "거리 → id 순 (창을 넓혀 동점 묶음 전체에서 고름)");
        assert_eq!(a, b);
        // 정렬 열이 없으면 받은 순서 그대로
        let run = |w: usize| async move {
            let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Utf8, false)]));
            let ids: Vec<String> = (0..w.min(5)).map(|i| format!("z{}", 4 - i)).collect();
            Ok(vec![RecordBatch::try_new(schema, vec![Arc::new(StringArray::from(ids))]).unwrap()])
        };
        let (batches, order) = fetch_stable(3, "_distance", false, run).await.unwrap();
        let got: Vec<&str> = order.iter().map(|&(bi, r)| batches[bi].column(0).as_any().downcast_ref::<StringArray>().unwrap().value(r)).collect();
        assert_eq!(got, vec!["z4", "z3", "z2"]);
    }
}

#[cfg(test)]
mod embed_space_tests {
    //! 🌟 [EMBED SPACE MIGRATION] 임시 LanceDB 에서 공간 전환을 검증합니다(사용자 DB 는 건드리지 않습니다).
    use super::*;

    fn temp_db(tag: &str) -> std::path::PathBuf {
        let p = std::env::temp_dir().join(format!(
            "logis-embed-space-{}-{}-{}",
            tag,
            std::process::id(),
            chrono::Utc::now().timestamp_nanos_opt().unwrap_or(0)
        ));
        std::fs::create_dir_all(&p).unwrap();
        p
    }

    fn unit(i: usize) -> Vec<f32> {
        let mut v = vec![0.0f32; logis_schema::embed_space::EMBED_DIM];
        v[i % logis_schema::embed_space::EMBED_DIM] = 1.0;
        v
    }

    async fn embed_flag(store: &VectorStore, id: &str) -> Option<i64> {
        let doc = store.get_item_by_id("items", id).await.unwrap()?;
        let v: Value = serde_json::from_str(&doc.json_data).map(logis_schema::json_order::sorted).unwrap();
        v.get("embed").and_then(|e| e.as_i64().or_else(|| e.as_bool().map(|b| b as i64)))
    }

    /// 🌟 [STABLE RANK] 같은 글의 청크를 하나씩 가진 문서들(점수 · 합계 동점)은 몇 번을 불러도 같은 문서가 id 순으로 나옵니다
    /// (문서별 묶기의 HashMap 순서가 남으면 부를 때마다 순서가 바뀝니다).
    #[tokio::test]
    async fn chunk_search_cuts_tied_items_by_id() {
        let dir = temp_db("ties");
        let store = VectorStore::new(dir.to_str().unwrap()).await.unwrap();
        store.init_all_tables().await.unwrap();
        store.init_chunks_table().await.unwrap();
        for i in [7, 3, 9, 1, 5, 8] {
            let item = format!("item{i}");
            store
                .upsert_chunk(&format!("{item}_c0"), &item, "order", "Its sender name is Taylor Marsh", "sender_name", "Text", "Taylor Marsh", Some(unit(4)), None, None, None, Some("commerce"))
                .await
                .unwrap();
        }
        let mut seen = Vec::new();
        for _ in 0..6 {
            let got: Vec<String> = store.search_chunks(&unit(4), 6, None).await.unwrap().into_iter().map(|r| r.1).collect();
            seen.push(got);
        }
        assert!(seen.windows(2).all(|w| w[0] == w[1]), "{seen:?}");
        assert_eq!(seen[0], vec!["item1", "item3", "item5"], "속성별 상한 3 · 동점은 id 순");
        drop(store);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn space_change_requeues_embedded_rows_and_clears_chunks() {
        let dir = temp_db("change");
        let store = VectorStore::new(dir.to_str().unwrap()).await.unwrap();
        store.init_all_tables().await.unwrap();
        let marker = dir.join("embed_space.json");
        let current = crate::models::embedding::forward_mode().space_tag();
        assert!(marker.exists(), "빈 DB 는 바로 현재 공간을 적습니다");

        // 실벡터를 쓰는 행은 upsert 가 embed=1 로 기록합니다(a1 · a2). a3 는 벡터 없이 들어온 대기 문서입니다.
        for (id, vector) in [("a1", Some(unit(1))), ("a2", Some(unit(2))), ("a3", None)] {
            let data = json!({ "id": id, "type": "goods", "title": format!("title {}", id), "mode": "commerce" });
            store
                .upsert_item("items", id, "goods", data, vector, None, None, None, None, None, None, None)
                .await
                .unwrap();
        }
        assert_eq!(embed_flag(&store, "a1").await, Some(1));
        assert_eq!(embed_flag(&store, "a3").await, Some(0));
        store
            .upsert_chunk("a1_0", "a1", "goods", "Its title is title a1", "title", "Text", "title a1", Some(unit(3)), None, None, None, None)
            .await
            .unwrap();
        assert_eq!(store.count_chunks_by_item("a1").await.unwrap(), 1);
        assert_eq!(store.migrate_embedding_space().await.unwrap(), None, "같은 공간이면 아무것도 하지 않습니다");

        // 예전 순전파로 만든 DB 라고 표지를 바꿔 둡니다.
        std::fs::write(&marker, json!({ "space": "legacy" }).to_string()).unwrap();
        let moved = store.migrate_embedding_space().await.unwrap();
        assert_eq!(moved, Some(("legacy".to_string(), current.to_string(), 2)));
        assert_eq!(embed_flag(&store, "a1").await, Some(0));
        assert_eq!(embed_flag(&store, "a2").await, Some(0));
        assert_eq!(embed_flag(&store, "a3").await, Some(0));
        let a1: Value = serde_json::from_str(&store.get_item_by_id("items", "a1").await.unwrap().unwrap().json_data).map(logis_schema::json_order::sorted).unwrap();
        assert_eq!(a1["title"], "title a1", "표식 말고는 그대로입니다");
        assert_eq!(store.count_chunks_by_item("a1").await.unwrap(), 0, "청크는 재색인이 새 공간으로 다시 만듭니다");
        let saved: Value = serde_json::from_str(&std::fs::read_to_string(&marker).unwrap()).map(logis_schema::json_order::sorted).unwrap();
        assert_eq!(saved["space"], current);
        assert_eq!(store.migrate_embedding_space().await.unwrap(), None, "한 번 옮기면 다시 옮기지 않습니다");

        // 재색인 전에 동기화가 같은 문서를 벡터 없이 다시 쓰면, 예전 공간 벡터를 승계해 embed=1 로 되살리지 않습니다.
        let resync = json!({ "id": "a1", "type": "goods", "title": "title a1 (synced)", "mode": "commerce", "updated_at": 9 });
        store.upsert_item("items", "a1", "goods", resync, None, None, None, None, None, None, None, None).await.unwrap();
        assert_eq!(embed_flag(&store, "a1").await, Some(0), "예전 공간 벡터는 승계하지 않습니다");
        // 새 공간 벡터로 다시 쓰면 다시 embed=1 이고, 그 뒤 동기화는 그 벡터를 승계합니다.
        store.upsert_item("items", "a1", "goods", json!({ "id": "a1", "type": "goods", "title": "title a1 (synced)", "mode": "commerce" }), Some(unit(5)), None, None, None, None, None, None, None).await.unwrap();
        store.upsert_item("items", "a1", "goods", json!({ "id": "a1", "type": "goods", "title": "title a1 (again)", "mode": "commerce", "updated_at": 10 }), None, None, None, None, None, None, None, None).await.unwrap();
        assert_eq!(embed_flag(&store, "a1").await, Some(1), "새 공간 벡터는 그대로 승계합니다");

        // 표지가 없는 예전 DB(임베딩된 행이 있음)는 예전 순전파 공간으로 봅니다.
        std::fs::remove_file(&marker).unwrap();
        let data = json!({ "id": "a4", "type": "goods", "title": "title a4", "mode": "commerce" });
        store.upsert_item("items", "a4", "goods", data, Some(unit(7)), None, None, None, None, None, None, None).await.unwrap();
        let moved = store.migrate_embedding_space().await.unwrap();
        assert_eq!(moved.map(|m| (m.0, m.2)), Some(("legacy".to_string(), 2)), "a1 · a4 가 임베딩된 행입니다");
        assert_eq!(embed_flag(&store, "a4").await, Some(0));
        drop(store);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn width_migration_recreates_384d_tables_to_768d() {
        let dir = temp_db("width-migration");
        let store = VectorStore::new(dir.to_str().unwrap()).await.unwrap();
        let legacy_items = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Utf8, false),
            Field::new("vector", DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float32, true)), 384), true),
            Field::new("vision_vec", DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float32, true)), 1152), true),
            Field::new("schema_v4", DataType::Utf8, true),
        ]));
        store.conn.create_empty_table("items", legacy_items).execute().await.unwrap();
        let legacy_chunks = Arc::new(Schema::new(vec![
            Field::new("chunk_id", DataType::Utf8, false),
            Field::new("vector", DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float32, true)), 384), true),
            Field::new("property", DataType::Utf8, false),
            Field::new("embed_recipe_v3", DataType::Utf8, true),
        ]));
        store.conn.create_empty_table("item_chunks", legacy_chunks).execute().await.unwrap();

        store.init_all_tables().await.unwrap();
        store.init_chunks_table().await.unwrap();

        let items_schema = store.conn.open_table("items").execute().await.unwrap().schema().await.unwrap();
        assert!(matches!(
            items_schema.field_with_name("vector").unwrap().data_type(),
            DataType::FixedSizeList(_, n) if *n == logis_schema::embed_space::EMBED_DIM as i32
        ));
        assert!(matches!(
            items_schema.field_with_name("vision_vec").unwrap().data_type(),
            DataType::FixedSizeList(_, n) if *n == logis_schema::embed_space::VISION_EMBED_DIM as i32
        ));
        let chunks_schema = store.conn.open_table("item_chunks").execute().await.unwrap().schema().await.unwrap();
        assert!(matches!(
            chunks_schema.field_with_name("vector").unwrap().data_type(),
            DataType::FixedSizeList(_, n) if *n == logis_schema::embed_space::EMBED_DIM as i32
        ));

        store
            .upsert_item("items", "m1", "goods", json!({ "id": "m1", "type": "goods", "title": "migrated", "mode": "commerce" }), Some(unit(0)), Some(unit(1)), None, None, None, None, None, None)
            .await
            .unwrap();
        store
            .upsert_chunk("m1_0", "m1", "goods", "migrated chunk", "title", "Text", "migrated", Some(unit(2)), None, None, None, None)
            .await
            .unwrap();
        assert_eq!(store.count_chunks_by_item("m1").await.unwrap(), 1);
        drop(store);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
