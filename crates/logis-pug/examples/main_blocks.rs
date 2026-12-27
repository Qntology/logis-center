//! 표준 입력의 JSONL `{"id", "html"}`마다 글 덩어리의 글과 수를 `{"id", "blocks": [[글, 규칙이 골랐는가, 수…], …]}`로 낸다.
//! 작은 순환망(`utils::main_blocks`)을 가르칠 자료를 만든다. 글은 표시와 맞추는 데만 쓰이고 망은 보지 않는다.
use std::io::{BufRead, Write};

fn main() -> std::io::Result<()> {
    let mut out = std::io::BufWriter::new(std::io::stdout().lock());
    for line in std::io::stdin().lock().lines() {
        let row: serde_json::Value = serde_json::from_str(&line?)?;
        let blocks: Vec<_> = logis_pug::utils::main_content::page_blocks(row["html"].as_str().unwrap_or("")).into_iter().map(|(text, numbers, by_rule)| serde_json::json!([text, by_rule, numbers])).collect();
        writeln!(out, "{}", serde_json::json!({"id": row["id"], "blocks": blocks}))?;
    }
    out.flush()
}
