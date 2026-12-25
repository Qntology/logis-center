//! 표준 입력의 JSONL `{"id", "html"}`마다 본문 HTML을 `{"id", "main_html"}`로 낸다. 모델과 네트워크를 쓰지 않는다.
use std::io::{BufRead, Write};

fn main() -> std::io::Result<()> {
    let mut out = std::io::BufWriter::new(std::io::stdout().lock());
    for line in std::io::stdin().lock().lines() {
        let row: serde_json::Value = serde_json::from_str(&line?)?;
        let html = logis_pug::utils::main_content::main_html(row["html"].as_str().unwrap_or(""));
        writeln!(out, "{}", serde_json::json!({"id": row["id"], "main_html": html}))?;
    }
    out.flush()
}
