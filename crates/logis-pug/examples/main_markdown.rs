//! 표준 입력의 JSONL `{"id", "html"}`마다 본문을 Markdown으로 `{"id", "markdown"}` 한 줄씩 낸다.
use std::io::{BufRead, Write};

fn main() -> std::io::Result<()> {
    let mut out = std::io::BufWriter::new(std::io::stdout().lock());
    for line in std::io::stdin().lock().lines() {
        let row: serde_json::Value = serde_json::from_str(&line?)?;
        let markdown = logis_pug::utils::main_content::main_markdown(row["html"].as_str().unwrap_or(""));
        writeln!(out, "{}", serde_json::json!({"id": row["id"], "markdown": markdown}))?;
    }
    out.flush()
}
