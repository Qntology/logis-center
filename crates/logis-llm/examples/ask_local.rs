//! 로컬 모델에게 한 묶음을 묻는다: JSONL `{"id", "ask", "most"}`를 읽어 `{"id", "said", "ms"}`를 낸다. 이미 답이 있는 것은 건너뛴다.
//!
//! ```text
//! ask_local <Qwen3.5 폴더> <할 일.jsonl> <답.jsonl>
//! ```
use logis_llm::openai_types::{
    ChatCompletionParameters, ChatCompletionRequestMessage, ChatCompletionRequestUserMessage, ChatCompletionRequestUserMessageContent,
};
use serde_json::{json, Value};
use std::io::Write;
use std::time::Instant;

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [dir, jobs, out] = &args[..] else { anyhow::bail!("ask_local MODEL_DIR JOBS.jsonl OUT.jsonl") };
    let rows = |file: &str| -> Vec<Value> { std::fs::read_to_string(file).unwrap_or_default().lines().filter_map(|line| serde_json::from_str(line).ok()).collect() };
    let done: std::collections::HashSet<String> = rows(out).iter().map(|row| row["id"].to_string()).collect();
    let device = lv_core::device::select_device()?;
    let mut model = logis_llm::base_gguf::load_qwen35(std::path::Path::new(dir), false, &device)?;
    println!("LOCAL {} on {}", std::path::Path::new(dir).file_name().unwrap_or_default().to_string_lossy(), lv_core::device::device_label(&device));
    let runtime = tokio::runtime::Builder::new_current_thread().enable_all().build()?;
    let mut file = std::fs::OpenOptions::new().create(true).append(true).open(out)?;
    let (started, mut asked) = (Instant::now(), 0usize);
    for job in rows(jobs).iter().filter(|job| !done.contains(&job["id"].to_string())) {
        let ask = ChatCompletionParameters {
            messages: vec![ChatCompletionRequestMessage::User(ChatCompletionRequestUserMessage {
                content: ChatCompletionRequestUserMessageContent::Text(job["ask"].as_str().unwrap_or_default().to_string()),
                name: None,
            })],
            model: "local".into(),
            max_tokens: Some(job["most"].as_u64().unwrap_or(256) as u32),
            temperature: Some(0.0),
            ..Default::default()
        };
        let t = Instant::now();
        let row = match runtime.block_on(model.generate(ask, None, None, None, None, None)) {
            Ok(said) => json!({"id": job["id"], "said": said, "ms": t.elapsed().as_millis() as u64}),
            Err(e) => json!({"id": job["id"], "error": e.to_string()}),
        };
        writeln!(file, "{row}")?;
        asked += 1;
    }
    println!("LOCAL_END {asked} asked, {:.1} s each", started.elapsed().as_secs_f32() / asked.max(1) as f32);
    lv_core::device::rocm_exit_now_if_used(0);
    Ok(())
}
