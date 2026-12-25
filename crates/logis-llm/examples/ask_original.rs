//! 원본 폴더를 이 기기에서 GGUF 로 만들고 바로 한 번 물어본다. 변환이 맞는지 눈으로 보는 도구.
//!
//! ```text
//! cargo run --release -p logis-llm --features rocm --example ask_original -- <모델 폴더> "<질문>"
//! ```
use logis_llm::openai_types::{
    ChatCompletionParameters, ChatCompletionRequestMessage, ChatCompletionRequestUserMessage, ChatCompletionRequestUserMessageContent,
};
use std::path::PathBuf;
use std::time::Instant;

fn main() -> anyhow::Result<()> {
    let mut args = std::env::args().skip(1);
    let dir = PathBuf::from(args.next().expect("모델 폴더"));
    let question = args.next().unwrap_or_else(|| "What is the capital of France? Answer in one word. /no_think".into());
    let device = lv_core::device::select_device()?;
    let t = Instant::now();
    let text = logis_llm::base_gguf::text_gguf(&dir, &|_, _| {})?;
    let picture = logis_llm::base_gguf::vision_gguf(&dir)?;
    println!("GGUF {} ({} MB, {:.1}s) picture {picture:?} device {device:?}", text.display(), logis_llm::base_gguf::text_bytes(&dir) / 1_000_000, t.elapsed().as_secs_f32());

    let ask = ChatCompletionParameters {
        messages: vec![ChatCompletionRequestMessage::User(ChatCompletionRequestUserMessage {
            content: ChatCompletionRequestUserMessageContent::Text(question),
            name: None,
        })],
        model: "local".into(),
        max_tokens: Some(96),
        temperature: Some(0.0),
        top_p: Some(0.95),
        ..Default::default()
    };
    let t = Instant::now();
    let path = dir.to_string_lossy().into_owned();
    let answer = if path.contains("Qwen3.5") {
        let mut model = logis_llm::base_gguf::load_qwen35(&dir, picture.is_some(), &device)?;
        println!("loaded in {:.1}s", t.elapsed().as_secs_f32());
        tokio::runtime::Builder::new_current_thread().enable_all().build()?.block_on(model.generate(ask, None, None, None, None, None))?
    } else {
        let mut model = logis_llm::models::qwen3::generate::Qwen3GenerateModel::init_from_original(&path, &path, Some(&device), None)?;
        println!("loaded in {:.1}s", t.elapsed().as_secs_f32());
        model.generate(ask, None, None, None)?
    };
    println!("ANSWER {answer:?} after {:.1}s", t.elapsed().as_secs_f32());
    lv_core::device::rocm_exit_now_if_used(0);
    Ok(())
}
