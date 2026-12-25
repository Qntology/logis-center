//! 문서 파일마다 앱이 읽은 글과 라벨-값 쌍을 냅니다. 인자: 파일 경로를 한 줄에 하나씩 적은 목록, `html` 이면 옮긴 HTML 을 그대로.
use logis_app::utils::ai_utils::collect_record_pairs;
use logis_app::utils::parsing::{convert_to_clean_pug, pre_clean_html, PugMode};

fn main() -> std::io::Result<()> {
    let list = std::env::args().nth(1).expect("목록 파일");
    let show = std::env::args().nth(2).is_some();
    for path in std::fs::read_to_string(list)?.lines() {
        let read = logis_app::parsers::document_html(path);
        if show {
            println!("{}\n", read.unwrap_or_else(|e| e.to_string()));
            continue;
        }
        let (html, error) = match read {
            Ok(html) => (html, None),
            Err(e) => (String::new(), Some(e.to_string())),
        };
        let pug = convert_to_clean_pug(&pre_clean_html(&html), PugMode::DetailMode, None);
        let lines: Vec<&str> = pug.lines().collect();
        let pairs: Vec<_> = collect_record_pairs(&lines).into_iter().map(|p| serde_json::json!({"label": p.label, "value": p.value, "all": p.value_all})).collect();
        // 옛 판독기는 다른 프로그램이라, 어느 글이 어느 쪽에 있는지를 말해 줄 둘째 증인이 됩니다
        let pages = logis_app::parsers::extract_document_pages(path).unwrap_or_default();
        println!("{}", serde_json::json!({"path": path, "text": pug, "error": error, "pairs": pairs, "pages": pages}));
    }
    Ok(())
}
