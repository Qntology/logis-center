//! 상세 화면마다 필드 배정이 받는 라벨-값 쌍을 냅니다. 인자: 주소와 파일을 탭으로 나눈 목록 파일, `pug` 면 줄을, `th` 면 머리글이 있는 표만.
use logis_pug::utils::ai_utils::{collect_detail_label_value_pairs, collect_record_pairs};
use logis_pug::utils::parsing::{convert_to_clean_pug, pre_clean_html, PugMode};

fn main() -> std::io::Result<()> {
    let list = std::env::args().nth(1).expect("목록 파일");
    let how = std::env::args().nth(2).unwrap_or_default();
    for row in std::fs::read_to_string(list)?.lines() {
        let (url, path) = row.split_once('\t').expect("주소와 파일을 탭으로 나눕니다");
        let html = pre_clean_html(&std::fs::read_to_string(path)?);
        let pug = convert_to_clean_pug(&html, PugMode::DetailMode, Some(&url.to_string()));
        if how == "pug" {
            println!("{pug}\n");
            continue;
        }
        let lines: Vec<&str> = pug.lines().collect();
        let pairs: Vec<_> = if how == "th" { collect_detail_label_value_pairs(&lines) } else { collect_record_pairs(&lines) }.into_iter().map(|p| serde_json::json!({"label": p.label, "value": p.value, "all": p.value_all})).collect();
        println!("{}", serde_json::json!({"path": path, "lines": lines.len(), "pairs": pairs}));
    }
    Ok(())
}
