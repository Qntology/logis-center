// Local probe: what the structure layer alone says about each page given on stdin (one path a line).
use logis_app::scheduler::list_census::run;
use std::io::BufRead;
fn main() {
    for p in std::io::stdin().lock().lines().map_while(Result::ok) {
        let html = logis_app::parsing::pre_clean_html(&std::fs::read_to_string(&p).unwrap_or_default());
        let census = run(&html);
        let e = census.layout_evidence();
        if std::env::var_os("SHOW_GROUPS").is_some() {
            for g in &census.groups {
                eprintln!("{} x{} cells {:.2} form {} | {} | {:?}", g.tag, g.members, g.avg_cells, g.form_like, g.item_selector, g.samples.first());
            }
        }
        println!("{}", serde_json::json!({"path": p, "verdict": format!("{:?}", e.verdict), "rows": e.rows, "share": e.share, "pairs": e.pairs, "groups": census.groups.len()}));
    }
}
