//! 화면의 라벨 하나하나가 어느 필드를 가리키는지 견준 점수표. 임베딩 모델만 씁니다.
//! 상세 화면에서는 값 옆의 라벨이, 목록에서는 열의 머리글이 라벨입니다.
//!
//! 뜻이 얼마나 가까운지(점수), 애초에 함께할 수 있는지(`allowed`), 그래서 누가 무엇을 갖는지([`LabelTable::assign`])가
//! 이 표 하나에 있습니다. 화면 전체를 다시 돌리지 않고 점수표만 모아 배정을 재고 고칠 수 있습니다.
use crate::model::LogisModel;
use crate::utils::ai_utils::{
    collect_record_pairs, detect_field_format, is_id_link_field, is_multi_value_field, label_bank_prefetch_texts, label_phrase_bank, max_pool_sim, open_rivals,
    pair_label_lines, place_by_scores, place_scores, prejudice_phrase_bank,
    self_poisoned_prejudice_mask, two_cell_pairs, weighted_max_pool_sim, DetailPair, FieldFormat,
};
use crate::utils::link_kind::{kind_of_lines, may_lead_to};
use crate::utils::pug_utils::{GridCell, HeaderGrid};
use crate::utils::value_fit::{holds_share, is_share, value_fits_field};

/// 견주지 못한 칸
pub const ABSENT: f32 = -1.0;
/// 라벨이 필드의 낱말과 글자까지 같을 때의 점수. 낱말에는 최대 1.0 의 무게가 있습니다
const SAME_WORD: f32 = 0.98;
/// 라벨이 사전에 덧붙인 낱말과 글자까지 같을 때의 점수. 덧붙인 낱말의 무게(0.92)대로면 비슷할 뿐인 남의 이름과 비깁니다:
/// "Shipped on" 은 발송일의 낱말인데 배송 완료일의 "delivered on" 만큼밖에 못 받았습니다. 필드의 이름보다는 낮습니다
const SAME_ALIAS: f32 = 0.97;
/// 화면 안의 상품표가 채울 수 있는 필드. 표의 단가나 수량은 상품의 것이지 기록의 것이 아닙니다
const FROM_INNER_TABLE: [&str; 3] = ["goods", "additional_goods", "options"];
/// 라벨과 값이 나란한 줄이 이만큼 있으면 머리글 있는 표는 기록 안의 표입니다
pub const RECORD_MIN_LABELS: usize = 3;
/// 본 필드와 함께일 때만 뜻이 있는 곁 필드. 화면에 하나뿐이면 본 필드입니다: "가격" 하나는 정가가 아니라 판매가이고,
/// "주문일" 하나는 기록의 날짜이며, 세금이라고 적혀 있지 않은 "내부 코드" 는 상품의 코드입니다
const BESIDE: [(&str, &str); 6] = [("compare_at_price", "sale_price"), ("supply_price", "sale_price"), ("short_description", "description"), ("order_date", "registration_date"), ("additional_goods", "title"), ("tax_code", "code")];
/// 라벨이 어느 가격인지 말하면 그 가격입니다: "Precio original" 은 하나뿐이어도 판매가가 아닙니다. 12개 언어의 정가 라벨은 정가의 점수가
/// 판매가보다 0.033 넘게 높고, 어느 가격인지 말하지 않는 "Price" 나 "Prix" 는 원가와의 차가 0.004 를 넘지 않습니다
const CLEAR: f32 = 0.02;
/// 드물게 보여 주는 필드의 점수에 곱하는 값. 목록에 정말 있을 때는 흔한 필드의 점수가 그 십분의 일을 넘지 않고,
/// 잘못 가로챌 때는 절반을 넘습니다 (12개 언어의 목록 38장에서 정하고 다른 58장에서 확인)
const RARE: f32 = 0.33;
/// 뜻이 다른 두 라벨도 이만큼은 닮습니다 (granite 눈금의 코사인)
const ALIKE: f32 = 0.80;
/// 이만큼의 줄에서 같으면 우연이 아닙니다
const SAME_IN_ROWS: usize = 3;
/// 기록의 이름. 이름 없는 목록은 없습니다
const NAME: &str = "title";
/// 번호의 생김새(글자와 숫자, 금액이나 날짜는 아닌 것)를 가진 필드
const LIKE_A_NUMBER: &str = "code";

/// 행은 필드, 열은 라벨입니다.
#[derive(Debug, Clone, Default, serde::Serialize)]
pub struct LabelTable {
    pub fields: Vec<String>,
    pub labels: Vec<String>,
    /// 라벨이 든 구역의 이름 (예: "주문하신 분"). 없으면 빈 글
    pub sections: Vec<String>,
    /// 라벨에, 같은 라벨이 둘 이상이면 구역 이름을 앞에 붙인 말
    pub phrases: Vec<String>,
    /// 쌍마다 그 쌍이 속한 열
    pub column_of: Vec<usize>,
    /// 값 하나만 받는 필드에 줄 값과, 여러 값을 받는 필드에 줄 값
    pub values: Vec<String>,
    pub all_values: Vec<String>,
    /// 목록이면 그 열에 놓인 모든 줄의 값. 상세 화면은 값이 하나라 비어 있습니다
    #[serde(skip)]
    pub rows: Vec<Vec<String>>,
    /// 필드 자신의 낱말과 가장 닮은 정도
    pub own: Vec<Vec<f32>>,
    /// 그 필드가 아니라고 적어 둔 낱말과 가장 닮은 정도. 그런 낱말이 없으면 0
    pub against: Vec<Vec<f32>>,
    /// 구역 이름과 필드의 낱말이 닮은 정도. 구역이 없으면 [`ABSENT`]
    pub section: Vec<Vec<f32>>,
    /// 머리글 줄 아래에 값이 놓인 표의 라벨
    pub in_grid: Vec<bool>,
    /// 필드와 라벨이 애초에 함께할 수 있는지: 값의 생김새, 이미 아는 기록 번호, 기록 안의 표
    pub allowed: Vec<Vec<bool>>,
    /// 라벨의 값이 링크이면 그 링크가 가는 기록의 유형 (주문 목록의 "쿠폰")
    #[serde(skip)]
    pub leads: Vec<Option<&'static str>>,
    /// 라벨이 이 유형에는 자리가 없는 값의 이름과 똑같은가 (주문의 "할인")
    #[serde(skip)]
    pub foreign: Vec<bool>,
    /// 이 기록의 번호가 적힌 라벨. 주소나 그 줄의 링크에서 이미 압니다
    pub id_column: Option<usize>,
    /// 이런 화면이 드물게 보여 주는 필드인가. 비면 모두 같습니다
    #[serde(skip)]
    pub rare: Vec<bool>,
    /// 이 유형의 목록이라면 기록의 이름이 어느 열엔가 있는가. 배송의 품명은 없을 수도 있습니다
    #[serde(skip)]
    pub named: bool,
    /// 필드의 이름이 되는 첫 낱말. 이것이 같은 두 필드는 뜻이 같습니다 (`gtin` 과 `barcode`)
    pub names: Vec<String>,
    /// 터미널에 남길 말
    #[serde(skip)]
    pub notes: Vec<String>,
}

fn is_zero(v: &[f32]) -> bool {
    v.iter().all(|&x| x == 0.0)
}

/// 필드의 낱말과 가장 닮은 정도 `alike` 를, 라벨이 그 낱말 가운데 하나와 글자까지 같으면 그만큼 올립니다
fn known_word(alike: f32, words: &[String], label: &str) -> f32 {
    let label = label.trim().to_lowercase();
    if words.iter().any(|word| word.trim().to_lowercase() == label) { alike.max(SAME_ALIAS) } else { alike }
}

async fn embed(model: &LogisModel, texts: Vec<String>) -> Vec<Vec<f32>> {
    if texts.is_empty() {
        return Vec::new();
    }
    let count = texts.len();
    model.get_embedding_batch(texts).await.unwrap_or_else(|_| vec![vec![0.0; logis_schema::embed_space::EMBED_DIM]; count])
}

/// 쌍을 라벨마다 한 열로 모읍니다. `filled(줄)` 은 그 줄에 글이 남아 있는지입니다.
fn columns(pairs: &[DetailPair], lines: &[&str]) -> LabelTable {
    let filled = |line: usize| lines.get(line).map_or(false, |text| !text.trim().is_empty());
    let mut table = LabelTable::default();
    for pair in pairs {
        let section = pair.section.trim();
        let repeated = pairs.iter().filter(|other| other.label == pair.label).count() > 1;
        let phrase = if repeated && !section.is_empty() { format!("{} {}", section, pair.label) } else { pair.label.clone() };
        let column = table.phrases.iter().position(|known| *known == phrase).unwrap_or_else(|| {
            table.phrases.push(phrase);
            table.labels.push(pair.label.clone());
            table.values.push(String::new());
            table.all_values.push(String::new());
            table.sections.push(section.to_string());
            table.in_grid.push(pair.under_header);
            table.leads.push(None);
            table.phrases.len() - 1
        });
        table.column_of.push(column);
        table.leads[column] = table.leads[column].or_else(|| lines.get(pair.cell_start..=pair.cell_end).and_then(kind_of_lines));
        if !filled(pair.primary_line) {
            continue;
        }
        if table.values[column].is_empty() && !pair.value.trim().is_empty() {
            table.values[column] = pair.value.clone();
        }
        let (all, more) = (&mut table.all_values[column], pair.value_all.trim());
        if !more.is_empty() && !all.contains(more) {
            if !all.is_empty() {
                all.push(' ');
            }
            all.push_str(more);
        }
    }
    table
}

/// 목록의 열 하나
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ListColumn {
    /// 머리글. 두 층이면 "위 > 아래"
    pub header: String,
    /// 줄마다 하나씩. 그 줄에 칸이 없으면 빈 글
    pub values: Vec<String>,
    /// 값이 그 줄의 링크 안에도 있는 줄의 수
    pub in_own_link: usize,
    /// 칸의 링크가 가는 기록의 유형과 그런 줄의 수
    pub leads: std::collections::BTreeMap<&'static str, usize>,
    /// 화면 안의 표에서 머리글 아래에 놓인 값
    pub in_grid: bool,
}

/// 칸에 값이 적혀 있는가. 줄표는 값이 아니지만, 별로만 그린 별점은 값입니다
fn says_something(value: &str) -> bool {
    value.chars().any(|c| c.is_alphanumeric() || matches!(c, '★' | '☆' | '⭐' | '🌟'))
}

impl ListColumn {
    fn new(header: String, rows: usize) -> Self {
        ListColumn { header, values: vec![String::new(); rows], ..Default::default() }
    }

    /// 값이 있는 칸의 절반 넘게 같은 유형의 기록으로 가면 그 유형
    pub fn leads_to(&self) -> Option<&'static str> {
        let filled = self.values.iter().filter(|value| says_something(value)).count();
        self.leads.iter().find(|(_, count)| **count * 2 > filled).map(|(kind, _)| *kind)
    }
}

/// 한 줄 안의 링크 주소를 모두 소문자로 이은 글
pub fn row_links(row: &str) -> String {
    row.split("href=").skip(1).filter_map(|rest| rest.get(1..)?.split(['"', '\'']).next()).map(str::to_lowercase).collect::<Vec<_>>().join(" ")
}

/// 머리글 격자와 줄마다의 칸을 열로 모읍니다. `items` 는 그 칸들을 읽어 온 줄마다의 글입니다.
pub fn list_columns(header: &HeaderGrid, rows: &[Vec<GridCell>], items: &[String], interleaved: bool) -> Vec<ListColumn> {
    let mut columns: Vec<ListColumn> = Vec::new();
    for (row, cells) in rows.iter().enumerate() {
        let lines: Vec<&str> = items.get(row).map(|item| item.lines().collect()).unwrap_or_default();
        let link = items.get(row).map(|item| row_links(item)).unwrap_or_default();
        for cell in cells {
            let name = header.cell_label(cell.row, cell.col, cell.colspan, cell.rowspan, interleaved);
            let name = name.trim();
            if name.is_empty() {
                continue;
            }
            let at = columns.iter().position(|column| column.header == name).unwrap_or_else(|| {
                columns.push(ListColumn::new(name.to_string(), rows.len()));
                columns.len() - 1
            });
            let value = cell.text.trim();
            if !columns[at].values[row].is_empty() || value.is_empty() {
                continue; // 한 줄에 같은 머리글이 두 번이면 첫 칸이 대표입니다
            }
            columns[at].in_own_link += usize::from(is_token_of(value, &link));
            columns[at].values[row] = value.to_string();
            let inside: Vec<&str> = cell.line_indices.iter().filter_map(|&line| lines.get(line).copied()).collect();
            if let Some(kind) = kind_of_lines(&inside) {
                *columns[at].leads.entry(kind).or_default() += 1;
            }
        }
    }
    columns
}

/// 머리글 표가 없는 목록의 한 줄에서, 값 옆에 적힌 라벨이 말해 주는 것
#[derive(Debug, Clone, Default, PartialEq)]
pub struct RowLabels {
    /// 값의 줄 번호와 그 값의 열
    pub column_of: std::collections::BTreeMap<usize, usize>,
    /// 라벨만 적힌 줄. 값이 될 수 없습니다
    pub label_lines: std::collections::BTreeSet<usize>,
}

/// 이름과 값이 나란한 목록(`dt`/`dd`)이나 카드는 줄마다 같은 라벨이 되풀이됩니다. 그 라벨이 열입니다.
/// 줄의 절반에 없는 라벨은 라벨이 아니라 우연히 앞에 놓인 값입니다.
pub fn columns_from_labels(items: &[String], links: &[String]) -> (Vec<ListColumn>, Vec<RowLabels>) {
    let mut columns: Vec<ListColumn> = Vec::new();
    let mut rows: Vec<RowLabels> = Vec::with_capacity(items.len());
    for (row, item) in items.iter().enumerate() {
        let lines: Vec<&str> = item.lines().collect();
        let mut pairs = collect_record_pairs(&lines);
        if items.len() >= SAME_IN_ROWS {
            // 한 건 안에서 되풀이되지 않는 라벨(카드의 "상태")도 여러 건에서 되풀이됩니다
            let more: Vec<DetailPair> = two_cell_pairs(&lines).into_iter().filter(|pair| !pairs.iter().any(|known| known.primary_line == pair.primary_line)).collect();
            pairs.extend(more);
        }
        let mut labels = RowLabels { column_of: Default::default(), label_lines: pair_label_lines(&pairs).into_iter().collect() };
        for pair in &pairs {
            let repeated = pairs.iter().filter(|other| other.label == pair.label).count() > 1;
            let name = if repeated && !pair.section.trim().is_empty() { format!("{} > {}", pair.section.trim(), pair.label.trim()) } else { pair.label.trim().to_string() };
            let at = columns.iter().position(|column| column.header == name).unwrap_or_else(|| {
                columns.push(ListColumn { in_grid: pair.under_header, ..ListColumn::new(name, items.len()) });
                columns.len() - 1
            });
            let value = pair.value_all.trim();
            if value.is_empty() || !columns[at].values[row].is_empty() {
                continue;
            }
            columns[at].in_own_link += usize::from(links.get(row).map_or(false, |link| is_token_of(value, link)));
            columns[at].values[row] = value.to_string();
            if let Some(kind) = lines.get(pair.cell_start..=pair.cell_end).and_then(kind_of_lines) {
                *columns[at].leads.entry(kind).or_default() += 1;
            }
            labels.column_of.extend((pair.cell_start..=pair.cell_end).map(|line| (line, at)));
        }
        rows.push(labels);
    }
    let seen: Vec<bool> = columns.iter().map(|column| column.values.iter().filter(|value| !value.is_empty()).count() * 2 >= items.len()).collect();
    let place: Vec<usize> = seen.iter().scan(0, |next, kept| { let at = *next; *next += usize::from(*kept); Some(at) }).collect();
    for (row, item) in rows.iter_mut().zip(items) {
        let chance = !row.column_of.values().all(|&at| seen[at]);
        row.column_of = std::mem::take(&mut row.column_of).into_iter().filter(|(_, at)| seen[*at]).map(|(line, at)| (line, place[at])).collect();
        if chance {
            // 라벨이 아닌 것이 섞였으니, 남은 열의 이름이 적힌 줄만 라벨입니다
            let lines: Vec<&str> = item.lines().collect();
            row.label_lines.retain(|&line| lines.get(line).and_then(|text| text.split_once('|')).map_or(false, |(_, text)| {
                let text = text.trim().trim_end_matches([':', '：']).trim();
                columns.iter().zip(&seen).any(|(column, kept)| *kept && column.header.rsplit(" > ").next() == Some(text))
            }));
        }
    }
    let mut kept = seen.iter();
    columns.retain(|_| *kept.next().unwrap());
    (columns, rows)
}

/// 주소의 한 마디가 이 값인가. `…view?od_id=20260929-301562` 의 주문번호가 그렇습니다
fn is_token_of(value: &str, link: &str) -> bool {
    let value = value.to_lowercase();
    let ends = |c: Option<char>| c.map_or(true, |c| !c.is_alphanumeric());
    value.chars().any(|c| c.is_ascii_digit())
        && link.match_indices(&value).any(|(at, _)| ends(link[..at].chars().next_back()) && ends(link[at + value.len()..].chars().next()))
}

/// 목록의 열을 라벨로 봅니다. 두 층 머리글은 아래층이 라벨이고 위층이 구역입니다.
fn columns_of_list(columns: &[ListColumn], page_type: &str) -> LabelTable {
    let leaf = |column: &ListColumn| column.header.rsplit(" > ").next().unwrap_or("").trim().to_string();
    let filled = |value: &&String| says_something(value);
    let mut table = LabelTable::default();
    for column in columns {
        let repeated = columns.iter().filter(|other| leaf(other) == leaf(column)).count() > 1;
        table.labels.push(leaf(column));
        table.phrases.push(if repeated { column.header.replace(" > ", " ") } else { leaf(column) });
        table.sections.push(column.header.rsplit_once(" > ").map_or(String::new(), |(above, _)| above.trim().to_string()));
        table.column_of.push(table.in_grid.len());
        table.in_grid.push(false);
        table.leads.push(column.leads_to());
        table.values.push(column.values.iter().find(filled).cloned().unwrap_or_default());
        table.rows.push(column.values.iter().filter(filled).cloned().collect());
    }
    table.all_values = table.values.clone();
    // 줄마다 제 링크에 적힌 번호가 그 기록의 번호입니다. 다른 기록으로 가는 번호(배송의 주문번호)는 아니고, 그래도 둘이면 어느 쪽인지 여기서는 모릅니다
    let own = |h: usize| table.leads[h].map_or(true, |kind| kind == page_type);
    let mut linked = (0..columns.len()).filter(|&h| own(h) && !table.rows[h].is_empty() && columns[h].in_own_link * 2 > table.rows[h].len());
    table.id_column = linked.next().filter(|_| linked.next().is_none());
    table
}

impl LabelTable {
    /// 열에 놓인 값이 이 필드의 것일 수 있는가. 목록은 줄의 절반이 맞으면 됩니다: 빈칸 대신 "미정" 을 적은 줄이 섞입니다.
    /// 여러 줄을 함께 보면 이름과 주소도 가려집니다. 주소의 열에는 번지가 있습니다.
    fn fits(&self, field: &str, h: usize) -> bool {
        let numbered = detect_field_format(field) == FieldFormat::Address;
        let fits = |value: &&String| value_fits_field(field, value) && (!numbered || value.chars().any(char::is_numeric));
        match self.rows.get(h) {
            // "10 %" 와 "2,05 €" 가 섞인 열은 금액이 아니라 할인입니다. 몫은 한 줄만 있어도 금액의 열이 아닙니다
            // 글자도 숫자도 없는 열(★★★★☆)은 아는 필드의 값이 아닙니다
            Some(rows) => !rows.is_empty() && (holds_share(field) || !rows.iter().any(|value| is_share(value))) && rows.iter().filter(fits).count() * 2 >= rows.len(),
            None => value_fits_field(field, if is_multi_value_field(field) { &self.all_values[h] } else { &self.values[h] }),
        }
    }

    /// 뜻이 가깝다고 다 되는 것은 아닙니다. `own_id` 는 주소에서 이미 확정한 이 기록의 번호입니다.
    fn allow(&mut self, page_type: &str, own_id: Option<&str>) {
        let numbers: Vec<bool> = (0..self.values.len())
            .map(|h| if self.rows.is_empty() { own_id.map_or(false, |id| !id.is_empty() && self.values[h].trim().eq_ignore_ascii_case(id)) } else { self.id_column == Some(h) })
            .collect();
        self.id_column = numbers.iter().position(|own| *own);
        // 번호를 알면, 그 번호가 안 적힌 라벨은 이 기록의 번호가 아닙니다 (배송 화면의 주문번호)
        let known = self.id_column.is_some() || own_id.map_or(false, |id| !id.is_empty());
        let record = self.in_grid.iter().filter(|grid| !**grid).count() >= RECORD_MIN_LABELS;
        self.allowed = self
            .fields
            .iter()
            .map(|field| {
                (0..self.phrases.len())
                    .map(|h| {
                        let away = self.leads.get(h).copied().flatten().filter(|kind| *kind != page_type);
                        if is_id_link_field(field) {
                            return if known { numbers[h] } else { away.is_none() && self.fits(LIKE_A_NUMBER, h) };
                        }
                        if away.map_or(false, |kind| !may_lead_to(page_type, field, kind)) {
                            return false;
                        }
                        !numbers[h] && (!(record && self.in_grid[h]) || FROM_INNER_TABLE.contains(&field.as_str())) && self.fits(field, h)
                    })
                    .collect()
            })
            .collect();
        // 라벨이 어떤 필드의 낱말과 똑같은데 값이 그 필드의 것이 아니면(배송비: "5만원 이상 무료") 다른 필드의 것도 아닙니다.
        // 똑같은 낱말을 가진 것이 이 유형에 없는 필드뿐이어도 그렇습니다
        for h in 0..self.phrases.len() {
            let owners: Vec<usize> = (0..self.fields.len()).filter(|&f| self.own[f][h] >= SAME_WORD).collect();
            let foreign = owners.is_empty() && self.foreign.get(h).copied().unwrap_or(false);
            if foreign || !owners.is_empty() && !owners.iter().any(|&f| self.allowed[f][h]) {
                self.allowed.iter_mut().for_each(|row| row[h] = false);
            }
        }
    }

    /// 배정에 쓰는 점수. 드물게 보여 주는 필드는 그만큼 더 뚜렷해야 합니다: 목록의 "재고" 는 재고 부족 기준이 아니라 수량입니다
    fn scores(&self) -> Vec<Vec<f32>> {
        let mut scores = place_scores(&self.own, &self.against, &self.allowed);
        for (row, _) in scores.iter_mut().zip(&self.rare).filter(|(_, rare)| **rare) {
            row.iter_mut().filter(|score| **score > 0.0).for_each(|score| *score *= RARE);
        }
        scores
    }

    /// 라벨마다 점수가 높은 필드 `n` 개: 왜 그렇게 배정했는지 기록에 남길 말
    pub fn leaders(&self, n: usize) -> Vec<Vec<(String, f32)>> {
        let scores = self.scores();
        (0..self.phrases.len())
            .map(|h| {
                let mut column: Vec<(String, f32)> = (0..self.fields.len()).filter(|&f| self.allowed[f][h]).map(|f| (self.fields[f].clone(), scores[f][h])).collect();
                column.sort_by(|a, b| b.1.total_cmp(&a.1));
                column.truncate(n);
                column
            })
            .collect()
    }

    /// 필드마다 (라벨, 점수, 다음 필드와의 차). 뜻이 같은 두 필드(`barcode` 와 `gtin`)가 같은 라벨을 제 낱말로 갖고 있으면 둘 다 받습니다.
    pub fn assign(&self) -> Vec<Option<(usize, f32, f32)>> {
        let scores = self.scores();
        let mut out = place_by_scores(&scores);
        // 남은 필드 하나가 같은 라벨을 똑같이 원하면 점수로는 가릴 수 없습니다. 페이지를 읽는 다음 단계에 맡깁니다
        let rivals = open_rivals(&scores, &out);
        for f in 0..out.len() {
            if let (Some((h, _, _)), Some(rival)) = (out[f], rivals[f]) {
                let kin = BESIDE.iter().any(|(beside, main)| [(f, rival), (rival, f)].iter().any(|&(a, b)| self.fields[a] == *beside && self.fields[b] == *main));
                let same = kin || self.names.get(f).is_some_and(|name| self.names.get(rival) == Some(name));
                if self.own[f][h] < SAME_WORD && !same {
                    out[f] = None;
                }
            }
        }
        if let (Some(h), Some(f)) = (self.id_column, self.fields.iter().position(|field| is_id_link_field(field))) {
            out[f] = Some((h, 1.0, 1.0)); // 견줄 것 없이 아는 것
        }
        for (beside, main) in BESIDE {
            let at = |name: &str| self.fields.iter().position(|field| field == name);
            if let (Some(b), Some(m)) = (at(beside), at(main)) {
                if let (Some((h, _, _)), None) = (out[b], out[m]) {
                    let said = match beside {
                        "tax_code" => self.own[b][h] >= SAME_WORD, // 라벨이 정말 세금 코드
                        "compare_at_price" | "supply_price" => scores[b][h] - scores[m][h] >= CLEAR,
                        _ => false,
                    };
                    if self.allowed[m][h] && !said {
                        out.swap(b, m);
                    }
                }
            }
        }
        self.pair_what_is_left(&scores, &mut out);
        let taken = out.clone();
        for f in 0..out.len() {
            if out[f].is_some() {
                continue;
            }
            out[f] = taken.iter().flatten().copied().find(|&(h, _, _)| self.allowed[f][h] && self.own[f][h] >= SAME_WORD && !self.in_grid[h]);
        }
        out
    }
}

impl LabelTable {
    /// 남은 것끼리 짝짓습니다. 뜻으로는 모르지만 하나뿐이라 아는 것들입니다.
    /// 몫("10 %")이 든 열을 받을 수 있는 필드가 하나뿐이면 그 필드의 열이고("Wert"), 기록의 이름은 어느 열엔가 꼭 있으므로
    /// 주인 없는 열 가운데 이름에 가장 가까운 것이 하나뿐이면 그것이 이름입니다("Campaign").
    fn pair_what_is_left(&self, scores: &[Vec<f32>], out: &mut [Option<(usize, f32, f32)>]) {
        let free = |out: &[Option<(usize, f32, f32)>], h: usize| !out.iter().flatten().any(|&(taken, _, _)| taken == h);
        for h in 0..self.rows.len() {
            if free(out, h) && self.rows[h].iter().any(|value| is_share(value)) {
                let able: Vec<usize> = (0..self.fields.len()).filter(|&f| self.allowed[f][h]).collect();
                if let [f] = able[..] {
                    out[f] = out[f].or(Some((h, scores[f][h], 0.0)));
                }
            }
        }
        let Some(name) = self.fields.iter().position(|field| field == NAME).filter(|&f| self.named && out[f].is_none()) else { return };
        // 이미 제 열을 찾은 필드("작성자")가 이 열에도 가까운 것은 다툼이 아닙니다
        let rivals: Vec<usize> = (0..self.fields.len()).filter(|&f| f != name && out[f].is_none()).collect();
        // 가장 가까운 열이 없으면, 어느 필드와도 닮지 않은 열을 봅니다: "Campagna" 는 이름과도 지역 제한과도 멉니다
        for claim in [f32::MIN, 0.0] {
            let closest = |h: usize| rivals.iter().all(|&f| !self.allowed[f][h] || scores[f][h] <= scores[name][h].max(claim));
            let left: Vec<usize> = (0..self.phrases.len()).filter(|&h| free(out, h) && !self.in_grid[h] && self.allowed[name][h] && closest(h)).collect();
            if left.is_empty() {
                continue;
            }
            if let [h] = left[..] {
                out[name] = Some((h, scores[name][h], 0.0));
            }
            return;
        }
    }
}

/// 사전에는 한 필드의 낱말이 다른 필드의 낱말 묶음에도 섞여 있습니다(등록일에 "결제일", 브랜드에 "제조사"). 글자가 같으면 점수가
/// 1.0 이라 뜻으로는 바로잡을 수 없습니다. 어떤 필드의 첫 낱말은 그 필드의 이름이므로, 다른 필드의 묶음에서는 뺍니다.
fn keep_own_words(banks: &mut [(String, Vec<String>, Vec<f32>)]) {
    let firsts: Vec<String> = banks.iter().filter_map(|(_, words, _)| words.first().map(|w| w.to_lowercase())).collect();
    for (_, words, weights) in banks.iter_mut() {
        let mut n = 0;
        let keep: Vec<bool> = words.iter().map(|w| { n += 1; n == 1 || !firsts.contains(&w.to_lowercase()) }).collect();
        let mut at = keep.iter();
        words.retain(|_| *at.next().unwrap());
        let mut at = keep.iter();
        weights.retain(|_| *at.next().unwrap());
    }
}

/// 다른 유형에만 자리가 있는 값. 그 이름과 똑같은 라벨은 이 유형의 어느 필드도 아닙니다: 상품의 "할인" 은 배송비가 아닙니다.
/// 12개 언어의 목록과 상세 384장에서 라벨 54개를 바로 두고 하나도 잃지 않았습니다. 모든 필드로 넓히면 제 라벨 60개를 막습니다
/// ("Tracking #" 은 주문의 낱말이고 배송의 제 번호입니다)
const ELSEWHERE: [(&str, &str); 1] = [("coupon", "discount")];

fn words_of_other_kinds(page_type: &str, doc_lang: &str, fields: &[(String, String, String, String)]) -> std::collections::HashSet<String> {
    let mut words = std::collections::HashSet::new();
    for (kind, name) in ELSEWHERE {
        if kind != page_type && !fields.iter().any(|(own, _, _, _)| own.split(['_', ',']).any(|part| part == name)) {
            words.extend(label_phrase_bank(doc_lang, kind, name).0.iter().map(|word| word.trim().to_lowercase()));
        }
    }
    words
}

/// `fields` 는 이 유형의 상세 화면에서 찾는 필드, `lines` 는 화면의 줄입니다.
pub async fn label_table(
    model: &LogisModel,
    pairs: &[DetailPair],
    lines: &[&str],
    fields: &[(String, String, String, String)],
    doc_lang: &str,
    page_type: &str,
    own_id: Option<&str>,
) -> LabelTable {
    let mut table = columns(pairs, lines);
    score(&mut table, model, fields, doc_lang, page_type).await;
    table.named = page_type != "tracking";
    table.allow(page_type, own_id);
    table
}

/// `fields` 는 이 유형의 기록이 가질 수 있는 필드, 그 앞의 `usual` 개는 목록이 흔히 보여 주는 필드, `columns` 는 목록의 열입니다.
pub async fn list_table(model: &LogisModel, columns: &[ListColumn], fields: &[(String, String, String, String)], usual: usize, doc_lang: &str, page_type: &str) -> LabelTable {
    let mut table = columns_of_list(columns, page_type);
    score(&mut table, model, fields, doc_lang, page_type).await;
    table.rare = table.fields.iter().map(|name| !fields[..usual.min(fields.len())].iter().any(|(listed, _, _, _)| listed == name)).collect();
    table.named = page_type != "tracking";
    table.allow(page_type, None);
    table
}

/// 이 유형의 필드가 라벨을 얼마나 잘 설명하는가. 라벨 하나에 필드 하나씩만 짝짓고, 뜻이 다른 말끼리도 닮는 만큼은 뺍니다.
pub async fn explained(model: &LogisModel, columns: &[ListColumn], fields: &[(String, String, String, String)], doc_lang: &str, page_type: &str) -> f32 {
    let mut table = columns_of_list(columns, page_type);
    let label_embs = embed(model, table.phrases.clone()).await;
    let banks: Vec<(String, Vec<String>, Vec<f32>)> = fields
        .iter()
        .map(|(name, _, _, _)| (name.clone(), label_phrase_bank(doc_lang, page_type, name)))
        .filter(|(_, (words, _))| !words.is_empty())
        .map(|(name, (words, weights))| (name, words, weights))
        .collect();
    for (name, words, weights) in banks {
        let words = embed(model, words).await;
        table.own.push(label_embs.iter().map(|label| if is_zero(label) { ABSENT } else { weighted_max_pool_sim(label, &words, &weights) }).collect());
        table.fields.push(name);
    }
    table.allow(page_type, None);
    let scores: Vec<Vec<f32>> = table.own.iter().zip(&table.allowed).map(|(own, allowed)| own.iter().zip(allowed).map(|(&own, &may)| if may { own - ALIKE + 0.05 } else { f32::MIN }).collect()).collect();
    place_by_scores(&scores).iter().enumerate().filter_map(|(f, taken)| taken.map(|(h, _, _)| (table.own[f][h] - ALIKE).max(0.0).powi(2))).sum()
}

/// 가게는 기록의 이름 칸에 유형의 이름을 그대로 적습니다: 상품 목록의 "상품", 후기 목록의 "후기", 이벤트의 "행사". 12개 언어가 모두 그렇습니다.
/// 쿠폰은 사전의 유형 이름이 "이벤트" 라 빼고, 배송의 이름은 배송이 아니라 물건의 이름입니다
fn kind_as_name(page_type: &str, doc_lang: &str) -> Option<String> {
    ["goods", "review", "event"].contains(&page_type).then(|| crate::parsing::get_localized_page_type(page_type, doc_lang).to_lowercase())
}

/// 라벨과 필드의 낱말을 견주어 점수표를 채웁니다.
async fn score(table: &mut LabelTable, model: &LogisModel, fields: &[(String, String, String, String)], doc_lang: &str, page_type: &str) {
    // 목록의 두 층 머리글에서 아래층이 겹치면(주문자 > 이름, 수령인 > 이름) 위층까지 읽어야 가려집니다
    let said = if table.rows.is_empty() { table.labels.clone() } else { table.phrases.clone() };
    let label_embs = embed(model, said.clone()).await;
    let section_embs = embed(model, table.sections.iter().map(|s| if s.is_empty() { " ".to_string() } else { s.clone() }).collect()).await;

    // 필드마다 두 번씩 나뉘던 낱말 임베딩을 한 묶음으로 미리 올립니다
    model.prefetch_embeddings_pinned(label_bank_prefetch_texts(fields, doc_lang, page_type)).await;
    let mut own_words: Vec<(String, Vec<String>, Vec<f32>)> = fields
        .iter()
        .map(|(name, _, _, _)| (name.clone(), label_phrase_bank(doc_lang, page_type, name)))
        .filter(|(_, (words, _))| !words.is_empty())
        .map(|(name, (words, weights))| (name, words, weights))
        .collect();
    keep_own_words(&mut own_words);
    if let (Some(kind), Some((_, words, weights))) = (kind_as_name(page_type, doc_lang), own_words.iter_mut().find(|(name, _, _)| name == NAME)) {
        words.push(kind);
        weights.push(1.0);
    }
    let first_words: Vec<String> = own_words.iter().map(|(_, words, _)| words[0].to_lowercase()).collect();
    let elsewhere = words_of_other_kinds(page_type, doc_lang, fields);
    // 제 필드의 낱말이기도 하면 남의 이름이 아닙니다. 점수에는 무게가 있어 글자로 견줍니다 (배송의 "Items" 는 0.95)
    let own: std::collections::HashSet<String> = fields.iter().flat_map(|(name, _, _, _)| label_phrase_bank(doc_lang, page_type, name).0).map(|word| word.trim().to_lowercase()).collect();
    table.foreign = table.labels.iter().map(|label| label.trim().to_lowercase()).map(|label| elsewhere.contains(&label) && !own.contains(&label)).collect();
    let mut banks = Vec::with_capacity(own_words.len());
    for (name, words, weights) in own_words {
        let not_words = prejudice_phrase_bank(doc_lang, page_type, &name);
        banks.push((name, embed(model, words.clone()).await, weights, embed(model, not_words.clone()).await, not_words, words));
    }
    let word_embs: Vec<Vec<Vec<f32>>> = banks.iter().map(|b| b.1.clone()).collect();
    for (f, (name, words, weights, not_embs, not_words, texts)) in banks.into_iter().enumerate() {
        // 다른 필드보다 자기 자신을 더 잘 설명하는 말은 "그 필드가 아니라는 말" 의 자격이 없습니다
        let poisoned = self_poisoned_prejudice_mask(&words, &not_embs, &word_embs, f);
        let dropped: Vec<&String> = not_words.iter().zip(&poisoned).filter(|(_, p)| **p).map(|(word, _)| word).collect();
        table.notes.extend(dropped.iter().take(6).map(|word| {
            format!("    🧪 [SELF-POISON DROP] '{}' 의 편견 구 '{}' 는 경쟁 필드보다 자기 자신을 더 잘 설명하므로 편견 자격을 박탈합니다.", name, word)
        }));
        let not_bank: Vec<Vec<f32>> = not_embs.iter().zip(&poisoned).filter(|(_, p)| !**p).map(|(emb, _)| emb.clone()).collect();
        table.notes.push(format!("  🏷️ [LABEL BANK] '{}' | 라벨 구 {}개 | 편견 구 {}개 (자기오염 {}개 제거)", name, words.len(), not_bank.len(), dropped.len()));

        let row = |score: &dyn Fn(usize) -> f32| (0..table.phrases.len()).map(score).collect::<Vec<f32>>();
        let own = row(&|h| if is_zero(&label_embs[h]) { ABSENT } else { known_word(weighted_max_pool_sim(&label_embs[h], &words, &weights), &texts, &said[h]) });
        let against = row(&|h| if not_bank.is_empty() || is_zero(&label_embs[h]) { 0.0 } else { max_pool_sim(&label_embs[h], &not_bank) });
        let section = row(&|h| if table.sections[h].is_empty() || is_zero(&section_embs[h]) { ABSENT } else { weighted_max_pool_sim(&section_embs[h], &words, &weights) });
        table.names.push(first_words[f].clone());
        table.fields.push(name);
        table.own.push(own);
        table.against.push(against);
        table.section.push(section);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pair(section: &str, label: &str, value: &str, all: &str, line: usize) -> DetailPair {
        DetailPair { label: label.into(), section: section.into(), value: value.into(), value_all: all.into(), primary_line: line, label_line: 0, cell_start: 0, cell_end: 0, under_header: section == "Items" }
    }

    fn cell(row: usize, col: usize, text: &str) -> GridCell {
        GridCell { row, col, rowspan: 1, colspan: 1, text: text.into(), line_indices: vec![] }
    }

    #[test]
    fn a_list_becomes_columns_with_the_values_of_all_rows() {
        let header = HeaderGrid::new(vec![cell(0, 0, "Order #"), cell(0, 1, "Total"), cell(0, 2, "Tracking #"), cell(0, 3, "Coupon"), cell(0, 4, "")]);
        let items = ["tr\n  td\n    a[href=\"/order/view?od_id=A-101\"] | A-101\n  td | $48\n  td | -\n  td\n    a[href=\"/coupon/view?cp_id=CP7\"] | Spring\n  td | Edit",
            "tr\n  td | A-102\n  td | $7\n  td\n    a[href=\"/order/view?od_id=A-1021\"] | 543189543185\n    a[href=\"/track/543189543185\"] | find", "tr\n  td(gone)\n  td | $9"].map(String::from);
        let rows: Vec<_> = items.iter().map(|item| crate::utils::pug_utils::parse_pug_grid(&item.lines().map(str::to_string).collect::<Vec<_>>())).collect();
        let found = list_columns(&header, &rows, &items, false);
        assert_eq!(found.iter().map(|c| (c.header.as_str(), c.values.join("/"), c.in_own_link)).collect::<Vec<_>>(),
            [("Order #", "A-101/A-102/$9".into(), 1), ("Total", "$48/$7/".into(), 0), ("Tracking #", "-/543189543185 find/".into(), 0), ("Coupon", "Spring//".into(), 0)], "머리글 없는 칸은 열이 아니고, 번호의 앞부분은 그 번호가 아니다");
        assert_eq!(found.iter().map(|c| c.leads_to()).collect::<Vec<_>>(), [None, None, None, Some("coupon")], "줄의 절반 넘게 같은 곳으로 가야 연결이다");
        assert_eq!(list_columns(&HeaderGrid::default(), &rows, &[], false), []);
        assert_eq!(row_links("tr\n  td\n    a[href=\"/View?od_id=A-101\"] | A-101\n    a[href='#' class=\"b\"] | x\n  td | no link href="), "/view?od_id=a-101 #");
    }

    #[test]
    fn labels_inside_the_rows_are_the_columns() {
        let row = |id: &str, name: &str, state: &str| format!("li.card\n  div\n    span | {id}\n    span | {state}\n  dl\n    dt | Buyer\n    dd | {name}\n    dt | Qty\n    dd | 2\n  p\n    span | Sent on\n    b | {id} May");
        let items = [row("A-1", "Mina", "Paid"), row("A-2", "Juno", "Sent"), row("A-3", "Rae", "Paid")];
        let (columns, rows) = columns_from_labels(&items, &[]);
        assert_eq!(columns.iter().map(|c| (c.header.as_str(), c.values.join("/"))).collect::<Vec<_>>(), [("Buyer", "Mina/Juno/Rae".into()), ("Qty", "2/2/2".into()), ("Sent on", "A-1 May/A-2 May/A-3 May".into())], "번호 옆의 상태는 줄마다 다른 라벨이라 열이 아니다");
        for (row, item) in rows.iter().zip(&items) {
            let text = |line: &usize| item.lines().nth(*line).unwrap().rsplit('|').next().unwrap().trim().to_string();
            assert_eq!(row.column_of.iter().map(|(line, at)| (text(line), *at)).collect::<Vec<_>>()[1], ("2".into(), 1));
            assert_eq!(row.label_lines.iter().map(text).collect::<Vec<_>>(), ["Buyer", "Qty", "Sent on"], "값은 라벨 줄이 아니다");
        }
        assert_eq!(columns_from_labels(&["tr\n  td | A-1\n  td | Mina".into(), "tr\n  td | A-2\n  td | Juno".into()], &[]).0, []);
    }

    #[test]
    fn the_column_with_the_number_of_every_row_is_the_id() {
        let column = |header: &str, values: &[&str], in_own_link: usize| ListColumn { header: header.into(), values: values.iter().map(|v| v.to_string()).collect(), in_own_link, ..Default::default() };
        let list = |tracking_links: usize| columns_of_list(&[column("Order > No.", &["A-1", "A-2", "A-3"], 3), column("Customer > Name", &["", "Mina", "Juno"], 0), column("Ship to > Name", &["Mina", "Mina", "Mina"], 0), column("Tracking", &["-", "543189543185", "-"], tracking_links)], "order");
        let table = list(0);
        assert_eq!((table.id_column, table.phrases.join("/"), table.values.join("/")), (Some(0), "No./Customer Name/Ship to Name/Tracking".into(), "A-1/Mina/Mina/543189543185".into()));
        assert_eq!(table.rows[3], ["543189543185"], "줄표는 값이 아니다");
        assert_eq!(list(1).id_column, None, "두 열이 저마다 제 링크를 가지면 어느 쪽인지 모른다");
        let mut parcels = column("Tracking", &["31", "32"], 2);
        parcels.leads.insert("tracking", 2);
        let numbers = [column("No.", &["A-1", "A-2"], 2), parcels];
        assert_eq!(columns_of_list(&numbers, "order").id_column, Some(0), "송장으로 가는 번호는 주문의 번호가 아니다");
    }

    #[test]
    fn half_of_the_rows_decide_what_a_column_holds() {
        let mut t = table(&["id,link", "registration_date", "quantity", "title"], &[("A-1", false), ("2026-09-29", false), ("3", false)], &[&[0.9, 0.8, 0.8], &[0.8, 0.95, 0.8], &[0.95, 0.8, 0.95], &[0.8, 0.85, 0.8]]);
        t.rows = [["A-1", "A-2"], ["2026-09-29", "undecided"], ["3", "4"]].map(|rows| rows.map(String::from).to_vec()).to_vec();
        t.id_column = Some(0);
        t.allow("goods", None);
        assert_eq!(t.allowed, [vec![true, false, false], vec![false, true, false], vec![false, false, true], vec![false, true, false]], "줄의 절반이 이름이면 이름의 열일 수 있고, 수는 이름이 아니다");
        assert_eq!(t.assign().iter().map(|a| a.map(|a| a.0)).collect::<Vec<_>>(), [Some(0), Some(1), Some(2), None]);
        let mut t = table(&["recipient_address", "recipient_name"], &[("Taylor Marsh", false)], &[&[0.95], &[0.90]]);
        t.rows = vec![vec!["Taylor Marsh".into(), "Riley Mercer Jones".into()]];
        t.allow("goods", None);
        assert_eq!(t.allowed, [[false], [true]], "이름만 놓인 열은 주소가 아니다");
        t.rows = vec![vec!["6984 Cedar Ln".into(), "Old Mill".into()]];
        t.allow("goods", None);
        assert!(t.allowed[0][0]);
    }

    /// 필드와 라벨의 점수, 라벨마다의 값으로 만든 표
    fn table(fields: &[&str], labels: &[(&str, bool)], own: &[&[f32]]) -> LabelTable {
        let of = |f: fn(&(&str, bool)) -> String| labels.iter().map(f).collect::<Vec<_>>();
        LabelTable {
            fields: fields.iter().map(|f| f.to_string()).collect(),
            phrases: of(|l| l.0.into()),
            labels: of(|l| l.0.into()),
            values: of(|l| l.0.into()),
            all_values: of(|l| l.0.into()),
            in_grid: labels.iter().map(|l| l.1).collect(),
            own: own.iter().map(|row| row.to_vec()).collect(),
            against: vec![vec![0.0; labels.len()]; fields.len()],
            ..LabelTable::default()
        }
    }

    #[test]
    fn a_label_with_the_name_of_a_field_of_another_kind_is_left_alone() {
        let fields = |kind: &str| crate::parsing::get_detail_schema_fields(kind, "", "en");
        assert!(words_of_other_kinds("tracking", "en", &fields("tracking")).contains("discount"), "배송에는 할인의 자리가 없다");
        assert!(["event", "order"].iter().all(|kind| words_of_other_kinds(kind, "en", &fields(kind)).is_empty()), "이벤트와 주문에는 있다");
        let mut t = table(&["shipping_fee", "amount"], &[("$2.00", false), ("$48.00", false)], &[&[0.90, 0.80], &[0.85, 0.95]]);
        t.allow("order", None);
        assert_eq!(t.assign()[0].map(|a| a.0), Some(0));
        t.foreign = vec![true, true];
        t.own[1][1] = 1.0;
        t.allow("order", None);
        assert_eq!(t.assign().iter().map(|a| a.map(|a| a.0)).collect::<Vec<_>>(), [None, Some(1)], "제 필드의 낱말이기도 하면 제 것이다");
    }

    #[test]
    fn the_name_of_the_kind_is_the_label_of_the_name() {
        let names: Vec<_> = ["en", "de", "ko", "cs"].iter().map(|lang| kind_as_name("review", lang).unwrap()).collect();
        assert_eq!(names, ["review", "bewertung", "리뷰", "recenze"]);
        assert_eq!((kind_as_name("coupon", "en"), kind_as_name("tracking", "en")), (None, None));
    }

    #[test]
    fn the_only_price_is_the_price() {
        let taken = |t: &LabelTable| t.assign().iter().map(|a| a.map(|a| a.0)).collect::<Vec<_>>();
        let mut t = table(&["sale_price", "compare_at_price", "quantity"], &[("$12.60", false), ("7", false)], &[&[0.900, 0.80], &[0.905, 0.80], &[0.80, 0.95]]);
        t.allow("goods", None);
        assert_eq!(taken(&t), [Some(0), None, Some(1)], "어느 가격인지 말하지 않으면 판매가다");
        let mut t = table(&["sale_price", "compare_at_price", "quantity"], &[("$12.60", false), ("7", false)], &[&[0.88, 0.80], &[0.94, 0.80], &[0.80, 0.95]]);
        t.allow("goods", None);
        assert_eq!(taken(&t), [None, Some(0), Some(1)], "정가라고 적혀 있으면 하나뿐이어도 정가다");
        let mut t = table(&["sale_price", "supply_price", "compare_at_price"], &[("12.60", false), ("15.00", false)], &[&[0.930, 0.90], &[0.932, 0.89], &[0.90, 0.99]]);
        t.allow("goods", None);
        assert_eq!(taken(&t), [Some(0), None, Some(1)], "원가라고 말하지 않는 가격은 판매가다");
        let mut t = table(&["sale_price", "compare_at_price", "quantity"], &[("$12.60", false), ("7", false), ("$15.00", false)], &[&[0.95, 0.80, 0.88], &[0.90, 0.80, 0.94], &[0.80, 0.95, 0.80]]);
        t.allow("goods", None);
        assert_eq!(taken(&t), [Some(0), Some(2), Some(1)], "둘 다 있으면 저마다 제 것이다");
        // 똑같이 닮은 본 필드와 곁 필드는 다투지 않는다: "설명" 하나는 짧은 설명이 아니라 설명이다
        let mut t = table(&["short_description", "description", "color"], &[("Keeps drinks warm", false), ("Blue", false)], &[&[0.931, 0.80], &[0.930, 0.80], &[0.80, 0.95]]);
        t.allow("goods", None);
        assert_eq!(taken(&t), [None, Some(0), Some(1)]);
        let mut t = table(&["tax_code", "code"], &[("HP-OUT-102", false)], &[&[0.92], &[0.88]]);
        t.allow("goods", None);
        assert_eq!(taken(&t), [None, Some(0)], "내부 코드는 세금 코드가 아니라 코드다");
        t.own[0][0] = 1.0;
        assert_eq!(taken(&t), [Some(0), None], "세금 코드라고 적혀 있으면 세금 코드다");
    }

    #[test]
    fn a_column_that_leads_to_another_record_is_no_field_of_this_one() {
        let labels = [("A-1", false), ("Kettle", false), ("Spring coupon", false), ("Mina", false)];
        let mut t = table(&["id,link", "goods", "card", "sender_name"], &labels, &[&[0.9, 0.8, 0.8, 0.8], &[0.8, 0.95, 0.85, 0.8], &[0.8, 0.8, 0.92, 0.8], &[0.8, 0.8, 0.8, 0.95]]);
        t.leads = vec![Some("order"), Some("goods"), Some("coupon"), None];
        t.allow("order", Some("a-1"));
        assert_eq!(t.assign().iter().map(|a| a.map(|a| a.0)).collect::<Vec<_>>(), [Some(0), Some(1), None, Some(3)], "쿠폰으로 가는 칸은 카드가 아니라 연결이다");
        t.allow("review", None);
        assert_eq!(t.allowed.iter().map(|row| row[1]).collect::<Vec<_>>(), [false, true, false, false]);
    }

    #[test]
    fn a_column_of_stars_is_a_rating() {
        let stars = ListColumn { header: "Rating".into(), values: ["★★★★☆", "★★☆☆☆", "-"].map(String::from).to_vec(), ..Default::default() };
        let table = columns_of_list(&[stars], "review");
        assert_eq!(table.rows[0], ["★★★★☆", "★★☆☆☆"], "줄표는 값이 아니지만 별은 값이다");
        assert_eq!(["rating", "title", "goods"].map(|field| table.fits(field, 0)), [true, false, false]);
    }

    #[test]
    fn what_is_left_over_belongs_together() {
        let rows = |values: &[&[&str]]| values.iter().map(|rows| rows.iter().map(|v| v.to_string()).collect()).collect::<Vec<Vec<String>>>();
        let taken = |t: &LabelTable| t.assign().iter().map(|a| a.map(|a| a.0)).collect::<Vec<_>>();
        // 뜻으로는 어느 금액인지 모르지만 "10 %" 를 담는 필드는 할인뿐이다
        let mut t = table(&["max_order_amount", "discount", "min_order_amount", "max_discount_amount"], &[("2,05 €", false), ("13,80 €", false)], &[&[0.80, 0.85], &[0.80, 0.78], &[0.80, 0.95], &[0.80, 0.80]]);
        t.rows = rows(&[&["2,05 €", "10 %", "3,45 €"], &["13,80 €", "20,70 €", "27,60 €"]]);
        t.allow("coupon", None);
        assert_eq!(taken(&t), [None, Some(0), Some(1), None]);
        // 이벤트의 이름은 어느 열엔가 있다. 이름에 가장 가까운 남은 열이 둘이면 모른다
        let own: [&[f32]; 3] = [&[0.80, 0.80, 0.80], &[0.78, 0.95, 0.80], &[0.79, 0.80, 0.95]];
        let mut t = table(&["title", "status", "type"], &[("Spring walk", false), ("Ended", false), ("Draw", false)], &own);
        t.rows = rows(&[&["Spring walk", "Harvest gifts"], &["Ended", "Live"], &["Draw", "Stamp card"]]);
        assert!(!LabelTable { rows: vec![vec![]], ..t.clone() }.fits("title", 0), "값이 하나도 없는 열은 아무것도 아니다");
        t.against = vec![vec![0.90, 0.0, 0.0], vec![0.95, 0.0, 0.0], vec![0.95, 0.0, 0.0]]; // "Campaign" 은 어느 필드의 말도 아니라고 적혀 있다
        t.named = true;
        t.allow("event", None);
        assert_eq!(taken(&t), [Some(0), Some(1), Some(2)]);
        t.named = false;
        assert_eq!(taken(&t), [None, Some(1), Some(2)]);
        // 지역 제한이 조금 더 가깝더라도 둘 다 닮지 않은 열이면 이름이다. 정말 닮은 필드가 있으면 그 필드의 것이다
        let mut t = table(&["title", "status", "region_restrictions"], &[("Passeio", false), ("Ended", false)], &[&[0.80, 0.80], &[0.78, 0.95], &[0.82, 0.79]]);
        t.rows = rows(&[&["Passeio", "Vindima"], &["Ended", "Live"]]);
        (t.against, t.named) = (vec![vec![0.95, 0.0]; 3], true);
        t.allow("event", None);
        assert_eq!(taken(&t), [Some(0), Some(1), None]);
        t.against = vec![vec![0.0; 2]; 3];
        assert_eq!(taken(&t), [None, Some(1), Some(0)]);
    }

    #[test]
    fn the_name_of_a_field_is_no_word_of_another() {
        let bank = |field: &str, words: &[&str]| (field.to_string(), words.iter().map(|w| w.to_string()).collect::<Vec<_>>(), (0..words.len()).map(|n| n as f32).collect::<Vec<_>>());
        let mut banks = [bank("registration_date", &["Order date", "Payment date", "Date"]), bank("payment_date", &["Payment date", "order date", "Deposit date"]), bank("barcode", &["Barcode"]), bank("gtin", &["Barcode", "GTIN"])];
        keep_own_words(&mut banks);
        assert_eq!(banks.iter().map(|b| b.1.join("/")).collect::<Vec<_>>(), ["Order date/Date", "Payment date/Deposit date", "Barcode", "Barcode/GTIN"]);
        assert_eq!(banks[0].2, [0.0, 2.0], "무게도 제 낱말을 따라간다");
    }

    #[test]
    fn the_number_of_the_record_is_nobody_elses() {
        let mut t = table(&["id,link", "title", "code"], &[("CZ10074", false), ("Steel kettle", false), ("CZ-PET-102", false)], &[&[0.80, 0.80, 0.90], &[0.95, 0.90, 0.80], &[0.93, 0.80, 0.90]]);
        t.allow("goods", Some("cz10074"));
        assert_eq!(t.allowed[0], [true, false, false], "번호 칸은 기록 번호의 것이고, 기록 번호는 다른 칸을 갖지 않는다");
        assert_eq!(t.assign().iter().map(|a| a.map(|a| a.0)).collect::<Vec<_>>(), [Some(0), Some(1), Some(2)]);
        t.allow("goods", None);
        assert!(t.allowed[1][0], "번호를 모르면 막지 않는다");
        assert_eq!(t.allowed[0], [true, false, true], "이름은 번호가 될 수 없다");
        t.allow("goods", Some("7001"));
        assert_eq!(t.allowed[0], [false, false, false], "아는 번호가 화면에 없으면 다른 번호가 대신하지 않는다");
    }

    #[test]
    fn what_two_free_fields_want_alike_is_left_open() {
        let own: [&[f32]; 3] = [&[0.930, 0.80], &[0.929, 0.80], &[0.80, 0.95]];
        let mut t = table(&["bundle_shipping", "shipping_method", "title"], &[("Courier", false), ("Kettle", false)], &own);
        t.allow("goods", None);
        assert_eq!(t.assign().iter().map(|a| a.map(|a| a.0)).collect::<Vec<_>>(), [None, None, Some(1)]);
        t.names = ["delivery", "delivery", "name"].map(String::from).to_vec();
        assert_eq!(t.assign()[0].map(|a| a.0), Some(0), "뜻이 같은 두 필드는 다투지 않는다");
    }

    #[test]
    fn a_field_seldom_shown_has_to_be_clearly_meant() {
        let own: [&[f32]; 3] = [&[0.94, 0.78, 0.80], &[0.93, 0.78, 0.80], &[0.80, 0.84, 0.95]];
        let mut t = table(&["low_stock_threshold", "quantity", "brand_name"], &[("35", false), ("7", false), ("Oslo", false)], &own);
        t.allow("goods", None);
        let taken = |t: &LabelTable| t.assign().iter().map(|a| a.map(|a| a.0)).collect::<Vec<_>>();
        t.rare = vec![true, false, true];
        assert_eq!(taken(&t), [None, Some(0), Some(2)], "재고는 수량이고, 브랜드는 드물어도 뚜렷하다");
        t.rare = vec![false, true, true];
        assert_eq!(taken(&t)[0], Some(0));
    }

    #[test]
    fn a_table_inside_the_record_fills_only_what_a_list_can_fill() {
        let labels = [("Mina", false), ("Oslo Road 5", false), ("48", false), ("Kettle", true), ("35", true)];
        let own: [&[f32]; 3] = [&[0.8, 0.8, 0.84, 0.8, 0.9], &[0.8, 0.8, 0.8, 0.9, 0.8], &[0.9, 0.8, 0.8, 0.85, 0.8]];
        let mut t = table(&["amount", "goods", "recipient_name"], &labels, &own);
        t.allow("goods", None);
        assert_eq!(t.assign().iter().map(|a| a.map(|a| a.0)).collect::<Vec<_>>(), [Some(2), Some(3), Some(0)]);
        // 머리글 있는 표뿐이면 그것이 기록이다
        let mut t = table(&["amount", "goods", "recipient_name"], &labels.map(|(value, _)| (value, true)), &own);
        t.allow("goods", None);
        assert_eq!(t.assign()[0].map(|a| a.0), Some(4));
    }

    #[test]
    fn a_word_of_the_field_beats_one_that_only_sounds_like_it() {
        let words = ["Dispatch date", "Shipped on"].map(String::from);
        assert_eq!(known_word(0.92, &words, " shipped on "), SAME_ALIAS);
        assert_eq!((known_word(1.0, &words, "Dispatch date"), known_word(0.93, &words, "Shipped")), (1.0, 0.93));
        let mut t = table(&["shipping_date", "delivered_at"], &[("Shipped on", false), ("Status", false)], &[&[known_word(0.92, &words, "Shipped on"), 0.80], &[0.92, 0.80]]);
        t.values = vec!["2026-05-11".into(), "In transit".into()];
        t.allow("tracking", None);
        assert_eq!(t.assign()[0].map(|a| a.0), Some(0));
        assert!(SAME_ALIAS < SAME_WORD, "덧붙인 낱말은 필드의 이름이 아니다");
    }

    #[test]
    fn a_label_that_names_a_field_goes_to_no_other() {
        let mut t = table(&["shipping_fee", "shipping_method"], &[("free above 50", false), ("Courier", false)], &[&[1.0, 0.8], &[0.93, 0.92]]);
        t.allow("goods", None);
        assert_eq!(t.assign().iter().map(|a| a.map(|a| a.0)).collect::<Vec<_>>(), [None, Some(1)]);
    }

    #[test]
    fn two_fields_with_the_same_word_share_the_value() {
        let mut t = table(&["barcode", "gtin", "mpn"], &[("8842165994437", false), ("PE5451002", false)], &[&[1.0, 0.85], &[1.0, 0.85], &[0.9, 1.0]]);
        t.allow("goods", None);
        assert_eq!(t.assign().iter().map(|a| a.map(|a| a.0)).collect::<Vec<_>>(), [Some(0), Some(0), Some(1)]);
    }

    #[test]
    fn the_same_label_in_two_sections_makes_two_columns() {
        let pairs = [pair("Order", "Name", "Mina", "Mina", 1), pair("Order", "Total", "48", "48", 2), pair("Items", "Name", "Kettle", "Kettle", 3), pair("Items", "Name", "Mug", "Mug blue", 4), pair("", "Note", "gone", "gone", 9)];
        let table = columns(&pairs, &["x"; 9]);
        assert_eq!(table.phrases, ["Order Name", "Total", "Items Name", "Note"]);
        assert_eq!(table.labels, ["Name", "Total", "Name", "Note"]);
        assert_eq!(table.sections, ["Order", "Order", "Items", ""]);
        assert_eq!(table.column_of, [0, 1, 2, 2, 3]);
        assert_eq!(table.in_grid, [false, false, true, false]);
        assert_eq!(table.values, ["Mina", "48", "Kettle", ""], "첫 값이 대표이고, 지워진 줄의 값은 쓰지 않는다");
        assert_eq!(table.all_values, ["Mina", "48", "Kettle Mug blue", ""]);
    }
}
