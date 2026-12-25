//! 값의 생김새가 필드와 함께할 수 있는지. 뜻을 견주기 전에, 라벨이 아무리 가까워도 안 되는 짝을 가립니다.
//! `€ 2,05` 는 배송 기간이 아니고, `6.8kg` 은 너비가 아니며, 날짜는 은행 이름이 아닙니다.
use logis_schema::canonical::{kind_of, rating_of, says_yes_or_no, CanonKind};

use super::ai_utils::{detect_field_format, enum_value_reject, field_value_matches, has_currency_signal, has_date_shape, is_capital_word, is_quantity, value_matches_format, FieldFormat};

/// 이보다 긴 글에 든 날짜는 글의 일부이지 값이 아닙니다 (글자 수)
const DATE_VALUE_MAX_CHARS: usize = 30;

/// 점으로 줄여 쓴 아랍 화폐 (사우디 · 아랍에미리트 · 이집트 · 쿠웨이트 · 카타르 · 바레인 · 오만 · 요르단)
const ARAB_CURRENCIES: [&str; 8] = ["ر.س", "د.إ", "ج.م", "د.ك", "ر.ق", "د.ب", "ر.ع", "د.أ"];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Measure {
    Money,
    Mass,
    Size,
    /// `10%`
    Share,
    /// 단위 없는 수
    Plain,
    /// 그 밖의 단위: `4 days`
    Other,
}

/// 수와 단위로 된 값이 무엇의 양인지. 그런 값이 아니면 `None`
fn measure_of(value: &str) -> Option<Measure> {
    if !is_quantity(value) {
        return None;
    }
    if has_currency_signal(value) || ARAB_CURRENCIES.iter().any(|c| value.contains(c)) {
        return Some(Measure::Money);
    }
    if value.contains(['%', '٪']) {
        return Some(Measure::Share);
    }
    let unit: String = value.chars().filter(|c| c.is_alphabetic()).collect::<String>().to_lowercase();
    Some(match unit.as_str() {
        "" => Measure::Plain,
        "kg" | "g" | "mg" | "lb" | "lbs" | "oz" => Measure::Mass,
        "cm" | "mm" | "m" | "in" | "inch" | "inches" | "ft" => Measure::Size,
        _ => Measure::Other,
    })
}

/// `10%` 같은 몫인가. 몫을 담는 필드는 [`holds_share`] 뿐입니다
pub fn is_share(value: &str) -> bool {
    measure_of(value.trim()) == Some(Measure::Share)
}

/// 할인율, 세율처럼 몫을 담을 수 있는 필드인가. 이름이 금액이라고 말하면(`max_discount_amount`) 아닙니다
pub fn holds_share(field: &str) -> bool {
    ["discount", "rate", "percent", "tax"].iter().any(|word| field.contains(word)) && !field.contains("amount")
}

/// 전화번호로 볼 수 없는 숫자 묶음: `20260513-100106` · `543189543185`. 나라 번호나 0 으로 시작하면 전화번호일 수 있습니다
fn is_no_phone(value: &str) -> bool {
    let groups: Vec<usize> = value.split(|c: char| !c.is_ascii_digit()).map(str::len).filter(|n| *n > 0).collect();
    !value.starts_with(['+', '0', '(']) && (groups.iter().sum::<usize>() > 11 || groups.len() > 1 && groups.iter().any(|n| *n > 5))
}

/// 줄표로 이은 긴 숫자(`20260923-100053`)는 번호이지 양이 아닙니다. `2-3 days` 는 양의 범위입니다
fn is_joined_code(value: &str) -> bool {
    let groups: Vec<&str> = value.split(['-', '_', '/']).collect();
    groups.len() > 1 && groups.iter().all(|g| !g.is_empty() && g.bytes().all(|b| b.is_ascii_digit())) && groups.iter().any(|g| g.len() > 4)
}

/// 필드가 받는 양. 이름이 양을 말하지 않으면 `None`
fn measure_in(field: &str) -> Option<Measure> {
    let has = |words: &[&str]| words.iter().any(|w| field.contains(w));
    if has(&["price", "amount", "fee", "cost", "charge", "discount", "total"]) {
        Some(Measure::Money)
    } else if has(&["weight"]) {
        Some(Measure::Mass)
    } else if has(&["width", "height", "length", "depth"]) {
        Some(Measure::Size)
    } else {
        None
    }
}

/// `field` 의 값이 `value` 일 수 있는가
pub fn value_fits_field(field: &str, value: &str) -> bool {
    let (field, v) = (field.to_lowercase(), value.trim());
    if field == "rating" {
        return rating_of(v).is_some();
    }
    if !v.chars().any(char::is_alphanumeric) {
        return false; // 빈칸, 줄표, 별점(★★★★)
    }
    if kind_of(&field) == CanonKind::Boolean {
        return says_yes_or_no(v);
    }
    let format = detect_field_format(&field);
    let shaped = match format {
        FieldFormat::Synthesis => return true,
        FieldFormat::Enum => enum_value_reject(&field, v).is_none() && value_matches_format(format, v),
        // 파일 이름만 적은 그림(`mug.jpg`)도 주소입니다. 어디에 있는 파일인지는 페이지에서 찾습니다
        FieldFormat::Link => value_matches_format(format, v) || v.split_whitespace().all(|w| w.rsplit_once('.').map_or(false, |(name, ext)| !name.is_empty() && (2..=5).contains(&ext.len()) && ext.bytes().all(|b| b.is_ascii_alphanumeric()))),
        FieldFormat::Identifier => field_value_matches(&field, format, v) || is_capital_word(v),
        _ => field_value_matches(&field, format, v),
    };
    if !shaped {
        return false;
    }
    if format != FieldFormat::Date && v.chars().count() <= DATE_VALUE_MAX_CHARS && has_date_shape(v) {
        return false;
    }
    if format == FieldFormat::Phone && is_no_phone(v) || format == FieldFormat::Numeric && is_joined_code(v) {
        return false;
    }
    // `01-08-2026` 도 0 으로 시작하는 숫자 묶음이지만 전화번호가 아니라 날짜입니다
    if v.starts_with(['+', '0']) && value_matches_format(FieldFormat::Phone, v) && !v.contains(['.', ',']) && !has_date_shape(v) {
        return matches!(format, FieldFormat::Phone | FieldFormat::TrackingCode | FieldFormat::Identifier);
    }
    match (measure_of(v), measure_in(&field)) {
        (None, _) => true,
        (Some(_), _) if format == FieldFormat::Enum => false, // 은행, 카드, 상태는 수가 아닙니다
        (Some(Measure::Plain), _) => true,
        (Some(Measure::Share), _) => holds_share(&field),
        (Some(Measure::Other), wanted) => format != FieldFormat::Numeric || wanted.is_none(),
        (Some(found), wanted) => wanted == Some(found),
    }
}

#[cfg(test)]
mod tests {
    use super::value_fits_field;

    #[test]
    fn a_value_goes_with_the_fields_of_its_kind() {
        for (field, value) in [
            ("sale_price", "€ 12,60"), ("shipping_fee", "0 Kč"), ("amount", "297,540원"), ("discount", "10%"), ("discount", "SAR 35.00"), ("quantity", "42"), ("quantity", "3 pcs"),
            ("shipping_duration", "4 days"), ("shipping_duration", "3"), ("weight", "6.8kg"), ("width", "9cm"), ("length", "38"), ("barcode", "8842165994437"), ("code", "DE-COL-104"),
            ("payment_date", "03.10.2026 12:25"), ("sender_phone", "+49 40 5550 1842"), ("bank", "Kadebank"), ("title", "Steel kettle 1.5 l"), ("main_image_url", "mug.jpg"),
            ("code", "CLWELCOME"), ("expired_at", "01-08-2026"), ("registration_date", "07-04-2026"), ("tax_included", "부가세 포함"), ("new_customer_only", "Nein"), ("first_purchase_only", "Y"), ("amount", "1 260 Kč"), ("amount", "12 345,50 €"), ("shipping_fee", "8.20 ر.س"), ("sender_phone", "010-8850-5046"), ("sender_phone", "212-555-0187"), ("tracking_number", "543189543185"),
            ("description", "Keeps warm for 12 hours. Tested on 2026-03-01 by our own laboratory."), ("conversion_insight", "anything"),
            ("rating", "★★★★☆"), ("rating", "4.5"), ("rating", "4,5 von 5"), ("rating", "4점"), ("rating", "9 / 10"), ("delivered_at", "2026-05-11 18:20"), ("discount", "33,060원"),
        ] {
            assert!(value_fits_field(field, value), "{field} {value}");
        }
    }

    #[test]
    fn stars_and_numbers_say_the_same_rating() {
        for (text, rating) in [("★★★★☆", 4.0), ("⭐⭐⭐", 3.0), ("★★★½", 3.5), ("4.5", 4.5), ("4,5 von 5", 4.5), ("4.0 / 5", 4.0), ("5점", 5.0), ("٤", 4.0)] {
            assert_eq!(super::rating_of(text), Some(rating), "{text}");
        }
        for text in ["☆", "-", "", "$4.50", "2026-04-01", "HP10037", "4 of 120", "12", "very good", "1 2 3"] {
            assert_eq!(super::rating_of(text), None, "{text}");
        }
    }

    #[test]
    fn a_value_does_not_go_with_other_kinds() {
        for (field, value) in [
            ("rating", "$4.50"), ("rating", "2026-04-01"), ("rating", "HP10037"), ("title", "★★★★"),
            ("shipping_duration", "€ 2,05"), ("quantity", "174,42 €"), ("width", "6.8kg"), ("weight", "53cm"), ("weight", "€ 7,92"), ("sale_price", "4 days"), ("amount", "53cm"),
            ("payment_method", "02-05-2026 06:26"), ("bank", "35,900원"), ("card", "26.07.2026 13:55"), ("color", "2026-08-05"), ("quantity", "+420 222 555 014"), ("title", ""),
            ("code", "Autumn"), ("code", "First order welcome"), ("max_discount_amount", "15%"), ("new_customer_only", "Passeio de primavera"), ("tax_included", "FRCO1002"), ("main_image_url", "Kestrel Lane"), ("registration_date", "42"),
            ("bank", "1 260 Kč"), ("card", "9.18 ر.س"), ("shipping_duration", "0.00 ر.س"), ("quantity", "10%"), ("min_order_amount", "5%"), ("status", "★★★★"), ("sender_phone", "20260513-100106"),
            ("sender_phone", "543189543185"), ("title", "-"), ("shipping_fee", "20260923-100053"), ("shipping_duration", "20260923-100053"),
        ] {
            assert!(!value_fits_field(field, value), "{field} {value}");
        }
    }
}
