//! Strict pre-G3 logistics identifier validation & deterministic OCR repair.
//!
//! Covers ISO 6346 shipping containers (mod-11 weighted sum + check digit),
//! IATA Master Air Waybill (3-digit prefix + 7-digit serial + mod-7 check digit),
//! UN/LOCODE port/location codes (ISO-2 country + 3 alphanumeric), and HSK-10 tariff codes.

use serde::{Deserialize, Serialize};

/// Supported logistics code schemes for pre-G3 deterministic normalization.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TradeCodeScheme {
    Iso6346Container,
    IataMawb,
    UnLocode,
    Hsk10,
    KrBrn,
    Nsn13,
    KrCargMtNo,
    KrCustomsDeclNo,
    Gs1Sscc18,
}

/// Deterministic outcome of strict logistics code validation and OCR repair.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "outcome", rename_all = "snake_case")]
pub enum CodeRepairOutcome {
    Clean(String),
    Repaired {
        raw: String,
        repaired: String,
        checksum_verified: bool,
    },
    Rejected {
        raw: String,
        reason: &'static str,
    },
}

impl CodeRepairOutcome {
    pub fn accepted_value(&self) -> Option<&str> {
        match self {
            Self::Clean(v) => Some(v.as_str()),
            Self::Repaired {
                repaired,
                checksum_verified: true,
                ..
            } => Some(repaired.as_str()),
            _ => None,
        }
    }

    pub fn is_valid(&self) -> bool {
        self.accepted_value().is_some()
    }
}

fn ocr_to_digit(c: char) -> char {
    match c.to_ascii_uppercase() {
        'O' | 'Q' | 'D' => '0',
        'I' | 'L' => '1',
        'Z' => '2',
        'A' => '4',
        'S' => '5',
        'G' => '6',
        'T' => '7',
        'B' => '8',
        other => other,
    }
}

fn ocr_to_alpha(c: char) -> char {
    match c.to_ascii_uppercase() {
        '0' => 'O',
        '1' => 'I',
        '2' => 'Z',
        '4' => 'A',
        '5' => 'S',
        '6' => 'G',
        '8' => 'B',
        other => other,
    }
}

/// ISO 6346 letter numerical value (skipping multiples of 11: 11, 22, 33).
fn iso6346_char_val(c: char) -> Option<u32> {
    if let Some(d) = c.to_digit(10) {
        return Some(d);
    }
    let idx = (c as u32).checked_sub('A' as u32)?;
    if idx >= 26 {
        return None;
    }
    const TABLE: [u32; 26] = [
        10, 12, 13, 14, 15, 16, 17, 18, 19, 20, // A..J (skips 11)
        21, 23, 24, 25, 26, 27, 28, 29, 30, 31, // K..T (skips 22)
        32, 34, 35, 36, 37, 38, // U..Z (skips 33)
    ];
    Some(TABLE[idx as usize])
}

/// Computes ISO 6346 check digit across the first 10 characters (4 owner/cat + 6 serial).
pub fn iso6346_check_digit(first_ten: &str) -> Option<u32> {
    if first_ten.chars().count() != 10 {
        return None;
    }
    let mut sum = 0u32;
    for (i, ch) in first_ten.chars().enumerate() {
        let v = iso6346_char_val(ch)?;
        sum += v * (1u32 << i);
    }
    Some((sum % 11) % 10)
}

fn repair_iso6346(raw: &str) -> CodeRepairOutcome {
    let trimmed = raw.trim();
    let stripped: String = trimmed
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '?')
        .collect::<String>()
        .to_ascii_uppercase();
    if stripped.len() != 11 {
        return CodeRepairOutcome::Rejected {
            raw: trimmed.to_string(),
            reason: "ISO 6346 container must have 11 characters (4 letters + 7 digits)",
        };
    }
    let chars: Vec<char> = stripped.chars().collect();
    let mut fixed = [0 as char; 11];
    for i in 0..4 {
        let c = ocr_to_alpha(chars[i]);
        if !c.is_ascii_alphabetic() {
            return CodeRepairOutcome::Rejected {
                raw: trimmed.to_string(),
                reason: "ISO 6346 owner/category prefix must be 4 ASCII letters",
            };
        }
        fixed[i] = c;
    }
    if !matches!(fixed[3], 'U' | 'J' | 'Z' | 'R') {
        return CodeRepairOutcome::Rejected {
            raw: trimmed.to_string(),
            reason: "ISO 6346 4th equipment category letter must be U, J, Z, or R",
        };
    }
    for i in 4..10 {
        let c = ocr_to_digit(chars[i]);
        if !c.is_ascii_digit() {
            return CodeRepairOutcome::Rejected {
                raw: trimmed.to_string(),
                reason: "ISO 6346 serial digits 5..10 must be numeric",
            };
        }
        fixed[i] = c;
    }
    let first_ten: String = fixed[..10].iter().collect();
    let Some(expected_cd) = iso6346_check_digit(&first_ten) else {
        return CodeRepairOutcome::Rejected {
            raw: trimmed.to_string(),
            reason: "failed ISO 6346 check digit calculation",
        };
    };
    let last_char = chars[10];
    if last_char == '?' {
        fixed[10] = char::from_digit(expected_cd, 10).unwrap();
        let repaired: String = fixed.iter().collect();
        return CodeRepairOutcome::Repaired {
            raw: trimmed.to_string(),
            repaired,
            checksum_verified: true,
        };
    }
    let repaired_last = ocr_to_digit(last_char);
    let Some(actual_cd) = repaired_last.to_digit(10) else {
        return CodeRepairOutcome::Rejected {
            raw: trimmed.to_string(),
            reason: "ISO 6346 check digit is non-numeric",
        };
    };
    fixed[10] = repaired_last;
    let candidate: String = fixed.iter().collect();
    if actual_cd != expected_cd {
        return CodeRepairOutcome::Rejected {
            raw: trimmed.to_string(),
            reason: "ISO 6346 check digit mismatch",
        };
    }
    if candidate == stripped && stripped == trimmed.to_ascii_uppercase() {
        CodeRepairOutcome::Clean(candidate)
    } else {
        CodeRepairOutcome::Repaired {
            raw: trimmed.to_string(),
            repaired: candidate,
            checksum_verified: true,
        }
    }
}

fn repair_iata_mawb(raw: &str) -> CodeRepairOutcome {
    let trimmed = raw.trim();
    let mapped: String = trimmed
        .chars()
        .filter(|c| !c.is_ascii_whitespace() && *c != '-' && *c != '/')
        .map(ocr_to_digit)
        .collect();
    if mapped.len() != 11 || !mapped.chars().all(|c| c.is_ascii_digit()) {
        return CodeRepairOutcome::Rejected {
            raw: trimmed.to_string(),
            reason: "IATA MAWB must contain 3 airline prefix + 8 serial digits",
        };
    }
    let prefix = &mapped[0..3];
    let serial7 = &mapped[3..10];
    let check = mapped.as_bytes()[10] - b'0';
    let Ok(serial_num) = serial7.parse::<u64>() else {
        return CodeRepairOutcome::Rejected {
            raw: trimmed.to_string(),
            reason: "invalid IATA MAWB serial",
        };
    };
    if (serial_num % 7) as u8 != check {
        return CodeRepairOutcome::Rejected {
            raw: trimmed.to_string(),
            reason: "IATA MAWB mod-7 check digit mismatch",
        };
    }
    let canonical = format!("{}-{}{}", prefix, serial7, check);
    if canonical == trimmed {
        CodeRepairOutcome::Clean(canonical)
    } else {
        CodeRepairOutcome::Repaired {
            raw: trimmed.to_string(),
            repaired: canonical,
            checksum_verified: true,
        }
    }
}

fn repair_unlocode(raw: &str) -> CodeRepairOutcome {
    let trimmed = raw.trim();
    let compact: String = trimmed
        .chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .collect::<String>()
        .to_ascii_uppercase();
    if compact.len() != 5 {
        return CodeRepairOutcome::Rejected {
            raw: trimmed.to_string(),
            reason: "UN/LOCODE must be 5 characters (CC + LLL)",
        };
    }
    let chars: Vec<char> = compact.chars().collect();
    if !chars[0].is_ascii_alphabetic()
        || !chars[1].is_ascii_alphabetic()
        || !chars[2..].iter().all(|c| c.is_ascii_alphanumeric())
    {
        return CodeRepairOutcome::Rejected {
            raw: trimmed.to_string(),
            reason: "UN/LOCODE must start with 2 ISO letters followed by 3 alphanumerics",
        };
    }
    if compact == trimmed {
        CodeRepairOutcome::Clean(compact)
    } else {
        CodeRepairOutcome::Repaired {
            raw: trimmed.to_string(),
            repaired: compact,
            checksum_verified: true,
        }
    }
}

fn repair_hsk10(raw: &str) -> CodeRepairOutcome {
    let trimmed = raw.trim();
    let digits: String = trimmed
        .chars()
        .filter(|c| !matches!(c, '.' | '-' | ' ' | '\t'))
        .map(ocr_to_digit)
        .collect();
    if !digits.chars().all(|c| c.is_ascii_digit()) {
        return CodeRepairOutcome::Rejected {
            raw: trimmed.to_string(),
            reason: "HS/HSK code contains non-digit characters",
        };
    }
    let canonical = match digits.len() {
        10 => format!("{}.{}-{}", &digits[0..4], &digits[4..6], &digits[6..10]),
        8 => format!("{}.{}-{}", &digits[0..4], &digits[4..6], &digits[6..8]),
        6 => format!("{}.{}", &digits[0..4], &digits[4..6]),
        _ => {
            return CodeRepairOutcome::Rejected {
                raw: trimmed.to_string(),
                reason: "HS/HSK code must be 6, 8, or 10 digits",
            };
        }
    };
    if canonical == trimmed {
        CodeRepairOutcome::Clean(canonical)
    } else {
        CodeRepairOutcome::Repaired {
            raw: trimmed.to_string(),
            repaired: canonical,
            checksum_verified: true,
        }
    }
}

/// Validates a 10-digit South Korean Business Registration Number (KR BRN, `XXX-XX-XXXXX`)
/// using the National Tax Service weighted modulo-10 checksum (`[1,3,7,1,3,7,1,3,5]`).
pub fn validate_kr_brn(raw: &str) -> CodeRepairOutcome {
    let trimmed = raw.trim();
    let cleaned: String = trimmed
        .chars()
        .filter(|c| !matches!(c, '-' | ' ' | '\t'))
        .map(ocr_to_digit)
        .collect();
    if cleaned.len() != 10 || !cleaned.chars().all(|c| c.is_ascii_digit()) {
        return CodeRepairOutcome::Rejected {
            raw: trimmed.to_string(),
            reason: "KR BRN must contain 10 ASCII digits",
        };
    }
    let d: Vec<u32> = cleaned.bytes().map(|b| (b - b'0') as u32).collect();
    if d.iter().all(|&x| x == 0) {
        return CodeRepairOutcome::Rejected {
            raw: trimmed.to_string(),
            reason: "KR BRN cannot be all zeros",
        };
    }
    const W: [u32; 9] = [1, 3, 7, 1, 3, 7, 1, 3, 5];
    let mut sum: u32 = d[..9].iter().zip(W.iter()).map(|(a, b)| a * b).sum();
    sum += (d[8] * 5) / 10;
    let expected = (10 - (sum % 10)) % 10;
    if d[9] != expected {
        return CodeRepairOutcome::Rejected {
            raw: trimmed.to_string(),
            reason: "KR BRN checksum mismatch",
        };
    }
    let canonical = format!("{}-{}-{}", &cleaned[0..3], &cleaned[3..5], &cleaned[5..10]);
    if canonical == trimmed {
        CodeRepairOutcome::Clean(canonical)
    } else {
        CodeRepairOutcome::Repaired {
            raw: trimmed.to_string(),
            repaired: canonical,
            checksum_verified: true,
        }
    }
}

/// Validates a 13-digit NATO Stock Number (`XXXX-XX-XXX-XXXX`: FSC + NCB + NIIN item number).
pub fn validate_nsn13(raw: &str) -> CodeRepairOutcome {
    let trimmed = raw.trim();
    let cleaned: String = trimmed
        .chars()
        .filter(|c| !matches!(c, '-' | ' ' | '\t' | '.'))
        .map(ocr_to_digit)
        .collect();
    if cleaned.len() != 13 || !cleaned.chars().all(|c| c.is_ascii_digit()) {
        return CodeRepairOutcome::Rejected {
            raw: trimmed.to_string(),
            reason: "NSN-13 must contain 13 ASCII digits",
        };
    }
    let first_byte = cleaned.as_bytes()[0];
    if cleaned.bytes().all(|b| b == first_byte) {
        return CodeRepairOutcome::Rejected {
            raw: trimmed.to_string(),
            reason: "NSN-13 cannot be uniform repeated digits",
        };
    }
    let canonical = format!(
        "{}-{}-{}-{}",
        &cleaned[0..4],
        &cleaned[4..6],
        &cleaned[6..9],
        &cleaned[9..13]
    );
    if canonical == trimmed {
        CodeRepairOutcome::Clean(canonical)
    } else {
        CodeRepairOutcome::Repaired {
            raw: trimmed.to_string(),
            repaired: canonical,
            checksum_verified: true,
        }
    }
}

/// Parsed components of a Korean Customs Cargo Management Number (`화물관리번호`, `cargMtNo`).
/// Structure: 11-char MRN (`YY` + 4-char carrier/agent + 4-digit seq + 1 check char)
/// + 4-digit MSN (Master Sequence No) + optional 3-4 digit HSN (House Sequence No).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KrCargMtNoParts {
    pub mrn: String,
    pub msn: String,
    pub hsn: Option<String>,
    pub master_key: String,
    pub house_key: String,
}

/// Parses a Korean Customs `cargMtNo` (15, 18, or 19 alphanumeric chars ignoring `-` and spaces).
pub fn parse_kr_carg_mt_no(raw: &str) -> Option<KrCargMtNoParts> {
    let trimmed = raw.trim();
    let compact: String = trimmed
        .chars()
        .filter(|c| !matches!(c, '-' | ' ' | '\t' | '_'))
        .collect::<String>()
        .to_ascii_uppercase();
    let len = compact.len();
    if !matches!(len, 15 | 18 | 19) || !compact.chars().all(|c| c.is_ascii_alphanumeric()) {
        return None;
    }
    let mrn = &compact[0..11];
    let msn = &compact[11..15];
    let hsn = if len > 15 { Some(&compact[15..len]) } else { None };
    // MRN: YY (2 digits) + 4 alnum (at least 1 alpha carrier/forwarder code) + 4 digits + 1 alnum
    if !mrn[0..2].chars().all(|c| c.is_ascii_digit())
        || !mrn[2..6].chars().any(|c| c.is_ascii_alphabetic())
        || !mrn[6..10].chars().all(|c| c.is_ascii_digit())
        || !msn.chars().all(|c| c.is_ascii_digit())
    {
        return None;
    }
    if let Some(h) = hsn {
        if !h.chars().all(|c| c.is_ascii_digit()) {
            return None;
        }
    }
    let master_key = format!("{mrn}{msn}");
    let house_key = match hsn {
        Some(h) => format!("{mrn}{msn}{h}"),
        None => master_key.clone(),
    };
    Some(KrCargMtNoParts {
        mrn: mrn.to_string(),
        msn: msn.to_string(),
        hsn: hsn.map(str::to_string),
        master_key,
        house_key,
    })
}

fn validate_kr_carg_mt_no(raw: &str) -> CodeRepairOutcome {
    let trimmed = raw.trim();
    match parse_kr_carg_mt_no(trimmed) {
        Some(parts) => {
            if parts.house_key == trimmed {
                CodeRepairOutcome::Clean(parts.house_key)
            } else {
                CodeRepairOutcome::Repaired {
                    raw: trimmed.to_string(),
                    repaired: parts.house_key,
                    checksum_verified: true,
                }
            }
        }
        None => CodeRepairOutcome::Rejected {
            raw: trimmed.to_string(),
            reason: "Korean cargMtNo must be 15, 18, or 19 chars (MRN-11 + MSN-4 + optional HSN-3/4)",
        },
    }
}

/// Validates Korean 14-15 char Export/Import Customs Declaration Number
/// (5-digit broker code + 2-digit year + 6-7 digit seq + optional trailing type char e.g. X/R/M).
pub fn validate_kr_customs_decl_no(raw: &str) -> CodeRepairOutcome {
    let trimmed = raw.trim();
    let compact: String = trimmed
        .chars()
        .filter(|c| !matches!(c, '-' | ' ' | '\t'))
        .collect::<String>()
        .to_ascii_uppercase();
    if !matches!(compact.len(), 14 | 15) {
        return CodeRepairOutcome::Rejected {
            raw: trimmed.to_string(),
            reason: "Korean customs declaration number must be 14 or 15 chars",
        };
    }
    let bytes = compact.as_bytes();
    if !bytes[..13].iter().all(|b| b.is_ascii_digit()) {
        return CodeRepairOutcome::Rejected {
            raw: trimmed.to_string(),
            reason: "Korean customs declaration number prefix (13 chars) must be digits",
        };
    }
    let tail_ok = bytes[13..].iter().all(|b| b.is_ascii_alphanumeric());
    if !tail_ok {
        return CodeRepairOutcome::Rejected {
            raw: trimmed.to_string(),
            reason: "Korean customs declaration trailing character must be alphanumeric",
        };
    }
    let yr: u32 = compact[5..7].parse().unwrap_or(99);
    if !(0..=99).contains(&yr) {
        return CodeRepairOutcome::Rejected {
            raw: trimmed.to_string(),
            reason: "Invalid year in Korean customs declaration number",
        };
    }
    let canonical = if compact.len() == 14 {
        format!("{}-{}-{}", &compact[0..5], &compact[5..7], &compact[7..14])
    } else {
        format!("{}-{}-{}", &compact[0..5], &compact[5..7], &compact[7..15])
    };
    if canonical == trimmed {
        CodeRepairOutcome::Clean(canonical)
    } else {
        CodeRepairOutcome::Repaired {
            raw: trimmed.to_string(),
            repaired: canonical,
            checksum_verified: true,
        }
    }
}

/// Computes GS1 standard Modulo-10 check digit (weights alternating 3, 1 from right to left).
pub fn gs1_mod10_check_digit(digits_without_check: &str) -> Option<u32> {
    if digits_without_check.is_empty() || !digits_without_check.chars().all(|c| c.is_ascii_digit()) {
        return None;
    }
    let sum: u32 = digits_without_check
        .bytes()
        .rev()
        .enumerate()
        .map(|(i, b)| {
            let d = (b - b'0') as u32;
            if i % 2 == 0 { d * 3 } else { d }
        })
        .sum();
    Some((10 - (sum % 10)) % 10)
}

/// Validates and normalizes an 18-digit GS1 SSCC-18 (Serial Shipping Container Code, AI `00`).
pub fn validate_gs1_sscc18(raw: &str) -> CodeRepairOutcome {
    let trimmed = raw.trim();
    let mut stripped: String = trimmed
        .chars()
        .filter(|c| !matches!(c, '-' | ' ' | '\t' | '(' | ')'))
        .map(ocr_to_digit)
        .collect();
    // Strip leading AI "00" if caller passed a 20-digit `(00) + 18-digit SSCC` string.
    if stripped.len() == 20 && stripped.starts_with("00") {
        stripped = stripped[2..].to_string();
    }
    if stripped.len() != 18 || !stripped.chars().all(|c| c.is_ascii_digit()) {
        return CodeRepairOutcome::Rejected {
            raw: trimmed.to_string(),
            reason: "GS1 SSCC-18 must contain 18 digits",
        };
    }
    let Some(expected) = gs1_mod10_check_digit(&stripped[..17]) else {
        return CodeRepairOutcome::Rejected {
            raw: trimmed.to_string(),
            reason: "GS1 SSCC-18 check digit calculation failed",
        };
    };
    let actual = (stripped.as_bytes()[17] - b'0') as u32;
    if actual != expected {
        return CodeRepairOutcome::Rejected {
            raw: trimmed.to_string(),
            reason: "GS1 SSCC-18 modulo-10 check digit mismatch",
        };
    }
    if stripped == trimmed {
        CodeRepairOutcome::Clean(stripped)
    } else {
        CodeRepairOutcome::Repaired {
            raw: trimmed.to_string(),
            repaired: stripped,
            checksum_verified: true,
        }
    }
}

/// Parsed fields from a GS1-128 logistics label barcode (`AI 00` SSCC-18, `AI 01` GTIN-14,
/// `AI 10` Lot/Batch, `AI 17` Expiration YYMMDD).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Gs1Label128 {
    pub sscc18: Option<String>,
    pub gtin14: Option<String>,
    pub lot_batch: Option<String>,
    pub expiry_yymmdd: Option<String>,
}

fn validate_gtin14(raw: &str) -> Option<String> {
    if raw.len() != 14 || !raw.chars().all(|c| c.is_ascii_digit()) {
        return None;
    }
    let expected = gs1_mod10_check_digit(&raw[..13])?;
    let actual = (raw.as_bytes()[13] - b'0') as u32;
    (actual == expected).then(|| raw.to_string())
}

/// Parses parenthesized `(00)...(01)...(10)...(17)...` or GS/whitespace-separated GS1-128 strings.
pub fn parse_gs1_128_label(raw: &str) -> Gs1Label128 {
    let mut out = Gs1Label128::default();
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return out;
    }

    // 1) Parenthesized AI format: `(00)1880... (01)0880... (10)LOT123 (17)271231`
    if trimmed.contains('(') {
        let mut rest = trimmed;
        while let Some(open) = rest.find('(') {
            let after_open = &rest[open + 1..];
            let Some(close) = after_open.find(')') else { break };
            let ai = after_open[..close].trim();
            let val_start = &after_open[close + 1..];
            let next_open = val_start.find('(').unwrap_or(val_start.len());
            let val = val_start[..next_open].trim().trim_matches('\u{001D}');
            match ai {
                "00" => {
                    if let Some(v) = validate_gs1_sscc18(val).accepted_value() {
                        out.sscc18 = Some(v.to_string());
                    }
                }
                "01" => {
                    let digits: String = val.chars().filter(|c| c.is_ascii_digit()).collect();
                    out.gtin14 = validate_gtin14(&digits);
                }
                "10" => {
                    if !val.is_empty() {
                        out.lot_batch = Some(val.to_string());
                    }
                }
                "17" => {
                    let digits: String = val.chars().filter(|c| c.is_ascii_digit()).collect();
                    if digits.len() == 6 {
                        out.expiry_yymmdd = Some(digits);
                    }
                }
                _ => {}
            }
            rest = &val_start[next_open..];
        }
        return out;
    }

    // 2) GS (\x1D) or contiguous FNC1 token scan
    for tok in trimmed.split(|c: char| c == '\u{001D}' || c.is_whitespace()) {
        let t = tok.trim();
        if t.len() >= 20 && t.starts_with("00") {
            let cand = &t[2..20];
            if out.sscc18.is_none() {
                if let Some(v) = validate_gs1_sscc18(cand).accepted_value() {
                    out.sscc18 = Some(v.to_string());
                    let rem = &t[20..];
                    if rem.starts_with("01") && rem.len() >= 16 && out.gtin14.is_none() {
                        out.gtin14 = validate_gtin14(&rem[2..16]);
                    }
                }
            }
        } else if t.len() == 18 && t.chars().all(|c| c.is_ascii_digit()) && out.sscc18.is_none() {
            if let Some(v) = validate_gs1_sscc18(t).accepted_value() {
                out.sscc18 = Some(v.to_string());
            }
        } else if t.len() >= 16 && t.starts_with("01") && out.gtin14.is_none() {
            out.gtin14 = validate_gtin14(&t[2..16]);
        } else if t.len() > 2 && t.starts_with("10") && out.lot_batch.is_none() {
            out.lot_batch = Some(t[2..].to_string());
        } else if t.len() == 8 && t.starts_with("17") && out.expiry_yymmdd.is_none() {
            let d = &t[2..8];
            if d.chars().all(|c| c.is_ascii_digit()) {
                out.expiry_yymmdd = Some(d.to_string());
            }
        }
    }
    out
}

/// Validates and repairs a logistics code strictly before G3 storage / relay indexing.
pub fn repair_code_strict(raw: &str, scheme: TradeCodeScheme) -> CodeRepairOutcome {
    match scheme {
        TradeCodeScheme::Iso6346Container => repair_iso6346(raw),
        TradeCodeScheme::IataMawb => repair_iata_mawb(raw),
        TradeCodeScheme::UnLocode => repair_unlocode(raw),
        TradeCodeScheme::Hsk10 => repair_hsk10(raw),
        TradeCodeScheme::KrBrn => validate_kr_brn(raw),
        TradeCodeScheme::Nsn13 => validate_nsn13(raw),
        TradeCodeScheme::KrCargMtNo => validate_kr_carg_mt_no(raw),
        TradeCodeScheme::KrCustomsDeclNo => validate_kr_customs_decl_no(raw),
        TradeCodeScheme::Gs1Sscc18 => validate_gs1_sscc18(raw),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strict_iso6346_validates_and_repairs_only_when_checksum_holds() {
        // C has ISO 6346 weight 13 (after A=10, B=12, C=13, skipping 11): MSCU123456 check digit is 6.
        assert_eq!(
            repair_code_strict("MSCU1234566", TradeCodeScheme::Iso6346Container),
            CodeRepairOutcome::Clean("MSCU1234566".to_string())
        );
        assert_eq!(
            repair_code_strict("MSCU1234565", TradeCodeScheme::Iso6346Container),
            CodeRepairOutcome::Rejected {
                raw: "MSCU1234565".to_string(),
                reason: "ISO 6346 check digit mismatch",
            }
        );
        // Valid ISO 6346 example: MSKU123456? -> compute exact check digit:
        let cd = iso6346_check_digit("MSKU123456").unwrap();
        let valid = format!("MSKU123456{cd}");
        assert_eq!(
            repair_code_strict(&valid, TradeCodeScheme::Iso6346Container),
            CodeRepairOutcome::Clean(valid.clone())
        );
        let ocr = format!("MSKUIZ34S6{cd}");
        assert_eq!(
            repair_code_strict(&ocr, TradeCodeScheme::Iso6346Container),
            CodeRepairOutcome::Repaired {
                raw: ocr,
                repaired: valid,
                checksum_verified: true,
            }
        );
    }

    #[test]
    fn strict_iata_mawb_and_unlocode_and_hsk10() {
        // 9928101 % 7 = 1 -> valid MAWB is 180-99281011
        assert_eq!(
            repair_code_strict("180-99281011", TradeCodeScheme::IataMawb),
            CodeRepairOutcome::Clean("180-99281011".to_string())
        );
        assert!(matches!(
            repair_code_strict("180 99281015", TradeCodeScheme::IataMawb),
            CodeRepairOutcome::Rejected { .. }
        ));
        assert_eq!(
            repair_code_strict("kr pus", TradeCodeScheme::UnLocode),
            CodeRepairOutcome::Repaired {
                raw: "kr pus".to_string(),
                repaired: "KRPUS".to_string(),
                checksum_verified: true,
            }
        );
        assert_eq!(
            repair_code_strict("8543709090", TradeCodeScheme::Hsk10).accepted_value(),
            Some("8543.70-9090")
        );
    }

    #[test]
    fn strict_kr_brn_and_nsn13_validate_and_reject_invalid() {
        assert_eq!(
            repair_code_strict("124-81-00998", TradeCodeScheme::KrBrn),
            CodeRepairOutcome::Clean("124-81-00998".to_string())
        );
        assert!(matches!(
            repair_code_strict("124-81-00997", TradeCodeScheme::KrBrn),
            CodeRepairOutcome::Rejected { .. }
        ));
        assert_eq!(
            repair_code_strict("5962001234567", TradeCodeScheme::Nsn13),
            CodeRepairOutcome::Repaired {
                raw: "5962001234567".to_string(),
                repaired: "5962-00-123-4567".to_string(),
                checksum_verified: true,
            }
        );
        assert!(matches!(
            repair_code_strict("0000-00-000-0000", TradeCodeScheme::Nsn13),
            CodeRepairOutcome::Rejected { .. }
        ));
    }

    #[test]
    fn hyphenated_container_spaced_mawb_cargmtno_decl_and_gs1_sscc18() {
        assert_eq!(
            repair_code_strict("MSCU 123456-6", TradeCodeScheme::Iso6346Container).accepted_value(),
            Some("MSCU1234566")
        );
        assert_eq!(
            repair_code_strict("180 99281011", TradeCodeScheme::IataMawb).accepted_value(),
            Some("180-99281011")
        );
        let parts = parse_kr_carg_mt_no("26MAEU0012A-0001-0001").expect("valid cargMtNo");
        assert_eq!(parts.mrn, "26MAEU0012A");
        assert_eq!(parts.msn, "0001");
        assert_eq!(parts.hsn.as_deref(), Some("0001"));
        assert_eq!(parts.master_key, "26MAEU0012A0001");
        assert_eq!(parts.house_key, "26MAEU0012A00010001");

        assert_eq!(
            repair_code_strict("1234526000123X", TradeCodeScheme::KrCustomsDeclNo).accepted_value(),
            Some("12345-26-000123X")
        );

        let cd17 = gs1_mod10_check_digit("18801234560000001").unwrap();
        let sscc = format!("18801234560000001{cd17}");
        assert_eq!(
            repair_code_strict(&sscc, TradeCodeScheme::Gs1Sscc18),
            CodeRepairOutcome::Clean(sscc.clone())
        );
        let bad_cd = (cd17 + 1) % 10;
        assert!(matches!(
            repair_code_strict(&format!("18801234560000001{bad_cd}"), TradeCodeScheme::Gs1Sscc18),
            CodeRepairOutcome::Rejected { .. }
        ));

        let gtin_cd = gs1_mod10_check_digit("0880123456789").unwrap();
        let label = format!("(00){sscc}(01)0880123456789{gtin_cd}(10)LOT-2026-W48(17)271231");
        let parsed = parse_gs1_128_label(&label);
        assert_eq!(parsed.sscc18.as_deref(), Some(sscc.as_str()));
        assert_eq!(parsed.gtin14.as_deref(), Some(format!("0880123456789{gtin_cd}").as_str()));
        assert_eq!(parsed.lot_batch.as_deref(), Some("LOT-2026-W48"));
        assert_eq!(parsed.expiry_yymmdd.as_deref(), Some("271231"));
    }
}
