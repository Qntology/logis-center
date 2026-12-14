"""
무역 서식 사전 · 7그룹 59종 (스키마에서 **라이브로** 읽는다)
==========================================================

기획서 §1 은 "TRADE_GROUP_CODES(59종) 대비 prompts.rs(33종) の 26개 누락" 을
8대 결함 첫째로 들고, SD-NN-03 은 `prompts.rs ↔ TRADE_GROUP_CODES 차집합 0개`
(PP-06) 를 정적 게이트로 요구한다.

이 모듈은 그 목록을 **복사하지 않고** `crates/logis-schema/src/logic.rs` 에서
파싱해 온다. 목록을 하드코딩하면 크레이트가 달라졌을 때 합성 데이터만 조용히
낙후된다 — 게이트가 잡아야 할 바로 그漂移를-self- defeating 하게 숨기는 셈이다.
같은 이유로 prompts.rs 의 코드 팔로워드도 함께 읽어 실제로 몇 종이
포맷별 프롬프트를 갖는지 측정한다.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
LOGIC_RS = REPO / "crates" / "logis-schema" / "src" / "logic.rs"
PUG_RS = REPO / "crates" / "logis-pug" / "src" / "prompts.rs"

# 그룹 → (한국어 표기, 이 그룹이 반드시 담아야 하는 실무 축)
GROUP_META = {
    "contract":   ("계약·신용장", ["contract_ref", "lc_number", "issue_date", "expiry_date", "amount"]),
    "shipping":   ("운송·선적", ["bl_number", "container_no", "vessel", "pol", "pod", "package_qty"]),
    "customs":    ("통관·관세", ["carg_mt_no", "hs_code", "declaration_no", "clearance_status"]),
    "inspection": ("검사·위험물·검역", ["certificate_no", "un_number", "test_result", "treatment_date"]),
    "legal":      ("법률·보험·클레임", ["policy_no", "claim_amount", "insured_amount", "cause_of_loss"]),
    "settlement": ("정산·회계", ["statement_no", "opening_balance", "closing_balance", "vat_amount"]),
    "parcel":     ("국제 특송·라스트마일", ["tracking_number", "carrier", "service_type"]),
}

# 그룹별 UN/EDIFACT UNCL 1001 준거 (§2 표)
UNCL_REF = {
    "contract": "UNCL 1001 / UCP 600 제14조 c",
    "shipping": "UNCL 380·780 · ISO 6346 · IATA Mod-7",
    "customs": "관세청 UNI-PASS cargMtNo · UNCL 17",
    "inspection": "IMDG Amend 42-24 · IATA DGR 67 · UNCL 53",
    "legal": "UNCL 817 · Switch B/L · LOI",
    "settlement": "UNCL 383/80·388 · 국세청 세금계산서",
    "parcel": "UNCL 13/44",
}


@dataclass
class TradeFormat:
    code: str
    group: str
    title_en: str
    doc_number_field: str
    number_prefix: str
    # 라스트마일/대소문자 경계 검증에 쓰는 모드
    mode: str = "shipping"


def _read(path: Path) -> str:
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} not found — 합성 크레이트가 리포지토리 밖에 있으면 "
            f"$LOGIS_REPO_ROOT 로 루트를 지정하세요."
        )
    return path.read_text(encoding="utf-8")


def schema_codes() -> dict[str, list[str]]:
    """TRADE_GROUP_CODES: [(&str, &[&str]); 7] 를 그룹→코드 목록으로."""
    src = _read(LOGIC_RS)
    i = src.find("pub const TRADE_GROUP_CODES")
    if i < 0:
        raise RuntimeError("TRADE_GROUP_CODES 심볼을 logic.rs 에서 찾지 못했습니다")
    blk = src[i:src.find("];", i) + 2]
    out: dict[str, list[str]] = {}
    for group, body in re.findall(r'\("(\w+)",\s*&\[(.*?)\]\)', blk, re.S):
        out[group] = re.findall(r'"([A-Z][A-Z_0-9]*)"', body)
    if len(out) != 7:
        raise RuntimeError(f"무역 그룹이 7개가 아닙니다: {list(out)}")
    return out


def schema_titles() -> dict[str, str]:
    """TRADE_DOC_TITLES: &[(&str,&str)] → 코드 영문 전문."""
    src = _read(LOGIC_RS)
    i = src.find("pub const TRADE_DOC_TITLES:")
    blk = src[i:src.find("\n];", i) + 2]
    return dict(re.findall(r'\("([A-Z][A-Z_0-9]*)",\s*"([^"]+)"\)', blk))


def prompt_covered_codes() -> set[str]:
    """prompts.rs 에서 포맷별 팔로워드를 가진 코드 집합.

    세 가지 형태를 모두 센다 — `"CI" =>`, `"BC" | "BK" =>`, 그 외 `|` 체인.
    이게 PP-06 게이트의 실측 값이다.
    """
    src = _read(PUG_RS)
    arms = set(re.findall(r'"([A-Z][A-Z_0-9]{1,9})"\s*(?:=>|\|)', src))
    return arms


# 코드 → 발주/문서번호 접두어 (실무 관례. BL-HLCU…, CI-INV… 등)
_PREFIX = {
    "PO": "PO", "PI": "PI", "SC": "SC", "LC": "LC", "LLC": "LLC", "CP": "CP",
    "BE": "BE", "TR": "TR", "LG": "LG", "EL": "EL",
    "CI": "CI", "PL": "PL", "BL": "BL", "MBL": "MBL", "HBL": "HBL", "SWB": "SWB",
    "AWB": "AWB", "MAWB": "MAWB", "HAWB": "HAWB", "SA": "SA", "DO": "DO", "AN": "AN",
    "BC": "BC", "BK": "BK", "SR": "SR", "FCR": "FCR", "POD": "POD", "CM": "CM",
    "FI": "FI", "WR": "WR",
    "ED": "ED", "ID": "ID", "CINV": "CINV", "CO": "CO", "CCC": "CCC", "CNM": "CNM",
    "CSI": "CSI",
    "IC": "IC", "WC": "WC", "CA": "CA", "COA": "COA", "PHYTO": "PHYTO", "PC": "PC",
    "HC": "HC", "BEN_CERT": "BEN", "FC": "FC", "CDR": "CDR",
    "DGD": "DGD", "MSDS": "MSDS", "POA": "POA", "BIZ_LIC": "BLIC", "INS": "INS",
    "IP": "IP", "ICF": "ICF",
    "SOA": "SOA", "DN": "DN", "CN": "CN", "TI": "TI",
    "TRACKING": "TRK",
}

# 코드 → 문서번호 필드 이름 (trade_doc_identity_context 의 1차 라벨과 맞춘다)
_NUMFIELD = {
    "LC": "lc_number", "LLC": "local_lc_number", "BL": "bl_number", "MBL": "mbl_number",
    "HBL": "hbl_number", "AWB": "awb_number", "MAWB": "mawb_number", "HAWB": "hawb_number",
    "WR": "warehouse_receipt_no", "POD": "pod_no", "DO": "delivery_order_no",
    "SOA": "statement_no", "DN": "debit_note_no", "CN": "credit_note_no", "TI": "tax_invoice_no",
    "FI": "freight_invoice_no", "ID": "import_decl_no", "ED": "export_decl_no",
    "CO": "certificate_no", "DGD": "declaration_no", "MSDS": "sds_no", "INS": "policy_no",
    "IP": "policy_no", "ICF": "claim_no", "TRACKING": "tracking_number",
}


def formats() -> list[TradeFormat]:
    out = []
    titles = schema_titles()
    for group, codes in schema_codes().items():
        for code in codes:
            out.append(TradeFormat(
                code=code,
                group=group,
                title_en=titles.get(code, code),
                doc_number_field=_NUMFIELD.get(code, "document_no"),
                number_prefix=_PREFIX.get(code, code),
                mode="commerce" if code == "TRACKING" else "shipping",
            ))
    return out


def all_codes() -> list[str]:
    return [f.code for f in formats()]


def by_group() -> dict[str, list[TradeFormat]]:
    g: dict[str, list[TradeFormat]] = {}
    for f in formats():
        g.setdefault(f.group, []).append(f)
    return g


def pp06_report() -> dict:
    """PP-06(스키마↔프롬프트 차집합) 실측. 기획서가 주장한 33/26 과 견준다."""
    sc = all_codes()
    cov = prompt_covered_codes()
    missing = [c for c in sc if c not in cov]
    return {
        "schema_codes": len(sc),
        "schema_groups": len(schema_codes()),
        "prompt_format_arms": len(cov),
        "diff": missing,
        "diff_zero": not missing,
        "pdf_claimed_schema": 59,
        "pdf_claimed_prompts": 33,
        "pdf_claimed_missing": 26,
    }


# ── 커머스 하위 카테고리 (§3.1, 기존 v1 12종과 동일한 키) ────────────────────────
COMMERCE_SUBCATS = [
    "goods-list", "goods-detail",
    "order-list", "order-detail",
    "tracking-list", "tracking-detail",
    "review-list", "review-detail",
    "coupon-list", "coupon-detail",
    "event-list", "event-detail",
]

# §2 도메인별 모달리티 분포 (가중치 = 확률)
MODALITY_MIX = {
    "commerce": [("html", 0.60), ("mhtml", 0.10), ("xls_disguised", 0.10),
                 ("xlsx", 0.05), ("csv", 0.05), ("jpg", 0.07), ("png", 0.03)],
    "shipping": [("pdf_mixed", 0.45), ("docx", 0.10), ("xlsx", 0.10), ("hwpx", 0.08),
                 ("hwp", 0.04), ("csv", 0.03), ("pdf_digital", 0.10),
                 ("jpg", 0.07), ("png", 0.03)],
    "logistics": [("pdf_mixed", 0.25), ("pdf_digital", 0.15), ("docx", 0.06), ("xlsx", 0.06),
                  ("office_other", 0.03), ("jpg", 0.18), ("png", 0.12),
                  ("html", 0.10), ("xls_disguised", 0.05)],
}
