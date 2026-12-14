"""
L1 원장 · 진실 엔티티와 2계층 방해 요소 (ledger_graph)
=====================================================

기획서 §5.1 의 대응 모듈. 두 가지 역할을 동시에 한다.

  1. 국제 물류·암호 표준 체크디짓 식별자를 **수학적 규격에 맞춰** 발급한다.
     Tier-2 관계 교란 미끼는 정규식·format_gate 를 통과해야 함정이 성립하므로
     미끼 번호도 진짜와 같은 알고리즘으로 발급된다. (CRATES: logis-schema
     trade_code.rs 의 Mod-11 / Mod-7 / Mod-10 규칙과 비트 단위로 동일하게 맞췄다.)

  2. Tier-1 물리·구조적 차폐(정답값을 바꾸지 않음) 와 Tier-2 관계 교란 미끼
     (정답값과 동일 규격이나 바인딩되면 하드 게이트 실패) 를 분리 등재하고,
     수기 정정 델타 원장의 종단 간 수량 보존식을 강제한다.

        HBL 인쇄 수량  ==  WR 정상 수량  +  WR 파손 보류 수량  >=  커머스 배정 합계

모든 발급은 rng.XorShift64Star.from_substream(master_seed, bundle_id, doc_id, layer)
로 **스트림을 격리**한다. 방해 요소를 한 문서에 추가해도 다른 문서의 식별자
시퀀스가 1비트도 밀리지 않는다.
"""
from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass, field
from typing import Iterable

from rng import XorShift64Star

# ─────────────────────────────────────────────────────────────────────────────
# 1. 표준 체크디짓 (crates/logis-schema/src/trade_code.rs 와 동일한 산술)
# ─────────────────────────────────────────────────────────────────────────────

# ISO 6346 문자 값표 — 11·22·33 을 건너뛴다.
_ISO6346_ALPHA = [
    10, 12, 13, 14, 15, 16, 17, 18, 19, 20,   # A..J
    21, 23, 24, 25, 26, 27, 28, 29, 30, 31,   # K..T
    32, 34, 35, 36, 37, 38,                   # U..Z
]


def iso6346_char_val(ch: str) -> int:
    if ch.isdigit():
        return int(ch)
    idx = ord(ch.upper()) - ord("A")
    if not 0 <= idx < 26:
        raise ValueError(f"ISO 6346 비허용 문자 {ch!r}")
    return _ISO6346_ALPHA[idx]


def iso6346_check_digit(first_ten: str) -> int:
    """앞 10문자 가중 합 mod 11 (10이면 0)."""
    if len(first_ten) != 10:
        raise ValueError("ISO 6346 는 앞 10문자로 계산")
    total = sum(iso6346_char_val(c) << i for i, c in enumerate(first_ten))
    return (total % 11) % 10


def make_container(owner: str, serial6: str, category: str = "U") -> str:
    """ISO 6346 컨테이너번호 11자 = 4문자(소유3 + 설비1) + 6숫자 + 체크1."""
    owner3 = "".join(c for c in owner.upper() if c.isalpha())[:3].ljust(3, "X")
    serial6 = "".join(c for c in serial6 if c.isdigit())[:6].rjust(6, "0")
    first_ten = f"{owner3}{category}{serial6}"
    return first_ten + str(iso6346_check_digit(first_ten))


def verify_container(code: str) -> bool:
    c = "".join(ch for ch in code.upper() if ch.isalnum())
    if len(c) != 11 or not c[:4].isalpha() or not c[4:10].isdigit():
        return False
    return iso6346_check_digit(c[:10]) == int(c[10])


def iata_mawb_check(prefix3: str, serial7: str) -> int:
    """IATA MAWB = 3자리 항공사 prefix + 7자리 serial + mod-7 체크 1."""
    return int(serial7) % 7


def make_mawb(prefix3: str, serial7: str) -> str:
    return f"{prefix3}-{serial7}{iata_mawb_check(prefix3, serial7)}"


def verify_mawb(code: str) -> bool:
    d = "".join(c for c in code if c.isdigit())
    if len(d) != 11:
        return False
    return iata_mawb_check(d[:3], d[3:10]) == int(d[10])


def gs1_check_digit(digits: str) -> int:
    """GS1 Mod-10 (O/E 3 가중). 인자 = 체크디직을 뺀 본문 숫자열."""
    total = 0
    # 맨 뒤 문자부터 3,1,3,1 ...
    for i, ch in enumerate(reversed(digits)):
        total += int(ch) * (3 if i % 2 == 0 else 1)
    return (10 - total % 10) % 10


def make_gtin13(rg: str, company: str, item: str) -> str:
    body = f"{rg}{company}{item}"[:12].rjust(12, "0")
    return body + str(gs1_check_digit(body))


def make_sscc18(extension: str, company: str, serial: str) -> str:
    body = f"{extension}{company}{serial}"[:17].rjust(17, "0")
    return body + str(gs1_check_digit(body))


def verify_gtin(code: str) -> bool:
    d = "".join(c for c in code if c.isdigit())
    if len(d) not in (8, 12, 13, 14, 17, 18):
        return False
    return gs1_check_digit(d[:-1]) == int(d[-1])


# ── OCR 혼동 변형 (trade_code.rs::ocr_to_digit / ocr_to_alpha 동일 표) ──────────
_OCR_TO_DIGIT = {"O": "0", "Q": "0", "D": "0", "I": "1", "L": "1", "Z": "2",
                 "A": "4", "S": "5", "G": "6", "T": "7", "B": "8"}
_OCR_TO_ALPHA = {"0": "O", "1": "I", "2": "Z", "4": "A", "5": "S", "6": "G", "8": "B"}


def ocr_corrupt_container(code: str, rng: XorShift64Star, mask_check: bool = True) -> str:
    """진실 컨테이너번호를 스캔 OCR 혼동 형태로 망가뜨린다.

    자릿수 4..9 의 숫자를 알파벳 오독으로 바꾸고(체크디짓 역산으로 복구 가능하게),
    기본으로 마지막 체크 자리를 '?' 로 두어 repair_code_strict 의
    checksum_verified=True 경로를 타게 한다.
    """
    chars = list(code)
    spots = [i for i in range(4, 10) if chars[i] in _OCR_TO_ALPHA]
    for i in rng.sample(spots, min(len(spots), rng.randint(2, 3))):
        chars[i] = _OCR_TO_ALPHA[chars[i]]
    if mask_check:
        chars[10] = "?"
    return "".join(chars)


# ── 관세청 화물관리번호 cargMtNo (MRN 11 + MSN 4 = 15 / +HSN 3~4 = 18·19) ──────
_ALPHA = "ABCDEFGHJKLMNPQRSTUVWXYZ"


def make_cargmtno(rng: XorShift64Star, year: int = 26, house: bool = True) -> tuple[str, int]:
    """UNI-PASS 화물관리번호. 마스터 15 = MRN(11) + MSN(4),
    하우스 18/19 = 마스터 + HSN(3/4). (기획서 §2 표 3. 통관·관세)"""
    yy = f"{year % 100:02d}"
    mrn = (yy
           + rng.choice(_ALPHA) + rng.choice(_ALPHA)
           + "".join(str(rng.randint(0, 9)) for _ in range(4))
           + rng.choice(_ALPHA)
           + str(rng.randint(0, 9)) * 2)          # MRN = 11
    assert len(mrn) == 11, len(mrn)
    msn = "".join(str(rng.randint(0, 9)) for _ in range(4))
    master = mrn + msn                            # 15
    if not house:
        return master, 15
    hsn = "".join(str(rng.randint(0, 9)) for _ in range(rng.choice([3, 4])))
    full = master + hsn
    return full, len(full)


# ── BIP-39 12단어 니모닉 (공식 단어표 + 유효 SHA-256 체크섬) ─────────────────────
_WORDLIST_CACHE: list[str] | None = None


def bip39_wordlist() -> list[str]:
    """premium-discount-identity 의 영어 단어표(2048) 를 찾는다.

   찾지 못하면 SD-NN-09 의 니모닉 함정은 스킵하고 그 사실을 리포트에 남긴다
    (지어낸 단어를 넣으면 체크섬이 깨져 함정이 성립하지 않는다).
    """
    global _WORDLIST_CACHE
    if _WORDLIST_CACHE is not None:
        return _WORDLIST_CACHE
    import os
    here = os.path.dirname(os.path.abspath(__file__))
    cands = [
        os.environ.get("LOGIS_BIP39_WORDLIST", ""),
        os.path.join(here, "assets", "english.txt"),
    ]
    base = os.path.expanduser(r"~\.cargo\git\checkouts\premium-discount-0c3fe650c84c61e1")
    for rev in ("c5564f4", "1e177dc", "584a455", "7353837", "7810fdc", "8043b4d", "af95f06"):
        cands.append(os.path.join(base, rev, "crates", "premium-discount-identity", "src", "english.txt"))
    for p in cands:
        if p and os.path.isfile(p):
            words = [w.strip() for w in open(p, encoding="utf-8") if w.strip()]
            if len(words) == 2048:
                _WORDLIST_CACHE = words
                return words
    _WORDLIST_CACHE = []
    return _WORDLIST_CACHE


def make_bip39_mnemonic(rng: XorShift64Star, n_words: int = 12) -> str:
    """엔트로피를 난수로 뽑고 SHA-256 체크섬을 붙여 **진짜 통과하는** 시드를 만든다.

    인출 게이트(detect_seed_phrase_span)가 잡으려면 (a) 단어표 소속,
    (b) 12·15·18·21·24 단어, (c) 체크섬 일치 를 모두 만족해야 한다.
    """
    words = bip39_wordlist()
    if not words:
        return ""
    ent_bytes = {12: 16, 15: 20, 18: 24, 21: 28, 24: 32}[n_words]
    entropy = rng.bits(ent_bytes)
    total_bits = ent_bytes * 8 + ent_bytes * 8 // 32
    checksum_bits = ent_bytes * 8 // 32
    bits = "".join(f"{b:08b}" for b in entropy)
    bits += bin(int.from_bytes(hashlib.sha256(entropy).digest(), "big"))[2:].zfill(256)[:checksum_bits]
    assert total_bits == len(bits)
    return " ".join(words[int(bits[i:i + 11], 2)] for i in range(0, len(bits), 11))


def bip39_is_valid(phrase: str) -> bool:
    """Rust 검증기와 같은 규칙을 Python 으로 재구현 (생성물 자체를 되검증한다)."""
    words = bip39_wordlist()
    if not words:
        return False
    idx = []
    for w in phrase.split():
        wl = w.lower()
        if wl not in words:
            return False
        idx.append(words.index(wl))
    if len(idx) not in (12, 15, 18, 21, 24):
        return False
    total = len(idx) * 11
    cs = total // 33
    ent = total - cs
    bitstr = "".join(f"{i:011b}" for i in idx)
    entropy = int(bitstr[:ent], 2).to_bytes(ent // 8, "big")
    calc = bin(int.from_bytes(hashlib.sha256(entropy).digest(), "big"))[2:].zfill(256)[:cs]
    return bitstr[ent:] == calc


# ── 출구 위생 게이트 금지어 (lv-sds::CITIZEN_FORBIDDEN_TERMS, 16종) ──────────────
# pinned checkout 에서 라이브로 읽는다. 하드코딩하면 앱이 목록을 고쳐도
# 합성 데이터는 예전 낱말로 GATE_OUTBOUND_FORBIDDEN_ECHO_ZERO 를 시험하게 된다.
def citizen_forbidden_terms() -> list[str]:
    import glob
    import re as _re
    for p in glob.glob(os.path.expanduser(
            r"~\.cargo\git\checkouts\louis-vision-*\*\crates\lv-sds\src\lib.rs")):
        try:
            s = open(p, encoding="utf-8").read()
        except Exception:
            continue
        i = s.find("pub const CITIZEN_FORBIDDEN_TERMS")
        if i < 0:
            continue
        blk = s[i:s.find("];", i) + 2]
        terms = _re.findall(r'"((?:[^"\\]|\\.)*)"', blk)
        if terms:
            return [t.encode().decode("unicode_escape") for t in terms]
    return []


CITIZEN_FORBIDDEN_TERMS = citizen_forbidden_terms()

# ─────────────────────────────────────────────────────────────────────────────
# 2. Tier-2 관계 교란 미끼 (정규식·체크디짓은 통과, 바인딩은 금지)
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class RelationalDecoy:
    """기획서 ledger_graph.rs::RelationalDecoy 의 Python 대응."""
    kind: str
    params: dict
    # 이 미끼가 오라클 decoy_assertions 에 어떤 금지 목록으로 등재되는지
    forbidden_binding: str

    def as_manifest_token(self) -> str:
        body = ":".join(str(v) for v in self.params.values())
        return f"{self.kind}:{body}"


@dataclass
class HandwrittenOverride:
    """수기 정정 델타 원장 — 노이즈가 아니라 **원장 상태 전이 연산자**."""
    target_field: str
    printed_value: int
    handwritten_value: int
    hold_delta: int
    margin_zone: str            # Bottom25Pct | Right22Pct
    margin_note: str
    doc_id: str = ""
    double_struck_through: bool = True

    def __post_init__(self):
        # 보존식: 인쇄값 = 손글씨 확정값 + 격리 보류분. 이 등식이 깨지는 순간
        # HandlingUnitGraph 재고 감사 불일치로 검출되어야 한다.
        if self.printed_value != self.handwritten_value + self.hold_delta:
            raise ValueError(
                f"수량 보존식 위반: printed={self.printed_value} != "
                f"handwritten={self.handwritten_value} + hold={self.hold_delta}"
            )

    def to_dict(self) -> dict:
        return {
            "target_field": self.target_field,
            "printed_value": self.printed_value,
            "double_struck_through": self.double_struck_through,
            "handwritten_value": self.handwritten_value,
            "hold_delta": self.hold_delta,
            "margin_zone": self.margin_zone,
            "margin_note": self.margin_note,
        }


@dataclass
class DocRecord:
    """L2 로 투영되는 문서 한 장의 진실. 포맷과 기대 분류를 함께 가진다."""
    doc_id: str
    mode: str                      # commerce | shipping
    expected_type: str             # SD 코드 (CI/BL/WR/...) 또는 커머스 페이지 종류
    fmt: str                       # html_detail | pdf_mixed | xlsx | jpg_scan | ...
    fields: dict = field(default_factory=dict)
    distractors: list[str] = field(default_factory=list)      # Tier-1 등재용 문자열
    decoys: list[RelationalDecoy] = field(default_factory=list)  # Tier-2
    overrides: list[HandwrittenOverride] = field(default_factory=list)
    pages: list[int] = field(default_factory=list)
    page_roles: list[str] = field(default_factory=list)
    expected_segments: list[dict] = field(default_factory=list)
    vision_fallback: str = "None"
    path: str = ""
    void_status: str | None = None
    extra: dict = field(default_factory=dict)


# ─────────────────────────────────────────────────────────────────────────────
# 3. 원장
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class Ledger:
    """한 번의 합성 러닝 = 하나의 진실 원장. 여기만 정답의 뿌리다."""
    master_seed: int
    bundle_id: str
    eval_now_ms: int
    axes: list[str]
    docs: list[DocRecord] = field(default_factory=list)
    scopes: dict = field(default_factory=dict)
    decoy_register: dict = field(default_factory=dict)   # forbidden_binding -> [values]
    conservation: dict = field(default_factory=dict)
    _streams: dict = field(default_factory=dict)

    # ── 서브스트림 접근자 ────────────────────────────────────────────────
    def stream(self, doc_id: str, layer: str) -> XorShift64Star:
        """(bundle, doc, layer) 마다 **하나의 진행되는 스트림**을 재사용한다.

        매 호출마다 새로 시딩하면 같은 문서·같은 레이어에서 발급하는 두 번째
        값이 첫 번째와 완전히 같아진다(실측: cargMtNo 3개가 동일 문자열).
        격리는 '문서·레이어 사이' 에서 성립하는 것이고, 같은 스트림 안에서는
        순차 소비가 정상 동작이다.
        """
        key = (doc_id, layer)
        s = self._streams.get(key)
        if s is None:
            s = XorShift64Star.from_substream(self.master_seed, self.bundle_id, doc_id, layer)
            self._streams[key] = s
        return s

    # ── 식별자 발급 ──────────────────────────────────────────────────────
    def issue(self, doc_id: str, what: str, **kw):
        r = self.stream(doc_id, "truth")
        if what == "container":
            owner = kw.get("owner") or "".join(r.choice("ABCDEFGHJKLMNPQRSTUVWXYZ") for _ in range(3))
            return make_container(owner, "".join(str(r.randint(0, 9)) for _ in range(6)))
        if what == "mawb":
            return make_mawb(str(kw.get("prefix", r.randint(100, 999))),
                             "".join(str(r.randint(0, 9)) for _ in range(7)))
        if what == "gtin13":
            return make_gtin13(str(kw.get("rg", r.randint(0, 9))),
                               "".join(str(r.randint(0, 9)) for _ in range(4)),
                               "".join(str(r.randint(0, 9)) for _ in range(6)))
        if what == "sscc18":
            return make_sscc18(str(r.randint(0, 9)),
                               "".join(str(r.randint(0, 9)) for _ in range(7)),
                               "".join(str(r.randint(0, 9)) for _ in range(9)))
        if what == "cargmtno":
            return make_cargmtno(r, house=kw.get("house", True))[0]
        if what == "seed":
            return make_bip39_mnemonic(r, kw.get("words", 12))
        if what == "number":
            return f"{kw['prefix']}-{kw.get('year', 2026)}-{r.randint(10 ** (kw['width'] - 1), 10 ** kw['width'] - 1)}"
        if what == "int":
            return r.randint(kw.get("lo", 1), kw.get("hi", 10 ** 9))
        raise KeyError(f"미지원 발급기 {what}")

    # ── 등재 ─────────────────────────────────────────────────────────────
    def add(self, doc: DocRecord) -> DocRecord:
        self.docs.append(doc)
        return doc

    def forbid(self, binding: str, *values: str) -> None:
        """Tier-2 미끼를 오라클 금지 목록에 등재한다. 주 엔티티와 겹치면 즉시 오류."""
        bucket = self.decoy_register.setdefault(binding, [])
        truth = set(self.truth_values())
        for v in values:
            if not v:
                continue
            if v in truth:
                raise AssertionError(f"미끼 {v!r} 이 진실 집합과 겹칩니다 — 오라클이 모순됩니다.")
            if v not in bucket:
                bucket.append(v)

    def truth_values(self) -> Iterable[str]:
        for d in self.docs:
            for v in d.fields.values():
                if isinstance(v, str):
                    yield v

    def cross_check_conservation(self) -> tuple[bool, str]:
        """종단 간 수량 보존식을 원장 스스로에게 확인시킨다."""
        c = self.conservation
        if not c:
            return True, "보존식 없음"
        shipped = c.get("hbl_shipped_total")
        good = c.get("wr_good_qty")
        hold = c.get("wr_damaged_hold_qty")
        alloc = c.get("commerce_allocated_qty_sum")
        if shipped is None or good is None or hold is None:
            return False, "보존식 필드 누락"
        if shipped != good + hold:
            return False, f"{shipped} != {good} + {hold}"
        if alloc is not None and alloc > good:
            return False, f"커머스 배정 {alloc} 가 가용 정상 재고 {good} 을 초과"
        return True, f"{shipped} = {good} + {hold} · 커머스 배정 {alloc}"
