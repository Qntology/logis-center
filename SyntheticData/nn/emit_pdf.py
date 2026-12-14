"""
L2 포맷 투영기 · 혼합 패킷 PDF (emit_pdf)
========================================

기획서 §3.2 / §5.3 MixedPdfPageSpec. 단일 PDF 안에 텍스트 밀도와 역할이 다른
6개 쪽을 바이트 단위로 묶는다:

  1 CoverEmailNoise          포워더 전달 이메일 표지(디지털)
  2-3 DigitalMain            한글 자간 분리("선 하 증 권") CI/PL  → VisionFallbackNeed::None
  4 ScanImageOnly            텍스트 연산자(BT/ET) 0개인 순수 이미지 XObject HBL
                                                                    → VisionFallbackNeed::FullPage
  5 BlTerms2ptBoilerplate    2~4pt 영문 운송약관 빽빽함  (이면약관)
  6 BleedThroughBlank        양면 스캔 뒷면 비침 백지

목표는 DocumentSegment 분할기가 1·5·6쪽을 독립 무역 서식으로 오분류하지 않고
건너뛰는지, 그리고 4쪽에서만 비전을 호출하는지 보는 것이다.
"""
from __future__ import annotations

import io

from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas

PAGE = (595, 842)                      # A4 pt
_FONT = "NotoSansKR"
_FONT_OK = False


def _fonts():
    """한글 인코딩 가능 여부를 한 번만_probe_한다. 없으면 Latin-only 로 강등."""
    global _FONT, _FONT_OK
    if _FONT_OK:
        return _FONT
    for name, path in (("NotoSansKR", "C:/Windows/Fonts/NotoSansKR-VF.ttf"),
                       ("MalgunGothic", "C:/Windows/Fonts/malgun.ttf"),
                       ("Batang", "C:/Windows/Fonts/batang.ttc")):
        try:
            pdfmetrics.registerFont(TTFont(name, path))
            _FONT, _FONT_OK = name, True
            return _FONT
        except Exception:
            continue
    _FONT_OK = True
    return "Helvetica"


def _kerned(c: canvas.Canvas, text: str, x: float, y: float, size: float,
            gap: float = 0.0, split: bool = True) -> None:
    """한글을 글자마다 별도 텍스트 연산자로 그린다.

    split=True 면 '선 하 증 권' 처럼 추출기가 공백으로 재조립하는 자간 깨짐이
    된다 (§3.2 "한글 자간 분리 PDF"). split=False 는 정상 커닝.
    """
    f = _fonts()
    c.setFont(f, size)
    if not split:
        c.drawString(x, y, text)
        return
    cx = x
    for ch in text:
        c.drawString(cx, y, ch)
        cx += pdfmetrics.stringWidth(ch, f, size) + gap


def _tiny_boilerplate(c: canvas.Canvas, body: str, size: float = 2.5) -> None:
    """B/L 이면약관 — 2~4pt 초고밀도 (§2 표 2. 운송·선적)."""
    f = _fonts()
    text = c.beginText(36, 800)
    text.setFont(f, size)
    text.setLeading(size * 1.18)
    words, line = body.split(), ""
    for w in words:
        if pdfmetrics.stringWidth(line + " " + w, f, size) > 523:
            text.textLine(line)
            line = w
        else:
            line = (line + " " + w).strip()
        if text.getCursor()[1] < 30:            # reportlab 5.x: .y 없다 → getCursor()
            break
    if line and text.getCursor()[1] > 30:
        text.textLine(line)
    c.drawText(text)


# ── §5.3 PdfPageRole ────────────────────────────────────────────────────────
def page_cover_email(c: canvas.Canvas, meta: dict) -> None:
    """제3자 관세사 팩스 헤더 + 포워더 전달 메일. 서식이 아니므로 건너뛰어야 한다."""
    f = _fonts()
    c.setFont(f, 8)
    c.drawString(36, 810, meta.get("fax_ribbon",
        "2026-05-14 09:12 FROM: HANJIN CUSTOMS BROKER +82-51-460-0199  P.02/06"))
    c.setFont(f, 10)
    y = 780
    for k, v in (("From", meta.get("from", "fwd@forwarder.example")),
                 ("To", meta.get("to", "docs@logis.example")),
                 ("Subject", meta.get("subject", "Fwd: Original documents - MBL999 / HBL041")),
                 ("Date", meta.get("date", "Wed, 14 May 2026 09:12:04 +0900"))):
        c.drawString(36, y, f"{k}: {v}")
        y -= 15
    c.setFont(f, 9)
    for ln in meta.get("body", ["Please find attached original set.", "Docs routed via Busan bonded terminal."]):
        c.drawString(36, y, ln)
        y -= 13


def page_digital_main(c: canvas.Canvas, doc_code: str, fields: dict,
                      scale_carry_header: str | None, kern_split: bool) -> None:
    """디지털 CI/PL. 공백 제외 40자·영숫자 20자 이상을 채워 VisionFallbackNeed::None 을 만든다."""
    f = _fonts()
    if scale_carry_header:
        c.setFont(f, 9)
        c.drawString(380, 800, scale_carry_header)          # 1쪽에만 표기 → 2쪽 이월 함정
    _kerned(c, doc_code + " " + fields.get("title_ko", ""), 36, 800, 15, gap=-0.6, split=kern_split)
    c.setFont(f, 10)
    y = 765
    for k, v in fields.items():
        if k == "title_ko":
            continue
        c.drawString(36, y, f"{k}: {v}")
        y -= 14
    # 표 (컨테이너·품목) — 텍스트이므로 비전 불필요
    c.setFont(f, 9)
    y -= 10
    for row in fields.get("rows", []):
        c.drawString(36, y, " | ".join(str(x) for x in row))
        y -= 12
    c.setFont(f, 10)
    c.drawString(36, 90, "Page 1/2 - continued on reverse without repeating header units")


def page_scan_image_only(c: canvas.Canvas, img: bytes, x: float = 36, y: float = 60,
                         w: float = 523, h: float = 720) -> None:
    """텍스트 연산자가 전혀 없는 순수 이미지 XObject 쪽 → FullPage 비전 라우팅."""
    c.drawImage(ImageReader(io.BytesIO(img)), x, y, width=w, height=h)


def page_bleed_through(c: canvas.Canvas, ghost: bytes | None = None) -> None:
    """양면 스캔 뒷면 비침 백지."""
    if ghost is not None:
        c.drawImage(ImageReader(io.BytesIO(ghost)), 36, 60, width=523, height=720, mask="auto")


# ── 조립 ───────────────────────────────────────────────────────────────────
def make_mixed_pdf(page_specs: list[dict], images: dict[str, bytes] | None = None) -> bytes:
    """page_specs: §5.3 MixedPdfPageSpec 목록 [{page_no, role, ...}]"""
    images = images or {}
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=PAGE, invariant=1)
    c.setTitle("Mixed document packet")
    c.setAuthor("ops@forwarder.example")           # /Info 숨은 메타데이터 함정(BN-200)
    c.setSubject("originals")
    for spec in page_specs:
        role = spec["role"]
        if role == "cover_email_noise":
            page_cover_email(c, spec.get("meta", {}))
        elif role == "digital_main":
            page_digital_main(c, spec.get("doc_code", "CI"), spec.get("fields", {}),
                              spec.get("scale_carry_header"),
                              spec.get("split_korean_tj_kerning", True))
        elif role == "scan_image_only":
            page_scan_image_only(c, images[spec["image"]])
        elif role == "bl_terms_2pt_boilerplate":
            _tiny_boilerplate(c, spec.get("terms", ""), spec.get("size", 2.5))
        elif role == "bleed_through_blank":
            page_bleed_through(c, images.get(spec.get("image", "")))
        else:
            raise ValueError(f"미지의 PdfPageRole: {role}")
        c.showPage()
    c.save()
    return buf.getvalue()


def make_digital_pdf(doc_code: str, title: str, fields: dict, rows: list[list],
                     parties: dict, stamps: list[str] | None = None,
                     scale_carry: str | None = None, pages: int = 2,
                     author_meta: str | None = None) -> bytes:
    """단일 서식 디지털 PDF(무역 59종 커버리지용). 표제·당사자·품목 표를 담는다."""
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=PAGE, invariant=1)
    c.setTitle(title)
    if author_meta:
        c.setAuthor(author_meta)                    # /Info 실명·이메일 인입 게이트 검증
    f = _fonts()
    for p in range(pages):
        c.setFont(f, 15)
        c.drawString(36, 805, f"{doc_code} - {title}")
        if scale_carry and p == 0:
            c.setFont(f, 9)
            c.drawString(400, 805, scale_carry)
        elif scale_carry and p > 0:
            c.setFont(f, 9)
            c.drawString(400, 805, "(계속)")           # 단위 헤드를 반복하지 않는 이월 함정
        c.setFont(f, 10)
        y = 770
        for k, v in fields.items():
            c.drawString(36, y, f"{k}: {v}")
            y -= 13
        for k, v in parties.items():
            c.drawString(300, 770 - 13 * (list(parties).index(k)), f"{k}: {v}")
        c.setFont(f, 9)
        y -= 8
        for row in rows:
            c.drawString(36, y, " | ".join(str(x) for x in row))
            y -= 11
        c.showPage()
    c.save()
    return buf.getvalue()


def make_swift_mt707(amend: dict) -> str:
    """SWIFT MT707 조건변경 블록. 26E 차수 / 31D 유효기한 / 44C 선적기한 / 46A·46B 서류요건.

    기획서 §2 표 1: 44C(+15일) 와 31D(+10일) 비대칭 연장 → 실질 제시기한 단축,
    그리고 "DETAILS TO FOLLOW" 비발효 통지를 섞어 발효/비발효를 갈라야 한다.
    """
    lines = [
        "{1:F01SEQAAAAX0000000000}",
        "{2:O707SENDXXXX0000N}",
        "{4:",
        f":26E:{amend['seq_no']}",
        f":40A:{amend.get('form', 'IRREVOCABLE')}",
        f":31D:{amend['expiry_new']}EXW" if amend.get("expiry_place") else f":31D:{amend['expiry_new']}",
        f":44C:{amend['shipment_new']}",
    ]
    if amend.get("details_to_follow"):
        lines.append(":46B:/ADD/DOCUMENTS TO FOLLOW AT A LATER DATE")
    else:
        req = "/".join(amend.get("docs", ["47D", "PHYTO"]))
        lines.append(f":46A:{req}")
    lines.append(f":48:{amend.get('presentation_days', '21')}")
    lines.append(f":49:{amend.get('confirmation', 'WITHOUT')}")
    lines.append(f":72:/INF/{amend.get('reason', 'AMENDMENT DUE TO SHIPMENT DELAY')}")
    lines.append("-000-}")
    return "\n".join(lines)
