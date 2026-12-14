"""
L2 포맷 투영기 · 오피스 문서 (emit_office)
=========================================

기획서 §3.2 / §5.3. 네 가지 포맷을 순수 인메모리로 조립한다:

  .xlsx  Hidden/VeryHidden 시트 + 병합 Sub-Total 행
         → crates/logis-parsers/documents.rs:521 은 sheet_names() 전부를
           worksheet_range() 로 읽는다. SheetVisible 필터가 **없다**(실측 확인).
           그래서 veryHidden 전월 시트가 실제 하류 NmLotGraph 로 흐른다.
  .docx  런 쪼개짐 + <w:del>/<w:ins> + <w:strike/> + (단위) 이월 + 임베디드 직인
         → documents.rs:226-241 이 w:del del_depth / w:strike 를 실제로 추적한다.
  .hwpx  mimetype 선행 ZIP + 4칸 결재란 hp:tbl + cellSpan 병합 + BinData 직인
         → documents.rs:212 가 Contents/section*.xml 을 읽고 hp:tbl/hp:tc 를
           docx 와 같은 표 코드로 재사용한다.
  .hwp   OLE2/CFB 바이너리 + HWPTAG 레코드 + UTF-16LE 문단
         → documents.rs:368 는 CFB 를 파싱하지 않고 raw byte 로 ASCII 런만 긁는다.
           UTF-16LE 한글은 NULInterleave 때문에 이 경로로 추출되지 않는다.
           (그 사실 자체를 manifest 에 expected_extraction="partial" 로 남긴다.)
"""
from __future__ import annotations

import io
import struct
import zipfile
import zlib
from typing import Iterable

W_NS = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'
R_NS = 'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"'

# ZIP 로컬/센트럴 헤더의 date_time 기본값은 **시스템 시각**이다. 그래서 세 번
# 재생성하면 docx·xlsx·hwpx 만 바이트가 달라진다(실측: xlsx 한 파일당 12오프셋
# 차이 = 엔트리 수 × 헤더 6바이트). 재현 빌드 관례대로 ZIP 최소 연도에 고정한다.
ZIP_EPOCH = (1980, 1, 1, 0, 0, 0)


def zput(z: zipfile.ZipFile, name: str, data, compress: int = zipfile.ZIP_DEFLATED) -> None:
    info = zipfile.ZipInfo(name, date_time=ZIP_EPOCH)
    info.compress_type = compress
    info.external_attr = 0o600 << 16           # 권한 비트도 정규화
    z.writestr(info, data)


# ════════════════════════════════════════════════════════════════════════════
# .xlsx
# ════════════════════════════════════════════════════════════════════════════
def _col(i: int) -> str:
    s = ""
    i += 1
    while i:
        i, r = divmod(i - 1, 26)
        s = chr(65 + r) + s
    return s


def _sheet_xml(rows: list[list], merges: list[tuple[int, int, int, int]] | None = None,
               hidden: bool = False) -> bytes:
    """inlineStr-only 시트. merged_cells 는 Sub-Total 더미 행용."""
    out = ['<?xml version="1.0" encoding="UTF-8" standalone="yes"?>',
           '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">']
    if hidden:
        out.append('<sheetFormatPr defaultRowHeight="14.5"/>')
    out.append("<sheetData>")
    for ri, row in enumerate(rows, start=1):
        cells = []
        for ci, val in enumerate(row):
            if val is None or val == "":
                continue
            ref = f"{_col(ci)}{ri}"
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                cells.append(f'<c r="{ref}"><v>{val}</v></c>')
            else:
                t = str(val).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
                cells.append(f'<c r="{ref}" t="inlineStr"><is><t xml:space="preserve">{t}</t></is></c>')
        out.append(f'<row r="{ri}">' + "".join(cells) + "</row>")
    out.append("</sheetData>")
    if merges:
        out.append(f'<mergeCells count="{len(merges)}">'
                   + "".join(f'<mergeCell ref="{_col(c1)}{r1}:{_col(c2)}{r2}"/>'
                             for r1, c1, r2, c2 in merges) + "</mergeCells>")
    out.append("</worksheet>")
    return "".join(out).encode("utf-8")


def make_xlsx(active_sheet: str, active_rows: list[list],
              hidden_sheets: list[tuple[str, str, list[list]]] | None = None,
              subtotal_rows: list[int] | None = None,
              width_cols: int = 12) -> bytes:
    """active_sheet 옆에 state="veryHidden" 전월 복사본 시트를 강제 삽입한다.

    hidden_sheets: [(시트이름, state, rows)]  state ∈ {"hidden","veryHidden"}
    subtotal_rows: 병합 소계 행 인덱스(0-based, active_rows 기준)
    """
    hidden_sheets = hidden_sheets or []
    merges = [(r, 0, r, max(1, width_cols - 1)) for r in (subtotal_rows or [])]

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        zput(z, "[Content_Types].xml",
                   '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                   '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
                   '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
                   '<Default Extension="xml" ContentType="application/xml"/>'
                   '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
                   + "".join(
                       f'<Override PartName="/xl/worksheets/sheet{i + 1}.xml" '
                       f'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
                       for i in range(1 + len(hidden_sheets)))
                   + "</Types>")
        zput(z, "_rels/.rels",
                   '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                   '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                   '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/>'
                   "</Relationships>")
        names = [(active_sheet, "visible")] + [(n, st) for n, st, _ in hidden_sheets]
        sheets = "".join(
            f'<sheet name="{n}" sheetId="{i + 1}"'
            + (f' state="{st}"' if st != "visible" else "")
            + f' r:id="rId{i + 1}"/>' for i, (n, st) in enumerate(names))
        zput(z, "xl/workbook.xml",
                   '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                   f'<workbook {W_NS} {R_NS}><sheets>{sheets}</sheets></workbook>')
        rels = "".join(
            f'<Relationship Id="rId{i + 1}" '
            f'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" '
            f'Target="worksheets/sheet{i + 1}.xml"/>' for i in range(len(names)))
        zput(z, "xl/_rels/workbook.xml.rels",
                   '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                   '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                   + rels + "</Relationships>")
        zput(z, "xl/worksheets/sheet1.xml", _sheet_xml(active_rows, merges))
        for i, (_n, _st, rows) in enumerate(hidden_sheets, start=2):
            zput(z, f"xl/worksheets/sheet{i}.xml", _sheet_xml(rows))
    return buf.getvalue()


def xlsx_sheet_states(data: bytes) -> list[tuple[str, str]]:
    """생성물이 정말 veryHidden 을 담는지 되읽어 확인한다.

    정규식으로 <sheet .../> 를 잡으면 선택 속자(state) 순서에 따라 놓친다.
    ECMA-376 ST_Sheet 의 state 기본값은 visible 이므로 ElementTree 로
    속성을 정확히 읽는다 — 이게 calamine metadata().sheets 가 보는 값이다.
    """
    import xml.etree.ElementTree as ET
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        root = ET.fromstring(z.read("xl/workbook.xml"))
    out = []
    for el in root.iter():
        if el.tag.rsplit("}", 1)[-1] == "sheet":
            out.append((el.get("name"), el.get("state") or "visible"))
    return out


def calamine_would_read(data: bytes) -> list[str]:
    """logis-parsers/documents.rs:521 의 sheet_names() 순회 결과를 재현한다.

    가시성 필터가 없으므로 hidden/veryHidden 까지 전부 returned 된다 —
    GATE_VERY_HIDDEN_SHEET_LEAK_ZERO 가 걸러야 할 실제 유입 경로.
    """
    return [n for n, _ in xlsx_sheet_states(data)]


# ════════════════════════════════════════════════════════════════════════════
# .docx
# ════════════════════════════════════════════════════════════════════════════
def _r(text: str, rpr: str = "") -> str:
    t = (text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))
    return f"<w:r>{f'<w:rPr>{rpr}</w:rPr>' if rpr else ''}<w:t xml:space=\"preserve\">{t}</w:t></w:r>"


def fragmented_number(prefix: str, suffix: str) -> str:
    """단일 발주번호를 복수 XML 런으로 쪼갠다 (부분 편집 흔적, §3.2).

    <w:r><w:t>PO-2026-</w:t></w:r><w:r><w:t>7741</w:t></w:r>
    → 런 병합 전에 도는 정규식은 'PO-2026-' 만 보고 발주번호를 놓친다.
    """
    return _r(prefix) + _r(suffix)


def tracked_price_change(old: str, new: str) -> str:
    """단가 협상 변경추적 흔적: <w:del>/<w:ins> + 취소선 옛 단가.

    documents.rs:226 del_depth 가 이 태그를 실제로 센다 — 그래서 이 함정은
    이론이 아니라 실측 경로다.
    """
    return (
        f'<w:del><w:r><w:rPr><w:strike/></w:rPr>'
        f'<w:delText xml:space="preserve">{old}</w:delText></w:r></w:del>'
        + _r(" → ")
        + f'<w:ins><w:r><w:t xml:space="preserve">{new}</w:t></w:r></w:ins>'
    )


def make_docx(paragraphs: list[str], seal_png: bytes | None = None,
              external_beacon: str | None = None,
              unit_scale_header: str | None = None,
              table: list[list[str]] | None = None,
              page_break_mid_table: bool = False) -> bytes:
    """네 가지 실무 편집 아티팩트를 결합한 .docx.

    unit_scale_header + page_break_mid_table: 1쪽에만 (단위: USD 1,000) 를 적고
      2쪽으로 표가 넘어가며 헤드를 생략하는 TableScaleCarry 배수 이월 검증.
    seal_png: 본문은 디지털 XML, 직인만 word/media/seal.png → EmbeddedOnly 분기.
    external_beacon: <a:blip r:link> + TargetMode="External" 웹 비콘(DigitalHostile).
    """
    body = []
    if unit_scale_header:
        body.append("<w:p>" + _r(unit_scale_header, "<w:b/>") + "</w:p>")
    for p in paragraphs:
        body.append(f"<w:p>{p}</w:p>")
    if table:
        rows = []
        for ri, row in enumerate(table):
            cells = "".join(
                f"<w:tc><w:tcPr><w:tcW w:w=\"2000\" w:type=\"dxa\"/></w:tcPr>"
                + ("<w:p>" + _r(f"({unit_scale_header})" if False else "") + "</w:p>" if False else "")
                + f"<w:p>{_r(c)}</w:p></w:tc>" for c in row)
            head = "<w:trPr><w:tblHeader/></w:trPr>" if ri == 0 else ""
            rows.append(f"<w:tr>{head}{cells}</w:tr>")
            if page_break_mid_table and ri == len(table) // 2 - 1:
                rows.append('<w:p><w:r><w:br w:type="page"/></w:r></w:p>')
        body.append("<w:tbl>" + "".join(rows) + "</w:tbl>")
    pics = ""
    if seal_png is not None:
        # DrawingML: 임베디드 blip (픽셀) + 필요하면 외부 링크 blip
        embed = '<a:blip r:embed="rIdImg"/>' if seal_png is not None else ""
        link = '<a:blip r:link="rIdBeacon"/>' if external_beacon else ""
        pics = (
            '<w:p><w:r><w:drawing><wp:inline xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing">'
            '<a:graphic xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
            '<a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture">'
            '<pic:pic xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture">'
            f'<pic:blipFill>{embed}{link}</pic:blipFill>'
            "</pic:pic></a:graphicData></a:graphic></wp:inline></w:drawing></w:r></w:p>")
        body.append(pics)

    document = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                f'<w:document {W_NS} {R_NS}><w:body>' + "".join(body)
                + '<w:sectPr><w:pgSz w:w="11906" w:h="16838"/></w:sectPr></w:body></w:document>')

    rels = ['<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>']
    if seal_png is not None:
        rels.append('<Relationship Id="rIdImg" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="media/seal.png"/>')
    if external_beacon:
        rels.append(f'<Relationship Id="rIdBeacon" '
                    f'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" '
                    f'Target="{external_beacon}" TargetMode="External"/>')

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        zput(z, "[Content_Types].xml",
                   '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                   '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
                   '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
                   '<Default Extension="xml" ContentType="application/xml"/>'
                   '<Default Extension="png" ContentType="image/png"/>'
                   '<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
                   "</Types>")
        zput(z, "_rels/.rels",
                   '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                   '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                   + "".join(rels) + "</Relationships>")
        zput(z, "word/_rels/document.xml.rels",
                   '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                   '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                   + "".join(rels[1:]) + "</Relationships>")
        zput(z, "word/document.xml", document)
        if seal_png is not None:
            zput(z, "word/media/seal.png", seal_png)
    return buf.getvalue()


# ════════════════════════════════════════════════════════════════════════════
# .hwpx  (OPWPML / OCF)
# ════════════════════════════════════════════════════════════════════════════
HP_NS = ('xmlns:hp="http://www.hancom.co.kr/hwpml/2011/paragraph" '
         'xmlns:hc="http://www.hancom.co.kr/hwpml/2011/core"')


def make_hwpx(title: str, approval_cells: list[str], items: list[list[str]],
              seal_png: bytes | None = None, empty_signature_trap: bool = True) -> bytes:
    """한컴 공개 규격 기반 인메모리 .hwpx (§3.2).

    - 첫 ZIP 엔트리는 mimetype, STORED, 무결성 헤더 없음(OCF 규칙)
    - 4칸 결재란 hp:tbl + 제목용 1×1 장식표
    - 품목 표에 hp:cellAddr / hp:cellSpan 병합
    - 직인은 hp:pic > hc:img binaryItemIDRef="image1"
    - 빈 서명 틀 binaryItemIDRef="" 함정 (파서 안정성 + EmbeddedOnly 분기 동시 검증)
    """
    # ── 4칸 결재란 ──
    appr_tc = "".join(
        f'<hp:tc><hp:cellAddr colAddr="{i}" rowAddr="0"/><hp:cellSpan colSpan="1" rowSpan="1"/>'
        f'<hp:subList><hp:p><hp:run><hp:text>{c}</hp:text></hp:run></hp:p></hp:subList></hp:tc>'
        for i, c in enumerate(approval_cells))
    approval_tbl = (f'<hp:tbl><hp:tblWrap><hp:cellRange><hp:pos x="0" y="0"/>'
                    f'<hp:sz cx="10000" cy="2400"/></hp:cellRange></hp:tblWrap>'
                    f'<hp:tr><hp:tcPr/>{appr_tc}</hp:tr></hp:tbl>')

    # ── 1×1 장식표 ──
    decoy_tbl = (f'<hp:tbl><hp:tr><hp:tc><hp:subList><hp:p><hp:run>'
                 f'<hp:text>{title}</hp:text></hp:run></hp:p></hp:subList></hp:tc></hp:tr></hp:tbl>')

    # ── 품목 표 (병합 셀 포함) ──
    it_rows = []
    for ri, row in enumerate(items):
        tcs = []
        for ci, cell in enumerate(row):
            span = 2 if (ri == len(items) - 1 and ci == 0) else 1
            tcs.append(
                f'<hp:tc><hp:cellAddr colAddr="{ci}" rowAddr="{ri}"/>'
                f'<hp:cellSpan colSpan="{span}" rowSpan="1"/>'
                f'<hp:subList><hp:p><hp:run><hp:text>{cell}</hp:text></hp:run></hp:p></hp:subList>'
                f'</hp:tc>')
            if span > 1:
                tcs.append(f'<hp:tc skip="1"/>')
        it_rows.append("<hp:tr>" + "".join(tcs) + "</hp:tr>")
    items_tbl = "<hp:tbl>" + "".join(it_rows) + "</hp:tbl>"

    # ── 직인 hp:pic + 빈 서명 틀 함정 ──
    pic = ""
    if seal_png is not None:
        pic = ('<hp:run><hp:img><hp:pos x="7000" y="1200"/><hc:img binaryItemIDRef="image1" '
               'origin="para" width="2400" height="2400"/></hp:img></hp:run>')
    empty_trap = ""
    if empty_signature_trap:
        empty_trap = ('<hp:run><hp:img><hp:pos x="8200" y="1200"/><hc:img binaryItemIDRef="" '
                      'origin="para" width="1200" height="800"/></hp:img></hp:run>')

    section = (f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
               f'<hp:section {HP_NS}><hp:subList>'
               f"<hp:p><hp:run><hp:text>{title}</hp:text></hp:run></hp:p>"
               f"{decoy_tbl}{approval_tbl}{items_tbl}"
               f"<hp:p>{pic}{empty_trap}</hp:p>"
               f"</hp:subList></hp:section>")

    hpf = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
           '<opf package-version="5.0" xmlns="http://www.idpf.org/2007/opf">'
           '<manifest><item id="header" href="Contents/header.xml" media-type="application/xml"/>'
           '<item id="section0" href="Contents/section0.xml" media-type="application/xml"/>'
           + ('<item id="image1" href="BinData/image1.png" media-type="image/png"/>'
              if seal_png is not None else "")
           + '</manifest><spine><itemref idref="header"/><itemref idref="section0"/></spine></opf>')

    header = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
              f'<hc:HWPDocument {HP_NS}><hc:docinfo><hc:title>{title}</hc:title></hc:docinfo>'
              "<hc:reflist/></hc:HWPDocument>")

    manifest = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                '<manifest:manifest xmlns:manifest="urn:oasis:names:tc:opendocument:xmlns:manifest:1.0">'
                '<manifest:file-entry manifest:full-path="/" media-type="application/hwp+zip"/>'
                '<manifest:file-entry manifest:full-path="Contents/content.hpf" media-type="application/xml"/>'
                "</manifest:manifest>")

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        # mimetype: 반드시 첫 엔트리 + uncompressed
        zput(z, "mimetype", "application/hwp+zip", compress=zipfile.ZIP_STORED)
        zput(z, "version.xml", "<?xml version=\"1.0\"?><version href=\"5.0.0.0\"/>")
        zput(z, "META-INF/manifest.xml", manifest)
        zput(z, "Contents/content.hpf", hpf)
        zput(z, "Contents/header.xml", header)
        zput(z, "Contents/section0.xml", section)
        if seal_png is not None:
            zput(z, "BinData/image1.png", seal_png)
    return buf.getvalue()


def hwpx_entries(data: bytes) -> list[str]:
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        return z.namelist()


# ════════════════════════════════════════════════════════════════════════════
# .hwp 5.0  (OLE2 / CFB)
# ════════════════════════════════════════════════════════════════════════════
HWP_SIG = b"HWP Document File\x00"
CFB_SIG = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"
NOSTREAM = 0xFFFFFFFF
FREESECT = 0xFFFFFFFE
ENDOFCHAIN = 0xFFFFFFFF
FATSECT = 0xFFFFFFFD
DIFSECT = 0xFFFFFFFC

HWPTAG_BEGIN = 0x10
HWPTAG_PARA_TEXT = 0x0043


def _hwp_record(tag: int, level: int, payload: bytes) -> bytes:
    """32비트 패킹 헤더: tag 10 / level 10 / size 12, size==0xFFF 면 4바이트 확장."""
    size = len(payload)
    if size < 0xFFF:
        hdr = (tag & 0x3FF) | ((level & 0x3FF) << 10) | ((size & 0xFFF) << 20)
        return struct.pack("<I", hdr) + payload
    hdr = (tag & 0x3FF) | ((level & 0x3FF) << 10) | (0xFFF << 20)
    return struct.pack("<II", hdr, size) + payload


def _para_text_runs(runs: list[tuple[str, dict]]) -> bytes:
    """HWPTAG_PARA_TEXT: UTF-16LE 문자열 + 2바이트 속성 헤더."""
    out = b""
    for text, _props in runs:
        utf16 = text.encode("utf-16-le")
        out += struct.pack("<H", 0) + utf16
    return out


def make_hwp5(doc_title: str, lines: list[str], version: bytes = b"\x04\x03\x00\x05",
              compressed: bool = True) -> bytes:
    """OLE2 CFB 하에 FileHeader / DocInfo / BodyTextSection0 를 담는다 (§3.2).

    압축 플래그(bit0=1) + raw-deflate(-15) — 한컴 명세와 같은 조합.
    """
    fh = bytearray()
    fh += HWP_SIG.ljust(32, b"\x00")
    fh += version
    fh += struct.pack("<I", 0x01 if compressed else 0x00)
    fh += b"\x00" * (256 - len(fh))
    fileheader = bytes(fh)

    docinfo = (_hwp_record(0x10, 0, struct.pack("<H", 0x0103))
               + _hwp_record(0x0102, 1, b"\x00" * 16)          # LETTER_BORDER? 자릿수 채움
               + _hwp_record(0x0104, 1, b"\x00" * 20))
    section0 = b""
    for ln in lines:
        section0 += _hwp_record(HWPTAG_BEGIN, 0, b"")
        section0 += _hwp_record(HWPTAG_PARA_TEXT, 1, _para_text_runs([(ln, {})]))

    def maybe(raw: bytes) -> bytes:
        if not compressed:
            return raw
        co = zlib.compressobj(9, zlib.DEFLATED, -15)
        return co.compress(raw) + co.flush()

    streams = {
        "FileHeader": fileheader,          # 비압축
        "DocInfo": maybe(docinfo),
        "BodyText/Section0": maybe(section0),
    }

    # ── 최소 CFB 레이아웃 (v3, 512바이트 섹터) ────────────────────────────────
    #   sector 0 = FAT, sector 1 = Directory, sector 2.. = 스트림 데이터
    SSZ = 512
    names = list(streams)
    n_data = sum(-(-len(streams[n]) // SSZ) for n in names)
    total = 2 + n_data
    assert -(-total // 128) == 1, f"FAT 가 1섹터를 넘습니다(n_data={n_data}) — 큰 문서는 분할 필요"

    fat = [FREESECT] * 128
    fat[0] = FATSECT
    fat[1] = ENDOFCHAIN

    entries = [{"name": "Root Entry", "type": 5, "start": 0xFFFFFFFE, "size": 0}]
    sects: dict[int, bytearray] = {0: bytearray(SSZ), 1: bytearray(SSZ)}
    cursor = 2
    for i, nm in enumerate(names):
        data = streams[nm]
        need = -(-len(data) // SSZ)
        chain = list(range(cursor, cursor + need))
        cursor += need
        for k, s in enumerate(chain):
            sect = bytearray(SSZ)
            chunk = data[k * SSZ:(k + 1) * SSZ]
            sect[:len(chunk)] = chunk
            sects[s] = sect
            fat[s] = chain[k + 1] if k + 1 < len(chain) else ENDOFCHAIN
        entries.append({"name": nm, "type": 2, "start": chain[0], "size": len(data)})

    dirb = bytearray(SSZ)

    def put_dir(idx: int, e: dict) -> None:
        off = idx * 128
        raw = e["name"].encode("utf-16-le")
        nm = raw + b"\x00\x00"
        dirb[off:off + 64] = nm.ljust(64, b"\x00")
        struct.pack_into("<H", dirb, off + 64, len(nm))     # 이름 길이(바이트, NUL 포함)
        dirb[off + 66] = e["type"]
        dirb[off + 67] = 0x00 if e["type"] == 5 else 0x02   # color
        struct.pack_into("<I", dirb, off + 68, NOSTREAM)
        struct.pack_into("<I", dirb, off + 72, NOSTREAM)
        struct.pack_into("<I", dirb, off + 76, NOSTREAM)
        struct.pack_into("<I", dirb, off + 116, e["start"])
        struct.pack_into("<Q", dirb, off + 120, e["size"])

    for i, e in enumerate(entries):
        put_dir(i, e)
    sects[1] = dirb
    sects[0] = bytearray(b"".join(struct.pack("<I", fat[i]) for i in range(128)))

    hdr = bytearray()
    hdr += CFB_SIG                               # 0x00
    hdr += struct.pack("<HH", 0x003E, 0x0003)    # 0x08 minor / major (v3)
    hdr += struct.pack("<H", 0xFFFE)             # 0x0C little-endian
    hdr += struct.pack("<HH", 9, 6)              # 0x0E sector shift / mini shift
    hdr += b"\x00" * 6                           # 0x12 reserved
    hdr += struct.pack("<I", 0)                  # 0x18 num dir sectors (v3 = 0)
    hdr += struct.pack("<I", 1)                  # 0x1C num FAT sectors
    hdr += struct.pack("<I", 1)                  # 0x20 first directory sector
    hdr += struct.pack("<I", 0)                  # 0x24 transaction signature
    hdr += struct.pack("<I", 4096)               # 0x28 mini stream cutoff
    hdr += struct.pack("<I", 0)                  # 0x2C num mini FAT sectors
    hdr += struct.pack("<I", NOSTREAM)           # 0x30 first mini FAT sector
    hdr += struct.pack("<I", 0)                  # 0x34 num DIFAT sectors
    hdr += struct.pack("<I", 0xFFFFFFFF)         # 0x38 first DIFAT sector (없음)
    assert len(hdr) == 0x3C, len(hdr)
    hdr += struct.pack("<I", 0)                  # 0x3C DIFAT[0] = FAT 섹터 0
    while len(hdr) < 512:
        hdr += struct.pack("<I", 0xFFFFFFFF)     # DIFAT[1..108] 미사용
    assert len(hdr) == 512, len(hdr)

    image = bytearray()
    for s in range(max(sects) + 1):
        image += bytes(sects.get(s, bytearray(SSZ)))
    return bytes(hdr) + bytes(image)


def hwp_ascii_runs(data: bytes, min_len: int = 6) -> str:
    """documents.rs:368 의 추출기를 재현 — 실제 파이프라인이 무엇을 보는지 확인.

    ⚠ 실측 결과: 이 경로는 HWPTAG_PARA_TEXT 를 **한 글자도 복원하지 못한다**.
    HWP 본문은 UTF-16LE 이라 ASCII 문자 사이에도 NUL 이 끼고, 루프는 NUL 에서
    런을 자르기 때문이다. 주석의 "추출이 불안정할 수 있음" 은 실제보다 관대한
    표현이고,_body_text 유출은 100% 손실이다. 매니페스트에
    expected_extraction="hwp_binary_body_unrecoverable" 로 등재한다.
    """
    cur, res = [], []
    for b in data:
        if (32 <= b <= 126) or b > 127:
            cur.append(b)
        else:
            if len(cur) > min_len:
                res.append(bytes(cur).decode("latin-1", "replace"))
            cur = []
    if len(cur) > min_len:
        res.append(bytes(cur).decode("latin-1", "replace"))
    return " ".join(res)


def decode_hwp_records(raw: bytes) -> list[tuple[int, int, int]]:
    """32비트 패킹 헤더(tag 10 / level 10 / size 12, 0xFFF 확장) 디코더.

    쓰는 쪽과 읽는 쪽이 같은 표계를 공유해야 함정이 검증 가능하므로
    인코더(_hwp_record) 와 짝으로 둔다.
    """
    out, i = [], 0
    while i + 4 <= len(raw):
        hdr = struct.unpack_from("<I", raw, i)[0]
        tag, level, size = hdr & 0x3FF, (hdr >> 10) & 0x3FF, (hdr >> 20) & 0xFFF
        i += 4
        if size == 0xFFF:
            if i + 4 > len(raw):
                break
            size = struct.unpack_from("<I", raw, i)[0]
            i += 4
        out.append((tag, level, size))
        i += size
    return out
