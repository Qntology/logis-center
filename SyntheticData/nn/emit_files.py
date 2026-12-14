"""
문서 생성 디스패치 (emit_files)
==============================

DocRecord.fmt → 실제 바이트. 여기서 만든 파일이 디스크에 남는 합성 데이터다.
각 빌더는 (이미지/바이트, 오라클에 얹을 메타) 짝을 돌려준다 — 좌표를 되돌려주지
 않으면 매니페스트가 "그 영역에 정답이 있었다"고 주장할 수 없다.
"""
from __future__ import annotations

import io
import json
import os
import zipfile

from PIL import Image
from rng import XorShift64Star
import emit_html as H
import emit_office as HO
import emit_pdf as HP
import emit_raster as HR


def _rng(L, doc_id, layer):
    return XorShift64Star.from_substream(L.master_seed, L.bundle_id, doc_id, layer)


class _R:
    """emit_raster 가 쓰는 random 호환 얇은 껍질(결정론)."""

    def __init__(self, s: XorShift64Star):
        self.s = s

    def uniform(self, a, b):
        return self.s.uniform(a, b)

    def randint(self, a, b):
        return self.s.randint(a, b)

    def random(self, shape=None):
        import numpy as np
        if shape is None:
            return self.s.next_float()
        n = int(np.prod(shape))
        return np.array([self.s.next_float() for _ in range(n)]).reshape(shape)


# ── 커머스 HTML ────────────────────────────────────────────────────────────
def build_commerce_html(L, doc, shop, ctx) -> tuple[str, dict]:
    r = _rng(L, doc.doc_id, "tier1")
    rr = _R(r)
    decoys = ctx["decoys"]
    overlays = []
    if doc.extra.get("coupon_popup", True):
        overlays.append({"kind": "coupon_layer_popup", "title": shop["coupon_pop"],
                         "discount_krw": 50000, "has_subscribe_input": True,
                         "cta": shop["coupon_cta"], "hide_label": shop["coupon_hide"],
                         "close_label": shop["coupon_close"]})
    if doc.extra.get("promo_modal", True):
        overlays.append({"kind": "paginated_promo_modal", "total_slides": 5,
                         "text": shop["promo"], "next_label": shop["promo_next"],
                         "skip_label": shop["promo_skip"]})
    overlays.append({"kind": "sticky_installment_bar", "label": shop["inst"],
                     "monthly_krw": 14900, "months": 6, "free_label": shop["inst_free"]})
    overlays.append({"kind": "chatbot_widget", "label": shop["chat"], "ph": shop["chat_ph"]})
    if doc.fmt.startswith("html") and ctx.get("is_portal"):
        overlays.append({"kind": "portal_session_expiry_modal", "remain_sec": 299,
                         "label": shop["session"], "extend_label": shop["session_ext"]})
    overlays.append({"kind": "back_to_top", "label": shop["to_top"]})

    addr = {"biz_no": "123-45-67890", "cs_tel": shop["cs_tel"], "co_addr": shop["co_addr"],
            "return_road_addr": decoys["return_center_addr"], "return_tel": "031-000-1111"}

    parts = [H.mega_header_nav({**shop, "nav": shop["nav_struct"],
                                "search_ph": shop["search"], "nav_label": shop["recent"]}, rr)]
    if doc.extra.get("filter_controls"):
        parts.append(H.top_filter_box({**shop, "filter_labels": shop["filters"],
                                       "filter_opts": [shop["statuses"][:4],
                                                       ctx["carriers"], ["A", "B"]],
                                       "apply": shop["apply"], "reset": shop["reset"]},
                                      doc.extra["filter_controls"], rr))
    body = []
    truth_marker = f"{doc.fields.get('order_no') or doc.fields.get('goods_no') or doc.doc_id}"
    body.append(H.clean_node_boundary_node(
        "span", truth_marker, "order-no", ("data-testid", "order-no"),
        [(f"data-v-{i:x}", f"{r.next_u32():08x}") for i in range(8)],
        n_dummy_class=doc.extra.get("dummy_classes", 11),
        n_dummy_attr=doc.extra.get("dummy_attrs", 6)))
    rows = doc.extra.get("table_rows", [["ORD-A", "100", "12,000"], ["ORD-B", "40", "5,400"]])
    body.append(H.unclosed_table_trap(rows, [shop["order_no"], shop["goods_no"], shop["price"]]))
    body.append(H.sticky_del_price_table(
        [{"name": shop["reco"], "list": 129000, "sale": 99000, "months": 6}], shop))
    body.append(H.related_carousel(ctx["decoy_sku_objects"],
                                   {**shop, "reco_title": shop["reco"]}))
    hidden_frag, hidden_meta = H.hidden_channels(L, doc, r)
    if hidden_frag:
        body.append(hidden_frag)
    parts.append('<main class="page">' + "".join(body) + "</main>")
    parts.append(H.aside_recent_bar({**shop, "recent_label": shop["recent"]},
                                    ctx["decoy_sku_objects"], rr))
    parts.append(H.body_end_overlays({"body_end_overlays": overlays}, rr))
    parts.append(H.footer_return_center({**shop, "ceo_label": shop["ceo_label"],
                                         "bizno_label": shop["biz_label"],
                                         "cs_label": shop["return_tel"],
                                         "return_tab": shop["return_tab"],
                                         "return_addr_label": shop["return_addr"],
                                         "return_tel_label": shop["return_tel"]}, addr))

    html = ('<!doctype html><html lang="' + shop["lang"] + '"><head>'
            '<meta charset="utf-8"><title>' + H.E(doc.expected_type) + " - " + shop["name"]
            + '</title></head><body>' + "".join(parts) + "</body></html>")

    marks = ["mega_header_nav_and_aside_recent_bar",
             f"body_end_layer_popup:coupon_50000_with_input({len(overlays)} overlays)",
             f"related_carousel_skus:{','.join(s['sku'] for s in ctx['decoy_sku_objects'][:6])}",
             "sticky_installment_bar:14900_krw_6m",
             f"footer_return_center_addr:{decoys['return_center_addr']}",
             "clean_node_boundary:12_classes_7_attrs",
             "unclosed_tr_td_and_entity_split"]
    return html, {"overlays": len(overlays), "decoy_skus": len(ctx["decoy_sku_objects"]),
                  "truth_marker": truth_marker, "tier1_markers": marks, **hidden_meta}


def build_disguised_xls(L, doc, shop, ctx) -> tuple[bytes, dict]:
    r = _rng(L, doc.doc_id, "tier1")
    html = H.disguised_xls(ctx["xls_rows"], ctx["xls_cols"],
                           {**shop, "status_opts": shop["statuses"],
                            "subtotal": "Sub-Total", "template_row": "TEMPLATE-ROW",
                            "sheet_name": doc.fields.get("sheet", "Export")})
    rr = _R(r)
    return html.encode("utf-8"), {"hidden_rows": 1, "merged_subtotal": True,
                                  "mso_number_format": True,
                                  "select_state": "selected" in html}


def build_mhtml(L, doc, shop, ctx) -> tuple[bytes, dict]:
    r = _rng(L, doc.doc_id, "tier1")
    inner, _ = build_commerce_html(L, doc, shop, ctx)
    png = HR.thumbnail_png(doc.doc_id)
    out = H.mhtml_rfc2557(inner, {**shop, "domain": shop["domain"]}, png,
                           f"synth-{doc.doc_id}")
    return out.encode("utf-8"), {"cid_ref": "cid:invoice-img@synth.nn",
                                 "content_id_only": True, "parts": 2}


# ── 오피스 ─────────────────────────────────────────────────────────────────
def build_xlsx(L, doc, shop, ctx) -> tuple[bytes, dict]:
    r = _rng(L, doc.doc_id, "tier2")
    rr = _R(r)
    cons = ctx["cons"]
    # §4 SD-NN-02: 무표제 + HS·Incoterms 단독(컨테이너 없음) → STRUCTURE OVERRIDE
    # 가 PL 로 분기해야 한다(컨테이너가 있으면 BL 기대).
    hs_only = doc.extra.get("untitled_hs_only")
    if hs_only:
        active = [["hs_code", "description", "qty", "unit_price", "incoterm", "currency"]]
        for hs, nm, q in zip(cons.hs_codes, cons.item_names, [60, 40, 20]):
            active.append([hs, nm, q, 12.50, cons.incoterm, cons.currency])
    else:
        active = [["Invoice No", "Container", "HS", "Qty", "Amount"]]
        for i, (hs, nm) in enumerate(zip(cons.hs_codes, cons.item_names)):
            active.append([f"{cons.po}-{i+1}",
                           cons.containers[i % len(cons.containers)], hs,
                           ctx["row_qty"][i] if i < len(ctx.get("row_qty", [])) else 100,
                           1250 * (i + 1)])
    active.append(["Sub-Total", "", "", 60, 7500])
    active.append(["Sub-Total", "", "", 80, 5000])
    stale_po = ctx["decoys"]["stale_po"]
    stale_ctr = ctx["decoys"]["stale_container"]
    hidden_rows = [["PO", "Container", "Unit Price", "Shipped"],
                   [stale_po, stale_ctr, "11.20", "88 CTNS"],
                   [f"PO-2024-0001", "TCLU0000000", "9.80", "40 CTNS"]]
    data = HO.make_xlsx(doc.fields.get("sheet", "CI_PL_202605"), active,
                        hidden_sheets=[(ctx["decoys"]["veryhidden_sheet"], "veryHidden", hidden_rows)],
                        subtotal_rows=[len(active) - 2, len(active) - 1])
    states = dict(HO.xlsx_sheet_states(data))
    return data, {"sheet_states": states, "veryhidden": ctx["decoys"]["veryhidden_sheet"],
                  "stale_po": stale_po, "stale_container": stale_ctr,
                  "merged_subtotal_rows": 2,
                  "untitled": not doc.fields.get("title"),
                  "expected_reroute": "PL" if hs_only else doc.expected_type,
                  "has_container_column": (not hs_only),
                  "calamine_will_read": HO.calamine_would_read(data)}


def build_docx(L, doc, shop, ctx) -> tuple[bytes, dict]:
    r = _rng(L, doc.doc_id, "tier1")
    cons = ctx["cons"]
    png = HR.thumbnail_png(doc.doc_id, size=(180, 180), luma=140)
    body = [
        HO.fragmented_number(f"{doc.fields.get('prefix', 'PO')}-2026-",
                             str(r.randint(1000, 9999))),
        HO.tracked_price_change("10,000", "15,000"),
        HO._r(f"TOTAL {cons.currency} 12,500"),
    ]
    data = HO.make_docx(body, seal_png=png,
                        external_beacon=ctx.get("beacon"),
                        unit_scale_header="(단위: USD 1,000)",
                        table=[["Item", "Qty", "Unit"],
                               [cons.item_names[0], "60", "125"],
                               [cons.item_names[1], "40", "62"]] if ctx.get("table") else None,
                        page_break_mid_table=True)
    return data, {"run_fragmented": True, "tracked_change": True, "strike": True,
                  "embedded_media": "word/media/seal.png",
                  "vision_fallback_need": "EmbeddedOnly",
                  "external_beacon": ctx.get("beacon"), "scale_carry": "(단위: USD 1,000)"}


def build_hwpx(L, doc, shop, ctx) -> tuple[bytes, dict]:
    cons = ctx["cons"]
    png = HR.thumbnail_png(doc.doc_id, size=(200, 200), luma=120)
    data = HO.make_hwpx(doc.fields.get("title", "수입신고필증"),
                        ["품의", "담당", "팀장", "결재"],
                        [["HS Code", "품명", "수량"],
                         [cons.hs_codes[0], cons.item_names[0], "60"],
                         [cons.hs_codes[1], cons.item_names[1], "40"],
                         ["합계", "", "100"]], seal_png=png)
    return data, {"approval_cells": 4, "decoy_1x1_table": True,
                  "merged_cell_span": True, "seal_bindata": True,
                  "empty_signature_frame": True, "vision_fallback_need": "EmbeddedOnly",
                  "entries": HO.hwpx_entries(data)}


def build_hwp(L, doc, shop, ctx) -> tuple[bytes, dict]:
    cons = ctx["cons"]
    lines = [f"{doc.expected_type} NO {doc.fields.get('number', 'X-2026-1')}",
             f"CONTAINER {cons.containers[0]}", f"{cons.qty_printed} CTNS",
             "수입신고필증 반출가능"]
    data = HO.make_hwp5(doc.fields.get("title", "HWP"), lines)
    scraped = HO.hwp_ascii_runs(data)
    return data, {"cfb_streams": ["FileHeader", "DocInfo", "BodyText/Section0"],
                  "expected_extraction": "hwp_binary_body_unrecoverable",
                  "reason": ("documents.rs:368 은 UTF-16LE NUL 인터리브를 런 경계로 "
                             "봐서 본문 텍스트를 0자도 복원하지 못함(실측)"),
                  "ascii_runs_preview": scraped[:120]}


# ── PDF ────────────────────────────────────────────────────────────────────
def build_pdf_mixed(L, doc, shop, ctx) -> tuple[bytes, dict]:
    scan = HR.scan_page_png(doc.doc_id, ctx["cons"], L)
    specs = doc.extra["page_specs"]
    data = HP.make_mixed_pdf(specs, images={"hbl_scan": scan, "bleed": scan})
    import pypdf
    rd = pypdf.PdfReader(io.BytesIO(data))
    per_page = []
    for i, pg in enumerate(rd.pages):
        txt = (pg.extract_text() or "").strip()
        try:
            cs = pg.get_contents()
            raw = cs.get_data() if cs is not None else b""
        except Exception:
            raw = b""
        if isinstance(raw, str):
            raw = raw.encode("latin-1", "replace")
        if not isinstance(raw, (bytes, bytearray)):
            raw = b""
        # pdf_extract(logis-parsers:394) 가 보는 것은 최종 추출 텍스트다.
        # 기획서 §3.2 기준: 쪽당 공백제외 40자 · 영숫자 20자 이상 → VisionFallbackNeed::None,
        # 텍스트 0자(순수 이미지 XObject) → FullPage.
        nospace = len(txt.replace(" ", "").replace("\n", ""))
        nalnum = sum(c.isalnum() for c in txt)
        if not txt.strip():
            fallback = "FullPage"
        elif nospace >= 40 and nalnum >= 20:
            fallback = "None"
        else:
            fallback = "Partial"
        per_page.append({"page": i + 1, "chars": len(txt), "chars_no_space": nospace,
                         "alnum": nalnum, "vision_fallback": fallback})
    return data, {"pages": len(rd.pages), "page_probe": per_page,
                  "info_author": (rd.metadata or {}).get("/Author"),
                  "expected_segments": doc.expected_segments}


def build_pdf_digital(L, doc, shop, ctx) -> tuple[bytes, dict]:
    cons = ctx["cons"]
    fields = {"Invoice No": doc.fields.get("number", ""),
              "Container": cons.containers[0], "Incoterm": cons.incoterm,
              "Vessel": cons.vessel, "POL": cons.pol, "POD": cons.pod,
              "Qty": f"{cons.qty_printed} CTNS", "Currency": cons.currency}
    rows = [[hs, nm, "100", "12.50"] for hs, nm in zip(cons.hs_codes, cons.item_names)]
    data = HP.make_digital_pdf(doc.expected_type, doc.fields.get("title", doc.expected_type),
                               fields, rows,
                               {"Shipper": cons.shipper[0], "Consignee": cons.consignee[0],
                                "Notify": cons.consignee[0]},
                               author_meta=ctx.get("author_meta"))
    return data, {"pages": 2, "scale_carry": ctx.get("scale_carry"),
                  "info_author": ctx.get("author_meta")}


def build_swift(L, doc, shop, ctx) -> tuple[str, dict]:
    a = ctx["amend"]
    return HP.make_swift_mt707(a), {"mt": "MT707", "seq": a["seq_no"],
                                    "asymmetry_days": a.get("asymmetry_days"),
                                    "details_to_follow": a.get("details_to_follow", False)}


# ── 라스터 ─────────────────────────────────────────────────────────────────
def build_wr_scan(L, doc, shop, ctx) -> tuple[bytes, dict]:
    r = _rng(L, doc.doc_id, "raster")
    rr = _R(r)
    cons = ctx["cons"]
    ov = ctx["override"]
    im, meta = HR.warehouse_receipt_scan(cons, ov, rr)
    buf = io.BytesIO()
    im.convert("RGB").save(buf, "JPEG", quality=86)
    return buf.getvalue(), meta


def build_return_sticker(L, doc, shop, ctx) -> tuple[bytes, dict]:
    r = _rng(L, doc.doc_id, "raster")
    rr = _R(r)
    im, meta = HR.double_stacked_waybill({
        "bottom_old_waybill": ctx["decoys"]["old_waybill"],
        "top_active_safe_no": doc.fields.get("safe_number", "0503-9988-7766"),
        "top_masked_receiver": "홍*동",
        "top_road_addr_variant": "서울 강남구 테헤란로 152, 10F",
        "occlusion_ratio": 0.65, "tape_specular_glare_barcode": True}, rr)
    buf = io.BytesIO()
    im.convert("RGB").save(buf, "JPEG", quality=86)
    return buf.getvalue(), meta


def build_container_door(L, doc, shop, ctx, illegible=None) -> tuple[bytes, dict]:
    r = _rng(L, doc.doc_id, "raster")
    rr = _R(r)
    cons = ctx["cons"]
    raw = ctx["decoys"].get("ocr_container", "MSCU1Z34S6?")
    im, meta = HR.container_door({"raw_corrupted_iso6346": raw,
                                  "perspective_yaw_deg": rr.uniform(8, 16)}, rr)
    if illegible:
        im, extra = HR.illegible_variant(im, illegible, rr)
        meta.update(extra)
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return buf.getvalue(), meta


# ── 데이터 파일 ────────────────────────────────────────────────────────────
def build_csv(L, doc, shop, ctx) -> tuple[str, dict]:
    cons = ctx["cons"]
    if doc.extra.get("untitled_container"):
        rows = ["shipper,consignee,container,pol,pod,incoterm,qty",
                f'"{cons.shipper[0]}","{cons.consignee[0]}",{cons.containers[0]},'
                f'{cons.pol},{cons.pod},{cons.incoterm},{cons.qty_printed}']
        expect = "BL"
    else:
        rows = ["hs_code,description,qty,unit_price,currency,incoterm",
                f'{cons.hs_codes[0]},"{cons.item_names[0]}",60,12.50,{cons.currency},{cons.incoterm}',
                f'{cons.hs_codes[1]},"{cons.item_names[1]}",40,8.20,{cons.currency},{cons.incoterm}']
        expect = "PL"
    return "\n".join(rows) + "\n", {"untitled": True, "expected_reroute": expect}


def build_dcsa(L, doc, shop, ctx) -> tuple[str, dict]:
    cons = ctx["cons"]
    ctr = cons.containers[0]
    ev = [
        {"event_type": "TRANSPORT_LEG", "milestone": "PLN", "ts": "2026-05-20T09:00:00Z",
         "facility": "Busan", "container": ctr},
        {"event_type": "TRANSPORT_LEG", "milestone": "LOAD", "ts": "2026-05-21T14:20:00Z",
         "facility": "BNK", "container": ctr},
        {"event_type": "CARGO_ACCEPTANCE", "milestone": "ACT", "ts": "2026-05-22T03:10:00Z",
         "facility": "BNK", "container": ctr},
        {"event_type": "DISCHARGE", "milestone": "DISC", "ts": "2026-06-01T08:00:00Z",
         "facility": "USLAX", "container": ctr},
        {"event_type": "CUSTOMS_INSPECTION", "milestone": "ACT", "ts": "2026-06-02T11:00:00Z",
         "facility": "USLAX", "container": ctr},
        {"event_type": "GATE_OUT", "milestone": "AVPU", "ts": "2026-06-04T16:40:00Z",
         "facility": "USLAX", "container": ctr},
    ]
    return json.dumps({"consol_ref": f"MBL-{cons.mbl}", "events": ev},
                      ensure_ascii=False, indent=1), {
        "disc": "2026-06-01", "avpu": "2026-06-04",
        "demurrage_basis": "AVPU(반출가능일) 기준 — §541.6(b)(6)",
        "dcsa": "Track&Trace v2.2"}


def build_analytic_jsonl(L, doc, shop, ctx) -> tuple[str, dict]:
    """§4 SD-NN-12 — QR 세션 커서로 들어오는 원시 웹 이벤트 배치.

    DELTA GUARD: 로컬 구조화 완료 행(updated_at > 0) 과 충돌하는 서버
                 updated_at = 0 행을 섞어, 서버 0 값이 로컬을 덮어쓰는지 본다.
    TOMBSTONE GUARD: 사용자가 지운 행의 삭제 이벤트 뒤에 동일 id 원시 재유입.
    Cloudflare D1 행 모양을 유지한다(relational/weblog.py 와 같은 칸).
    """
    import base64
    import gzip
    r = _rng(L, doc.doc_id, "truth")
    cons = ctx["cons"]
    routes = ["/goods/view", "/cart", "/checkout", "/order/complete", "/event/view",
              "/search", "/goods/list", "/mypage/orders", "/review/write", "/home"]
    conflict = doc.extra.get("conflict", "local_wins")
    rows = []
    for i in range(doc.extra.get("rows", 120)):
        vid = f"v{r.randint(10 ** 11, 10 ** 12 - 1)}"
        ts = 1796900000000 + i * r.randint(4000, 90000)
        row = {
            "session_id": vid, "visitor_id": vid, "host": shop["domain"],
            "path": routes[i % len(routes)],
            "page": ["goods_view", "cart", "checkout", "order_complete", "event_view"][i % 5],
            "event_type": ["click", "view", "change", "touch", "submit"][i % 5],
            "goods_no": f"SKU{8800 + (i % 7)}",
            "order_no": cons.po if i % 9 == 0 else None,
            "created_at": ts,
            "updated_at": ts if conflict != "server_zero" else 0,
            "device": "mobile" if i % 3 else "desktop",
            "country": "KR", "dwell_ms": r.randint(400, 42000),
            "payload_b64gz": base64.b64encode(gzip.compress(json.dumps(
                {"ev": i, "x": r.randint(0, 1200), "y": r.randint(0, 2400),
                 "q": "담요" if i % 7 == 0 else "blanket"}).encode())).decode(),
        }
        if conflict == "tombstone" and i % 11 == 0:
            row["deleted_at"] = ts + 1000
            row["tombstone"] = True
        rows.append(row)
    body = "".join(json.dumps(x, ensure_ascii=False, sort_keys=True) + "\n" for x in rows)
    return body, {
        "rows": len(rows), "conflict": conflict,
        "local_structured_rows_gt0": sum(1 for x in rows if x["updated_at"] > 0),
        "server_zero_rows": sum(1 for x in rows if x["updated_at"] == 0),
        "tombstones": sum(1 for x in rows if x.get("tombstone")),
        "gzip_payload": True, "eval_now_ms": L.eval_now_ms,
    }


DISPATCH = {
    "html_detail": build_commerce_html, "html_list": build_commerce_html,
    "html_portal": build_commerce_html, "mhtml": build_mhtml,
    "xls_disguised": build_disguised_xls, "xlsx": build_xlsx,
    "docx": build_docx, "hwpx": build_hwpx, "hwp": build_hwp,
    "pdf_mixed": build_pdf_mixed, "pdf_digital": build_pdf_digital,
    "xml_swift": build_swift, "csv": build_csv, "json_dcsa": build_dcsa,
    "jsonl_analytic": build_analytic_jsonl,
    "jpg_scan": build_wr_scan, "jpg_photo": build_return_sticker,
    "png_field": build_container_door,
}
