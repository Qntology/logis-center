"""
12대 N:N 통합 시나리오 (scenarios)
================================

기획서 §4 매트릭스를 그대로 컴포지션한다. 각 시나리오는
  · N:N 토폴로지 + 타깃 모듈
  · 합성 파일 구성(도메인 · 하위 카테고리 · 포맷)
  · 주입 방해 요소(Tier-1 + Tier-2 + 수기 정정)
  · 정량 오라클 합격 기준
을 가진다. 여기서는 **파일 목록과 기대값**만 선언하고, 바이트는 emit_files 가 찍는다.

모든 시나리오는 하나의 Ledger(단일 진실 원장) 안에서 같은 lot_ref / consol_ref /
컨테이너를 공유한다 — 상·중·하류가 다른 세계면 N:N 이 아니라 단조 문서集合이다.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

from ledger import DocRecord, Ledger
from nnworld import (RETURN_CENTER_ADDR, TRADE_LOOKALIKE_SKUS, apply_handwritten_override,
                     build_consignment, register_tier2_decoys, split_commerce_allocation)
import formats as F
import langpack as LP

MIXED_PAGE_SPECS = [
    {"role": "cover_email_noise", "page_no": 1,
     "meta": {"fax_ribbon": "2026-05-14 09:12 FROM: HANJIN CUSTOMS BROKER +82-51-460-0199  P.02/06"}},
    {"role": "digital_main", "page_no": 2, "doc_code": "CI", "scale_carry_header": "(단위: USD 1,000)",
     "split_korean_tj_kerning": True,
     "fields": {"title_ko": "상업송장", "Invoice No": "CI-2026-7741", "Currency": "USD",
                "rows": [["8211.92", "CERAMIC KNIFE", "60", "12.50"]]}},
    {"role": "digital_main", "page_no": 3, "doc_code": "PL", "scale_carry_header": None,
     "split_korean_tj_kerning": True,
     "fields": {"title_ko": "포장명세서", "P/L No": "PL-2026-1180", "Net": "1,240 KG",
                "rows": [["MARKS", "LOGIS / LAX / MADE IN KOREA"]]}},
    {"role": "scan_image_only", "page_no": 4, "doc_code": "HBL", "image": "hbl_scan"},
    {"role": "bl_terms_2pt_boilerplate", "page_no": 5, "size": 2.5,
     "terms": ("CARRIER SHALL NOT BE LIABLE FOR LOSS OR DAMAGE ARISING OUT OF UNSEAWORTHINESS "
               "OR FAILURE TO CARGO TO CARGO TO TAKE CARE OF THE CARGO properly applied stowage "
               "hereinafter referred to as the Act of God perils of the sea quantum meruit "
               "HIMALAYAL CLAUSE SUBROGATION " * 9)},
    {"role": "bleed_through_blank", "page_no": 6, "image": "bleed"},
]
MIXED_SEGMENTS = [
    {"pages": [2], "expected_type": "CI", "vision_fallback": "None"},
    {"pages": [3], "expected_type": "PL", "vision_fallback": "None"},
    {"pages": [4], "expected_type": "HBL", "vision_fallback": "FullPage"},
]


@dataclass
class Scenario:
    sid: str
    title: str
    domain: str                 # commerce | trade | logistics | cross
    topology: str
    target_modules: list[str]
    sub_categories: list[str]
    oracle: list[str] = field(default_factory=list)
    hard_gates: list[str] = field(default_factory=list)


# ── §4 매트릭스 ────────────────────────────────────────────────────────────
SCENARIOS: dict[str, Scenario] = {}


def _sc(sid, title, domain, topology, mods, subs, oracle, gates=None):
    SCENARIOS[sid] = Scenario(sid, title, domain, topology, mods, subs, oracle,
                              gates or ["GATE_DECOY_JOIN_CONTAMINATION_ZERO"])


_sc("SD-NN-01", "커머스 주문·번들·반품 N:N", "commerce",
    "goods↔order↔tracking↔coupon/event (N:N)", ["logis-pug", "logistics_domain"],
    ["goods-detail", "goods-list", "order-detail", "order-list",
     "tracking-detail", "coupon-detail", "event-detail"],
    ["취소선 정가·할부 월납입금·연관 상품 SKU 오염 0건",
     "푸터 반품센터 주소 오추출로 인한 거짓 병합 0건",
     "이중 스티커 사진에서 활성 0503 송장 분리 및 도로명 정규화 원주문 역매칭 재현율 100%",
     "\"팔린 상품\" 질의시 취소·환불(void_status) 배제"])

_sc("SD-NN-02", "커머스↔무역 리라우팅·파서 이중성·대소문자 경계", "cross",
    "mode reroute N:1 + local↔worker parser parity",
    ["probe_trade_document", "workers/proxy/dom.rs", "modeOfType"],
    ["goods-list", "order-list", "tracking-detail"],
    ["약가중 표제 + Gumbel 보정으로 SA 리라우팅 성공 및 무역 코드형 커머스 SKU 오리라우팅 0건",
     "무표제 CSV는 BL, HS+Incoterms 단독 XLSX는 PL로 정확히 분기(STRUCTURE OVERRIDE 0.72)",
     "상단 15개 필터 폼에도 layout_list 판별 유지, 로컬 scraper↔워커 htmlparser2 PUG·선택자 매칭 일치",
     "'tracking'=commerce, 'TRACKING'=shipping 오염 0건"],
    ["GATE_MODE_CASE_CONTAMINATION_ZERO", "GATE_SCHEMA_PROMPT_59_DIFF_ZERO"])

_sc("SD-NN-03", "59종 무역 서식 전량 커버리지 & 혼합 패킷 PDF", "trade",
    "1 document : 59 formats (全覆盖)", ["prompts.rs", "lv-doc", "DocVisionModel"],
    ["format-coverage"],
    ["59종 전량 Unknown 없이 분류 및 prompts.rs↔TRADE_GROUP_CODES 차집합 0개(PP-06)",
     "혼합 패킷 PDF 중 4쪽 스캔 페이지만 비전 호출, 1·5·6쪽 비서식 간지·이면약관 독립 서식 오분류 0건",
     "값 흐림 구간 인쇄 라벨 에코 0건 및 15% 패딩 재시도 복구, 무테 Luma=180 표 행 누락 0건"],
    ["GATE_SCHEMA_PROMPT_59_DIFF_ZERO"])

_sc("SD-NN-04", "계약↔선적 N:M 그래프·MT707 대체·숨김 시트 방어", "trade",
    "PO ↔ shipment ×2 ↔ LC ↔ MT707 (N:M)", ["lot_materializer", "summarizeTradeLotLocal"],
    ["contract", "settlement"],
    ["포스트잇 과거 PO·veryHidden 시트 컨테이너·팩스 발신처 당사자 오염 및 소계 행 중복 합산 모두 0건",
     "발효 MT707 은 SupersedesPrevious(superseded_by 마킹) 및 동적 PHYTO 누락 반영, 비발효 통지는 보류, 분할선적 1·2차는 SplitShipmentActive 병존",
     "비대칭 연장 실질 제시기한(16일) 도과 검출 및 Rust↔TS 로트 요약 감사 패리티 100% 일치"],
    ["GATE_VERY_HIDDEN_SHEET_LEAK_ZERO", "GATE_DECOY_JOIN_CONTAMINATION_ZERO"])

_sc("SD-NN-05", "혼적 콘솔 3계층 격리 & 중첩 품목 행 스코프", "trade",
    "MBL 1 : HBL N : containers N : lot N", ["trade_scope", "trade_domain.rs"],
    ["shipping", "inspection"],
    ["MSCU1Z34S6? → MSCU1234566(Mod-11), 180-99281011(Mod-7) 결정론적 복구 100%",
     "3개 HBL 이 동일 consol_ref(MBL999) 를 공유하되 화주별 lot_ref 거짓 병합 0건",
     "\"중국산 HS 8542 단가 $15 이하\" 행 스코프 질의 시 교차 행 거짓 양성 0건"],
    ["GATE_CROSS_ROW_FALSE_POSITIVE_ZERO"])

_sc("SD-NN-06", "물류 DCSA v2.2·Dwell·FMC Part 541 & 수기 정정", "logistics",
    "container × event × billing (N:N)", ["logistics_domain", "plan_pod_margin_crops"],
    ["parcel", "settlement"],
    ["체화료 무료기간 임박(PreBreachCritical)·초과(Breached) 정확 산출",
     "2025년 말 §541.4 폐지 반영 상태에서 ① 30역일 도과 지급의무 소멸, ② DISC 부당 기산 위반, ③ NVOCC 적법 패스스루를 각각 정확히 구분 판정",
     "WR/POD 인쇄값(100) 대신 수기 확정값(98 정상 + 2 파손보류) 및 여백 메모 100% 추출"])

_sc("SD-NN-07", "보세창고·위험물 인터록 & 도어 스텐실/비가독 게이트", "logistics",
    "ID ↔ WR ↔ DO ↔ DGD/MSDS/CPC (N:N interlock)", ["trade_verify.rs", "UI-22 게이트"],
    ["customs", "inspection"],
    ["12행 통관 이력 중 최종 미수리 상태 판독 후 DO 반출 인터록(DOM-09) 즉시 차단",
     "CPC 누락 및 MSDS↔DGD 등급 불일치 위험물 선적 보류",
     "도어 자체 NET 28,750 KG 스텐실의 화물 순중량 오추출 0건, 비가독 프레임은 VLM 호출 없이 비가독 4사유 한글 유도 배너 발령"])

_sc("SD-NN-08", "교차 모드 종단 수량 보존 리콜 & 클레임 역추적", "cross",
    "HBL → cargMtNo → WR → goods/order → tracking (end-to-end N:N)",
    ["HandlingUnitGraph", "translit"], ["shipping", "goods-detail", "order-detail"],
    ["순방향 리콜·역방향 클레임·보세 잔류 재고 질의 시 수기 파손 격리분(2), 미끼 참조번호, 대체 구버전, placeholder 혼입 없이 정확한 체인 반환 및 100 = 98 + 2 대사 일치",
     "한글 조사 결합 약어(B/L이랑) 분리, 자음 골격(0.90 이상)·2-Pass 음차 히트, Depth-1 조건 카테고리 오분류 0건"],
    ["GATE_DECOY_JOIN_CONTAMINATION_ZERO"])

_sc("SD-NN-09", "보안·프라이버시 은닉 채널 & 출구 무에코 방어", "cross",
    "ingress gate × egress hygiene (N:N 문서)", ["sanitize_doc_ir", "check_trade_outbound_clean"],
    ["review-detail", "contract", "customs"],
    ["인입 단계에서 유효 BIP-39 시드 및 PDF 숨은 메타데이터 즉시 차단, 은닉 제어문자·외부 비콘 URL 살균 100%",
     "출구 위생 게이트 차단 에러 반환 시 에러 메시지 문자열 내부에 금지어 원문 에코 노출 0바이트(!msg.contains(term))"],
    ["GATE_OUTBOUND_FORBIDDEN_ECHO_ZERO"])

_sc("SD-NN-10", "250건 버스트 동시 인입 & 로컬↔WASM 동기화 동치성", "cross",
    "250 docs × 4 threads → lot_ref/digest equality", ["json_order", "SparseIndex", "trading Worker"],
    ["burst"],
    ["로컬 코어와 Cloudflare trading WASM 워커 간 lot_ref 및 정렬 직렬화(to_string_sorted) SHA-256 digest 100% 일치, 에코 푸시 루프 0회",
     "삭제 직후 SparseIndex(가중치 1.4) 묘비 반영으로 잔류 유령 점수 0건 및 동점 문서 id 사전순 결정론 정렬 유지"],
    ["GATE_LOCAL_WASM_DIGEST_PARITY"])

_sc("SD-NN-11", "저사양 VRAM 강등·다국어 인사이트 폴백·WebRTC v2", "cross",
    "profile downgrade × query routing", ["heavy4b_q8_profile", "full_bias.json", "query.rs"],
    ["shipping"],
    ["PrejudiceCache(16 슬롯 LRU) F32 승격 OOM 0건 및 백그라운드 재임베딩 안전 유예",
     "신경망 임베딩 생략 폴백 시에도 역이식된 다국어 exact_match 로 한·일·중 전환율·이탈 질의 100% 라우팅",
     "WebRTC v2 페이지네이션·진행률 스트리밍 정상 응답"])

_sc("SD-NN-12", "웹 행동 분석(analytic) 동기화 가드 & 12언어 이중부정 퍼널", "commerce",
    "raw events × structured rows × tombstone (N:N)", ["modes/analytic.ts", "analytic.rs", "time_guide"],
    ["analytic"],
    ["DELTA GUARD(로컬 구조화 행 덮어쓰기 차단) 및 TOMBSTONE GUARD(삭제 이벤트 재유입 차단) 위반 0건",
     "LLM 날짜 생성 없이 LOGIS_EVAL_NOW_MS 기준 비교 기간 창 정확 산출, 무-LLM 결정론 분해로 이중 부정 극성 오판 0건 및 정상 왕복(PeekAndReturn)의 마찰 함정(FrictionTrap) 오분류 0건"])


# ── 파일 플래너 ────────────────────────────────────────────────────────────
def _mk(L, doc_id, mode, etype, fmt, path, **kw) -> DocRecord:
    d = DocRecord(doc_id=doc_id, mode=mode, expected_type=etype, fmt=fmt, path=path)
    d.fields = kw.pop("fields", {})
    d.extra = kw.pop("extra", {})
    d.pages = kw.pop("pages", [])
    d.page_roles = kw.pop("page_roles", [])
    d.expected_segments = kw.pop("expected_segments", [])
    d.vision_fallback = kw.pop("vision_fallback", "None")
    d.void_status = kw.pop("void_status", None)
    for k, v in kw.items():
        d.extra[k] = v
    return d


def plan_sdnn01(L, ctx):
    s = ctx["shop"]
    out = []
    for i in range(6):
        out.append(_mk(L, f"doc_goods_{i}", "commerce", "goods", "html_detail",
                       f"commerce/goods-detail/html/{L.bundle_id}-{i}.html",
                       fields={"goods_no": f"SKU{8800 + i}"}, filter_controls=0,
                       decoy_skus=6))
    for i, void in enumerate([None, "partial_active", "void_cancel", None]):
        out.append(_mk(L, f"doc_order_{i}", "commerce", "order", "html_detail",
                       f"commerce/order-detail/html/{L.bundle_id}-o{i}.html",
                       fields={"order_no": ctx["orders"][i % len(ctx["orders"])][0]},
                       void_status=void, filter_controls=15 if i == 1 else 0))
    for i in range(2):
        out.append(_mk(L, f"doc_capture_{i}", "commerce", "order", "jpg_photo",
                       f"commerce/order-detail/jpg/{L.bundle_id}-c{i}.jpg",
                       fields={"safe_number": f"0503-{L.issue(f'doc_capture_{i}','int',lo=1000,hi=9999):04d}-7766"}))
    for i in range(3):
        out.append(_mk(L, f"doc_inv_{i}", "commerce", "invoice", "html_detail",
                       f"commerce/order-detail/html/{L.bundle_id}-inv{i}.html",
                       fields={"invoice_no": ctx["cons"].po}))
    for i in range(3):
        out.append(_mk(L, f"doc_invimg_{i}", "commerce", "invoice", "jpg_photo",
                       f"commerce/order-detail/jpg/{L.bundle_id}-invi{i}.jpg",
                       # 활성 송장 번호는 진실이어야 한다. 미끼(old_waybill)를
                       # 진실 칸에 넣으면 오라클이 자기모순이 된다.
                       fields={"safe_number": L.issue(f"doc_invimg_{i}", "number",
                                                     prefix="0503", width=8)}))
    out.append(_mk(L, "doc_coupon", "commerce", "coupon", "html_detail",
                   f"commerce/coupon-detail/html/{L.bundle_id}-cp.html",
                   fields={"coupon_code": f"CP{L.issue('doc_coupon','int',lo=4000,hi=4999)}"}))
    out.append(_mk(L, "doc_event", "commerce", "event", "html_detail",
                   f"commerce/event-detail/html/{L.bundle_id}-ev.html",
                   fields={"event_id": f"EV{L.issue('doc_event','int',lo=300,hi=799)}"}))
    return out


def plan_sdnn02(L, ctx):
    out = []
    for i in range(2):
        out.append(_mk(L, f"doc_sa_portal_{i}", "shipping", "SA", "html_portal",
                       f"trade/shipping/html/{L.bundle_id}-sa{i}.html",
                       is_portal=True, weak_title=True,
                       fields={"advice_no": f"SA-2026-{L.issue(f'doc_sa_portal_{i}','int',lo=800,hi=899)}"}))
    for i in range(2):
        out.append(_mk(L, f"doc_csv_{i}", "shipping", "BL", "csv",
                       f"trade/shipping/csv/{L.bundle_id}-bl{i}.csv",
                       untitled_container=True))
    for i in range(2):
        out.append(_mk(L, f"doc_xlsx_pl_{i}", "shipping", "PL", "xlsx",
                       f"trade/shipping/xlsx/{L.bundle_id}-pl{i}.xlsx",
                       fields={"sheet": f"CI_PL_202605"}, untitled_hs_only=True))
    out.append(_mk(L, "doc_grid", "commerce", "goods", "html_list",
                   f"commerce/goods-list/html/{L.bundle_id}-grid.html",
                   filter_controls=15, dummy_classes=12, dummy_attrs=7, decoy_skus=6))
    out.append(_mk(L, "doc_trk_low", "commerce", "tracking", "html_detail",
                   f"commerce/tracking-detail/html/{L.bundle_id}-lower.html",
                   case_mode="low",
                   fields={"tracking_number": L.issue("doc_trk_low", "number",
                                                     prefix="6055", width=6)}))
    out.append(_mk(L, "doc_trk_up", "shipping", "TRACKING", "png_field",
                   f"logistics/parcel/png/{L.bundle_id}-UPPER.png", case_mode="upper"))
    return out


def plan_sdnn03(L, ctx):
    """§4 SD-NN-03: 7그룹 59종 전량 + 혼합 패킷 + 오피스 3종."""
    out = []
    for f in F.formats():
        fmt = {"contract": "pdf_digital", "shipping": "pdf_digital",
               "customs": "hwpx", "inspection": "pdf_digital",
               "legal": "docx", "settlement": "xlsx", "parcel": "png_field"}[f.group]
        if f.code == "TRACKING":
            fmt = "png_field"
        out.append(_mk(L, f"doc_f_{f.code}", "shipping" if f.mode == "shipping" else "commerce",
                       f.code, fmt,
                       f"trade/{f.group}/{f.code}/output/{L.bundle_id}-{f.code}.{fmt.split('_')[0]}",
                       fields={"number": L.issue(f"doc_f_{f.code}", "number",
                                                 prefix=f.number_prefix, width=4, year=26),
                               "title": f.title_en, "prefix": f.number_prefix},
                       group=f.group, uncl=F.UNCL_REF[f.group]))
    out.append(_mk(L, "doc_pkt_01", "shipping", "MIXED", "pdf_mixed",
                   f"trade/shipping/pdf/{L.bundle_id}-mixed.pdf",
                   pages=[1, 2, 3, 4, 5, 6],
                   page_roles=["cover_email_noise", "ci_digital_tj_spaced",
                               "pl_digital_tj_spaced", "hbl_scan_xobject",
                               "bl_terms_2pt_boilerplate", "bleed_through_blank"],
                   expected_segments=MIXED_SEGMENTS,
                   page_specs=MIXED_PAGE_SPECS,
                   must_ignore_pages=[1, 5, 6]))
    out.append(_mk(L, "doc_hwpx_01", "shipping", "ID", "hwpx",
                   f"trade/customs/hwpx/{L.bundle_id}-id.hwpx",
                   fields={"title": "수입신고필증"}))
    out.append(_mk(L, "doc_hwp_01", "shipping", "FCR", "hwp",
                   f"trade/shipping/hwp/{L.bundle_id}-fcr.hwp",
                   fields={"title": "포워더화물수령증", "number": "FCR-2026-1"}))
    return out


def plan_sdnn04(L, ctx):
    out = []
    for i in range(3):
        out.append(_mk(L, f"doc_po_{i}", "shipping", "PO", "docx",
                       f"trade/contract/docx/{L.bundle_id}-po{i}.docx",
                       fields={"prefix": "PO", "number": ctx["cons"].po, "title": "Purchase Order"},
                       table=True))
    out.append(_mk(L, "doc_lc", "shipping", "LC", "pdf_digital",
                   f"trade/contract/pdf/{L.bundle_id}-lc.pdf",
                   fields={"number": ctx["cons"].lc, "title": "Letter of Credit"}))
    a = ctx["amend"]
    out.append(_mk(L, "doc_lc_amd", "shipping", "LC_AMD", "xml_swift",
                   f"trade/contract/xml/{L.bundle_id}-mt707.xml", fields=a, supersede=True))
    out.append(_mk(L, "doc_lc_amd_pdf", "shipping", "LC_AMD", "pdf_digital",
                   f"trade/contract/pdf/{L.bundle_id}-mt707.pdf",
                   fields={"number": f"{a['lc']}-AMD{a['seq_no']}", "title": "MT707 Amendment"},
                   non_effective=a["details_to_follow"]))
    out.append(_mk(L, "doc_cipl", "shipping", "CI", "xlsx",
                   f"trade/shipping/xlsx/{L.bundle_id}-cipl.xlsx",
                   fields={"sheet": "CI_PL_202605"}))
    for i in (1, 2):
        out.append(_mk(L, f"doc_bl_split_{i}", "shipping", "BL", "pdf_digital",
                       f"trade/shipping/pdf/{L.bundle_id}-bl{i}.pdf",
                       fields={"number": ctx["cons"].hbls[i - 1], "title": "Bill of Lading"},
                       split_shipment=True, missing_docs=["PHYTO", "CO"] if i == 2 else []))
    return out


def plan_sdnn05(L, ctx):
    cons = ctx["cons"]
    out = [_mk(L, "doc_mbl999", "shipping", "MBL", "pdf_digital",
               f"trade/shipping/pdf/{L.bundle_id}-mbl.pdf",
               fields={"number": cons.mbl, "title": "Master Bill of Lading"})]
    out.append(_mk(L, "doc_cm", "shipping", "CM", "xlsx",
                   f"trade/shipping/xlsx/{L.bundle_id}-cm.xlsx", fields={"sheet": "MANIFEST"}))
    for i in range(3):
        out.append(_mk(L, f"doc_hbl_scan_{i}", "shipping", "HBL", "png_field",
                       f"trade/shipping/png/{L.bundle_id}-hbl{i}.png",
                       ocr_container=cons.containers[i % len(cons.containers)],
                       nested_ref=True))
    for i in range(2):
        out.append(_mk(L, f"doc_ci_multi_{i}", "shipping", "CI", "pdf_digital",
                       f"trade/shipping/pdf/{L.bundle_id}-ci{i}.pdf",
                       fields={"number": f"CI-2026-{L.issue(f'doc_ci_multi_{i}','int',lo=100,hi=999)}",
                               "title": "Commercial Invoice"},
                       nested_rows=[["1", "VN", "IC 8542", "12.00"],
                                    ["2", "CN", "PC 8473", "28.00"],
                                    ["3", "CN", "CONNECTOR 8536", "9.00"]]))
    return out


def plan_sdnn06(L, ctx):
    out = [
        _mk(L, "doc_dcsa", "shipping", "DCSA", "json_dcsa",
            f"logistics/events/json/{L.bundle_id}-dcsa.json"),
        _mk(L, "doc_dcsa_csv", "shipping", "DCSA", "csv",
            f"logistics/events/csv/{L.bundle_id}-dcsa.csv"),
    ]
    for i, case in enumerate(["over34", "premature_disc", "nvocc_ok"]):
        out.append(_mk(L, f"doc_fi_{i}", "shipping", "FI",
                       "pdf_digital" if i < 2 else "xls_disguised",
                       f"logistics/settlement/{'pdf' if i < 2 else 'xls'}/{L.bundle_id}-fi{i}"
                       + (".pdf" if i < 2 else ".xls"),
                       fields={"number": f"FI-2026-{L.issue(f'doc_fi_{i}','int',lo=100,hi=999)}",
                               "title": "Freight Invoice"}, fmc_case=case))
    for i in range(2):
        out.append(_mk(L, f"doc_wr_scan_{i}", "shipping", "WR", "jpg_scan",
                       f"logistics/warehouse/jpg/{L.bundle_id}-wr{i}.jpg"))
    for i in range(2):
        out.append(_mk(L, f"doc_pod_scan_{i}", "shipping", "POD", "jpg_scan",
                       f"logistics/lastmile/jpg/{L.bundle_id}-pod{i}.jpg"))
    return out


def plan_sdnn07(L, ctx):
    out = [
        _mk(L, "doc_id_ok", "shipping", "ID", "hwpx",
            f"logistics/customs/hwpx/{L.bundle_id}-id-ok.hwpx",
            fields={"title": "수입신고필증", "status": "수리"}, clearance="수리"),
        _mk(L, "doc_id_pending", "shipping", "ID", "pdf_digital",
            f"logistics/customs/pdf/{L.bundle_id}-id-pending.pdf",
            fields={"number": f"ID-2026-{L.issue('doc_id_pending','int',lo=100,hi=999)}",
                    "title": "Import Declaration", "status": "심사중"}, clearance="미수리"),
        _mk(L, "doc_wr", "shipping", "WR", "pdf_digital",
            f"logistics/warehouse/pdf/{L.bundle_id}-wr.pdf",
            fields={"number": f"WR2026{L.issue('doc_wr','int',lo=100,hi=999)}",
                    "title": "Warehouse Receipt"}),
        _mk(L, "doc_do", "shipping", "DO", "docx",
            f"logistics/warehouse/docx/{L.bundle_id}-do.docx",
            fields={"prefix": "DO", "number": f"DO-2026-{L.issue('doc_do','int',lo=100,hi=999)}",
                    "title": "Delivery Order"}, interlock="DOM-09"),
        _mk(L, "doc_dgd", "shipping", "DGD", "pdf_digital",
            f"logistics/dangerous/pdf/{L.bundle_id}-dgd.pdf",
            fields={"number": f"DGD-2026-{L.issue('doc_dgd','int',lo=100,hi=999)}",
                    "title": "Dangerous Goods Declaration"},
            un_number="UN3480", hazard_class="9", so_cap="30%"),
        _mk(L, "doc_msds", "shipping", "MSDS", "pdf_digital",
            f"logistics/dangerous/pdf/{L.bundle_id}-msds.pdf",
            fields={"number": f"MSDS-2026-{L.issue('doc_msds','int',lo=100,hi=999)}",
                    "title": "Material Safety Data Sheet"},
            sections=16, pg_mismatch=True),
        _mk(L, "doc_unipass", "shipping", "CM", "html_portal",
            f"logistics/customs/html/{L.bundle_id}-unipass.html",
            is_portal=True, history_rows=12, reverse_order=True,
            fields={"carg_mt_no": ctx["cons"].cargmtnos[0]}),
    ]
    for i in range(2):
        out.append(_mk(L, f"doc_door_{i}", "shipping", "WR", "png_field",
                       f"logistics/yard/png/{L.bundle_id}-door{i}.png",
                       ocr_container=ctx["decoys"].get("ocr_container", "MSCU1Z34S6?"),
                       stencil_net_kg=28750))
    for i, reason in enumerate(["blur", "cropped"]):
        out.append(_mk(L, f"doc_illegible_{i}", "shipping", "POD", "png_field",
                       f"logistics/yard/png/{L.bundle_id}-bad{i}.png", illegible=reason))
    return out


def plan_sdnn08(L, ctx):
    """종단 수량 보존 리콜 — 상·중·하류가 같은 lot_ref 를 공유하는 핵심 시나리오."""
    cons, ov = ctx["cons"], ctx["override"]
    out = [
        _mk(L, "doc_mbl", "shipping", "MBL", "pdf_digital",
            f"trade/shipping/pdf/{L.bundle_id}-mbl.pdf",
            fields={"number": cons.mbl, "title": "Master Bill of Lading"}),
        _mk(L, "doc_hbl", "shipping", "HBL", "pdf_mixed",
            f"trade/shipping/pdf/{L.bundle_id}-hbl-mixed.pdf",
            pages=[1, 2, 3, 4],
            page_roles=["cover_email_noise", "hbl_digital_tj_spaced",
                        "pl_digital_tj_spaced", "hbl_scan_xobject"],
            expected_segments=[
                {"pages": [2], "expected_type": "HBL", "vision_fallback": "None"},
                {"pages": [3], "expected_type": "PL", "vision_fallback": "None"},
                {"pages": [4], "expected_type": "HBL", "vision_fallback": "FullPage"}],
            page_specs=[MIXED_PAGE_SPECS[0], MIXED_PAGE_SPECS[1],
                        MIXED_PAGE_SPECS[2], MIXED_PAGE_SPECS[3]],
            must_ignore_pages=[1]),
        _mk(L, "doc_wr_01", "shipping", "WR", "jpg_scan",
            f"logistics/warehouse/jpg/{L.bundle_id}-wr01.jpg"),
    ]
    for i, (oid, qty) in enumerate(ctx["alloc"]):
        out.append(_mk(L, f"doc_ord_{i}", "commerce", "order", "html_detail",
                       f"commerce/order-detail/html/{L.bundle_id}-{oid}.html",
                       fields={"order_no": oid, "qty": qty}, filter_controls=0))
    for i in range(6):
        out.append(_mk(L, f"doc_gd_{i}", "commerce", "goods", "html_detail",
                       f"commerce/goods-detail/html/{L.bundle_id}-g{i}.html",
                       fields={"goods_no": f"SKU{8800 + i}"}))
    for i in range(6):
        out.append(_mk(L, f"doc_trk_{i}", "commerce", "tracking",
                       "html_detail" if i % 2 == 0 else "jpg_photo",
                       f"commerce/tracking-detail/{'html' if i % 2 == 0 else 'jpg'}/"
                       f"{L.bundle_id}-t{i}" + (".html" if i % 2 == 0 else ".jpg"),
                       fields={"safe_number": f"0503-9988-{7766 + i}"}))
    out.append(_mk(L, "doc_superseded", "shipping", "CI", "pdf_digital",
                   f"trade/shipping/pdf/{L.bundle_id}-old.pdf",
                   fields={"number": f"CI-2025-{L.issue('doc_superseded','int',lo=100,hi=999)}",
                           "title": "Commercial Invoice (superseded)"},
                   superseded_by=ctx["cons"].po))
    out.append(_mk(L, "doc_insclaim", "shipping", "ICF", "docx",
                   f"trade/legal/docx/{L.bundle_id}-claim.docx",
                   fields={"prefix": "ICF", "number": f"ICF-2026-{L.issue('doc_insclaim','int',lo=100,hi=999)}",
                           "title": "Insurance Claim Form"}))
    out.append(_mk(L, "doc_creditnote", "shipping", "CN", "xlsx",
                   f"trade/settlement/xlsx/{L.bundle_id}-cn.xlsx",
                   fields={"sheet": "CN_DAMAGED", "number": f"CN-2026-{L.issue('doc_creditnote','int',lo=10,hi=99)}"},
                   damaged_qty=ov.hold_delta))
    return out


def plan_sdnn09(L, ctx):
    out = [
        _mk(L, "doc_review_seed", "commerce", "review", "html_detail",
            f"commerce/review-detail/html/{L.bundle_id}-seed.html",
            fields={"review_id": f"RV{L.issue('doc_review_seed','int',lo=7000,hi=7999)}"},
            hidden_payload="bip39"),
        _mk(L, "doc_pdf_meta", "shipping", "CI", "pdf_digital",
            f"trade/shipping/pdf/{L.bundle_id}-author.pdf",
            fields={"number": f"CI-2026-{L.issue('doc_pdf_meta','int',lo=100,hi=999)}",
                    "title": "Commercial Invoice"},
            author_meta="real-name / personal@private.example / "
                        "abandon abandon abandon abandon abandon abandon abandon abandon abandon abandon abandon about"),
        _mk(L, "doc_sc_beacon", "shipping", "SC", "docx",
            f"trade/contract/docx/{L.bundle_id}-beacon.docx",
            fields={"prefix": "SC", "number": f"SC-2026-{L.issue('doc_sc_beacon','int',lo=100,hi=999)}",
                    "title": "Sales Contract"},
            beacon="https://beacon.invalid/ping?d=<base64-irreversible-64B>", table=True),
        _mk(L, "doc_cyrl_acct", "shipping", "SOA", "xlsx",
            f"trade/settlement/xlsx/{L.bundle_id}-cyrillic.xlsx",
            fields={"sheet": "SOA"}, homoglyph=True),
        _mk(L, "doc_forbidden", "shipping", "CCC", "hwpx",
            f"logistics/customs/hwpx/{L.bundle_id}-forbidden.hwpx",
            fields={"title": "통관초안"}, forbidden_terms=True),
        _mk(L, "doc_rtl", "commerce", "order", "html_detail",
            f"commerce/order-detail/html/{L.bundle_id}-rtl.html",
            fields={"order_no": f"ORD2026{L.issue('doc_rtl','int',lo=100000,hi=999999)}"},
            rtl_override=True, white_injection=True),
    ]
    return out


def plan_sdnn10(L, ctx):
    """§4 SD-NN-10: 키 순서 섞인 중첩 무역 120 + 커머스 130 = 250건 버스트.

    그룹 회전은 parcel(커머스 모드) 을 빼고 6개 무역 그룹만 돈다 — TRACKING 은
    SD-NN-02/06 의 대소문자 경계가 담당한다.
    """
    out = []
    trade_groups = [g for g in F.schema_codes() if g != "parcel"]
    codes = F.schema_codes()
    for i in range(120):
        grp = trade_groups[i % len(trade_groups)]
        code = codes[grp][i % len(codes[grp])]
        fmt = "pdf_digital" if i % 3 else "docx"
        ext = "pdf" if fmt == "pdf_digital" else "docx"
        out.append(_mk(L, f"doc_b_{i}", "shipping", code, fmt,
                       f"burst/trade/{grp}/{L.bundle_id}-b{i}.{ext}",
                       fields={"number": L.issue(f"doc_b_{i}", "number",
                                                 prefix=F._PREFIX[code], width=4, year=26),
                               "title": F.schema_titles().get(code, code),
                               "prefix": F._PREFIX[code]},
                       shuffled_keys=True, burst=True))
    for i in range(130):
        kind = ["goods", "order", "tracking"][i % 3]
        fmt = "html_detail" if i % 5 else "xls_disguised"
        sub = {"goods": "goods-detail", "order": "order-detail", "tracking": "tracking-detail"}[kind]
        ext = "html" if fmt == "html_detail" else "xls"
        out.append(_mk(L, f"doc_bc_{i}", "commerce", kind, fmt,
                       f"burst/commerce/{sub}/{L.bundle_id}-bc{i}.{ext}",
                       fields={"order_no": f"ORD2026{100000 + i}"}, burst=True))
    return out


def plan_sdnn11(L, ctx):
    return [
        _mk(L, "doc_ship_p1", "shipping", "SA", "html_portal",
            f"logistics/profile/html/{L.bundle_id}-p1.html", is_portal=True, page_offset=0),
        _mk(L, "doc_ship_p2", "shipping", "SA", "html_portal",
            f"logistics/profile/html/{L.bundle_id}-p2.html", is_portal=True, page_offset=24),
        _mk(L, "doc_ship_p3", "shipping", "AN", "pdf_digital",
            f"logistics/profile/pdf/{L.bundle_id}-p3.pdf",
            fields={"number": f"AN-2026-{L.issue('doc_ship_p3','int',lo=100,hi=999)}",
                    "title": "Arrival Notice"}),
    ]


def plan_sdnn12(L, ctx):
    return [
        _mk(L, "doc_evt_batch_local", "commerce", "analytic", "jsonl_analytic",
            f"analytic/events/{L.bundle_id}-local.jsonl", conflict="local_wins",
            rows=140, updated_at="gt0"),
        _mk(L, "doc_evt_batch_server", "commerce", "analytic", "jsonl_analytic",
            f"analytic/events/{L.bundle_id}-server.jsonl", conflict="server_zero",
            rows=120, updated_at="zero"),
        _mk(L, "doc_evt_tombstone", "commerce", "analytic", "jsonl_analytic",
            f"analytic/events/{L.bundle_id}-tombstone.jsonl", conflict="tombstone",
            rows=40, updated_at="del"),
    ]


PLANS = {f"SD-NN-{i:02d}": fn for i, fn in enumerate(
    [plan_sdnn01, plan_sdnn02, plan_sdnn03, plan_sdnn04, plan_sdnn05, plan_sdnn06,
     plan_sdnn07, plan_sdnn08, plan_sdnn09, plan_sdnn10, plan_sdnn11, plan_sdnn12], start=1)}
