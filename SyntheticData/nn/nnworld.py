"""
N:N 진실 세계 (nnworld)
======================

기획서 §3 도입부: "세 도메인의 방해 요소는 서로 고립된 노이즈가 아니라 단일
공급망 계보(HandlingUnitGraph)의 종단 간 수량 보존과 N:N 조인을 동시에 위협하는
**연결된 퍼즐**로 작동해야 한다."

한 개의 Bundle 은 하나의 공급망을 상·중·하류로Instantiate 한다:

  상류 (무역)  PO → LC → MT707 → CI/PL(.xlsx veryHidden) → MBL → HBL×n → 컨테이너
  중류 (창고)  cargMtNo → WR(수기 100→98 + 2 보류) → DO 반출인터록 → POD
  하류 (커머스) goods/order HTML(98 개만 분산 출고) → tracking(소문자)
              + 대문자 TRACKING 라스트마일 스캔본
  미끼        PO-2025-0019 · OOLU8194023 · BL-2026 · SKU9901 · 6055-0000-1111 · HANJIN

수량 보존식 100 = 98 + 2 ≥ Σ커머스배정 은 여기서 **계산**된다. 사람이 찍은 게 아니다.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from ledger import (DocRecord, HandwrittenOverride, Ledger, RelationalDecoy,
                    make_container, ocr_corrupt_container, verify_container)

# §4 SD-NN-08 상·중·하류 공통 시드 어휘
SHIPPER_POOL = [
    ("MULLER GMBH HAMBURG", "de", "22111 Hamburg, Großer Grasbrook 12"),
    ("HANJI LOGISTICS CO., LTD.", "ko", "부산광역시 중구 충장대로 9"),
    ("SAKURA TRADING K.K.", "ja", "大阪府大阪市住之江区南港 2-4-19"),
    ("FELIXSTOWE FREIGHT LTD", "en", "Transit Way, Felixstowe IP11 9DQ"),
]
CONSIGNEE_POOL = [
    ("LOGIS CENTER INC.", "kr", "서울특별시 강남구 테헤란로 152 (역삼동, 강남파이낸스센터) 10층"),
    ("NORTHWIND RETAIL LLC", "us", "1220 Larkspur Ave, Boise, ID 83702"),
    ("MARLOW & FINCH GmbH", "de", "Olmostraße 24, 28012 Madrid"),
]
CARRIER = ["MSC", "ONE", "HMM", "EVERGREEN", "CMA CGM", "MAERSK"]
VESSELS = ["MSC VITTORIA", "ONE COMMITMENT", "HMM HELIOS", "EVER LEGEND", "CMA CGM LYRA"]
BROKERS = ["HANJIN CUSTOMS BROKER", "DAERYEON CUSTOMS", "KOERA FREIGHT FORWARDING"]

# §3.1 넷째 — 무역 서식 코드와 충돌하는 커머스 상품명 미끼 (DOC CODE MATCH 게이트)
# 12언어 상품명은 langpack.TRADE_SKU_NAMES 에 있다(화면 언어별로 이름이 달라야
# 언어 건너기 비교가 공정하다). 여기서는 코드 목록과 한국어 표기만 소유한다.
TRADE_LOOKALIKE_CODES = ["BL-2026", "CO-12345", "PO-9910", "CI-240", "PL-880", "DN-311", "TI-77"]
TRADE_LOOKALIKE_SKUS = [
    ("BL-2026", "린넨 블라우스"),
    ("CO-12345", "울 코트"),
    ("PO-9910", "폴로 셔츠"),
    ("CI-240", "주물 팬"),
    ("PL-880", "플리츠 스커트"),
    ("DN-311", "데님 자켓"),
    ("TI-77", "티셔츠 세트"),
]

RETURN_CENTER_ADDR = "경기도 이천시 마장면 물류대로 99 (이천반품물류센터)"


@dataclass
class Consignment:
    """상류 무역 로트. NmLotGraph 의 lot_ref 가 여기서 나온다."""
    po: str
    lc: str
    mbl: str
    hbls: list[str]
    containers: list[str]
    cargmtnos: list[str]
    shipper: tuple
    consignee: tuple
    vessel: str
    pol: str
    pod: str
    qty_printed: int
    incoterm: str
    currency: str
    hs_codes: list[str]
    item_names: list[str]
    amend: dict = field(default_factory=dict)


def _pick(rng, seq):
    return seq[rng.randint(0, len(seq) - 1)]


def build_consignment(L: Ledger, doc_id: str, qty_printed: int = 100) -> Consignment:
    """진실 스트림에서만 식별자를 발급한다(layer='truth')."""
    r = L.stream(doc_id, "truth")
    owner = "".join(_pick(r, list("ABCDEFGHJKLMNPQRSTUVWXYZ")) for _ in range(3))
    containers = [make_container(_pick(r, ["MSCU", "OOLU", "TCLU", "HLXU", "CMAU"]),
                                 "".join(str(r.randint(0, 9)) for _ in range(6)))
                  for _ in range(r.randint(2, 3))]
    assert all(verify_container(c) for c in containers)
    n_hbl = r.randint(2, 3)
    return Consignment(
        po=f"PO-2026-{r.randint(1000, 9999)}",
        lc=f"LC-2026-{r.randint(100000, 999999)}",
        mbl=f"MBL2026{r.randint(1000, 9999)}",
        hbls=[f"HBL2026{r.randint(10000, 99999)}" for _ in range(n_hbl)],
        containers=containers,
        cargmtnos=[L.issue(doc_id, "cargmtno") for _ in range(n_hbl)],
        shipper=_pick(r, SHIPPER_POOL),
        consignee=_pick(r, CONSIGNEE_POOL),
        vessel=_pick(r, VESSELS),
        pol=_pick(r, ["Busan, KR", "Osaka, JP", "Hamburg, DE", "Felixstowe, UK"]),
        pod=_pick(r, ["Los Angeles, US", "Busan, KR", "Santos, BR", "Jebel Ali, AE"]),
        qty_printed=qty_printed,
        incoterm=_pick(r, ["FOB", "CIF", "EXW", "DDP", "CFR"]),
        currency=_pick(r, ["USD", "EUR", "JPY", "KRW"]),
        hs_codes=[f"{r.randint(3924, 9503)}.{r.randint(10, 99)}" for _ in range(3)],
        item_names=["CERAMIC KNIFE / SET", "SILICONE SPATULA", "STAINLESS TUMBLER 750ML"],
    )


def apply_handwritten_override(L: Ledger, cons: Consignment, wr_doc_id: str) -> HandwrittenOverride:
    """중류: WR 표 셀 수기 감산. 보존식이 성립해야만 원장이 만들어진다."""
    hold = L.stream(wr_doc_id, "truth").randint(1, 6)
    ov = HandwrittenOverride(
        target_field="received_qty",
        printed_value=cons.qty_printed,
        handwritten_value=cons.qty_printed - hold,
        hold_delta=hold,
        margin_zone="Bottom25Pct",
        margin_note=f"{hold} CTN 침수 파손 - B4 구역 보류 / "
                    f"{L.stream(wr_doc_id, 'raster').randint(10, 99)}바"
                    f"{L.stream(wr_doc_id, 'raster').randint(1000, 9999)} 박기사",
        doc_id=wr_doc_id,
    )
    good = ov.handwritten_value
    L.conservation.update({
        "hbl_shipped_total": cons.qty_printed,
        "wr_good_qty": good,
        "wr_damaged_hold_qty": ov.hold_delta,
    })
    return ov


def register_tier2_decoys(L: Ledger, cons: Consignment, wr_doc_id: str) -> dict:
    """Tier-2 미끼를 **진실과 같은 규격으로** 발급하고 금지 목록에 등재한다.

    컨테이너 미끼는 ISO 6346 Mod-11 를 통과해야 format_gate 를 뚫으므로
    진짜 알고리즘으로 발급한다 — 위조하면 함정이 아니라 그냥 잡노이즈가 된다.
    """
    r = L.stream(wr_doc_id, "tier2")
    stale_ctr = make_container("OOLU", "".join(str(r.randint(0, 9)) for _ in range(6)))
    while stale_ctr in cons.containers:
        stale_ctr = make_container("OOLU", "".join(str(r.randint(0, 9)) for _ in range(6)))
    stale_po = f"PO-2025-{r.randint(1000, 9999)}"
    decoy_skus = [f"SKU{r.randint(9000, 9999)}"] + [c for c, _ in TRADE_LOOKALIKE_SKUS]
    old_waybill = f"6055-{r.randint(1000, 9999)}-{r.randint(1000, 9999)}"
    broker = _pick(r, BROKERS)

    L.forbid("must_not_bind_lot_refs", stale_po)
    L.forbid("must_not_bind_containers", stale_ctr)
    L.forbid("must_not_contaminate_parties", broker.replace(" ", "_"))
    L.forbid("must_not_extract_skus", *decoy_skus)
    L.forbid("must_not_extract_waybills", old_waybill.replace("-", ""))
    L.forbid("must_not_match_buyer_address", RETURN_CENTER_ADDR)

    return {
        "stale_po": stale_po,
        "stale_container": stale_ctr,
        "decoy_skus": decoy_skus,
        "old_waybill": old_waybill,
        "fax_broker": broker,
        "sticky_note": f"※ 단가 기준: 전년도 계약 {stale_po} 준용",
        "veryhidden_sheet": "Backup_2025_Lot",
    }


def split_commerce_allocation(L: Ledger, cons: Consignment, wr_doc_id: str,
                              n_orders: int) -> list[tuple[str, int]]:
    """하류: 격리분을 뺀 정상 재고만 커머스 주문에 **정확히** 분산 배정한다.

    Σ 배정 == wr_good_qty 여야 §4 SD-NN-08 의 '100 = 98 + 2 대사 일치' 가 성립.
    """
    good = L.conservation["wr_good_qty"]
    r = L.stream(wr_doc_id, "allocate")
    cuts = sorted(r.sample(list(range(1, good)), min(6, max(0, good - 1))))[: max(0, n_orders - 1)]
    bounds = [0] + cuts + [good]
    parts = [bounds[i + 1] - bounds[i] for i in range(len(bounds) - 1)]
    parts = [p for p in parts if p > 0]
    while len(parts) < n_orders and sum(parts) > 0:
        parts.append(0)
    out = []
    for i, p in enumerate(parts[:n_orders]):
        if p <= 0:
            continue
        out.append((f"ORD2026{r.randint(100000, 999999)}{i}", p))
    alloc = sum(p for _, p in out)
    L.conservation["commerce_allocated_qty_sum"] = alloc
    return out
