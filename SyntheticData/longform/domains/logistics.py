"""Logistics domain generator for the longform synthetic HTML suite.

Implements SPEC.md task 04: two fictional logistics operators, each with
inbound-tracking and inventory categories and dashboard/list/detail pages.
The URL layout follows the shared integration contract:

    https://<host>/inbound/tracking/<dashboard|list|detail>
    https://<host>/inventory/goods/<dashboard|list|detail>

In particular the inbound list URL is exactly
``https://<host>/inbound/tracking/list`` because trade documents link to it.

Every page is deterministic and grown with ``core.grow_html`` so the primary
truth block stays at the tail of the page.
"""
from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
LONGFORM_DIR = HERE.parent
if str(LONGFORM_DIR) not in sys.path:
    sys.path.insert(0, str(LONGFORM_DIR))

import core  # noqa: E402
import sites  # noqa: E402

FILL_MARKER = core.FILL_MARKER

# ---------------------------------------------------------------------------
# Fictional vocabularies and category metadata
# ---------------------------------------------------------------------------

MONTHS_EN = (
    "Jan",
    "Feb",
    "Mar",
    "Apr",
    "May",
    "Jun",
    "Jul",
    "Aug",
    "Sep",
    "Oct",
    "Nov",
    "Dec",
)

SURNAMES_KO = ["김", "이", "박", "최", "정", "강", "조", "윤", "장", "임"]
GIVEN_KO = [
    "서연",
    "민준",
    "지우",
    "도윤",
    "하은",
    "시우",
    "수아",
    "예준",
    "유진",
    "주원",
]
FIRST_EN = [
    "Avery",
    "Jordan",
    "Riley",
    "Morgan",
    "Casey",
    "Taylor",
    "Quinn",
    "Rowan",
    "Harper",
    "Emerson",
]
LAST_EN = [
    "Whitfield",
    "Marsh",
    "Holloway",
    "Sinclair",
    "Prescott",
    "Langley",
    "Dorsey",
    "Kendrick",
]

SUPPLIERS_KO = ["하늘공급", "한빛유통", "새길상사", "온누리소싱", "바른물산"]
SUPPLIERS_EN = [
    "Harborline Supply",
    "Pinecrest Wholesale",
    "Lantern Traders",
    "BlueRoute Sourcing",
    "Cedarwick Distribution",
]
CARRIERS_KO = ["바른운송", "한빛로지스", "새길화물", "온누리익스프레스"]
CARRIERS_EN = [
    "Swiftline Freight",
    "BlueRoute Carriers",
    "Harbor Courier",
    "Pinewood Express",
]
WAREHOUSES_KO = ["하늘 1창고", "하늘 2창고", "인천 보관센터"]
WAREHOUSES_EN = ["Harbor Depot A", "Harbor Depot B", "Port Ellery Annex"]
DOCK_LABELS_KO = ["1번 도크", "2번 도크", "3번 도크", "4번 도크", "냉장 도크", "소량 도크"]
DOCK_LABELS_EN = ["Dock 1", "Dock 2", "Dock 3", "Dock 4", "Cold Dock", "Parcel Dock"]
BIN_ZONES = ("A", "B", "C", "D")

PRODUCTS_KO = [
    "기모 후드집업",
    "경량 패딩 조끼",
    "리넨 반팔 셔츠",
    "노이즈캔슬링 무선 이어폰",
    "대용량 보조배터리",
    "극세사 담요",
    "밀폐 수납 바구니",
    "스테인리스 프라이팬",
    "실리콘 조리도구 세트",
    "LED 충전 랜턴",
    "골판지 택배 박스",
    "완충 에어캡",
]
PRODUCTS_EN = [
    "Fleece-lined zip hoodie",
    "Lightweight padded vest",
    "Linen short-sleeve shirt",
    "Noise-cancelling wireless earbuds",
    "High-capacity power bank",
    "Microfiber throw blanket",
    "Airtight storage basket",
    "Stainless steel frying pan",
    "Silicone utensil set",
    "Rechargeable LED lantern",
    "Corrugated shipping box",
    "Bubble cushion wrap",
]

INBOUND_STATUSES = {
    "ko": ["입고 예정", "검수 중", "보관 완료", "보류"],
    "en": ["Scheduled", "Receiving", "Put away", "On hold"],
}
INVENTORY_STATUSES = {
    "ko": ["정상", "재고 부족", "입고 대기", "격리"],
    "en": ["In stock", "Low stock", "Awaiting put-away", "Quarantined"],
}
INBOUND_NOTES_KO = [
    "파손 검수 후 A 구역 배정",
    "냉장 도크 우선 하차",
    "운송장 스캔 2건 재확인",
    "공급사 반출입 명부 대조",
]
INBOUND_NOTES_EN = [
    "Inspect for damage before assigning zone A",
    "Prioritise unloading at the cold dock",
    "Recheck two missing carrier scans",
    "Reconcile supplier gate log before put-away",
]
INVENTORY_NOTES_KO = [
    "선입선출 순환 대상",
    "사이클 카운트 일정 포함",
    "보충 발주 검토 필요",
    "격리 구역 이동 예정",
]
INVENTORY_NOTES_EN = [
    "Included in first-in first-out rotation",
    "Scheduled for the next cycle count",
    "Review replenishment order",
    "Move to the quarantine zone",
]

PAGE_TYPE_BY_CATEGORY = {"inbound": "tracking", "inventory": "goods"}

CATEGORY_META = {
    "inbound": {
        "name_ko": "입고 추적",
        "name_en": "Inbound Tracking",
        "intro_ko": "입고 추적은 도크 예약, 운송사 스캔, 검수 수량, 보관 위치 배정을 한 화면에서 확인합니다.",
        "intro_en": "Inbound tracking covers dock appointments, carrier scans, receiving counts, and bin assignment in one workspace.",
        "topics_ko": [
            "도크 예약과 하차 일정",
            "운송장 스캔 누락 대조",
            "검수 수량과 파손 기록",
            "보관 위치 배정 기준",
            "보류 화물 격리 절차",
            "운송사 인수인계 확인",
        ],
        "topics_en": [
            "Dock appointments and unloading slots",
            "Reconciling missing carrier scans",
            "Receiving counts and damage notes",
            "Bin assignment rules",
            "Quarantine procedure for held freight",
            "Carrier handover confirmation",
        ],
    },
    "inventory": {
        "name_ko": "재고 관리",
        "name_en": "Inventory",
        "intro_ko": "재고 관리는 창고 위치 코드, 보유·예약 수량, 로트 추적, 실사 일정을 관리합니다.",
        "intro_en": "Inventory management covers bin location codes, on-hand and reserved counts, lot tracking, and cycle-count schedules.",
        "topics_ko": [
            "창고 위치 코드 체계",
            "재고 실사와 사이클 카운트",
            "안전 재고와 보충 기준",
            "로트 번호 추적",
            "선입선출 순환 원칙",
            "재고 조정 승인 절차",
        ],
        "topics_en": [
            "Warehouse bin location coding",
            "Stock counts and cycle counting",
            "Safety stock and replenishment thresholds",
            "Lot number traceability",
            "First-in first-out rotation",
            "Inventory adjustment approval flow",
        ],
    },
}

PAGE_TYPE_LABELS = {
    "tracking": ("입고 추적", "Inbound tracking"),
    "goods": ("재고 상품", "Inventory goods"),
}
KIND_LABELS = {
    "dashboard": ("대시보드", "Dashboard"),
    "list": ("목록", "List"),
    "detail": ("상세", "Detail"),
}

TABLE_COLUMNS = {
    "tracking": [
        ("id", "입고 번호", "Inbound ID"),
        ("supplier", "공급사", "Supplier"),
        ("carrier", "운송사", "Carrier"),
        ("dock", "도크 일정", "Dock schedule"),
        ("status", "상태", "Status"),
        ("eta", "도착 예정", "ETA"),
        ("bin", "보관 위치", "Bin location"),
        ("link", "상세경로", "Detail path"),
    ],
    "goods": [
        ("id", "재고 코드", "Stock ID"),
        ("product", "상품명", "Product"),
        ("bin", "보관 위치", "Bin location"),
        ("stock", "보유 수량", "On hand"),
        ("reserved", "예약 수량", "Reserved"),
        ("status", "재고 상태", "Stock status"),
        ("updated_at", "최근 갱신", "Updated"),
        ("link", "상세경로", "Detail path"),
    ],
}

DETAIL_SPEC = {
    "tracking": [
        ("inbound_id", "id", "입고 번호", "Inbound ID"),
        ("supplier", "supplier", "공급사", "Supplier"),
        ("carrier", "carrier", "운송사", "Carrier"),
        ("status", "status", "입고 상태", "Inbound status"),
        ("dock", "dock", "도크 일정", "Dock schedule"),
        ("eta", "eta", "도착 예정", "Estimated arrival"),
        ("bin", "bin", "보관 위치", "Bin location"),
        ("tracking_no", "tracking_no", "운송장 번호", "Carrier tracking no."),
        ("pallets", "pallets", "팔레트 수", "Pallets"),
        ("weight", "weight", "총 중량", "Total weight"),
        ("warehouse", "warehouse", "보관 창고", "Warehouse"),
        ("last_scan", "last_scan", "최근 스캔", "Last carrier scan"),
        ("receiving_note", "receiving_note", "입고 메모", "Receiving note"),
    ],
    "goods": [
        ("stock_id", "id", "재고 코드", "Stock ID"),
        ("product", "product", "상품명", "Product"),
        ("bin", "bin", "보관 위치", "Bin location"),
        ("stock", "stock", "보유 수량", "On hand"),
        ("reserved", "reserved", "예약 수량", "Reserved"),
        ("available", "available", "가용 수량", "Available"),
        ("status", "status", "재고 상태", "Stock status"),
        ("updated_at", "updated_at", "최근 갱신", "Last updated"),
        ("lot", "lot", "로트 번호", "Lot number"),
        ("supplier", "supplier", "공급사", "Supplier"),
        ("warehouse", "warehouse", "보관 창고", "Warehouse"),
        ("reorder_point", "reorder_point", "보충 기준", "Reorder point"),
        ("last_count", "last_count", "최근 실사", "Last cycle count"),
        ("note", "note", "재고 메모", "Inventory note"),
    ],
}

# One distinct theme per operator/category combination (4 themes in full).
THEME_BY_COMBO = {
    ("haneul-logistics", "inbound"): "admin_table",
    ("haneul-logistics", "inventory"): "admin_cards",
    ("northstar-logistics", "inbound"): "mobile_dl",
    ("northstar-logistics", "inventory"): "sections",
}

CHAPTERS_KO = (
    "운영 핸드북",
    "도크 표준 절차",
    "검수 품질 노트",
    "보관 위치 관리 지침",
    "재고 실사 매뉴얼",
    "운송사 협업 안내",
)
CHAPTERS_EN = (
    "Operations Handbook",
    "Dock Standard Procedure",
    "Receiving Quality Notes",
    "Bin Location Guide",
    "Inventory Count Manual",
    "Carrier Collaboration Guide",
)

# ---------------------------------------------------------------------------
# Formatting and deterministic data helpers
# ---------------------------------------------------------------------------


def localized(lang: str, ko: str, en: str) -> str:
    return ko if lang == "ko" else en


def fmt_date(value: date, lang: str) -> str:
    if lang == "ko":
        return f"{value.year}. {value.month}. {value.day}."
    return f"{MONTHS_EN[value.month - 1]} {value.day}, {value.year}"


def fmt_datetime(value: date, hour: int, minute: int, lang: str) -> str:
    return f"{fmt_date(value, lang)} {hour:02d}:{minute:02d}"


def person_name(rng: core.StableRNG, lang: str) -> str:
    if lang == "ko":
        return rng.choice(SURNAMES_KO) + rng.choice(GIVEN_KO)
    return f"{rng.choice(FIRST_EN)} {rng.choice(LAST_EN)}"


def bin_location(rng: core.StableRNG) -> str:
    return (
        f"{rng.choice(BIN_ZONES)}-{rng.randint(1, 18):02d}-"
        f"{rng.randint(1, 6):02d}"
    )


def route_path(category: str, page_kind: str, record_id: str | None = None) -> str:
    page_type = PAGE_TYPE_BY_CATEGORY[category]
    if page_kind == "dashboard":
        return f"/{category}/{page_type}/dashboard"
    if page_kind == "list":
        return f"/{category}/{page_type}/list"
    return f"/{category}/{page_type}/detail?id={record_id}"


def list_url(site: dict, category: str) -> str:
    return site["base_url"] + route_path(category, "list")


# ---------------------------------------------------------------------------
# Deterministic records
# ---------------------------------------------------------------------------


def build_records(site: dict, category: str, seed: str) -> list[dict]:
    meta = CATEGORY_META[category]
    lang = site["lang"]
    ko = lang == "ko"
    products = PRODUCTS_KO if ko else PRODUCTS_EN
    suppliers = SUPPLIERS_KO if ko else SUPPLIERS_EN
    carriers = CARRIERS_KO if ko else CARRIERS_EN
    warehouses = WAREHOUSES_KO if ko else WAREHOUSES_EN
    docks = DOCK_LABELS_KO if ko else DOCK_LABELS_EN
    page_type = PAGE_TYPE_BY_CATEGORY[category]
    base_rng = core.StableRNG(f"{seed}:base")
    offset = base_rng.randint(1, 89)
    records: list[dict] = []
    for i in range(18):
        rng = core.StableRNG(f"{seed}:record:{i}")
        if category == "inbound":
            record_id = f"INB-2026-{10000 + i * 37 + offset}"
        else:
            record_id = f"SKU-LOG-{1000 + i * 29 + offset}"
        link = route_path(category, "detail", record_id)

        if category == "inbound":
            eta_date = date(2026, 4, 1) + timedelta(days=rng.randint(0, 170))
            dock_hour = rng.randint(6, 20)
            dock_minute = rng.choice([0, 15, 30, 45])
            dock = (
                f"{rng.choice(docks)} · {dock_hour:02d}:{dock_minute:02d}"
            )
            scan_date = eta_date - timedelta(days=rng.randint(0, 3))
            scan_hour = rng.randint(7, 21)
            scan_minute = rng.randint(0, 59)
            pallets_n = rng.randint(1, 48)
            rec = {
                "id": record_id,
                "link": link,
                "supplier": rng.choice(suppliers),
                "carrier": rng.choice(carriers),
                "dock": dock,
                "status": rng.choice(INBOUND_STATUSES[lang]),
                "eta": fmt_datetime(eta_date, dock_hour, dock_minute, lang),
                "bin": bin_location(rng),
                "tracking_no": f"TRK-{rng.randint(1000000000, 9999999999)}",
                "pallets": (
                    f"{pallets_n} 팔레트" if ko else f"{pallets_n} pallets"
                ),
                "weight": f"{rng.randint(120, 9800):,} kg",
                "warehouse": rng.choice(warehouses),
                "last_scan": fmt_datetime(
                    scan_date, scan_hour, scan_minute, lang
                ),
                "receiving_note": rng.choice(
                    INBOUND_NOTES_KO if ko else INBOUND_NOTES_EN
                ),
            }
        else:
            stock_n = rng.choice([0, 4, 9, 18, 32, 55, 84, 126, 240, 510])
            reserved_n = (
                min(stock_n, rng.randint(0, max(0, stock_n // 3)))
                if stock_n
                else 0
            )
            available_n = stock_n - reserved_n
            reorder_n = rng.choice([10, 20, 30, 40, 60, 80])
            updated = date(2026, 2, 1) + timedelta(days=rng.randint(0, 200))
            counted = date(2026, 1, 15) + timedelta(days=rng.randint(0, 190))

            def qty(value: int) -> str:
                return f"{value}개" if ko else f"{value} units"

            rec = {
                "id": record_id,
                "link": link,
                "product": rng.choice(products),
                "bin": bin_location(rng),
                "stock": qty(stock_n),
                "reserved": qty(reserved_n),
                "available": qty(available_n),
                "status": rng.choice(INVENTORY_STATUSES[lang]),
                "updated_at": fmt_date(updated, lang),
                "lot": f"LOT-2026-{rng.randint(1000, 9999)}",
                "supplier": rng.choice(suppliers),
                "warehouse": rng.choice(warehouses),
                "reorder_point": qty(reorder_n),
                "last_count": fmt_date(counted, lang),
                "note": rng.choice(
                    INVENTORY_NOTES_KO if ko else INVENTORY_NOTES_EN
                ),
            }
        records.append(rec)
    return records


def build_items(category: str, records: list[dict], count: int = 12) -> list[dict]:
    page_type = PAGE_TYPE_BY_CATEGORY[category]
    columns = TABLE_COLUMNS[page_type]
    return [
        {key: rec[key] for key, _, _ in columns}
        for rec in records[:count]
    ]


def build_detail_fields(category: str, record: dict) -> dict:
    page_type = PAGE_TYPE_BY_CATEGORY[category]
    fields = {}
    for truth_key, rec_key, _, _ in DETAIL_SPEC[page_type]:
        fields[truth_key] = record[rec_key]
    return fields


# ---------------------------------------------------------------------------
# Long-form filler blocks
# ---------------------------------------------------------------------------


def filler_block(
    index: int,
    site: dict,
    category: str,
    page_kind: str,
    seed: str,
) -> str:
    meta = CATEGORY_META[category]
    lang = site["lang"]
    ko = lang == "ko"
    rng = core.StableRNG(f"{seed}:fill:{index}")
    cat_name = meta["name_ko"] if ko else meta["name_en"]
    topics = meta["topics_ko"] if ko else meta["topics_en"]
    topic = topics[index % len(topics)]
    page_type = PAGE_TYPE_BY_CATEGORY[category]
    type_label = PAGE_TYPE_LABELS[page_type][0 if ko else 1]
    kind_label = KIND_LABELS[page_kind][0 if ko else 1]
    site_name = site["name"]
    chapters = CHAPTERS_KO if ko else CHAPTERS_EN
    chapter = chapters[index % len(chapters)]
    supplier = rng.choice(SUPPLIERS_KO if ko else SUPPLIERS_EN)
    carrier = rng.choice(CARRIERS_KO if ko else CARRIERS_EN)
    warehouse = rng.choice(WAREHOUSES_KO if ko else WAREHOUSES_EN)
    dock = rng.choice(DOCK_LABELS_KO if ko else DOCK_LABELS_EN)
    bin_a = bin_location(rng)
    bin_b = bin_location(rng)
    reviewer = person_name(rng, lang)
    review_date = fmt_date(
        date(2026, 1, 8) + timedelta(days=(index * 4 + rng.randint(0, 3)) % 220),
        lang,
    )
    ref = f"LOG-{site['operator'][:3].upper()}-{4000 + index * 11 + rng.randint(0, 9)}"
    lot = f"LOT-2026-{1000 + index * 17 + rng.randint(0, 80)}"
    count_n = rng.randint(12, 480)
    pallets_n = rng.randint(2, 46)
    heading = f"{cat_name} {chapter} {index + 1}: {topic}"

    if ko:
        paragraphs = [
            f"{site_name} 운영팀은 {cat_name} {chapter} {index + 1}장에서 {type_label} 화면의 {kind_label} 레코드를 검토하기 전에 {topic} 항목을 확인합니다. 이 문서는 {warehouse}의 {dock} 운영과 {supplier} 공급 화물을 처리하는 2026년 표준 메모로 사용합니다.",
            f"입고 담당자는 {carrier}의 운송장 스캔 기록과 도크 예약 시간을 대조하고, {supplier}가 전달한 포장 명세서의 팔레트 수({pallets_n}개)와 실제 하차 수량이 같은지 확인합니다. 차이가 있으면 화물을 {bin_a} 임시 구역에 두고 사유 코드를 기록합니다.",
            f"보관 위치는 구역-랙-단 순서로 표기하며, {bin_a}와 {bin_b}처럼 같은 구역의 인접 랙을 혼동하지 않도록 라벨을 다시 확인합니다. 이동이 끝난 화물은 즉시 시스템 위치를 갱신하고, 미확인 화물은 {bin_b} 격리 구역에 분리 보관합니다.",
            f"{cat_name} 카테고리의 최근 감사에서 주요 오류는 도크 예약 시간 누락, 운송사 스캔 지연, 보관 위치 오기, 실사 수량 차이에서 발생했습니다. 특히 {topic} 관련 기록은 하루 두 번 확인하고 교대 근무 인수인계 때 변경 사항을 구두와 서면으로 함께 남깁니다.",
            f"재고 실사는 {lot} 로트를 포함해 무작위 샘플 {count_n}건을 대상으로 진행합니다. 담당자는 {reviewer}와 함께 실물 수량과 화면 수량을 비교하고, 차이가 2%를 넘으면 조정 승인 요청을 생성한 뒤 두 번째 검토자의 확인을 받습니다.",
            f"보류 화물은 입고 번호 {ref}와 함께 별도 목록에 등록하고, 검수 결과가 나올 때까지 정상 재고에서 제외합니다. 보류 사유가 해제되면 보관 위치를 다시 배정하고 운송사 및 공급사에 해제 통보를 보냅니다.",
            f"운송사 인수인계는 {carrier} 담당자와 도크 책임자가 함께 서명하는 방식으로 진행합니다. 인계 문서에는 도착 시각, 팔레트 수, 파손 여부, 온도 기록(냉장 화물인 경우), 반출 차량 번호를 적으며 누락된 항목이 있으면 인수를 보류합니다.",
            f"{site_name} 교육 자료는 쉬운 위치 표기, 일관된 날짜 형식, {type_label} 레코드의 상태 변경 이력 보존을 강조합니다. 수동 수정이 필요하면 사유, 승인자, 수정 전후 값을 기록하고 이전 메모는 삭제하지 않습니다.",
            f"공급사 {supplier}와의 주간 회의에서는 미도착 화물, 스캔 누락, 파손 클레임, 반품 회수 일정을 점검합니다. 도크 혼잡이 예상되면 예약 시간을 조정하고 대체 도크 사용 여부를 사전에 공지합니다.",
            f"{bin_a} 구역의 안전 점검은 통로 폭, 적재 높이, 소화기 접근성을 포함합니다. 파렛트가 통로를 막거나 상단 적재가 기준을 넘으면 즉시 재배치하고 안전 담당자에게 보고합니다.",
            f"이번 주 감사 샘플 {index + 1}은 {reviewer} 담당자가 {review_date}에 확인했습니다. 활성 {type_label} 행 세 개, 보관 행 두 개, 숨김 초안 행 하나를 대조했으며 {topic} 항목의 미결 사항은 없는 것으로 기록되었습니다.",
            f"업무 인수인계 시에는 {warehouse}의 현재 도크 상태, 대기 중인 검수 건, {lot} 로트의 격리 여부, 미완료 보충 요청을 순서대로 전달합니다. 다음 교대조는 인계 메모를 확인한 뒤 서명하고, 새로운 예외가 생기면 같은 형식으로 추가합니다.",
        ]
        steps = [
            f"{supplier} 화물의 입고 번호와 팔레트 수가 전표와 같은지 확인합니다.",
            f"{carrier} 스캔 기록과 도크 도착 시각을 대조합니다.",
            f"{topic} 항목이 최신 작업 지침과 일치하는지 점검합니다.",
            f"{bin_a} 보관 위치 라벨과 실제 적재 상태를 확인합니다.",
            f"검토자 {reviewer}와 검토일 {review_date}를 감사 기록에 남깁니다.",
            f"차이가 있으면 {bin_b} 격리 구역으로 이동하고 사유 코드를 기록합니다.",
        ]
        faq = [
            (
                f"{cat_name} 팀은 {topic} 항목을 얼마나 자주 확인해야 하나요?",
                f"매일 도크 운영 전후로 확인하고, {type_label} 레코드 상태가 바뀌거나 운송사 공지가 들어올 때 다시 점검합니다.",
            ),
            (
                f"{supplier} 화물의 스캔이 누락되면 어떻게 하나요?",
                f"운송사에 재전송을 요청하고 확인될 때까지 해당 화물을 {bin_b} 격리 구역에 보관합니다.",
            ),
            (
                f"재고 수량 차이는 누가 승인하나요?",
                f"{cat_name} 리드가 두 번째 검토자의 실사 기록을 확인한 뒤 조정을 승인합니다.",
            ),
        ]
    else:
        paragraphs = [
            f"{site_name} keeps this {cat_name.lower()} {chapter.lower()} chapter for {type_label.lower()} records so staff can confirm {topic.lower()} before approving any change. The note is part of the {kind_label.lower()} workspace for {warehouse} and {dock} operations during the 2026 cycle.",
            f"Receiving staff compare {carrier} tracking scans with the dock appointment and check that the {pallets_n} pallets declared by {supplier} match the physical unload. Any mismatch is moved to temporary bin {bin_a} and recorded with a reason code before put-away.",
            f"Bin locations use zone-rack-level notation, and staff must recheck labels so neighbouring racks such as {bin_a} and {bin_b} are not confused. Once a move is complete, the system location is updated immediately; unverified freight stays separated in quarantine bin {bin_b}.",
            f"Recent {cat_name.lower()} audits found that most corrections came from missing dock appointments, delayed carrier scans, mis-keyed bin locations, and count differences. Records tied to {topic.lower()} are checked twice per day and handed over verbally and in writing at each shift change.",
            f"Cycle counts cover a deterministic sample of {count_n} items including lot {lot}. Reviewer {reviewer} compares the physical count with the system quantity and, when the difference exceeds two percent, raises an adjustment request for a second reviewer.",
            f"Held freight is registered against inbound reference {ref} and excluded from normal stock until inspection is complete. When the hold is released, staff assign a final bin location and notify the carrier and supplier through the standard handover channel.",
            f"Carrier handover is signed jointly by the {carrier} representative and the dock lead. The handover sheet records arrival time, pallet count, damage notes, temperature readings for cold freight, and the vehicle registration; incomplete sheets are not accepted.",
            f"Training reminders for {site_name} emphasise plain bin labels, consistent date formats, and preserving the change history of every {type_label.lower()} record. Manual overrides require a reason, an approver, and the before-and-after values while older notes stay intact.",
            f"Weekly reviews with {supplier} cover undelivered freight, missing scans, damage claims, and return collection dates. When dock congestion is expected, appointments are adjusted and any alternative dock assignment is announced in advance.",
            f"Safety checks in zone {bin_a} cover aisle width, stack height, and access to fire equipment. Pallets blocking an aisle or exceeding the stacking limit are moved immediately and reported to the site safety lead.",
            f"Audit sample {index + 1} was reviewed by {reviewer} on {review_date}. The reviewer checked three active {type_label.lower()} rows, two archived rows, and one hidden draft row, and found no open exceptions for {topic.lower()}.",
            f"Shift handover records the current dock status at {warehouse}, open inspections, quarantine status for lot {lot}, and unfinished replenishment requests. The incoming shift confirms the note with a signature and adds new exceptions in the same format.",
        ]
        steps = [
            f"Confirm the inbound reference and pallet count for the {supplier} delivery.",
            f"Match the {carrier} scan record against the dock arrival time.",
            f"Verify that the {topic.lower()} fields match the latest approved work instruction.",
            f"Check the {bin_a} bin label against the physical storage position.",
            f"Record reviewer {reviewer} and review date {review_date} in the audit log.",
            f"Move discrepancies to quarantine bin {bin_b} and record a reason code.",
        ]
        faq = [
            (
                f"How often should {cat_name.lower()} teams review {topic.lower()}?",
                f"Check it before and after daily dock operations, and again whenever a {type_label.lower()} record changes state or a carrier notice arrives.",
            ),
            (
                f"What should staff do when a scan for {supplier} freight is missing?",
                f"Request a resend from the carrier and keep the freight in quarantine bin {bin_b} until the scan is confirmed.",
            ),
            (
                "Who approves an inventory count adjustment?",
                f"The {cat_name.lower()} lead approves the adjustment after a second reviewer checks the physical count record.",
            ),
        ]

    parts = [
        f'<section class="operations-chapter" data-chapter="{index}">',
        f"<h3>{core.esc(heading)}</h3>",
    ]
    for paragraph in paragraphs:
        parts.append(f"<p>{core.esc(paragraph)}</p>")
    parts.append("<ol>")
    for step in steps:
        parts.append(f"<li>{core.esc(step)}</li>")
    parts.append("</ol>")
    parts.append("<table>")
    parts.append(f"<caption>{core.esc(localized(lang, f'운영 참고표 {index + 1}', f'Operations reference table {index + 1}'))}</caption>")
    parts.append(
        "<thead><tr>"
        f"<th>{core.esc(localized(lang, '참조', 'Reference'))}</th>"
        f"<th>{core.esc(localized(lang, '위치', 'Location'))}</th>"
        f"<th>{core.esc(localized(lang, '상태', 'Status'))}</th>"
        f"<th>{core.esc(localized(lang, '수량', 'Quantity'))}</th>"
        f"<th>{core.esc(localized(lang, '메모', 'Note'))}</th>"
        "</tr></thead><tbody>"
    )
    status_labels = [
        localized(lang, "검수 중", "Receiving"),
        localized(lang, "보관 완료", "Put away"),
        localized(lang, "실사 예정", "Count scheduled"),
        localized(lang, "격리", "Quarantined"),
        localized(lang, "보충 요청", "Replenish"),
    ]
    for row in range(5):
        row_bin = bin_location(rng)
        row_qty = rng.randint(4, 320)
        row_qty_text = f"{row_qty}개" if ko else f"{row_qty} units"
        row_ref = f"LOG-{site['operator'][:3].upper()}-{5000 + index * 13 + row}"
        parts.append(
            "<tr>"
            f"<td>{core.esc(row_ref)}</td>"
            f"<td>{core.esc(row_bin)}</td>"
            f"<td>{core.esc(status_labels[row])}</td>"
            f"<td>{core.esc(row_qty_text)}</td>"
            f"<td>{core.esc(topic)}</td>"
            "</tr>"
        )
    parts.append("</tbody></table>")
    parts.append("<dl>")
    for question, answer in faq:
        parts.append(f"<dt>{core.esc(question)}</dt>")
        parts.append(f"<dd>{core.esc(answer)}</dd>")
    parts.append("</dl></section>")
    return "".join(parts)


# ---------------------------------------------------------------------------
# Chrome, distractors, and truth blocks
# ---------------------------------------------------------------------------


def render_header(site: dict) -> str:
    lang = site["lang"]
    ko = lang == "ko"
    base = site["base_url"]
    links = [
        (localized(lang, "입고 추적 대시보드", "Inbound dashboard"), f"{base}/inbound/tracking/dashboard"),
        (localized(lang, "입고 추적 목록", "Inbound list"), f"{base}/inbound/tracking/list"),
        (localized(lang, "재고 대시보드", "Inventory dashboard"), f"{base}/inventory/goods/dashboard"),
        (localized(lang, "재고 목록", "Inventory list"), f"{base}/inventory/goods/list"),
        (localized(lang, "운영 안내", "Operations help"), f"{base}/help"),
    ]
    nav_links = "".join(
        f'<a href="{core.esc(href)}">{core.esc(label)}</a>' for label, href in links
    )
    menu_label = localized(lang, "물류 운영 메뉴", "Logistics operations menu")
    return (
        '<header class="site-header">'
        f'<div class="brand"><a href="{core.esc(base)}/">{core.esc(site["name"])}</a></div>'
        f'<nav id="main-menu" aria-label="{core.esc(menu_label)}">{nav_links}</nav>'
        f'<form id="global-search" action="{core.esc(base)}/search" method="get">'
        f'<label for="global-query">{core.esc(localized(lang, "통합 검색", "Global search"))}</label>'
        '<input id="global-query" name="q" value="">'
        f'<button type="submit">{core.esc(localized(lang, "검색", "Search"))}</button>'
        "</form>"
        "</header>"
    )


def render_footer(site: dict) -> str:
    lang = site["lang"]
    base = site["base_url"]
    return (
        '<footer id="site-footer">'
        f'<p>{core.esc(site["company"])} · {core.esc(site["address"])} · '
        f'{core.esc(site["phone"])} · {core.esc(site["email"])}</p>'
        f'<p>© 2026 {core.esc(site["name"])}. '
        f'{core.esc(localized(lang, "모든 권리 보유.", "All rights reserved."))}</p>'
        f'<nav aria-label="{core.esc(localized(lang, "바닥글", "Footer"))}">'
        f'<a href="{core.esc(base)}/terms">{core.esc(localized(lang, "이용약관", "Terms"))}</a> '
        f'<a href="{core.esc(base)}/privacy">{core.esc(localized(lang, "개인정보처리방침", "Privacy"))}</a> '
        f'<a href="{core.esc(base)}/status">{core.esc(localized(lang, "서비스 상태", "Service status"))}</a>'
        "</nav>"
        "</footer>"
    )


def render_chrome_and_decoys(
    site: dict,
    category: str,
    page_kind: str,
    title: str,
    records: list[dict],
    current_path: str,
    seed: str,
) -> tuple[str, list[dict], list[str]]:
    meta = CATEGORY_META[category]
    lang = site["lang"]
    ko = lang == "ko"
    rng = core.StableRNG(f"{seed}:chrome")
    cat_name = meta["name_ko"] if ko else meta["name_en"]
    page_type = PAGE_TYPE_BY_CATEGORY[category]
    type_label = PAGE_TYPE_LABELS[page_type][0 if ko else 1]
    kind_label = KIND_LABELS[page_kind][0 if ko else 1]
    base = site["base_url"]
    parts: list[str] = []
    entries: list[dict] = []

    def add(kind: str, sample: str) -> None:
        entries.append({"kind": kind, "sample": sample})

    # Page heading and breadcrumb.
    parts.append('<section class="page-heading">')
    parts.append(
        f'<nav class="breadcrumb" aria-label="{core.esc(localized(lang, "현재 위치", "Breadcrumb"))}">'
        f'<a href="{core.esc(base)}/">{core.esc(localized(lang, "홈", "Home"))}</a> / '
        f'<span>{core.esc(cat_name)}</span> / <span>{core.esc(type_label)}</span> / '
        f'<span>{core.esc(kind_label)}</span></nav>'
    )
    parts.append(f"<h1>{core.esc(title)}</h1>")
    parts.append(
        f'<p class="page-meta">{core.esc(site["name"])} · {core.esc(cat_name)} · '
        f"{core.esc(type_label)} · {core.esc(kind_label)}</p>"
    )
    parts.append("</section>")

    add("menu", localized(lang, "물류 운영 메뉴", "Logistics operations menu"))
    add("footer", site["address"])

    # Notice.
    notice_sample = localized(lang, "정기 점검 안내", "Scheduled maintenance notice")
    parts.append(
        '<aside class="notice" role="note">'
        f"<strong>{core.esc(notice_sample)}</strong>"
        f"<p>{core.esc(localized(lang, '매주 수요일 01:00~02:00 사이에 도크 스캔 동기화가 지연될 수 있습니다.', 'Dock scan synchronisation may lag every Wednesday between 01:00 and 02:00.'))}</p>"
        "</aside>"
    )
    add("notice", notice_sample)

    # Dashboard KPI cards and trend table.
    if page_kind == "dashboard":
        kpi_sample = localized(lang, "도크 가동률", "Dock utilisation")
        kpi_values = [
            f"{rng.randint(62, 97)}%",
            localized(lang, f"{rng.randint(12, 88)}건", f"{rng.randint(12, 88)} receipts"),
            f"{rng.randint(94, 100)}.{rng.randint(0, 9)}%",
            localized(lang, f"{rng.randint(4, 16)}명", f"{rng.randint(4, 16)} staff"),
        ]
        kpi_labels = [
            (kpi_sample, localized(lang, "오늘 예약 도크 기준", "Today's booked docks")),
            (localized(lang, "검수 대기 화물", "Awaiting inspection"), localized(lang, "도착 후 4시간 이내", "Within four hours of arrival")),
            (localized(lang, "재고 정확도", "Stock accuracy"), localized(lang, "최근 사이클 카운트", "Latest cycle count")),
            (localized(lang, "교대 근무자", "Shift staff"), localized(lang, "이번 주 로그인 기준", "Signed in this week")),
        ]
        parts.append('<section class="kpi-cards" aria-label="Key metrics">')
        for idx, (label, note) in enumerate(kpi_labels):
            parts.append(
                '<article class="kpi-card">'
                f"<h2>{core.esc(label)}</h2>"
                f'<p class="kpi-value">{core.esc(kpi_values[idx])}</p>'
                f"<p>{core.esc(note)}</p>"
                "</article>"
            )
        parts.append("</section>")
        add("kpi_cards", kpi_sample)

        chart_sample = localized(lang, "7일 입고 추이", "7-day inbound trend")
        parts.append('<section class="trend-chart">')
        parts.append('<table id="trend-table">')
        parts.append(f"<caption>{core.esc(chart_sample)}</caption>")
        parts.append(
            "<thead><tr>"
            f"<th>{core.esc(localized(lang, '일자', 'Day'))}</th>"
            f"<th>{core.esc(localized(lang, '입고 건수', 'Receipts'))}</th>"
            f"<th>{core.esc(localized(lang, '팔레트', 'Pallets'))}</th>"
            "</tr></thead><tbody>"
        )
        for day in range(1, 8):
            day_value = date(2026, 6, day)
            parts.append(
                "<tr>"
                f"<td>{core.esc(fmt_date(day_value, lang))}</td>"
                f"<td>{rng.randint(4, 38)}</td>"
                f"<td>{rng.randint(18, 210)}</td>"
                "</tr>"
            )
        parts.append("</tbody></table></section>")
        add("trend_chart", chart_sample)

    # Filters and status tabs.
    if page_kind in ("dashboard", "list"):
        tab_sample = localized(lang, "전체 상태", "All statuses")
        tabs = [
            tab_sample,
            localized(lang, "이번 주", "This week"),
            localized(lang, "확인 필요", "Needs review"),
        ]
        tab_html = "".join(
            f'<button type="button" role="tab" aria-selected="{"true" if idx == 0 else "false"}">{core.esc(label)}</button>'
            for idx, label in enumerate(tabs)
        )
        parts.append('<section class="filters" aria-label="Record filters">')
        parts.append(f'<div class="status-tabs" role="tablist">{tab_html}</div>')
        parts.append(
            f'<form id="record-filter" action="{core.esc(current_path)}" method="get">'
            f'<label for="filter-query">{core.esc(localized(lang, "검색어", "Search query"))}</label>'
            '<input id="filter-query" name="q" value="">'
            f'<label for="filter-status">{core.esc(localized(lang, "상태", "Status"))}</label>'
            '<select id="filter-status" name="status">'
            f'<option value="">{core.esc(tab_sample)}</option>'
            f"<option>{core.esc(tabs[1])}</option>"
            f"<option>{core.esc(tabs[2])}</option>"
            "</select>"
            f'<label for="filter-from">{core.esc(localized(lang, "시작일", "From"))}</label>'
            '<input id="filter-from" type="date" value="2026-01-01">'
            f'<label for="filter-to">{core.esc(localized(lang, "종료일", "To"))}</label>'
            '<input id="filter-to" type="date" value="2026-12-31">'
            f'<button type="submit">{core.esc(localized(lang, "적용", "Apply"))}</button>'
            "</form>"
        )
        parts.append("</section>")
        add("status_tabs", tab_sample)

    # Detail action bar and related records.
    if page_kind == "detail":
        parts.append('<section class="record-actions">')
        for label in (
            localized(lang, "레코드 수정", "Edit record"),
            localized(lang, "복제", "Duplicate"),
            localized(lang, "PDF 내보내기", "Export PDF"),
        ):
            parts.append(f'<button type="button">{core.esc(label)}</button>')
        parts.append("</section>")
        related_sample = localized(lang, "연관 기록", "Related records")
        parts.append('<section id="related-records" class="related">')
        parts.append(f"<h2>{core.esc(related_sample)}</h2>")
        parts.append("<ul>")
        for j in range(3):
            rel = records[(j + 1) % len(records)]
            rel_id = f"REL-2025-{8100 + j}"
            parts.append(
                f"<li><strong>{core.esc(rel_id)}</strong> "
                f"{core.esc(rel.get('supplier') or rel.get('product', ''))} · "
                f"{core.esc(rel['status'])}</li>"
            )
        parts.append("</ul></section>")
        add("related_records", related_sample)

    # Carrier scan feed (decoy).
    scan_sample = localized(lang, "운송사 스캔 현황", "Carrier scan feed")
    parts.append('<section id="carrier-scan-feed" class="carrier-scans">')
    parts.append(f"<h2>{core.esc(scan_sample)}</h2>")
    parts.append('<table id="carrier-scan-table">')
    parts.append(
        "<thead><tr>"
        f"<th>{core.esc(localized(lang, '스캔 시각', 'Scan time'))}</th>"
        f"<th>{core.esc(localized(lang, '운송장', 'Tracking no.'))}</th>"
        f"<th>{core.esc(localized(lang, '운송사', 'Carrier'))}</th>"
        f"<th>{core.esc(localized(lang, '지점', 'Location'))}</th>"
        "</tr></thead><tbody>"
    )
    for j in range(4):
        rec = records[j % len(records)]
        tracking = rec.get("tracking_no", f"TRK-SCAN-{7000 + j}")
        carrier = rec.get("carrier", localized(lang, "협력 운송사", "Partner carrier"))
        scan_day = date(2026, 5, 2) + timedelta(days=j * 2 + rng.randint(0, 2))
        parts.append(
            "<tr>"
            f"<td>{core.esc(fmt_datetime(scan_day, 8 + j, 15 * (j + 1) % 60, lang))}</td>"
            f"<td>{core.esc(tracking)}</td>"
            f"<td>{core.esc(carrier)}</td>"
            f"<td>{core.esc(localized(lang, '중앙 허브', 'Central hub') if j % 2 == 0 else localized(lang, '지역 터미널', 'Regional terminal'))}</td>"
            "</tr>"
        )
    parts.append("</tbody></table></section>")
    add("carrier_scans", scan_sample)

    # Dock schedule board (decoy).
    dock_sample = localized(lang, "도크 일정표", "Dock schedule board")
    parts.append('<section id="dock-schedule" class="dock-board">')
    parts.append(f"<h2>{core.esc(dock_sample)}</h2>")
    parts.append('<table id="dock-schedule-table">')
    parts.append(
        "<thead><tr>"
        f"<th>{core.esc(localized(lang, '도크', 'Dock'))}</th>"
        f"<th>{core.esc(localized(lang, '시간대', 'Slot'))}</th>"
        f"<th>{core.esc(localized(lang, '예약 화물', 'Booked freight'))}</th>"
        f"<th>{core.esc(localized(lang, '상태', 'Status'))}</th>"
        "</tr></thead><tbody>"
    )
    docks = DOCK_LABELS_KO if ko else DOCK_LABELS_EN
    slot_statuses = [
        localized(lang, "예약됨", "Booked"),
        localized(lang, "하차 중", "Unloading"),
        localized(lang, "완료", "Completed"),
        localized(lang, "대기", "Waiting"),
    ]
    for j in range(4):
        parts.append(
            "<tr>"
            f"<td>{core.esc(docks[(j + 1) % len(docks)])}</td>"
            f"<td>{core.esc(f'{7 + j * 2:02d}:00-{9 + j * 2:02d}:00')}</td>"
            f"<td>{core.esc(records[j % len(records)]['id'])}</td>"
            f"<td>{core.esc(slot_statuses[j])}</td>"
            "</tr>"
        )
    parts.append("</tbody></table></section>")
    add("dock_schedule", dock_sample)

    # Bin location directory (decoy).
    bin_sample = localized(lang, "보관 위치 안내", "Bin location directory")
    parts.append('<section id="bin-directory" class="bin-directory">')
    parts.append(f"<h2>{core.esc(bin_sample)}</h2>")
    parts.append(
        "<table><thead><tr>"
        f"<th>{core.esc(localized(lang, '구역', 'Zone'))}</th>"
        f"<th>{core.esc(localized(lang, '용도', 'Use'))}</th>"
        f"<th>{core.esc(localized(lang, '가용 랙', 'Open racks'))}</th>"
        "</tr></thead><tbody>"
    )
    for zone in BIN_ZONES:
        parts.append(
            "<tr>"
            f"<td>{core.esc(zone)}</td>"
            f"<td>{core.esc(localized(lang, '일반 보관', 'General storage'))}</td>"
            f"<td>{rng.randint(2, 42)}</td>"
            "</tr>"
        )
    parts.append("</tbody></table></section>")
    add("bin_directory", bin_sample)

    # Recommendation cards.
    rec_sample = localized(lang, "추천 보관 구역", "Suggested storage zones")
    parts.append('<section id="recommendations" class="cards">')
    parts.append(f"<h2>{core.esc(rec_sample)}</h2>")
    parts.append('<div class="card-grid">')
    for j in range(3):
        parts.append(
            '<article class="card">'
            f"<h3>{core.esc(bin_location(rng))}</h3>"
            f"<p>{core.esc(localized(lang, '여유 공간 있음', 'Space available'))}</p>"
            f'<a href="{core.esc(base)}{core.esc(route_path(category, "detail", f"REC-{j + 1}"))}">'
            f"{core.esc(localized(lang, '상세 보기', 'View details'))}</a>"
            "</article>"
        )
    parts.append("</div></section>")
    add("recommendation", rec_sample)

    # Archive / decoy table.
    archive_sample = localized(lang, "보관용 내보내기 미리보기", "Archived export preview")
    parts.append('<section id="archive-preview" class="decoy-archive">')
    parts.append('<table id="decoy-archive-table">')
    parts.append(f"<caption>{core.esc(archive_sample)}</caption>")
    parts.append(
        "<thead><tr>"
        f"<th>{core.esc(localized(lang, '보관 번호', 'Archive ID'))}</th>"
        f"<th>{core.esc(localized(lang, '항목', 'Item'))}</th>"
        f"<th>{core.esc(localized(lang, '상태', 'Status'))}</th>"
        f"<th>{core.esc(localized(lang, '수량', 'Quantity'))}</th>"
        "</tr></thead><tbody>"
    )
    for j in range(3):
        qty_n = rng.randint(3, 180)
        qty_text = f"{qty_n}개" if ko else f"{qty_n} units"
        parts.append(
            "<tr>"
            f"<td>ARCH-2025-{9001 + j}</td>"
            f"<td>{core.esc(localized(lang, f'보관 샘플 {j + 1}', f'Archive sample {j + 1}'))}</td>"
            f"<td>{core.esc(localized(lang, '보관됨', 'Archived'))}</td>"
            f"<td>{core.esc(qty_text)}</td>"
            "</tr>"
        )
    parts.append("</tbody></table></section>")
    add("decoy_table", archive_sample)

    # Hidden draft rows.
    hidden_sample = localized(lang, "숨김 초안 행", "Hidden draft rows")
    parts.append('<section id="hidden-drafts" hidden>')
    parts.append('<table id="hidden-draft-table">')
    parts.append(f"<caption>{core.esc(hidden_sample)}</caption>")
    parts.append("<tbody>")
    for j in range(3):
        parts.append(
            "<tr>"
            f"<td>HID-2025-{7001 + j}</td>"
            f"<td>{core.esc(localized(lang, f'임시 초안 {j + 1}', f'Draft row {j + 1}'))}</td>"
            f"<td>{core.esc(localized(lang, '초안', 'Draft'))}</td>"
            "</tr>"
        )
    parts.append("</tbody></table></section>")
    add("hidden_rows", hidden_sample)

    # Quick edit inputs.
    quick_sample = localized(lang, "빠른 수정 입력값", "Quick edit fields")
    parts.append('<section id="quick-edit-panel" class="quick-edit">')
    parts.append(f'<form id="decoy-quick-edit" action="{core.esc(current_path)}" method="post">')
    parts.append("<fieldset>")
    parts.append(f"<legend>{core.esc(quick_sample)}</legend>")
    for field_id, label in (
        ("quick-edit-note", localized(lang, "메모", "Note")),
        ("quick-edit-bin", localized(lang, "보관 위치", "Bin location")),
        ("quick-edit-owner", localized(lang, "담당자", "Owner")),
    ):
        parts.append(f'<label for="{field_id}">{core.esc(label)}</label>')
        parts.append(f'<input id="{field_id}" name="{field_id}" value="">')
    parts.append(f'<button type="submit">{core.esc(localized(lang, "초안 저장", "Save draft"))}</button>')
    parts.append("</fieldset></form></section>")
    add("quick_edit", quick_sample)

    return "".join(parts), entries, [entry["kind"] for entry in entries]


def render_table_truth(
    site: dict,
    category: str,
    page_kind: str,
    items: list[dict],
) -> str:
    lang = site["lang"]
    ko = lang == "ko"
    meta = CATEGORY_META[category]
    cat_name = meta["name_ko"] if ko else meta["name_en"]
    page_type = PAGE_TYPE_BY_CATEGORY[category]
    type_label = PAGE_TYPE_LABELS[page_type][0 if ko else 1]
    kind_label = KIND_LABELS[page_kind][0 if ko else 1]
    columns = TABLE_COLUMNS[page_type]
    heading = f"{cat_name} {type_label} {kind_label}"
    caption = localized(lang, "기본 레코드", "Primary records")
    parts = [
        '<section id="primary-record-table" class="primary-record-block">',
        f"<h2>{core.esc(heading)}</h2>",
        "<table>",
        f"<caption>{core.esc(caption)}</caption>",
        "<thead><tr>",
    ]
    for _, label_ko, label_en in columns:
        parts.append(f"<th>{core.esc(label_ko if ko else label_en)}</th>")
    parts.append("</tr></thead><tbody>")
    for item in items:
        parts.append("<tr>")
        for key, _, _ in columns:
            value = item[key]
            if key == "link":
                parts.append(
                    f'<td><a href="{core.esc(value)}">{core.esc(value)}</a></td>'
                )
            else:
                parts.append(f"<td>{core.esc(value)}</td>")
        parts.append("</tr>")
    parts.append("</tbody></table></section>")
    return "".join(parts)


def render_detail_truth(
    site: dict,
    category: str,
    page_kind: str,
    fields: dict,
) -> str:
    lang = site["lang"]
    ko = lang == "ko"
    meta = CATEGORY_META[category]
    cat_name = meta["name_ko"] if ko else meta["name_en"]
    page_type = PAGE_TYPE_BY_CATEGORY[category]
    type_label = PAGE_TYPE_LABELS[page_type][0 if ko else 1]
    kind_label = KIND_LABELS[page_kind][0 if ko else 1]
    heading = f"{cat_name} {type_label} {kind_label}"
    parts = [
        '<section id="primary-record-detail" class="primary-record-block">',
        f"<h2>{core.esc(heading)}</h2>",
        '<dl class="record-fields">',
    ]
    for truth_key, _, label_ko, label_en in DETAIL_SPEC[page_type]:
        parts.append(f"<dt>{core.esc(label_ko if ko else label_en)}</dt>")
        parts.append(f"<dd>{core.esc(fields[truth_key])}</dd>")
    parts.append("</dl></section>")
    return "".join(parts)


# ---------------------------------------------------------------------------
# Page building
# ---------------------------------------------------------------------------


def build_page(
    site_key: str,
    category: str,
    page_kind: str,
) -> core.Page:
    site = sites.LOGISTICS_SITES[site_key]
    operator_key = site["operator"]
    lang = site["lang"]
    ko = lang == "ko"
    meta_cat = CATEGORY_META[category]
    cat_name = meta_cat["name_ko"] if ko else meta_cat["name_en"]
    page_type = PAGE_TYPE_BY_CATEGORY[category]
    type_label = PAGE_TYPE_LABELS[page_type][0 if ko else 1]
    kind_label = KIND_LABELS[page_kind][0 if ko else 1]
    title = f"{site['name']} {cat_name} {type_label} {kind_label}"
    theme = THEME_BY_COMBO[(operator_key, category)]

    seed = f"logistics:{operator_key}:{site_key}:{category}:{page_type}:{page_kind}"
    records = build_records(
        site,
        category,
        f"logistics:{operator_key}:{site_key}:{category}:{page_type}",
    )
    record = records[0]

    page_id = f"logistics.{operator_key}.{category}.{page_type}.{page_kind}"
    base = site["base_url"]
    dash_url = base + route_path(category, "dashboard")
    list_url_abs = base + route_path(category, "list")
    if page_kind == "dashboard":
        url = dash_url
        parent_url = base + "/"
        current_path = route_path(category, "dashboard")
    elif page_kind == "list":
        url = list_url_abs
        parent_url = dash_url
        current_path = route_path(category, "list")
    else:
        detail_rel = route_path(category, "detail", record["id"])
        url = base + detail_rel
        parent_url = list_url_abs
        current_path = detail_rel

    if page_kind in ("dashboard", "list"):
        truth_id = "primary-record-table"
        tail_window_tokens = 12000
        items = build_items(category, records)
        truth_block = render_table_truth(site, category, page_kind, items)
        domain_payload = {"items": items}
    else:
        truth_id = "primary-record-detail"
        tail_window_tokens = 65000
        fields = build_detail_fields(category, record)
        truth_block = render_detail_truth(site, category, page_kind, fields)
        domain_payload = {"fields": fields}

    chrome_html, distractor_entries, meta_distractors = render_chrome_and_decoys(
        site,
        category,
        page_kind,
        title,
        records,
        current_path,
        seed,
    )
    header_html = render_header(site)
    footer_html = render_footer(site)
    handbook_title = localized(
        lang,
        f"{cat_name} 운영 핸드북 및 창고 절차",
        f"{cat_name} operations handbook and warehouse procedures",
    )

    initial_html = (
        "<!DOCTYPE html>"
        f'<html lang="{core.esc(lang)}">'
        "<head>"
        '<meta charset="utf-8">'
        f"<title>{core.esc(title)}</title>"
        "<style>"
        "body{font-family:system-ui,sans-serif;margin:0;background:#f4f6f8;color:#1c2430}"
        "header,footer{background:#fff;border-bottom:1px solid #d8dee8;padding:12px 20px}"
        "footer{border-top:1px solid #d8dee8;border-bottom:0}"
        "main{max-width:1180px;margin:0 auto;padding:20px}"
        "section,aside{margin:14px 0;padding:12px;background:#fff;border:1px solid #e1e6ef;border-radius:6px}"
        "table{border-collapse:collapse;width:100%}th,td{border:1px solid #d8dee8;padding:6px;text-align:left}"
        ".card-grid{display:grid;grid-template-columns:repeat(3,1fr);gap:10px}"
        ".kpi-cards{display:grid;grid-template-columns:repeat(4,1fr);gap:10px}"
        "nav a{margin-right:10px}"
        "</style>"
        "</head>"
        f'<body class="theme-{core.esc(theme)} page-{core.esc(page_kind)}">'
        f"{header_html}"
        '<main id="page-main">'
        f"{chrome_html}"
        '<section id="operations-handbook" class="handbook">'
        f"<h2>{core.esc(handbook_title)}</h2>"
        f"{FILL_MARKER}"
        "</section>"
        f"{truth_block}"
        "</main>"
        f"{footer_html}"
        "</body></html>"
    )

    html = core.grow_html(
        initial_html,
        lambda index: filler_block(index, site, category, page_kind, seed),
    )

    meta = {
        "operator": operator_key,
        "site": site_key,
        "category": category,
        "page_kind": page_kind,
        "page_type": page_type,
        "lang": lang,
        "theme": theme,
        "title": title,
        "parent_url": parent_url,
        "pipeline_mode": "commerce",
        "pipeline_supported": True,
        "distractors": meta_distractors,
        "truth_id": truth_id,
        "tail_window_tokens": tail_window_tokens,
    }
    truth = {
        "page_id": page_id,
        "domain": "logistics",
        "url": url,
        "lang": lang,
        "layout": page_kind,
        "page_type": page_type,
        "title": title,
        "pipeline_mode": "commerce",
        "pipeline_supported": True,
        "truth_id": truth_id,
        "tail_window_tokens": tail_window_tokens,
        "truth_position": "tail",
        "distractors": distractor_entries,
    }
    truth.update(domain_payload)
    return core.Page(
        page_id=page_id,
        domain="logistics",
        url=url,
        html=html,
        truth=truth,
        meta=meta,
    )


def build_pages(profile: str) -> list[core.Page]:
    if profile not in ("full", "smoke"):
        raise ValueError(f"unknown profile: {profile!r} (expected 'full' or 'smoke')")
    if profile == "smoke":
        combos = [("haneul-logistics", "inbound")]
    else:
        combos = [
            (site_key, category)
            for site_key in ("haneul-logistics", "northstar-logistics")
            for category in sites.LOGISTICS_CATEGORIES
        ]
    pages: list[core.Page] = []
    for site_key, category in combos:
        for page_kind in ("dashboard", "list", "detail"):
            pages.append(build_page(site_key, category, page_kind))
    pages.sort(key=lambda page: page.page_id)
    return pages


__all__ = ["build_pages"]
