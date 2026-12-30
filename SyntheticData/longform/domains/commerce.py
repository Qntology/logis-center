"""Commerce domain generator for the longform synthetic HTML suite.

Implements SPEC.md task 02: four fictional commerce shops across two
operators, three categories per shop, and dashboard/list/detail pages for each
shop/category combination.  Every page is deterministic and grown with
``core.grow_html`` so the primary truth block stays at the tail of the page.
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

SURNAMES_KO = [
    "김",
    "이",
    "박",
    "최",
    "정",
    "강",
    "조",
    "윤",
    "장",
    "임",
    "한",
    "오",
    "서",
    "신",
    "권",
]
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
    "다은",
    "건우",
    "소율",
    "현우",
    "채원",
    "은호",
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
    "Finley",
    "Sawyer",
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
    "Ashby",
    "Mercer",
]
CITIES_KO = [
    "서울특별시 마포구",
    "부산광역시 수영구",
    "대전광역시 유성구",
    "광주광역시 서구",
    "경기도 수원시 영통구",
    "강원특별자치도 춘천시",
]
STREETS_KO = ["합정로", "광남로", "대학로", "상무대로", "매탄로", "공지로"]
CITIES_EN = [
    ("Portland", "OR", "97205"),
    ("Madison", "WI", "53703"),
    ("Burlington", "VT", "05401"),
    ("Asheville", "NC", "28801"),
    ("Boise", "ID", "83702"),
    ("Santa Fe", "NM", "87501"),
]
STREETS_EN = [
    "Alder St",
    "Birch Ave",
    "Cedar Ln",
    "Maple Dr",
    "Willow Ct",
    "Juniper Rd",
]
CARRIERS_KO = ["바른택배", "한빛로지스", "새길운송", "온누리익스프레스"]
CARRIERS_EN = [
    "Swiftline Parcel",
    "BlueRoute Freight",
    "Harbor Courier",
    "Pinewood Express",
]
PAYMENT_KO = ["가온카드", "누리카드", "한결카드", "계좌이체", "바로결제"]
PAYMENT_EN = [
    "Lantern Card",
    "Harbor Card",
    "Pinecrest Rewards",
    "Bank transfer",
    "PayRelay",
]
BRANDS_KO = ["누리온", "하람", "솔빛", "다온랩", "마루공방", "버들"]
BRANDS_EN = [
    "Kestrel Lane",
    "Oakfern",
    "Tidewell",
    "Marlow & Finch",
    "Northloop",
    "Cedarwick",
]
ORIGINS_KO = ["국산", "말레이시아", "태국", "폴란드", "포르투갈", "베트남"]
ORIGINS_EN = ["Korea", "Malaysia", "Thailand", "Poland", "Portugal", "Vietnam"]
SUPPLIERS_KO = ["하늘공급", "한빛유통", "새길상사", "온누리소싱"]
SUPPLIERS_EN = [
    "Harborline Supply",
    "Pinecrest Wholesale",
    "Lantern Traders",
    "BlueRoute Sourcing",
]
WAREHOUSES_KO = ["하늘 1창고", "하늘 2창고", "인천 보관센터"]
WAREHOUSES_EN = ["Harbor Depot A", "Harbor Depot B", "Port Ellery Annex"]

ORDER_STATUSES = {
    "ko": ["결제완료", "상품준비중", "배송중", "배송완료", "취소"],
    "en": ["Paid", "Processing", "Shipped", "Delivered", "Cancelled"],
}
GOODS_STATUSES = {
    "ko": ["판매중", "품절", "진열안함"],
    "en": ["Active", "Sold out", "Draft"],
}
TRACKING_STATUSES = {
    "ko": ["집하", "간선이동", "배송중", "배송완료"],
    "en": ["Picked up", "In transit", "Out for delivery", "Delivered"],
}
REVIEW_STATUSES = {
    "ko": ["게시", "검수대기", "숨김"],
    "en": ["Published", "Pending", "Hidden"],
}
COUPON_STATUSES = {
    "ko": ["사용가능", "소진임박", "종료"],
    "en": ["Active", "Ending soon", "Expired"],
}
EVENT_STATUSES = {
    "ko": ["진행중", "예정", "종료"],
    "en": ["Live", "Scheduled", "Ended"],
}
ORDER_NOTES_KO = [
    "문 앞에 놓아 주세요",
    "부재 시 경비실에 보관해 주세요",
    "배송 전에 연락해 주세요",
    "파손 주의 포장 부탁드립니다",
]
ORDER_NOTES_EN = [
    "Leave at the front door",
    "Keep at the lobby desk if absent",
    "Call before delivery",
    "Please pack fragile items carefully",
]
REVIEW_SUMMARY_KO = [
    "{product} 상품은 설명과 사진이 잘 맞고 배송이 빨랐습니다.",
    "{product} 상품은 마감이 단단하고 포장이 깔끔했습니다.",
    "{product} 상품은 사용감이 편하고 구성이 알찼습니다.",
    "{product} 상품은 색상이 화면과 비슷하고 상태가 좋았습니다.",
]
REVIEW_SUMMARY_EN = [
    "The {product} matched the description and arrived well packed.",
    "The {product} feels sturdy and the delivery was quick.",
    "The {product} is easy to use and the finish is clean.",
    "The {product} colour matches the listing and the set is complete.",
]

CATEGORY_META = {
    "apparel": {
        "name_ko": "의류",
        "name_en": "Apparel",
        "intro_ko": "의류 카테고리는 계절 의류의 입고, 검품, 사이즈 교환, 반품 재판매 기준을 관리합니다.",
        "intro_en": "The apparel category covers seasonal clothing intake, inspection, size exchanges, and returned-item grading.",
        "products_ko": [
            "기모 후드집업",
            "경량 패딩 조끼",
            "리넨 반팔 셔츠",
            "양털 플리스 자켓",
            "면 트레이닝 팬츠",
            "자외선 차단 양산",
            "털 슬리퍼",
            "니트 카디건",
        ],
        "products_en": [
            "Fleece-lined zip hoodie",
            "Lightweight padded vest",
            "Linen short-sleeve shirt",
            "Sherpa fleece jacket",
            "Cotton training pants",
            "UV-blocking parasol",
            "Plush house slippers",
            "Knit cardigan",
        ],
        "topics_ko": [
            "원단 혼용률과 세탁 표기",
            "시즌 재고 순환",
            "사이즈 교환 기준",
            "입고 검품 체크리스트",
            "반품 상품 재판매 등급",
            "보관 환경과 해충 관리",
        ],
        "topics_en": [
            "Fabric composition and care labels",
            "Seasonal stock rotation",
            "Size exchange criteria",
            "Intake inspection checklist",
            "Returned-item resale grading",
            "Storage climate and pest control",
        ],
    },
    "electronics": {
        "name_ko": "전자기기",
        "name_en": "Electronics",
        "intro_ko": "전자기기 카테고리는 충전·연결 부품의 규격 확인, 직렬번호 추적, 불량 반품 검수를 다룹니다.",
        "intro_en": "The electronics category covers connector checks, serial-number traceability, and defective-return inspection.",
        "products_ko": [
            "노이즈캔슬링 무선 이어폰",
            "방수 블루투스 스피커",
            "대용량 보조배터리",
            "65W 고속 충전기",
            "스마트 밴드",
            "USB-C 멀티 허브",
            "인체공학 버티컬 마우스",
            "저소음 기계식 키보드",
        ],
        "products_en": [
            "Noise-cancelling wireless earbuds",
            "Waterproof Bluetooth speaker",
            "High-capacity power bank",
            "65W fast charger",
            "Smart fitness band",
            "USB-C multiport hub",
            "Ergonomic vertical mouse",
            "Silent mechanical keyboard",
        ],
        "topics_ko": [
            "정품 직렬번호 대조",
            "충전 전압과 어댑터 호환성",
            "무선 페어링 초기화",
            "불량 증상 재현 절차",
            "배터리 보관과 발송 규정",
            "펌웨어 버전 확인",
        ],
        "topics_en": [
            "Serial-number verification",
            "Charger voltage and adapter compatibility",
            "Wireless pairing reset",
            "Fault reproduction procedure",
            "Battery storage and shipping rules",
            "Firmware version checks",
        ],
    },
    "home": {
        "name_ko": "생활용품",
        "name_en": "Home",
        "intro_ko": "생활용품 카테고리는 수납·침구·주방 소품의 소재 안전성, 세트 구성, 배송 파손 기준을 관리합니다.",
        "intro_en": "The home category manages material safety, set contents, and transit-damage rules for storage, bedding, and household goods.",
        "products_ko": [
            "극세사 담요",
            "모니터 받침대",
            "케이블 정리함",
            "밀폐 수납 바구니",
            "세라믹 머그컵",
            "접이식 빨래 바구니",
            "욕실 발매트",
            "문 걸이 후크",
        ],
        "products_en": [
            "Microfiber throw blanket",
            "Monitor riser stand",
            "Cable management box",
            "Airtight storage basket",
            "Ceramic mug",
            "Folding laundry basket",
            "Bath mat",
            "Over-door hook rack",
        ],
        "topics_ko": [
            "소재 유해물질 확인",
            "세트 구성품 누락 검수",
            "파손 배송 클레임",
            "보관 습도와 곰팡이 예방",
            "색상 교환 기준",
            "청소·관리 안내문",
        ],
        "topics_en": [
            "Material safety checks",
            "Set completeness inspection",
            "Transit-damage claims",
            "Humidity and mould prevention",
            "Colour exchange criteria",
            "Care and cleaning guidance",
        ],
    },
    "shoes": {
        "name_ko": "신발",
        "name_en": "Footwear",
        "intro_ko": "신발 카테고리는 사이즈 실측, 접착 상태, 왕복 배송 비용, 시즌 재고 회전을 관리합니다.",
        "intro_en": "The footwear category manages measured sizing, bonding checks, round-trip shipping costs, and seasonal stock turns.",
        "products_ko": [
            "통풍 샌들",
            "털 슬리퍼",
            "경량 러닝화",
            "방수 트레킹화",
            "캔버스 스니커즈",
            "가죽 로퍼",
            "실내 슬라이드",
            "아동 운동화",
        ],
        "products_en": [
            "Ventilated sandals",
            "Plush house slippers",
            "Lightweight running shoes",
            "Waterproof hiking boots",
            "Canvas sneakers",
            "Leather loafers",
            "Indoor slides",
            "Kids sneakers",
        ],
        "topics_ko": [
            "발볼 실측 표기",
            "접착제 냄새와 건조",
            "교환 왕복 배송비",
            "시즌 사이즈 재고",
            "밑창 마모 검수",
            "박스 훼손 여부",
        ],
        "topics_en": [
            "Measured width labelling",
            "Adhesive odour and curing",
            "Exchange round-trip shipping",
            "Seasonal size inventory",
            "Outsole wear inspection",
            "Box condition checks",
        ],
    },
    "outdoor": {
        "name_ko": "레저·캠핑",
        "name_en": "Outdoor",
        "intro_ko": "레저·캠핑 카테고리는 방수 등급, 중량 표기, 부품 누락, 안전 인증 문구를 점검합니다.",
        "intro_en": "The outdoor category checks waterproof ratings, weight labels, missing parts, and safety notices.",
        "products_ko": [
            "경량 캠핑 의자",
            "2인용 돔 텐트",
            "LED 충전 랜턴",
            "휴대용 코펠 세트",
            "진공 보온 텀블러",
            "접이식 등산 스틱",
            "방수 드라이백",
            "캠핑 매트",
        ],
        "products_en": [
            "Lightweight camp chair",
            "Two-person dome tent",
            "Rechargeable LED lantern",
            "Portable cookware set",
            "Vacuum insulated tumbler",
            "Folding trekking poles",
            "Waterproof dry bag",
            "Camping sleeping mat",
        ],
        "topics_ko": [
            "방수 등급과 봉제선",
            "중량·수납 크기 표기",
            "폴대와 스테이크 누락",
            "안전 경고문 부착",
            "사용 후 건조 보관",
            "화기 주의 안내",
        ],
        "topics_en": [
            "Waterproof rating and seams",
            "Weight and packed-size labels",
            "Pole and stake completeness",
            "Safety warning attachment",
            "Dry storage after use",
            "Open-flame precautions",
        ],
    },
    "office": {
        "name_ko": "사무용품",
        "name_en": "Office",
        "intro_ko": "사무용품 카테고리는 용지 규격, 문구 세트 구성, 기기 소모품 호환성, 대량 발주 단위를 관리합니다.",
        "intro_en": "The office category manages paper sizes, stationery set contents, consumable compatibility, and bulk order units.",
        "products_ko": [
            "A4 복사용지",
            "서류 정리함",
            "저소음 기계식 키보드",
            "노트북 거치대",
            "USB-C 멀티 허브",
            "화이트보드 마커 세트",
            "책상용 파일 랙",
            "모니터 받침대",
        ],
        "products_en": [
            "A4 copy paper",
            "Document file organizer",
            "Silent mechanical keyboard",
            "Laptop stand",
            "USB-C multiport hub",
            "Whiteboard marker set",
            "Desk file rack",
            "Monitor riser stand",
        ],
        "topics_ko": [
            "용지 평량과 규격",
            "소모품 호환 모델",
            "대량 발주 포장 단위",
            "문구 세트 구성 확인",
            "기기 보증 기간",
            "사무실 납품 일정",
        ],
        "topics_en": [
            "Paper weight and sheet size",
            "Consumable compatibility",
            "Bulk order packing units",
            "Stationery set contents",
            "Equipment warranty period",
            "Office delivery scheduling",
        ],
    },
    "packaging": {
        "name_ko": "포장자재",
        "name_en": "Packaging",
        "intro_ko": "포장자재 카테고리는 박스 압축 강도, 완충재 두께, 테이프 접착력, 친환경 표기 기준을 관리합니다.",
        "intro_en": "The packaging category manages box crush strength, cushioning thickness, tape adhesion, and recyclability labels.",
        "products_ko": [
            "골판지 택배 박스",
            "완충 에어캡",
            "종이 테이프",
            "테이프 디스펜서",
            "파손 방지 쿠션지",
            "지퍼 스탠드 파우치",
            "팔레트 랩",
            "라벨 스티커",
        ],
        "products_en": [
            "Corrugated shipping box",
            "Bubble cushion wrap",
            "Paper packing tape",
            "Tape dispenser",
            "Protective cushion paper",
            "Zip stand pouch",
            "Pallet stretch wrap",
            "Label stickers",
        ],
        "topics_ko": [
            "박스 압축 강도 등급",
            "완충재 두께 기준",
            "테이프 접착력 시험",
            "재활용 표기 요건",
            "적재 파렛트 단위",
            "파손 클레임 증빙",
        ],
        "topics_en": [
            "Box crush-strength grades",
            "Cushioning thickness rules",
            "Tape adhesion testing",
            "Recycling label requirements",
            "Pallet loading units",
            "Damage claim evidence",
        ],
    },
    "kitchen": {
        "name_ko": "주방용품",
        "name_en": "Kitchen",
        "intro_ko": "주방용품 카테고리는 식품 접촉 재질, 열원 호환성, 코팅 상태, 세척 및 보관 안내를 관리합니다.",
        "intro_en": "The kitchen category manages food-contact materials, heat-source compatibility, coating condition, and care guidance.",
        "products_ko": [
            "스테인리스 프라이팬",
            "실리콘 조리도구 세트",
            "세라믹 식칼",
            "온도조절 전기포트",
            "밀폐 유리 용기 세트",
            "핸드 블렌더",
            "원목 도마",
            "계량컵 세트",
        ],
        "products_en": [
            "Stainless steel frying pan",
            "Silicone utensil set",
            "Ceramic chef knife",
            "Temperature control kettle",
            "Airtight glass container set",
            "Immersion hand blender",
            "Wooden cutting board",
            "Measuring cup set",
        ],
        "topics_ko": [
            "식품 접촉 재질 표시",
            "열원 호환성 안내",
            "코팅 손상 검수",
            "전기용품 인증 표기",
            "파손 위험 포장",
            "세척·보관 주의문",
        ],
        "topics_en": [
            "Food-contact material labels",
            "Heat-source compatibility",
            "Coating damage inspection",
            "Electrical certification marks",
            "Breakage-risk packing",
            "Washing and storage notes",
        ],
    },
    "lighting": {
        "name_ko": "조명",
        "name_en": "Lighting",
        "intro_ko": "조명 카테고리는 광원 규격, 밝기 단위, 전원 어댑터, 눈부심 완화와 설치 안내를 관리합니다.",
        "intro_en": "The lighting category manages bulb specifications, brightness units, power adapters, glare control, and installation notes.",
        "products_ko": [
            "LED 충전 랜턴",
            "무드등",
            "독서 스탠드",
            "태양광 정원등",
            "센서 현관등",
            "책상용 바 데스크램프",
            "전구 소켓",
            "디머 스위치",
        ],
        "products_en": [
            "Rechargeable LED lantern",
            "Ambient mood lamp",
            "Reading stand lamp",
            "Solar garden light",
            "Motion-sensor porch light",
            "Desk bar lamp",
            "Bulb socket",
            "Dimmer switch",
        ],
        "topics_ko": [
            "광원 밝기와 색온도",
            "충전식 배터리 안전",
            "어댑터 규격 확인",
            "설치 높이와 배선",
            "눈부심 완화 기준",
            "방수·방진 등급",
        ],
        "topics_en": [
            "Brightness and colour temperature",
            "Rechargeable battery safety",
            "Adapter specification checks",
            "Mounting height and wiring",
            "Glare reduction criteria",
            "Ingress protection ratings",
        ],
    },
}

PAGE_TYPE_LABELS = {
    "order": ("주문", "Orders"),
    "goods": ("상품", "Products"),
    "tracking": ("배송", "Tracking"),
    "review": ("리뷰", "Reviews"),
    "coupon": ("쿠폰", "Coupons"),
    "event": ("이벤트", "Events"),
}
KIND_LABELS = {
    "dashboard": ("대시보드", "Dashboard"),
    "list": ("목록", "List"),
    "detail": ("상세", "Detail"),
}

TABLE_COLUMNS = {
    "order": [
        ("id", "주문번호", "Order ID"),
        ("customer", "고객", "Customer"),
        ("product", "상품", "Product"),
        ("status", "상태", "Status"),
        ("amount", "결제금액", "Amount"),
        ("ordered_at", "주문일", "Ordered"),
        ("link", "상세경로", "Detail path"),
    ],
    "goods": [
        ("id", "상품 코드", "SKU"),
        ("product", "상품명", "Product"),
        ("status", "판매 상태", "Status"),
        ("price", "판매가", "Price"),
        ("stock", "재고", "Stock"),
        ("registered_at", "등록일", "Registered"),
        ("link", "상세경로", "Detail path"),
    ],
    "tracking": [
        ("id", "운송장 번호", "Tracking ID"),
        ("carrier", "택배사", "Carrier"),
        ("destination", "도착 지역", "Destination"),
        ("status", "배송 상태", "Status"),
        ("eta", "도착 예정일", "ETA"),
        ("order_ref", "연결 주문", "Order ref"),
        ("link", "상세경로", "Detail path"),
    ],
    "review": [
        ("id", "리뷰 번호", "Review ID"),
        ("product", "상품", "Product"),
        ("author", "작성자", "Author"),
        ("rating", "평점", "Rating"),
        ("status", "게시 상태", "Status"),
        ("created_at", "작성일", "Created"),
        ("link", "상세경로", "Detail path"),
    ],
    "coupon": [
        ("id", "쿠폰 코드", "Coupon code"),
        ("name", "쿠폰명", "Coupon name"),
        ("discount", "할인율", "Discount"),
        ("min_order", "최소 주문금액", "Minimum order"),
        ("status", "상태", "Status"),
        ("valid_until", "유효기간", "Valid until"),
        ("link", "상세경로", "Detail path"),
    ],
    "event": [
        ("id", "이벤트 번호", "Event ID"),
        ("name", "이벤트명", "Event name"),
        ("status", "상태", "Status"),
        ("starts_at", "시작일", "Starts"),
        ("ends_at", "종료일", "Ends"),
        ("channel", "운영 채널", "Channel"),
        ("link", "상세경로", "Detail path"),
    ],
}

DETAIL_SPEC = {
    "order": [
        ("order_id", "id", "주문번호", "Order ID"),
        ("customer", "customer", "고객", "Customer"),
        ("product", "product", "대표 상품", "Primary product"),
        ("status", "status", "주문 상태", "Order status"),
        ("amount", "amount", "결제 금액", "Payment amount"),
        ("ordered_at", "ordered_at", "주문일", "Order date"),
        ("payment_method", "payment_method", "결제 수단", "Payment method"),
        ("shipping_address", "shipping_address", "배송지", "Shipping address"),
        ("courier", "courier", "택배사", "Carrier"),
        ("tracking_no", "tracking_no", "운송장 번호", "Tracking number"),
        ("order_note", "order_note", "배송 메모", "Delivery note"),
    ],
    "goods": [
        ("sku", "id", "상품 코드", "SKU"),
        ("product", "product", "상품명", "Product"),
        ("status", "status", "판매 상태", "Status"),
        ("price", "price", "판매가", "Price"),
        ("stock", "stock", "재고", "Stock"),
        ("registered_at", "registered_at", "등록일", "Registered"),
        ("brand", "brand", "브랜드", "Brand"),
        ("origin", "origin", "원산지", "Origin"),
        ("supplier", "supplier", "공급사", "Supplier"),
        ("warehouse", "warehouse", "보관 창고", "Warehouse"),
        ("barcode", "barcode", "바코드", "Barcode"),
    ],
    "tracking": [
        ("tracking_id", "id", "운송장 번호", "Tracking ID"),
        ("carrier", "carrier", "택배사", "Carrier"),
        ("status", "status", "배송 상태", "Status"),
        ("destination", "destination", "도착 지역", "Destination"),
        ("eta", "eta", "도착 예정일", "Estimated arrival"),
        ("order_ref", "order_ref", "연결 주문", "Order reference"),
        ("sender", "sender", "발송인", "Sender"),
        ("recipient", "recipient", "수령인", "Recipient"),
        ("address", "full_address", "배송 주소", "Delivery address"),
        ("service", "service", "배송 상품", "Service"),
        ("last_scan", "last_scan", "최근 스캔", "Last scan"),
        ("weight", "weight", "중량", "Weight"),
    ],
    "review": [
        ("review_id", "id", "리뷰 번호", "Review ID"),
        ("product", "product", "상품", "Product"),
        ("author", "author", "작성자", "Author"),
        ("rating", "rating", "평점", "Rating"),
        ("status", "status", "게시 상태", "Status"),
        ("created_at", "created_at", "작성일", "Created"),
        ("order_ref", "order_ref", "주문 번호", "Order reference"),
        ("helpful_votes", "helpful_votes", "도움돼요", "Helpful votes"),
        ("verified", "verified", "구매 확인", "Purchase check"),
        ("summary", "summary", "리뷰 요약", "Review summary"),
    ],
    "coupon": [
        ("coupon_id", "id", "쿠폰 코드", "Coupon code"),
        ("name", "name", "쿠폰명", "Coupon name"),
        ("discount", "discount", "할인율", "Discount"),
        ("min_order", "min_order", "최소 주문금액", "Minimum order"),
        ("status", "status", "상태", "Status"),
        ("valid_until", "valid_until", "유효기간", "Valid until"),
        ("issued_to", "issued_to", "발급 대상", "Issued to"),
        ("usage_limit", "usage_limit", "발급 한도", "Usage limit"),
        ("used_count", "used_count", "사용 건수", "Used count"),
        ("channel", "channel", "사용 채널", "Channel"),
    ],
    "event": [
        ("event_id", "id", "이벤트 번호", "Event ID"),
        ("name", "name", "이벤트명", "Event name"),
        ("status", "status", "상태", "Status"),
        ("starts_at", "starts_at", "시작일", "Starts"),
        ("ends_at", "ends_at", "종료일", "Ends"),
        ("channel", "channel", "운영 채널", "Channel"),
        ("manager", "manager", "담당자", "Manager"),
        ("budget", "budget", "예산", "Budget"),
        ("target", "target", "목표 고객", "Target audience"),
        ("landing_page", "landing_page", "랜딩 경로", "Landing path"),
    ],
}

# Site/category mapping for the full profile.  Each entry keeps one page type
# and one theme across its dashboard/list/detail pages.
SHOP_CATEGORY_CONFIG = {
    "haneul-market": [
        ("apparel", "order", "admin_table"),
        ("electronics", "goods", "admin_cards"),
        ("home", "tracking", "mobile_dl"),
    ],
    "haneul-outlet": [
        ("apparel", "coupon", "storefront_cards"),
        ("shoes", "event", "sections"),
        ("outdoor", "review", "role_grid"),
    ],
    "northstar-supply": [
        ("office", "goods", "admin_table"),
        ("electronics", "order", "admin_cards"),
        ("packaging", "tracking", "sections"),
    ],
    "northstar-home": [
        ("home", "review", "storefront_cards"),
        ("kitchen", "coupon", "mobile_dl"),
        ("lighting", "event", "role_grid"),
    ],
}

CHAPTERS_KO = (
    "운영 핸드북",
    "표준 작업 절차",
    "품질 점검 노트",
    "고객 응대 FAQ",
    "정책 및 컴플라이언스",
    "재고 감사 기록",
    "공급사 협업 메모",
    "반품·교환 처리 지침",
)
CHAPTERS_EN = (
    "Operations Handbook",
    "Standard Operating Procedure",
    "Quality Audit Notes",
    "Customer FAQ",
    "Policy and Compliance",
    "Inventory Audit Log",
    "Supplier Collaboration Memo",
    "Returns and Exchange Guide",
)


# ---------------------------------------------------------------------------
# Formatting and deterministic data helpers
# ---------------------------------------------------------------------------


def fmt_date(value: date, lang: str) -> str:
    if lang == "ko":
        return f"{value.year}. {value.month}. {value.day}."
    return f"{MONTHS_EN[value.month - 1]} {value.day}, {value.year}"


def fmt_datetime(value: date, hour: int, minute: int, lang: str) -> str:
    return f"{fmt_date(value, lang)} {hour:02d}:{minute:02d}"


def fmt_money(amount: int, site: dict) -> str:
    if site["currency"] == "KRW":
        return f"{amount:,}원"
    return f"${amount / 100:,.2f}"


def random_amount(rng: core.StableRNG, site: dict, lo: int = 12000, hi: int = 250000) -> int:
    if site["currency"] == "KRW":
        lo_units = max(1, lo // 100)
        hi_units = max(lo_units, hi // 100)
        return rng.randint(lo_units, hi_units) * 100
    lo_cents = max(100, lo // 13)
    hi_cents = max(lo_cents, hi // 13)
    return rng.randint(lo_cents // 50, hi_cents // 50) * 50


def person_name(rng: core.StableRNG, lang: str) -> str:
    if lang == "ko":
        return rng.choice(SURNAMES_KO) + rng.choice(GIVEN_KO)
    return f"{rng.choice(FIRST_EN)} {rng.choice(LAST_EN)}"


def city_name(rng: core.StableRNG, lang: str) -> str:
    if lang == "ko":
        return rng.choice(CITIES_KO)
    city, state, _ = rng.choice(CITIES_EN)
    return f"{city}, {state}"


def address(rng: core.StableRNG, lang: str) -> str:
    if lang == "ko":
        return f"{rng.choice(CITIES_KO)} {rng.choice(STREETS_KO)} {rng.randint(1, 180)}"
    city, state, zip_code = rng.choice(CITIES_EN)
    return f"{rng.randint(10, 980)} {rng.choice(STREETS_EN)}, {city}, {state} {zip_code}"


def route_prefix(site: dict) -> str:
    return "/admin" if site["channel"] == "admin" else "/store"


def dashboard_path(site: dict, page_type: str, category: str) -> str:
    return f"{route_prefix(site)}/{page_type}/{category}/dashboard"


def list_path(site: dict, page_type: str, category: str) -> str:
    return f"{route_prefix(site)}/{page_type}/{category}/list?page=1"


def detail_path(site: dict, page_type: str, category: str, record_id: str) -> str:
    return f"{route_prefix(site)}/{page_type}/{category}/detail?id={record_id}"


def localized(lang: str, ko: str, en: str) -> str:
    return ko if lang == "ko" else en


# ---------------------------------------------------------------------------
# Deterministic world/records
# ---------------------------------------------------------------------------


def build_records(site: dict, category: str, page_type: str, seed: str) -> list[dict]:
    meta = CATEGORY_META[category]
    lang = site["lang"]
    products = meta["products_ko"] if lang == "ko" else meta["products_en"]
    cat_name = meta["name_ko"] if lang == "ko" else meta["name_en"]
    base_rng = core.StableRNG(f"{seed}:base")
    offset = base_rng.randint(1, 97)
    cat_code = category[:3].upper()
    records: list[dict] = []
    for i in range(18):
        rng = core.StableRNG(f"{seed}:record:{i}")
        product = products[rng.randint(0, len(products) - 1)]
        if page_type == "order":
            record_id = f"ORD-2026-{1000 + i * 17 + offset}"
        elif page_type == "goods":
            record_id = f"SKU-{cat_code}-{1000 + i * 13 + offset}"
        elif page_type == "tracking":
            record_id = f"TRK-2026-{100000 + i * 97 + offset * 13}"
        elif page_type == "review":
            record_id = f"REV-2026-{2000 + i * 19 + offset}"
        elif page_type == "coupon":
            record_id = f"CPN-2026-{3000 + i * 23 + offset}"
        else:
            record_id = f"EVT-2026-{4000 + i * 29 + offset}"
        link = detail_path(site, page_type, category, record_id)

        if page_type == "order":
            ordered = date(2026, 3, 2) + timedelta(days=rng.randint(0, 180))
            amount = random_amount(rng, site, 12000, 320000)
            rec = {
                "id": record_id,
                "link": link,
                "customer": person_name(rng, lang),
                "product": product,
                "status": rng.choice(ORDER_STATUSES[lang]),
                "amount": fmt_money(amount, site),
                "ordered_at": fmt_date(ordered, lang),
                "payment_method": rng.choice(PAYMENT_KO if lang == "ko" else PAYMENT_EN),
                "shipping_address": address(rng, lang),
                "courier": rng.choice(CARRIERS_KO if lang == "ko" else CARRIERS_EN),
                "tracking_no": f"{rng.randint(100000000000, 999999999999)}",
                "order_note": rng.choice(ORDER_NOTES_KO if lang == "ko" else ORDER_NOTES_EN),
            }
        elif page_type == "goods":
            registered = date(2026, 1, 8) + timedelta(days=rng.randint(0, 220))
            price = random_amount(rng, site, 9000, 220000)
            stock_n = rng.choice([0, 2, 5, 9, 14, 27, 41, 68, 112])
            stock = f"{stock_n}개" if lang == "ko" else f"{stock_n} units"
            rec = {
                "id": record_id,
                "link": link,
                "product": product,
                "status": rng.choice(GOODS_STATUSES[lang]),
                "price": fmt_money(price, site),
                "stock": stock,
                "registered_at": fmt_date(registered, lang),
                "brand": rng.choice(BRANDS_KO if lang == "ko" else BRANDS_EN),
                "origin": rng.choice(ORIGINS_KO if lang == "ko" else ORIGINS_EN),
                "supplier": rng.choice(SUPPLIERS_KO if lang == "ko" else SUPPLIERS_EN),
                "warehouse": rng.choice(WAREHOUSES_KO if lang == "ko" else WAREHOUSES_EN),
                "barcode": f"88{rng.randint(10**10, 10**11 - 1)}",
            }
        elif page_type == "tracking":
            eta_date = date(2026, 4, 1) + timedelta(days=rng.randint(0, 170))
            scan_date = eta_date - timedelta(days=rng.randint(0, 3))
            scan_h = rng.randint(7, 21)
            scan_m = rng.randint(0, 59)
            recipient = person_name(rng, lang)
            service = (
                rng.choice(["표준 배송", "익일 배송", "안전 배송"])
                if lang == "ko"
                else rng.choice(["Standard Parcel", "Next-day Parcel", "Careful Freight"])
            )
            rec = {
                "id": record_id,
                "link": link,
                "carrier": rng.choice(CARRIERS_KO if lang == "ko" else CARRIERS_EN),
                "destination": city_name(rng, lang),
                "status": rng.choice(TRACKING_STATUSES[lang]),
                "eta": fmt_date(eta_date, lang),
                "order_ref": f"ORD-2026-{1000 + rng.randint(1, 900)}",
                "sender": site["company"],
                "recipient": recipient,
                "full_address": address(rng, lang),
                "service": service,
                "last_scan": fmt_datetime(scan_date, scan_h, scan_m, lang),
                "weight": f"{rng.randint(1, 150)}.{rng.randint(0, 9)} kg",
            }
        elif page_type == "review":
            created = date(2026, 2, 10) + timedelta(days=rng.randint(0, 200))
            rating_n = rng.choice([5, 5, 4, 4, 3, 2, 1])
            templates = REVIEW_SUMMARY_KO if lang == "ko" else REVIEW_SUMMARY_EN
            summary = rng.choice(templates).format(product=product)
            helpful_n = rng.randint(0, 48)
            rec = {
                "id": record_id,
                "link": link,
                "product": product,
                "author": person_name(rng, lang),
                "rating": f"{rating_n} / 5",
                "status": rng.choice(REVIEW_STATUSES[lang]),
                "created_at": fmt_date(created, lang),
                "order_ref": f"ORD-2026-{1000 + rng.randint(1, 900)}",
                "helpful_votes": f"{helpful_n}명" if lang == "ko" else f"{helpful_n} votes",
                "verified": "구매 확인" if lang == "ko" else "Verified purchase",
                "summary": summary,
            }
        elif page_type == "coupon":
            pct = rng.choice([5, 10, 15, 20, 25])
            name = (
                f"{cat_name} {pct}% 할인"
                if lang == "ko"
                else f"{cat_name} {pct}% off"
            )
            valid = date(2026, 5, 1) + timedelta(days=rng.randint(0, 180))
            min_amount = random_amount(rng, site, 20000, 150000)
            limit = rng.choice([100, 300, 500, 1000])
            used = rng.randint(0, limit)
            rec = {
                "id": record_id,
                "link": link,
                "name": name,
                "discount": f"{pct}%",
                "min_order": fmt_money(min_amount, site),
                "status": rng.choice(COUPON_STATUSES[lang]),
                "valid_until": fmt_date(valid, lang),
                "issued_to": "전체 회원" if lang == "ko" else "All members",
                "usage_limit": f"{limit}회" if lang == "ko" else f"{limit} uses",
                "used_count": f"{used}회" if lang == "ko" else f"{used} uses",
                "channel": "온라인몰" if lang == "ko" else "Online store",
            }
        else:
            season = (
                rng.choice(["봄맞이", "여름", "가을", "겨울"])
                if lang == "ko"
                else rng.choice(["Spring", "Summer", "Autumn", "Winter"])
            )
            name = (
                f"{cat_name} {season} 기획전"
                if lang == "ko"
                else f"{cat_name} {season} Edit"
            )
            start = date(2026, 3, 1) + timedelta(days=rng.randint(0, 180))
            end = start + timedelta(days=rng.randint(3, 21))
            budget = random_amount(rng, site, 500000, 5000000)
            channel = (
                rng.choice(["온라인몰", "전 채널", "앱 전용"])
                if lang == "ko"
                else rng.choice(["Online store", "All channels", "App only"])
            )
            rec = {
                "id": record_id,
                "link": link,
                "name": name,
                "status": rng.choice(EVENT_STATUSES[lang]),
                "starts_at": fmt_date(start, lang),
                "ends_at": fmt_date(end, lang),
                "channel": channel,
                "manager": person_name(rng, lang),
                "budget": fmt_money(budget, site),
                "target": (
                    f"{rng.randint(50, 500)}명"
                    if lang == "ko"
                    else f"{rng.randint(50, 500)} customers"
                ),
                "landing_page": f"/store/{category}/event/{record_id.lower()}",
            }
        records.append(rec)
    return records


def build_items(page_type: str, records: list[dict], count: int = 12) -> list[dict]:
    columns = TABLE_COLUMNS[page_type]
    items = []
    for rec in records[:count]:
        items.append({key: rec[key] for key, _, _ in columns})
    return items


def build_detail_fields(page_type: str, record: dict) -> dict:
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
    page_type: str,
    page_kind: str,
    seed: str,
) -> str:
    meta = CATEGORY_META[category]
    lang = site["lang"]
    rng = core.StableRNG(f"{seed}:fill:{index}")
    ko = lang == "ko"
    cat_name = meta["name_ko"] if ko else meta["name_en"]
    products = meta["products_ko"] if ko else meta["products_en"]
    topics = meta["topics_ko"] if ko else meta["topics_en"]
    type_label = PAGE_TYPE_LABELS[page_type][0 if ko else 1]
    kind_label = KIND_LABELS[page_kind][0 if ko else 1]
    site_name = site["display_name"]
    chapter = (CHAPTERS_KO if ko else CHAPTERS_EN)[index % len(CHAPTERS_KO if ko else CHAPTERS_EN)]
    topic = topics[index % len(topics)]
    product_a = products[(index * 3) % len(products)]
    product_b = products[(index * 5 + 1) % len(products)]
    product_c = products[(index * 7 + 2) % len(products)]
    reviewer = person_name(rng, lang)
    audit_date = fmt_date(
        date(2026, 1, 5) + timedelta(days=(index * 3 + rng.randint(0, 2)) % 240),
        lang,
    )
    heading = f"{cat_name} {chapter} {index + 1}: {topic}"

    if ko:
        paragraphs = [
            f"{site_name} 운영팀은 {cat_name} {chapter} {index + 1}장에서 {type_label} 레코드를 승인하기 전에 {topic} 항목을 확인합니다. 이 문서는 2026년 운영 주기에 {product_a}, {product_b} 상품을 처리하는 {kind_label} 화면의 기준 메모로 사용합니다.",
            f"{type_label} 항목을 승인하기 전에 카테고리 담당자는 원본 문서와 현재 레코드를 대조하고, {product_a}의 라벨과 수량, 가격, 상태, 도착 정보를 확인한 뒤 검토 날짜를 감사 기록에 남깁니다. 차이가 발견되면 같은 영업일 안에 운영 데스크로 보고해야 합니다.",
            f"{cat_name} 카테고리의 이전 기록을 보면 대부분의 수정은 옵션 코드 불일치, 배송 스캔 지연, 오래된 홍보 문구, 공급사 참조 누락에서 발생했습니다. 레코드가 초안, 판매중, 종료 상태로 바뀔 때마다 {topic} 체크리스트를 다시 읽어야 합니다.",
            f"{product_b}의 표준 보관 기간은 마지막 거래일로부터 12개월입니다. 보관용 복사본은 읽기 전용으로 유지하며, 작업 표에 더 최신 {type_label} 레코드가 있으면 보관용 파일을 기준으로 삼지 않습니다.",
            f"{site_name} 교육 자료는 쉬운 문장, 일관된 날짜 표기, 입고 담당자와 {cat_name} 코디네이터 사이의 명확한 인수인계를 강조합니다. 수동 수정이 필요하면 두 번째 검토자, 사유 코드, 짧은 설명을 기록 이력에 남겨야 합니다.",
            f"{product_c}의 공급사 협의는 매주 정해진 일정으로 진행합니다. 재고나 판매 가능 상태를 바꾸기 전에 구매 참조 번호, 입고 예정일, 포장 상태, 반품 승인 여부를 확인합니다.",
            f"{index + 1}번 감사 샘플은 {reviewer} 담당자가 {audit_date}에 검토했습니다. 담당자는 활성 {type_label} 행 세 개, 보관 행 두 개, 숨김 초안 행 하나를 확인하고 {topic} 관련 미결 사항이 없는지 점검했습니다.",
            f"고객이나 내부 팀이 {cat_name} 레코드에 이의를 제기하면 레코드 번호, 연결 링크, 최근 스캔 또는 영수증, 검토자 메모를 모읍니다. 영업일 기준 이틀 안에 처리하고 최종 결정을 {kind_label} 이력에 첨부하며 이전 메모는 직접 고치지 않습니다.",
        ]
        steps = [
            f"{product_a} 코드, 옵션 라벨, 수량이 입고 전표와 같은지 확인합니다.",
            f"{topic} 항목이 최신 승인 개정과 일치하는지 점검합니다.",
            f"검토자 이름({reviewer}), 검토일({audit_date}), 사유 코드를 기록합니다.",
            f"배송이나 반품이 있으면 {product_b}의 운송장 또는 공급사 참조를 첨부합니다.",
            f"가격, 재고, 상태 충돌이 해결되지 않으면 {cat_name} 카테고리 리드에게 보고합니다.",
            f"보관용 내보내기는 읽기 전용으로 두고 활성 {type_label} 건수에서 제외합니다.",
        ]
        faq = [
            (
                f"{cat_name} 팀은 {topic} 항목을 얼마나 자주 확인해야 하나요?",
                f"매주 한 번, 그리고 {type_label} 레코드 상태가 바뀌거나 공급사 공지가 들어올 때마다 확인합니다.",
            ),
            (
                f"{product_a} 데이터가 보관 파일과 다르면 어떻게 하나요?",
                f"활성 {type_label} 레코드를 기준으로 삼고 보관 파일과의 차이를 감사 기록에 남깁니다.",
            ),
            (
                f"{product_b}의 수동 수정은 누가 승인하나요?",
                f"{cat_name} 카테고리 리드가 두 번째 검토자의 증빙을 확인한 뒤 승인합니다.",
            ),
        ]
    else:
        paragraphs = [
            f"{site_name} keeps this {cat_name.lower()} {chapter.lower()} chapter for {type_label.lower()} records so staff can confirm {topic.lower()} before publishing any change. The note is part of the {kind_label.lower()} workspace for {product_a} and {product_b} during the 2026 review cycle.",
            f"Before a {type_label.lower()} entry is approved, the category coordinator compares the source document with the live record, checks the label on {product_a}, and records the review date in the audit log. Any mismatch in quantity, price, status, or destination must be escalated to the operations desk on the same business day.",
            f"Historical notes for {cat_name.lower()} show that most corrections come from mismatched option codes, delayed carrier scans, stale promotional copy, or incomplete supplier references. Staff should re-read the {topic.lower()} checklist whenever a record moves between draft, active, and closed states.",
            f"For {product_b}, the standard retention window is twelve months from the last transaction date. Archived copies stay read-only and must not be used as the primary source when a newer {type_label.lower()} record exists in the working table.",
            f"Training reminders for {site_name} emphasise plain-language notes, consistent date formats, and a clear handover between the intake team and the {cat_name.lower()} coordinator. Any manual override requires a second reviewer, a reason code, and a short written explanation in the record history.",
            f"Supplier communication for {product_c} follows the weekly review cadence. Confirm the purchase reference, expected arrival window, packaging condition, and return authorisation before updating stock or availability in the {cat_name.lower()} workspace.",
            f"Audit sample {index + 1} was reviewed by {reviewer} on {audit_date}. The reviewer checked three active {type_label.lower()} rows, two archived rows, and one hidden draft row, then signed the checklist without leaving open exceptions for {topic.lower()}.",
            f"When a customer or internal team disputes a {cat_name.lower()} record, collect the record id, the related link, the latest scan or receipt, and the reviewer note. Resolve the case within two business days and attach the final decision to the {kind_label.lower()} history rather than editing older notes.",
        ]
        steps = [
            f"Confirm the {product_a} code, option label, and quantity against the intake sheet.",
            f"Verify that the {topic.lower()} fields match the latest approved revision.",
            f"Record the reviewer name ({reviewer}), review date ({audit_date}), and reason code.",
            f"Attach the carrier or supplier reference for {product_b} when a shipment or return is involved.",
            f"Escalate unresolved price, stock, or status conflicts to the {cat_name.lower()} category lead.",
            f"Keep archived exports read-only and exclude them from active {type_label.lower()} counts.",
        ]
        faq = [
            (
                f"How often should {cat_name.lower()} teams review {topic.lower()}?",
                f"Review the checklist weekly and whenever a {type_label.lower()} record changes state or a supplier notice arrives.",
            ),
            (
                f"What should staff do when {product_a} data conflicts with an archived file?",
                f"Use the active {type_label.lower()} record as the source of truth and note the archived file in the audit log.",
            ),
            (
                f"Who approves a manual correction for {product_b}?",
                f"The {cat_name.lower()} category lead approves the correction after a second reviewer checks the evidence.",
            ),
        ]

    parts = [
        f'<section class="handbook-chapter" data-chapter="{index}">',
        f"<h3>{core.esc(heading)}</h3>",
    ]
    for paragraph in paragraphs:
        parts.append(f"<p>{core.esc(paragraph)}</p>")
    parts.append("<ol>")
    for step in steps:
        parts.append(f"<li>{core.esc(step)}</li>")
    parts.append("</ol>")
    parts.append("<dl>")
    for question, answer in faq:
        parts.append(f"<dt>{core.esc(question)}</dt>")
        parts.append(f"<dd>{core.esc(answer)}</dd>")
    parts.append("</dl>")
    parts.append("</section>")
    return "".join(parts)


# ---------------------------------------------------------------------------
# Page chrome, distractors, and truth block rendering
# ---------------------------------------------------------------------------


def render_header(site: dict) -> str:
    lang = site["lang"]
    ko = lang == "ko"
    base = site["base_url"]
    prefix = route_prefix(site)
    items = [
        (localized(lang, "대시보드", "Dashboard"), f"{base}{prefix}/dashboard"),
        (localized(lang, "주문", "Orders"), f"{base}{prefix}/order"),
        (localized(lang, "상품", "Products"), f"{base}{prefix}/goods"),
        (localized(lang, "배송", "Tracking"), f"{base}{prefix}/tracking"),
        (localized(lang, "리뷰", "Reviews"), f"{base}{prefix}/review"),
        (localized(lang, "쿠폰", "Coupons"), f"{base}{prefix}/coupon"),
        (localized(lang, "이벤트", "Events"), f"{base}{prefix}/event"),
        (localized(lang, "고객센터", "Help center"), f"{base}/help"),
    ]
    nav_links = "".join(
        f'<a href="{core.esc(href)}">{core.esc(label)}</a>' for label, href in items
    )
    search_label = localized(lang, "통합 검색", "Global search")
    search_button = localized(lang, "검색", "Search")
    return (
        '<header class="site-header">'
        f'<div class="brand"><a href="{core.esc(base)}/">{core.esc(site["display_name"])}</a></div>'
        f'<nav id="main-menu" aria-label="{core.esc(localized(lang, "주 메뉴", "Main menu"))}">{nav_links}</nav>'
        f'<form id="global-search" action="{core.esc(base)}/search" method="get">'
        f'<label for="global-query">{core.esc(search_label)}</label>'
        '<input id="global-query" name="q" value="">'
        f'<button type="submit">{core.esc(search_button)}</button>'
        "</form>"
        "</header>"
    )


def render_footer(site: dict) -> str:
    lang = site["lang"]
    base = site["base_url"]
    return (
        '<footer id="site-footer">'
        f'<p>{core.esc(site["company"])} · {core.esc(site["address"])} · {core.esc(site["phone"])} · {core.esc(site["email"])}</p>'
        f'<p>© 2026 {core.esc(site["display_name"])}. {core.esc(localized(lang, "모든 권리 보유.", "All rights reserved."))}</p>'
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
    page_type: str,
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
    products = meta["products_ko"] if ko else meta["products_en"]
    type_label = PAGE_TYPE_LABELS[page_type][0 if ko else 1]
    kind_label = KIND_LABELS[page_kind][0 if ko else 1]
    base = site["base_url"]
    prefix = route_prefix(site)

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
        f'<p class="page-meta">{core.esc(site["display_name"])} · {core.esc(cat_name)} · '
        f"{core.esc(type_label)} · {core.esc(kind_label)}</p>"
    )
    parts.append("</section>")

    # Menu and footer distractors are rendered by render_header/render_footer.
    add("menu", localized(lang, "고객센터", "Help center"))
    add("footer", site["address"])

    # Notice shown on every page.
    notice_sample = localized(lang, "점검 안내", "Maintenance notice")
    notice_body = localized(
        lang,
        "매주 화요일 02:00~03:00 사이에 색인 작업이 진행되며, 이 시간에는 일부 보조 위젯이 지연될 수 있습니다.",
        "Indexing runs every Tuesday between 02:00 and 03:00, and some secondary widgets may lag during that window.",
    )
    parts.append(
        '<aside class="notice" role="note">'
        f"<strong>{core.esc(notice_sample)}</strong>"
        f"<p>{core.esc(notice_body)}</p>"
        "</aside>"
    )
    add("notice", notice_sample)

    # Dashboard KPI cards and chart-like table.
    if page_kind == "dashboard":
        kpi_sample = localized(lang, "주간 총 거래액", "Weekly gross volume")
        kpi_values = [
            fmt_money(random_amount(rng, site, 800000, 3500000), site),
            localized(lang, f"{rng.randint(18, 96)}건", f"{rng.randint(18, 96)} records"),
            f"{rng.randint(1, 9)}.{rng.randint(0, 9)}%",
            localized(lang, f"{rng.randint(4, 18)}명", f"{rng.randint(4, 18)} staff"),
        ]
        kpi_labels = [
            (kpi_sample, localized(lang, "최근 7일 결제 기준", "Last 7 days of payments")),
            (
                localized(lang, "처리 중 레코드", "Open records"),
                localized(lang, "초안과 검수 대기 포함", "Includes drafts and pending checks"),
            ),
            (
                localized(lang, "반품률", "Return rate"),
                localized(lang, "최근 30일 평균", "30-day rolling average"),
            ),
            (
                localized(lang, "활성 담당자", "Active staff"),
                localized(lang, "이번 주 로그인 기준", "Signed in this week"),
            ),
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

        chart_sample = localized(lang, "14일 추이 차트", "14-day trend chart")
        parts.append('<section class="trend-chart">')
        parts.append('<table id="trend-table">')
        parts.append(f"<caption>{core.esc(chart_sample)}</caption>")
        parts.append(
            "<thead><tr>"
            f"<th>{core.esc(localized(lang, '일자', 'Day'))}</th>"
            f"<th>{core.esc(localized(lang, '레코드', 'Records'))}</th>"
            f"<th>{core.esc(localized(lang, '금액', 'Amount'))}</th>"
            "</tr></thead><tbody>"
        )
        for day in range(1, 8):
            day_value = date(2026, 6, day)
            parts.append(
                "<tr>"
                f"<td>{core.esc(fmt_date(day_value, lang))}</td>"
                f"<td>{rng.randint(4, 38)}</td>"
                f"<td>{core.esc(fmt_money(random_amount(rng, site, 80000, 900000), site))}</td>"
                "</tr>"
            )
        parts.append("</tbody></table></section>")
        add("trend_chart", chart_sample)

    # Filters and status tabs for dashboard/list pages.
    if page_kind in ("dashboard", "list"):
        tab_sample = localized(lang, "전체 상태", "All statuses")
        tabs = [
            tab_sample,
            localized(lang, "이번 주", "This week"),
            localized(lang, "검토 필요", "Needs review"),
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

    # Detail pages get a compact action bar and related-records decoy.
    if page_kind == "detail":
        parts.append('<section class="record-actions">')
        for label in (
            localized(lang, "레코드 수정", "Edit record"),
            localized(lang, "복제", "Duplicate"),
            localized(lang, "PDF 내보내기", "Export PDF"),
        ):
            parts.append(f'<button type="button">{core.esc(label)}</button>')
        parts.append("</section>")
        related_sample = localized(lang, "연관 레코드", "Related records")
        parts.append('<section id="related-records" class="related">')
        parts.append(f"<h2>{core.esc(related_sample)}</h2>")
        parts.append("<ul>")
        for j in range(3):
            rel_id = f"REL-2025-{8100 + j}"
            parts.append(
                f"<li><strong>{core.esc(rel_id)}</strong> "
                f"{core.esc(products[(j + 2) % len(products)])} · "
                f"{core.esc(records[(j + 1) % len(records)]['status'])}</li>"
            )
        parts.append("</ul></section>")
        add("related_records", related_sample)

    # Recommendation cards.
    rec_sample = (
        f"{cat_name} 추천 상품" if ko else f"Recommended {cat_name}"
    )
    parts.append('<section id="recommendations" class="cards">')
    parts.append(f"<h2>{core.esc(rec_sample)}</h2>")
    parts.append('<div class="card-grid">')
    for j in range(3):
        product = products[(j * 2 + 1) % len(products)]
        parts.append(
            '<article class="card">'
            f"<h3>{core.esc(product)}</h3>"
            f"<p>{core.esc(fmt_money(random_amount(rng, site, 12000, 180000), site))}</p>"
            f'<a href="{core.esc(base)}{core.esc(prefix)}/{core.esc(page_type)}/{core.esc(category)}/detail?id=REC-{j + 1}">'
            f"{core.esc(localized(lang, '상세 보기', 'View details'))}</a>"
            "</article>"
        )
    parts.append("</div></section>")
    add("recommendation", rec_sample)

    # Archive/decoy table with ids that never appear in the truth block.
    archive_sample = localized(lang, "보관용 내보내기 미리보기", "Archived export preview")
    decoy_products = [
        products[(j + 3) % len(products)] for j in range(3)
    ]
    parts.append('<section id="archive-preview" class="decoy-archive">')
    parts.append('<table id="decoy-archive-table">')
    parts.append(f"<caption>{core.esc(archive_sample)}</caption>")
    parts.append(
        "<thead><tr>"
        f"<th>{core.esc(localized(lang, '보관 번호', 'Archive ID'))}</th>"
        f"<th>{core.esc(localized(lang, '항목', 'Item'))}</th>"
        f"<th>{core.esc(localized(lang, '상태', 'Status'))}</th>"
        f"<th>{core.esc(localized(lang, '금액', 'Amount'))}</th>"
        "</tr></thead><tbody>"
    )
    for j in range(3):
        parts.append(
            "<tr>"
            f"<td>ARCH-2025-{9001 + j}</td>"
            f"<td>{core.esc(decoy_products[j])}</td>"
            f"<td>{core.esc(localized(lang, '보관됨', 'Archived'))}</td>"
            f"<td>{core.esc(fmt_money(random_amount(rng, site, 9000, 190000), site))}</td>"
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
            f"<td>{core.esc(decoy_products[(j + 1) % len(decoy_products)])}</td>"
            f"<td>{core.esc(localized(lang, '초안', 'Draft'))}</td>"
            "</tr>"
        )
    parts.append("</tbody></table></section>")
    add("hidden_rows", hidden_sample)

    # Quick-edit inputs with different ids from the truth block.
    quick_sample = localized(lang, "빠른 수정 입력값", "Quick edit fields")
    parts.append('<section id="quick-edit-panel" class="quick-edit">')
    parts.append(f'<form id="decoy-quick-edit" action="{core.esc(current_path)}" method="post">')
    parts.append("<fieldset>")
    parts.append(f"<legend>{core.esc(quick_sample)}</legend>")
    for field_id, label in (
        ("quick-edit-note", localized(lang, "메모", "Note")),
        ("quick-edit-tag", localized(lang, "태그", "Tag")),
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
    page_type: str,
    page_kind: str,
    items: list[dict],
) -> str:
    lang = site["lang"]
    ko = lang == "ko"
    meta = CATEGORY_META[category]
    cat_name = meta["name_ko"] if ko else meta["name_en"]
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
        label = label_ko if ko else label_en
        parts.append(f"<th>{core.esc(label)}</th>")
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
    page_type: str,
    page_kind: str,
    fields: dict,
) -> str:
    lang = site["lang"]
    ko = lang == "ko"
    meta = CATEGORY_META[category]
    cat_name = meta["name_ko"] if ko else meta["name_en"]
    type_label = PAGE_TYPE_LABELS[page_type][0 if ko else 1]
    kind_label = KIND_LABELS[page_kind][0 if ko else 1]
    heading = f"{cat_name} {type_label} {kind_label}"
    parts = [
        '<section id="primary-record-detail" class="primary-record-block">',
        f"<h2>{core.esc(heading)}</h2>",
        '<dl class="record-fields">',
    ]
    for truth_key, _, label_ko, label_en in DETAIL_SPEC[page_type]:
        label = label_ko if ko else label_en
        parts.append(f"<dt>{core.esc(label)}</dt>")
        parts.append(f"<dd>{core.esc(fields[truth_key])}</dd>")
    parts.append("</dl></section>")
    return "".join(parts)


# ---------------------------------------------------------------------------
# Page building
# ---------------------------------------------------------------------------


def build_page(
    profile: str,
    site_key: str,
    category: str,
    page_type: str,
    theme: str,
    page_kind: str,
) -> core.Page:
    site = sites.COMMERCE_SITES[site_key]
    operator_key = site["operator"]
    lang = site["lang"]
    ko = lang == "ko"
    meta_cat = CATEGORY_META[category]
    cat_name = meta_cat["name_ko"] if ko else meta_cat["name_en"]
    type_label = PAGE_TYPE_LABELS[page_type][0 if ko else 1]
    kind_label = KIND_LABELS[page_kind][0 if ko else 1]
    title = f"{site['display_name']} {cat_name} {type_label} {kind_label}"

    seed = f"commerce:{operator_key}:{site_key}:{category}:{page_type}:{page_kind}"
    records = build_records(
        site,
        category,
        page_type,
        f"commerce:{operator_key}:{site_key}:{category}:{page_type}",
    )
    record = records[0]

    page_id = f"commerce.{operator_key}.{site_key}.{category}.{page_type}.{page_kind}"
    base = site["base_url"]
    dash_url = base + dashboard_path(site, page_type, category)
    list_url = base + list_path(site, page_type, category)
    if page_kind == "dashboard":
        url = dash_url
        parent_url = base + "/"
        current_path = dashboard_path(site, page_type, category)
    elif page_kind == "list":
        url = list_url
        parent_url = dash_url
        current_path = list_path(site, page_type, category)
    else:
        detail_rel = detail_path(site, page_type, category, record["id"])
        url = base + detail_rel
        parent_url = list_url
        current_path = detail_rel

    if page_kind in ("dashboard", "list"):
        truth_id = "primary-record-table"
        tail_window_tokens = 12000
        items = build_items(page_type, records)
        truth_block = render_table_truth(site, category, page_type, page_kind, items)
        domain_payload = {"items": items}
    else:
        truth_id = "primary-record-detail"
        tail_window_tokens = 65000
        fields = build_detail_fields(page_type, record)
        truth_block = render_detail_truth(site, category, page_type, page_kind, fields)
        domain_payload = {"fields": fields}

    chrome_html, distractor_entries, meta_distractors = render_chrome_and_decoys(
        site,
        category,
        page_type,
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
        f"{cat_name} 운영 핸드북 및 정책 문서",
        f"{cat_name} operations handbook and policy notes",
    )

    initial_html = (
        "<!DOCTYPE html>"
        f'<html lang="{core.esc(lang)}">'
        "<head>"
        '<meta charset="utf-8">'
        f"<title>{core.esc(title)}</title>"
        "<style>"
        "body{font-family:system-ui,sans-serif;margin:0;background:#f6f7f9;color:#1c2430}"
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
        '<section id="category-handbook" class="handbook">'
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
        lambda index: filler_block(
            index, site, category, page_type, page_kind, seed
        ),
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
        "domain": "commerce",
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
        domain="commerce",
        url=url,
        html=html,
        truth=truth,
        meta=meta,
    )


def build_pages(profile: str) -> list[core.Page]:
    if profile not in ("full", "smoke"):
        raise ValueError(f"unknown profile: {profile!r} (expected 'full' or 'smoke')")
    if profile == "smoke":
        combos = [("haneul-market", "apparel", "order", "admin_table")]
    else:
        combos = []
        for site_key in ("haneul-market", "haneul-outlet", "northstar-supply", "northstar-home"):
            for category, page_type, theme in SHOP_CATEGORY_CONFIG[site_key]:
                combos.append((site_key, category, page_type, theme))
    pages: list[core.Page] = []
    for site_key, category, page_type, theme in combos:
        for page_kind in ("dashboard", "list", "detail"):
            pages.append(
                build_page(
                    profile,
                    site_key,
                    category,
                    page_type,
                    theme,
                    page_kind,
                )
            )
    pages.sort(key=lambda page: page.page_id)
    return pages


__all__ = ["build_pages"]
