"""Content domain generator for the longform synthetic HTML suite.

Implements SPEC.md task 04: two fictional publishers, three categories each,
and hub/article pages for every publisher/category combination.  Articles live
inside ``<article id="article-main">`` and hub lists inside
``<section id="article-list">``; both truth blocks sit at the tail of the page
and are grown with ``core.grow_html``.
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

# Phrases that must appear only outside the truth block.
MUST_EXCLUDE = {
    "ko": [
        "주간 뉴스레터 구독",
        "독자 댓글",
        "후원 광고",
        "쿠키 설정",
        "함께 읽으면 좋은 글",
        "이번 주 인기 글",
    ],
    "en": [
        "Subscribe to the weekly newsletter",
        "Reader comments",
        "Sponsored placement",
        "Cookie preferences",
        "Related reading",
        "Most popular this week",
    ],
}

CATEGORY_META = {
    "customs-guide": {
        "name_ko": "통관 가이드",
        "name_en": "Customs Guide",
        "article_title_ko": "수입 통관 서류 준비와 검토 실무 가이드",
        "article_title_en": "A Practical Guide to Import Customs Documentation",
        "dek_ko": "수입 신고 전 핵심 서류를 정리하고 품목분류, 원산지, 관세사 협의 기록을 점검하는 실무 절차를 설명합니다.",
        "dek_en": "A practical walkthrough for assembling import declaration documents and checking classification, origin, and broker consultation records.",
        "topics_ko": [
            "수입 신고 전 서류 목록 확인",
            "품목분류와 세율 검토",
            "원산지 증명서 대조",
            "운송 서류와 화물 정보 일치",
            "관세사 사전 상담 기록",
            "통관 보류 대응과 사후 관리",
        ],
        "topics_en": [
            "Import declaration document checklist",
            "Tariff classification and duty rate review",
            "Certificate of origin verification",
            "Matching transport documents to cargo data",
            "Broker consultation record",
            "Customs hold response and follow-up",
        ],
        "must_include_ko": [
            "수입 신고 전 서류 대조",
            "품목분류 검토",
            "원산지 증명 확인",
            "관세사 사전 상담",
        ],
        "must_include_en": [
            "pre-clearance document review",
            "HS classification check",
            "certificate of origin verification",
            "broker consultation record",
        ],
        "filler_topics_ko": [
            "신고 서류 목록 검토",
            "품목분류 근거 자료",
            "원산지 증빙 보관",
            "운송 서류 대조",
            "관세 평가 기준",
            "보류 사유 기록",
        ],
        "filler_topics_en": [
            "Declaration document review",
            "Classification evidence file",
            "Origin proof retention",
            "Transport document matching",
            "Customs valuation basis",
            "Hold reason log",
        ],
        "slug": "import-customs-documentation-guide",
    },
    "warehouse-sop": {
        "name_ko": "창고 SOP",
        "name_en": "Warehouse SOP",
        "article_title_ko": "창고 입고 검수와 보관 표준 작업 절차",
        "article_title_en": "Warehouse Receiving and Storage Standard Operating Procedure",
        "dek_ko": "입고 검수, 보관 위치 배정, 선입선출 순환, 사이클 카운트까지 창고 운영의 기본 절차를 단계별로 정리합니다.",
        "dek_en": "A step-by-step reference for receiving inspection, bin assignment, first-in first-out rotation, and cycle counting in warehouse operations.",
        "topics_ko": [
            "입고 검수 전 준비 사항",
            "수량과 파손 확인 절차",
            "보관 위치 배정과 라벨링",
            "선입선출 순환과 로트 관리",
            "사이클 카운트와 재고 조정",
            "안전 재고와 보충 발주",
        ],
        "topics_en": [
            "Preparing for receiving inspection",
            "Quantity and damage verification",
            "Bin assignment and labelling",
            "First-in first-out rotation and lot control",
            "Cycle counting and inventory adjustment",
            "Safety stock and replenishment ordering",
        ],
        "must_include_ko": [
            "입고 검수 체크리스트",
            "선입선출 보관 원칙",
            "사이클 카운트 절차",
            "안전 재고 보충 기준",
        ],
        "must_include_en": [
            "receiving inspection checklist",
            "first-in first-out storage rule",
            "cycle count procedure",
            "safety stock replenishment threshold",
        ],
        "filler_topics_ko": [
            "입고 검수 기록",
            "보관 위치 배정",
            "선입선출 순환",
            "사이클 카운트",
            "보충 발주 기준",
            "격리 구역 관리",
        ],
        "filler_topics_en": [
            "Receiving inspection log",
            "Bin assignment record",
            "First-in first-out rotation",
            "Cycle count sheet",
            "Replenishment threshold",
            "Quarantine zone control",
        ],
        "slug": "warehouse-receiving-and-storage-sop",
    },
    "product-manual": {
        "name_ko": "제품 매뉴얼",
        "name_en": "Product Manual",
        "article_title_ko": "가정용 전자제품 설치와 유지관리 안내서",
        "article_title_en": "Installation and Maintenance Guide for Household Electronics",
        "dek_ko": "설치 전 안전 점검, 전원 사양 확인, 정기 청소 주기, 보증 등록까지 사용자가 알아야 할 핵심 내용을 정리합니다.",
        "dek_en": "Key guidance for users covering pre-installation safety checks, power specification verification, cleaning intervals, and warranty registration.",
        "topics_ko": [
            "포장 해제와 구성품 확인",
            "설치 위치와 환기 조건",
            "전원 연결과 어댑터 사양",
            "일상 사용과 안전 주의사항",
            "청소 주기와 소모품 관리",
            "보증 등록과 서비스 요청",
        ],
        "topics_en": [
            "Unpacking and checking package contents",
            "Installation location and ventilation",
            "Power connection and adapter ratings",
            "Daily use and safety precautions",
            "Cleaning intervals and consumables",
            "Warranty registration and service requests",
        ],
        "must_include_ko": [
            "설치 전 안전 점검",
            "전원 사양 확인",
            "정기 청소 주기",
            "보증 기간 등록",
        ],
        "must_include_en": [
            "pre-installation safety check",
            "power specification verification",
            "scheduled cleaning interval",
            "warranty registration",
        ],
        "filler_topics_ko": [
            "설치 전 점검",
            "전원과 어댑터 사양",
            "청소와 보관",
            "소모품 교체",
            "안전 경고 표기",
            "보증 등록 절차",
        ],
        "filler_topics_en": [
            "Pre-installation checks",
            "Power and adapter ratings",
            "Cleaning and storage",
            "Consumable replacement",
            "Safety warning labels",
            "Warranty registration steps",
        ],
        "slug": "product-installation-and-care-manual",
    },
}

KIND_LABELS = {
    "hub": ("아티클 허브", "Article Hub"),
    "article": ("아티클", "Article"),
}

RESEARCH_CHAPTERS_KO = (
    "편집 리서치 노트",
    "자료 검증 기록",
    "용어 정리 노트",
    "표와 도표 점검",
    "검토 회의 요약",
    "보관 및 개정 이력",
)
RESEARCH_CHAPTERS_EN = (
    "Editorial Research Note",
    "Source Verification Log",
    "Terminology Review Note",
    "Table and Figure Check",
    "Review Meeting Summary",
    "Archive and Revision History",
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


def person_name(rng: core.StableRNG, lang: str) -> str:
    if lang == "ko":
        return rng.choice(SURNAMES_KO) + rng.choice(GIVEN_KO)
    return f"{rng.choice(FIRST_EN)} {rng.choice(LAST_EN)}"


def hub_path(category: str) -> str:
    return f"/{category}/hub"


def article_path(site: dict, category: str) -> str:
    meta = CATEGORY_META[category]
    return f"/{category}/articles/{meta['slug']}"


def article_url(site: dict, category: str) -> str:
    return site["base_url"] + article_path(site, category)


def hub_url(site: dict, category: str) -> str:
    return site["base_url"] + hub_path(category)


# ---------------------------------------------------------------------------
# Article and hub world
# ---------------------------------------------------------------------------


def build_article(site: dict, category: str, seed: str) -> dict:
    meta = CATEGORY_META[category]
    lang = site["lang"]
    ko = lang == "ko"
    rng = core.StableRNG(f"{seed}:article")
    title = meta["article_title_ko" if ko else "article_title_en"]
    dek = meta["dek_ko" if ko else "dek_en"]
    author = person_name(rng, lang)
    published_day = date(2026, 2, 3) + timedelta(days=rng.randint(0, 150))
    published_at = published_day.isoformat()
    topics = meta["topics_ko" if ko else "topics_en"]
    must_include = list(meta["must_include_ko" if ko else "must_include_en"])
    headings = [f"{i + 1}. {topic}" for i, topic in enumerate(topics)]

    sections: list[dict] = []
    for idx, (topic, heading) in enumerate(zip(topics, headings)):
        srng = core.StableRNG(f"{seed}:section:{idx}")
        phrase = must_include[idx] if idx < len(must_include) else None
        ref = (
            f"ED-{site['key'][:3].upper()}-"
            f"{2100 + idx * 17 + srng.randint(0, 9)}"
        )
        review_date = fmt_date(
            date(2026, 3, 1)
            + timedelta(days=(idx * 11 + srng.randint(0, 9)) % 160),
            lang,
        )
        sample_n = srng.randint(3, 12)
        if ko:
            if phrase:
                p1 = (
                    f"{site['name']} 편집팀은 {heading} 단계에서 {phrase} 항목을 "
                    "가장 먼저 확인합니다. 담당자는 기준 문서와 최신 개정본을 "
                    "나란히 두고 서로 다른 부분이 없는지 확인한 뒤 검토 메모에 "
                    "날짜와 담당자 이름을 남깁니다."
                )
            else:
                p1 = (
                    f"{site['name']} 편집팀은 {heading} 단계에서 기준 문서와 최신 "
                    "개정본을 나란히 두고 서로 다른 부분이 없는지 확인합니다. "
                    "검토 메모에는 확인 날짜와 담당자 이름, 후속 조치 항목을 함께 "
                    "기록합니다."
                )
            p2 = (
                f"{topic} 관련 자료는 {review_date} 기준으로 {sample_n}건의 표본을 "
                f"점검했습니다. 현장 담당자는 참조 번호 {ref}를 사용해 근거 자료를 "
                "연결하고, 해석이 갈리는 부분은 다음 편집 회의에서 다시 확인합니다."
            )
            bullets = [
                f"{topic}에 필요한 원본 문서와 개정 이력을 확인합니다.",
                f"참조 번호 {ref}와 검토일 {review_date}를 기록합니다.",
                "확인이 끝나면 담당자 서명을 남기고 다음 검토 일정을 정합니다.",
            ]
            callout = (
                f"{phrase}: {site['name']} 편집 기준에 따라 검토 결과와 근거 "
                "자료를 함께 보관합니다."
                if phrase
                else f"{topic}: 검토 결과와 근거 자료를 함께 보관합니다."
            )
        else:
            if phrase:
                p1 = (
                    f"At the {heading} stage, the {site['name']} editorial desk "
                    f"begins with {phrase} and records the result in the review "
                    "log. The reviewer compares the reference document with the "
                    "latest revision and notes the date and reviewer name."
                )
            else:
                p1 = (
                    f"At the {heading} stage, the {site['name']} editorial desk "
                    "compares the reference document with the latest revision and "
                    "records the review date, reviewer name, and any follow-up "
                    "action in the review log."
                )
            p2 = (
                f"Materials related to {topic.lower()} were sampled on "
                f"{review_date} with {sample_n} items checked. Field staff link "
                f"the evidence using reference {ref}, and unresolved "
                "interpretations are reviewed again at the next editorial "
                "meeting."
            )
            bullets = [
                f"Confirm the source document and revision history for {topic.lower()}.",
                f"Record reference {ref} and the review date {review_date}.",
                "Add the reviewer signature and set the next review date.",
            ]
            callout = (
                f"{phrase}: keep the review result and supporting evidence "
                "together according to the editorial standard."
                if phrase
                else f"{topic}: keep the review result and supporting evidence "
                "together."
            )

        table = None
        if idx in (1, 4):
            if ko:
                table = {
                    "caption": f"{topic} 점검표 {idx + 1}",
                    "headers": ["확인 항목", "담당", "검토일", "상태"],
                    "rows": [
                        [f"{topic} 기준 대조", person_name(srng, lang), review_date, "확인 완료"],
                        [f"{topic} 예외 기록", person_name(srng, lang), review_date, "보완 중"],
                        [f"{topic} 후속 조치", person_name(srng, lang), review_date, "재검토"],
                    ],
                }
            else:
                table = {
                    "caption": f"{topic} check table {idx + 1}",
                    "headers": ["Check item", "Owner", "Review date", "Status"],
                    "rows": [
                        [f"{topic} standard comparison", person_name(srng, lang), review_date, "Verified"],
                        [f"{topic} exception note", person_name(srng, lang), review_date, "In review"],
                        [f"{topic} follow-up action", person_name(srng, lang), review_date, "Follow-up"],
                    ],
                }

        sections.append(
            {
                "heading": heading,
                "paragraphs": [p1, p2],
                "bullets": bullets,
                "callout": callout,
                "table": table,
            }
        )

    return {
        "title": title,
        "dek": dek,
        "author": author,
        "published_at": published_at,
        "section_headings": headings,
        "must_include": must_include,
        "must_exclude": list(MUST_EXCLUDE[lang]),
        "sections": sections,
        "category_name": meta["name_ko"] if ko else meta["name_en"],
    }


def build_hub(site: dict, category: str, seed: str) -> dict:
    meta = CATEGORY_META[category]
    lang = site["lang"]
    ko = lang == "ko"
    rng = core.StableRNG(f"{seed}:hub")
    cat_name = meta["name_ko"] if ko else meta["name_en"]
    hub_title = (
        f"{site['name']} {cat_name} 아티클 허브"
        if ko
        else f"{site['name']} {cat_name} Article Hub"
    )
    article_title = meta["article_title_ko" if ko else "article_title_en"]
    article_dek = meta["dek_ko" if ko else "dek_en"]
    topics = meta["topics_ko" if ko else "topics_en"]
    must_include = list(meta["must_include_ko" if ko else "must_include_en"])
    base = site["base_url"]

    items = [
        {
            "title": article_title,
            "url": article_url(site, category),
            "summary": article_dek,
        }
    ]
    for j in range(1, 8):
        topic = topics[(j - 1) % len(topics)]
        if ko:
            item_title = f"{topic} 실무 체크포인트 {j}"
            item_summary = (
                f"{site['name']} 편집팀이 {topic} 주제를 정리한 실무 요약입니다. "
                "현장 담당자가 확인할 기준과 기록 항목을 간결하게 다룹니다."
            )
        else:
            item_title = f"{topic}: field checkpoint {j}"
            item_summary = (
                f"An editorial summary from {site['name']} covering "
                f"{topic.lower()}. It outlines the checks and records field "
                "staff should keep."
            )
        items.append(
            {
                "title": item_title,
                "url": f"{base}/{category}/articles/{category}-note-{j + 1}",
                "summary": item_summary,
            }
        )

    if ko:
        intro = (
            "이 컬렉션의 핵심 주제: "
            + " · ".join(must_include)
        )
    else:
        intro = "Key topics in this collection: " + " · ".join(must_include)

    return {
        "title": hub_title,
        "intro": intro,
        "items": items,
        "must_include": must_include,
        "must_exclude": list(MUST_EXCLUDE[lang]),
    }


# ---------------------------------------------------------------------------
# Long-form filler blocks
# ---------------------------------------------------------------------------


def filler_block(
    index: int,
    site: dict,
    category: str,
    seed: str,
) -> str:
    meta = CATEGORY_META[category]
    lang = site["lang"]
    ko = lang == "ko"
    rng = core.StableRNG(f"{seed}:fill:{index}")
    cat_name = meta["name_ko"] if ko else meta["name_en"]
    topics = meta["filler_topics_ko" if ko else "filler_topics_en"]
    topic = topics[index % len(topics)]
    chapters = RESEARCH_CHAPTERS_KO if ko else RESEARCH_CHAPTERS_EN
    chapter = chapters[index % len(chapters)]
    reviewer = person_name(rng, lang)
    review_date = fmt_date(
        date(2026, 1, 12)
        + timedelta(days=(index * 5 + rng.randint(0, 4)) % 210),
        lang,
    )
    ref = f"RES-{site['key'][:3].upper()}-{3000 + index * 13 + rng.randint(0, 9)}"
    sample_n = rng.randint(4, 24)
    heading = f"{cat_name} {chapter} {index + 1}: {topic}"

    if ko:
        paragraphs = [
            f"{site['name']} 편집부는 {cat_name} {chapter} {index + 1}장에서 {topic} 주제의 기사와 참고 자료를 검토합니다. 이 노트는 2026년 편집 주기에 작성된 내부 리서치 기록이며, 게시 전 원문 확인과 개정 이력 대조에 사용합니다.",
            f"검토 담당자 {reviewer}는 {review_date}에 참조 번호 {ref}로 표본 {sample_n}건을 확인했습니다. 각 자료는 발행일, 작성자, 근거 문서, 인용 범위를 함께 기록하고, 출처가 불분명한 항목은 게시 목록에서 제외합니다.",
            f"{topic} 관련 문단은 사실 진술과 의견을 구분해 작성합니다. 수치나 기간을 인용할 때는 원문의 기준일을 밝히고, 계산 표와 본문의 숫자가 서로 같은지 다시 확인합니다.",
            f"용어 표기는 {cat_name} 카테고리의 승인 용어집을 따릅니다. 첫 등장에서 약어의 전체 이름을 적고, 이후에는 같은 표기를 유지하며, 번역 용어가 갈리면 편집 회의에서 결정한 표기를 기록합니다.",
            f"표와 도표는 캡션, 열 제목, 단위를 모두 포함해야 합니다. 표의 합계가 본문 설명과 일치하는지 확인하고, 참고용 예시와 실제 기준을 혼동하지 않도록 표 아래에 간단한 설명을 덧붙입니다.",
            f"이미지와 도해는 권리 정보와 사용 범위를 확인한 뒤에만 게시합니다. 설명 문구는 이미지 내용을 반복하기보다 독자가 확인해야 할 순서와 기준을 설명하는 데 집중합니다.",
            f"외부 링크는 공식 기관이나 승인된 참고 자료로 제한하고, 링크 제목과 실제 대상 문서가 일치하는지 확인합니다. 링크가 변경되면 문서 개정 이력에 날짜와 변경 사유를 남깁니다.",
            f"검토 회의에서는 {topic} 항목의 미해결 질문과 다음 개정 계획을 확인합니다. 결정 사항은 회의록에 남기고, 담당자가 합의한 일정 안에 문서에 반영합니다.",
            f"법률, 세무, 안전과 관련된 문장은 일반 안내로 작성하되 전문가 확인이 필요한 경우를 명시합니다. 독자가 실제 업무에 적용하기 전에 최신 규정과 현장 절차를 확인하도록 안내합니다.",
            f"게시 전 최종 점검에서는 제목, 부제, 작성자 정보, 발행일, 섹션 제목, 표와 목록의 철자를 확인합니다. 모바일 화면에서 표가 잘리지 않는지도 검토 대상에 포함합니다.",
            f"개정이 필요한 경우 새 버전을 만들고 이전 버전은 보관용으로 유지합니다. 수정 사유, 변경 범위, 승인자, 적용 날짜를 메타데이터에 기록해 이후 감사에서 추적할 수 있게 합니다.",
            f"이번 리서치 노트 {index + 1}의 검토 결과는 {review_date} 기준으로 보관되었습니다. 후속 확인이 필요한 항목은 별도 목록에 남기고, 다음 편집 회의에서 담당자와 완료 예정일을 다시 지정합니다.",
        ]
        steps = [
            f"{topic} 관련 원문과 최신 개정본을 대조합니다.",
            f"참조 번호 {ref}와 검토일 {review_date}를 기록합니다.",
            "표와 본문의 수치, 단위, 기준일이 일치하는지 확인합니다.",
            f"검토자 {reviewer}의 확인 서명을 남깁니다.",
            "미해결 질문은 다음 편집 회의 안건으로 등록합니다.",
            "이전 버전은 삭제하지 않고 보관용으로 표시합니다.",
        ]
        faq = [
            (
                f"{cat_name} 편집팀은 {topic} 항목을 언제 다시 확인하나요?",
                "게시 전 한 번, 그리고 관련 규정이나 참고 문서가 바뀔 때마다 다시 확인합니다.",
            ),
            (
                "출처가 불분명한 자료는 어떻게 처리하나요?",
                "게시 목록에서 제외하고 확인 요청을 남긴 뒤, 근거가 확보되면 개정 이력과 함께 추가합니다.",
            ),
            (
                "표의 수치가 본문과 다르면 어떻게 하나요?",
                "원문을 기준으로 차이를 확인하고, 수정 사유와 승인자를 기록한 뒤 새 버전으로 게시합니다.",
            ),
        ]
        table_headers = ["참조", "검토 항목", "상태", "담당", "검토일"]
        statuses = ["검토 완료", "보완 필요", "보관", "초안", "재검토"]
    else:
        paragraphs = [
            f"The {site['name']} editorial desk reviews articles and reference material for {topic.lower()} in {cat_name.lower()} {chapter.lower()} {index + 1}. This note is an internal research record for the 2026 editorial cycle and is used to confirm source text and revision history before publication.",
            f"Reviewer {reviewer} checked a sample of {sample_n} items on {review_date} under reference {ref}. Each item records its publication date, author, supporting document, and citation scope; items with unclear sources are removed from the publication list.",
            f"Paragraphs about {topic.lower()} separate factual statements from interpretation. When a number or period is cited, the reference date in the source is stated, and tables are rechecked against the figures described in the body text.",
            f"Terminology follows the approved glossary for the {cat_name.lower()} category. An abbreviation is written out at first use, the same spelling is kept afterwards, and any translation choice decided at the editorial meeting is recorded.",
            f"Tables and figures must include a caption, column headings, and units. Totals are checked against the narrative, and a short note below the table distinguishes illustrative examples from current requirements.",
            f"Images and diagrams are published only after rights information and usage scope are confirmed. Captions focus on the sequence and checks a reader should perform rather than repeating the image content.",
            f"External links are limited to official bodies or approved references, and the link title is checked against the target document. When a link changes, the date and reason are added to the revision history.",
            f"The review meeting confirms open questions for {topic.lower()} and the next revision plan. Decisions are recorded in the minutes, and the assigned owner applies them to the document within the agreed schedule.",
            f"Legal, tax, and safety sentences are written as general guidance and flag when expert confirmation is required. Readers are reminded to verify current regulations and local procedures before applying the guidance.",
            f"The final pre-publication check covers the title, subtitle, author details, publication date, section headings, and spelling in tables and lists. Table rendering on narrow screens is also included in the check.",
            f"When a revision is needed, a new version is created and the previous version is retained as an archive copy. The reason, scope of change, approver, and effective date are stored in metadata for later audit.",
            f"Research note {index + 1} was archived as reviewed on {review_date}. Items needing follow-up are kept on a separate list, and the next editorial meeting assigns an owner and completion date.",
        ]
        steps = [
            f"Compare the source text and latest revision for {topic.lower()}.",
            f"Record reference {ref} and the review date {review_date}.",
            "Confirm that table figures, units, and reference dates match the body text.",
            f"Add reviewer {reviewer}'s confirmation signature.",
            "Register open questions as agenda items for the next editorial meeting.",
            "Keep earlier versions marked as archived rather than deleting them.",
        ]
        faq = [
            (
                f"When should the {cat_name.lower()} desk review {topic.lower()} again?",
                "Review it before publication and again whenever the relevant rule or reference document changes.",
            ),
            (
                "What happens to material with an unclear source?",
                "Remove it from the publication list, record a verification request, and add it back with a revision note once evidence is available.",
            ),
            (
                "What should staff do when a table disagrees with the body text?",
                "Check the difference against the source, record the reason and approver, and publish a new version.",
            ),
        ]
        table_headers = ["Reference", "Check item", "Status", "Owner", "Review date"]
        statuses = ["Verified", "Needs revision", "Archived", "Draft", "Follow-up"]

    parts = [
        f'<section class="research-chapter" data-chapter="{index}">',
        f"<h3>{core.esc(heading)}</h3>",
    ]
    for paragraph in paragraphs:
        parts.append(f"<p>{core.esc(paragraph)}</p>")
    parts.append("<ol>")
    for step in steps:
        parts.append(f"<li>{core.esc(step)}</li>")
    parts.append("</ol>")
    parts.append("<table>")
    parts.append(
        f"<caption>{core.esc(localized(lang, f'편집 참고표 {index + 1}', f'Editorial reference table {index + 1}'))}</caption>"
    )
    parts.append("<thead><tr>")
    for label in table_headers:
        parts.append(f"<th>{core.esc(label)}</th>")
    parts.append("</tr></thead><tbody>")
    for row in range(5):
        row_ref = f"RES-{site['key'][:3].upper()}-{4000 + index * 17 + row}"
        parts.append(
            "<tr>"
            f"<td>{core.esc(row_ref)}</td>"
            f"<td>{core.esc(topic)}</td>"
            f"<td>{core.esc(statuses[row])}</td>"
            f"<td>{core.esc(person_name(rng, lang))}</td>"
            f"<td>{core.esc(review_date)}</td>"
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
        (localized(lang, "홈", "Home"), f"{base}/"),
    ]
    for category in sites.CONTENT_CATEGORIES:
        cat_meta = CATEGORY_META[category]
        links.append(
            (
                cat_meta["name_ko"] if ko else cat_meta["name_en"],
                f"{base}{hub_path(category)}",
            )
        )
    links.append((localized(lang, "편집 정책", "Editorial policy"), f"{base}/about"))
    nav_links = "".join(
        f'<a href="{core.esc(href)}">{core.esc(label)}</a>' for label, href in links
    )
    menu_label = localized(lang, "사이트 메뉴", "Site menu")
    return (
        '<header class="site-header">'
        f'<div class="brand"><a href="{core.esc(base)}/">{core.esc(site["name"])}</a></div>'
        f'<nav id="main-menu" aria-label="{core.esc(menu_label)}">{nav_links}</nav>'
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
        f'<a href="{core.esc(base)}/privacy">{core.esc(localized(lang, "개인정보처리방침", "Privacy"))}</a>'
        "</nav>"
        "</footer>"
    )


def render_chrome(
    site: dict,
    category: str,
    page_kind: str,
    title: str,
    seed: str,
    author: str | None = None,
) -> tuple[str, list[dict], list[str]]:
    meta = CATEGORY_META[category]
    lang = site["lang"]
    ko = lang == "ko"
    rng = core.StableRNG(f"{seed}:chrome")
    cat_name = meta["name_ko"] if ko else meta["name_en"]
    kind_label = KIND_LABELS[page_kind][0 if ko else 1]
    base = site["base_url"]
    excluded = MUST_EXCLUDE[lang]
    topics = meta["topics_ko" if ko else "topics_en"]
    parts: list[str] = []
    entries: list[dict] = []

    def add(kind: str, sample: str) -> None:
        entries.append({"kind": kind, "sample": sample})

    # Breadcrumb and page meta.
    parts.append('<section class="page-heading">')
    parts.append(
        f'<nav class="breadcrumb" aria-label="{core.esc(localized(lang, "현재 위치", "Breadcrumb"))}">'
        f'<a href="{core.esc(base)}/">{core.esc(localized(lang, "홈", "Home"))}</a> / '
        f'<a href="{core.esc(base)}{core.esc(hub_path(category))}">{core.esc(cat_name)}</a> / '
        f'<span>{core.esc(kind_label)}</span></nav>'
    )
    parts.append(
        f'<p class="page-meta">{core.esc(site["name"])} · {core.esc(cat_name)} · '
        f"{core.esc(kind_label)}</p>"
    )
    parts.append("</section>")

    add("menu", localized(lang, "사이트 메뉴", "Site menu"))
    add("breadcrumb", localized(lang, "현재 위치", "Breadcrumb"))

    # Related articles sidebar.
    parts.append('<section class="related-articles">')
    parts.append(f"<h2>{core.esc(excluded[4])}</h2>")
    parts.append("<ul>")
    for j in range(3):
        topic = topics[(j + 1) % len(topics)]
        link = f"{base}/{category}/articles/{category}-related-{j + 1}"
        label = (
            f"{topic} 핵심 정리 {j + 1}"
            if ko
            else f"{topic} quick summary {j + 1}"
        )
        parts.append(
            f'<li><a href="{core.esc(link)}">{core.esc(label)}</a></li>'
        )
    parts.append("</ul></section>")
    add("related_articles", excluded[4])

    # Popular posts.
    parts.append('<section class="popular-posts">')
    parts.append(f"<h2>{core.esc(excluded[5])}</h2>")
    parts.append("<ol>")
    for j in range(3):
        topic = topics[(j * 2) % len(topics)]
        label = (
            f"{topic} 다시 보기 {j + 1}"
            if ko
            else f"{topic} revisited {j + 1}"
        )
        link = f"{base}/{category}/articles/{category}-popular-{j + 1}"
        parts.append(
            f'<li><a href="{core.esc(link)}">{core.esc(label)}</a></li>'
        )
    parts.append("</ol></section>")
    add("popular_posts", excluded[5])

    # Newsletter.
    parts.append('<section class="newsletter">')
    parts.append(f"<h2>{core.esc(excluded[0])}</h2>")
    parts.append(
        f"<p>{core.esc(localized(lang, '매주 목요일 새 글과 편집 노트를 이메일로 보내드립니다.', 'A weekly email with new articles and editorial notes every Thursday.'))}</p>"
    )
    parts.append(
        f'<form id="newsletter-form" action="{core.esc(base)}/newsletter" method="post">'
        f'<label for="newsletter-email">{core.esc(localized(lang, "이메일", "Email"))}</label>'
        '<input id="newsletter-email" name="email" type="email" value="">'
        f'<button type="submit">{core.esc(localized(lang, "구독하기", "Subscribe"))}</button>'
        "</form>"
    )
    parts.append("</section>")
    add("newsletter", excluded[0])

    # Sponsored placement.
    parts.append('<aside class="advert">')
    parts.append(f"<h2>{core.esc(excluded[2])}</h2>")
    parts.append(
        f"<p>{core.esc(localized(lang, '이 영역은 후원 콘텐츠를 위해 예약되어 있으며 편집부의 기사 검토와는 별도로 운영됩니다.', 'This space is reserved for sponsored content and is managed separately from editorial review.'))}</p>"
    )
    parts.append(
        f'<a href="{core.esc(base)}/advertise">{core.esc(localized(lang, "광고 안내", "Advertise with us"))}</a>'
    )
    parts.append("</aside>")
    add("advert", excluded[2])

    # Author bio.
    bio_heading = localized(lang, "작성자 소개", "About the author")
    bio_name = author or localized(lang, "편집팀", "Editorial team")
    site_name = site["name"]
    if ko:
        bio_text = (
            f"{bio_name}은 {site_name}의 운영과 통관, 창고, 제품 안내 "
            "콘텐츠를 검토합니다."
        )
    else:
        bio_text = (
            f"{bio_name} reviews operations, customs, warehouse, and product "
            f"guidance content for {site_name}."
        )
    parts.append('<section class="author-bio">')
    parts.append(f"<h2>{core.esc(bio_heading)}</h2>")
    parts.append(f"<p>{core.esc(bio_text)}</p>")
    parts.append("</section>")
    add("author_bio", bio_heading)

    # Reader comments.
    parts.append('<section class="comments">')
    parts.append(f"<h2>{core.esc(excluded[1])}</h2>")
    for j in range(2):
        commenter = person_name(rng, lang)
        comment = (
            "현장에서 바로 참고할 수 있게 정리되어 있어 좋습니다."
            if ko
            else "Useful summary that is easy to reference on site."
        )
        parts.append(
            '<article class="comment">'
            f"<h3>{core.esc(commenter)}</h3>"
            f"<p>{core.esc(comment)}</p>"
            "</article>"
        )
    parts.append("</section>")
    add("comments", excluded[1])

    # Cookie banner.
    parts.append('<aside class="cookie-banner">')
    parts.append(f"<h2>{core.esc(excluded[3])}</h2>")
    parts.append(
        f"<p>{core.esc(localized(lang, '이 사이트는 필수 쿠키와 분석 쿠키를 사용합니다. 설정을 변경하거나 동의를 관리할 수 있습니다.', 'This site uses essential and analytics cookies. You can change your settings or manage consent.'))}</p>"
    )
    parts.append(
        f'<button type="button">{core.esc(localized(lang, "동의", "Accept"))}</button>'
        f'<button type="button">{core.esc(localized(lang, "거부", "Decline"))}</button>'
    )
    parts.append("</aside>")
    add("cookie_notice", excluded[3])

    add("footer", site["address"])

    return "".join(parts), entries, [entry["kind"] for entry in entries]


def render_article_truth(article: dict) -> str:
    parts = [
        '<article id="article-main" class="article-body">',
        '<header class="article-header">',
        f'<p class="article-kicker">{core.esc(article["category_name"])}</p>',
        f'<h1>{core.esc(article["title"])}</h1>',
        f'<p class="article-dek">{core.esc(article["dek"])}</p>',
        f'<p class="article-byline"><span class="author">{core.esc(article["author"])}</span>'
        f' · <time datetime="{core.esc(article["published_at"])}">{core.esc(article["published_at"])}</time></p>',
        "</header>",
    ]
    for section in article["sections"]:
        parts.append('<section class="article-section">')
        parts.append(f'<h2>{core.esc(section["heading"])}</h2>')
        for paragraph in section["paragraphs"]:
            parts.append(f"<p>{core.esc(paragraph)}</p>")
        parts.append("<ul>")
        for bullet in section["bullets"]:
            parts.append(f"<li>{core.esc(bullet)}</li>")
        parts.append("</ul>")
        table = section.get("table")
        if table:
            parts.append("<table>")
            parts.append(f"<caption>{core.esc(table['caption'])}</caption>")
            parts.append("<thead><tr>")
            for header in table["headers"]:
                parts.append(f"<th>{core.esc(header)}</th>")
            parts.append("</tr></thead><tbody>")
            for row in table["rows"]:
                parts.append("<tr>")
                for cell in row:
                    parts.append(f"<td>{core.esc(cell)}</td>")
                parts.append("</tr>")
            parts.append("</tbody></table>")
        parts.append(
            f'<aside class="callout"><p>{core.esc(section["callout"])}</p></aside>'
        )
        parts.append("</section>")
    parts.append("</article>")
    return "".join(parts)


def render_hub_truth(hub: dict) -> str:
    parts = [
        '<section id="article-list" class="article-hub-list">',
        f"<h2>{core.esc(hub['title'])}</h2>",
        f'<p class="hub-topics">{core.esc(hub["intro"])}</p>',
        '<div class="hub-grid">',
    ]
    for item in hub["items"]:
        parts.append('<article class="hub-card">')
        parts.append(
            f'<h3><a href="{core.esc(item["url"])}">{core.esc(item["title"])}</a></h3>'
        )
        parts.append(f'<p class="summary">{core.esc(item["summary"])}</p>')
        parts.append(
            f'<p class="url"><a href="{core.esc(item["url"])}">{core.esc(item["url"])}</a></p>'
        )
        parts.append("</article>")
    parts.append("</div></section>")
    return "".join(parts)


# ---------------------------------------------------------------------------
# Page building
# ---------------------------------------------------------------------------


def build_page(
    site_key: str,
    category: str,
    page_kind: str,
) -> core.Page:
    site = sites.CONTENT_SITES[site_key]
    operator_key = site["operator"]
    lang = site["lang"]
    ko = lang == "ko"
    meta_cat = CATEGORY_META[category]
    cat_name = meta_cat["name_ko"] if ko else meta_cat["name_en"]
    kind_label = KIND_LABELS[page_kind][0 if ko else 1]
    seed = f"content:{operator_key}:{site_key}:{category}:{page_kind}"

    page_id = f"content.{operator_key}.{category}.{page_kind}"
    base = site["base_url"]
    hub_url_abs = hub_url(site, category)
    article_url_abs = article_url(site, category)

    if page_kind == "hub":
        title = (
            f"{site['name']} {cat_name} 아티클 허브"
            if ko
            else f"{site['name']} {cat_name} Article Hub"
        )
        url = hub_url_abs
        parent_url = base + "/"
        truth_id = "article-list"
        tail_window_tokens = 12000
        hub = build_hub(site, category, seed)
        title = hub["title"]
        truth_block = render_hub_truth(hub)
        domain_payload = {
            "items": hub["items"],
            "must_include": hub["must_include"],
            "must_exclude": hub["must_exclude"],
        }
        author = None
    else:
        article = build_article(site, category, seed)
        title = article["title"]
        url = article_url_abs
        parent_url = hub_url_abs
        truth_id = "article-main"
        tail_window_tokens = 65000
        truth_block = render_article_truth(article)
        domain_payload = {
            "title": article["title"],
            "dek": article["dek"],
            "author": article["author"],
            "published_at": article["published_at"],
            "section_headings": article["section_headings"],
            "must_include": article["must_include"],
            "must_exclude": article["must_exclude"],
        }
        author = article["author"]

    chrome_html, distractor_entries, meta_distractors = render_chrome(
        site,
        category,
        page_kind,
        title,
        seed,
        author=author,
    )
    header_html = render_header(site)
    footer_html = render_footer(site)
    archive_title = localized(
        lang,
        f"{cat_name} 편집 리서치 아카이브",
        f"{cat_name} editorial research archive",
    )

    initial_html = (
        "<!DOCTYPE html>"
        f'<html lang="{core.esc(lang)}">'
        "<head>"
        '<meta charset="utf-8">'
        f"<title>{core.esc(title)}</title>"
        "<style>"
        "body{font-family:system-ui,sans-serif;margin:0;background:#f7f7f4;color:#1f2630}"
        "header,footer{background:#fff;border-bottom:1px solid #dcdcd4;padding:12px 20px}"
        "footer{border-top:1px solid #dcdcd4;border-bottom:0}"
        "main{max-width:1120px;margin:0 auto;padding:20px}"
        "section,aside,article{margin:14px 0;padding:12px;background:#fff;border:1px solid #e3e3da;border-radius:6px}"
        "table{border-collapse:collapse;width:100%}th,td{border:1px solid #dcdcd4;padding:6px;text-align:left}"
        ".hub-grid{display:grid;grid-template-columns:repeat(2,1fr);gap:10px}"
        ".callout{background:#f2f6f8;border-left:4px solid #557a95}"
        "nav a{margin-right:10px}"
        "</style>"
        "</head>"
        f'<body class="theme-sections page-{core.esc(page_kind)}">'
        f"{header_html}"
        '<main id="page-main">'
        f"{chrome_html}"
        '<section id="research-archive" class="handbook">'
        f"<h2>{core.esc(archive_title)}</h2>"
        f"{FILL_MARKER}"
        "</section>"
        f"{truth_block}"
        "</main>"
        f"{footer_html}"
        "</body></html>"
    )

    html = core.grow_html(
        initial_html,
        lambda index: filler_block(index, site, category, seed),
    )

    meta = {
        "operator": operator_key,
        "site": site_key,
        "category": category,
        "page_kind": page_kind,
        "page_type": "article",
        "lang": lang,
        "theme": "sections",
        "title": title,
        "parent_url": parent_url,
        "pipeline_mode": "content",
        "pipeline_supported": False,
        "distractors": meta_distractors,
        "truth_id": truth_id,
        "tail_window_tokens": tail_window_tokens,
    }
    truth = {
        "page_id": page_id,
        "domain": "content",
        "url": url,
        "lang": lang,
        "layout": page_kind,
        "page_type": "article",
        "title": title,
        "pipeline_mode": "content",
        "pipeline_supported": False,
        "truth_id": truth_id,
        "tail_window_tokens": tail_window_tokens,
        "truth_position": "tail",
        "distractors": distractor_entries,
    }
    truth.update(domain_payload)
    return core.Page(
        page_id=page_id,
        domain="content",
        url=url,
        html=html,
        truth=truth,
        meta=meta,
    )


def build_pages(profile: str) -> list[core.Page]:
    if profile not in ("full", "smoke"):
        raise ValueError(f"unknown profile: {profile!r} (expected 'full' or 'smoke')")
    if profile == "smoke":
        combos = [("haneul-academy", "customs-guide")]
    else:
        combos = [
            (site_key, category)
            for site_key in ("haneul-academy", "northstar-journal")
            for category in sites.CONTENT_CATEGORIES
        ]
    pages: list[core.Page] = []
    for site_key, category in combos:
        for page_kind in ("hub", "article"):
            pages.append(build_page(site_key, category, page_kind))
    pages.sort(key=lambda page: page.page_id)
    return pages


__all__ = ["build_pages"]
