"""Trade-document domain generator for the longform synthetic HTML suite.

Implements SPEC.md task 03: three fictional operators/lanes, each with six
English-language HTML trade documents (CI, PL, BL, PO, CO, LC).  Every page is
deterministic, internally consistent, and grown with ``core.grow_html`` so the
primary document body (``<main id="document-body">``) stays at the tail of the
page with only a short footer after it.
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
# Document metadata and labels
# ---------------------------------------------------------------------------

DOC_META = {
    "CI": {
        "name": "Commercial Invoice",
        "theme": "letterhead_table",
        "items_heading": "Invoice line items",
        "items_caption": "Commercial invoice schedule",
    },
    "PL": {
        "name": "Packing List",
        "theme": "form_grid",
        "items_heading": "Packing list line items",
        "items_caption": "Packing and measurement schedule",
    },
    "BL": {
        "name": "Bill of Lading",
        "theme": "clause_blocks",
        "items_heading": "Cargo details",
        "items_caption": "Cargo and package schedule",
    },
    "PO": {
        "name": "Purchase Order",
        "theme": "po_schedule",
        "items_heading": "Purchase order schedule",
        "items_caption": "Order line schedule",
    },
    "CO": {
        "name": "Certificate of Origin",
        "theme": "certificate_boxes",
        "items_heading": "Goods description",
        "items_caption": "Origin certificate goods schedule",
    },
    "LC": {
        "name": "Letter of Credit",
        "theme": "swift_fields",
        "items_heading": "Field 45A: Description of goods",
        "items_caption": "Documentary credit goods schedule",
    },
}

PAYMENT_TERMS = {
    "CI": "Net 30 days from B/L date",
    "PL": "Not applicable - packing document",
    "BL": "Freight prepaid, release against original B/L",
    "PO": "50% deposit, 50% before shipment",
    "CO": "Not applicable - origin certificate",
    "LC": "Irrevocable documentary credit at sight",
}

FIELD_LABELS = {
    "doc_id": "Document number",
    "issue_date": "Issue date",
    "lane": "Lane",
    "lane_name": "Lane name",
    "port_of_loading": "Port of loading",
    "port_of_discharge": "Port of discharge",
    "incoterms": "Incoterms",
    "vessel": "Vessel",
    "voyage": "Voyage",
    "container_no": "Container no.",
    "seal_no": "Seal no.",
    "currency": "Currency",
    "payment_terms": "Payment terms",
    "country_of_origin": "Country of origin",
    "country_of_destination": "Country of destination",
    "packing_basis": "Packing basis",
    "freight_term": "Freight term",
    "original_bl_count": "Original B/L count",
    "buyer_reference": "Buyer reference",
    "delivery_window": "Delivery window",
    "certificate_no": "Certificate number",
    "certifying_authority": "Certifying authority",
    "swift_message_type": "SWIFT message type",
    "expiry_date": "Expiry date",
    "latest_shipment_date": "Latest shipment date",
    "available_with": "Available with",
}

LC_FIELD_LABELS = {
    "doc_id": "Field 20: Documentary credit number",
    "issue_date": "Field 31C: Date of issue",
    "expiry_date": "Field 31D: Date of expiry",
    "latest_shipment_date": "Field 44C: Latest shipment date",
    "port_of_loading": "Field 44E: Port of loading",
    "port_of_discharge": "Field 44F: Port of discharge",
    "incoterms": "Field 45A: Trade terms",
    "available_with": "Field 41D: Available with",
    "currency": "Field 32B: Currency",
    "payment_terms": "Field 42C: Payment terms",
    "lane": "Field 72Z: Lane reference",
    "lane_name": "Field 72Z: Lane name",
    "swift_message_type": "Message type",
}

PARTY_FIELD_LABELS = {
    "name": "Name",
    "address": "Address",
    "contact": "Contact",
    "swift": "SWIFT",
}

PARTY_LABELS_DEFAULT = {
    "shipper": "Shipper / Exporter",
    "consignee": "Consignee / Importer",
    "notify_party": "Notify party",
    "carrier": "Carrier",
    "bank": "Remitting bank",
}

PARTY_LABELS_BY_CODE = {
    "BL": {
        "shipper": "Shipper",
        "consignee": "Consignee",
        "notify_party": "Notify party",
        "carrier": "Carrier",
        "bank": "Freight remittance bank",
    },
    "CO": {
        "shipper": "Exporter",
        "consignee": "Importer",
        "notify_party": "Notify party",
        "carrier": "Carrier",
        "bank": "Bank reference",
    },
    "LC": {
        "shipper": "Field 59: Beneficiary",
        "consignee": "Field 50: Applicant",
        "notify_party": "Notify party",
        "carrier": "Carrier",
        "bank": "Issuing / advising bank",
    },
}

ITEM_COLUMNS = (
    ("line_no", "#"),
    ("item_code", "Item code"),
    ("description", "Description"),
    ("quantity", "Qty"),
    ("unit", "Unit"),
    ("unit_price", "Unit price"),
    ("line_total", "Line total"),
    ("hs_code", "HS code"),
    ("net_weight_kg", "Net weight"),
    ("gross_weight_kg", "Gross weight"),
    ("packages", "Packages"),
    ("package_type", "Package type"),
    ("measurement_cbm", "Measurement"),
)

TOTAL_LABELS = {
    "subtotal": "Subtotal",
    "freight": "Freight",
    "insurance": "Insurance",
    "tax": "Tax",
    "grand_total": "Grand total",
    "total_quantity": "Total quantity",
    "total_packages": "Total packages",
    "total_net_weight_kg": "Total net weight",
    "total_gross_weight_kg": "Total gross weight",
    "total_measurement_cbm": "Total measurement",
}

VARIANTS = (
    "Standard",
    "Compact",
    "Large",
    "Matte Black",
    "Sand",
    "Navy",
    "Forest",
    "Ivory",
    "Size S",
    "Size M",
    "Size L",
    "Pack of 2",
    "Pack of 4",
    "Pro",
    "Classic",
    "Deluxe",
    "Edition 2026",
    "Export Grade",
)

QTY_CHOICES = (24, 36, 48, 60, 72, 96, 120, 144, 180, 216, 240)

FIRST_NAMES = (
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
)
LAST_NAMES = (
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
)

FILLER_TOPICS = (
    "Customs valuation and tariff classification",
    "Carrier liability and package limitation",
    "Port handover and terminal cut-off",
    "Cargo insurance survey procedure",
    "Document control and revision audit",
    "Sanctions and denied-party screening",
    "Freight rate reconciliation",
    "Palletisation and export packing",
    "Demurrage and detention review",
    "Certificate verification log",
    "Bank presentation and discrepancy handling",
    "Warehouse receiving and damage claims",
)


def _product(
    name: str,
    hs: str,
    unit: str,
    price_lo: int,
    price_hi: int,
    net_tenths: int,
    per_pkg: int,
    pkg_type: str,
    overhead_tenths: int,
    cbm_hundredths: int,
) -> dict:
    return {
        "name": name,
        "hs": hs,
        "unit": unit,
        "price_lo": price_lo,
        "price_hi": price_hi,
        "net_tenths": net_tenths,
        "per_pkg": per_pkg,
        "pkg_type": pkg_type,
        "overhead_tenths": overhead_tenths,
        "cbm_hundredths": cbm_hundredths,
    }


# ---------------------------------------------------------------------------
# Operator/lane profiles and fictional product catalogs
# ---------------------------------------------------------------------------

OPERATOR_PROFILE = {
    "haneul": {
        "origin_country": "KR",
        "dest_country": "JP",
        "prefix": "HN",
        "item_offset": 0,
        "vessel": "HANBIT STAR",
        "voyage": "V.118S",
        "container_no": "HNBU4829103",
        "seal_no": "SL884201",
        "certifying_authority": "Haneul Port Chamber of Commerce",
        "intermediary_bank": "Harborline Correspondent Bank",
        "other_shipment_ref": "OS-KR-2026-011",
        "consignee": {
            "name": "Sora Bay Imports K.K.",
            "address": "2-14 Minato Wharf, Yokohama, Kanagawa 231-0001, JP",
            "contact": "+81-45-555-0141 / imports@sorabay.test",
        },
        "carrier": {
            "name": "Hanbit Ocean Line",
            "address": "9 Busan Port Way, Busan, KR",
            "contact": "+82-51-555-0120 / ops@hanbit-ocean.test",
        },
        "products": [
            _product("Vacuum insulated bottle", "9617.00", "pcs", 900, 2200, 32, 24, "Cartons", 15, 8),
            _product("Ceramic mug set", "6912.00", "pcs", 650, 1800, 28, 24, "Cartons", 18, 9),
            _product("Stainless steel frying pan", "7323.93", "pcs", 1200, 3200, 85, 12, "Cartons", 22, 12),
            _product("Silicone kitchen utensil set", "3924.10", "sets", 550, 1400, 24, 30, "Cartons", 14, 7),
            _product("LED desk lamp", "9405.21", "pcs", 1100, 2900, 60, 12, "Cartons", 20, 13),
            _product("Cotton bath towel", "6302.60", "pcs", 420, 980, 18, 40, "Cartons", 12, 10),
            _product("Microfiber throw blanket", "6301.40", "pcs", 780, 1900, 45, 20, "Cartons", 16, 14),
            _product("Airtight storage container", "3924.90", "sets", 620, 1500, 30, 24, "Cartons", 15, 9),
            _product("Aroma diffuser", "8509.80", "pcs", 950, 2400, 26, 24, "Cartons", 16, 8),
            _product("Canvas tote bag", "4202.92", "pcs", 350, 900, 12, 50, "Cartons", 10, 11),
            _product("Desk organizer tray", "3926.10", "pcs", 480, 1200, 20, 30, "Cartons", 12, 8),
            _product("Rechargeable LED lantern", "8513.10", "pcs", 800, 2100, 34, 24, "Cartons", 15, 9),
            _product("Folding laundry basket", "3924.90", "pcs", 520, 1300, 28, 20, "Cartons", 16, 15),
            _product("Ceramic planter pot", "6913.90", "pcs", 600, 1600, 40, 18, "Cartons", 20, 14),
            _product("Linen cushion cover", "6304.92", "pcs", 380, 950, 10, 60, "Cartons", 10, 8),
            _product("Bamboo cutting board", "4419.11", "pcs", 550, 1450, 22, 30, "Cartons", 14, 9),
            _product("Portable coffee grinder", "8210.00", "pcs", 1050, 2600, 38, 20, "Cartons", 18, 8),
            _product("Insulated lunch bag", "4202.92", "pcs", 480, 1250, 16, 40, "Cartons", 12, 10),
        ],
    },
    "northstar": {
        "origin_country": "US",
        "dest_country": "DE",
        "prefix": "NS",
        "item_offset": 300,
        "vessel": "BEACON MERIDIAN",
        "voyage": "V.204E",
        "container_no": "BCTU7712045",
        "seal_no": "SL339118",
        "certifying_authority": "Northstar Regional Chamber of Commerce",
        "intermediary_bank": "Atlantic Clearing Trust",
        "other_shipment_ref": "OS-US-2026-024",
        "consignee": {
            "name": "Elbe Trade GmbH",
            "address": "Hafenstrasse 18, 20457 Hamburg, DE",
            "contact": "+49-40-555-0152 / buying@elbetrade.test",
        },
        "carrier": {
            "name": "Beacon Atlantic Carriers",
            "address": "210 Harbor Gate, Port Ellery, OR 97000, US",
            "contact": "+1-555-0130 / dispatch@beacon-atlantic.test",
        },
        "products": [
            _product("Stainless steel water bottle", "9617.00", "pcs", 850, 2100, 30, 24, "Cartons", 15, 8),
            _product("Cast iron skillet", "7323.91", "pcs", 1400, 3600, 110, 10, "Cartons", 25, 12),
            _product("LED task lamp", "9405.21", "pcs", 1200, 3100, 58, 12, "Cartons", 20, 13),
            _product("Cotton terry towel", "6302.60", "pcs", 400, 950, 18, 40, "Cartons", 12, 10),
            _product("Fleece blanket", "6301.40", "pcs", 750, 1850, 44, 20, "Cartons", 16, 14),
            _product("Glass storage jar set", "7013.49", "sets", 700, 1700, 36, 20, "Cartons", 22, 11),
            _product("Essential oil diffuser", "8509.80", "pcs", 900, 2300, 25, 24, "Cartons", 16, 8),
            _product("Recycled canvas backpack", "4202.92", "pcs", 620, 1600, 28, 30, "Cartons", 14, 12),
            _product("Bamboo desk organizer", "4420.90", "pcs", 450, 1150, 19, 30, "Cartons", 12, 8),
            _product("Solar garden light", "9405.42", "pcs", 550, 1400, 22, 36, "Cartons", 13, 9),
            _product("Collapsible storage crate", "3924.90", "pcs", 480, 1200, 27, 24, "Cartons", 16, 14),
            _product("Ceramic dinner plate set", "6912.00", "sets", 800, 2000, 52, 12, "Cartons", 24, 13),
            _product("Linen napkin set", "6302.59", "sets", 350, 900, 11, 50, "Cartons", 10, 7),
            _product("Acacia serving board", "4419.19", "pcs", 520, 1350, 24, 30, "Cartons", 15, 9),
            _product("Manual coffee grinder", "8210.00", "pcs", 980, 2500, 36, 20, "Cartons", 18, 8),
            _product("Insulated grocery tote", "4202.92", "pcs", 460, 1200, 15, 40, "Cartons", 12, 10),
            _product("Motion sensor porch light", "8536.50", "pcs", 750, 1900, 30, 24, "Cartons", 15, 9),
            _product("Stainless mixing bowl set", "7323.94", "sets", 690, 1650, 42, 18, "Cartons", 20, 12),
        ],
    },
    "meridian": {
        "origin_country": "SG",
        "dest_country": "AE",
        "prefix": "MR",
        "item_offset": 600,
        "vessel": "STRAITS ANCHOR",
        "voyage": "V.309W",
        "container_no": "SASU9034417",
        "seal_no": "SL552047",
        "certifying_authority": "Meridian Straits Chamber of Commerce",
        "intermediary_bank": "Straits Settlement Bank",
        "other_shipment_ref": "OS-SG-2026-037",
        "consignee": {
            "name": "Gulf Pearl Trading LLC",
            "address": "Warehouse 7, Jebel Ali Free Zone, Dubai, AE",
            "contact": "+971-4-555-0163 / trade@gulfpearl.test",
        },
        "carrier": {
            "name": "Straits Anchor Shipping",
            "address": "4 Marina Quay, Singapore 018901, SG",
            "contact": "+65-6555-0131 / ops@straits-anchor.test",
        },
        "products": [
            _product("USB-C charging cable", "8544.42", "pcs", 180, 520, 4, 100, "Cartons", 8, 5),
            _product("Power bank 10000 mAh", "8507.60", "pcs", 780, 2100, 22, 40, "Cartons", 14, 8),
            _product("Wireless earbuds", "8518.30", "pcs", 1250, 3400, 9, 60, "Cartons", 12, 6),
            _product("Bluetooth speaker", "8518.22", "pcs", 1450, 3800, 48, 20, "Cartons", 18, 10),
            _product("USB-C multiport hub", "8471.80", "pcs", 950, 2500, 12, 50, "Cartons", 12, 6),
            _product("Mechanical keyboard", "8471.60", "pcs", 1800, 4500, 82, 12, "Cartons", 22, 12),
            _product("Vertical ergonomic mouse", "8471.60", "pcs", 720, 1900, 11, 50, "Cartons", 12, 6),
            _product("Smart fitness band", "8517.62", "pcs", 880, 2300, 6, 80, "Cartons", 10, 5),
            _product("Portable SSD 1TB", "8471.70", "pcs", 3200, 7800, 7, 60, "Cartons", 12, 5),
            _product("Webcam 1080p", "8525.89", "pcs", 1100, 2900, 14, 40, "Cartons", 12, 6),
            _product("Noise cancelling headphones", "8518.30", "pcs", 2400, 6200, 26, 30, "Cartons", 18, 9),
            _product("Phone tripod stand", "9620.00", "pcs", 420, 1200, 28, 30, "Cartons", 14, 9),
            _product("Waterproof dry bag", "4202.92", "pcs", 380, 1050, 18, 40, "Cartons", 12, 10),
            _product("Camping lantern", "8513.10", "pcs", 760, 1950, 32, 24, "Cartons", 15, 9),
            _product("Foldable solar panel", "8541.43", "pcs", 1600, 4200, 55, 12, "Cartons", 20, 11),
            _product("Insulated tumbler", "9617.00", "pcs", 650, 1700, 30, 24, "Cartons", 15, 8),
            _product("Silicone food container set", "3924.10", "sets", 520, 1350, 34, 20, "Cartons", 16, 10),
            _product("Reusable shipping mailer", "3923.21", "pcs", 120, 360, 5, 120, "Cartons", 10, 7),
        ],
    },
}


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------


def fmt_date(value: date, op: dict) -> str:
    style = op["date_style"]
    if style == "iso":
        return f"{value.year:04d}-{value.month:02d}-{value.day:02d}"
    if style == "us":
        return f"{value.month:02d}/{value.day:02d}/{value.year:04d}"
    return f"{value.day:02d}/{value.month:02d}/{value.year:04d}"


def fmt_money(cents: int, op: dict) -> str:
    whole, frac = divmod(int(cents), 100)
    amount = f"{whole:,}.{frac:02d}"
    if op["number_style"] == "uk":
        return f"USD {amount}"
    return f"${amount}"


def fmt_weight(tenths: int) -> str:
    whole, frac = divmod(int(tenths), 10)
    return f"{whole:,}.{frac} kg"


def fmt_cbm(hundredths: int) -> str:
    whole, frac = divmod(int(hundredths), 100)
    return f"{whole:,}.{frac:02d} CBM"


def money_value(cents: int) -> float:
    return round(int(cents) / 100, 2)


def weight_value(tenths: int) -> float:
    return round(int(tenths) / 10, 1)


def cbm_value(hundredths: int) -> float:
    return round(int(hundredths) / 100, 2)


def build_parties(op: dict, profile: dict) -> dict:
    shipper = {
        "name": op["company"],
        "address": op["address"],
        "contact": f"{op['phone']} / {op['email']}",
    }
    consignee = dict(profile["consignee"])
    notify = dict(profile["consignee"])
    carrier = dict(profile["carrier"])
    bank = {
        "name": op["bank_name"],
        "address": op["bank_address"],
        "swift": op["bank_swift"],
    }
    parties = {}
    for key, values in (
        ("shipper", shipper),
        ("consignee", consignee),
        ("notify_party", notify),
        ("carrier", carrier),
        ("bank", bank),
    ):
        entry = dict(values)
        entry["display"] = dict(values)
        parties[key] = entry
    return parties


def build_related_urls(operator_key: str, code: str, lane: str, doc_id: str) -> list[str]:
    op = sites.TRADE_OPERATORS[operator_key]
    trade_base = op["base_url"]
    own_url = f"{trade_base}/documents/{lane.lower()}/{code.lower()}/{doc_id.lower()}"
    if operator_key == "haneul":
        market = sites.COMMERCE_SITES["haneul-market"]["base_url"]
        outlet = sites.COMMERCE_SITES["haneul-outlet"]["base_url"]
        logistics = sites.LOGISTICS_SITES["haneul-logistics"]["base_url"]
        return [
            own_url,
            f"{market}/admin/order/apparel/list?page=1",
            f"{outlet}/store/coupon/apparel/list?page=1",
            f"{logistics}/inbound/tracking/list",
        ]
    if operator_key == "northstar":
        supply = sites.COMMERCE_SITES["northstar-supply"]["base_url"]
        home = sites.COMMERCE_SITES["northstar-home"]["base_url"]
        logistics = sites.LOGISTICS_SITES["northstar-logistics"]["base_url"]
        return [
            own_url,
            f"{supply}/admin/goods/office/list?page=1",
            f"{home}/store/review/home/list?page=1",
            f"{logistics}/inbound/tracking/list",
        ]
    haneul_logistics = sites.LOGISTICS_SITES["haneul-logistics"]["base_url"]
    northstar_logistics = sites.LOGISTICS_SITES["northstar-logistics"]["base_url"]
    return [
        own_url,
        f"{haneul_logistics}/inbound/tracking/list",
        f"{northstar_logistics}/inbound/tracking/list",
    ]


# ---------------------------------------------------------------------------
# Deterministic document world
# ---------------------------------------------------------------------------


def build_document(operator_key: str, code: str) -> dict:
    op = sites.TRADE_OPERATORS[operator_key]
    profile = OPERATOR_PROFILE[operator_key]
    seed = f"trade:{operator_key}:{code}"
    rng = core.StableRNG(seed + ":base")
    issue = date(2026, 9, 10) + timedelta(days=rng.randint(0, 18))
    doc_id = (
        f"{code}-{profile['origin_country']}-{issue.strftime('%y%m')}-"
        f"{rng.randint(100, 999)}"
    )
    doc_name = DOC_META[code]["name"]
    title = f"{doc_name} {doc_id} ({op['lane']})"
    incoterms = f"CIF {op['port_of_discharge'].split(',')[0]}"

    fields = {
        "doc_id": doc_id,
        "issue_date": issue.isoformat(),
        "lane": op["lane"],
        "lane_name": op["lane_name"],
        "port_of_loading": op["port_of_loading"],
        "port_of_discharge": op["port_of_discharge"],
        "incoterms": incoterms,
        "vessel": profile["vessel"],
        "voyage": profile["voyage"],
        "container_no": profile["container_no"],
        "seal_no": profile["seal_no"],
        "currency": op["currency"],
        "payment_terms": PAYMENT_TERMS[code],
        "country_of_origin": profile["origin_country"],
        "country_of_destination": profile["dest_country"],
    }
    display = {
        "doc_id": doc_id,
        "issue_date": fmt_date(issue, op),
        "lane": op["lane"],
        "lane_name": op["lane_name"],
        "port_of_loading": op["port_of_loading"],
        "port_of_discharge": op["port_of_discharge"],
        "incoterms": incoterms,
        "vessel": profile["vessel"],
        "voyage": profile["voyage"],
        "container_no": profile["container_no"],
        "seal_no": profile["seal_no"],
        "currency": op["currency"],
        "payment_terms": PAYMENT_TERMS[code],
        "country_of_origin": profile["origin_country"],
        "country_of_destination": profile["dest_country"],
    }

    if code == "PL":
        fields["packing_basis"] = "Palletised export cartons"
        display["packing_basis"] = "Palletised export cartons"
    elif code == "BL":
        fields["freight_term"] = "Freight prepaid"
        fields["original_bl_count"] = "Three (3)"
        display["freight_term"] = "Freight prepaid"
        display["original_bl_count"] = "Three (3)"
    elif code == "PO":
        buyer_ref = f"BUY-{profile['origin_country']}-{rng.randint(1000, 9999)}"
        window_start = issue + timedelta(days=10)
        window_end = issue + timedelta(days=28)
        fields["buyer_reference"] = buyer_ref
        fields["delivery_window"] = (
            f"{window_start.isoformat()} to {window_end.isoformat()}"
        )
        display["buyer_reference"] = buyer_ref
        display["delivery_window"] = (
            f"{fmt_date(window_start, op)} to {fmt_date(window_end, op)}"
        )
    elif code == "CO":
        cert_no = (
            f"CO-{profile['origin_country']}-{issue.strftime('%y%m')}-"
            f"{rng.randint(100, 999)}"
        )
        fields["certificate_no"] = cert_no
        fields["certifying_authority"] = profile["certifying_authority"]
        display["certificate_no"] = cert_no
        display["certifying_authority"] = profile["certifying_authority"]
    elif code == "LC":
        expiry = issue + timedelta(days=21)
        latest = issue + timedelta(days=14)
        fields["swift_message_type"] = "MT700"
        fields["expiry_date"] = expiry.isoformat()
        fields["latest_shipment_date"] = latest.isoformat()
        fields["available_with"] = "Any bank by negotiation"
        display["swift_message_type"] = "MT700"
        display["expiry_date"] = fmt_date(expiry, op)
        display["latest_shipment_date"] = fmt_date(latest, op)
        display["available_with"] = "Any bank by negotiation"

    item_rng = core.StableRNG(seed + ":items")
    item_count = item_rng.randint(28, 34)
    products = profile["products"]
    items: list[dict] = []
    raw_rows: list[dict] = []
    for i in range(item_count):
        prod = products[i % len(products)]
        variant = VARIANTS[(i // len(products)) % len(VARIANTS)]
        description = f"{prod['name']} - {variant}"
        item_code = f"{profile['prefix']}-{profile['item_offset'] + 1000 + i * 7}"
        qty = item_rng.choice(QTY_CHOICES)
        unit_price_cents = item_rng.randint(prod["price_lo"], prod["price_hi"])
        line_total_cents = qty * unit_price_cents
        packages = (qty + prod["per_pkg"] - 1) // prod["per_pkg"]
        net_tenths = qty * prod["net_tenths"]
        gross_tenths = net_tenths + packages * prod["overhead_tenths"]
        cbm_hundredths = packages * prod["cbm_hundredths"]

        item_fields = {
            "line_no": i + 1,
            "item_code": item_code,
            "description": description,
            "quantity": qty,
            "unit": prod["unit"],
            "unit_price": money_value(unit_price_cents),
            "line_total": money_value(line_total_cents),
            "hs_code": prod["hs"],
            "net_weight_kg": weight_value(net_tenths),
            "gross_weight_kg": weight_value(gross_tenths),
            "packages": packages,
            "package_type": prod["pkg_type"],
            "measurement_cbm": cbm_value(cbm_hundredths),
        }
        item_display = {
            "line_no": str(i + 1),
            "item_code": item_code,
            "description": description,
            "quantity": str(qty),
            "unit": prod["unit"],
            "unit_price": fmt_money(unit_price_cents, op),
            "line_total": fmt_money(line_total_cents, op),
            "hs_code": prod["hs"],
            "net_weight_kg": fmt_weight(net_tenths),
            "gross_weight_kg": fmt_weight(gross_tenths),
            "packages": str(packages),
            "package_type": prod["pkg_type"],
            "measurement_cbm": fmt_cbm(cbm_hundredths),
        }
        items.append({"fields": item_fields, "display": item_display})
        raw_rows.append(
            {
                "qty": qty,
                "unit_price_cents": unit_price_cents,
                "line_total_cents": line_total_cents,
                "packages": packages,
                "net_tenths": net_tenths,
                "gross_tenths": gross_tenths,
                "cbm_hundredths": cbm_hundredths,
            }
        )

    subtotal_cents = sum(row["line_total_cents"] for row in raw_rows)
    freight_cents = rng.randint(1200, 4800) * 100
    insurance_bp = rng.choice([25, 30, 35, 40, 45])
    insurance_cents = (subtotal_cents * insurance_bp + 5000) // 10000
    tax_bp = rng.choice([500, 600, 750, 800, 1000])
    tax_cents = (
        (subtotal_cents + freight_cents + insurance_cents) * tax_bp + 5000
    ) // 10000
    grand_total_cents = subtotal_cents + freight_cents + insurance_cents + tax_cents
    total_qty = sum(row["qty"] for row in raw_rows)
    total_packages = sum(row["packages"] for row in raw_rows)
    total_net_tenths = sum(row["net_tenths"] for row in raw_rows)
    total_gross_tenths = sum(row["gross_tenths"] for row in raw_rows)
    total_cbm_hundredths = sum(row["cbm_hundredths"] for row in raw_rows)

    # Internal arithmetic invariants (integer arithmetic, exact).
    assert 24 <= item_count <= 40
    assert subtotal_cents == sum(row["line_total_cents"] for row in raw_rows)
    assert grand_total_cents == (
        subtotal_cents + freight_cents + insurance_cents + tax_cents
    )
    assert total_qty == sum(row["qty"] for row in raw_rows)
    assert total_packages == sum(row["packages"] for row in raw_rows)
    assert total_net_tenths == sum(row["net_tenths"] for row in raw_rows)
    assert total_gross_tenths == sum(row["gross_tenths"] for row in raw_rows)
    assert total_cbm_hundredths == sum(row["cbm_hundredths"] for row in raw_rows)

    totals = {
        "subtotal": money_value(subtotal_cents),
        "freight": money_value(freight_cents),
        "insurance": money_value(insurance_cents),
        "tax": money_value(tax_cents),
        "grand_total": money_value(grand_total_cents),
        "total_quantity": total_qty,
        "total_packages": total_packages,
        "total_net_weight_kg": weight_value(total_net_tenths),
        "total_gross_weight_kg": weight_value(total_gross_tenths),
        "total_measurement_cbm": cbm_value(total_cbm_hundredths),
        "display": {
            "subtotal": fmt_money(subtotal_cents, op),
            "freight": fmt_money(freight_cents, op),
            "insurance": fmt_money(insurance_cents, op),
            "tax": fmt_money(tax_cents, op),
            "grand_total": fmt_money(grand_total_cents, op),
            "total_quantity": f"{total_qty:,} units",
            "total_packages": f"{total_packages:,} packages",
            "total_net_weight_kg": fmt_weight(total_net_tenths),
            "total_gross_weight_kg": fmt_weight(total_gross_tenths),
            "total_measurement_cbm": fmt_cbm(total_cbm_hundredths),
        },
    }

    alt_total_cents = grand_total_cents + rng.randint(150000, 900000)
    alt_display = fmt_money(alt_total_cents, op)
    other_doc_id = f"CI-{profile['origin_country']}-0000-000"
    distractor_entries = [
        {
            "kind": "revision_history",
            "sample": f"Revision 2: amended {display['issue_date']}",
        },
        {"kind": "void_copy_stamp", "sample": "VOID COPY - NOT NEGOTIABLE"},
        {
            "kind": "annex_other_document",
            "sample": f"Annex B - {other_doc_id}",
        },
        {
            "kind": "other_shipments",
            "sample": f"Other shipment {profile['other_shipment_ref']}",
        },
        {
            "kind": "bank_intermediary",
            "sample": f"Intermediary bank: {profile['intermediary_bank']}",
        },
        {
            "kind": "alternative_totals",
            "sample": f"Alternative totals (void): Grand total {alt_display}",
        },
        {
            "kind": "legal_clause",
            "sample": "Clause 14.2 - Governing law and jurisdiction",
        },
        {
            "kind": "compliance_note",
            "sample": "Compliance note CP-07: dual-use screening required",
        },
    ]

    parties = build_parties(op, profile)
    related_urls = build_related_urls(operator_key, code, op["lane"], doc_id)

    return {
        "operator_key": operator_key,
        "code": code,
        "op": op,
        "profile": profile,
        "doc_id": doc_id,
        "issue_date": issue.isoformat(),
        "title": title,
        "fields": fields,
        "display": display,
        "parties": parties,
        "items": items,
        "totals": totals,
        "related_urls": related_urls,
        "distractors": distractor_entries,
        "alt_display": alt_display,
        "other_doc_id": other_doc_id,
    }


# ---------------------------------------------------------------------------
# Distractor chrome before the truth document
# ---------------------------------------------------------------------------


def render_distractors(op: dict, profile: dict, code: str, doc: dict) -> str:
    samples = {item["kind"]: item["sample"] for item in doc["distractors"]}
    other_doc_id = doc["other_doc_id"]
    alt_display = doc["alt_display"]
    parts: list[str] = []

    # Stamps such as VOID/COPY/DRAFT.
    parts.append(
        '<section class="document-stamps" data-distractor="void_copy_stamp">'
        f'<p class="stamp stamp-void">{core.esc(samples["void_copy_stamp"])}</p>'
        '<p class="stamp stamp-copy">COPY - INTERNAL FILE</p>'
        '<p class="stamp stamp-draft">DRAFT - NOT FOR PRESENTATION</p>'
        "</section>"
    )

    # Revision history.
    parts.append(
        '<section class="revision-history" data-distractor="revision_history">'
        "<h2>Revision history</h2>"
        f"<p>{core.esc(samples['revision_history'])}</p>"
        "<table>"
        "<thead><tr><th>Revision</th><th>Date</th><th>Status</th><th>Note</th></tr></thead>"
        "<tbody>"
        f"<tr><td>Revision 1</td><td>{core.esc(doc['display']['issue_date'])}</td>"
        "<td>Draft</td><td>Initial preparation for internal review</td></tr>"
        f"<tr><td>Revision 2</td><td>{core.esc(doc['display']['issue_date'])}</td>"
        "<td>Amended</td><td>Party address and reference updated</td></tr>"
        f"<tr><td>Revision 3</td><td>{core.esc(doc['display']['issue_date'])}</td>"
        "<td>Superseded</td><td>Replaced by the final issued document</td></tr>"
        "</tbody></table></section>"
    )

    # Annex for another document.
    parts.append(
        '<section class="annex-decoy" data-distractor="annex_other_document">'
        "<h2>Annex B - unrelated document</h2>"
        f"<p>{core.esc(samples['annex_other_document'])}</p>"
        "<p>This annex belongs to a separate filing and is retained only as a "
        "formatting example for the documentation desk.</p>"
        "<table>"
        "<thead><tr><th>Reference</th><th>Item</th><th>Quantity</th><th>Value</th></tr></thead>"
        "<tbody>"
        f"<tr><td>{core.esc(other_doc_id)}</td><td>Sample archive lot</td><td>12</td>"
        f"<td>{core.esc(fmt_money(1234500, op))}</td></tr>"
        f"<tr><td>{core.esc(other_doc_id)}</td><td>Replacement archive lot</td><td>4</td>"
        f"<td>{core.esc(fmt_money(456700, op))}</td></tr>"
        "</tbody></table></section>"
    )

    # Other shipments schedule.
    other_rows = [
        (profile["other_shipment_ref"], "Voided booking", "42 packages", 1834000),
        (f"OS-{profile['origin_country']}-2026-012", "Completed", "68 packages", 2912500),
        (f"OS-{profile['origin_country']}-2026-013", "In transit", "35 packages", 1478000),
        (f"OS-{profile['origin_country']}-2026-014", "Cancelled", "19 packages", 890500),
    ]
    parts.append(
        '<section class="other-shipments" data-distractor="other_shipments">'
        "<h2>Other shipments schedule</h2>"
        f"<p>{core.esc(samples['other_shipments'])}</p>"
        "<table>"
        "<thead><tr><th>Shipment</th><th>Status</th><th>Packages</th><th>Declared value</th></tr></thead>"
        "<tbody>"
    )
    for ref, status, packages, value_cents in other_rows:
        parts.append(
            "<tr>"
            f"<td>{core.esc(ref)}</td>"
            f"<td>{core.esc(status)}</td>"
            f"<td>{core.esc(packages)}</td>"
            f"<td>{core.esc(fmt_money(value_cents, op))}</td>"
            "</tr>"
        )
    parts.append("</tbody></table></section>")

    # Bank and intermediary details (decoy, not the document's remitting bank).
    parts.append(
        '<section class="intermediary-bank" data-distractor="bank_intermediary">'
        "<h2>Bank and intermediary details</h2>"
        f"<p>{core.esc(samples['bank_intermediary'])}</p>"
        f"<p>{core.esc(profile['intermediary_bank'])} · 44 Clearing Street, "
        "Port Ellery, OR 97000 · SWIFT HLCB0009</p>"
        "<p>Reference account: IBAN XX00-HLCB-0000-0000-0000. These details are "
        "for a legacy settlement route and are not used for the final document.</p>"
        "</section>"
    )

    # Alternative totals (decoy).
    parts.append(
        '<section class="alternative-totals" data-distractor="alternative_totals">'
        "<h2>Alternative totals (void)</h2>"
        f"<p>{core.esc(samples['alternative_totals'])}</p>"
        "<table>"
        "<thead><tr><th>Basis</th><th>Amount</th></tr></thead>"
        "<tbody>"
        f"<tr><td>Provisional subtotal</td><td>{core.esc(fmt_money(990000, op))}</td></tr>"
        f"<tr><td>Provisional freight</td><td>{core.esc(fmt_money(125000, op))}</td></tr>"
        f"<tr><td>Provisional tax</td><td>{core.esc(fmt_money(87500, op))}</td></tr>"
        f"<tr><td>Provisional grand total</td><td>{core.esc(alt_display)}</td></tr>"
        "</tbody></table></section>"
    )

    # Legal clauses with numbered references.
    parts.append(
        '<section class="legal-clauses" data-distractor="legal_clause">'
        "<h2>Standard legal clauses</h2>"
        f"<p>{core.esc(samples['legal_clause'])}</p>"
        "<ol>"
        "<li>Clause 14.1 - Notices must be delivered in writing to the registered address of the receiving party.</li>"
        "<li>Clause 14.2 - Governing law and jurisdiction are determined by the place of arbitration stated in the master agreement.</li>"
        "<li>Clause 14.3 - Neither party may assign its rights without the prior written consent of the other party.</li>"
        "<li>Clause 14.4 - If any provision is held invalid, the remaining provisions continue in full force.</li>"
        "<li>Clause 14.5 - Time is of the essence for presentation of documents under the underlying contract.</li>"
        "</ol></section>"
    )

    # Compliance notes.
    parts.append(
        '<section class="compliance-notes" data-distractor="compliance_note">'
        "<h2>Compliance notes</h2>"
        f"<p>{core.esc(samples['compliance_note'])}</p>"
        "<ul>"
        "<li>Retain screening evidence for the minimum retention period.</li>"
        "<li>Escalate any party name mismatch to the compliance desk before release.</li>"
        "<li>Do not amend bank details without a signed change request.</li>"
        "<li>Keep superseded copies clearly marked as void.</li>"
        "</ul></section>"
    )

    return "".join(parts)


# ---------------------------------------------------------------------------
# Long-form filler blocks before the truth document
# ---------------------------------------------------------------------------


def filler_block(
    index: int,
    op: dict,
    profile: dict,
    code: str,
    doc: dict,
    seed: str,
) -> str:
    rng = core.StableRNG(f"{seed}:fill:{index}")
    meta = DOC_META[code]
    doc_name = meta["name"]
    topic = FILLER_TOPICS[index % len(FILLER_TOPICS)]
    reviewer = f"{rng.choice(FIRST_NAMES)} {rng.choice(LAST_NAMES)}"
    audit_day = date(2026, 7, 1) + timedelta(
        days=(index * 5 + rng.randint(0, 4)) % 120
    )
    audit_date = fmt_date(audit_day, op)
    ref_amount_cents = rng.randint(2000, 90000) * 100
    ref_money = fmt_money(ref_amount_cents, op)
    ref_a = f"REF-{profile['origin_country']}-{4000 + index * 7 + rng.randint(0, 6)}"
    ref_b = f"ARC-{profile['origin_country']}-{8000 + index * 11 + rng.randint(0, 9)}"
    heading = f"{doc_name} supporting file {index + 1}: {topic}"
    company = op["company"]
    lane = op["lane"]
    lane_name = op["lane_name"]
    doc_id = doc["doc_id"]

    paragraphs = [
        f"{company} maintains this supporting file for the {doc_name.lower()} "
        f"{doc_id} on the {lane_name} lane. The section records how the "
        f"documentation desk reviews {topic.lower()} before the final document "
        "is released to the carrier, broker, or bank.",
        f"Reviewers compare the draft against the issued {doc_id} and the "
        "commercial schedule. Quantities, unit prices, package counts, gross "
        "weights, and measurement values must agree with the line-item table in "
        "the final document. Where a supporting schedule disagrees with the "
        "final document, the final document controls and the schedule is marked "
        "superseded.",
        f"Previous audits on the {lane} lane found that most discrepancies came "
        "from manual re-keying of item codes, omitted pallet counts, stale "
        "insurance rates, and mismatched incoterms. The documentation desk "
        "therefore checks each field in the order of issue date, parties, "
        "ports, line items, totals, and related references.",
        f"For this cycle the sample reference is {ref_a} with a provisional "
        f"value of {ref_money}. The provisional value is retained only for "
        f"internal reconciliation and must not be copied into the final "
        f"{doc_name.lower()} unless the finance controller signs the correction "
        "log.",
        f"{reviewer} reviewed the supporting pack on {audit_date}. The review "
        "covered three active line items, two archive rows, one voided "
        "revision, and the corresponding bank instruction. No open exceptions "
        "remained after the review, subject to the carrier's final equipment "
        "confirmation.",
        f"Where a shipment is split across containers, the warehouse team keeps "
        "the original seal number on the loading tally and records the "
        "replacement seal in the exception log. Container and seal references "
        f"on the final document must match the gate-in record at "
        f"{op['port_of_loading']}.",
        f"Any amendment to a supporting file requires a revision note, the "
        "reviewer initials, and the date of change. Earlier revisions stay in "
        "the archive as read-only copies. Staff must not delete a void copy; "
        "instead they mark it superseded and attach the replacement reference.",
        f"Insurance and freight figures shown in supporting schedules are "
        "estimates for planning only. The final amounts appear in the issued "
        f"{doc_name.lower()} and are calculated from the line-item subtotal "
        "plus freight, insurance, and tax. Supporting tables that show other "
        "totals are decoys and are excluded from payment.",
        f"Records for the {lane_name} lane are kept for seven years from the "
        "issue date. Access is limited to the documentation desk, customs "
        "brokers, and authorised finance staff. Requests for copies are logged "
        "with the request reference and the destination portal.",
        f"Compliance reminder {index + 1}: confirm that the shipper, consignee, "
        "notify party, and bank names match the approved master data. Do not "
        "accept verbal changes to party names or bank details; require a "
        "written amendment before the document is reissued.",
    ]
    steps = [
        f"Verify the {doc_id} header against the lane {lane} and ports "
        f"{op['port_of_loading']} to {op['port_of_discharge']}.",
        f"Reconcile line quantities and package counts with the warehouse tally "
        f"for reference {ref_a}.",
        f"Confirm that {topic.lower()} notes are attached and dated {audit_date}.",
        f"Check that the provisional amount {ref_money} is excluded from the "
        "final totals.",
        f"Record reviewer {reviewer} and the reason code in the document log.",
        f"Archive superseded copies under reference {ref_b} and mark them "
        "read-only.",
    ]
    faq = [
        (
            f"How often should the desk review {topic.lower()}?",
            f"Review the checklist weekly and whenever the {doc_name.lower()} "
            "changes state or a carrier notice arrives.",
        ),
        (
            f"What happens when the provisional value {ref_money} conflicts "
            "with the final document?",
            "Use the issued document as the source of truth and record the "
            "archived schedule in the audit log.",
        ),
        (
            "Who approves a manual correction to the supporting file?",
            "The documentation lead approves the correction after a second "
            "reviewer checks the evidence and the revision note.",
        ),
    ]

    parts = [
        f'<section class="supporting-block" data-fill-index="{index}">',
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
        f"<caption>{core.esc(f'Archive schedule {index + 1}')}</caption>"
    )
    parts.append(
        "<thead><tr><th>Reference</th><th>Status</th><th>Date</th>"
        "<th>Amount</th><th>Note</th></tr></thead><tbody>"
    )
    statuses = ("Superseded", "Archived", "Void copy", "Working draft", "Reviewed")
    for row in range(5):
        row_day = date(2026, 7, 2) + timedelta(
            days=(index * 3 + row * 7 + rng.randint(0, 2)) % 110
        )
        row_ref = f"ARC-{profile['origin_country']}-{9000 + index * 13 + row}"
        row_status = statuses[(index + row) % len(statuses)]
        row_amount = fmt_money(rng.randint(500, 40000) * 100, op)
        parts.append(
            "<tr>"
            f"<td>{core.esc(row_ref)}</td>"
            f"<td>{core.esc(row_status)}</td>"
            f"<td>{core.esc(fmt_date(row_day, op))}</td>"
            f"<td>{core.esc(row_amount)}</td>"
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
# Truth document body rendering
# ---------------------------------------------------------------------------


def render_party(party_key: str, party: dict, label: str) -> str:
    parts = [
        f'<section class="party-box" data-party="{core.esc(party_key)}">',
        f"<h3>{core.esc(label)}</h3>",
        "<dl>",
    ]
    for key, value in party["display"].items():
        parts.append(f"<dt>{core.esc(PARTY_FIELD_LABELS.get(key, key))}</dt>")
        parts.append(f"<dd>{core.esc(value)}</dd>")
    parts.append("</dl></section>")
    return "".join(parts)


def render_parties(parties: dict, code: str) -> str:
    labels = PARTY_LABELS_BY_CODE.get(code, PARTY_LABELS_DEFAULT)
    parts = ['<section class="document-parties">', "<h2>Parties</h2>"]
    for key in ("shipper", "consignee", "notify_party", "carrier", "bank"):
        parts.append(render_party(key, parties[key], labels.get(key, key)))
    parts.append("</section>")
    return "".join(parts)


def render_field_grid(
    display: dict, code: str, wrapper_class: str, heading: str
) -> str:
    overrides = LC_FIELD_LABELS if code == "LC" else {}
    parts = [
        f'<section class="{core.esc(wrapper_class)}">',
        f"<h2>{core.esc(heading)}</h2>",
        '<dl class="field-grid">',
    ]
    for key, value in display.items():
        label = overrides.get(key, FIELD_LABELS.get(key, key))
        parts.append(f"<dt>{core.esc(label)}</dt>")
        parts.append(f"<dd>{core.esc(value)}</dd>")
    parts.append("</dl></section>")
    return "".join(parts)


def render_items_table(items: list[dict], code: str) -> str:
    meta = DOC_META[code]
    parts = [
        '<section class="document-items">',
        f"<h2>{core.esc(meta['items_heading'])}</h2>",
        "<table>",
        f"<caption>{core.esc(meta['items_caption'])}</caption>",
        "<thead><tr>",
    ]
    for _, label in ITEM_COLUMNS:
        parts.append(f"<th>{core.esc(label)}</th>")
    parts.append("</tr></thead><tbody>")
    for item in items:
        parts.append("<tr>")
        for key, _ in ITEM_COLUMNS:
            parts.append(f"<td>{core.esc(item['display'][key])}</td>")
        parts.append("</tr>")
    parts.append("</tbody></table></section>")
    return "".join(parts)


def render_totals(totals: dict) -> str:
    display = totals["display"]
    parts = [
        '<section class="document-totals">',
        "<h2>Totals</h2>",
        '<table class="totals-table">',
        "<tbody>",
    ]
    for key, label in TOTAL_LABELS.items():
        value = display[key]
        row_class = ' class="grand-total"' if key == "grand_total" else ""
        parts.append(
            f"<tr{row_class}><th>{core.esc(label)}</th>"
            f"<td>{core.esc(value)}</td></tr>"
        )
    parts.append("</tbody></table></section>")
    return "".join(parts)


def render_related_urls(urls: list[str]) -> str:
    parts = ['<section class="document-related">', "<h2>Related records</h2>", "<ul>"]
    for url in urls:
        parts.append(
            f'<li><a href="{core.esc(url)}">{core.esc(url)}</a></li>'
        )
    parts.append("</ul></section>")
    return "".join(parts)


def render_document_header(op: dict, code: str, doc: dict) -> str:
    heading = DOC_META[code]["name"].upper()
    return (
        '<header class="document-header">'
        f'<p class="letterhead-company">{core.esc(op["company"])}</p>'
        f'<p class="letterhead-address">{core.esc(op["address"])}</p>'
        f"<h1>{core.esc(heading)}</h1>"
        f'<p class="document-caption">{core.esc(doc["title"])}</p>'
        "</header>"
    )


def render_bl_clauses() -> str:
    return (
        '<section class="bl-clause-blocks">'
        "<h2>Bill of lading clause blocks</h2>"
        "<p><strong>Clause A - Receipt.</strong> The carrier received the goods "
        "described above from the shipper in apparent good order and condition, "
        "except as noted in the cargo table, for carriage to the port of "
        "discharge shown on this document.</p>"
        "<p><strong>Clause B - Delivery.</strong> Delivery is made at the port "
        "of discharge to the consignee or to a lawful holder of an original "
        "bill of lading on payment of all charges and presentation of a proper "
        "endorsement.</p>"
        "<p><strong>Clause C - Package limitation.</strong> The carrier's "
        "liability for loss or damage to the cargo is limited in accordance "
        "with the applicable carriage convention and the declared package "
        "count shown in the totals section.</p>"
        "<p><strong>Clause D - Freight.</strong> Freight is payable as stated "
        "in the freight term field. The shipper remains responsible for "
        "charges, demurrage, and detention not prepaid before release.</p>"
        "</section>"
    )


def render_co_declaration(profile: dict, doc: dict) -> str:
    return (
        '<section class="co-declaration-boxes">'
        "<h2>Declaration and certification</h2>"
        "<p>The undersigned exporter declares that the goods described in this "
        f"certificate were produced or manufactured in "
        f"{core.esc(profile['origin_country'])} and that the information given "
        "is true and complete.</p>"
        "<p>The certifying authority confirms the origin declaration on the "
        "basis of the supporting documents reviewed for certificate "
        f"{core.esc(doc['fields']['certificate_no'])}.</p>"
        "</section>"
    )


def render_po_terms(doc: dict) -> str:
    return (
        '<section class="po-terms">'
        "<h2>Purchase order terms</h2>"
        "<ol>"
        "<li>Shipment must be completed within the delivery window shown in "
        "the purchase order schedule header.</li>"
        "<li>Goods must match the approved samples and the item descriptions in "
        "the schedule table.</li>"
        f"<li>Invoices must quote the buyer reference and document number "
        f"{core.esc(doc['doc_id'])}.</li>"
        "<li>Title and risk pass in accordance with the stated incoterms.</li>"
        "</ol></section>"
    )


def render_lc_conditions() -> str:
    return (
        '<section class="lc-conditions">'
        "<h2>Field 47A: Additional conditions</h2>"
        "<ol>"
        "<li>Documents must be presented within 21 days after the shipment date "
        "but not later than the expiry date.</li>"
        "<li>All documents must show the documentary credit number and the "
        "issuing bank reference.</li>"
        "<li>Third-party documents are not acceptable unless explicitly allowed "
        "in the credit.</li>"
        "<li>Partial shipments are not permitted; transhipment is permitted "
        "only at the ports shown in the routing fields.</li>"
        "</ol></section>"
    )


def render_signature(op: dict, doc: dict) -> str:
    return (
        '<section class="document-signature">'
        f"<p>Issued by {core.esc(op['company'])} on "
        f"{core.esc(doc['display']['issue_date'])}.</p>"
        "<p>Authorised signature: ____________________</p>"
        "</section>"
    )


def render_document_body(op: dict, profile: dict, code: str, doc: dict) -> str:
    meta = DOC_META[code]
    parts = [
        f'<main id="document-body" class="trade-document '
        f'doc-{code.lower()} layout-{core.esc(meta["theme"])}">'
    ]
    parts.append(render_document_header(op, code, doc))

    grid_spec = {
        "CI": ("letterhead-table", "Invoice header"),
        "PL": ("form-grid-boxes", "Packing list form grid"),
        "BL": ("bl-routing-grid", "B/L routing and reference fields"),
        "PO": ("po-schedule-header", "Purchase order schedule header"),
        "CO": ("certificate-boxes", "Certificate boxes"),
        "LC": ("swift-fields", "SWIFT MT700 fields"),
    }
    wrapper_class, heading = grid_spec[code]
    parts.append(render_field_grid(doc["display"], code, wrapper_class, heading))

    if code == "CI":
        parts.append(render_parties(doc["parties"], code))
        parts.append(render_items_table(doc["items"], code))
        parts.append(render_totals(doc["totals"]))
    elif code == "PL":
        parts.append(render_items_table(doc["items"], code))
        parts.append(render_totals(doc["totals"]))
        parts.append(render_parties(doc["parties"], code))
    elif code == "BL":
        parts.append(render_parties(doc["parties"], code))
        parts.append(render_items_table(doc["items"], code))
        parts.append(render_bl_clauses())
        parts.append(render_totals(doc["totals"]))
    elif code == "PO":
        parts.append(render_parties(doc["parties"], code))
        parts.append(render_items_table(doc["items"], code))
        parts.append(render_po_terms(doc))
        parts.append(render_totals(doc["totals"]))
    elif code == "CO":
        parts.append(render_parties(doc["parties"], code))
        parts.append(render_items_table(doc["items"], code))
        parts.append(render_co_declaration(profile, doc))
        parts.append(render_totals(doc["totals"]))
    else:  # LC
        parts.append(render_parties(doc["parties"], code))
        parts.append(render_items_table(doc["items"], code))
        parts.append(render_lc_conditions())
        parts.append(render_totals(doc["totals"]))

    parts.append(render_related_urls(doc["related_urls"]))
    parts.append(render_signature(op, doc))
    parts.append("</main>")
    return "".join(parts)


# ---------------------------------------------------------------------------
# Page chrome and page building
# ---------------------------------------------------------------------------


def render_site_header(op: dict, code: str) -> str:
    base = op["base_url"]
    links = [
        ("Trade document archive", f"{base}/documents"),
        ("Lane overview", f"{base}/lanes/{op['lane'].lower()}"),
        (
            "Document register",
            f"{base}/documents/{op['lane'].lower()}/{code.lower()}/",
        ),
    ]
    nav = "".join(
        f'<a href="{core.esc(href)}">{core.esc(label)}</a>'
        for label, href in links
    )
    return (
        '<header class="site-header">'
        f'<p class="site-brand"><a href="{core.esc(base)}/">{core.esc(op["company"])}</a></p>'
        f'<nav aria-label="Trade document navigation">{nav}</nav>'
        "</header>"
    )


def render_site_footer(op: dict) -> str:
    return (
        '<footer id="site-footer">'
        f'<p>{core.esc(op["company"])} · {core.esc(op["address"])} · '
        f'{core.esc(op["email"])}</p>'
        f'<p>Fictional trade document for synthetic evaluation. Lane '
        f'{core.esc(op["lane"])}.</p>'
        "</footer>"
    )


def build_page(operator_key: str, code: str) -> core.Page:
    op = sites.TRADE_OPERATORS[operator_key]
    profile = OPERATOR_PROFILE[operator_key]
    seed = f"trade:{operator_key}:{code}"
    doc = build_document(operator_key, code)
    meta_doc = DOC_META[code]
    title = doc["title"]
    lane_slug = op["lane"].lower()
    code_slug = code.lower()
    page_id = f"trade.{operator_key}.{lane_slug}.{code_slug}"
    base = op["base_url"]
    url = (
        f"{base}/documents/{lane_slug}/{code_slug}/"
        f"{doc['doc_id'].lower()}"
    )
    parent_url = f"{base}/documents"

    truth_block = render_document_body(op, profile, code, doc)
    header_html = render_site_header(op, code)
    distractor_html = render_distractors(op, profile, code, doc)
    footer_html = render_site_footer(op)
    theme = meta_doc["theme"]

    initial_html = (
        "<!DOCTYPE html>"
        '<html lang="en">'
        "<head>"
        '<meta charset="utf-8">'
        f"<title>{core.esc(title)}</title>"
        "<style>"
        "body{font-family:system-ui,sans-serif;margin:0;background:#f4f6f8;color:#1d2430}"
        "header,footer{background:#fff;border-bottom:1px solid #d6dde7;padding:10px 18px}"
        "footer{border-top:1px solid #d6dde7;border-bottom:0}"
        "main{max-width:1240px;margin:0 auto;padding:18px;background:#fff;border:1px solid #d6dde7}"
        "section{margin:12px 0;padding:10px;border:1px solid #e1e7ef;border-radius:4px}"
        "table{border-collapse:collapse;width:100%;font-size:12px}"
        "th,td{border:1px solid #d6dde7;padding:4px;text-align:left;vertical-align:top}"
        ".stamp{display:inline-block;border:2px solid #b43b3b;color:#b43b3b;padding:4px 10px;margin-right:8px;font-weight:700}"
        ".field-grid{display:grid;grid-template-columns:220px 1fr;gap:4px 10px}"
        ".document-parties{display:grid;grid-template-columns:repeat(2,1fr);gap:8px}"
        "nav a{margin-right:10px}"
        "</style>"
        "</head>"
        f'<body class="trade-document-page theme-{core.esc(theme)}">'
        f"{header_html}"
        f"{distractor_html}"
        '<section class="supporting-documents" aria-label="Supporting documents and archive">'
        "<h2>Supporting documents, legal clauses and archive schedules</h2>"
        f"{FILL_MARKER}"
        "</section>"
        f"{truth_block}"
        f"{footer_html}"
        "</body></html>"
    )

    html = core.grow_html(
        initial_html,
        lambda index: filler_block(index, op, profile, code, doc, seed),
    )

    meta = {
        "operator": operator_key,
        "site": op["site"],
        "category": code,
        "page_kind": "document",
        "page_type": code,
        "lang": op["lang"],
        "theme": theme,
        "title": title,
        "parent_url": parent_url,
        "pipeline_mode": "shipping",
        "pipeline_supported": True,
        "distractors": [item["kind"] for item in doc["distractors"]],
        "truth_id": "document-body",
        "tail_window_tokens": 12000,
    }
    truth = {
        "page_id": page_id,
        "domain": "trade",
        "url": url,
        "lang": op["lang"],
        "layout": "document",
        "page_type": code,
        "title": title,
        "pipeline_mode": "shipping",
        "pipeline_supported": True,
        "truth_id": "document-body",
        "tail_window_tokens": 12000,
        "truth_position": "tail",
        "distractors": doc["distractors"],
        "document_type": meta_doc["name"],
        "document_code": code,
        "doc_id": doc["doc_id"],
        "lane": op["lane"],
        "issue_date": doc["issue_date"],
        "fields": doc["fields"],
        "display": doc["display"],
        "parties": doc["parties"],
        "items": doc["items"],
        "totals": doc["totals"],
        "related_urls": doc["related_urls"],
    }
    return core.Page(
        page_id=page_id,
        domain="trade",
        url=url,
        html=html,
        truth=truth,
        meta=meta,
    )


def build_pages(profile: str) -> list[core.Page]:
    if profile not in ("full", "smoke"):
        raise ValueError(f"unknown profile: {profile!r} (expected 'full' or 'smoke')")
    if profile == "smoke":
        combos = [("haneul", code) for code in ("CI", "PL", "BL")]
    else:
        combos = [
            (operator_key, code)
            for operator_key in ("haneul", "northstar", "meridian")
            for code in sites.TRADE_DOC_CODES
        ]
    pages = [build_page(operator_key, code) for operator_key, code in combos]
    pages.sort(key=lambda page: page.page_id)
    return pages


__all__ = ["build_pages"]
