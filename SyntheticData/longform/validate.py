"""Standalone validator for the longform synthetic HTML suite.

Usage:
    python validate.py --root <out> --profile <full|smoke> [--domains a,b]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import statistics
import sys
from collections import Counter
from pathlib import Path
from urllib.parse import urlparse

import yaml

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import core  # noqa: E402

KNOWN_DOMAINS = ("commerce", "trade", "logistics", "content")
REQUIRED_META_KEYS = (
    "operator",
    "site",
    "category",
    "page_kind",
    "page_type",
    "lang",
    "theme",
    "title",
    "parent_url",
    "pipeline_mode",
    "pipeline_supported",
    "distractors",
    "truth_id",
    "tail_window_tokens",
)
REQUIRED_TRUTH_KEYS = (
    "page_id",
    "domain",
    "url",
    "lang",
    "layout",
    "page_type",
    "title",
    "pipeline_mode",
    "pipeline_supported",
    "truth_id",
    "tail_window_tokens",
    "truth_position",
    "distractors",
)
COMMERCE_PAGE_TYPES = {
    "order",
    "goods",
    "tracking",
    "review",
    "coupon",
    "event",
}
COMMERCE_THEMES = {
    "admin_table",
    "admin_cards",
    "storefront_cards",
    "mobile_dl",
    "sections",
    "role_grid",
}
TRADE_DOC_CODES = ("CI", "PL", "BL", "PO", "CO", "LC")
TRADE_DOC_CODE_SET = set(TRADE_DOC_CODES)
LOGISTICS_CATEGORIES = {"inbound", "inventory"}
CONTENT_CATEGORIES = {"customs-guide", "warehouse-sop", "product-manual"}
LAYOUTS = {"dashboard", "list", "detail", "document", "hub", "article"}
PAGE_ID_RE = re.compile(r"^[a-z0-9][a-z0-9._-]*$")
ID_MARKER_RE = re.compile(r"(?i)(?<![\w-])id\s*=\s*([\"'])(.*?)\1")


def _is_test_url(url) -> bool:
    if not isinstance(url, str) or not url or url != url.strip():
        return False
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        return False
    host = (parsed.hostname or "").lower()
    return host.endswith(".test") and len(host) > len(".test")


def _has_id_marker(text: str, element_id: str) -> bool:
    for match in ID_MARKER_RE.finditer(text):
        if match.group(2) == element_id:
            return True
    return False


def validate_yaml_safe(value, path: str = "value") -> list[str]:
    """Check that *value* contains only deterministic YAML-safe data types."""
    errors: list[str] = []
    active: set[int] = set()

    def walk(v, p: str) -> None:
        if v is None or isinstance(v, (str, bool, int)):
            return
        if isinstance(v, float):
            if math.isnan(v) or math.isinf(v):
                errors.append(f"{p}: non-finite float is not YAML-safe")
            return
        if isinstance(v, list):
            if id(v) in active:
                errors.append(f"{p}: cyclic list reference")
                return
            active.add(id(v))
            for i, item in enumerate(v):
                walk(item, f"{p}[{i}]")
            active.remove(id(v))
            return
        if isinstance(v, dict):
            if id(v) in active:
                errors.append(f"{p}: cyclic mapping reference")
                return
            active.add(id(v))
            for key, item in v.items():
                if not isinstance(key, str):
                    errors.append(
                        f"{p}: mapping key {key!r} is not a string ({type(key).__name__})"
                    )
                walk(item, f"{p}.{key}")
            active.remove(id(v))
            return
        errors.append(f"{p}: unsupported YAML type {type(v).__name__}")

    walk(value, path)
    return errors


def _validate_meta(meta, errors: list[str], label: str = "meta") -> None:
    if not isinstance(meta, dict):
        errors.append(f"{label} must be a dict")
        return
    errors.extend(validate_yaml_safe(meta, label))
    for key in REQUIRED_META_KEYS:
        if key not in meta:
            errors.append(f"{label} missing required key {key!r}")
    for key in (
        "operator",
        "site",
        "category",
        "page_kind",
        "page_type",
        "lang",
        "theme",
        "title",
        "parent_url",
        "pipeline_mode",
        "truth_id",
    ):
        if key in meta and (not isinstance(meta[key], str) or not meta[key].strip()):
            errors.append(f"{label}[{key!r}] must be a non-empty string")
    if "lang" in meta and meta["lang"] not in ("ko", "en"):
        errors.append(f"{label}[lang] must be 'ko' or 'en', got {meta['lang']!r}")
    if "parent_url" in meta and not _is_test_url(meta["parent_url"]):
        errors.append(f"{label}[parent_url] must be a .test URL: {meta['parent_url']!r}")
    if "pipeline_supported" in meta and not isinstance(meta["pipeline_supported"], bool):
        errors.append(f"{label}[pipeline_supported] must be a bool")
    if "pipeline_mode" in meta and meta["pipeline_mode"] not in (
        "commerce",
        "shipping",
        "content",
    ):
        errors.append(
            f"{label}[pipeline_mode] must be commerce/shipping/content, got {meta['pipeline_mode']!r}"
        )
    if "tail_window_tokens" in meta:
        tw = meta["tail_window_tokens"]
        if not isinstance(tw, int) or isinstance(tw, bool) or tw <= 0:
            errors.append(f"{label}[tail_window_tokens] must be a positive integer")
    if "distractors" in meta:
        md = meta["distractors"]
        if not isinstance(md, list) or len(md) < 3:
            errors.append(f"{label}[distractors] must be a list with at least 3 entries")
        else:
            for i, item in enumerate(md):
                if not isinstance(item, str) or not item.strip():
                    errors.append(
                        f"{label}[distractors][{i}] must be a non-empty string"
                    )


def _display_leaves(obj, path: str) -> tuple[list[tuple[str, str]], list[str]]:
    values: list[tuple[str, str]] = []
    errors: list[str] = []
    if isinstance(obj, str):
        if obj.strip():
            values.append((path, obj))
        else:
            errors.append(f"{path}: display string is empty")
    elif isinstance(obj, dict):
        if not obj:
            errors.append(f"{path}: display mapping is empty")
        for key, item in obj.items():
            if not isinstance(key, str):
                errors.append(f"{path}: display mapping key {key!r} is not a string")
            values_sub, errors_sub = _display_leaves(item, f"{path}.{key}")
            values.extend(values_sub)
            errors.extend(errors_sub)
    elif isinstance(obj, list):
        if not obj:
            errors.append(f"{path}: display list is empty")
        for i, item in enumerate(obj):
            values_sub, errors_sub = _display_leaves(item, f"{path}[{i}]")
            values.extend(values_sub)
            errors.extend(errors_sub)
    else:
        errors.append(f"{path}: display value must be a string, got {type(obj).__name__}")
    return values, errors


def _require_display_in_text(
    display_obj, text: str, label: str, errors: list[str]
) -> None:
    values, display_errors = _display_leaves(display_obj, label)
    errors.extend(display_errors)
    if not values and not display_errors:
        errors.append(f"{label}: no display strings found")
    for path, value in values:
        if value not in text:
            errors.append(f"{path}: display string not found in truth text: {value!r}")


def _find_key_values(obj, key: str, path: str, out: list[tuple[str, object]]) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            p = f"{path}.{k}"
            if k == key:
                out.append((p, v))
            else:
                _find_key_values(v, key, p, out)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _find_key_values(v, key, f"{path}[{i}]", out)


def _validate_must_include(value, truth_text: str, errors: list[str], label: str) -> None:
    if not isinstance(value, list) or not (3 <= len(value) <= 6):
        errors.append(f"{label} must be a list of 3-6 unique phrases")
        return
    seen: set[str] = set()
    for i, phrase in enumerate(value):
        if not isinstance(phrase, str) or not phrase.strip():
            errors.append(f"{label}[{i}] must be a non-empty string")
            continue
        if phrase in seen:
            errors.append(f"{label} has duplicate phrase: {phrase!r}")
        seen.add(phrase)
        if phrase not in truth_text:
            errors.append(f"{label}[{i}] not found inside truth block: {phrase!r}")


def _validate_must_exclude(
    value, full_visible: str, truth_text: str, errors: list[str], label: str
) -> None:
    if not isinstance(value, list) or not (3 <= len(value) <= 6):
        errors.append(f"{label} must be a list of 3-6 unique phrases")
        return
    seen: set[str] = set()
    for i, phrase in enumerate(value):
        if not isinstance(phrase, str) or not phrase.strip():
            errors.append(f"{label}[{i}] must be a non-empty string")
            continue
        if phrase in seen:
            errors.append(f"{label} has duplicate phrase: {phrase!r}")
        seen.add(phrase)
        if phrase in truth_text:
            errors.append(f"{label}[{i}] occurs inside truth block: {phrase!r}")
        elif phrase not in full_visible:
            errors.append(
                f"{label}[{i}] does not occur outside the truth block in visible text: {phrase!r}"
            )


def _validate_domain_specific(
    domain: str,
    layout: str | None,
    meta: dict,
    truth: dict,
    html: str,
    truth_text: str,
    full_visible: str,
    errors: list[str],
) -> None:
    if domain in ("commerce", "logistics"):
        if layout not in ("dashboard", "list", "detail"):
            errors.append(
                f"{domain} layout must be dashboard/list/detail, got {layout!r}"
            )
        if meta.get("page_kind") != layout:
            errors.append(
                f"{domain} meta[page_kind] must equal truth layout ({layout!r}), got {meta.get('page_kind')!r}"
            )
        if domain == "commerce":
            if meta.get("page_type") not in COMMERCE_PAGE_TYPES:
                errors.append(
                    f"commerce meta[page_type] invalid: {meta.get('page_type')!r}"
                )
            if meta.get("theme") not in COMMERCE_THEMES:
                errors.append(f"commerce meta[theme] invalid: {meta.get('theme')!r}")
            if meta.get("pipeline_mode") != "commerce":
                errors.append("commerce meta[pipeline_mode] must be 'commerce'")
            if meta.get("pipeline_supported") is not True:
                errors.append("commerce meta[pipeline_supported] must be True")
        else:
            if meta.get("page_type") not in ("tracking", "goods"):
                errors.append(
                    f"logistics meta[page_type] must be tracking/goods, got {meta.get('page_type')!r}"
                )
            category = meta.get("category")
            if category == "inbound" and meta.get("page_type") != "tracking":
                errors.append("logistics category 'inbound' requires page_type 'tracking'")
            if category == "inventory" and meta.get("page_type") != "goods":
                errors.append("logistics category 'inventory' requires page_type 'goods'")
            if meta.get("pipeline_mode") != "commerce":
                errors.append("logistics meta[pipeline_mode] must be 'commerce'")
            if meta.get("pipeline_supported") is not True:
                errors.append("logistics meta[pipeline_supported] must be True")

        if layout in ("dashboard", "list"):
            items = truth.get("items")
            if not isinstance(items, list) or not items:
                errors.append(f"{domain} {layout} truth.items must be a non-empty list")
            else:
                for i, item in enumerate(items):
                    if not isinstance(item, dict) or not item:
                        errors.append(f"items[{i}] must be a non-empty mapping")
                        continue
                    if "id,link" not in item and not (
                        "id" in item and "link" in item
                    ):
                        errors.append(f"items[{i}] must contain 'id,link'")
                    for key, value in item.items():
                        if not isinstance(value, str) or not value.strip():
                            errors.append(
                                f"items[{i}][{key!r}] must be a non-empty display string"
                            )
                        elif value not in truth_text:
                            errors.append(
                                f"items[{i}][{key!r}] display not in truth text: {value!r}"
                            )
        elif layout == "detail":
            fields = truth.get("fields")
            if not isinstance(fields, dict) or not fields:
                errors.append(f"{domain} detail truth.fields must be a non-empty mapping")
            else:
                for key, value in fields.items():
                    if not isinstance(key, str) or not key.strip():
                        errors.append("detail fields keys must be non-empty strings")
                    if not isinstance(value, str) or not value.strip():
                        errors.append(
                            f"fields[{key!r}] must be a non-empty display string"
                        )
                    elif value not in truth_text:
                        errors.append(
                            f"fields[{key!r}] display not in truth text: {value!r}"
                        )

    elif domain == "trade":
        if layout != "document":
            errors.append(f"trade layout must be 'document', got {layout!r}")
        if meta.get("page_kind") != "document":
            errors.append("trade meta[page_kind] must be 'document'")
        if meta.get("pipeline_mode") != "shipping":
            errors.append("trade meta[pipeline_mode] must be 'shipping'")
        if meta.get("pipeline_supported") is not True:
            errors.append("trade meta[pipeline_supported] must be True")
        if meta.get("page_type") not in TRADE_DOC_CODE_SET:
            errors.append(f"trade meta[page_type] invalid: {meta.get('page_type')!r}")
        if meta.get("category") != meta.get("page_type"):
            errors.append("trade meta[category] must equal meta[page_type]")
        if truth.get("truth_id") != "document-body":
            errors.append("trade truth_id must be 'document-body'")
        for key in (
            "document_type",
            "document_code",
            "doc_id",
            "lane",
            "issue_date",
        ):
            if not isinstance(truth.get(key), str) or not truth[key].strip():
                errors.append(f"trade truth[{key!r}] must be a non-empty string")
        if truth.get("document_code") not in TRADE_DOC_CODE_SET:
            errors.append(
                f"trade truth[document_code] invalid: {truth.get('document_code')!r}"
            )
        if (
            isinstance(truth.get("document_code"), str)
            and isinstance(meta.get("page_type"), str)
            and truth["document_code"] != meta["page_type"]
        ):
            errors.append("trade truth[document_code] must equal meta[page_type]")
        if not isinstance(truth.get("fields"), dict) or not truth["fields"]:
            errors.append("trade truth[fields] must be a non-empty mapping")
        display = truth.get("display")
        if not isinstance(display, dict) or not display:
            errors.append("trade truth[display] must be a non-empty mapping")
        else:
            _require_display_in_text(display, truth_text, "trade.display", errors)
        items = truth.get("items")
        if not isinstance(items, list) or not items:
            errors.append("trade truth[items] must be a non-empty list")
        else:
            if not (24 <= len(items) <= 40):
                errors.append(
                    f"trade truth[items] count {len(items)} is outside 24-40"
                )
            for i, item in enumerate(items):
                if not isinstance(item, dict):
                    errors.append(f"trade items[{i}] must be a mapping")
                    continue
                if not isinstance(item.get("fields"), dict) or not item["fields"]:
                    errors.append(f"trade items[{i}].fields must be a non-empty mapping")
                item_display = item.get("display")
                if not isinstance(item_display, dict) or not item_display:
                    errors.append(f"trade items[{i}].display must be a non-empty mapping")
                else:
                    _require_display_in_text(
                        item_display,
                        truth_text,
                        f"trade.items[{i}].display",
                        errors,
                    )
        totals = truth.get("totals")
        if not isinstance(totals, dict) or not totals:
            errors.append("trade truth[totals] must be a non-empty mapping")
        else:
            found: list[tuple[str, object]] = []
            _find_key_values(totals, "display", "trade.totals", found)
            if not found:
                errors.append("trade truth[totals] must include a display section")
            else:
                for path, value in found:
                    _require_display_in_text(value, truth_text, path, errors)
        parties = truth.get("parties")
        if not isinstance(parties, (dict, list)) or not parties:
            errors.append("trade truth[parties] must be a non-empty mapping or list")
        else:
            party_display: list[tuple[str, object]] = []
            _find_key_values(parties, "display", "trade.parties", party_display)
            for path, value in party_display:
                _require_display_in_text(value, truth_text, path, errors)
        related = truth.get("related_urls")
        if not isinstance(related, list) or not related:
            errors.append("trade truth[related_urls] must be a non-empty list")
        else:
            for i, url in enumerate(related):
                if not _is_test_url(url):
                    errors.append(
                        f"trade related_urls[{i}] is not a .test URL: {url!r}"
                    )
                elif url not in html and url not in full_visible:
                    errors.append(
                        f"trade related_urls[{i}] not present in HTML: {url!r}"
                    )

    elif domain == "content":
        if layout not in ("hub", "article"):
            errors.append(f"content layout must be hub/article, got {layout!r}")
        if meta.get("page_kind") != layout:
            errors.append(
                f"content meta[page_kind] must equal truth layout ({layout!r}), got {meta.get('page_kind')!r}"
            )
        if meta.get("page_type") != "article":
            errors.append("content meta[page_type] must be 'article'")
        if meta.get("pipeline_mode") != "content":
            errors.append("content meta[pipeline_mode] must be 'content'")
        if meta.get("pipeline_supported") is not False:
            errors.append("content meta[pipeline_supported] must be False")
        expected_id = "article-main" if layout == "article" else "article-list"
        if truth.get("truth_id") != expected_id:
            errors.append(
                f"content {layout} truth_id must be {expected_id!r}, got {truth.get('truth_id')!r}"
            )
        if layout == "article":
            for key in ("title", "dek", "author", "published_at"):
                value = truth.get(key)
                if not isinstance(value, str) or not value.strip():
                    errors.append(f"article truth[{key!r}] must be a non-empty string")
                elif value not in truth_text:
                    errors.append(
                        f"article truth[{key!r}] not found inside truth block: {value!r}"
                    )
            headings = truth.get("section_headings")
            if not isinstance(headings, list) or not headings:
                errors.append("article truth[section_headings] must be a non-empty list")
            else:
                seen_headings: set[str] = set()
                for i, heading in enumerate(headings):
                    if not isinstance(heading, str) or not heading.strip():
                        errors.append(
                            f"article section_headings[{i}] must be a non-empty string"
                        )
                        continue
                    if heading in seen_headings:
                        errors.append(
                            f"article section_headings has duplicate: {heading!r}"
                        )
                    seen_headings.add(heading)
                    if heading not in truth_text:
                        errors.append(
                            f"article section_headings[{i}] not found inside truth block: {heading!r}"
                        )
            _validate_must_include(
                truth.get("must_include"), truth_text, errors, "article.must_include"
            )
            _validate_must_exclude(
                truth.get("must_exclude"),
                full_visible,
                truth_text,
                errors,
                "article.must_exclude",
            )
        else:
            items = truth.get("items")
            if not isinstance(items, list) or not items:
                errors.append("hub truth[items] must be a non-empty list")
            else:
                for i, item in enumerate(items):
                    if not isinstance(item, dict):
                        errors.append(f"hub items[{i}] must be a mapping")
                        continue
                    for key in ("title", "url", "summary"):
                        if not isinstance(item.get(key), str) or not item[key].strip():
                            errors.append(
                                f"hub items[{i}][{key!r}] must be a non-empty string"
                            )
                    title = item.get("title")
                    summary = item.get("summary")
                    url = item.get("url")
                    if isinstance(title, str) and title.strip() and title not in truth_text:
                        errors.append(
                            f"hub items[{i}].title not in truth text: {title!r}"
                        )
                    if (
                        isinstance(summary, str)
                        and summary.strip()
                        and summary not in truth_text
                    ):
                        errors.append(
                            f"hub items[{i}].summary not in truth text: {summary!r}"
                        )
                    if isinstance(url, str) and url.strip():
                        absolute = urlparse(url).scheme in ("http", "https")
                        if absolute and not _is_test_url(url):
                            errors.append(
                                f"hub items[{i}].url is not a .test URL: {url!r}"
                            )
                        elif not absolute and not url.startswith("/"):
                            errors.append(
                                f"hub items[{i}].url is not absolute or root-relative: {url!r}"
                            )
                        if url not in html and url not in full_visible:
                            errors.append(
                                f"hub items[{i}].url not present in HTML: {url!r}"
                            )
            if "must_include" in truth:
                _validate_must_include(
                    truth.get("must_include"), truth_text, errors, "hub.must_include"
                )
            if "must_exclude" in truth:
                _validate_must_exclude(
                    truth.get("must_exclude"),
                    full_visible,
                    truth_text,
                    errors,
                    "hub.must_exclude",
                )


def validate_page(
    page_id: str,
    domain: str,
    url: str,
    meta: dict,
    truth: dict,
    html: str,
    *,
    html_tokens: int | None = None,
    visible_tokens: int | None = None,
) -> list[str]:
    """Validate one page's metadata, truth, HTML, and token thresholds."""
    errors: list[str] = []
    if not isinstance(page_id, str) or not PAGE_ID_RE.fullmatch(page_id):
        errors.append(f"invalid page_id: {page_id!r}")
    if domain not in KNOWN_DOMAINS:
        errors.append(f"unknown domain: {domain!r}")
    if not _is_test_url(url):
        errors.append(f"url must be a .test URL: {url!r}")
    if not isinstance(html, str) or not html:
        errors.append("html must be a non-empty string")
        html = html if isinstance(html, str) else ""

    if not isinstance(meta, dict):
        errors.append("meta must be a dict")
        meta = {}
    else:
        _validate_meta(meta, errors, "meta")

    if not isinstance(truth, dict):
        errors.append("truth must be a dict")
        truth = {}
    else:
        errors.extend(validate_yaml_safe(truth, "truth"))
        for key in REQUIRED_TRUTH_KEYS:
            if key not in truth:
                errors.append(f"truth missing required key {key!r}")
        if truth.get("page_id") != page_id:
            errors.append(
                f"truth[page_id] {truth.get('page_id')!r} != page_id {page_id!r}"
            )
        if truth.get("url") != url:
            errors.append(f"truth[url] {truth.get('url')!r} != url {url!r}")
        if truth.get("domain") != domain:
            errors.append(
                f"truth[domain] {truth.get('domain')!r} != domain {domain!r}"
            )
        if truth.get("truth_position") != "tail":
            errors.append(
                f"truth[truth_position] must be 'tail', got {truth.get('truth_position')!r}"
            )
        if truth.get("layout") not in LAYOUTS:
            errors.append(f"truth[layout] invalid: {truth.get('layout')!r}")
        for tkey, mkey in (
            ("lang", "lang"),
            ("page_type", "page_type"),
            ("title", "title"),
            ("pipeline_mode", "pipeline_mode"),
            ("pipeline_supported", "pipeline_supported"),
            ("truth_id", "truth_id"),
            ("tail_window_tokens", "tail_window_tokens"),
        ):
            if tkey in truth and mkey in meta and truth[tkey] != meta[mkey]:
                errors.append(
                    f"truth[{tkey!r}] {truth[tkey]!r} != meta[{mkey!r}] {meta[mkey]!r}"
                )

    if html_tokens is None:
        try:
            html_tokens = core.count_tokens(html)
        except Exception as exc:
            errors.append(f"raw token counting failed: {exc}")
            html_tokens = 0
    if visible_tokens is None:
        try:
            visible_tokens = core.count_tokens(core.visible_text(html))
        except Exception as exc:
            errors.append(f"visible token counting failed: {exc}")
            visible_tokens = 0
    if not isinstance(html_tokens, int) or html_tokens < core.MIN_HTML_TOKENS:
        errors.append(
            f"raw HTML tokens {html_tokens} below minimum {core.MIN_HTML_TOKENS}"
        )
    if not isinstance(visible_tokens, int) or visible_tokens < core.MIN_VISIBLE_TOKENS:
        errors.append(
            f"visible tokens {visible_tokens} below minimum {core.MIN_VISIBLE_TOKENS}"
        )

    truth_id = truth.get("truth_id")
    tw = truth.get("tail_window_tokens")
    truth_text = ""
    if not isinstance(truth_id, str) or not truth_id:
        errors.append("truth[truth_id] must be a non-empty string")
    else:
        if not _has_id_marker(html, truth_id):
            errors.append(f"truth_id marker id={truth_id!r} not found in HTML")
        else:
            truth_text = core.text_of_id(html, truth_id)
        if not isinstance(tw, int) or isinstance(tw, bool) or tw <= 0:
            errors.append("truth[tail_window_tokens] must be a positive integer")
        else:
            try:
                tail = core.tail_text(html, tw)
                if not _has_id_marker(tail, truth_id):
                    errors.append(
                        f"truth_id marker id={truth_id!r} is not inside tail_text(html, {tw})"
                    )
            except Exception as exc:
                errors.append(f"tail window check failed: {exc}")

    full_visible = core.visible_text(html)
    distractors = truth.get("distractors")
    valid_samples: list[str] = []
    if not isinstance(distractors, list) or len(distractors) < 3:
        errors.append("truth[distractors] must be a list of at least 3 objects")
    else:
        for i, item in enumerate(distractors):
            if not isinstance(item, dict):
                errors.append(f"truth[distractors][{i}] must be a mapping")
                continue
            kind = item.get("kind")
            sample = item.get("sample")
            if not isinstance(kind, str) or not kind.strip():
                errors.append(f"truth[distractors][{i}].kind must be a non-empty string")
            if not isinstance(sample, str) or not sample.strip():
                errors.append(
                    f"truth[distractors][{i}].sample must be a non-empty string"
                )
            else:
                valid_samples.append(sample)
    if valid_samples:
        if not any((s in html or s in full_visible) for s in valid_samples):
            errors.append("at least one distractor sample must occur in the HTML")
        layout = truth.get("layout")
        if layout in ("list", "dashboard", "detail"):
            if not any(
                (s in html or s in full_visible) and s not in truth_text
                for s in valid_samples
            ):
                errors.append(
                    f"layout {layout!r} needs at least one decoy distractor sample in HTML but not in truth block"
                )
    elif isinstance(distractors, list) and len(distractors) >= 3:
        errors.append("truth[distractors] has no usable sample strings")

    _validate_domain_specific(
        domain,
        truth.get("layout"),
        meta,
        truth,
        html,
        truth_text,
        full_visible,
        errors,
    )
    return errors


def _stats(values: list[int]) -> tuple[int, int | float, int]:
    if not values:
        return 0, 0, 0
    ordered = sorted(values)
    return ordered[0], statistics.median(ordered), ordered[-1]


def _fmt_stat(value) -> str:
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def _sorted_map(node: dict) -> dict:
    if "url" in node and "page_type" in node and "layout" in node:
        return node
    return {key: _sorted_map(node[key]) for key in sorted(node)}


def _expected_site_map(entries: list[dict]) -> dict:
    site_map: dict = {}
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        meta = entry.get("meta") if isinstance(entry.get("meta"), dict) else {}
        domain = entry.get("domain")
        operator = meta.get("operator")
        site = meta.get("site")
        category = meta.get("category")
        page_kind = meta.get("page_kind")
        if not all(
            isinstance(v, str) and v
            for v in (domain, operator, site, category, page_kind)
        ):
            continue
        bucket = (
            site_map.setdefault(domain, {})
            .setdefault(operator, {})
            .setdefault(site, {})
            .setdefault(category, {})
        )
        bucket[page_kind] = {
            "url": entry.get("url"),
            "page_type": meta.get("page_type"),
            "layout": entry.get("layout"),
        }
    return _sorted_map(site_map)


def _check_coverage(
    entries: list[dict],
    profile: str,
    expected_domains: list[str],
    errors: list[str],
) -> None:
    def mget(entry: dict, key: str):
        meta = entry.get("meta")
        return meta.get(key) if isinstance(meta, dict) else None

    by_domain: dict[str, list[dict]] = {d: [] for d in expected_domains}
    for entry in entries:
        domain = entry.get("domain")
        if domain in by_domain:
            by_domain[domain].append(entry)
    for domain in expected_domains:
        if not by_domain[domain]:
            errors.append(f"coverage: no pages found for domain {domain!r}")

    if "commerce" in by_domain and by_domain["commerce"]:
        pages = by_domain["commerce"]
        ops = {mget(e, "operator") for e in pages if isinstance(mget(e, "operator"), str)}
        sites = {mget(e, "site") for e in pages if isinstance(mget(e, "site"), str)}
        cats = {mget(e, "category") for e in pages if isinstance(mget(e, "category"), str)}
        kinds = {mget(e, "page_kind") for e in pages if isinstance(mget(e, "page_kind"), str)}
        types = Counter(mget(e, "page_type") for e in pages)
        themes = {mget(e, "theme") for e in pages if isinstance(mget(e, "theme"), str)}
        langs = {mget(e, "lang") for e in pages if isinstance(mget(e, "lang"), str)}
        if profile == "full":
            if len(pages) < 36:
                errors.append(f"coverage: commerce has {len(pages)} pages, need >= 36")
            if len(ops) < 2:
                errors.append(f"coverage: commerce has {len(ops)} operators, need >= 2")
            if len(sites) < 4:
                errors.append(f"coverage: commerce has {len(sites)} shops, need >= 4")
            if len(cats) < 3:
                errors.append(f"coverage: commerce has {len(cats)} categories, need >= 3")
            site_cats = {
                (mget(e, "site"), mget(e, "category"))
                for e in pages
                if isinstance(mget(e, "site"), str)
                and isinstance(mget(e, "category"), str)
            }
            if len(site_cats) < 12:
                errors.append(
                    f"coverage: commerce has {len(site_cats)} shop/category combinations, need >= 12"
                )
            for site in sorted(sites):
                count = len(
                    {
                        mget(e, "category")
                        for e in pages
                        if mget(e, "site") == site
                        and isinstance(mget(e, "category"), str)
                    }
                )
                if count < 3:
                    errors.append(
                        f"coverage: commerce shop {site!r} has {count} categories, need >= 3"
                    )
            if not {"dashboard", "list", "detail"} <= kinds:
                errors.append(
                    "coverage: commerce must include dashboard, list, and detail page kinds"
                )
            for page_type in sorted(COMMERCE_PAGE_TYPES):
                if types[page_type] < 2:
                    errors.append(
                        f"coverage: commerce page_type {page_type!r} has {types[page_type]} pages, need >= 2"
                    )
            if not COMMERCE_THEMES <= themes:
                missing = sorted(COMMERCE_THEMES - themes)
                errors.append(f"coverage: commerce missing themes: {', '.join(missing)}")
            if not {"ko", "en"} <= langs:
                errors.append("coverage: commerce must include both ko and en languages")
        else:
            if len(pages) < 3:
                errors.append(f"coverage: smoke commerce has {len(pages)} pages, need >= 3")
            if len(ops) < 1:
                errors.append("coverage: smoke commerce needs >= 1 operator")
            if len(sites) < 1:
                errors.append("coverage: smoke commerce needs >= 1 shop")
            if len(cats) < 1:
                errors.append("coverage: smoke commerce needs >= 1 category")
            if not {"dashboard", "list", "detail"} <= kinds:
                errors.append(
                    "coverage: smoke commerce must include dashboard, list, and detail page kinds"
                )
            if not types:
                errors.append("coverage: smoke commerce needs >= 1 page type")
            if not themes:
                errors.append("coverage: smoke commerce needs >= 1 theme")

    if "trade" in by_domain and by_domain["trade"]:
        pages = by_domain["trade"]
        ops = {mget(e, "operator") for e in pages if isinstance(mget(e, "operator"), str)}
        codes = {
            mget(e, "page_type")
            for e in pages
            if isinstance(mget(e, "page_type"), str)
        }
        if profile == "full":
            if len(pages) < 18:
                errors.append(f"coverage: trade has {len(pages)} pages, need >= 18")
            if len(ops) < 3:
                errors.append(f"coverage: trade has {len(ops)} operators/lanes, need >= 3")
            missing_codes = TRADE_DOC_CODE_SET - codes
            if missing_codes:
                errors.append(
                    "coverage: trade missing document codes: "
                    + ", ".join(sorted(missing_codes))
                )
            codes_by_op: dict[str, set[str]] = {}
            for entry in pages:
                op = mget(entry, "operator")
                code = mget(entry, "page_type")
                if isinstance(op, str) and isinstance(code, str):
                    codes_by_op.setdefault(op, set()).add(code)
            for op in sorted(ops):
                missing = TRADE_DOC_CODE_SET - codes_by_op.get(op, set())
                if missing:
                    errors.append(
                        f"coverage: trade operator {op!r} missing document codes: "
                        + ", ".join(sorted(missing))
                    )
        else:
            if len(pages) < 3:
                errors.append(f"coverage: smoke trade has {len(pages)} pages, need >= 3")
            if len(ops) < 1:
                errors.append("coverage: smoke trade needs >= 1 operator/lane")
            if not {"CI", "PL", "BL"} <= codes:
                errors.append(
                    "coverage: smoke trade must include document codes CI, PL, and BL"
                )

    if "logistics" in by_domain and by_domain["logistics"]:
        pages = by_domain["logistics"]
        ops = {mget(e, "operator") for e in pages if isinstance(mget(e, "operator"), str)}
        cats = {mget(e, "category") for e in pages if isinstance(mget(e, "category"), str)}
        kinds = {mget(e, "page_kind") for e in pages if isinstance(mget(e, "page_kind"), str)}
        types = {
            mget(e, "page_type") for e in pages if isinstance(mget(e, "page_type"), str)
        }
        themes = {mget(e, "theme") for e in pages if isinstance(mget(e, "theme"), str)}
        if profile == "full":
            if len(pages) < 12:
                errors.append(
                    f"coverage: logistics has {len(pages)} pages, need >= 12"
                )
            if len(ops) < 2:
                errors.append(
                    f"coverage: logistics has {len(ops)} operators, need >= 2"
                )
            if not LOGISTICS_CATEGORIES <= cats:
                errors.append("coverage: logistics must include inbound and inventory categories")
            if not {"dashboard", "list", "detail"} <= kinds:
                errors.append(
                    "coverage: logistics must include dashboard, list, and detail page kinds"
                )
            if not {"tracking", "goods"} <= types:
                errors.append("coverage: logistics must include tracking and goods page types")
            if len(themes) < 4:
                errors.append(
                    f"coverage: logistics has {len(themes)} themes, need >= 4 distinct themes"
                )
            combos = {
                (mget(e, "operator"), mget(e, "category"), mget(e, "page_kind"))
                for e in pages
            }
            if len(combos) < 12:
                errors.append(
                    f"coverage: logistics has {len(combos)} operator/category/kind combinations, need >= 12"
                )
        else:
            if len(pages) < 3:
                errors.append(
                    f"coverage: smoke logistics has {len(pages)} pages, need >= 3"
                )
            if len(ops) < 1:
                errors.append("coverage: smoke logistics needs >= 1 operator")
            if len(cats) < 1:
                errors.append("coverage: smoke logistics needs >= 1 category")
            if not {"dashboard", "list", "detail"} <= kinds:
                errors.append(
                    "coverage: smoke logistics must include dashboard, list, and detail page kinds"
                )
            if not types:
                errors.append("coverage: smoke logistics needs >= 1 page type")
            if not themes:
                errors.append("coverage: smoke logistics needs >= 1 theme")

    if "content" in by_domain and by_domain["content"]:
        pages = by_domain["content"]
        sites = {mget(e, "site") for e in pages if isinstance(mget(e, "site"), str)}
        ops = {mget(e, "operator") for e in pages if isinstance(mget(e, "operator"), str)}
        publishers = sites or ops
        cats = {mget(e, "category") for e in pages if isinstance(mget(e, "category"), str)}
        kinds = {mget(e, "page_kind") for e in pages if isinstance(mget(e, "page_kind"), str)}
        layouts = {
            e.get("layout") for e in pages if isinstance(e.get("layout"), str)
        }
        if profile == "full":
            if len(pages) < 12:
                errors.append(f"coverage: content has {len(pages)} pages, need >= 12")
            if len(publishers) < 2:
                errors.append(
                    f"coverage: content has {len(publishers)} publishers, need >= 2"
                )
            missing_cats = CONTENT_CATEGORIES - cats
            if missing_cats:
                errors.append(
                    "coverage: content missing categories: "
                    + ", ".join(sorted(missing_cats))
                )
            if not {"hub", "article"} <= kinds:
                errors.append("coverage: content must include hub and article page kinds")
            if not {"hub", "article"} <= layouts:
                errors.append("coverage: content must include hub and article layouts")
            combos = {
                (mget(e, "site"), mget(e, "category"), mget(e, "page_kind"))
                for e in pages
            }
            if len(combos) < 12:
                errors.append(
                    f"coverage: content has {len(combos)} publisher/category/kind combinations, need >= 12"
                )
        else:
            if len(pages) < 2:
                errors.append(
                    f"coverage: smoke content has {len(pages)} pages, need >= 2"
                )
            if len(publishers) < 1:
                errors.append("coverage: smoke content needs >= 1 publisher")
            if len(cats) < 1:
                errors.append("coverage: smoke content needs >= 1 category")
            if not {"hub", "article"} <= kinds:
                errors.append("coverage: smoke content must include hub and article page kinds")
            if not {"hub", "article"} <= layouts:
                errors.append(
                    "coverage: smoke content must include hub and article layouts"
                )


def validate_outputs(
    root: Path, profile: str, domains: list[str] | None = None
) -> tuple[list[str], dict]:
    """Validate an output directory; returns (errors, report)."""
    errors: list[str] = []
    report: dict = {
        "profile": profile,
        "page_count": 0,
        "by_domain": {},
        "by_kind": {},
        "by_layout": {},
        "raw": (0, 0, 0),
        "visible": (0, 0, 0),
    }
    root = Path(root)
    manifest_path = root / "manifest.yaml"
    if not manifest_path.is_file():
        return [f"manifest not found: {manifest_path}"], report
    try:
        manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return [f"cannot parse manifest.yaml: {exc}"], report
    if not isinstance(manifest, dict):
        return ["manifest.yaml must contain a mapping"], report
    if manifest.get("profile") != profile:
        errors.append(
            f"manifest profile {manifest.get('profile')!r} != requested profile {profile!r}"
        )
    entries = manifest.get("pages")
    if not isinstance(entries, list) or not entries:
        return errors + ["manifest pages must be a non-empty list"], report
    manifest_urls = {
        e.get("url")
        for e in entries
        if isinstance(e, dict) and isinstance(e.get("url"), str)
    }
    if "page_count" in manifest and manifest.get("page_count") != len(entries):
        errors.append(
            f"manifest page_count {manifest.get('page_count')!r} != listed pages {len(entries)}"
        )

    requested = [str(d).strip() for d in (domains or []) if str(d).strip()]
    requested = list(dict.fromkeys(requested))
    for name in requested:
        if name not in KNOWN_DOMAINS:
            errors.append(f"unknown requested domain: {name!r}")
    expected_domains = requested if requested else list(KNOWN_DOMAINS)

    seen_ids: dict[str, int] = {}
    seen_urls: dict[str, str] = {}
    file_cache: dict[str, dict] = {}
    selected_entries: list[dict] = []
    actual_counts: dict[str, tuple[int, int]] = {}

    for idx, entry in enumerate(entries):
        if not isinstance(entry, dict):
            errors.append(f"manifest pages[{idx}] must be a mapping")
            continue
        pid = entry.get("page_id")
        label = pid if isinstance(pid, str) else f"pages[{idx}]"
        if not isinstance(pid, str) or not PAGE_ID_RE.fullmatch(pid):
            errors.append(f"[{label}] invalid page_id: {pid!r}")
        else:
            if pid in seen_ids:
                errors.append(f"[{label}] duplicate page_id in manifest")
            seen_ids[pid] = idx
        domain = entry.get("domain")
        if domain not in KNOWN_DOMAINS:
            errors.append(f"[{label}] unknown domain: {domain!r}")
        url = entry.get("url")
        if not _is_test_url(url):
            errors.append(f"[{label}] url must be a .test URL: {url!r}")
        else:
            if url in seen_urls:
                errors.append(
                    f"[{label}] duplicate URL {url!r} (also {seen_urls[url]!r})"
                )
            seen_urls[url] = str(pid)
        meta = entry.get("meta")
        if not isinstance(meta, dict):
            errors.append(f"[{label}] manifest meta must be a mapping")
        if entry.get("layout") not in LAYOUTS:
            errors.append(f"[{label}] manifest layout invalid: {entry.get('layout')!r}")
        if isinstance(pid, str):
            expected_html_path = f"output_html/{pid}.html"
            expected_truth_path = f"input_yamls/{pid}.yaml"
            if entry.get("html_path") != expected_html_path:
                errors.append(
                    f"[{label}] html_path must be {expected_html_path!r}, got {entry.get('html_path')!r}"
                )
            if entry.get("truth_path") != expected_truth_path:
                errors.append(
                    f"[{label}] truth_path must be {expected_truth_path!r}, got {entry.get('truth_path')!r}"
                )

        if not requested or domain in expected_domains:
            selected_entries.append(entry)

        cached: dict = {"html_bytes": None, "truth_bytes": None}
        html_path = entry.get("html_path")
        truth_path = entry.get("truth_path")
        if isinstance(html_path, str):
            hp = root / html_path
            if not hp.is_file():
                errors.append(f"[{label}] missing HTML file: {html_path}")
            else:
                try:
                    data = hp.read_bytes()
                    cached["html_bytes"] = data
                    sha = hashlib.sha256(data).hexdigest()
                    if entry.get("html_sha256") != sha:
                        errors.append(
                            f"[{label}] html_sha256 mismatch (manifest {entry.get('html_sha256')!r}, actual {sha})"
                        )
                    if entry.get("html_bytes") != len(data):
                        errors.append(
                            f"[{label}] html_bytes mismatch (manifest {entry.get('html_bytes')!r}, actual {len(data)})"
                        )
                except OSError as exc:
                    errors.append(f"[{label}] cannot read HTML file: {exc}")
        if isinstance(truth_path, str):
            tp = root / truth_path
            if not tp.is_file():
                errors.append(f"[{label}] missing truth YAML: {truth_path}")
            else:
                try:
                    data = tp.read_bytes()
                    cached["truth_bytes"] = data
                    sha = hashlib.sha256(data).hexdigest()
                    if entry.get("truth_sha256") != sha:
                        errors.append(
                            f"[{label}] truth_sha256 mismatch (manifest {entry.get('truth_sha256')!r}, actual {sha})"
                        )
                except OSError as exc:
                    errors.append(f"[{label}] cannot read truth YAML: {exc}")
        if isinstance(pid, str):
            file_cache[pid] = cached

    for entry in entries:
        if not isinstance(entry, dict):
            continue
        pid = entry.get("page_id")
        label = pid if isinstance(pid, str) else "?"
        cached = file_cache.get(pid, {})
        html_bytes = cached.get("html_bytes")
        truth_bytes = cached.get("truth_bytes")
        meta = entry.get("meta") if isinstance(entry.get("meta"), dict) else {}
        if html_bytes is None or truth_bytes is None:
            # The missing-file error was already recorded above; still validate
            # metadata/truth schema if the files are readable.
            if isinstance(entry.get("meta"), dict):
                _validate_meta(entry["meta"], errors, f"[{label}] meta")
            continue
        try:
            html = html_bytes.decode("utf-8")
        except UnicodeDecodeError as exc:
            errors.append(f"[{label}] HTML is not valid UTF-8: {exc}")
            continue
        try:
            truth = yaml.safe_load(truth_bytes.decode("utf-8"))
        except Exception as exc:
            errors.append(f"[{label}] cannot parse truth YAML: {exc}")
            continue
        if (
            profile == "full"
            and entry.get("domain") == "trade"
            and isinstance(truth, dict)
        ):
            related = truth.get("related_urls")
            if isinstance(related, list):
                for i, url in enumerate(related):
                    if url not in manifest_urls:
                        errors.append(
                            f"[{label}] related_urls[{i}] does not resolve to a "
                            f"manifest page: {url!r}"
                        )
        try:
            actual_raw = core.count_tokens(html)
            actual_vis = core.count_tokens(core.visible_text(html))
        except Exception as exc:
            errors.append(f"[{label}] token counting failed: {exc}")
            continue
        actual_counts[str(pid)] = (actual_raw, actual_vis)
        if entry.get("html_tokens") != actual_raw:
            errors.append(
                f"[{label}] html_tokens mismatch (manifest {entry.get('html_tokens')!r}, actual {actual_raw})"
            )
        if entry.get("visible_tokens") != actual_vis:
            errors.append(
                f"[{label}] visible_tokens mismatch (manifest {entry.get('visible_tokens')!r}, actual {actual_vis})"
            )
        page_errors = validate_page(
            pid,
            entry.get("domain"),
            entry.get("url"),
            meta,
            truth,
            html,
            html_tokens=actual_raw,
            visible_tokens=actual_vis,
        )
        errors.extend(f"[{label}] {msg}" for msg in page_errors)
        if isinstance(truth, dict) and entry.get("layout") != truth.get("layout"):
            errors.append(
                f"[{label}] manifest layout {entry.get('layout')!r} != truth layout {truth.get('layout')!r}"
            )

    _check_coverage(selected_entries, profile, expected_domains, errors)

    site_map_path = root / "site_map.yaml"
    if not site_map_path.is_file():
        errors.append(f"site_map.yaml not found: {site_map_path}")
    else:
        try:
            actual_site_map = yaml.safe_load(site_map_path.read_text(encoding="utf-8"))
        except Exception as exc:
            errors.append(f"cannot parse site_map.yaml: {exc}")
            actual_site_map = None
        if actual_site_map is not None:
            expected_site_map = _expected_site_map(entries)
            if actual_site_map != expected_site_map:
                errors.append(
                    "site_map.yaml is inconsistent with manifest.yaml"
                )

    plan_path = root / "plans" / "app_plan.jsonl"
    if not plan_path.is_file():
        errors.append(f"plans/app_plan.jsonl not found: {plan_path}")
    else:
        try:
            actual_plan = []
            for lineno, line in enumerate(
                plan_path.read_text(encoding="utf-8").splitlines(), 1
            ):
                if not line.strip():
                    continue
                actual_plan.append(json.loads(line))
        except Exception as exc:
            errors.append(f"cannot parse plans/app_plan.jsonl: {exc}")
            actual_plan = None
        if actual_plan is not None:
            expected_plan = []
            for entry in sorted(
                (e for e in entries if isinstance(e, dict)),
                key=lambda e: str(e.get("page_id", "")),
            ):
                meta = entry.get("meta") if isinstance(entry.get("meta"), dict) else {}
                if meta.get("pipeline_supported") is True:
                    expected_plan.append(
                        {
                            "id": entry.get("page_id"),
                            "kind": "html",
                            "url": entry.get("url"),
                            "mode": meta.get("pipeline_mode"),
                            "path": (
                                root.resolve() / str(entry.get("html_path", ""))
                            ).as_posix(),
                        }
                    )
            if actual_plan != expected_plan:
                errors.append(
                    f"plans/app_plan.jsonl is inconsistent with manifest.yaml "
                    f"(actual {len(actual_plan)} entries, expected {len(expected_plan)})"
                )

    report_path = root / "REPORT.md"
    if not report_path.is_file():
        errors.append(f"REPORT.md not found: {report_path}")
    else:
        try:
            report_text = report_path.read_text(encoding="utf-8")
            if core.TOKENIZER_REL not in report_text:
                errors.append("REPORT.md does not mention the tokenizer path")
        except Exception as exc:
            errors.append(f"cannot read REPORT.md: {exc}")

    def mget(entry: dict, key: str):
        meta = entry.get("meta")
        return meta.get(key) if isinstance(meta, dict) else None

    report["page_count"] = len(selected_entries)
    report["by_domain"] = dict(
        sorted(Counter(str(e.get("domain")) for e in selected_entries).items())
    )
    report["by_kind"] = dict(
        sorted(Counter(str(mget(e, "page_kind")) for e in selected_entries).items())
    )
    report["by_layout"] = dict(
        sorted(Counter(str(e.get("layout")) for e in selected_entries).items())
    )
    selected_ids = {
        str(e.get("page_id"))
        for e in selected_entries
        if isinstance(e.get("page_id"), str)
    }
    if requested:
        counted = [v for k, v in actual_counts.items() if k in selected_ids]
    else:
        counted = list(actual_counts.values())
    raw_values = [v[0] for v in counted]
    vis_values = [v[1] for v in counted]
    report["raw"] = _stats(raw_values)
    report["visible"] = _stats(vis_values)
    return errors, report


def main(argv: list[str] | None = None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--profile", choices=["full", "smoke"], required=True)
    parser.add_argument("--domains", default="")
    args = parser.parse_args(argv)
    domains = [part.strip() for part in args.domains.split(",") if part.strip()]
    try:
        errors, report = validate_outputs(args.root, args.profile, domains or None)
    except Exception as exc:
        print(f"FAIL: validator crashed: {exc}")
        return 1
    raw_min, raw_med, raw_max = report["raw"]
    vis_min, vis_med, vis_max = report["visible"]
    if errors:
        print(f"FAIL: {len(errors)} validation error(s)")
        for err in errors:
            print(f"  - {err}")
    else:
        print(
            f"PASS: {report['page_count']} page(s) validated "
            f"(profile={args.profile}, domains={','.join(domains) or 'all'})"
        )
    print(f"  domains: {report['by_domain']}")
    print(f"  page_kinds: {report['by_kind']}")
    print(f"  layouts: {report['by_layout']}")
    print(
        f"  raw tokens: min={raw_min} median={_fmt_stat(raw_med)} max={raw_max}"
    )
    print(
        f"  visible tokens: min={vis_min} median={_fmt_stat(vis_med)} max={vis_max}"
    )
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
