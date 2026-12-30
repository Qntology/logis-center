"""Core utilities for the longform synthetic HTML suite.

Public API follows ``SyntheticData/longform/SPEC.md`` §4.  The module is
deterministic and uses only the Python standard library, PyYAML and tokenizers.
"""
from __future__ import annotations

import hashlib
import html as _html
import importlib
import json
import re
import statistics
import sys
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path
from typing import Callable

import yaml
from tokenizers import Tokenizer

FILL_MARKER = "<!--LONGFORM-FILL-->"
MIN_HTML_TOKENS = 80_000
TARGET_HTML_TOKENS = 84_000
MIN_VISIBLE_TOKENS = 50_000
TOKENIZER_REL = "apps/desktop/models/Qwen3-0.6B-Instruct-gguf/tokenizer.json"

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
TOKENIZER_PATH = REPO_ROOT / TOKENIZER_REL
DOMAINS_DIR = HERE / "domains"

if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

PAGE_ID_RE = re.compile(r"^[a-z0-9][a-z0-9._-]*$")

SKIP_TEXT_TAGS = frozenset(
    {"script", "style", "noscript", "iframe", "svg", "head", "title", "template"}
)
VOID_TAGS = frozenset(
    {
        "area",
        "base",
        "br",
        "col",
        "embed",
        "hr",
        "img",
        "input",
        "link",
        "meta",
        "param",
        "source",
        "track",
        "wbr",
    }
)


class StableRNG:
    """Deterministic SplitMix64 generator seeded through SHA-256.

    The construction does not use Python's global random state or salted
    ``hash()``, so output is stable across processes and Python versions.
    """

    _MASK = (1 << 64) - 1
    _GAMMA = 0x9E3779B97F4A7C15
    _MUL1 = 0xBF58476D1CE4E5B9
    _MUL2 = 0x94D049BB133111EB

    def __init__(self, seed: str | int):
        material = f"{type(seed).__name__}:{seed}".encode("utf-8")
        digest = hashlib.sha256(material).digest()
        self._state = int.from_bytes(digest[:8], "big")

    def _next_u64(self) -> int:
        self._state = (self._state + self._GAMMA) & self._MASK
        z = self._state
        z = ((z ^ (z >> 30)) * self._MUL1) & self._MASK
        z = ((z ^ (z >> 27)) * self._MUL2) & self._MASK
        z ^= z >> 31
        return z & self._MASK

    def _below(self, n: int) -> int:
        if n <= 0:
            raise ValueError("upper bound must be positive")
        limit = ((1 << 64) // n) * n
        while True:
            value = self._next_u64()
            if value < limit:
                return value % n

    def randint(self, a: int, b: int) -> int:
        if b < a:
            raise ValueError(f"empty range for randint({a}, {b})")
        return a + self._below(b - a + 1)

    def choice(self, seq):
        if len(seq) == 0:
            raise IndexError("cannot choose from an empty sequence")
        return seq[self._below(len(seq))]

    def sample(self, seq, k: int) -> list:
        items = list(seq)
        if k < 0 or k > len(items):
            raise ValueError(f"sample size {k} out of range for {len(items)} items")
        for i in range(k):
            j = i + self._below(len(items) - i)
            items[i], items[j] = items[j], items[i]
        return items[:k]

    def shuffle(self, seq: list) -> None:
        for i in range(len(seq) - 1, 0, -1):
            j = self._below(i + 1)
            seq[i], seq[j] = seq[j], seq[i]

    def token(self, n: int = 8) -> str:
        if n < 0:
            raise ValueError("token length must be non-negative")
        out = bytearray()
        while len(out) < n:
            out.extend(self._next_u64().to_bytes(8, "big"))
        return bytes(out[:n]).hex()

    def uuid(self) -> str:
        raw = bytearray()
        while len(raw) < 16:
            raw.extend(self._next_u64().to_bytes(8, "big"))
        raw[6] = (raw[6] & 0x0F) | 0x40
        raw[8] = (raw[8] & 0x3F) | 0x80
        h = raw.hex()
        return f"{h[0:8]}-{h[8:12]}-{h[12:16]}-{h[16:20]}-{h[20:32]}"

    def chance(self, p: float) -> bool:
        if p <= 0:
            return False
        if p >= 1:
            return True
        return self._next_u64() < int(p * (1 << 64))


def esc(value) -> str:
    return _html.escape(str(value), quote=True)


_TOKENIZER: Tokenizer | None = None


def _get_tokenizer() -> Tokenizer:
    global _TOKENIZER
    if _TOKENIZER is None:
        if not TOKENIZER_PATH.is_file():
            raise FileNotFoundError(f"Qwen3 tokenizer not found: {TOKENIZER_PATH}")
        _TOKENIZER = Tokenizer.from_file(str(TOKENIZER_PATH))
    return _TOKENIZER


def count_tokens(text: str) -> int:
    return len(_get_tokenizer().encode(text, add_special_tokens=False).ids)


def _collapse_parts(parts: list[str]) -> str:
    return " ".join(" ".join(parts).split())


class _VisibleTextParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip_counts: dict[str, int] = {}
        self._skip_total = 0
        self._parts: list[str] = []

    def handle_starttag(self, tag, attrs):
        name = tag.lower()
        if name in SKIP_TEXT_TAGS:
            self._skip_counts[name] = self._skip_counts.get(name, 0) + 1
            self._skip_total += 1

    def handle_startendtag(self, tag, attrs):
        return

    def handle_endtag(self, tag):
        name = tag.lower()
        if name in SKIP_TEXT_TAGS and self._skip_counts.get(name, 0) > 0:
            self._skip_counts[name] -= 1
            self._skip_total -= 1

    def handle_data(self, data):
        if self._skip_total == 0 and data:
            self._parts.append(data)


def visible_text(html: str) -> str:
    parser = _VisibleTextParser()
    parser.feed(html)
    parser.close()
    return _collapse_parts(parser._parts)


class _IdTextParser(HTMLParser):
    def __init__(self, element_id: str) -> None:
        super().__init__(convert_charrefs=True)
        self._target_id = element_id
        self._started = False
        self._done = False
        self._stack: list[str] = []
        self._skip_counts: dict[str, int] = {}
        self._skip_total = 0
        self._parts: list[str] = []

    @staticmethod
    def _has_id(attrs, wanted: str) -> bool:
        for key, value in attrs:
            if key.lower() == "id" and value == wanted:
                return True
        return False

    def handle_starttag(self, tag, attrs):
        name = tag.lower()
        if not self._started:
            if not self._done and self._has_id(attrs, self._target_id):
                self._started = True
                if name not in VOID_TAGS:
                    self._stack.append(name)
                else:
                    self._done = True
                    self._started = False
            return
        if name in SKIP_TEXT_TAGS:
            self._skip_counts[name] = self._skip_counts.get(name, 0) + 1
            self._skip_total += 1
        if name not in VOID_TAGS:
            self._stack.append(name)

    def handle_startendtag(self, tag, attrs):
        if not self._started and not self._done:
            if self._has_id(attrs, self._target_id):
                self._done = True

    def handle_endtag(self, tag):
        name = tag.lower()
        if not self._started:
            return
        if name in SKIP_TEXT_TAGS and self._skip_counts.get(name, 0) > 0:
            self._skip_counts[name] -= 1
            self._skip_total -= 1
        if self._stack:
            if self._stack[-1] == name:
                self._stack.pop()
            elif name in self._stack:
                idx = len(self._stack) - 1 - self._stack[::-1].index(name)
                del self._stack[idx:]
        if not self._stack:
            self._started = False
            self._done = True

    def handle_data(self, data):
        if self._started and self._skip_total == 0 and data:
            self._parts.append(data)


def text_of_id(html: str, element_id: str) -> str:
    parser = _IdTextParser(str(element_id))
    parser.feed(html)
    parser.close()
    return _collapse_parts(parser._parts)


def tail_text(html: str, tokens: int) -> str:
    if tokens <= 0:
        return ""
    encoding = _get_tokenizer().encode(html, add_special_tokens=False)
    count = len(encoding.ids)
    if count <= tokens:
        return html
    start = encoding.offsets[count - tokens][0]
    return html[start:]


def grow_html(
    html: str,
    make_block: Callable[[int], str],
    target_tokens: int = TARGET_HTML_TOKENS,
    min_visible_tokens: int = MIN_VISIBLE_TOKENS,
    max_blocks: int = 300,
) -> str:
    marker_count = html.count(FILL_MARKER)
    if marker_count != 1:
        raise ValueError(
            f"grow_html requires exactly one {FILL_MARKER!r} marker, found {marker_count}"
        )
    if max_blocks < 0:
        raise ValueError("max_blocks must be non-negative")
    prefix, suffix = html.split(FILL_MARKER)
    blocks: list[str] = []
    last_raw = 0
    last_visible = 0
    for index in range(max_blocks):
        block = make_block(index)
        if not isinstance(block, str) or not block.strip():
            raise ValueError(f"make_block({index}) must return non-empty HTML")
        blocks.append(block)
        candidate = prefix + "".join(blocks) + suffix
        last_raw = count_tokens(candidate)
        if last_raw >= target_tokens:
            last_visible = count_tokens(visible_text(candidate))
            if last_visible >= min_visible_tokens:
                return candidate
    raise RuntimeError(
        "grow_html could not reach targets within "
        f"{max_blocks} blocks (raw={last_raw}/{target_tokens}, "
        f"visible={last_visible}/{min_visible_tokens})"
    )


@dataclass
class Page:
    page_id: str
    domain: str
    url: str
    html: str
    truth: dict
    meta: dict


class _NoAliasSafeDumper(yaml.SafeDumper):
    def ignore_aliases(self, data):
        return True


def _yaml_dump_bytes(value) -> bytes:
    text = yaml.dump(
        value,
        Dumper=_NoAliasSafeDumper,
        allow_unicode=True,
        sort_keys=False,
        default_flow_style=False,
        width=1000,
    )
    return text.encode("utf-8")


def _discover_domain_modules() -> list[str]:
    if not DOMAINS_DIR.is_dir():
        return []
    names = []
    for path in sorted(DOMAINS_DIR.glob("*.py")):
        if path.stem == "__init__":
            continue
        names.append(path.stem)
    return names


def load_pages(profile: str, domains: list[str] | None = None) -> list[Page]:
    if profile not in ("full", "smoke"):
        raise ValueError(f"unknown profile: {profile!r} (expected 'full' or 'smoke')")
    discovered = _discover_domain_modules()
    if isinstance(domains, str):
        requested = [part.strip() for part in domains.split(",") if part.strip()]
    elif domains is None:
        requested = []
    else:
        requested = [str(part).strip() for part in domains if str(part).strip()]
    # Remove duplicates while preserving order.
    requested = list(dict.fromkeys(requested))

    if requested:
        selected: list[str] = []
        missing: list[str] = []
        for name in requested:
            if name in discovered:
                selected.append(name)
            else:
                missing.append(name)
        if missing:
            if profile == "full":
                raise FileNotFoundError(
                    "missing requested domain module(s): " + ", ".join(missing)
                )
            # Smoke runs may explicitly filter to the available subset.
    else:
        if profile == "full":
            required = ["commerce", "trade", "logistics", "content"]
            missing = [name for name in required if name not in discovered]
            if missing:
                raise FileNotFoundError(
                    "missing required domain module(s) for full profile: "
                    + ", ".join(missing)
                )
        selected = discovered

    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))
    importlib.invalidate_caches()

    pages: list[Page] = []
    for name in selected:
        module = importlib.import_module(f"domains.{name}")
        builder = getattr(module, "build_pages", None)
        if not callable(builder):
            raise AttributeError(
                f"domain module 'domains.{name}' has no callable build_pages(profile)"
            )
        built = builder(profile)
        if built is None:
            continue
        if not isinstance(built, (list, tuple)):
            raise TypeError(
                f"domains.{name}.build_pages() must return a list of Page objects"
            )
        for item in built:
            if not isinstance(item, Page):
                raise TypeError(
                    f"domains.{name}.build_pages() returned non-Page object: {type(item).__name__}"
                )
            pages.append(item)

    pages.sort(key=lambda page: page.page_id)
    seen_ids: dict[str, str] = {}
    seen_urls: dict[str, str] = {}
    for page in pages:
        if page.page_id in seen_ids:
            raise ValueError(
                f"duplicate page_id {page.page_id!r} in {seen_ids[page.page_id]} and {page.domain}"
            )
        seen_ids[page.page_id] = page.domain
        if page.url in seen_urls:
            raise ValueError(
                f"duplicate URL {page.url!r} for pages {seen_urls[page.url]!r} and {page.page_id!r}"
            )
        seen_urls[page.url] = page.page_id
    return pages


def _build_site_map(pages: list[Page]) -> dict:
    site_map: dict = {}
    for page in sorted(pages, key=lambda p: p.page_id):
        meta = page.meta if isinstance(page.meta, dict) else {}
        domain = page.domain
        operator = meta.get("operator")
        site = meta.get("site")
        category = meta.get("category")
        page_kind = meta.get("page_kind")
        if not all(isinstance(v, str) and v for v in (domain, operator, site, category, page_kind)):
            raise ValueError(f"page {page.page_id!r} has invalid site_map key fields")
        bucket = (
            site_map.setdefault(domain, {})
            .setdefault(operator, {})
            .setdefault(site, {})
            .setdefault(category, {})
        )
        if page_kind in bucket:
            raise ValueError(
                f"duplicate site_map leaf for {domain}/{operator}/{site}/{category}/{page_kind}"
            )
        bucket[page_kind] = {
            "url": page.url,
            "page_type": meta.get("page_type"),
            "layout": page.truth.get("layout") if isinstance(page.truth, dict) else None,
        }

    def sort_nested(node: dict) -> dict:
        if "url" in node and "page_type" in node and "layout" in node:
            return node
        return {key: sort_nested(node[key]) for key in sorted(node)}

    return sort_nested(site_map)


def _stats(values: list[int]) -> tuple[int, int | float, int]:
    if not values:
        return 0, 0, 0
    ordered = sorted(values)
    return ordered[0], statistics.median(ordered), ordered[-1]


def _fmt_stat(value) -> str:
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def _build_report(profile: str, entries: list[dict]) -> str:
    def count_by(key_fn) -> dict[str, int]:
        counts: dict[str, int] = {}
        for entry in entries:
            key = key_fn(entry)
            counts[str(key)] = counts.get(str(key), 0) + 1
        return {key: counts[key] for key in sorted(counts)}

    by_domain = count_by(lambda e: e["domain"])
    by_kind = count_by(lambda e: e["meta"].get("page_kind"))
    by_layout = count_by(lambda e: e.get("layout"))
    raw_values = [e["html_tokens"] for e in entries]
    vis_values = [e["visible_tokens"] for e in entries]
    raw_min, raw_med, raw_max = _stats(raw_values)
    vis_min, vis_med, vis_max = _stats(vis_values)

    lines = [
        "# Longform synthetic HTML report",
        "",
        f"- Profile: `{profile}`",
        f"- Pages: {len(entries)}",
        f"- Tokenizer: `{TOKENIZER_REL}`",
        f"- Tokenizer path: `{TOKENIZER_PATH.as_posix()}`",
        "",
        "## Counts by domain",
        "",
        "| domain | pages |",
        "|---|---:|",
    ]
    for key, value in by_domain.items():
        lines.append(f"| {key} | {value} |")
    lines += [
        "",
        "## Counts by page kind",
        "",
        "| page_kind | pages |",
        "|---|---:|",
    ]
    for key, value in by_kind.items():
        lines.append(f"| {key} | {value} |")
    lines += [
        "",
        "## Counts by layout",
        "",
        "| layout | pages |",
        "|---|---:|",
    ]
    for key, value in by_layout.items():
        lines.append(f"| {key} | {value} |")
    lines += [
        "",
        "## Token counts",
        "",
        "| metric | min | median | max |",
        "|---|---:|---:|---:|",
        f"| raw HTML tokens | {raw_min} | {_fmt_stat(raw_med)} | {raw_max} |",
        f"| visible text tokens | {vis_min} | {_fmt_stat(vis_med)} | {vis_max} |",
        "",
    ]
    return "\n".join(lines)


def write_outputs(pages: list[Page], out_root: Path, profile: str) -> dict:
    if profile not in ("full", "smoke"):
        raise ValueError(f"unknown profile: {profile!r} (expected 'full' or 'smoke')")
    if not pages:
        raise ValueError("no pages to write")

    import validate  # imported lazily to avoid a module cycle

    errors: list[str] = []
    metrics: dict[str, dict] = {}
    seen_ids: set[str] = set()
    seen_urls: dict[str, str] = {}

    for page in pages:
        label = page.page_id if isinstance(page.page_id, str) else repr(page.page_id)
        if not isinstance(page.page_id, str) or not PAGE_ID_RE.fullmatch(page.page_id):
            errors.append(f"[{label}] invalid page_id")
        if page.page_id in seen_ids:
            errors.append(f"[{label}] duplicate page_id")
        else:
            seen_ids.add(page.page_id)
        if page.url in seen_urls:
            errors.append(
                f"[{label}] duplicate URL {page.url!r} (also used by {seen_urls[page.url]!r})"
            )
        else:
            seen_urls[page.url] = page.page_id

        if not isinstance(page.html, str) or not page.html:
            errors.append(f"[{label}] html must be a non-empty string")
            continue
        html_bytes = page.html.encode("utf-8")
        try:
            html_tokens = count_tokens(page.html)
            visible_tokens = count_tokens(visible_text(page.html))
        except Exception as exc:
            errors.append(f"[{label}] token counting failed: {exc}")
            continue
        if not isinstance(page.truth, dict):
            errors.append(f"[{label}] truth must be a dict")
            continue
        yaml_errors = validate.validate_yaml_safe(page.truth, "truth")
        if yaml_errors:
            errors.extend(f"[{label}] {msg}" for msg in yaml_errors)
            continue
        try:
            truth_bytes = _yaml_dump_bytes(page.truth)
        except Exception as exc:
            errors.append(f"[{label}] truth is not YAML-safe: {exc}")
            continue
        page_errors = validate.validate_page(
            page.page_id,
            page.domain,
            page.url,
            page.meta,
            page.truth,
            page.html,
            html_tokens=html_tokens,
            visible_tokens=visible_tokens,
        )
        errors.extend(f"[{label}] {msg}" for msg in page_errors)
        metrics[page.page_id] = {
            "html_bytes": html_bytes,
            "html_tokens": html_tokens,
            "visible_tokens": visible_tokens,
            "html_sha256": hashlib.sha256(html_bytes).hexdigest(),
            "truth_bytes": truth_bytes,
            "truth_sha256": hashlib.sha256(truth_bytes).hexdigest(),
        }

    if errors:
        shown = errors[:200]
        if len(errors) > len(shown):
            shown.append(f"... and {len(errors) - len(shown)} more error(s)")
        raise ValueError("output validation failed:\n" + "\n".join(shown))

    try:
        site_map = _build_site_map(pages)
    except ValueError as exc:
        raise ValueError(f"output validation failed: {exc}") from exc

    out_root = Path(out_root)
    out_abs = out_root.resolve()
    html_dir = out_root / "output_html"
    yaml_dir = out_root / "input_yamls"
    plan_dir = out_root / "plans"

    entries: list[dict] = []
    for page in sorted(pages, key=lambda p: p.page_id):
        m = metrics[page.page_id]
        entries.append(
            {
                "page_id": page.page_id,
                "domain": page.domain,
                "url": page.url,
                "layout": page.truth.get("layout"),
                "html_path": f"output_html/{page.page_id}.html",
                "truth_path": f"input_yamls/{page.page_id}.yaml",
                "html_sha256": m["html_sha256"],
                "truth_sha256": m["truth_sha256"],
                "html_tokens": m["html_tokens"],
                "visible_tokens": m["visible_tokens"],
                "html_bytes": len(m["html_bytes"]),
                "meta": dict(page.meta),
            }
        )

    manifest = {
        "profile": profile,
        "page_count": len(entries),
        "tokenizer": TOKENIZER_REL,
        "pages": entries,
    }

    plan_entries = []
    for page in sorted(pages, key=lambda p: p.page_id):
        meta = page.meta
        if meta.get("pipeline_supported") is True:
            html_abs = (out_abs / "output_html" / f"{page.page_id}.html").as_posix()
            plan_entries.append(
                {
                    "id": page.page_id,
                    "kind": "html",
                    "url": page.url,
                    "mode": meta.get("pipeline_mode"),
                    "path": html_abs,
                }
            )

    html_dir.mkdir(parents=True, exist_ok=True)
    yaml_dir.mkdir(parents=True, exist_ok=True)
    plan_dir.mkdir(parents=True, exist_ok=True)

    wanted_html = {f"{page.page_id}.html" for page in pages}
    wanted_yaml = {f"{page.page_id}.yaml" for page in pages}
    for stale in html_dir.glob("*.html"):
        if stale.name not in wanted_html:
            stale.unlink()
    for stale in yaml_dir.glob("*.yaml"):
        if stale.name not in wanted_yaml:
            stale.unlink()

    for page in sorted(pages, key=lambda p: p.page_id):
        m = metrics[page.page_id]
        (html_dir / f"{page.page_id}.html").write_bytes(m["html_bytes"])
        (yaml_dir / f"{page.page_id}.yaml").write_bytes(m["truth_bytes"])

    (out_root / "manifest.yaml").write_bytes(_yaml_dump_bytes(manifest))
    (out_root / "site_map.yaml").write_bytes(_yaml_dump_bytes(site_map))
    plan_text = "".join(
        json.dumps(item, ensure_ascii=False) + "\n" for item in plan_entries
    )
    (plan_dir / "app_plan.jsonl").write_bytes(plan_text.encode("utf-8"))
    (out_root / "REPORT.md").write_bytes(_build_report(profile, entries).encode("utf-8"))
    return manifest


def selftest() -> None:
    """Small in-memory self-test; does not write inside the repository."""
    assert StableRNG("alpha").token(8) == StableRNG("alpha").token(8)
    assert StableRNG("alpha").uuid() == StableRNG("alpha").uuid()
    assert StableRNG(7).randint(0, 10) == StableRNG(7).randint(0, 10)
    rng = StableRNG("sample")
    values = list(range(10))
    picked = rng.sample(values, 4)
    assert len(picked) == 4 and len(set(picked)) == 4
    shuffled = list(range(10))
    rng.shuffle(shuffled)
    assert sorted(shuffled) == list(range(10))
    assert esc("<a & 'b'>") == "&lt;a &amp; &#x27;b&#x27;&gt;"
    html = (
        "<html><head><title>hidden</title><style>x{}</style></head>"
        "<body><div id='truth'>Hello &amp; <b>world</b></div>"
        "<script>bad()</script></body></html>"
    )
    assert visible_text(html) == "Hello & world"
    assert text_of_id(html, "truth") == "Hello & world"
    assert tail_text(html, 1)
    assert count_tokens("hello world") > 0
    snippet = (
        "<html><body><div>seed</div>" + FILL_MARKER + "</body></html>"
    )
    grown = grow_html(
        snippet,
        lambda i: f"<p>block {i} lorem ipsum dolor sit amet consectetur.</p>",
        target_tokens=200,
        min_visible_tokens=100,
        max_blocks=30,
    )
    assert FILL_MARKER not in grown
    assert count_tokens(grown) >= 200
    assert count_tokens(visible_text(grown)) >= 100


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        selftest()
        print("core selftest: PASS")
    else:
        print("usage: python core.py --selftest")
