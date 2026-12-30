# Task 04 — logistics and content domains

Read `SPEC.md`, `core.py`, `sites.py`, and the existing commerce/trading conventions.
Implement `SyntheticData/longform/domains/logistics.py` and
`SyntheticData/longform/domains/content.py`, each with
`build_pages(profile: str) -> list[Page]`. Do not modify existing suites or app code.

## Logistics

- Full: 2 operators × 2 categories × 3 page kinds = 12 pages. Smoke: 1 operator × 1
  category × 3 page kinds = 3 pages.
- Categories: `inbound` (`page_type: tracking`) and `inventory` (`page_type: goods`).
  Dashboard/list/detail per category. Use 4 distinct themes across the full set.
- Use the shared URL contract so trade-document `related_urls` resolve to real pages:
  `https://<host>/inbound/tracking/<dashboard|list|detail>` and
  `https://<host>/inventory/goods/<dashboard|list|detail>`. The list URL must be
  exactly `https://<host>/inbound/tracking/list` (trade links use it).
- Truth and distractors follow the commerce list/detail contract. The truth block is at
  the tail (`primary-record-table` / `primary-record-detail`). Include warehouse bin
  locations, carrier scans, dock schedules, stock counts, KPI cards, filters, decoy
  inbound rows, footer addresses, etc. Use `core.grow_html`.
- `pipeline_mode: commerce`, `pipeline_supported: True`, `.test` hosts from `sites.py`.

## Content

- Full: 2 publishers × 3 categories × 2 page kinds = 12 pages. Smoke: 1 publisher ×
  1 category × 2 page kinds = 2 pages.
- Categories: `customs-guide`, `warehouse-sop`, `product-manual`. Page kinds: `hub`
  and `article`. `page_type: article`, `pipeline_mode: content`,
  `pipeline_supported: False`.
- Article: long industry article inside `<article id="article-main">` at the tail
  (use `truth_id: article-main`, `tail_window_tokens: 65000`). Outside it put
  navigation, related articles, newsletter, adverts, author bio, comments and cookie
  notices. Truth includes title, dek, author, published_at, section_headings,
  `must_include` (3–6 unique phrases from inside the article) and `must_exclude`
  (3–6 phrases that occur only outside the article). Use a realistic article structure
  with headings, paragraphs, lists, tables and callouts.
- Hub: dominant article list inside `<section id="article-list">` at the tail
  (`truth_id: article-list`). Truth `items` have `title`, `url`, `summary`; include
  must_include/must_exclude as appropriate and ensure all truth display strings are
  inside the truth block.
- Include at least three distractors per page (related links, comments, ads, newsletter,
  cookie banner, breadcrumb, footer, popular posts). All pages meet both token
  thresholds via `core.grow_html`. `layout` is `hub` or `article`; `page_kind` matches.

After implementation:

- run `python -m py_compile`;
- generate smoke for `logistics,content` into a temporary directory outside the repo;
- validate with `--profile smoke --domains logistics,content`;
- report counts, min/max tokens and commands.
