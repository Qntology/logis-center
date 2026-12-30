# Task 03 — trade-document domain (HTML trade documents)

Read `SPEC.md`, `core.py`, `sites.py`, `SyntheticData/trading/README.md` and a few
existing trading YAML examples for vocabulary. Implement
`SyntheticData/longform/domains/trade.py` with
`build_pages(profile: str) -> list[Page]`. Do not modify existing trading files.

Requirements:

- Full profile: 3 operators/lanes × 6 document codes (`CI`, `PL`, `BL`, `PO`, `CO`,
  `LC`) = 18 HTML pages. Smoke profile: 1 operator/lane × 3 codes (`CI`, `PL`, `BL`)
  = 3 pages.
- Every page is an HTML document, not a PDF, with a realistic document layout that
  differs by code (letterhead/table, form grid, B/L clause blocks, PO schedule,
  certificate boxes, LC/SWIFT-style fields). Use English document text with
  locale-appropriate date/money formatting. All numbers and dates must be internally
  consistent (line totals sum to subtotal, subtotal + freight + insurance + tax =
  grand total, weights/packages consistent).
- Each page contains 24–40 line items, parties, ports/places, dates, terms, subtotal,
  freight, insurance, tax, grand total, and `related_urls` pointing at the relevant
  fictional commerce/logistics site roots (hosts from `sites.py`).
- The whole truth document is inside `<main id="document-body">` at the tail of the
  HTML. Put a complete header/labels, line-item table, totals and parties inside that
  element. Long filler (legal clauses, annexes, previous revisions, other-shipment
  schedules, compliance notes, etc.) goes before it. Only a short footer after it.
  Use `core.grow_html` and the marker.
- Include at least five realistic distractors per page: revision/void history, an
  annex for another document, other shipments, bank/intermediary details, alternative
  totals (subtotal/tax/freight), stamps such as DRAFT/COPY, legal clauses with numbers.
  The truth block must remain the only dominant correct document body.
- Truth format follows SPEC §5: `document_type`, `document_code`, `doc_id`, `lane`,
  `issue_date`, `fields`, `display`, `parties`, `items` (each `fields` + `display`),
  `totals` (canonical + display), `related_urls`. `display` strings must match the
  HTML exactly. Set `truth_id: document-body`, `tail_window_tokens: 12000`,
  `layout: document`, `page_kind: document`, `page_type`/`category` to the code,
  `pipeline_mode: shipping`, `pipeline_supported: True`.
- Use only fictional `.test` hosts, banks, carriers and people. No real trademarks.

After implementation:

- run `python -m py_compile`;
- generate smoke for `trade` into a temporary directory outside the repo;
- validate with `--profile smoke --domains trade`;
- report counts, min/max tokens, consistency checks and commands.
