# Task 02 — commerce domain (multi-commerce, multi-shop, dashboard/list/detail)

Read `SPEC.md`, `core.py`, `sites.py`, and the existing commerce generator/README for
conventions. Implement `SyntheticData/longform/domains/commerce.py` with
`build_pages(profile: str) -> list[Page]`. Do not modify existing `SyntheticData/commerce`
files or the app.

Requirements:

- Full profile: 2 operators × 2 shops × 3 categories × 3 page kinds = 36 pages.
  Smoke profile: 1 operator × 1 shop × 1 category × 3 page kinds = 3 pages.
- Cover all six page types (`order`, `goods`, `tracking`, `review`, `coupon`, `event`)
  and all six themes (`admin_table`, `admin_cards`, `storefront_cards`, `mobile_dl`,
  `sections`, `role_grid`) across the full set. Each shop/category keeps a consistent
  page type/theme across its dashboard/list/detail pages.
- Each page has a real category-specific title, labels, rows and meaningful long-form
  filler (category handbook, SOP, FAQ, policy, audit notes, etc.) before the truth
  block. Use `core.grow_html` with `FILL_MARKER`; every page must meet both token
  thresholds.
- Dashboard: KPI cards, chart-like tables, filters, notices and a dominant primary
  record table at the tail. List: filters/status tabs and a dominant primary table at
  the tail. Detail: a dominant record field block at the tail. Do not put a large
  footer or another big table after the truth block.
- Include at least three realistic distractors per page: menu links, footer company
  address/phone, status tabs and counts, recommendation cards, archive/decoy tables,
  hidden rows, quick-edit inputs with different ids, related orders/products, etc.
  At least one decoy row/id must not appear in truth.
- Use `id="primary-record-table"` for list/dashboard truth and
  `id="primary-record-detail"` for detail truth. Put the truth values inside that
  element. Set `truth_id`, `tail_window_tokens` (12000 for dashboard/list, 65000 for
  detail), and all required meta/truth fields from SPEC §5.
- URLs must be `.test` and include page type/category/page kind in a realistic path.
  Set `parent_url` to the category dashboard (list/detail), or the list page for a
  detail's record when appropriate. `pipeline_mode: commerce`, `pipeline_supported:
  True`.
- Use deterministic data only. Values in truth must be exact display strings from the
  HTML (not canonical numbers that differ from the page). Use fictional names and
  products; reuse the language-pack vocabularies where helpful.

After implementation:

- run `python -m py_compile` on changed files;
- run smoke into a temporary directory outside the repo:
  `python generate.py --profile smoke --domains commerce --out <temp>`;
- run `python validate.py --root <temp> --profile smoke --domains commerce`;
- report page count, min/max raw and visible tokens, commands and any issue.
