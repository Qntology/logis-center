# Task 05 — full integration, generated output, README

Read `SPEC.md`, `README` conventions, all domain modules, `core.py`, `generate.py` and
`validate.py`. Do not change existing `SyntheticData/commerce`, `trading`, `relational`,
`nn` or `eval` files, and do not change app code.

1. Run the full generator into `SyntheticData/longform/out`:
   `python generate.py --profile full --out out` from the suite directory (or equivalent
   paths). This must produce 78 pages (commerce 36, trade 18, logistics 12, content 12).
2. Run `python validate.py --root out --profile full`. Fix any generator/validator/
   domain bug until it passes. Do not weaken thresholds, coverage checks or truth checks
   to get a pass.
3. Run a determinism check: generate the full profile into a fresh temporary directory
   and compare output hashes/manifests with `out` (or use `generate.py --check`).
   Confirm byte-identical HTML/YAML/manifest/plan output.
4. Inspect the generated `out/REPORT.md` and `out/manifest.yaml`. Confirm:
   - all 78 HTML files are at least 80,000 raw Qwen3 tokens and 50,000 visible tokens;
   - all pages have truth YAML, hashes, distractors and tail truth markers;
   - coverage: 2 commerce operators, 4 shops, 6 page types, 6 themes; 3 trade operators,
     6 document codes; 2 logistics operators, 2 categories; 2 content publishers,
     3 categories, hub/article.
5. Write `SyntheticData/longform/README.md` in Korean (with code identifiers in
   English), covering:
   - purpose and why 80k+ tokens; tokenizer/count method;
   - domain/shop/category/page-kind structure and the manifest/site_map/plan;
   - how to run smoke/full, validate, and check determinism;
   - truth placement at the tail and the current app truncation limits (9k/60k, margin
     2k); dashboards are list-like; content domain is not yet wired into process_task;
   - generated outputs are under ignored `out/`, how to regenerate;
   - known limits: synthetic data is for regression/stress testing, not product-quality
     estimates; no real brands; actual app extraction/eval must be run separately.
   Include actual counts and min/median/max token numbers from the full run.
6. Run `python -m py_compile` on all Python files. Run `git status --short` and confirm
   only intended files under `SyntheticData/longform/` changed/added; generated `out/`
   is ignored. Report the actual commands/results and any remaining caveat.

Do not commit. Do not install packages. Do not use network.
