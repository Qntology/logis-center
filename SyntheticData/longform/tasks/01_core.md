# Task 01 — core framework, tokenizer, registry, validator

Read `SyntheticData/longform/SPEC.md` completely first. Also read the relevant
preprocessing sources (`apps/core/src/scheduler.rs`, `apps/core/src/model/lifecycle.rs`,
`apps/core/src/utils/parsing.rs`, `crates/logis-pug/src/utils/parsing.rs`,
`apps/core/src/scheduler/list_census.rs`, `apps/core/src/scheduler/page_kind.rs`) and
the existing `SyntheticData/commerce/README.md` / `SyntheticData/nn/README.md` for
conventions. Do not modify those files.

Implement only the core of the new suite:

1. `SyntheticData/longform/core.py` with the exact public API in SPEC §4:
   deterministic `StableRNG`, token counting with the Qwen3 tokenizer, `esc`,
   `visible_text`, `tail_text`, `text_of_id`, `grow_html`, `Page`, `load_pages`,
   `write_outputs`. Implement required checks and deterministic YAML/JSON output.
2. `SyntheticData/longform/sites.py` with the registries/hosts from SPEC §7.
3. `SyntheticData/longform/generate.py` with `--profile`, `--out`, `--domains`, `--check`.
4. `SyntheticData/longform/validate.py` with the checks in SPEC §8, including
   per-domain/profile coverage minimums. It must be able to validate a subset via
   `--domains` and the smoke/full profile.
5. `SyntheticData/longform/domains/__init__.py` (package marker).
6. A small self-test is welcome (inside the files or a `selftest` function), but do
   not create generated pages in the repository. Test `grow_html` with an in-memory
   HTML snippet and a temporary output directory outside the repository.

Important:

- `load_pages` must discover future `domains/*.py` modules automatically; an empty
  domains directory should make `generate.py` report that no pages were found, not
  crash with an unclear import error.
- The validator must be strict about raw HTML ≥ 80,000 tokens, visible ≥ 50,000,
  truth display strings inside `truth_id`, tail marker inside the declared window,
  `.test` hosts, unique ids/urls and hashes. It must not pass a page just because the
  files exist.
- Use only Python stdlib, PyYAML and tokenizers. Do not install anything.
- Run `python -m py_compile` on all Python files you add, and run an inline smoke test
  of the core API. Report exact commands and results.
- Change only files under `SyntheticData/longform/`.
