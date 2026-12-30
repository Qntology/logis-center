# Commerce · Trade & Logistics

> **Local-first AI Operations Platform** — An open-source operational tool where a browser extension and desktop client work seamlessly together to structure, vectorize, and search e-commerce data and trade & logistics documents **completely offline**.
> Website analytics (behaviour logs) moved to [premium-discount](https://github.com/Qntology/premium-discount) (`premium-discount-analytic`, `www` `/analytic`, `tracker.js`).

---

## 📑 Table of Contents

- [Overview](#overview)
- [Key Features](#key-features)
- [Recent Changes / Latest Architecture](#recent-changes--latest-architecture)
- [Project Structure](#project-structure)
- [Cross-Repo Relationship (Tier 0 · Tier 1)](#cross-repo-relationship-tier-0--tier-1)
- [AI Model Architecture](#ai-model-architecture)
- [Language Engine (Single Qwen3.5-4B + Adaptive Vocab Trim)](#language-engine-single-qwen35-4b--adaptive-vocab-trim)
- [Memory Management (RAM / SSD Offloading)](#memory-management--ram--ssd-offloading)
- [Build & Run](#build--run)
- [License](#license)
- [Contributing](#contributing)

---

## Overview

| Domain | Description |
|--------|------|
| **Commerce** | Automatically structures order, goods, tracking, coupon, and review pages of shopping malls and indexes them into a local vector DB. |
| **Trade & Logistics** | Extracts 58 trade document codes in 7 groups (B/L, C/I, P/L, L/C, etc.): files with text are read page by page, pictures go through the `google/embeddinggemma-2` document-vision scan + Qwen3.5 2B; builds a reference graph between documents, and materializes per-lot (`E \ A`) completeness, scope and supersede state. |

All inference, embedding, and storage are performed **locally on the client**, with no external API calls (the original models are downloaded once). A **single multilingual Qwen3.5-4B engine (`Qwen/Qwen3.5-4B`)** is converted once in-process to Q4_K_M GGUF (with `Mapped` zero-VRAM input embeddings, Core-12/active-K vocab trimming, and an optional clustered rescue guard) and routed into transliteration, synthesis, verification, and field extraction steps across all 12 core languages (including Arabic and Latin synthesis).

---

## Key Features

### Commerce Pipeline
- **Page Classification** — Automatically determines 6 types (`order / goods / tracking / review / coupon / event`) using vector cosine + structural signals (repeated rows, forms, headings). The labels of the page have the last word: the kind whose fields explain the labels best wins (`scheduler/page_kind.rs`).
- **List Extraction** — Census of the repeated structures in the DOM (remembered selectors and Boa engine traversal as the fallback) → all columns and fields assigned at once, one to one → LLM only for what is left.
- **Detail Extraction** — Menus and footers are taken off, then structural label-value pairs are matched with all fields at once (`scheduler/label_table.rs`) + field-by-field extraction using Qwen3 0.6B for what is left.
- **Page Frame Removal** — On web detail pages the app drops what the page itself calls navigation, header, footer or side column. If the page names nothing, only boxes that are surely a menu or a copyright notice go. Where the rule finds less than half of the text of the page, a small built-in recurrent net (about 1.1 MB, `crates/logis-pug/assets/main_blocks.f32`) must also see no main text in a box before it is dropped. `main_text` / `main_html` / `main_markdown` in `logis-pug` return the whole main text chosen by the same net; so far they are library functions that the app does not call.
- **Links Between Records** — Links on a screen tell which kind of record they lead to, so an order keeps its coupon, an event its products, a review its order (`logis-pug` `utils/link_kind.rs`), and search can follow them.
- **Office Files** — PDF, Word, Excel, HWP / HWPX, CSV, HTML, MHTML and XML files are read with louis-vision's `lv-doc` and go the same way as a web page (`apps/core/src/parsers/mod.rs`). Plain text, and any file `lv-doc` cannot open, goes to the older `logis-parsers` readers.
- **Chunk Indexing** — Natural language segmentation → attribute tagging (PLINKO) → 768-dimensional `google/embeddinggemma-2` vectors (MRL 256d for compact dictionaries) → LanceDB `item_chunks`.
- **Transliteration Aliases** — Additionally stores bidirectional transliteration vectors for multilingual cross-lingual search. Uses the single Qwen3.5-4B engine when ready, otherwise Qwen3.5 2B + pronunciation gate (with one-time 4B cache upgrade).
- **Language Routing** — Per-step router (`list_field / detail_field / list_synthesis / detail_synthesis / commerce_verify`) decides between Qwen3 0.6B and Qwen3.5-4B using `lang_spec`, script ratio, tokenizer fit, mapped-aware VRAM/RAM headroom, and engine-fingerprinted SDS pass rates.

### Trade & Logistics Pipeline
- **Papers with Text** — PDF and office files are read page by page with the same `lv-doc` reader. Labels with and without a colon, column names over one row, letterheads and "Bill to" blocks become label-value pairs and go to fields before a model is asked (`scheduler/trading.rs`). The steps from *Heatmap Cropping* to *Value Grounding* below are for pictures of papers.
- **Document Classification** — `embeddinggemma-2` dense patch scan (Slot V) × text anchor cosine → 2-stage judgment for groups (7 types) → codes (58 types).
- **Heatmap Cropping** — Field anchors by category → patch cosine → connected components → exclusive assignment → pixel crop.
- **Precision Extraction** — Cropped image × schema prompt → Qwen3.5 2B JSON output.
- **Value Grounding Validation** — Extracted value × patch embedding cosine → hallucination filtering based on extreme value theory.
- **Document Relay** — Connects a graph of the 58 document codes using reference axes such as `reference_invoice / reference_bl / reference_lc`.
- **Lot Materialization & Scope** — 3-tier scope (`lot_key` · `contract_key` · `consol_key`), 10 document requirement slots (`E \ A` completeness), MT707 L/C amendment supersede chain and Class A/B/C audit flags (`logis-schema`), surfaced in the desktop UI as a trade lot panel (`web/desktop/src/lib/trade_lot.ts`).

### Website Analytics (moved)
- Event collection, structuring and reports now live in premium-discount (`premium-discount-analytic` crate, `www` `/analytic`,
  `tracker.js`, the app's `analytic.rs`). This app no longer syncs, structures or searches behaviour logs; rows already stored with
  `mode = 'analytic'` stay isolated and are never shown.

---

## Recent Changes / Latest Architecture

Summary of what changed on `main` since the README revision of 2026-11-24, by merged PR. Newest first; older entries are condensed.

### 2026-12-14 → 2026-12-29 (PR #115 – #127)

| Date | PR | Change | Where |
|------|----|--------|-------|
| 12-29 | #127 | **Main text of a page**: the small net now scores every text block of a page with a threshold per page; a table of facts stays whole or goes whole; Markdown output keeps nested tables, formulas, code and raised letters (library functions, not called by the app yet) | `crates/logis-pug/src/utils/{main_content,main_blocks,markdown}.rs` |
| 12-28 | #126 | louis-vision pin | `Cargo.toml`, `.github/scripts/verify-pins.py` |
| 12-28 | #125 | First version of that net, used by the app where the rule is unsure; only a sure menu or notice is taken off a page; trade papers without colons and the seller of a letterhead; a coupon keeps its event and an event its coupon; star ratings are saved; the file dialogs of the desktop and mobile apps offer HWP, HTML, XML and MHTML | `logis-pug`, `scheduler/{page_kind,trading}.rs`, `logis-schema/src/canonical.rs`, `web/desktop`, `web/mobile` |
| 12-27 | #124 | premium-discount and louis-vision pins | `Cargo.toml` |
| 12-26 | #123 | **Trade papers and questions are read as they are written**: papers are read page by page with `lv-doc`, values that no paper prints are not saved, amounts and weights follow the number format of their country; month names and record kinds in the inflected forms of 12 languages, a question naming a port or exporter only the papers know is looked up among the papers; a finished task deletes its KV files | `scheduler/trading.rs`, `parsers/mod.rs`, `query.rs`, `stanza.rs`, `logis-schema/src/paths.rs` |
| 12-25 | #122 | Every link a screen shows is kept as a tie between two records, and a stock can fall to zero | `logis-pug/src/utils/{link_kind,json_utils}.rs`, `scheduler.rs` |
| 12-25 | #121 | `HARNESS.md`: the place of this project in the shared improvement harness | `HARNESS.md` |
| 12-25 | #120 | **Rows from the structure of a page**, **fields for the whole table at once**, kind and language of a page from its labels and letters; office files through `lv-doc`; **original models instead of ready-made GGUF**, in one folder shared by three apps (see [Model File Paths](#model-file-paths)) | `scheduler/{list_census,label_table,page_kind}.rs`, `model_fetch.rs`, `logis-llm/src/base_gguf.rs` |
| 12-24 | #119 | Blank-patch pruning before the Qwen vision tower measures the background of each page | `logis-llm/src/models/common/vision_prune.rs` |
| 12-24 | #118 | Rule-based main content of a page; `PugMode::ActionMode` for the adapter | `logis-pug` |
| 12-23 | #116 | `apps/bench-adapter` (JSONL program for evaluation, not part of the app); KV layer indexes are kept in memory and written in groups | `apps/bench-adapter`, `logis-llm/src/models/qwen/index_cohort.rs` |
| 12-14 | #115 | Synthetic data suite `SyntheticData/nn`; premium-discount and louis-vision pins | `SyntheticData/nn`, `Cargo.toml` |

### Earlier (2026-11-25 → 2026-12-10, PR #98 – #113), condensed

| Date | PR | Change |
|------|----|--------|
| 12-10 | #113 | Unified lexicon automaton (`logis-bias/src/lexicon_export.rs`), QB-Affine calibration for one or two queries (`logis-pug` `ai_utils.rs`), Hill-2 fusion functions and normalized RRF scores (`logis-search/src/fusion.rs`), incremental patch arena (`doc_vision/nms_arena.rs`) |
| 12-08 / 12-09 | #1 · #2 · #111 · #112 | Mixed-PDF page routing (`logis-parsers/src/packet.rs`), order lines and handling units (`logis-schema/src/logistics_domain.rs`), 58-document relay restored, trade / runtime / LAN guards hardened |
| 12-07 | #110 | Single-stage RRF, sparse index (`logis-search/src/sparse.rs`), ingest gate (`logis-schema/src/ingest_gate.rs`), suffix drafter and JSON schema mask (`logis-llm` `suffix_draft.rs`), trim certificates in `lc_trim_artifact` |
| 12-06 | #109 | Trade contracts: 58 document codes, 3-tier scope, MT707 supersede chain, lot materializer with 10 requirement slots, identifier checks, trade search domain, trade lot panel |
| 12-04 / 12-05 | #107 · #108 | Calibration of single queries, residency tracking, candle and louis-vision pins |
| 12-03 | #106 | **Unified `google/embeddinggemma-2`** (768d, MRL 256d, 8,192 tokens) for text and document vision; replaces the granite embedder and the `siglip2/` modules; F16 embedding is rejected |
| 11-25 – 11-29 | #98 – #105 | Compact vocab trim, Tier 1 trade facade (`logis-vision-doc/src/facade.rs`), trade interlock checks (`model/trade_verify.rs`), Tier 0 / Tier 1 pins |

> [!NOTE]
> Some Korean log strings and comments in `apps/core` (for example in `model/vision.rs`) still say "SigLIP2"; the document-vision runtime is the
> `google/embeddinggemma-2` based `DocVisionModel` (`logis_app::models::doc_vision`).

---

## Project Structure


```

logis-center/
├── Cargo.toml                          # Root Cargo workspace (8 crates + apps/core + apps/desktop + apps/bench-adapter), candle fork + PD (Tier 0) / LV (Tier 1) git pins
├── Cargo.lock
├── .cargo/config.toml                  # target-cpu=native, build output in target/
├── .github/
│   ├── workflows/                      # cross-verify.yml (mac / linux / windows × cpu · vulkan · cuda · rocm), mac-verify.yml
│   └── scripts/                        # verify-pins.py (candle · PD · LV pin check), app-tests.sh, fork-tests.sh, apply-fork-patches.sh,
│                                       # use-fork-path.sh, cuda-arch-sweep.py, env-report.sh, lib.sh
├── crates/                             # Domain and engine libraries (no Tauri · LanceDB; only logis-llm · logis-vision-doc use candle)
│   │                                   # CPU kernels / block quantizers come from premium-discount-cpu-kernels / -quant and lv-kernels
│   │                                   # (the old local embed-cpu-kernels / ggml-kquant crates are gone; verify-pins.py checks they stay absent)
│   ├── logis-schema/                   # canonical (field normalization), logic (7 trade groups · 58 doc codes · hub fields), hash, text,
│   │                                   # embed_space (embeddinggemma-2: 768d, MRL 256d), envelope, reflection, app data paths (paths), json_order
│   │                                   # (sorted JSON key order: lancedb 0.41 turns on serde_json preserve_order), plus the wasm-clean trade contracts:
│   │                                   # ingest_gate, trade_code, trade_scope, trade_supersede (MT707), lot_materializer (E \ A slots, audit flags),
│   │                                   # logistics_domain (order lines, DCSA T&T events, handling-unit graph, FMC Part 541 audit)
│   ├── logis-bias/                     # bias.json / full_bias.json + override/overlay (bias_schema), label/prejudice banks (bank), time guide, language
│   │                                   # detection (lang_utils · query_lang), entity keys, lexicon_export (NLP-NMS v4 unified lexicon automaton)
│   ├── logis-sds/                      # SDS ledger (scopes, baselines, recipe sds-v3) on premium-discount-sds statistics
│   ├── logis-pug/                      # HTML↔PUG, ai_utils (QB-Affine calibration), LLM JSON parsing, JSON→natural language (nl_convert, NMS candidate ranking),
│   │                                   # prompts, JS templates, merge_rules, scripts, main text of a page (main_content rule · main_blocks net, weights in
│   │                                   # assets/main_blocks.f32 · markdown), link_kind (links → records), role_tables, value_fit (may this value be this field)
│   ├── logis-parsers/                  # Older offline document readers (Excel/Word/HWP/CSV/PDF), the fallback behind lv-doc; gzip helpers (compression), packet (mixed-PDF page routing ·
│   │                                   # page-stream segmentation · table continuation)
│   ├── logis-search/                   # Search fusion (RRF · Hill-2 · scope boost), relation-step rules, sparse index, trade_domain (UN/LOCODE geo table,
│   │                                   # forwarding slang, missing-document intent); store/model steps stay in the app
│   ├── logis-llm/                      # Model engine: Qwen (2.5-VL · 3 · 3.5 · 3-VL · 4-Exp) · granite generation loops, embeddinggemma-2 text embedder
│   │                                   # (models/embedding on lv-core GemmaEmbedder; batched · text cache), models/common (GGUF, vocab trim, TurboQuant KV,
│   │                                   # suffix_draft, qwen_vl_patchify, reflection_gate), KV placement (VRAM/RAM/SSD) + encrypted KV blocks, lang_gguf
│   │                                   # (Qwen3.5: Q4_K_M · Q8_0), base_gguf (Qwen3-0.6B and Qwen3.5-2B from their originals), tokenizer · chat_template · openai_types · position_embed, device/memory/tensor/image helpers, progress
│   │                                   # channel + rt::spawn hook, bins lc_trim_artifact · vocab_plan_cli
│   │                                   # (cuda/rocm/vulkan/metal/flash-attn/turbo-quant follow the app)
│   └── logis-vision-doc/               # Document vision on embeddinggemma-2 (768d): doc_vision/ (Slot V dense patch scan, vision_encoder heatmap /
│                                       # classification, vision_crop + nms_arena (incremental), legibility, value_grounding, layout_cache, phrase_cache),
│                                       # facade (Tier 1 trade facade over lv-doc · lv-core · lv-domain · lv-sds)
├── apps/                               # Rust applications
│   ├── core/                           # Headless core (crate logis-app, no Tauri): model residency, LanceDB store, scheduler, search
│   │   ├── Cargo.toml                  # GPU features only forward to logis-llm / logis-vision-doc (the core code has no #[cfg(feature)])
│   │   ├── tests/it/                   # Integration tests + synthetic eval, no Tauri (cargo test -p logis-center -p logis-app --test it)
│   │   └── src/
│   │       ├── lib.rs                  # Module tree + old crate-root re-exports, AppState, init_headless(), ACTIVE_TASK_MEM
│   │       ├── model_fetch.rs          # Download of the original models (pinned commit · size · SHA-256, resumable) into the shared folder
│   │       ├── masking_vault.rs / org_export.rs / radix_namespace.rs  # Pseudonyms, export guard, cache namespaces (tested, no app path calls them yet)
│   │       ├── commands.rs             # IPC command bodies (upsert_items, reindex_pending_embeddings, download_model, …): &AppState + Sink
│   │       ├── query.rs                # Natural-language search (ai_search_complex) and its helpers
│   │       ├── scheduler.rs            # Background task scheduler (main pipeline)
│   │       ├── scheduler/
│   │       │   ├── worker.rs           # Task worker loop
│   │       │   ├── trading.rs          # Trade & logistics pipeline
│   │       │   ├── translit.rs         # Transliteration alias generation
│   │       │   ├── indexing.rs         # Chunk indexing
│   │       │   ├── list_census.rs      # Census of repeated structures (list or detail, rows of a list)
│   │       │   ├── page_kind.rs        # Kind of a page from its labels
│   │       │   ├── label_table.rs      # Labels × fields score table, all assigned at once
│   │       │   └── relay_ledger.rs     # Document relay ledger
│   │       ├── model.rs                # Model manager (ModelSize, residency budgets)
│   │       ├── model/
│   │       │   ├── lifecycle.rs        # Load/unload, VRAM crossover, lang_route(), ensure_doc_vision()
│   │       │   ├── residency.rs        # Generation ↔ embedding model cross-residency state and transitions
│   │       │   ├── lang_llm.rs         # Single Qwen3.5-4B: lang_spec, download, engine_fp routing
│   │       │   │                       # (lang_gguf: safetensors → Q4_K_M GGUF conversion, now in crates/logis-llm)
│   │       │   ├── inference.rs        # Generation entry points
│   │       │   ├── vision.rs           # Trade document vision pipeline
│   │       │   ├── trade_verify.rs     # Trade verification (interlock checks)
│   │       │   ├── merge.rs            # Result merging
│   │       │   ├── research.rs         # Research flow
│   │       │   ├── model_trim_policy.json
│   │       │   └── query_{commerce,shipping}.rs  # Domain search queries
│   │       ├── store.rs                # LanceDB vector store (envelope schema; vector columns sized by logis_schema::embed_space)
│   │       ├── stanza.rs               # Stanza NLP adapter over premium-discount-nlp (model folder rule, query language, downloads)
│   │       ├── search_fusion.rs / search_relation.rs  # Search fusion + relation steps (rules in crates/logis-search)
│   │       ├── sink.rs                 # EventSink · Sink · NoopSink (TauriSink lives in the shell)
│   │       ├── browser_state.rs        # Active browser tab state (written by the shell's automation, read by url_utils)
│   │       ├── logic.rs / prompts.rs / js_templates.rs  # re-exports of crates/logis-schema · logis-pug
│   │       ├── parsers/                # lv-doc documents → HTML with their headings, tables and label-value rows; re-exports logis-parsers
│   │       ├── models/
│   │       │   └── mod.rs              # re-exports crates/logis-llm models (common, qwen*, embedding, vision_cache) and doc_vision from crates/logis-vision-doc
│   │       └── utils/                  # re-exports of crates/logis-* (ai_utils · parsing · nl_convert · bias_schema · canonical · hash · time_guide ·
│   │                                   # lang_utils · json_* · score_dynamics · pug_utils · link_kind · main_content · value_fit · compression) + app-side logger · metrics · network ·
│   │                                   # sync_utils · url_utils
│   ├── desktop/                        # Thin Tauri shell (crate logis-center, lib tauri_app_lib), tauri.conf.json · icons · models
│   │   ├── Cargo.toml                  # Tauri + feature flags (cuda/rocm/vulkan/metal/flash-attn/turbo-quant/full-bias → logis-app)
│   │   └── src/
│   │       ├── lib.rs                  # Tauri entry: thin #[tauri::command] wrappers over logis_app::commands / query (State +
│   │       │                           # TauriSink), window · browser commands, run(); re-exports the core modules under their old names
│   │       ├── automation.rs           # Chromium browser automation
│   │       ├── sink.rs                 # TauriSink (AppHandle::emit) + re-export of the core sink
│   │       └── main.rs
│   ├── bench-adapter/                  # JSONL command program for the evaluation harness (scope search, PUG and main text); not part of the app
│   └── mobile/                         # Mobile companion Tauri shell (outside the workspace)
├── web/                                # Frontends (Vite + TypeScript)
│   ├── desktop/                        # Desktop UI (src/, public/, vite · vitest; tauri.conf → ../../web/desktop/dist);
│   │                                   # src/modes/{commerce,trading,runtime,types}.ts, src/lib/{db,render,trade_lot,utils}.ts, src/tests/
│   ├── mobile/                         # Mobile UI (+ install_mobile.ps1)
│   ├── commerce/                       # Static assets (favicon, style.css, static/)
│   └── landing/                        # Landing page
├── workers/                            # Cloudflare Workers in Rust (workers-rs → wasm), own Cargo workspace:
│   │                                   # common · proxy · apac · commerce · trading, shared D1 migrations (migrations/, trading/migrations/);
│   │                                   # port of the TypeScript workers, same behaviour (docs/workers-rs.md, workers/PORTING.md)
│   └── common/src/embed.rs             # Shared embedding-space contract (embeddinggemma-2, 768d), aligned to logis_schema::embed_space
├── docs/                               # crates-workspace.md, workers-rs.md, mac-verify.md, mac-verify-prompt.md, readme.prev-2026-12-10.md (older README)
├── vendor/                             # Third-party code with its own workspace
│   ├── boa-engine/                     # Boa JS engine (local build)
│   └── direct-storage/                 # DirectStorage (Windows)
├── scripts/                            # build_cargo*.bat / dev_cargo*.bat / test_cargo*.bat / check_cargo*.bat (CUDA / ROCm / Vulkan), run_cargo.bat,
│   │                                   # test_linux.sh, run_regression_gate.py, patch_gguf.py, setup_directstorage.bat, install_windows_sdk.bat
│   ├── workers-diff/                   # Miniflare harness: original TS vs Rust, same D1 / LLM / AI / Vectorize mocks
│   └── workers-gen/                    # Table / template generators for the workers (gen_ctx · gen_tables · gen_templates)
├── tools/cpu-embed-bench/              # CPU embedding benchmark (own workspace)
├── SyntheticData/                      # Synthetic data + evaluation: commerce/, trading/ (YAML → PDF generators), relational/, nn/ (multi-format N:N files), fallback/, eval/
│                                       # (gates.toml, score_*.py, run_eval.bat — see SyntheticData/eval/README.md)
├── logic.md                            # Pipeline logic notes
├── HARNESS.md                          # Place of this project in the shared improvement harness (Korean)
└── readme.md

```

### Model File Paths

The app downloads the **original weights (safetensors)** once and quantizes them on this machine; ready-made GGUF files are no longer
downloaded. The folder is shared with premium-discount and louis-vision, so a model is stored once for all three:
`%LOCALAPPDATA%/Qntology/models` on Windows, `~/.local/share/Qntology/models` (or `$XDG_DATA_HOME`) on Linux,
`~/Library/Application Support/Qntology/models` on macOS. `PD_MODELS_DIR=<folder>` chooses another one.

```

{user data}/Qntology/models/
├── Qwen3-0.6B/                      # Text extraction (List/Detail)
│   ├── model.safetensors · config.json · generation_config.json · tokenizer.json · tokenizer_config.json
│   └── runtime-q8_0/                # Generated locally once (model-q8_0.gguf + ready mark)
├── Qwen3.5-2B/                      # Precision extraction / Transliteration / Classification
│   ├── model.safetensors-00001-of-00001.safetensors · model.safetensors.index.json · config.json
│   ├── tokenizer.json · tokenizer_config.json · chat_template.jinja · preprocessor_config.json
│   ├── runtime-q8_0/                # model-q8_0.gguf + mmproj-f16.gguf (vision part)
│   └── runtime-q4km/                # model-q4km.gguf, made only when Q8_0 does not fit into the free VRAM
├── embeddinggemma-2/                # google/embeddinggemma-2: unified text + document-vision embedding (768d, MRL 256d)
│   ├── model.safetensors · config.json · tokenizer.json   # loaded by lv-core GemmaEmbedder
│   ├── .pd-cache/                   # quantized tensors, made on the first load
│   └── gemma_dense_patch_head.safetensors   # optional dense patch head, not downloaded; without it a zero-shot probe is used
├── Qwen3.5-4B/                      # Single Qwen3.5-4B language engine (12 Core + Extended languages)
│   ├── model.safetensors-0000{1,2}-of-00002.safetensors · model.safetensors.index.json · config.json
│   ├── tokenizer.json · tokenizer_config.json · chat_template.jinja · vocab.json · merges.txt
│   ├── runtime-q4km/                # Generated locally once
│   │   ├── model-q4km.gguf          # Q4_K_M runtime weights (Q8_0/Q6_K tied embeddings)
│   │   └── READY.json               # Verified manifest (allows reclaiming BF16 shards via LOGIS_KEEP_SAFETENSORS=0)
│   └── runtime-q8_0/                # Optional; used when it exists and fits into the free VRAM
├── Qwen3.5-4B-lc-trim-all12-…/      # Optional 12-language edition made with lc_trim_artifact (LOGIS_LANG_VARIANT=core12)
└── stanza/                          # NLP Pipeline (stanza-onnx-export format 2, 12 languages)
    ├── en/ de/ es/ fr/ it/ pt/ nl/ cs/ ar/ ko/ ja/ zh-hans/
    │   ├── vocab.json               # "format": 2, "files" lists every file below for this language
    │   ├── tokenizer.onnx · pos.onnx · depparse.onnx
    │   ├── lemma_encoder.onnx · lemma_decoder.onnx · lemma_dict.json · pretrain_vocab.json
    │   ├── mwt_encoder.onnx · mwt_decoder.onnx · mwt_dict.json   # MWT languages (en: mwt_classifier.onnx)
    │   └── tokenize_lexicon.json    # ja · zh-hans tokenizer dictionary features
    └── <lang>.format1/              # previous (format 1) export, moved aside by the downloader

```

- Folders of earlier versions (`{user data}/logis-center/models`, including the old `*-Instruct-gguf` folders, and those of the sibling apps)
  are still found and used, so nothing is downloaded twice.
- "Delete all models" removes only this app's own old `models` folder; the shared folder is left alone because other apps use it.
- The database, KV files, SDS ledger and settings stay in `{user data}/logis-center/`. With `LOGIS_APP_DIR=<folder>` (evaluation) they go
  there, and its `models/` is looked at first.

---

## Cross-Repo Relationship (Tier 0 · Tier 1)

`logis-center` consumes two sibling Qntology repositories as pinned git dependencies in the root `Cargo.toml` (no local path dependency by
default; commented `[patch."https://github.com/Qntology/…"]` blocks switch to `../premium-discount` / `../louis-vision` for joint development):

| Layer | Repository | Crates used here | Pinned rev (`Cargo.toml`, 2026-12-29) |
|-------|------------|------------------|----------------------------------------|
| **Tier 0** — shared math / statistics / NLP primitives | [`Qntology/premium-discount`](https://github.com/Qntology/premium-discount) | `premium-discount-{identity,manifest,schema,cpu-kernels,eval,sds,quant,nlp,nms,relay,distill,verdict,filter}` (`nlp` with `default-features = false`, `distill` with `candle`) | `e153760bcf681fdf55b4e59f555132c9e8334b3d` |
| **Tier 1** — unified vision · domain · agent core (no network / no DB) | [`Qntology/louis-vision`](https://github.com/Qntology/louis-vision) | `lv-{kernels,sds,core,doc,domain,agent,screen,spatial,planar,router}` (`lv-doc` and `lv-planar` with `default-features = false`; `apps/core` turns on `docs-io` · `html-pug` of `lv-doc`) | `19ee78eceb951088fcac798e4b5b083a1d3dcdc0` |
| Fork | [`Qntology/candle-rocm-vulkan`](https://github.com/Qntology/candle-rocm-vulkan) | `candle-rocm` + `[patch.crates-io]` for `candle-core` · `candle-nn` · `candle-flash-attn` | `b1aca5d13a68698f9861d80acae38c16b140eefd` |

- All Tier 0 crates share **one** rev, all Tier 1 crates share **one** rev; `crates/logis-sds` and `tools/cpu-embed-bench` repeat the same PD rev in
  their own manifests. `.github/scripts/verify-pins.py` fails when the root `Cargo.toml` disagrees with the expected candle / PD / LV revisions, when a CI workflow follows a floating
  candle branch, or when duplicated local kernel / quant crate directories reappear (`python .github/scripts/verify-pins.py`).
- Direction of dependency is one-way: `logis-center` → Tier 1 → Tier 0 (this repository only pulls them in as git dependencies). Domain schemas,
  the app and the workers live here. `apps/core`, `logis-llm`, `logis-sds` and `logis-vision-doc` call the Tier 1 crates directly;
  `logis-vision-doc::facade` is an extra library wrapper that the app does not call yet. Purity rules for Tier 0 / Tier 1 are enforced in
  those repositories.
- How the three repositories hand failures down and repairs up is written in [HARNESS.md](HARNESS.md); see
  [Build & Run](#build--run) for the serial-execution flags.
- Rev history (from commit messages): PD `c5564f4d` / LV `28796d22` (12-10) → PD `39fa4f3` / LV `8f4cf10` (12-14) → PD `5557c47d` / LV `e20ac801`
  (12-24) → PD `d8b84a52` / LV `38929b19` (12-25) → LV `84b65a0e` (12-26) → PD `e153760b` / LV `8a297733` (12-27) → LV `19ee78ec` (12-28).

---

## AI Model Architecture

### Model Roles

| Model | Size | Role | Inference Timing |
|------|------|------|-----------|
| **Qwen3 0.6B** | ~600MB (Q8_0) | List/detail field extraction, page classification | Every task |
| **Qwen3.5 2B** | ~2.0GB (Q8_0 + mmap embed; Q4_K_M when VRAM is short) | Precision extraction, transliteration fallback, document classification tie-breaks | As needed |
| **Qwen3.5-4B (Single)** | ~2.3GB (Q4_K_M + mmap embed + active head; a prepared Q8_0 when it fits) | Multilingual transliteration, synthesis, verification, and field extraction (12 Core + Extended languages) | On demand (routed) |
| **embeddinggemma-2** (`google/embeddinggemma-2`) | via `lv-core` `GemmaEmbedder` (CPU: Q8_0; GPU: mixed-precision tiers) | 768-dimensional (MRL 256d) unified text + vision embeddings | Indexing/Search, trade documents |
| **Document-vision head** (`gemma_dense_patch_head`) | — | Dense patch scan × text anchor cosine (Heatmap), crop planning, value grounding (`crates/logis-vision-doc`) | Trade documents |
| **Stanza** | 0.3–0.8GB/lang (CPU, ONNX Runtime) | Tokenization, MWT, POS, Lemma, Dependency syntax (12 languages) | Search query analysis (commerce · trade) |

### Inference Pipeline Flow


```

[Task Queue] → [Scheduler]
├── Commerce: PUG conversion → Page classification → Rows / label table → Field extraction → Synthesis → Translit → Chunk + Sparse indexing
│             (each LLM step: lang_route() → Qwen3.5-4B or Qwen3 0.6B / Qwen3.5 2B)
└── Trading:  text:    page split (lv-doc) → Document classification → Label-value pairs → Field extraction
              picture: Document classification → Heatmap → Crop → Precision extraction → Grounding validation

```

### KV Cache Architecture


```

┌─────────────────────────────────────────────────────────┐
│                    KV Cache Hierarchy                   │
├─────────────┬───────────────────────────────────────────┤
│   VRAM      │ BF16 (CUDA/ROCm) or F32; TurboQuant FP8   │
│   (GPU)     │ for extraction or when VRAM is short      │
│             │ 1024 tokens per block × 28 layers         │
│             │ Vision token ratio metadata tag           │
├─────────────┼───────────────────────────────────────────┤
│   RAM       │ BF16 or FP8 from CUDA/ROCm, otherwise F32 │
│   (CPU)     │ BitKVMetadata keeps the original shape    │
├─────────────┼───────────────────────────────────────────┤
│   SSD       │ SafeTensors (b{offset}/l{layer}.st)       │
│   (Disk)    │ Distributed storage per layer             │
│             │ layer{N}.json index                       │
└─────────────┴───────────────────────────────────────────┘

```

---

## Language Engine (Single Qwen3.5-4B + Adaptive Vocab Trim)

Rather than downloading separate per-language models (~7.9 GB each), Logis-Center uses a **single `Qwen/Qwen3.5-4B` model** converted once in-process to Q4_K_M GGUF, combined with:
- **Zero-VRAM `Mapped` input embeddings** (`token_embd.weight` stays mmap-only; active head rows serve both embedding lookup and LM head),
- **Document-scoped adaptive vocab trimming + optional rescue guard** (`LOGIS_VOCAB_TRIM=compact|full|off`, default `compact`; `LOGIS_VOCAB_GUARD=off|clustered|single`, default `off`, up to 256 clusters; `LOGIS_VOCAB_ACTIVE_K`, `LOGIS_VOCAB_PLAN`, `LOGIS_LANG_VARIANT=full|core12`),
- **Zero orphan BPE tokens & intact ASCII identifiers** across all 12 Core languages (`ko`, `en`, `ja`, `zh`, `fr`, `de`, `es`, `it`, `pt`, `nl`, `ar`, `cs`) + Extended fallback.

| Item | Value | Code |
|------|-------|------|
| Repository | `Qwen/Qwen3.5-4B` (pinned rev) | `lang_llm::repo_id()` |
| Language coverage | 12 Core languages (incl. `ar` & Latin synthesis) + Extended languages via `logis_pug::scripts::lang_spec` | `lang_llm::lang3_code()` |
| Model folder | shared model folder, or `LOGIS_LANG_MODEL_DIR=<folder>`; `LOGIS_LANG_VARIANT=core12` picks the 12-language edition when it exists | `lang_llm::model_dir()` |
| Runtime format | safetensors → **Q4_K_M GGUF** (`runtime-q4km/model-q4km.gguf` + `READY.json`), optional shard reclamation via `LOGIS_KEEP_SAFETENSORS=0` | `lang_gguf::prepare()` |
| Inference | Text-only, shares Qwen3.5 runtime (`Qwen3_5GenerateModel::init_from_gguf`) with an optional clustered CS guard & reflection audit | `lang_gguf::load_from()` |
| Key env vars | `LOGIS_VOCAB_TRIM`, `LOGIS_VOCAB_GUARD`, `LOGIS_VOCAB_ACTIVE_K`, `LOGIS_VOCAB_PLAN`, `LOGIS_LANG_VARIANT`, `LOGIS_LANG_PRECISION`, `LOGIS_LANG_MODEL_DIR`, `LOGIS_BASE_PRECISION` (Qwen3.5 2B: `q8` · `q4`), `LOGIS_LANG4B_WAIT_SECS`, `LOGIS_KEEP_SAFETENSORS`, `LOGIS_LATIN_4B_ROUTE`, `LOGIS_EMBED_TABLE`, `LOGIS_SPARSE_MODE`, `LOGIS_REFLECTION_LOG` | `logis_llm::env_config` |

### Lifecycle

```
Document language detected
  └─ prefetch(doc_lang)                 # only for non-Latin languages
       └─ background download (resumable, 4 attempts/file, 10-min cooldown on failure)
            └─ Q4_K_M GGUF conversion   # once; READY.json stores the recipe and the source size
                 └─ is_ready(code) ✔ → engine becomes routable from the next cache miss
```

While the model is downloading or converting, every step keeps running on **Qwen3.5 2B + pronunciation gate** — tasks never block on the 4B engine.

### Routing (`LogisModel::lang_route` → `lang_llm::route_verdict`)

A step is sent to the 4B engine only if every gate passes; otherwise it falls back to the base model and the reason is logged.

| Gate | Rule |
|------|------|
| Step contract | `search.commerce_verify` may use the 4B engine; `LOGIS_COMMERCE_VERIFY_4B=0` keeps it on Qwen3 |
| Script | Non-Latin document language, or a Latin Core-12 language for the `*_synthesis` steps (`LOGIS_LATIN_4B_ROUTE=0` turns that off); ≥ 8 letters, native script ≥ 60 % (non-Latin), third scripts ≤ 2 % |
| Tokenizer fit | 0 characters lost on round-trip; token count ≤ 1.5 × the reference tokenizer |
| Resources | GPU only (CPU mode skips per-item steps); `list_field` / `detail_field` need ≥ 1.5 GB free RAM and a recent 4B decode residency ≥ 0.95; VRAM must hold the 4B runtime (synthesis steps may swap out the embedding model) |
| Quality (SDS) | Recent 4B pass rate must stay ≥ Qwen3 pass rate − 0.10 (or ≥ 0.55 with no baseline); closed routes are re-probed every 10th call |
| Session | One 4B language resident at a time; runtime failures disable it until restart, VRAM shortages cool down for 120 s |

Outcomes are recorded per step (`{track}.lang4b@{engine}_pass.{step}` vs `{track}.qwen3_pass.{step}`) in `score_dynamics`, so routing adapts to observed quality.

---

## Memory Management — RAM / SSD Offloading

### Design Philosophy

Processing a 32,768+ token context with a 0.6B model requires gigabytes of memory just for the KV cache.
This project implements a **3-tier memory hierarchy** to handle long-context reasoning even on limited VRAM.

### Storage Formats by Tier

| Tier | Format | Size/Token | Purpose |
|------|------|-----------|------|
| VRAM | BF16 (CUDA / ROCm), F32 (Vulkan, CPU) | ~4KB/token/layer (F32 ~8KB) | Active inference |
| RAM | From CUDA / ROCm: BF16 for the oldest blocks evicted from VRAM, FP8 (F8E4M3) for flushed layers and snapshots; otherwise F32 | BF16 ~4KB, FP8 ~2KB, F32 ~8KB/token/layer | Recent past context |
| SSD | SafeTensors (F32) | ~8KB/token/layer | Long-term retention |

The table describes the 28-layer block engine (`models/qwen`), with sizes for the 0.6B model. The Qwen3 and Qwen3.5 engines can also compress the
KV with TurboQuant (FP8 with a scale per vector): `LOGIS_KV_PRECISION=auto|exact|compressed`. With the default `auto` on a CUDA / ROCm / Vulkan
GPU, extraction and classification steps (page kind, selectors, lists, fields, documents, vision) always choose the compressed KV; other generation
keeps the uncompressed KV when it fits and compresses it when VRAM is short. When KV moves to RAM, Qwen3 keeps it uncompressed, and Qwen3.5 packs
the past blocks with TurboQuant on CUDA / ROCm during decoding.

### KV Block Management


```

┌─────────────────────────────────────────────────┐
│             KVRegistry (Central Index)          │
├─────────────────────────────────────────────────┤
│  entries[0]: offset=0,    len=1024, loc=[SSD×28] │
│  entries[1]: offset=1024, len=1024, loc=[RAM×28] │
│  entries[2]: offset=2048, len=1024, loc=[VRAM×28]│
│  entries[3]: offset=3072, len=512,  loc=[VRAM×28]│ ← Active block
└─────────────────────────────────────────────────┘

```

- **Block Size**: 1024 tokens
- **Layer Count**: 28 (based on the 0.6B model)
- **Location Tracking**: `KVLocation::{VRAM, RAM, SSD, Loading, Streaming}`
- **Vision Tag**: `vision_token_ratio` — Metadata for image patch ratio (lossless)

### Offloading Triggers

| Condition | Action | Code Location |
|------|------|-----------|
| > 8 VRAM blocks (unless the KV is planned to stay in VRAM) | Evacuate oldest block → RAM | `evacuate_vram_to_ram_only()` |
| End of a layer during prefill | Entire current layer blocks → CPU → SSD | `evacuate_layer_kv_to_cpu()` |
| Session end/Snapshot | All active blocks → SSD | `force_flush_all_active_blocks()` |
| Reuse needed during decoding | Sequentially restore SSD → RAM → VRAM | `batch_load_layer_kv()` |

### SSD Storage Path Structure


```

{AppData}/logis-center/tmp/kv/
└── {session_id}/
├── inference/
│   ├── text/
│   │   ├── b0/
│   │   │   ├── l0.st        # Layer 0 KV (SafeTensors)
│   │   │   ├── l1.st
│   │   │   ├── ...
│   │   │   └── l27.st
│   │   ├── b1024/
│   │   │   └── ...
│   │   ├── b2048/
│   │   │   └── ...
│   │   └── layer{N}.json        # Block index per layer (written in groups)
└── reference/
└── text/
└── (Same structure)

```

The files of a task are deleted when the task is finished, and the whole folder is emptied when the app starts.

### SafeTensors KV Storage Format


```

File: b{offset}/l{layer}.st
Tensors:

* "b{offset}_l{layer}_k_data"   : K Cache [1, kv_heads, seq_len, head_dim]
* "b{offset}_l{layer}_v_data"   : V Cache [1, kv_heads, seq_len, head_dim]
* "b{offset}_l{layer}_k_shape"  : Original shape [4] (u32)
* "b{offset}_l{layer}_tq_meta"  : TurboQuant format, only for blocks compressed with it

```

### RAM Offloading (BitKVMetadata)

```rust
struct BitKVMetadata {
    k_data: Tensor,
    v_data: Tensor,
    original_shape: Vec<usize>,  // Original shape for restoration
    tq: Option<TqMeta>,          // Some: k_data / v_data are TurboQuant rows
}

```

* **Compression**: on CUDA / ROCm a flushed layer or snapshot is cast to FP8 (F8E4M3, 1 byte/element), while the oldest blocks evicted from VRAM stay BF16; other devices keep F32
* **Restoration**: moved back to the device; the CPU works in F32
* **Location**: `RegistryEntry.bitkv_cache` (Arc<RwLock<Vec<Option>>>)

### Memory Slot Manager (SlotManager)

```rust
// VRAM Slot Management — 128 slot pool
pub struct MemorySlot {
    id: usize,
    state: AtomicU8,          // 0:Free, 1:Baking, 2:Ready, 3:Loading
    k_layers: Vec<Arc<Mutex<Option<Tensor>>>>,
    v_layers: Vec<Arc<Mutex<Option<Tensor>>>>,
    remaining_layers: AtomicUsize,
}

```

* **Slot Count**: 128 (Concurrent active block management)
* **State Transition**: Free → Computing → Transferring → Compressing → Saving → Ready
* **Backpressure**: Blocks if queue exceeds 64 (prevents deadlocks)

### Layer JIT Loading (mmap)

```rust
// Do not preload weights; read from mmap when needed
pub fn reload_layer(&mut self, layer_idx: usize) -> Result<()> {
    // Read directly from mmap (Page-fault based)
    // 1-byte dummy tensor → In-place replacement with actual weights
}

```

* **Benefits**: Reduces initial load time, unutilized layers don't occupy memory.
* **Path**: `QuantizedQwenVLTextModel.reload_layer()`
* **Ping-Ponging**: While computing the current layer, the next layer is preloaded in the background.

### Adaptive Resolution Based on Remaining VRAM

```rust
// Dynamically adjusts max resolution based on available VRAM during image processing
fn compute_adaptive_max_pixels(&self, config_max: u32) -> u32 {
    // mem(N) = A·N + B·N²  Inverse quadratic
    // The positive root of B·N² + A·N - usable = 0 is the safe patch count
    const A: f64 = 24_000.0;   // Linear term
    const B: f64 = 4.0;        // Quadratic term (Attention buffer)
    const RESERVE: u64 = 800MB; // Headroom
}

```

### Offloading Environment Variables & Settings

| Setting | Default | Description |
| --- | --- | --- |
| `hard_token_limit` | 4096 (the app passes 65,536) | KV cache max tokens (×40,000 = byte budget) |
| `pinned_layer_count` | 28 (CUDA / ROCm) / 0 (other devices) | Number of layers kept resident in VRAM |
| `QWEN06B_DECODE_HEADROOM_TOKENS` | 2048 | Expected additional tokens during decoding when the caller gives no limit |
| `IO_BACKPRESSURE_WATERMARK` | 64 | Threshold for I/O queue backpressure |
| `VISION_VRAM_RESERVE` | 800MB | VRAM reserved for vision processing |

### Offloading Usage Examples

```rust
// 1. Prefill (Processes long context in chunks)
model.prefill_only(text, cancel, session_id, None, kv_name).await?;
// → Processes in 2048 token chunks, moving past blocks → RAM/SSD at chunk boundaries

// 2. Decoding (Generates 1 token at a time, restoring past blocks from SSD if needed)
model.generate(params, cancel, session_id, kv_name, prejudice).await?;
// → If KV blocks run out, sequentially restores SSD → RAM → VRAM
// → If scheduled for VRAM residency, utilizes directly from VRAM without restoration

// 3. Save Session Snapshot
model.force_flush_all_active_blocks(session_id, kv_name).await?;
// → Saves all active blocks to SSD as SafeTensors

// 4. Restore Session
model.load_kv_from_disk(path, kv_name)?;
// → Finds the b{offset} folders on SSD → Loads sequentially per layer

```

### Memory Optimization Checklist

* [x] Layer-wise JIT Loading (Unused layers occupy no memory)
* [x] KV Cache: TurboQuant FP8 for extraction steps and when VRAM is short / FP8 for layers flushed to RAM (CUDA · ROCm)
* [x] Block-level SSD Offloading (1024 tokens/block)
* [x] Prefill chunk segmentation (2048 tokens/chunk)
* [x] Vision weights JIT load/unload (Saves 600MB on text-only paths)
* [x] Adaptive image resolution (Based on available VRAM)
* [x] I/O Backpressure (Blocks when queue > 64)
* [x] OS-level working set trimming (Off by default, `LOGIS_MEM_TRIM=legacy` turns it on)
* [x] mmap-based weight access (Page faults)
* [x] Vision cache disk storage (Prevents re-inference of identical images)

---

## Build & Run

### Prerequisites

* **Rust** ≥ 1.94 (stable; `lancedb` 0.41 asks for it); CI (`cross-verify.yml`) pins one toolchain version (`RUST_VERSION`, currently `1.99.0`)
* **Node.js** ≥ 18 (Frontend build)
* **Tauri CLI** v2
* GPU backend (choose one, selected by Cargo feature):

| Feature | Backend | Requirement |
| --- | --- | --- |
| `cuda` (default) | NVIDIA CUDA | CUDA Toolkit ≥ 12.0 |
| `rocm` | AMD ROCm / HIP | ROCm SDK (via `candle-rocm-vulkan` fork) |
| `vulkan` | Vulkan | Vulkan SDK |
| `metal` | Apple Metal | macOS |

### Serial Execution (OOM-safe)

Always check that **≥ 10 GB** of disk is free, then build and test one job at a time without debug info:

```bash
# bash
export CARGO_BUILD_JOBS=1 CARGO_PROFILE_DEV_DEBUG=0
cargo build -j 1 ...
cargo test  -j 1 ... -- --test-threads=1
```

```powershell
# PowerShell
$env:CARGO_BUILD_JOBS = "1"; $env:CARGO_PROFILE_DEV_DEBUG = "0"
cargo test -j 1 -p logis-center -p logis-app --test it -- --test-threads=1
```

The `scripts/*.bat` wrappers forward extra arguments (`%*`), so `.\scripts\test_cargo.bat -j 1 -- --test-threads=1` works as well.
The root `Cargo.toml` already sets `[profile.dev] debug = 0`.

### Build

```bash
# Frontend build
cd web/desktop && npm install && npm run build

# Rust build (CUDA default), from the repository root
cargo build --release -p logis-center
# Other backends
cargo build --release --no-default-features --features rocm     # or vulkan / metal
```

### Run

```bash
.\scripts\dev_cargo.bat      # .\scripts\dev_cargo_rocm.bat / dev_cargo_vulkan.bat (Development mode)
.\scripts\build_cargo.bat    # .\scripts\build_cargo_rocm.bat / build_cargo_vulkan.bat (Production build)
# The Tauri CLI finds the shell and the frontend through TAURI_APP_PATH=apps/desktop and
# TAURI_FRONTEND_PATH=web/desktop (the scripts set both).
```

### Test

```bash
# Windows
.\scripts\test_cargo.bat     # .\scripts\test_cargo_rocm.bat / test_cargo_vulkan.bat

# Linux (vulkan | cuda | rocm)
./scripts/test_linux.sh vulkan

# Frontend
cd web/desktop && npm test

# Pin check + regression gate (pins, reflection self-test, eval-clean audit, then lib tests of
# logis-schema / -bias / -pug / -search / -vision-doc / -llm with --no-default-features --offline)
python .github/scripts/verify-pins.py
python scripts/run_regression_gate.py            # --skip-cargo to run only the Python checks
```

Type-check only (`cargo check`): `.\scripts\check_cargo.bat` (`check_cargo_rocm.bat` / `check_cargo_vulkan.bat`).

### Model Download

Base models are downloaded from the Settings tab upon first launch: the originals of Qwen3-0.6B (1.5 GB), Qwen3.5-2B (4.5 GB) and
embeddinggemma-2 (1.5 GB) at a pinned commit, resumed after a break and accepted only when size and SHA-256 match (`apps/core/src/model_fetch.rs`).
The two language models are then converted to GGUF on this machine (`crates/logis-llm/src/base_gguf.rs`). Qwen3-0.6B always runs as Q8_0;
Qwen3.5-2B runs as Q8_0, or as Q4_K_M when the free VRAM is too small (`LOGIS_BASE_PRECISION=q8|q4` fixes it).
For manual downloads, place the original files in the [Model File Paths](#model-file-paths) directory specified above.

Stanza models are the format 2 export of [stanza-onnx-export](https://github.com/Qntology/stanza-onnx-export) (`onnx_final/<lang>/`), verified end to end
(raw text → tokens → MWT → POS → lemma → dependencies) against PyTorch Stanza for all 12 languages. The downloader reads `vocab.json` from
`huggingface.co/Qntology/stanza-<lang>` first and fetches the files it lists; a format 1 repository is reported as an error instead of being installed.
`LOGIS_STANZA_DIR=<folder>` makes the app read `<folder>/<lang>/` instead of the shared model folder (evaluation, development).
The runtime itself is `premium-discount-nlp`'s `stanza` (the same code this app had, byte-identical output on the 278 reference sentences); ONNX
Runtime is loaded at run time by full path (`ORT_DYLIB_PATH`, next to the executable, `<app data>/models/onnxruntime/`, or the library the build
prepared), never linked.

### Domain Dictionary (`bias.json` / `full_bias.json`)

Debug builds (`tauri dev`, `cargo test`) embed `crates/logis-bias/src/bias.json` (shared sections + Korean / English). Release builds (`tauri build`) embed
`crates/logis-bias/src/full_bias.json` (the same shared sections + every language section). Enable the `full-bias` Cargo feature to embed the full dictionary
in a debug build. `tests/it/bias_source.rs` checks that the shared sections of the two files stay identical.

`crates/logis-bias/src/lexicon_export.rs` compiles the loaded dictionary (base + overlay) into the NLP-NMS v4 `UnifiedLexiconAutomaton`
(`BIAS_LEXICON_AUTOMATON`, built lazily from `BIAS_DICT`), together with the Czech positive `ne-` roots. It is a library export; no app path reads it yet.

`Qwen/Qwen3.5-4B` is fetched automatically in the background on demand, then converted once to `runtime-q4km/model-q4km.gguf` (`READY.json`). Tasks stay non-blocking on Qwen3.5 2B while downloading (`LOGIS_LANG4B_WAIT_SECS=0`) and upgrade cached transliterations once 4B is ready. Set `LOGIS_KEEP_SAFETENSORS=0` to reclaim the original BF16 shards after verified conversion.

---

## License

Apache License 2.0

### Reference Model Licenses

| Project | Component | License |
| --- | --- | --- |
| [Qwen/Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B) | Multimodal | Apache-2.0 |
| [Qwen/Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) | Language Model | Apache-2.0 |
| [Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) | Language Engine (4B) | Apache-2.0 |
| [google/embeddinggemma-2](https://huggingface.co/google/embeddinggemma-2) | Unified text + vision embedding (current) | See the model card |
| [ibm-granite/granite-embedding-97m-multilingual-r2](https://huggingface.co/ibm-granite/granite-embedding-97m-multilingual-r2) | Previous embedding model (replaced by embeddinggemma-2 in #106; granite generation loops remain in `logis-llm`) | Apache-2.0 |
| [google/siglip2-so400m-patch16-naflex](https://huggingface.co/google/siglip2-so400m-patch16-naflex) | Previous vision encoder (replaced by the embeddinggemma-2 document-vision scan in #106) | Apache-2.0 |
| [stanfordnlp](https://huggingface.co/stanfordnlp) | NLP Model | Apache-2.0 |
| [jhqxxx/aha](https://github.com/jhqxxx/aha) | Qwen Inference Engine | Apache-2.0 |
| [ericlbuehler/mistral.rs](https://github.com/ericlbuehler/mistral.rs) | Granite Inference Engine | MIT |

### Open Source Libraries

#### Rust (`apps/`, `crates/`)

| Library | License |
| --- | --- |
| ahash | MIT OR Apache-2.0 |
| any_ascii | ISC |
| anyhow | MIT OR Apache-2.0 |
| arrow-array / arrow-schema | Apache-2.0 |
| base64 | MIT OR Apache-2.0 |
| boa_engine (local build) | MIT OR Unlicense |
| calamine | MIT |
| candle-core / candle-nn / candle-transformers / candle-flash-attn | MIT OR Apache-2.0 |
| candle-rocm-vulkan (Qntology fork, `rocm` feature) | MIT OR Apache-2.0 |
| chrono | MIT OR Apache-2.0 |
| chromiumoxide | MIT OR Apache-2.0 |
| csv | Unlicense OR MIT |
| dirs | MIT OR Apache-2.0 |
| direct-storage (local copy, Windows) | Apache-2.0 OR MIT |
| ego-tree | ISC |
| encoding_rs | (Apache-2.0 OR MIT) AND BSD-3-Clause |
| fantoccini | MIT OR Apache-2.0 |
| flate2 | MIT OR Apache-2.0 |
| futures | MIT OR Apache-2.0 |
| half | MIT OR Apache-2.0 |
| hmac / sha2 | MIT OR Apache-2.0 |
| image | MIT OR Apache-2.0 |
| io-uring (Linux) | MIT OR Apache-2.0 |
| lancedb | Apache-2.0 |
| libc | MIT OR Apache-2.0 |
| memmap2 | MIT OR Apache-2.0 |
| mimalloc | MIT |
| minijinja | Apache-2.0 |
| num | MIT OR Apache-2.0 |
| nvml-wrapper | MIT OR Apache-2.0 |
| once_cell | MIT OR Apache-2.0 |
| onnxruntime (premium-discount copy, runtime-loaded) | MIT OR Apache-2.0 |
| pdf-extract | MIT |
| quick-xml | MIT |
| rand / rand_chacha | MIT OR Apache-2.0 |
| rayon | MIT OR Apache-2.0 |
| rcgen | MIT OR Apache-2.0 |
| regex | MIT OR Apache-2.0 |
| reqwest | MIT OR Apache-2.0 |
| safetensors | Apache-2.0 |
| scraper | ISC |
| serde / serde_json | MIT OR Apache-2.0 |
| smallvec | MIT OR Apache-2.0 |
| sysinfo | MIT |
| tauri / tauri-build | MIT OR Apache-2.0 |
| tauri-plugin-dialog / -fs / -shell | MIT OR Apache-2.0 |
| tokenizers | Apache-2.0 |
| tokio | MIT |
| url | MIT OR Apache-2.0 |
| uuid | MIT OR Apache-2.0 |
| whatlang | MIT |
| which | MIT |
| windows / windows-sys | MIT OR Apache-2.0 |
| zeroize | Apache-2.0 OR MIT |
| zip | MIT |

#### Rust (`workers/` — Cloudflare Workers)

| Library | License |
| --- | --- |
| worker (workers-rs) / worker-build | Apache-2.0 |
| wasm-bindgen / wasm-bindgen-futures / js-sys | MIT OR Apache-2.0 |
| getrandom | MIT OR Apache-2.0 |
| hmac / sha2 / k256 | MIT OR Apache-2.0 |
| tiny-keccak | CC0-1.0 |
| selectors / cssparser | MPL-2.0 |
| scraper | ISC |
| serde_json / indexmap / url / regex | MIT OR Apache-2.0 |
| fancy-regex | MIT |
| ryu-js | Apache-2.0 OR BSL-1.0 |
| flate2 / miniz_oxide | MIT OR Apache-2.0 (miniz_oxide: MIT OR Zlib OR Apache-2.0) |

The HTML entity decode table in `workers/proxy/src/dom/entity_tree.rs` is generated from the `entities` package (BSD-2-Clause);
the tokenizer follows htmlparser2 (MIT).

#### JavaScript / TypeScript (`web/desktop`, `web/mobile`, `scripts/workers-diff`)

| Library | License |
| --- | --- |
| @tauri-apps/api / @tauri-apps/cli / @tauri-apps/plugin-* | MIT OR Apache-2.0 |
| vite | MIT |
| vitest | MIT |
| happy-dom | MIT |
| typescript | Apache-2.0 |
| wrangler | MIT OR Apache-2.0 |
| miniflare | MIT |
| esbuild | MIT |
| ethers (test harness only) | MIT |
| linkedom (test harness only) | ISC |
| pako (test harness only) | MIT AND Zlib |

### GPU Notices

#### CUDA Toolkit

This application utilizes the NVIDIA CUDA Toolkit.
Portions of this software are copyrighted by NVIDIA Corporation.
[NVIDIA CUDA Toolkit EULA](https://docs.nvidia.com/cuda/eula/index.html)

#### AMD ROCm

This application utilizes components from the AMD ROCm Platform.
Portions of this software are copyrighted by Advanced Micro Devices, Inc.
Licensed under the MIT License and/or Apache License 2.0.
[ROCm License](https://rocm.docs.amd.com/en/latest/about/license.html)

#### Microsoft DirectStorage

This application uses Microsoft DirectStorage 1.3.0 on Windows for fast KV cache block I/O.
See `apps/desktop/dstorage.license.txt` for license terms.

---

## Contributing

Issues and Pull Requests are always welcome.