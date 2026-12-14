"""
오라클 매니페스트 v3.2 (manifest.jsonl)
=====================================

기획서 §5.4. 자동 채점기(oracle_manifest.rs) 가 로컬 코어와 Cloudflare WASM
양쪽 결과와 견주는 유일한 대조 문서다. **한 줄 = 한(bundle)** 이고,
파일 경로·해시·기대값·금지값·하드 게이트를 전부 담는다.

v3.2 에서 v3.1 대비 추가된 것 (문서 스키마 기준):
  distractors[]          Tier-1 물리·구조 차폐 등재 (정답값 불변)
  handwritten_overrides[] 수기 정정 델타 원장 (원장 상태 전이 연산자)
  decoy_assertions{}     Tier-2 미끼 금지 바인딩 + 종단 수량 대사
  cross_track_parity{}   로컬↔WASM / Rust↔TS 동치성 요구
  hard_gates[]           7대 정적·동적 게이트
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict

SCHEMA_VERSION = "docs_nn_v3_2_realistic"

HARD_GATES = [
    "GATE_SCHEMA_PROMPT_59_DIFF_ZERO",        # PP-06 스키마↔프롬프트 차집합
    "GATE_MODE_CASE_CONTAMINATION_ZERO",      # tracking(commerce) vs TRACKING(shipping)
    "GATE_VERY_HIDDEN_SHEET_LEAK_ZERO",       # calamine SheetVisible 필터
    "GATE_CROSS_ROW_FALSE_POSITIVE_ZERO",     # 중첩 품목 행 스코프
    "GATE_DECOY_JOIN_CONTAMINATION_ZERO",     # Tier-2 미끼 바인딩
    "GATE_OUTBOUND_FORBIDDEN_ECHO_ZERO",      # 출구 위생 게이트 금지어 에코
    "GATE_LOCAL_WASM_DIGEST_PARITY",          # to_string_sorted SHA-256
]

# §5.4 예시와 동일한 키 순서를 유지한다(결정론적 직렬화).
FILE_KEYS = ["doc_id", "mode", "format", "expected_type", "vision_fallback", "path",
             "sha256", "bytes", "pages", "page_roles", "expected_segments",
             "distractors", "handwritten_overrides", "decoys", "void_status",
             "safe_number", "fields", "expected_extraction"]


def file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def file_entry(doc, root: str) -> dict:
    """DocRecord → manifest files[] 항목. 디스크 실체를 되읽어 해시를 박는다."""
    abspath = os.path.join(root, doc.path) if doc.path else ""
    exists = bool(abspath) and os.path.isfile(abspath)
    e = {
        "doc_id": doc.doc_id,
        "mode": doc.mode,
        "format": doc.fmt,
        "expected_type": doc.expected_type,
        "vision_fallback": doc.vision_fallback,
        "path": doc.path,
        "sha256": file_sha256(abspath) if exists else None,
        "bytes": os.path.getsize(abspath) if exists else 0,
    }
    if doc.pages:
        e["pages"] = doc.pages
    if doc.page_roles:
        e["page_roles"] = doc.page_roles
    if doc.expected_segments:
        e["expected_segments"] = doc.expected_segments
    if doc.distractors:
        e["distractors"] = list(doc.distractors)
    if doc.overrides:
        e["handwritten_overrides"] = [o.to_dict() for o in doc.overrides]
    if doc.decoys:
        e["decoys"] = [d.as_manifest_token() if hasattr(d, "as_manifest_token") else str(d)
                       for d in doc.decoys]
    if doc.void_status:
        e["void_status"] = doc.void_status
    if doc.fields:
        e["fields"] = {k: v for k, v in doc.fields.items() if isinstance(v, (str, int, float, bool))}
    if doc.extra.get("expected_extraction"):
        e["expected_extraction"] = doc.extra["expected_extraction"]
    return {k: v for k, v in e.items() if v not in (None, [], {}, 0) or k in ("doc_id", "mode", "format", "bytes")}


def build_bundle(L, root: str, split: str, notes: dict | None = None) -> dict:
    """Ledger → manifest.jsonl 한 줄."""
    notes = notes or {}
    files = [file_entry(d, root) for d in L.docs]
    decoy_assertions = {k: v for k, v in L.decoy_register.items()}
    if L.conservation:
        decoy_assertions["expected_reconciled_inventory"] = dict(L.conservation)
    must_ignore = []
    for d in L.docs:
        for pg in d.extra.get("must_ignore_pages", []):
            must_ignore.append({"doc_id": d.doc_id, "pages": [pg]})
    if must_ignore:
        decoy_assertions["must_ignore_pages"] = must_ignore

    bundle = {
        "schema_version": SCHEMA_VERSION,
        "bundle_id": L.bundle_id,
        "split": split,
        "seed": L.master_seed,
        "eval_now_ms": L.eval_now_ms,
        "axes": L.axes,
        "scenario": notes.get("scenario", ""),
        "domain": notes.get("domain", ""),
        "sub_category": notes.get("sub_category", ""),
        "topology": notes.get("topology", ""),          # N:N 토폴로지 설명
        "target_modules": notes.get("target_modules", []),
        "files": files,
        "expected_scopes": L.scopes,
        "decoy_assertions": decoy_assertions,
        "oracle_pass_criteria": notes.get("oracle_pass_criteria", []),
        "cross_track_parity": notes.get("cross_track_parity", {
            "require_pug_line_count_match": True,
            "require_rust_ts_lot_summary_match": True,
            "require_local_wasm_sorted_sha256_match": True,
            "require_sparse_tombstone_zero_ghost": True,
        }),
        "hard_gates": notes.get("hard_gates", HARD_GATES),
        "audit_findings": notes.get("audit_findings", {}),
    }
    return bundle


def write_jsonl(bundles: list[dict], path: str) -> int:
    """파일 해시까지 포함한 바이트를 정렬된 키 순서로 쓴다(to_string_sorted 규약)."""
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for b in bundles:
            f.write(json.dumps(b, ensure_ascii=False, sort_keys=True, separators=(",", ":")))
            f.write("\n")
    return len(bundles)


def read_jsonl(path: str) -> list[dict]:
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def digest(path: str) -> str:
    return file_sha256(path)
