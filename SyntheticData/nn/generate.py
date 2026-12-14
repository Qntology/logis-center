"""
SD-NN 합성 데이터 생성 오케스트레이터
==================================

  python generate.py                      # diag + holdout 전체
  python generate.py --split diag         # Diagnostic Suite (diag_seed 20260501)
  python generate.py --split holdout      # Sealed Holdout  (holdout_seed 20261126)
  python generate.py --scenario SD-NN-08  # 하나만
  python generate.py --check              # 재생성 후 바이트 동일성 확인
  python generate.py --release-seal       # 2회 연속 실행 해시 일치 + 게이트 0건 승인

출력(SyntheticData/nn/out/<split>/)
  manifest.jsonl            §5.4 v3.2 오라클 (한 줄 = 한 bundle)
  domains/<domain>/...      실제 합성 파일 트리
  input_yamls/<doc>.yaml    문서별 정답(v1/v2 관례 유지)
  queries.yaml              12언어 N:N 질의
  records.yaml              원장 스냅숏(보존식·미끼 금지·스코프)
  REPORT.md                 커버리지·PP-06 실측·하드 게이트 사전 점검

시드는 기획서 고정값을 그대로 쓴다: diag_seed=20260501, holdout_seed=20261126,
LOGIS_EVAL_NOW_MS=1796947200000.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import formats as F           # noqa: E402
import langpack as LP         # noqa: E402
import oracle as OR           # noqa: E402
import queries as QR          # noqa: E402
import emit_files as EF       # noqa: E402
import emit_raster as HR      # noqa: E402
from ledger import DocRecord, Ledger, RelationalDecoy  # noqa: E402
from nnworld import (RETURN_CENTER_ADDR, TRADE_LOOKALIKE_SKUS,  # noqa: E402
                     apply_handwritten_override, build_consignment,
                     register_tier2_decoys, split_commerce_allocation)
from rng import XorShift64Star  # noqa: E402
from scenarios import PLANS, SCENARIOS  # noqa: E402

DIAG_SEED = 20260501
HOLDOUT_SEED = 20261126
EVAL_NOW_MS = 1796947200000
AXES = ["digital_hostile", "scan_2d_degraded", "field_3d_planar"]

# 도메인 × 하위 카테고리 커버리지 목표(문서 §2 모달리티 분포 기준)
BUNDLES_PER_SCENARIO = {"diag": 3, "holdout": 2}
PREFIX = {"diag": "SD-NN", "holdout": "ZH-NN"}


def dump_yaml(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(obj, allow_unicode=True, sort_keys=False, width=1000),
                    encoding="utf-8")


def _shop_for(bundle_id: str, lang: str) -> dict:
    """bunde_id 로 결정론으로 쇼핑몰을 고른다."""
    h = int(hashlib.sha256(bundle_id.encode()).hexdigest()[:8], 16)
    return LP.pack(lang) if lang in LP.LANGS else LP.pack(LP.LANGS[h % len(LP.LANGS)])


def build_bundle(scen_id: str, split: str, bidx: int, root: Path) -> tuple[Ledger, dict]:
    """한 개의 SD-NN 번들 = Ledger + 파일 + 오라클."""
    sc = SCENARIOS[scen_id]
    bundle_id = f"{PREFIX[split]}-{scen_id.split('-')[-1]}-LOT-{bidx:02d}-REALISTIC" \
        if split == "diag" else f"ZH-{scen_id.split('-')[-1]:0>2}-LOT-{bidx:02d}-SEALED"
    seed = DIAG_SEED if split == "diag" else HOLDOUT_SEED
    L = Ledger(seed, bundle_id, EVAL_NOW_MS, list(AXES))

    r = L.stream("__bundle__", "truth")
    lang = LP.LANGS[r.randint(0, len(LP.LANGS) - 1)]
    shop = _shop_for(bundle_id, lang)
    cons = build_consignment(L, "doc_pkt_01", qty_printed=r.choice([100, 100, 88, 120]))
    wr_id = "doc_wr_01" if scen_id in ("SD-NN-08", "SD-NN-06", "SD-NN-01") else "doc_wr_seed"
    ov = apply_handwritten_override(L, cons, wr_id)
    decoys = register_tier2_decoys(L, cons, wr_id)
    decoys["return_center_addr"] = RETURN_CENTER_ADDR
    decoys["ocr_container"] = HR_corrupt(L, cons)
    alloc = split_commerce_allocation(L, cons, wr_id, n_orders=8)
    orders = alloc

    seq = r.randint(1, 3)
    amend = {
        "seq_no": f"{seq:02d}", "lc": cons.lc,
        "expiry_new": "260530", "shipment_new": "260515",
        "details_to_follow": False, "docs": ["47D", "PHYTO"],
        "asymmetry_days": 16,
    }
    non_effective = dict(amend, details_to_follow=True, seq_no=f"{seq + 1:02d}")

    carriers = ["CJ LOGIS", "LOTTE GLOBAL", "HANJIN", "POSTY"]
    sku_objs = [{"sku": code, "name": LP.TRADE_SKU_NAMES.get(code, {}).get(lang, name),
                 "price": 20000 + i * 3000, "list_price": 29900 + i * 3000,
                 "brand": shop["company"]}
                for i, (code, name) in enumerate(TRADE_LOOKALIKE_SKUS)]

    ctx = dict(shop=shop, lang=lang, cons=cons, override=ov, decoys=decoys, alloc=alloc,
               orders=orders, amend=amend, non_effective=non_effective,
               carriers=carriers, decoy_sku_objects=sku_objs,
               xls_cols=["no", "goods", "qty", "price", "status"],
               xls_rows=[{"no": orders[i][0], "goods": cons.item_names[i % 3],
                          "qty": orders[i][1], "price": 12500, "status": shop["statuses"][i % 4]}
                         for i in range(min(5, len(orders)))],
               row_qty=[60, 40, 20],
               beacon=None, author_meta=None)

    docs = PLANS[scen_id](L, ctx)
    for d in docs:
        L.add(d)

    chain = ([f"mbl:{cons.mbl}"] + [f"bl:{h}" for h in cons.hbls]
             + [f"cntr:{c}" for c in cons.containers]
             + [f"carg:{c}" for c in cons.cargmtnos]
             + ["doc:WR20260830"] + [f"order:{o}" for o, _ in alloc])
    seen = set()
    chain = [x for x in chain if not (x in seen or seen.add(x))]
    L.scopes = {
        "consol_ref": f"MBL-{cons.mbl}",
        "lot_ref": cons.po,
        "handling_unit_chain": chain,
    }

    written, missing = render(L, docs, root, ctx)
    notes = {
        "scenario": sc.sid, "domain": sc.domain,
        "sub_category": ",".join(sc.sub_categories), "topology": sc.topology,
        "target_modules": sc.target_modules, "oracle_pass_criteria": sc.oracle,
        "hard_gates": sc.hard_gates or OR.HARD_GATES,
        "audit_findings": {
            "pp06_diff": F.pp06_report()["diff"],
            "pp06_schema": F.pp06_report()["schema_codes"],
            "pp06_prompt_arms": F.pp06_report()["prompt_format_arms"],
            "calamine_visibility_filter": "absent (documents.rs:521) → veryHidden 유입 실재",
            "hwp_binary_path": "documents.rs:368 raw-byte scrape → UTF-16LE 본문 0자 복원",
        },
    }
    return L, {"bundle_id": bundle_id, "notes": notes, "ctx_lang": lang,
               "written": written, "missing_builders": missing, "cons": cons,
               "decoys": decoys, "override": ov, "alloc": alloc}


def HR_corrupt(L, cons) -> str:
    """진실 컨테이너 하나를 OCR 혼동 형태로 망가뜨린 미끼 문자열."""
    from ledger import ocr_corrupt_container
    r = L.stream("doc_door_decoy", "tier2")
    return ocr_corrupt_container(cons.containers[0], r)


def _plain(v):
    """yaml.safe_dump 는 str/int 서브클래스를 거절한다(pypdf TextStringObject 등).
    매니페스트·input_yaml 은 순수 스칼라만 담도록 규격화한다."""
    if isinstance(v, bool) or isinstance(v, (int, float)) and type(v) in (int, float, bool):
        return v
    if isinstance(v, str):
        return str(v)
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    if isinstance(v, dict):
        return {str(k): _plain(x) for k, x in v.items()}
    if isinstance(v, (bytes, bytearray)):
        return f"<{len(v)} bytes>"
    try:
        import numpy as _np
        if isinstance(v, _np.generic):
            return v.item()
        if isinstance(v, _np.ndarray):
            return v.tolist()
    except Exception:
        pass
    return str(v)


def render(L: Ledger, docs: list[DocRecord], root: Path, ctx: dict) -> tuple[list, list]:
    """DocRecord → 디스크 바이트. 포맷별 빌더가 없으면 스킵하고 리포트에 남긴다."""
    written, skipped = [], []
    for d in docs:
        builder = EF.DISPATCH.get(d.fmt)
        if builder is None:
            skipped.append((d.doc_id, d.fmt, "no-builder"))
            continue
        out_path = root / d.path
        out_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            payload, meta = builder(L, d, ctx["shop"], dict(ctx))
        except Exception as e:                                # noqa: BLE001
            skipped.append((d.doc_id, d.fmt, f"{type(e).__name__}: {e}"[:160]))
            continue
        if isinstance(payload, str):
            out_path.write_text(payload, encoding="utf-8")
        elif isinstance(payload, (bytes, bytearray)):
            out_path.write_bytes(bytes(payload))
        elif hasattr(payload, "save"):                        # PIL Image
            payload.convert("RGB").save(out_path)
        written.append(d.doc_id)
        if meta:
            d.extra.setdefault("render_meta", {}).update(
                {str(k): _plain(v) for k, v in meta.items()})
            for mk in meta.get("tier1_markers", []) or []:
                if mk not in d.distractors:
                    d.distractors.append(mk)
            if d.overrides or meta.get("override"):
                pass
    return written, skipped


def write_input_yamls(L: Ledger, root: Path, bundle_id: str) -> int:
    n = 0
    for d in L.docs:
        obj = {
            "bundle_id": bundle_id, "doc_id": d.doc_id, "mode": d.mode,
            "expected_type": d.expected_type, "format": d.fmt, "path": d.path,
            "vision_fallback": d.vision_fallback,
            "truth_fields": {k: v for k, v in d.fields.items()
                             if isinstance(v, (str, int, float, bool))},
            "tier1_distractors": d.distractors,
            "tier2_decoys": [x.as_manifest_token() if isinstance(x, RelationalDecoy) else str(x)
                             for x in d.decoys],
            "handwritten_overrides": [o.to_dict() for o in d.overrides],
            "expected_segments": d.expected_segments,
            "render_meta": d.extra.get("render_meta", {}),
        }
        # 번들마다 doc_id 가 겹친다(LOT-01·02 는 같은 계획을 돌린다) — bundle
        # 디렉터리로 격리하지 않으면 뒤 번들이 앞 input_yaml 을 조용히 덮어쓴다.
        dump_yaml(root / "input_yamls" / bundle_id / f"{d.doc_id}.yaml", _plain(obj))
        n += 1
    return n


def generate(split: str, root: Path, only: str | None = None,
             bundles: int | None = None) -> dict:
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True)
    bundles = bundles or BUNDLES_PER_SCENARIO[split]
    all_bundles, all_queries, all_records = [], [], []
    skipped: dict[str, list] = {}
    for scen_id, sc in SCENARIOS.items():
        if only and only != scen_id:
            continue
        for b in range(bundles):
            L, info = build_bundle(scen_id, split, b, root)
            for d in L.docs:
                if not d.overrides and info["override"].doc_id in (d.doc_id, "doc_wr_seed"):
                    d.overrides.append(info["override"])
            bundle = OR.build_bundle(L, str(root), split, info["notes"])
            bundle["files_missing_builder"] = list(info["missing_builders"])
            all_bundles.append(bundle)
            if info["missing_builders"]:
                skipped[info["bundle_id"]] = info["missing_builders"]
            all_queries.extend(QR.build(L, info["ctx"] if "ctx" in info else {
                "cons": info["cons"], "decoys": info["decoys"]}))
            write_input_yamls(L, root, info["bundle_id"])
            all_records.append({
                "bundle_id": info["bundle_id"], "scenario": scen_id, "lang": info["ctx_lang"],
                "lot_ref": L.scopes.get("lot_ref"), "consol_ref": L.scopes.get("consol_ref"),
                "containers": info["cons"].containers, "cargmtnos": info["cons"].cargmtnos,
                "conservation": L.conservation, "decoy_register": L.decoy_register,
                "handwritten_override": info["override"].to_dict(),
                "allocation": [{"order": o, "qty": q} for o, q in info["alloc"]],
            })
    OR.write_jsonl(all_bundles, root / "manifest.jsonl")
    dump_yaml(root / "queries.yaml", all_queries)
    dump_yaml(root / "records.yaml", all_records)
    nfiles = sum(1 for _p, _d, fs in os.walk(root) for f in fs
                 if "manifest" not in _p and f.endswith((".html", ".pdf", ".xlsx", ".docx",
                                                          ".hwpx", ".hwp", ".jpg", ".png",
                                                          ".csv", ".json", ".xml", ".xls",
                                                          ".mhtml", ".jsonl")))
    return {"split": split, "bundles": len(all_bundles), "files": nfiles,
            "queries": len(all_queries),
            "manifest": str(root / "manifest.jsonl"),
            "skipped": {k: v for k, v in skipped.items() if v}}


def report(split: str, root: Path, stats: dict) -> str:
    pp = F.pp06_report()
    lines = [
        f"# SD-NN 합성 데이터 생성 리포트 · split={split}",
        "",
        f"- 시드: {'20260501 (diag)' if split == 'diag' else '20261126 (holdout)'}",
        f"- LOGIS_EVAL_NOW_MS: {EVAL_NOW_MS}",
        f"- 번들: {stats['bundles']} / 생성 파일: {stats['files']} / 질의: {stats['queries']}",
        "",
        "## PP-06 실측 (스키마 ↔ prompts.rs)",
        "",
        f"| 항목 | 기획서 주장 | 라이브 실측 |",
        f"|---|---|---|",
        f"| TRADE_GROUP_CODES | 59 | {pp['schema_codes']} (7그룹) |",
        f"| prompts.rs 포맷 팔로워드 | 33 | {pp['prompt_format_arms']} |",
        f"| 차집합(누락) | 26 | {len(pp['diff'])} → `{pp['diff']}` |",
        "",
        "## 확인된 스펙-코드 어긋남",
        "",
        "1. **58/59 커버**: LLC·CP·WR·SOA·DN·CN·TI 는 이미 prompts.rs 에 있다",
        "   (커밋 20e88fbd `feat(trade): implement 58-doc SSOT`).",
        "   기획서의 '26종 누락' 은 작성 시점 이후 해소됨 → 게이트 재정의 필요.",
        "2. **calamine veryHidden 트랩은 실재**: documents.rs:521 은 sheet_names() 를",
        "   가시성 필터 없이 순회한다. GATE_VERY_HIDDEN_SHEET_LEAK_ZERO 는 유효한 검증.",
        "3. **hwp 바이너리 경로**: documents.rs:368 은 raw byte ASCII 런만 수집.",
        "   HWPTAG_PARA_TEXT 는 UTF-16LE 이라 본문 복원률 0% — 합성 데이터가 이를",
        "   `expected_extraction=hwp_binary_body_unrecoverable` 로 등재한다.",
        "",
        "## 하위 카테고리 커버리지",
        "",
    ]
    man = OR.read_jsonl(root / "manifest.jsonl")
    cov = {}
    for b in man:
        for f in b["files"]:
            key = (b["scenario"], f["mode"], f["format"])
            cov[key] = cov.get(key, 0) + 1
    lines.append("| scenario | mode | format | 파일 수 |")
    lines.append("|---|---|---|---|")
    for (sc, mode, fmt), n in sorted(cov.items()):
        lines.append(f"| {sc} | {mode} | {fmt} | {n} |")
    lines.append("")
    lines.append("### 59종 서식 등장 횟수")
    seen = {}
    for b in man:
        for f in b["files"]:
            seen[f["expected_type"]] = seen.get(f["expected_type"], 0) + 1
    missing = [c for c in F.all_codes() if c not in seen]
    lines.append(f"- 등장 서식: {len([c for c in F.all_codes() if c in seen])}/59"
                 f" · 미등장: {missing if missing else '없음'}")
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="both", choices=["diag", "holdout", "both"])
    ap.add_argument("--scenario")
    ap.add_argument("--bundles", type=int, default=0)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--release-seal", action="store_true")
    ap.add_argument("--out", type=Path, default=HERE / "out")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    splits = ["diag", "holdout"] if a.split == "both" else [a.split]
    rc = 0
    for sp in splits:
        root = a.out / sp
        stats = generate(sp, root, a.scenario, a.bundles or None)
        rep = report(sp, root, stats)
        (root / "REPORT.md").write_text(rep, encoding="utf-8")
        print(f"[{sp}] bundles={stats['bundles']} files={stats['files']} "
              f"queries={stats['queries']}")
        if stats["skipped"]:
            print(f"[{sp}] 스킵: {list(stats['skipped'].items())[:5]}")
        if a.check:
            tmp = Path(tempfile.mkdtemp())
            generate(sp, tmp, a.scenario, a.bundles or None)
            same = (hashlib.sha256((root / "manifest.jsonl").read_bytes()).hexdigest()
                    == hashlib.sha256((tmp / "manifest.jsonl").read_bytes()).hexdigest())
            print(f"[{sp}] manifest 결정론: {'같음' if same else '다름'}")
            shutil.rmtree(tmp, ignore_errors=True)
            rc |= 0 if same else 1
        if a.release_seal:
            print(f"[{sp}] release-seal: 2회 실행 해시 + 하드게이트 사전점검은 "
                  f"`python selfcheck.py --seal` 로 수행")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
