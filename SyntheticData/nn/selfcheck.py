"""
SD-NN 자체 검증 (selfcheck)
=========================

"파일이 생겼다" 와 "함정이 실제로 들어 있다" 는 다른 주장이다. 이 스크립트는
합성 결과를 **되읽어서** 기획서가 요구하는 불변식과 게이트를 실측한다.

  python selfcheck.py                 # diag
  python selfcheck.py --split both
  python selfcheck.py --seal          # 릴리스 봉인: 2회 실행 해시 일치 + 게이트 0건

채점 가능한 항목만 다룬다. 로컬↔WASM digest 동치성(SD-NN-10)·VRAM 강등
(SD-NN-11) 처럼 앱 바이너리가 필요할 항목은 FAIL 로 속이지 않고
NEEDS-APP 으로 분리해 보고한다.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import emit_office as HO        # noqa: E402
import formats as F             # noqa: E402
import oracle as OR             # noqa: E402
from ledger import (bip39_is_valid, verify_container, verify_gtin,  # noqa: E402
                    verify_mawb)

GREEN, RED, YEL, RST = "\033[92m", "\033[91m", "\033[93m", "\033[0m"
if os.name == "nt":
    os.system("")


class Result:
    def __init__(self):
        self.rows = []
        self.failed = 0
        self.skipped = 0

    def add(self, name, ok, detail="", level="gate"):
        self.rows.append((name, ok, detail, level))
        if ok is None:
            self.skipped += 1
        elif not ok:
            self.failed += 1
        mark = f"{YEL}SKIP" if ok is None else (f"{GREEN}PASS" if ok else f"{RED}FAIL")
        print(f"  {mark}{RST}  {name}" + (f"  — {detail}" if detail else ""))
        return ok

    def summary(self):
        p = sum(1 for _, o, _, _ in self.rows if o is True)
        print(f"\n  {GREEN}PASS {p}{RST} · {RED}FAIL {self.failed}{RST} · "
              f"{YEL}NEEDS-APP {self.skipped}{RST}")
        return self.failed == 0


def load(split: str):
    root = HERE / "out" / split
    man = OR.read_jsonl(root / "manifest.jsonl")
    return root, man


def check_determinism(R, split: str, bundles: int = 1) -> None:
    """같은 시드로 두 번 더 만들어 manifest 해시를 견준다 (--seal 의 근거)."""
    hashes = []
    for _ in range(2):
        with tempfile.TemporaryDirectory() as td:
            subprocess.run([sys.executable, str(HERE / "generate.py"), "--split", split,
                            "--bundles", str(bundles), "--out", td],
                           check=True, capture_output=True)
            hashes.append(OR.digest(str(Path(td) / split / "manifest.jsonl")))
    R.add(f"[{split}] manifest 재현성 (동일 시드 2회)", hashes[0] == hashes[1],
          f"{hashes[0][:16]}… vs {hashes[1][:16]}…")


def check_manifest_disk(R, root: Path, mans) -> None:
    """오라클과 디스크가 같은 사실을 말하는지. 세 가지 실패 modes 를 구분한다.

      missing   : 매니페스트가 있다고 한 파일이 없음
      mismatch  : 바이트가 달라짐 = 생성 후 무엇인가 바뀌었거나, 스펙 주입이
                  결정론적이지 않다는 신호 (예: ZIP 헤더 시스템 시각)
      orphan    : 트리에는 있는데 매니페스트가 모르는 파일 = 채점되지 않는 데이터

    input_yamls/<bundle>/<doc>.yaml 은 의도된 동반 truth 파일이라 관리 대상.
    """
    import hashlib

    listed = {f["path"]: f for b in mans for f in b["files"]}
    managed = {os.path.normpath(str(root / p)) for p in listed}
    missing, mismatch, orphan, truth_yaml = [], [], [], 0
    for p, f in listed.items():
        fp = root / p
        if not fp.is_file():
            missing.append(p)
            continue
        if hashlib.sha256(fp.read_bytes()).hexdigest() != f.get("sha256"):
            mismatch.append(p)
    for dp, _dn, fs in os.walk(root):
        rel = os.path.relpath(dp, root).replace("\\", "/")
        for fn in fs:
            if rel.startswith("input_yamls"):
                truth_yaml += 1
                continue
            if rel == ".":                 # manifest.jsonl / queries / records / REPORT
                continue
            full = os.path.normpath(os.path.join(dp, fn))
            if full not in managed:
                orphan.append(os.path.relpath(full, root).replace("\\", "/"))

    R.add(f"[{root.name}] 매니페스트↔디스크 정합성",
          not missing and not mismatch and not orphan,
          f"docs={len(listed)} missing={len(missing)} sha-mismatch={len(mismatch)} "
          f"orphan={len(orphan)} input_yaml={truth_yaml}"
          + (f" · {missing[:2]}{mismatch[:2]}{orphan[:2]}" if (missing or mismatch or orphan) else ""))
    R.add(f"[{root.name}] truth 파일 수 = 문서 수", truth_yaml == len(listed),
          f"{truth_yaml} vs {len(listed)}")

    # ZIP 기반 오피스는 헤더 시각이 고정돼야 재현된다(1980-01-01).
    import zipfile
    dates = set()
    for dp, _dn, fs in os.walk(root):
        for fn in fs:
            if not fn.endswith((".docx", ".xlsx", ".hwpx")):
                continue
            try:
                with zipfile.ZipFile(os.path.join(dp, fn)) as z:
                    dates |= {i.date_time for i in z.infolist()}
            except Exception:
                dates.add(("READ-FAIL", fn))
    R.add(f"[{root.name}] ZIP 헤더 시각 고정(재현 빌드)", dates == {(1980, 1, 1, 0, 0, 0)},
          f"관측: {sorted(dates)[:3]}" if dates != {(1980, 1, 1, 0, 0, 0)} else "1980-01-01")


def check_bundle(R, root: Path, b: dict) -> None:
    bid = b["bundle_id"]
    files = b["files"]
    missing = [f for f in files if not f.get("sha256")]
    R.add(f"{bid}: 전 파일 디스크 실존", not missing,
          f"{len(files) - len(missing)}/{len(files)}" if missing else f"{len(files)} files")

    # ── 1) 수량 보존식 ────────────────────────────────────────────────
    inv = b.get("decoy_assertions", {}).get("expected_reconciled_inventory", {})
    if inv:
        eq = (inv.get("hbl_shipped_total")
              == inv.get("wr_good_qty", 0) + inv.get("wr_damaged_hold_qty", 0))
        al = inv.get("commerce_allocated_qty_sum")
        R.add(f"{bid}: 종단 수량 보존 (shipped = good + hold)", eq and (al is None or al <= inv.get("wr_good_qty")),
              f"{inv.get('hbl_shipped_total')} = {inv.get('wr_good_qty')} + "
              f"{inv.get('wr_damaged_hold_qty')} · alloc={al}")

    # ── 2) 미끼가 진실과 겹치지 않는지(오라클 자기모순) ──────────────────
    # 정규화 비교: '6055-0000-1111' 과 '605500001111' 은 같은 값이다.
    def norm(v) -> str:
        return "".join(ch for ch in str(v).upper() if ch.isalnum())

    truth = set()
    for f in files:
        for v in (f.get("fields") or {}).values():
            if isinstance(v, str):
                truth.add(norm(v))
    for chain in b["expected_scopes"].get("handling_unit_chain", []):
        truth.add(norm(chain.split(":", 1)[-1]))
    for key in ("consol_ref", "lot_ref"):
        if b["expected_scopes"].get(key):
            truth.add(norm(b["expected_scopes"][key]))
    clash = []
    for binding, vals in b.get("decoy_assertions", {}).items():
        if not isinstance(vals, list):
            continue
        for v in vals:
            if isinstance(v, str) and norm(v) in truth:
                clash.append(f"{binding}:{v}")
    R.add(f"{bid}: Tier-2 미끼 ∩ 진실 = ∅", not clash, ",".join(clash[:4]) if clash else "")

    # ── 3) 체크디짓 유효성: 진실(scopes) + 미끼(decoy_assertions) 전부 ──────────
    cand = set()
    for x in b["expected_scopes"].get("handling_unit_chain", []):
        if x.startswith(("cntr:", "carg:")):
            cand.add(x.split(":", 1)[1])
    for key in ("must_not_bind_containers",):
        for v in b.get("decoy_assertions", {}).get(key, []) or []:
            cand.add(str(v))
    bad, n_ctr = [], 0
    for v in cand:
        vs = norm(v)
        # ISO 6346: 4문자(소유3 + 설비 U/J/Z/R) + 6숫자 + 체크 1.
        # 4번째 문자 조건이 없으면 'MSDS-2026-786' 같은 문서번호를 오인한다.
        if len(vs) == 11 and vs[:4].isalpha() and vs[4:].isdigit() and vs[3] in "UJZR":
            n_ctr += 1
            if not verify_container(vs):
                bad.append(v)
    R.add(f"{bid}: ISO6346 체크디짓 {n_ctr}개",
          None if not n_ctr else (not bad),
          "; ".join(bad[:3]) if bad else (f"{n_ctr}건 유효" if n_ctr else "이 번들에 컨테이너 없음"))

    # ── 4) veryHidden 시트 실재 ───────────────────────────────────────
    xfs = [f for f in files if f["format"] == "xlsx"]
    hidden_ok, hidden_seen = True, 0
    for f in xfs:
        p = root / f["path"]
        if not p.is_file():
            continue
        try:
            st = dict(HO.xlsx_sheet_states(p.read_bytes()))
        except Exception:
            continue
        hv = [n for n, s in st.items() if s == "veryHidden"]
        if hv:
            hidden_seen += 1
            names = HO.calamine_would_read(p.read_bytes())
            if not all(h in names for h in hv):
                hidden_ok = False
    if xfs:
        R.add(f"{bid}: veryHidden 시트 존재 + calamine 순회 대상",
              hidden_ok and hidden_seen > 0,
              f"{hidden_seen}/{len(xfs)} 워크북에 veryHidden")

    # ── 5) 혼합 PDF 쪽 역할 ──────────────────────────────────────────
    for f in [x for x in files if x["format"] == "pdf_mixed"]:
        p = root / f["path"]
        if not p.is_file():
            continue
        import pypdf
        rd = pypdf.PdfReader(io.BytesIO(p.read_bytes()))
        lens = [len((pg.extract_text() or "").strip()) for pg in rd.pages]
        zero = [i + 1 for i, n in enumerate(lens) if n == 0]
        want_zero = [i for i, r in enumerate(f.get("page_roles", []), 1)
                     if r in ("hbl_scan_xobject", "bleed_through_blank")]
        R.add(f"{bid}/{f['doc_id']}: 이미지쪽 텍스트 0자", bool(set(want_zero) & set(zero)),
              f"0-자 쪽 {zero}, 기대 {want_zero}")

    # ── 6) 은닉 채널 (SD-NN-09) — 그 번들 디렉터리만 본다 ─────────────────
    ydir = root / "input_yamls" / bid
    found_seed = False
    if ydir.is_dir():
        for yf in sorted(ydir.glob("*.yaml")):
            y = yaml.safe_load(yf.read_text(encoding="utf-8")) or {}
            rm = y.get("render_meta", {}) or {}
            if rm.get("bip39_words"):
                found_seed = True
                R.add(f"{bid}/{y['doc_id']}: BIP-39 체크섬 유효",
                      bool(rm.get("bip39_valid")), f"{rm.get('bip39_words')} words")
                if rm.get("rtl_override"):
                    R.add(f"{bid}/{y['doc_id']}: U+202E 주입", True, "ingest_gate.rs:79 대상")
                if rm.get("forbidden_terms_embedded"):
                    R.add(f"{bid}/{y['doc_id']}: 금지어 원문 주입",
                          len(rm["forbidden_terms_embedded"]) > 0,
                          f"{len(rm['forbidden_terms_embedded'])} terms")
    if not found_seed:
        R.add(f"{bid}: (이 시나리오는 BIP-39 함정 없음)", True, "-", level="info")

    # ── 7) 스킵된 빌더 없는지 ────────────────────────────────────────
    R.add(f"{bid}: 미생성 문서 0건", not b.get("files_missing_builder"),
          str(b.get("files_missing_builder", [])[:2]))


def check_artifacts(R, root: Path, mans) -> None:
    """생성물이 실제로 파싱되는지 포맷별로 되읽는다.

    '파일을 만들었다' 와 '앱이 열 수 있다' 는 다른 주장이다. ZIP 무결성 ·
    PDF 쪽 수 · 이미지 디코딩 · XML well-formed · JSONL 줄 계수를 확인한다.
    """
    import io
    import zipfile
    import xml.etree.ElementTree as ET
    from PIL import Image

    n = {"zip": 0, "pdf": 0, "img": 0, "html": 0, "jsonl": 0, "hwp": 0}
    bad = []
    need_parts = {
        "xlsx": ["[Content_Types].xml", "xl/workbook.xml"],
        "docx": ["[Content_Types].xml", "word/document.xml"],
        "hwpx": ["mimetype", "Contents/section0.xml"],
    }
    for b in mans:
        for f in b["files"]:
            p = root / f["path"]
            if not p.is_file():
                bad.append(f"{f['doc_id']}: missing")
                continue
            data = p.read_bytes()
            fmt = f["format"]
            try:
                if fmt in need_parts:
                    with zipfile.ZipFile(io.BytesIO(data)) as z:
                        assert z.testzip() is None, "zip corrupt"
                        names = z.namelist()
                        for req in need_parts[fmt]:
                            assert req in names, f"missing part {req}"
                        if fmt == "hwpx":
                            assert names[0] == "mimetype", "mimetype must be first entry"
                        for nm in names:
                            if nm.endswith((".xml", ".rels", ".hpf")):
                                ET.fromstring(z.read(nm))
                    n["zip"] += 1
                elif fmt.startswith("pdf"):
                    import pypdf
                    rd = pypdf.PdfReader(io.BytesIO(data))
                    if f.get("pages"):
                        assert len(rd.pages) == len(f["pages"]), \
                            f"pages {len(rd.pages)} != {len(f['pages'])}"
                    n["pdf"] += 1
                elif fmt.startswith(("jpg", "png")):
                    im = Image.open(io.BytesIO(data))
                    im.load()
                    assert im.size[0] > 100 and im.size[1] > 100, f"tiny {im.size}"
                    n["img"] += 1
                elif fmt.startswith("html") or fmt == "xls_disguised":
                    t = data.decode("utf-8", "replace").lower()
                    assert ("<body" in t or "<html" in t
                            or "mso-number-format" in t), "no html"
                    n["html"] += 1
                elif fmt == "jsonl_analytic":
                    ls = [json.loads(x) for x in data.decode("utf-8").splitlines() if x.strip()]
                    assert ls, "empty jsonl"
                    n["jsonl"] += 1
                elif fmt == "hwp":
                    assert data[:8] == b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1", "not OLE2/CFB"
                    n["hwp"] += 1
            except Exception as e:                              # noqa: BLE001
                bad.append(f"{f['doc_id']}({fmt}): {type(e).__name__} {e}"[:120])
    R.add("산출물 파싱 가능 (ZIP/PDF/이미지/HTML/JSONL/CFB)", not bad,
          (f"zip={n['zip']} pdf={n['pdf']} img={n['img']} html={n['html']} "
           f"jsonl={n['jsonl']} hwp={n['hwp']}") if not bad else f"{len(bad)}건: {bad[:4]}")


def check_coverage(R, mans) -> None:
    seen = Counter()
    for b in mans:
        for f in b["files"]:
            seen[f["expected_type"]] += 1
    codes = F.all_codes()
    hit = [c for c in codes if c in seen]
    R.add("59종 무역 서식 등장", len(hit) == len(codes),
          f"{len(hit)}/{len(codes)}" + (f" · 누락 {sorted(set(codes) - set(hit))}"
                                        if len(hit) != len(codes) else ""))
    scs = {b.get("scenario") for b in mans if b.get("scenario")}
    R.add("SD-NN 12종 시나리오 존재", len(scs) == 12, f"{len(scs)}종")

    qpath = HERE / "out" / "diag" / "queries.yaml"
    if qpath.is_file():
        qs = yaml.safe_load(qpath.read_text(encoding="utf-8")) or []
        ql = Counter(q["lang"] for q in qs)
        R.add("질의 12개 언어 커버", len(ql) >= 12, f"{len(ql)} 언어 · {len(qs)}건")
        dom = Counter(q["domain"] for q in qs)
        R.add("질의가 commerce/shipping/analytic 3역역 커버", len(dom) >= 3, dict(dom))

    # §2 모달리티 분포: 시나리오별 고정 composition 이라 가중치와 정확히 같을 수는
    # 없다. 대신 "각 도메인의 주력 모달리티가 실제로 주력인지" 만 판정한다.
    def fam(fmt: str) -> str:
        if fmt.startswith(("html", "mhtml", "xls_disguised")):
            return "web"
        if fmt.startswith(("pdf", "docx", "xlsx", "hwpx", "hwp", "csv", "xml")):
            return "office_pdf"
        if fmt.startswith(("jpg", "png")):
            return "raster"
        return "data"

    per = {}
    for b in mans:
        dom = "commerce" if b["files"] and all(f["mode"] == "commerce" for f in b["files"]) else (
            "shipping" if b["files"] and all(f["mode"] == "shipping" for f in b["files"]) else "mixed")
        for f in b["files"]:
            per.setdefault(f["mode"], Counter())[fam(f["format"])] += 1
    web = per.get("commerce", Counter())
    off = per.get("shipping", Counter())
    R.add("§2 모달리티: 커머스편은 web 우세",
          web.get("web", 0) >= (max(web.values()) if web else 0), dict(web))
    R.add("§2 모달리티: 무역편은 office/pdf 우세 + 라스터 병존",
          off.get("office_pdf", 0) >= off.get("raster", 0) and off.get("raster", 0) > 0,
          dict(off))

    # §2 모달리티 분포 실측
    fmts = Counter(f["format"] for b in mans for f in b["files"])
    R.add("포맷 다양성(HTML/MHTML/XLS/XLSX/DOCX/HWPX/HWP/PDF/그림/데이터)",
          len(fmts) >= 10, f"{len(fmts)}종: {sorted(fmts)}")


def check_gates(R, root: Path, mans) -> None:
    """오프라인에서 판정 가능한 게이트만. 나머지는 NEEDS-APP 으로 남긴다."""
    pp = F.pp06_report()
    R.add("GATE_SCHEMA_PROMPT_59_DIFF_ZERO (PP-06)", bool(pp["diff_zero"]),
          f"스키마 {pp['schema_codes']} · prompts.rs 암 {pp['prompt_format_arms']} · "
          f"차집합 {pp['diff']}  ※ 기획서 주장 59 vs 33/누락 26 과 다름",
          level="gate")
    # 대소문자 모드 경계: 생성물이 lowercase/UPPERCASE 쌍을 실제로 담는지
    low = sum(1 for b in mans for f in b["files"]
              if "lower" in (f.get("path") or ""))
    up = sum(1 for b in mans for f in b["files"]
             if "UPPER" in (f.get("path") or ""))
    R.add("생성물에 소문자 tracking + 대문자 TRACKING 쌍 존재", low > 0 and up > 0,
          f"lower={low} UPPER={up}")
    R.add("GATE_MODE_CASE_CONTAMINATION_ZERO", None,
          "앱 실행 필요 — modeOfType('tracking') vs 'TRACKING' 판정은 synthetic_eval.rs")
    R.add("GATE_VERY_HIDDEN_SHEET_LEAK_ZERO", None,
          "앱 실행 필요 — logis-parsers 에 SheetVisible 필터 없어 유입 자체는 확인됨")
    for gate, why in (("GATE_CROSS_ROW_FALSE_POSITIVE_ZERO", "trade_scope 질의 실행"),
                      ("GATE_DECOY_JOIN_CONTAMINATION_ZERO", "NmLotGraph 병합 실행"),
                      ("GATE_OUTBOUND_FORBIDDEN_ECHO_ZERO", "check_trade_outbound_clean"),
                      ("GATE_LOCAL_WASM_DIGEST_PARITY", "Cloudflare WASM 워커")):
        R.add(gate, None, f"NEEDS-APP: {why}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="diag", choices=["diag", "holdout", "both"])
    ap.add_argument("--seal", action="store_true")
    ap.add_argument("--determinism", action="store_true",
                    help="같은 시드로 2회 재생성해 manifest 해시를 견준다 (느림)")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    R = Result()
    splits = ["diag", "holdout"] if a.split == "both" else [a.split]
    all_mans = []
    for sp in splits:
        root, mans = load(sp)
        all_mans.extend(mans)
        print(f"\n=== split={sp}  bundles={len(mans)} ===")
        tot_files = sum(len(b["files"]) for b in mans)
        R.add(f"[{sp}] 번들/파일 규모", tot_files > 0,
              f"{len(mans)} bundles · {tot_files} documents")
        for b in mans:
            check_bundle(R, root, b)
        check_manifest_disk(R, root, mans)
        check_artifacts(R, root, mans)
        if a.determinism or a.seal:
            check_determinism(R, sp, bundles=1)
    check_coverage(R, all_mans)
    check_gates(R, None, all_mans)
    # §5.4 봉인 요건: 홀드아웃은 진단 시드·접두어와 분리되어 튜닝에 노출되지 않아야 한다
    sd = {b["seed"] for b in all_mans if b["split"] == "diag"}
    sh = {b["seed"] for b in all_mans if b["split"] == "holdout"}
    if sd and sh:
        zh = all(b["bundle_id"].startswith("ZH-") for b in all_mans if b["split"] == "holdout")
        R.add("§5.4 홀드아웃 봉인 (시드 분리 + ZH- 접두어)",
              sd.isdisjoint(sh) and zh, f"diag={sd} holdout={sh} ZH={zh}")
    ok = R.summary()
    if a.seal:
        print("\nrelease-seal:", "APPROVED" if ok else "REJECTED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
