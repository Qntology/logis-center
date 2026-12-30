"""Generate longform synthetic HTML output.

Usage:
    python generate.py --profile <full|smoke> --out <dir> [--domains a,b]
    python generate.py --profile <full|smoke> --out <dir> [--domains a,b] --check
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import core  # noqa: E402


OUTPUT_DIRS = ("output_html", "input_yamls", "plans")
OUTPUT_FILES = ("manifest.yaml", "site_map.yaml", "REPORT.md")


def _collect_output_files(root: Path) -> dict[str, bytes]:
    files: dict[str, bytes] = {}
    for name in OUTPUT_FILES:
        path = root / name
        if path.is_file():
            files[name] = path.read_bytes()
    for dirname in OUTPUT_DIRS:
        base = root / dirname
        if not base.is_dir():
            continue
        for path in sorted(base.rglob("*")):
            if path.is_file():
                files[path.relative_to(root).as_posix()] = path.read_bytes()
    return files


def _normalized_plan_bytes(
    data: bytes, from_root: Path, to_root: Path
) -> bytes:
    from_prefix = from_root.resolve().as_posix().rstrip("/") + "/"
    to_prefix = to_root.resolve().as_posix().rstrip("/") + "/"
    out_lines = []
    for line in data.decode("utf-8").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        path = obj.get("path")
        if isinstance(path, str) and path.startswith(from_prefix):
            obj["path"] = to_prefix + path[len(from_prefix) :]
        out_lines.append(json.dumps(obj, ensure_ascii=False))
    text = "".join(line + "\n" for line in out_lines)
    return text.encode("utf-8")


def _check(existing: Path, profile: str, domains: list[str] | None) -> int:
    if not existing.is_dir():
        print(f"FAIL: existing output directory not found: {existing}")
        return 1
    if not core._discover_domain_modules():
        print(
            "No pages found: domains/ contains no domain modules "
            f"(profile={profile!r}, domains={domains or 'all'})"
        )
        return 1
    pages = core.load_pages(profile, domains)
    if not pages:
        print(
            "No pages found: no domain modules/pages matched "
            f"profile={profile!r}, domains={domains or 'all'}"
        )
        return 1
    with tempfile.TemporaryDirectory(prefix="longform-check-") as tmp:
        tmp_root = Path(tmp)
        core.write_outputs(pages, tmp_root, profile)
        fresh = _collect_output_files(tmp_root)
        current = _collect_output_files(existing)
        fresh_names = set(fresh)
        current_names = set(current)
        problems: list[str] = []
        for name in sorted(fresh_names - current_names):
            problems.append(f"missing in --out: {name}")
        for name in sorted(current_names - fresh_names):
            problems.append(f"extra in --out: {name}")
        for name in sorted(fresh_names & current_names):
            fresh_bytes = fresh[name]
            current_bytes = current[name]
            if name == "plans/app_plan.jsonl":
                fresh_bytes = _normalized_plan_bytes(
                    fresh_bytes, tmp_root, existing
                )
            fresh_sha = hashlib.sha256(fresh_bytes).hexdigest()
            current_sha = hashlib.sha256(current_bytes).hexdigest()
            if fresh_sha != current_sha:
                problems.append(
                    f"sha256 differs: {name} (fresh {fresh_sha}, existing {current_sha})"
                )
        if problems:
            print(f"FAIL: {len(problems)} determinism difference(s)")
            for problem in problems:
                print(f"  - {problem}")
            return 1
        print(
            f"PASS: {len(fresh_names)} output file(s) are byte-identical "
            f"for profile={profile!r}, domains={','.join(domains or []) or 'all'}"
        )
        return 0


def main(argv: list[str] | None = None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=["full", "smoke"], required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--domains", default="")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    domains = [part.strip() for part in args.domains.split(",") if part.strip()]
    domains_arg = domains or None

    if args.check:
        try:
            return _check(args.out, args.profile, domains_arg)
        except Exception as exc:
            print(f"FAIL: {exc}")
            return 1

    if not core._discover_domain_modules():
        print(
            "No pages found: domains/ contains no domain modules "
            f"(profile={args.profile!r}, domains={','.join(domains) or 'all'})"
        )
        return 1
    try:
        pages = core.load_pages(args.profile, domains_arg)
    except Exception as exc:
        print(f"FAIL: could not load pages: {exc}")
        return 1
    if not pages:
        print(
            "No pages found: no domain modules/pages matched "
            f"profile={args.profile!r}, domains={','.join(domains) or 'all'}"
        )
        return 1
    try:
        manifest = core.write_outputs(pages, args.out, args.profile)
    except Exception as exc:
        print(f"FAIL: {exc}")
        return 1
    entries = manifest["pages"]
    raw = [e["html_tokens"] for e in entries]
    vis = [e["visible_tokens"] for e in entries]
    print(
        f"Generated {len(entries)} page(s) for profile={args.profile!r} "
        f"into {args.out}"
    )
    print(
        f"  raw tokens: min={min(raw)} max={max(raw)} | "
        f"visible tokens: min={min(vis)} max={max(vis)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
