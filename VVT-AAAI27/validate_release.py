#!/usr/bin/env python3
"""Static validation for the VVT GitHub release candidate."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--release-dir", default=str(Path(__file__).resolve().parent))
    args = parser.parse_args()
    root = Path(args.release_dir).resolve()
    errors = []

    for required in [
        "README.md", "README_zh.md", "requirements.txt",
        "configs/paper_config.json", "PROVENANCE.json",
        "SOURCE_MANIFEST.json", "docs/CLI_REFERENCE.md",
        "docs/DATA.md", "docs/REPRODUCIBILITY.md",
        "docs/RELEASE_AUDIT.md", "LICENSE_PENDING.md",
        "src/training/shared_qwen3vl_helpers.py",
    ]:
        if not (root / required).is_file():
            errors.append(f"missing required file: {required}")

    py_files = sorted((root / "src").rglob("*.py"))
    compile_errors = []
    for path in py_files:
        try:
            source = path.read_text(encoding="utf-8")
            compile(source, str(path), "exec")
        except Exception as exc:
            compile_errors.append((path.relative_to(root).as_posix(), repr(exc)))
    if compile_errors:
        errors.extend(f"Python compile failed: {p}: {e}" for p, e in compile_errors)

    provenance_path = root / "PROVENANCE.json"
    if provenance_path.exists():
        try:
            provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
            for entry in provenance:
                rel = entry.get("destination")
                expected = entry.get("sha256_release")
                if not rel or not expected:
                    errors.append(f"invalid provenance entry: {entry.get('id')}")
                    continue
                target = root / rel
                if not target.is_file():
                    errors.append(f"provenance target missing: {rel}")
                elif sha256(target) != expected:
                    errors.append(f"provenance checksum mismatch: {rel}")
        except Exception as exc:
            errors.append(f"cannot parse provenance: {exc}")

    # Scan source/config/docs for accidental personal server paths and credentials.
    forbidden = [
        re.compile(r"/home/(?:lizhexin|wangjiaxin)/", re.I),
        re.compile(r"\b(?:lizhexin|wangjiaxin)@", re.I),
        re.compile(r"\bhf_[A-Za-z0-9]{20,}\b"),
        re.compile(r"(?i)(?:api[_-]?key|access[_-]?token|secret)\s*[:=]\s*['\"][^'\"]{12,}"),
    ]
    scan_roots = [root / "src", root / "configs", root / "scripts"]
    for base in scan_roots:
        if not base.exists():
            continue
        for path in base.rglob("*"):
            if not path.is_file() or path.suffix.lower() not in {".py", ".sh", ".json", ".yaml", ".yml", ".toml"}:
                continue
            try:
                text = path.read_text(encoding="utf-8", errors="ignore")
            except Exception:
                continue
            for pattern in forbidden:
                if pattern.search(text):
                    errors.append(f"possible private path/credential pattern in {path.relative_to(root)}")
                    break

    forbidden_dirs = ["__pycache__", ".git"]
    for dirname in forbidden_dirs:
        found = list(root.rglob(dirname))
        if found:
            errors.append(f"unexpected directory present: {found[0].relative_to(root)}")

    if errors:
        print("[FAIL] VVT release validation")
        for item in errors:
            print(" -", item)
        return 1

    print("[PASS] VVT release validation")
    print(f"[INFO] Python files syntax-checked: {len(py_files)}")
    print("[INFO] Provenance checksums: PASS")
    print("[INFO] Private-path/credential scan: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
