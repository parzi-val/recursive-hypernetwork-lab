"""Verify frozen SHA-256 integrity and zero broken local Markdown links."""

import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LINK_RE = re.compile(r"\[[^\]]*\]\(([^)]+)\)")
SKIP_PARTS = {".git", ".pytest_cache", ".venv", "__pycache__"}


def test_track1_freeze_sha256_intact():
    freeze_path = ROOT / "results" / "track1" / "freeze.json"
    manifest = json.loads(freeze_path.read_text())
    mismatches = []
    for rel_path, expected in manifest["sha256"].items():
        target = ROOT / rel_path
        if not target.exists():
            mismatches.append((rel_path, "missing"))
            continue
        actual = hashlib.sha256(target.read_bytes()).hexdigest()
        if actual != expected:
            mismatches.append((rel_path, f"hash mismatch ({actual[:12]} != {expected[:12]})"))
    assert not mismatches, f"Frozen archive corrupted: {mismatches[:5]}"


def test_zero_broken_local_markdown_links():
    broken = []
    for md in sorted(ROOT.rglob("*.md")):
        if any(part in SKIP_PARTS for part in md.parts):
            continue
        text = md.read_text(encoding="utf-8")
        for match in LINK_RE.finditer(text):
            target = match.group(1).strip()
            if target.startswith(("http://", "https://", "mailto:", "#")):
                continue
            target_path = target.split("#", 1)[0]
            if not target_path:
                continue
            resolved = (md.parent / target_path).resolve()
            if not resolved.exists():
                broken.append((str(md.relative_to(ROOT)), target))
    assert not broken, f"Broken local Markdown links: {broken}"
