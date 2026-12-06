"""Check tracked text for machine paths, AI-assistant mentions, and banned wording."""

import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PATTERNS = {
    "machine path": r"/Users/|/home/(?!runner)[a-z]|/private/tmp|/data\d+/|/global/|/pscratch/|C:\\Users",
    "prose": (
        r"(?i)\b(?:robust|flagship|first[- ]class|ecosystem|landscape|additionally|moreover|"
        r"furthermore|not just|leverage|utilize|seamless|comprehensive|production[- ]ready|headline|"
        r"delve|cutting[- ]edge|powerful|it['’]s worth noting|in order to|state[- ]of[- ]the[- ]art|"
        r"best[- ]in[- ]class|demonstrably|pivotal|streamline|holistic|synergy)\b"
    ),
    "AI mention": r"Co-Authored-By|Generated with|Claude|Anthropic|ChatGPT|\bGPT\b|OpenAI|Gemini|Codex|Copilot",
}
THIRD_PARTY = ("third_party/", "vendor/", "external/")
PROSE_FILES = {
    "README.md",
    "tools/paper_benchmarks/bootstrap_consistency_kinetic_loop.py",
    "tools/paper_benchmarks/electron_root_optimization.py",
    "tools/paper_benchmarks/shaing_callen_convergence.py",
}


def _tracked(root=ROOT):
    try:
        out = subprocess.run(
            ["git", "ls-files", "-z"], cwd=root, capture_output=True, check=True
        ).stdout.decode()
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("not a git checkout")
    this = Path(__file__).relative_to(ROOT).as_posix()
    return [p for p in out.split("\0") if p and p != this and not p.startswith(THIRD_PARTY)]


def test_hygiene_skips_outside_a_git_checkout(tmp_path):
    with pytest.raises(pytest.skip.Exception):
        _tracked(tmp_path)


def test_tracked_text_is_clean():
    bad = []
    for rel in _tracked():
        try:
            text = (ROOT / rel).read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        for name, pattern in PATTERNS.items():
            if name == "prose" and not (
                rel in PROSE_FILES or rel.startswith(("docs/", "src/dkx/"))
                or (rel.startswith("examples/") and Path(rel).suffix in {".py", ".md"})
            ):
                continue
            for m in re.finditer(pattern, text):
                bad.append(f"{rel}: {name}: {m.group(0)}")
    assert not bad, "\n".join(bad[:20])
