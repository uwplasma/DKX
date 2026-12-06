from __future__ import annotations

import json
import re
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
SUMMARY_JSON = (
    REPO_ROOT
    / "tools"
    / "publication_figures"
    / "artifacts"
    / "dkx_fortran_suite_benchmark_summary.json"
)
CI_WORKFLOW = REPO_ROOT / ".github" / "workflows" / "ci.yml"
FIGURE_ROOT = REPO_ROOT / "docs" / "_static" / "figures" / "paper"
BENCHMARK_STEM = "dkx_fortran_suite_benchmark_summary"
DOCS_ROOT = REPO_ROOT / "docs"
SFINCS_PAGE = DOCS_ROOT / "benchmarks" / "sfincs.md"
PERFORMANCE_PAGE = DOCS_ROOT / "benchmarks" / "performance.md"
# Every narrative page is public and standalone.
PUBLIC_STANDALONE_DOCS = [
    path
    for path in [
        REPO_ROOT / "README.md",
        REPO_ROOT / "src" / "dkx" / "README.md",
        REPO_ROOT / "examples" / "README.md",
        *sorted(DOCS_ROOT.rglob("*.md")),
        *sorted(DOCS_ROOT.rglob("*.rst")),
    ]
    if path.exists() and "_build" not in path.parts
]
PUBLIC_STALE_FRAGMENTS = (
    "On the current",
    "current main branch",
    "current ``main``",
    "Current release snapshot",
    "new version",
    "new benchmarks",
    "README-facing runtime/memory rows",
    "The production benchmark manifest",
    "production benchmark manifest",
    "not replacements for the production-resolution gates",
    "current-tip",
    "Recent current-tip",
    "earlier releases",
    "prior release",
    "latest guarded audit",
    "latest root drift",
)
PUBLIC_STALE_PATTERNS = tuple(
    re.compile(rf"\b{re.escape(word)}\b")
    for word in ("now", "older", "newer", "previous", "currently")
)
DOC_TREE_STALE_FRAGMENTS = (
    "On the current main branch",
    "current main branch",
    "new version",
    "new benchmarks",
    "README-facing runtime/memory rows",
    "The production benchmark manifest",
    "production benchmark manifest",
    "not replacements for the production-resolution gates",
    "not a public performance row",
)
REQUIRED_CI_JOB_TIMEOUTS = {
    "coverage": 40,
    "coverage-report": 10,
    "examples-smoke": 10,
    "external-data-smoke": 10,
    "workflow-lint": 5,
    "wheel-install": 10,
    "tests": 5,
}


def _summary() -> dict[str, object]:
    return json.loads(SUMMARY_JSON.read_text())


def _ratio_token(payload: dict[str, object], backend: str, key: str, digits: int) -> str:
    reports = payload["reports"]
    assert isinstance(reports, dict)
    report = reports[backend]
    assert isinstance(report, dict)
    ratio_summary = report[key]
    assert isinstance(ratio_summary, dict)
    return f"{float(ratio_summary['median']):.{digits}f}x"


def test_benchmark_doc_ratio_claims_match_checked_summary() -> None:
    payload = _summary()
    cpu_cold = _ratio_token(payload, "cpu", "cold_runtime_ratio_summary", 3)
    gpu_cold = _ratio_token(payload, "gpu", "cold_runtime_ratio_summary", 3)
    cpu_active_memory = _ratio_token(payload, "cpu", "active_memory_ratio_summary", 2)
    gpu_active_memory = _ratio_token(payload, "gpu", "active_memory_ratio_summary", 2)
    cpu_process_memory = _ratio_token(payload, "cpu", "memory_ratio_summary", 2)
    gpu_process_memory = _ratio_token(payload, "gpu", "memory_ratio_summary", 2)

    fortran_comparison = SFINCS_PAGE.read_text()
    assert cpu_cold in fortran_comparison
    assert gpu_cold in fortran_comparison
    assert cpu_active_memory in fortran_comparison
    assert gpu_active_memory in fortran_comparison

    performance = PERFORMANCE_PAGE.read_text()
    assert cpu_cold in performance
    assert gpu_cold in performance
    assert cpu_active_memory in performance
    assert gpu_active_memory in performance
    assert cpu_process_memory in performance
    assert gpu_process_memory in performance


def test_benchmark_artifacts_and_references_are_release_scoped() -> None:
    payload = _summary()
    metadata = payload["metadata"]
    assert isinstance(metadata, dict)
    assert metadata["kind"] == "fortran_v3_suite_benchmark_summary"
    assert metadata["min_fortran_runtime_s"] == 10.0
    assert len(metadata["excluded_low_fortran_runtime_cases"]) == 15

    for suffix in (".png", ".pdf"):
        artifact = FIGURE_ROOT / f"{BENCHMARK_STEM}{suffix}"
        assert artifact.exists(), artifact
        assert artifact.stat().st_size > 1024, artifact

    # The root README carries the measured canonical-stack evidence
    # (tools/benchmarks/readme_figures.py); the legacy-pipeline suite figure
    # stays referenced from the docs pages below.
    checked_paths = [
        SFINCS_PAGE,
        DOCS_ROOT / "index.md",
        PERFORMANCE_PAGE,
        DOCS_ROOT / "benchmarks" / "validation_matrix.md",
    ]
    for path in checked_paths:
        text = path.read_text()
        assert f"{BENCHMARK_STEM}.png" in text
        assert "reference-runtime-window" in text
        assert "production-scale subset" not in text
        assert "plotted production-scale case" not in text
        assert "audited reduced example suite" not in text
        assert "production-resolution benchmark tier is now being used for public runtime/memory claims" not in text


def test_readme_canonical_benchmark_claims_match_recorded_measurements() -> None:
    """The README performance section reports the measured canonical-stack
    head-to-head (regenerated by tools/benchmarks/readme_figures.py), which replaced the legacy-pipeline
    example-suite table when the canonical stack became the default path."""

    readme = (REPO_ROOT / "README.md").read_text()
    figures_source = (REPO_ROOT / "tools" / "benchmarks" / "readme_figures.py").read_text()

    # Measured values must agree between the README prose and the checked
    # figure generator (single source: the recorded head-to-head).
    for token in ("27.2", "44.3", "45.0", "463.6", "229.5", "0.93", "1.16", "3.98", "2.86"):
        assert token in readme, token
        assert token in figures_source, token

    # The cold/warm split is a separate measurement on a separate machine, and
    # is pinned the same way: the README may not state a number the recorded
    # source does not carry. Without this the cold figures would be the only
    # unbacked ones on the page.
    for token in ("1.72", "0.12", "23.6", "20.0", "40,584"):
        assert token in readme, token
        assert token.replace(",", "_") in figures_source, token
    assert "744,610 unknowns" in readme
    assert "744,610 unknowns" in figures_source

    # Honest scoping: one measured case; the functionality comparison table
    # names every Fortran v3 physics family it claims (all supported, so the
    # check asserts presence in the table, not deferral).
    assert "one measured 744k-unknown HSX PAS case" in readme
    for family in ("Phi1", "Tangential magnetic drifts", "export_f", "lasym"):
        assert family in readme, family

    # The README figures exist, are referenced, and stay within budget.
    figure_root = REPO_ROOT / "docs" / "_static" / "figures" / "readme"
    for name in (
        "tier1_hsx_runtime_memory.png",
        "canonical_parity.png",
    ):
        artifact = figure_root / name
        assert artifact.exists(), artifact
        assert artifact.stat().st_size <= 150 * 1024, artifact
        assert f"docs/_static/figures/readme/{name}" in readme, name

    # plan.md section 8.4 caps the README at about 250 lines. The previous
    # ceiling had been raised four times -- 327, then 345, then 347 -- each with
    # a comment explaining why that particular addition was worth it, which is
    # how a budget becomes a rubber stamp. The rewrite that restored the cap
    # kept every measured number and both figures above; what it dropped was
    # prose, not evidence. On 2026-09-23 the owner raised the page to VMEX's
    # figure-led scale (tests/test_readme_budget.py), so the cap is 330, the
    # same ceiling that test enforces.
    assert len(readme.splitlines()) <= 330

    # The canonical evidence also lands in the performance docs page.
    performance = PERFORMANCE_PAGE.read_text()
    for token in ("27.2", "463.6", "229.5"):
        assert token in performance, token
    assert "tier1_hsx_runtime_memory.png" in performance
    assert "canonical_parity.png" in performance


def test_readme_is_self_contained_not_branch_history() -> None:
    readme = (REPO_ROOT / "README.md").read_text()
    stale_fragments = (
        "On the current main branch",
        "current main branch",
        "new version",
        "new benchmarks",
        "README-facing runtime/memory rows",
        "The production benchmark manifest",
        "not replacements for the production-resolution gates",
    )

    for fragment in stale_fragments:
        assert fragment not in readme


def test_public_docs_are_standalone_not_development_log() -> None:
    for path in PUBLIC_STANDALONE_DOCS:
        text = path.read_text()
        checked_text = "\n".join(
            line
            for line in text.splitlines()
            if "docs.jax.dev/en/latest" not in line
        )
        for fragment in PUBLIC_STALE_FRAGMENTS:
            assert fragment not in checked_text, f"{fragment!r} appears in {path}"
        for pattern in PUBLIC_STALE_PATTERNS:
            assert not pattern.search(checked_text), f"{pattern.pattern!r} appears in {path}"


def test_rejected_benchmark_history_fragments_are_not_in_public_docs_tree() -> None:
    docs_to_scan = [
        REPO_ROOT / "README.md",
        REPO_ROOT / "src" / "dkx" / "README.md",
        REPO_ROOT / "examples" / "README.md",
    ]
    docs_to_scan.extend(
        path
        for path in (REPO_ROOT / "docs").rglob("*")
        if path.suffix in {".md", ".rst"}
        and "_build" not in path.parts
        and "upstream" not in path.parts
    )

    for path in docs_to_scan:
        text = path.read_text(encoding="utf-8")
        for fragment in DOC_TREE_STALE_FRAGMENTS:
            assert fragment not in text, f"{fragment!r} appears in {path}"


def test_testing_docs_coverage_gate_matches_ci_workflow() -> None:
    workflow = CI_WORKFLOW.read_text(encoding="utf-8")
    match = re.search(r"coverage report --fail-under=(\d+)", workflow)
    assert match is not None
    fail_under = match.group(1)

    contributing = (DOCS_ROOT / "contributing.md").read_text(encoding="utf-8")
    assert f"CI fail-under gate is ``{fail_under}%``" in contributing


def test_yancc_speed_ratios_are_computed_from_the_recorded_runs() -> None:
    """The DKX/YANCC warm and cold ratios quoted in prose follow the table's own JSON.

    The page once said 7x (the cold ratio) for the warm W7-X solve, and that
    YANCC was faster on HSX, where the table has DKX faster.
    """
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "cross_code_speed", REPO_ROOT / "tools" / "benchmarks" / "cross_code_speed.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    records = json.loads(
        (DOCS_ROOT / "_static" / "figures" / "benchmarks" / "cross_code_speed.json").read_text()
    )["records"]
    cpu = {(row["case"], row["code"]): row["cpu"] for row in module.summary(records)}

    def ratio(case: str, key: str) -> float:
        return cpu[(case, "yancc")][key] / cpu[(case, "dkx")][key]

    wins = PERFORMANCE_PAGE.read_text(encoding="utf-8").split("**Where DKX wins.**", 1)[1]
    wins = wins.split("\n\n", 1)[0]
    assert f"{ratio('W7-X', 'warm'):.0f}× faster than YANCC's on W7-X" in wins
    assert f"{ratio('HSX', 'warm'):.1f}× faster on HSX" in wins
    assert f"cold start is {ratio('W7-X', 'cold'):.0f}× and {ratio('HSX', 'cold'):.1f}× faster" in wins
    decisions = (DOCS_ROOT / "design_decisions.md").read_text(encoding="utf-8")
    assert f"DKX is {ratio('W7-X', 'warm'):.0f}× faster\nwarm than yancc" in decisions


def test_coarse_truncation_table_matches_its_named_generator() -> None:
    """The coarse-chain truncation table must be reproducible from the script it names.

    The rows are GCROT iteration counts, which are deterministic and
    load-independent, so the claim is checkable rather than a wall time. What
    this pins is the provenance: the deck, the non-convergence cap and the
    Krylov settings quoted in the table are the generator's own defaults, so
    the documented command reproduces the documented numbers.
    """

    performance = PERFORMANCE_PAGE.read_text(encoding="utf-8")
    generator = REPO_ROOT / "tools" / "benchmarks" / "tier2_coarse_truncation.py"
    assert generator.exists(), generator
    source = generator.read_text(encoding="utf-8")

    assert "Why the coarse chain is not truncated instead" in performance
    assert "tools/benchmarks/tier2_coarse_truncation.py" in performance

    # The measured deck is the generator's default, so --deck is not needed.
    assert 'default="geometryScheme4_2species_noEr"' in source
    assert "geometryScheme4_2species_noEr" in performance

    # The ladder: the whole chain, one link cut, four links cut.
    for row in (
        "   * - 48 (the whole chain)\n     - 26\n",
        "   * - 47\n     - 133\n",
        "   * - 44\n     - no convergence in 300\n",
    ):
        assert row in performance, row

    # "no convergence in 300" is max_restarts * the FGMRES cycle size, both of
    # which the generator sets; the table and the script must not drift apart.
    assert '"--max-restarts", type=int, default=10' in source
    assert "m=30, k=8" in source
    assert "no convergence in 300" in performance


def test_required_ci_jobs_stay_within_documented_runtime_budget() -> None:
    """Keep required CI jobs aligned with the sub-ten-minute review budget."""

    workflow = CI_WORKFLOW.read_text(encoding="utf-8")
    for job, timeout in REQUIRED_CI_JOB_TIMEOUTS.items():
        pattern = re.compile(
            rf"^  {re.escape(job)}:\n(?:    .*\n)*?    timeout-minutes: (\d+)",
            re.MULTILINE,
        )
        match = pattern.search(workflow)
        assert match is not None, f"{job} is missing timeout-minutes"
        assert int(match.group(1)) <= int(timeout), job
