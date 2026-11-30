import json
from datetime import date
from pathlib import Path
from typing import Any

import pytest
from security_gate import SCANNERS, decide

TODAY = date(2026, 11, 30)
CLEAN_REPORTS: dict[str, Any] = {
    "gitleaks.json": [],
    "pip-audit.json": {"dependencies": [{"name": "numpy", "version": "2.3.0", "vulns": []}]},
    "bandit.json": {"errors": [], "metrics": {"_totals": {"loc": 120}}, "results": []},
    "trivy-config.json": {"Results": [{"Target": "Dockerfile", "Misconfigurations": []}]},
    "zap.json": {"site": [{"alerts": []}]},
}
ALL_SUCCEEDED = {"secrets": "success", "dast": "success"}
SQL_INJECTION = {
    "test_id": "B608",
    "issue_severity": "MEDIUM",
    "filename": "src/synthetic_pad/api.py",
    "line_number": 42,
    "issue_text": "Possible SQL injection vector through string-based query construction.",
}
SQL_INJECTION_EXCEPTION = {
    "tool": "bandit",
    "rule": "B608",
    "scope": "src/synthetic_pad/api.py:*",
    "justification": "the interpolated part is a module constant",
    "residual_risk": "a later edit could interpolate request data",
    "review_by": date(2027, 3, 1),
}


def write_reports(directory: Path, **replaced: Any) -> Path:
    for name, report in {**CLEAN_REPORTS, **replaced}.items():
        (directory / name).write_text(json.dumps(report))
    return directory


def bandit_report(*issues: dict[str, Any]) -> dict[str, Any]:
    return {**CLEAN_REPORTS["bandit.json"], "results": list(issues)}


def test_clean_reports_pass(tmp_path: Path) -> None:
    verdict = decide(ALL_SUCCEEDED, write_reports(tmp_path), [], TODAY)
    assert verdict.reasons == []


def test_a_finding_at_the_threshold_blocks(tmp_path: Path) -> None:
    reports = write_reports(tmp_path, **{"bandit.json": bandit_report(SQL_INJECTION)})
    verdict = decide(ALL_SUCCEEDED, reports, [], TODAY)
    assert [finding.rule for finding in verdict.blocking] == ["B608"]
    assert verdict.reasons


def test_a_finding_below_the_threshold_does_not_block(tmp_path: Path) -> None:
    low = {**SQL_INJECTION, "issue_severity": "LOW"}
    reports = write_reports(tmp_path, **{"bandit.json": bandit_report(low)})
    verdict = decide(ALL_SUCCEEDED, reports, [], TODAY)
    assert verdict.reasons == []
    assert len(verdict.below_threshold) == 1


def test_a_valid_exception_lets_its_finding_through(tmp_path: Path) -> None:
    reports = write_reports(tmp_path, **{"bandit.json": bandit_report(SQL_INJECTION)})
    verdict = decide(ALL_SUCCEEDED, reports, [SQL_INJECTION_EXCEPTION], TODAY)
    assert verdict.reasons == []
    assert len(verdict.excepted) == 1


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"review_by": date(2026, 11, 1)}, "past its review date"),
        ({"justification": ""}, "lacks ['justification']"),
        ({"scope": "*"}, "covers every location"),
        ({"tool": "sonar"}, "unknown tool"),
    ],
)
def test_a_flawed_exception_fails_the_gate_and_covers_nothing(
    tmp_path: Path, change: dict[str, Any], reason: str
) -> None:
    reports = write_reports(tmp_path, **{"bandit.json": bandit_report(SQL_INJECTION)})
    verdict = decide(ALL_SUCCEEDED, reports, [{**SQL_INJECTION_EXCEPTION, **change}], TODAY)
    assert any(reason in line for line in verdict.reasons)
    assert len(verdict.blocking) == 1


def test_a_job_that_did_not_succeed_is_an_operational_failure(tmp_path: Path) -> None:
    jobs = {**ALL_SUCCEEDED, "dast": "cancelled"}
    verdict = decide(jobs, write_reports(tmp_path), [], TODAY)
    assert verdict.reasons == ["operational failure: job dast ended as cancelled"]


@pytest.mark.parametrize("tool", list(SCANNERS))
def test_a_missing_report_is_an_operational_failure(tmp_path: Path, tool: str) -> None:
    reports = write_reports(tmp_path)
    (reports / SCANNERS[tool].report).unlink()
    verdict = decide(ALL_SUCCEEDED, reports, [], TODAY)
    assert verdict.reasons[0].startswith(f"operational failure: {tool}")


@pytest.mark.parametrize(
    ("report", "content"),
    [
        ("pip-audit.json", {"dependencies": []}),
        ("bandit.json", {"errors": [{"filename": "a.py"}], "metrics": {}, "results": []}),
        ("trivy-config.json", {"Results": None}),
        ("zap.json", {"site": []}),
    ],
)
def test_a_report_that_scanned_nothing_is_an_operational_failure(
    tmp_path: Path, report: str, content: dict[str, Any]
) -> None:
    verdict = decide(ALL_SUCCEEDED, write_reports(tmp_path, **{report: content}), [], TODAY)
    assert verdict.reasons[0].startswith("operational failure")
