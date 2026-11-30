"""The final verdict of the Security workflow, read from the reports its scanner jobs upload.

It fails on an operational failure (a scanner job that did not succeed, or a report that is
missing, unreadable or shows that nothing was scanned), on a finding at or above its tool's
threshold that no exception covers, and on an exception that is incomplete, too broad or
past its review date."""

import argparse
import json
import sys
import tomllib
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import date
from fnmatch import fnmatch
from pathlib import Path
from typing import Any

SEVERITIES = ("INFO", "LOW", "MEDIUM", "HIGH", "CRITICAL")
ZAP_RISKS = ("INFO", "LOW", "MEDIUM", "HIGH")
EXCEPTION_FIELDS = ("tool", "rule", "scope", "justification", "residual_risk", "review_by")


@dataclass(frozen=True, slots=True)
class Finding:
    tool: str
    rule: str
    location: str
    severity: str
    title: str


type Reader = Callable[[Any], set[Finding]]


@dataclass(frozen=True, slots=True)
class Scanner:
    report: str
    read: Reader
    blocks_from: str


@dataclass
class Verdict:
    reasons: list[str] = field(default_factory=list)
    blocking: list[Finding] = field(default_factory=list)
    excepted: list[Finding] = field(default_factory=list)
    below_threshold: list[Finding] = field(default_factory=list)


def read_gitleaks(report: list[dict[str, Any]]) -> set[Finding]:
    return {
        Finding(
            "gitleaks",
            leak["RuleID"],
            f"{leak['File']}:{leak['StartLine']}@{leak['Commit'][:12]}",
            "HIGH",
            leak["Description"],
        )
        for leak in report
    }


def read_pip_audit(report: dict[str, Any]) -> set[Finding]:
    if not report["dependencies"]:
        raise ValueError("audited no dependency")
    return {
        Finding("pip-audit", vuln["id"], f"{dep['name']}=={dep['version']}", "HIGH", vuln["id"])
        for dep in report["dependencies"]
        for vuln in dep.get("vulns", [])
    }


def read_bandit(report: dict[str, Any]) -> set[Finding]:
    if report["errors"]:
        raise ValueError(f"could not analyse {[error['filename'] for error in report['errors']]}")
    if not report["metrics"]["_totals"]["loc"]:
        raise ValueError("analysed no line of code")
    return {
        Finding(
            "bandit",
            issue["test_id"],
            f"{issue['filename']}:{issue['line_number']}",
            issue["issue_severity"],
            issue["issue_text"],
        )
        for issue in report["results"]
    }


def read_trivy(report: dict[str, Any]) -> set[Finding]:
    if not report.get("Results"):
        raise ValueError("scanned no configuration file")
    return {
        Finding(
            "trivy", misconfig["ID"], result["Target"], misconfig["Severity"], misconfig["Title"]
        )
        for result in report["Results"]
        for misconfig in result.get("Misconfigurations", [])
        if misconfig["Status"] == "FAIL"
    }


def read_zap(report: dict[str, Any]) -> set[Finding]:
    if not report["site"]:
        raise ValueError("reached no site")
    return {
        Finding(
            "zap",
            alert["pluginid"],
            f"{instance['method']} {instance['uri']}",
            ZAP_RISKS[int(alert["riskcode"])],
            alert["name"],
        )
        for site in report["site"]
        for alert in site["alerts"]
        for instance in alert["instances"]
    }


SCANNERS = {
    "gitleaks": Scanner("gitleaks.json", read_gitleaks, "LOW"),
    "pip-audit": Scanner("pip-audit.json", read_pip_audit, "LOW"),
    "bandit": Scanner("bandit.json", read_bandit, "MEDIUM"),
    "trivy": Scanner("trivy-config.json", read_trivy, "MEDIUM"),
    "zap": Scanner("zap.json", read_zap, "LOW"),
}


def exception_problem(exception: Mapping[str, Any], today: date) -> str | None:
    missing = [name for name in EXCEPTION_FIELDS if not exception.get(name)]
    if missing:
        return f"exception {dict(exception)} lacks {missing}"
    if exception["tool"] not in SCANNERS:
        return f"exception for {exception['rule']} names an unknown tool {exception['tool']}"
    if exception["scope"].strip("*") == "":
        return f"exception for {exception['rule']} covers every location"
    if not isinstance(exception["review_by"], date) or exception["review_by"] < today:
        return f"exception for {exception['rule']} is past its review date"
    return None


def covers(exception: Mapping[str, Any], finding: Finding) -> bool:
    return (
        exception["tool"] == finding.tool
        and str(exception["rule"]) == finding.rule
        and fnmatch(finding.location, exception["scope"])
    )


def decide(
    job_results: Mapping[str, str],
    reports: Path,
    exceptions: list[Mapping[str, Any]],
    today: date,
) -> Verdict:
    verdict = Verdict()
    for job, result in job_results.items():
        if result != "success":
            verdict.reasons.append(f"operational failure: job {job} ended as {result}")
    valid_exceptions = []
    for exception in exceptions:
        problem = exception_problem(exception, today)
        if problem is None:
            valid_exceptions.append(exception)
        else:
            verdict.reasons.append(problem)
    for tool, scanner in SCANNERS.items():
        try:
            findings = scanner.read(json.loads((reports / scanner.report).read_text()))
        except (OSError, ValueError, KeyError, TypeError) as error:
            verdict.reasons.append(
                f"operational failure: {tool} produced no usable report ({error})"
            )
            continue
        threshold = SEVERITIES.index(scanner.blocks_from)
        for finding in sorted(findings, key=lambda finding: finding.location):
            if SEVERITIES.index(finding.severity.upper()) < threshold:
                verdict.below_threshold.append(finding)
            elif any(covers(exception, finding) for exception in valid_exceptions):
                verdict.excepted.append(finding)
            else:
                verdict.blocking.append(finding)
    if verdict.blocking:
        verdict.reasons.append(f"{len(verdict.blocking)} finding(s) at or above the threshold")
    return verdict


def summary(verdict: Verdict) -> str:
    outcome = "**FAILED**" if verdict.reasons else "**PASSED**"
    lines = [f"## Security gate: {outcome}", "", *(f"- {reason}" for reason in verdict.reasons)]
    listed = [("blocks", finding) for finding in verdict.blocking]
    listed += [("excepted", finding) for finding in verdict.excepted]
    if listed:
        lines += ["", "| status | tool | rule | severity | location | title |"]
        lines.append("|---|---|---|---|---|---|")
        lines += [
            f"| {status} | {finding.tool} | {finding.rule} | {finding.severity} "
            f"| `{finding.location}` | {finding.title} |"
            for status, finding in listed
        ]
    lines += ["", f"{len(verdict.below_threshold)} finding(s) below their tool's threshold."]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", type=Path, required=True)
    parser.add_argument("--exceptions", type=Path, required=True)
    parser.add_argument("--jobs", required=True, help="the workflow's needs context, as JSON")
    args = parser.parse_args()
    job_results = {job: state["result"] for job, state in json.loads(args.jobs).items()}
    exceptions = tomllib.loads(args.exceptions.read_text()).get("exception", [])
    verdict = decide(job_results, args.reports, exceptions, date.today())
    print(summary(verdict))
    sys.exit(1 if verdict.reasons else 0)


if __name__ == "__main__":
    main()
