from __future__ import annotations

import argparse
import collections
import importlib.util
import json
import re
import shutil
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
EVAL_ROOT = ROOT / "evaluations" / "en-v1.0"
TOOLS_PATH = ROOT / "scripts" / "evaluation_tools.py"
SPEC = importlib.util.spec_from_file_location("evaluation_tools", TOOLS_PATH)
assert SPEC is not None and SPEC.loader is not None
evaluation_tools = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(evaluation_tools)

AUDIT_ID = "extended-notes-ai-en-v1-meta-audit-v1"
CALIBRATED_MODELS = {
    "gemini-3.6-flash": "retain",
    "qwen-3.8-max-preview-web": "retain",
    "deepseek-v4-pro-web": "exclude",
    "claude-fable-5": "retain",
    "gpt-5.6-sol": "retain",
}
DEDUCTING_MODELS = (
    "qwen-3.8-max-preview-web",
    "claude-fable-5",
    "gpt-5.6-sol",
)
VERDICTS = {"supported", "partly_supported", "unsupported", "not_verifiable"}
PUBLICATION_EFFECTS = {"retain tooltip", "qualify tooltip", "remove tooltip"}


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"JSON root must be an object: {path}")
    return value


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def expected_moderate_counts() -> collections.Counter[tuple[str, str]]:
    counts: collections.Counter[tuple[str, str]] = collections.Counter()
    for run_key in DEDUCTING_MODELS:
        result = read_json(
            EVAL_ROOT / "runs" / run_key / "document" / "normalized.json"
        )
        for criterion in result["criteria"]:
            for deduction in criterion["deductions"]:
                if deduction["severity"] == "moderate":
                    counts[(run_key, criterion["id"])] += 1
    return counts


def validate_meta_payload(
    payload: dict[str, Any], aggregate: dict[str, Any]
) -> dict[str, Any]:
    errors: list[str] = []
    warnings: list[dict[str, Any]] = []

    if payload.get("schema_version") != "1.0":
        errors.append("schema_version must be 1.0")
    if payload.get("audit_id") != AUDIT_ID:
        errors.append("audit_id mismatch")
    if payload.get("artifact_sha256") != evaluation_tools.EXPECTED_ARTIFACT_SHA256:
        errors.append("artifact SHA-256 mismatch")

    arithmetic = payload.get("arithmetic", {})
    if arithmetic.get("status") != "pass":
        errors.append("meta-auditor did not pass aggregate arithmetic")
    if arithmetic.get("differences") != []:
        errors.append("meta-auditor reported arithmetic differences")
    if arithmetic.get("overall_recomputed") != aggregate.get(
        "overall_weighted_consensus"
    ):
        errors.append("recomputed overall differs from AGGREGATE.json")
    expected_criteria = {
        criterion_id: item["weighted_consensus"]
        for criterion_id, item in aggregate["criteria"].items()
    }
    if arithmetic.get("criterion_consensus_recomputed") != expected_criteria:
        errors.append("recomputed criterion consensus differs from AGGREGATE.json")

    eligibility = payload.get("run_eligibility", [])
    decisions = {
        item.get("run_key"): item.get("decision")
        for item in eligibility
        if isinstance(item, dict)
    }
    if decisions != CALIBRATED_MODELS:
        errors.append(f"run eligibility mismatch: {decisions!r}")

    finding_checks = payload.get("finding_checks", [])
    if not isinstance(finding_checks, list):
        errors.append("finding_checks must be an array")
        finding_checks = []
    actual_moderates: collections.Counter[tuple[str, str]] = collections.Counter()
    verdict_counts: collections.Counter[str] = collections.Counter()
    effect_counts: collections.Counter[str] = collections.Counter()
    for index, item in enumerate(finding_checks):
        if not isinstance(item, dict):
            errors.append(f"finding_checks[{index}] is not an object")
            continue
        verdict = item.get("verdict")
        effect = item.get("publication_effect")
        if verdict not in VERDICTS:
            errors.append(f"finding_checks[{index}] has invalid verdict {verdict!r}")
        if effect not in PUBLICATION_EFFECTS:
            errors.append(
                f"finding_checks[{index}] has invalid publication effect {effect!r}"
            )
        verdict_counts[str(verdict)] += 1
        effect_counts[str(effect)] += 1
        if item.get("reported_severity") == "moderate":
            actual_moderates[(str(item.get("source_model")), str(item.get("criterion")))] += 1
    expected_moderates = expected_moderate_counts()
    if actual_moderates != expected_moderates:
        errors.append(
            "moderate finding coverage mismatch: "
            f"expected={dict(expected_moderates)!r}, actual={dict(actual_moderates)!r}"
        )

    gate = payload.get("publication_gate", {})
    if gate.get("status") != "pass_with_disclosures":
        errors.append("publication gate must be pass_with_disclosures")
    if gate.get("blocking_issues") != []:
        errors.append("publication gate contains blocking issues")

    severity_counts = collections.Counter(
        item.get("reported_severity")
        for item in finding_checks
        if isinstance(item, dict)
    )
    structured_moderate_verdicts = collections.Counter(
        item.get("verdict")
        for item in finding_checks
        if isinstance(item, dict) and item.get("reported_severity") == "moderate"
    )
    summary = str(payload.get("summary", ""))
    claimed = re.search(
        r"Seven moderates verified as supported.*?Six moderates are partly supported",
        summary,
        flags=re.DOTALL,
    )
    if claimed and structured_moderate_verdicts != {
        "supported": 7,
        "partly_supported": 6,
    }:
        warnings.append(
            {
                "code": "summary_moderate_count_mismatch",
                "message": (
                    "The prose summary says 7 supported plus 6 partly supported "
                    "moderate findings, while the structured finding_checks array "
                    "contains 8 supported plus 6 partly supported. The structured "
                    "array is used for published counts."
                ),
                "structured_counts": dict(structured_moderate_verdicts),
            }
        )
    coverage_limitations = " ".join(
        str(item) for item in payload.get("coverage", {}).get("limitations", [])
    )
    if (
        ("Eighteen minor deductions" in coverage_limitations or "eighteen minor ones" in summary)
        and severity_counts.get("minor", 0) != 18
    ):
        warnings.append(
            {
                "code": "summary_minor_count_mismatch",
                "message": (
                    "The prose says 18 minor findings were checked, while the "
                    "structured finding_checks array contains 21. The structured "
                    "array is used for published counts."
                ),
                "structured_count": severity_counts.get("minor", 0),
            }
        )

    return {
        "status": "fail" if errors else ("pass_with_warning" if warnings else "pass"),
        "errors": errors,
        "warnings": warnings,
        "finding_check_count": len(finding_checks),
        "finding_severity_counts": dict(sorted(severity_counts.items())),
        "finding_verdict_counts": dict(sorted(verdict_counts.items())),
        "publication_effect_counts": dict(sorted(effect_counts.items())),
        "moderate_check_counts": {
            "expected_total": sum(expected_moderates.values()),
            "actual_total": sum(actual_moderates.values()),
            "by_verdict": dict(sorted(structured_moderate_verdicts.items())),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--canonical-response", required=True)
    parser.add_argument("--raw-response", required=True)
    parser.add_argument("--aggregate", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--output-validation", required=True)
    parser.add_argument("--public-raw-response", required=True)
    parser.add_argument("--public-canonical-response", required=True)
    args = parser.parse_args()

    canonical_path = Path(args.canonical_response).resolve()
    raw_path = Path(args.raw_response).resolve()
    canonical_text = canonical_path.read_text(encoding="utf-8")
    payload, style, compliance = evaluation_tools.parse_response_text(canonical_text)
    aggregate = read_json(Path(args.aggregate).resolve())
    validation = validate_meta_payload(payload, aggregate)
    validation.update(
        {
            "schema_version": 1,
            "audit_id": AUDIT_ID,
            "artifact_sha256": evaluation_tools.EXPECTED_ARTIFACT_SHA256,
            "canonical_response_sha256": evaluation_tools.sha256_file(canonical_path),
            "raw_response_sha256": evaluation_tools.sha256_file(raw_path),
            "normalization_style": style,
            "schema_compliance": compliance,
        }
    )

    output_json = Path(args.output_json).resolve()
    write_json(output_json, payload)
    validation["meta_audit_json_sha256"] = evaluation_tools.sha256_file(output_json)
    write_json(Path(args.output_validation).resolve(), validation)

    public_raw = Path(args.public_raw_response).resolve()
    public_canonical = Path(args.public_canonical_response).resolve()
    public_raw.parent.mkdir(parents=True, exist_ok=True)
    public_canonical.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(raw_path, public_raw)
    shutil.copyfile(canonical_path, public_canonical)

    print(
        f"META_AUDIT_STATUS={validation['status']} "
        f"CHECKS={validation['finding_check_count']} "
        f"MODERATES={validation['moderate_check_counts']['actual_total']} "
        f"WARNINGS={len(validation['warnings'])} ERRORS={len(validation['errors'])}"
    )
    return 1 if validation["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
