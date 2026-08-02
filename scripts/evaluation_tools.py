from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import shutil
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


ROOT = Path(__file__).resolve().parents[1]
EVAL_ROOT = ROOT / "evaluations" / "en-v1.0"
ARTIFACT_PATH = ROOT / "extended_notes_on_ai_en_v1.0.md"

ASSESSMENT_ID = "extended-notes-on-ai-en-v1.0"
CALIBRATION_ID = "extended-notes-ai-calibration-v1"
EXPECTED_ARTIFACT_SHA256 = (
    "a9fdbc80fadac3c826966d35595cd41a9b4216864c0de2606823ea1f6f284759"
)

CRITERIA: tuple[tuple[str, str, int], ...] = (
    ("technical_accuracy", "Technical accuracy", 20),
    ("coverage", "Coverage", 12),
    ("clarity_for_nonspecialists", "Clarity for non-specialists", 12),
    ("technical_depth", "Technical depth", 10),
    ("structure_and_navigation", "Structure and navigation", 8),
    ("terminology_precision", "Terminology precision", 10),
    ("source_traceability", "Source traceability", 12),
    ("practical_usefulness", "Practical usefulness", 6),
    ("caveats_and_limitations", "Caveats and limitations", 5),
    ("english_quality", "English quality", 5),
)
CRITERION_IDS = tuple(item[0] for item in CRITERIA)
CASE_IDS = tuple(f"C{index:02d}" for index in range(1, 25))

CONFIDENCE = {"low", "medium", "high"}
DEDUCTION_SEVERITY = {"major", "moderate", "minor"}
CALIBRATION_SEVERITY = DEDUCTION_SEVERITY | {"none"}


class ValidationError(ValueError):
    pass


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest().lower()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest().lower()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def _balanced_json_fragment(text: str) -> tuple[str, int, int]:
    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", text):
        start = match.start()
        try:
            _, consumed = decoder.raw_decode(text[start:])
        except json.JSONDecodeError:
            continue
        return text[start : start + consumed], start, start + consumed
    raise ValidationError("response does not contain a parseable JSON object")


def parse_response_text(text: str) -> tuple[dict[str, Any], str, float]:
    stripped = text.strip()
    try:
        value = json.loads(stripped)
    except json.JSONDecodeError:
        fragment, start, end = _balanced_json_fragment(text)
        value = json.loads(fragment)
        prefix = text[:start].strip()
        suffix = text[end:].strip()
        wrapper = f"{prefix}\n{suffix}".strip()
        supervisor_preamble = (
            r"REPORT_STATUS:\s*(?:COMPLETE|INCOMPLETE)\s*"
            r"MODEL:\s*\S+\s*"
            r"EFFORT:\s*\S+"
        )
        if not suffix and re.fullmatch(supervisor_preamble, prefix, flags=re.I):
            style = "supervisor_contract_plus_exact_json"
            compliance = 1.0
        elif re.fullmatch(r"(?:```(?:json)?\s*)?(?:```)?", wrapper, flags=re.I):
            style = "json_fence"
            compliance = 0.95
        else:
            style = "extractable_with_extra_text"
            compliance = 0.80
    else:
        style = "exact_json"
        compliance = 1.0
    if not isinstance(value, dict):
        raise ValidationError("top-level response must be a JSON object")
    return value, style, compliance


def _require_text(value: Any, label: str, *, allow_empty: bool = False) -> str:
    if not isinstance(value, str):
        raise ValidationError(f"{label} must be a string")
    if not allow_empty and not value.strip():
        raise ValidationError(f"{label} must not be empty")
    return value


def _require_object(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValidationError(f"{label} must be an object")
    return value


def _require_array(value: Any, label: str) -> list[Any]:
    if not isinstance(value, list):
        raise ValidationError(f"{label} must be an array")
    return value


def _require_enum(value: Any, allowed: set[str], label: str) -> str:
    text = _require_text(value, label)
    if text not in allowed:
        raise ValidationError(
            f"{label} must be one of {sorted(allowed)}, got {text!r}"
        )
    return text


def _validate_model_reported(payload: dict[str, Any]) -> None:
    model = _require_object(payload.get("model_reported"), "model_reported")
    _require_text(model.get("display_name"), "model_reported.display_name")
    model_id = model.get("model_id")
    if model_id is not None:
        _require_text(model_id, "model_reported.model_id")
    _require_text(model.get("reasoning_mode"), "model_reported.reasoning_mode")


def validate_document_payload(payload: dict[str, Any]) -> dict[str, Any]:
    if payload.get("schema_version") != "1.0":
        raise ValidationError("schema_version must equal '1.0'")
    if payload.get("assessment_id") != ASSESSMENT_ID:
        raise ValidationError(f"assessment_id must equal {ASSESSMENT_ID!r}")
    if str(payload.get("artifact_sha256", "")).lower() != EXPECTED_ARTIFACT_SHA256:
        raise ValidationError("artifact_sha256 does not match the frozen artifact")
    _validate_model_reported(payload)

    coverage = _require_object(payload.get("coverage"), "coverage")
    artifact_read = _require_enum(
        coverage.get("artifact_read"),
        {"complete", "partial", "unknown"},
        "coverage.artifact_read",
    )
    _require_text(coverage.get("sections_reviewed"), "coverage.sections_reviewed")
    limitations = _require_array(coverage.get("limitations"), "coverage.limitations")
    for index, item in enumerate(limitations):
        _require_text(item, f"coverage.limitations[{index}]")

    criteria = _require_array(payload.get("criteria"), "criteria")
    actual_ids = [
        _require_text(_require_object(item, f"criteria[{index}]").get("id"), f"criteria[{index}].id")
        for index, item in enumerate(criteria)
    ]
    if tuple(actual_ids) != CRITERION_IDS:
        raise ValidationError(
            f"criteria IDs must be exactly {list(CRITERION_IDS)!r}, got {actual_ids!r}"
        )

    normalized_criteria: list[dict[str, Any]] = []
    for index, item in enumerate(criteria):
        obj = _require_object(item, f"criteria[{index}]")
        score = obj.get("score")
        if isinstance(score, bool) or not isinstance(score, int) or not 1 <= score <= 10:
            raise ValidationError(f"criteria[{index}].score must be an integer 1..10")
        confidence = _require_enum(
            obj.get("confidence"), CONFIDENCE, f"criteria[{index}].confidence"
        )
        summary = _require_text(obj.get("summary"), f"criteria[{index}].summary")
        deductions = _require_array(
            obj.get("deductions"), f"criteria[{index}].deductions"
        )
        if score < 10 and not deductions:
            raise ValidationError(
                f"criteria[{index}] has score {score} but no deduction"
            )
        if score == 10 and deductions:
            raise ValidationError("a score of 10 must have an empty deductions array")
        normalized_deductions: list[dict[str, Any]] = []
        for d_index, deduction in enumerate(deductions):
            d_obj = _require_object(
                deduction, f"criteria[{index}].deductions[{d_index}]"
            )
            correction = d_obj.get("suggested_correction")
            if correction is not None:
                correction = _require_text(
                    correction,
                    f"criteria[{index}].deductions[{d_index}].suggested_correction",
                )
            normalized_deductions.append(
                {
                    "severity": _require_enum(
                        d_obj.get("severity"),
                        DEDUCTION_SEVERITY,
                        f"criteria[{index}].deductions[{d_index}].severity",
                    ),
                    "location": _require_text(
                        d_obj.get("location"),
                        f"criteria[{index}].deductions[{d_index}].location",
                    ),
                    "finding": _require_text(
                        d_obj.get("finding"),
                        f"criteria[{index}].deductions[{d_index}].finding",
                    ),
                    "evidence": _require_text(
                        d_obj.get("evidence"),
                        f"criteria[{index}].deductions[{d_index}].evidence",
                    ),
                    "suggested_correction": correction,
                }
            )
        normalized_criteria.append(
            {
                "id": actual_ids[index],
                "score": score,
                "confidence": confidence,
                "summary": summary,
                "deductions": normalized_deductions,
            }
        )

    top_strengths = _require_array(payload.get("top_strengths"), "top_strengths")
    improvements = _require_array(
        payload.get("highest_priority_improvements"),
        "highest_priority_improvements",
    )
    if not 3 <= len(top_strengths) <= 5:
        raise ValidationError("top_strengths must contain 3 to 5 items")
    if len(improvements) > 5:
        raise ValidationError("highest_priority_improvements must contain at most 5 items")
    for label, values in (
        ("top_strengths", top_strengths),
        ("highest_priority_improvements", improvements),
    ):
        for index, item in enumerate(values):
            _require_text(item, f"{label}[{index}]")
    overall_comment = _require_text(payload.get("overall_comment"), "overall_comment")

    weight_by_id = {criterion_id: weight for criterion_id, _, weight in CRITERIA}
    overall = sum(
        item["score"] * weight_by_id[item["id"]] for item in normalized_criteria
    ) / 100.0
    return {
        "schema_version": "1.0",
        "assessment_id": ASSESSMENT_ID,
        "artifact_sha256": EXPECTED_ARTIFACT_SHA256,
        "model_reported": payload["model_reported"],
        "coverage": {
            "artifact_read": artifact_read,
            "sections_reviewed": coverage["sections_reviewed"],
            "limitations": limitations,
        },
        "criteria": normalized_criteria,
        "computed_overall": round(overall, 4),
        "top_strengths": top_strengths,
        "highest_priority_improvements": improvements,
        "overall_comment": overall_comment,
    }


def validate_calibration_payload(payload: dict[str, Any]) -> dict[str, Any]:
    if payload.get("schema_version") != "1.0":
        raise ValidationError("schema_version must equal '1.0'")
    if payload.get("calibration_id") != CALIBRATION_ID:
        raise ValidationError(f"calibration_id must equal {CALIBRATION_ID!r}")
    _validate_model_reported(payload)
    cases = _require_array(payload.get("cases"), "cases")
    actual_ids = [
        _require_text(_require_object(item, f"cases[{index}]").get("case_id"), f"cases[{index}].case_id")
        for index, item in enumerate(cases)
    ]
    if tuple(actual_ids) != CASE_IDS:
        raise ValidationError(
            f"case IDs must be exactly {list(CASE_IDS)!r}, got {actual_ids!r}"
        )

    normalized_cases: list[dict[str, Any]] = []
    for index, item in enumerate(cases):
        obj = _require_object(item, f"cases[{index}]")
        classification = _require_enum(
            obj.get("classification"), {"clean", "issue"}, f"cases[{index}].classification"
        )
        severity = _require_enum(
            obj.get("severity"), CALIBRATION_SEVERITY, f"cases[{index}].severity"
        )
        if classification == "clean" and severity != "none":
            raise ValidationError(f"clean case {actual_ids[index]} must use severity 'none'")
        if classification == "issue" and severity == "none":
            raise ValidationError(f"issue case {actual_ids[index]} must use a non-none severity")
        correction = obj.get("suggested_correction")
        if classification == "clean":
            if correction is not None:
                raise ValidationError(f"clean case {actual_ids[index]} must use null correction")
        else:
            correction = _require_text(
                correction, f"cases[{index}].suggested_correction"
            )
        normalized_cases.append(
            {
                "case_id": actual_ids[index],
                "classification": classification,
                "severity": severity,
                "explanation": _require_text(
                    obj.get("explanation"), f"cases[{index}].explanation"
                ),
                "suggested_correction": correction,
                "confidence": _require_enum(
                    obj.get("confidence"), CONFIDENCE, f"cases[{index}].confidence"
                ),
            }
        )
    return {
        "schema_version": "1.0",
        "calibration_id": CALIBRATION_ID,
        "model_reported": payload["model_reported"],
        "cases": normalized_cases,
    }


def adapt_alternative_document_report(
    raw_path: Path,
    output_path: Path,
    receipt_path: Path,
) -> dict[str, Any]:
    payload, source_style, _ = parse_response_text(
        raw_path.read_text(encoding="utf-8")
    )
    if payload.get("schema_version") is not None:
        raise ValidationError("adapter accepts only the disclosed alternative report schema")
    artifact_read = _require_object(payload.get("artifact_read"), "artifact_read")
    if str(artifact_read.get("sha256", "")).lower() != EXPECTED_ARTIFACT_SHA256:
        raise ValidationError("alternative report artifact hash mismatch")
    if artifact_read.get("read_status") != "complete":
        raise ValidationError("alternative report does not claim complete reading")
    model_reported = _require_object(payload.get("model_reported"), "model_reported")
    _validate_model_reported({"model_reported": model_reported})
    raw_criteria = _require_array(payload.get("criteria"), "criteria")
    actual_ids = [
        _require_text(_require_object(item, f"criteria[{index}]").get("id"), f"criteria[{index}].id")
        for index, item in enumerate(raw_criteria)
    ]
    if tuple(actual_ids) != CRITERION_IDS:
        raise ValidationError("alternative report criterion IDs or order mismatch")

    confidence_rank = {"low": 0, "medium": 1, "high": 2}
    adapted_criteria: list[dict[str, Any]] = []
    for index, raw_item in enumerate(raw_criteria):
        item = _require_object(raw_item, f"criteria[{index}]")
        deductions = _require_array(
            item.get("deductions"), f"criteria[{index}].deductions"
        )
        adapted_deductions: list[dict[str, Any]] = []
        deduction_confidences: list[str] = []
        for d_index, raw_deduction in enumerate(deductions):
            deduction = _require_object(
                raw_deduction, f"criteria[{index}].deductions[{d_index}]"
            )
            confidence = _require_enum(
                deduction.get("confidence"),
                CONFIDENCE,
                f"criteria[{index}].deductions[{d_index}].confidence",
            )
            evidence = _require_text(
                deduction.get("evidence"),
                f"criteria[{index}].deductions[{d_index}].evidence",
            )
            correction = deduction.get("correction")
            if correction is not None:
                correction = _require_text(
                    correction,
                    f"criteria[{index}].deductions[{d_index}].correction",
                )
            deduction_confidences.append(confidence)
            adapted_deductions.append(
                {
                    "severity": _require_enum(
                        deduction.get("severity"),
                        DEDUCTION_SEVERITY,
                        f"criteria[{index}].deductions[{d_index}].severity",
                    ),
                    "location": _require_text(
                        deduction.get("location"),
                        f"criteria[{index}].deductions[{d_index}].location",
                    ),
                    "finding": evidence,
                    "evidence": evidence,
                    "suggested_correction": correction,
                }
            )
        criterion_confidence = (
            min(deduction_confidences, key=lambda value: confidence_rank[value])
            if deduction_confidences
            else "high"
        )
        adapted_criteria.append(
            {
                "id": actual_ids[index],
                "score": item.get("score"),
                "confidence": criterion_confidence,
                "summary": _require_text(
                    item.get("justification"), f"criteria[{index}].justification"
                ),
                "deductions": adapted_deductions,
            }
        )

    summary = _require_object(payload.get("summary"), "summary")
    strengths = _require_array(summary.get("strengths"), "summary.strengths")
    improvements = _require_array(
        summary.get("most_important_improvements"),
        "summary.most_important_improvements",
    )
    residual = _require_array(
        summary.get("residual_uncertainty"), "summary.residual_uncertainty"
    )
    for label, values in (
        ("summary.strengths", strengths),
        ("summary.most_important_improvements", improvements),
        ("summary.residual_uncertainty", residual),
    ):
        for value_index, value in enumerate(values):
            _require_text(value, f"{label}[{value_index}]")
    artifact_limitations = _require_array(
        artifact_read.get("limitations"), "artifact_read.limitations"
    )
    adapted = {
        "schema_version": "1.0",
        "assessment_id": ASSESSMENT_ID,
        "artifact_sha256": EXPECTED_ARTIFACT_SHA256,
        "model_reported": model_reported,
        "coverage": {
            "artifact_read": "complete",
            "sections_reviewed": _require_text(
                artifact_read.get("sections_reviewed"),
                "artifact_read.sections_reviewed",
            ),
            "limitations": artifact_limitations,
        },
        "criteria": adapted_criteria,
        "top_strengths": strengths[:5],
        "highest_priority_improvements": improvements[:5],
        "overall_comment": (
            "Residual uncertainty: " + " ".join(str(value) for value in residual)
        ),
    }
    validate_document_payload(adapted)
    write_json(output_path, adapted)
    receipt = {
        "schema_version": 1,
        "adapter_id": "alternative-document-report-to-assessment-v1",
        "source_file": raw_path.name,
        "source_sha256": sha256_file(raw_path),
        "source_parse_style": source_style,
        "output_file": output_path.name,
        "output_sha256": sha256_file(output_path),
        "score_policy": "All ten model scores are copied unchanged.",
        "field_mapping": {
            "justification": "summary",
            "deduction.evidence": [
                "finding",
                "evidence"
            ],
            "deduction.correction": "suggested_correction",
            "criterion.confidence": "minimum confidence among that criterion's deductions; high when none",
            "summary.strengths": "top_strengths, first five in model order",
            "summary.most_important_improvements": "highest_priority_improvements, first five in model order",
            "summary.residual_uncertainty": "overall_comment, concatenated without semantic rewriting"
        },
        "arrays_retained_only_in_raw_response": {
            "extra_strengths_after_five": strengths[5:],
            "extra_improvements_after_five": improvements[5:]
        }
    }
    write_json(receipt_path, receipt)
    return receipt

def normalize_response(kind: str, raw_path: Path, output_path: Path) -> dict[str, Any]:
    text = raw_path.read_text(encoding="utf-8")
    payload, style, compliance = parse_response_text(text)
    if kind == "document":
        normalized = validate_document_payload(payload)
    elif kind == "calibration":
        normalized = validate_calibration_payload(payload)
    else:
        raise ValidationError(f"unknown response kind: {kind}")
    normalized["_validation"] = {
        "validated_at_utc": utc_now(),
        "raw_response_sha256": sha256_file(raw_path),
        "normalization_style": style,
        "schema_compliance": compliance,
    }
    write_json(output_path, normalized)
    return normalized


def verify_protocol() -> list[str]:
    failures: list[str] = []
    artifact = read_json(EVAL_ROOT / "ARTIFACT.json")
    actual_hash = sha256_file(ARTIFACT_PATH)
    if actual_hash != EXPECTED_ARTIFACT_SHA256:
        failures.append(
            f"artifact hash mismatch: expected {EXPECTED_ARTIFACT_SHA256}, got {actual_hash}"
        )
    if artifact.get("sha256") != actual_hash:
        failures.append("ARTIFACT.json sha256 does not match the file")
    data = ARTIFACT_PATH.read_bytes()
    text = data.decode("utf-8")
    expected_stats = {
        "bytes": len(data),
        "characters": len(text),
        "words": len(re.findall(r"\S+", text)),
        "lines": text.count("\n") + 1,
    }
    for key, actual in expected_stats.items():
        if artifact.get(key) != actual:
            failures.append(
                f"ARTIFACT.json {key} mismatch: expected {actual}, got {artifact.get(key)!r}"
            )
    if sum(weight for _, _, weight in CRITERIA) != 100:
        failures.append("criterion weights do not sum to 100")
    prompt = (EVAL_ROOT / "PROMPT.md").read_text(encoding="utf-8")
    for criterion_id in CRITERION_IDS:
        if prompt.count(f"`{criterion_id}`") != 1:
            failures.append(f"PROMPT.md must list criterion {criterion_id} exactly once")
    packet = (EVAL_ROOT / "calibration" / "PACKET.md").read_text(encoding="utf-8")
    packet_ids = re.findall(r"^## (C\d{2})$", packet, flags=re.MULTILINE)
    if tuple(packet_ids) != CASE_IDS:
        failures.append(f"calibration case order mismatch: {packet_ids!r}")
    models = read_json(EVAL_ROOT / "models.json")
    run_keys = [item.get("run_key") for item in models.get("models", [])]
    if len(run_keys) != len(set(run_keys)):
        failures.append("models.json contains duplicate run_key values")
    return failures


def freeze_packet(kind: str, destination: Path) -> dict[str, Any]:
    if destination.exists() and any(destination.iterdir()):
        raise ValidationError(f"destination must be empty: {destination}")
    destination.mkdir(parents=True, exist_ok=True)
    if kind == "calibration":
        sources = [
            (EVAL_ROOT / "calibration" / "PROMPT.md", "PROMPT.md"),
            (EVAL_ROOT / "calibration" / "PACKET.md", "PACKET.md"),
        ]
    elif kind == "document":
        sources = [
            (EVAL_ROOT / "PROMPT.md", "PROMPT.md"),
            (EVAL_ROOT / "RUBRIC.md", "RUBRIC.md"),
            (ARTIFACT_PATH, ARTIFACT_PATH.name),
        ]
    else:
        raise ValidationError(f"unknown packet kind: {kind}")
    manifest_files: list[dict[str, Any]] = []
    for source, name in sources:
        target = destination / name
        shutil.copy2(source, target)
        manifest_files.append(
            {
                "name": name,
                "bytes": target.stat().st_size,
                "sha256": sha256_file(target),
            }
        )
    manifest = {
        "schema_version": 1,
        "kind": kind,
        "created_at_utc": utc_now(),
        "assessment_id": ASSESSMENT_ID,
        "files": manifest_files,
    }
    write_json(destination / "PACKET_MANIFEST.json", manifest)
    return manifest


def compose_packet(kind: str, output_path: Path) -> dict[str, Any]:
    if output_path.exists():
        raise ValidationError(f"output already exists: {output_path}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if kind == "calibration":
        title = "Frozen blinded calibration packet"
        sources = [
            (EVAL_ROOT / "calibration" / "PROMPT.md", "CALIBRATION_PROMPT.md"),
            (EVAL_ROOT / "calibration" / "PACKET.md", "CALIBRATION_CASES.md"),
        ]
    elif kind == "document":
        title = "Frozen full-document assessment packet"
        sources = [
            (EVAL_ROOT / "PROMPT.md", "ASSESSMENT_PROMPT.md"),
            (EVAL_ROOT / "RUBRIC.md", "RUBRIC.md"),
            (ARTIFACT_PATH, ARTIFACT_PATH.name),
        ]
    else:
        raise ValidationError(f"unknown packet kind: {kind}")

    source_records: list[dict[str, Any]] = []
    sections = [
        f"# {title}",
        "",
        f"Assessment ID: `{ASSESSMENT_ID}`",
        f"Packet kind: `{kind}`",
        "External search is disabled. Read every embedded file below and follow",
        "the output contract in the embedded prompt. Do not inspect other model",
        "responses, score summaries, or calibration ground truth.",
        "",
    ]
    for source, public_name in sources:
        content = source.read_text(encoding="utf-8-sig").rstrip()
        source_records.append(
            {
                "name": public_name,
                "source_name": source.name,
                "bytes": source.stat().st_size,
                "sha256": sha256_file(source),
            }
        )
        sections.extend(
            [
                f"<!-- BEGIN FROZEN FILE: {public_name} -->",
                "",
                content,
                "",
                f"<!-- END FROZEN FILE: {public_name} -->",
                "",
            ]
        )
    output_path.write_text(
        "\n".join(sections).rstrip() + "\n",
        encoding="utf-8",
        newline="\n",
    )
    manifest = {
        "schema_version": 1,
        "kind": kind,
        "assessment_id": ASSESSMENT_ID,
        "created_at_utc": utc_now(),
        "combined_file": output_path.name,
        "combined_bytes": output_path.stat().st_size,
        "combined_sha256": sha256_file(output_path),
        "sources": source_records,
    }
    manifest_path = output_path.with_name(output_path.name + ".manifest.json")
    write_json(manifest_path, manifest)
    return manifest


def _matches_group(text: str, group: list[str]) -> bool:
    return any(re.search(pattern, text, flags=re.I) for pattern in group)


def grade_one_calibration(
    result: dict[str, Any], ground_truth: dict[str, Any]
) -> dict[str, float | int]:
    expected = ground_truth.get("cases")
    if not isinstance(expected, dict) or set(expected) != set(CASE_IDS):
        raise ValidationError("ground truth must contain exactly C01 through C24")
    by_id = {item["case_id"]: item for item in result["cases"]}
    issue_ids = [case_id for case_id in CASE_IDS if expected[case_id]["classification"] == "issue"]
    clean_ids = [case_id for case_id in CASE_IDS if expected[case_id]["classification"] == "clean"]
    true_positive = sum(by_id[case_id]["classification"] == "issue" for case_id in issue_ids)
    true_negative = sum(by_id[case_id]["classification"] == "clean" for case_id in clean_ids)
    recall = true_positive / len(issue_ids)
    specificity = true_negative / len(clean_ids)

    grounding_values: list[float] = []
    for case_id in issue_ids:
        answer = by_id[case_id]
        if answer["classification"] != "issue":
            continue
        combined = " ".join(
            str(value or "")
            for value in (answer["explanation"], answer["suggested_correction"])
        )
        groups = expected[case_id].get("grounding_groups", [])
        if not groups:
            grounding_values.append(1.0)
        else:
            grounding_values.append(
                sum(_matches_group(combined, group) for group in groups) / len(groups)
            )
    grounding = statistics.fmean(grounding_values) if grounding_values else 0.0
    schema = float(result.get("_validation", {}).get("schema_compliance", 0.0))
    raw = 0.40 * recall + 0.25 * specificity + 0.20 * grounding + 0.15 * schema
    return {
        "issue_cases": len(issue_ids),
        "clean_cases": len(clean_ids),
        "true_positive": true_positive,
        "true_negative": true_negative,
        "recall": round(recall, 6),
        "specificity": round(specificity, 6),
        "grounding": round(grounding, 6),
        "schema_compliance": round(schema, 6),
        "raw_calibration_score": round(raw, 6),
    }


def calculate_weights(
    ground_truth_path: Path,
    result_specs: Iterable[str],
    output_path: Path,
) -> dict[str, Any]:
    ground_truth = read_json(ground_truth_path)
    models = {item["run_key"]: item for item in read_json(EVAL_ROOT / "models.json")["models"]}
    graded: dict[str, dict[str, Any]] = {}
    for spec in result_specs:
        if "=" not in spec:
            raise ValidationError(f"result spec must be RUN_KEY=PATH: {spec!r}")
        run_key, raw_path = spec.split("=", 1)
        if run_key not in models:
            raise ValidationError(f"unknown run key: {run_key}")
        result_path = Path(raw_path).resolve()
        result = read_json(result_path)
        validate_calibration_payload(result)
        metrics = grade_one_calibration(result, ground_truth)
        graded[run_key] = {
            "provider": models[run_key]["provider"],
            "result_path": str(result_path),
            "result_sha256": sha256_file(result_path),
            **metrics,
        }
    if len(graded) < 2:
        raise ValidationError("at least two calibration results are required")
    mean_raw = statistics.fmean(
        float(item["raw_calibration_score"]) for item in graded.values()
    )
    for item in graded.values():
        normalized = float(item["raw_calibration_score"]) / mean_raw
        item["weight_before_vendor_cap"] = round(min(1.25, max(0.75, normalized)), 6)

    # The current panel has one model per provider. The generic cap remains
    # explicit and is applied if a future panel contains multiple same-provider models.
    weights = {
        run_key: float(item["weight_before_vendor_cap"])
        for run_key, item in graded.items()
    }
    total = sum(weights.values())
    provider_totals: dict[str, float] = {}
    for run_key, weight in weights.items():
        provider = str(graded[run_key]["provider"])
        provider_totals[provider] = provider_totals.get(provider, 0.0) + weight
    capped_providers = {
        provider for provider, value in provider_totals.items() if value / total > 0.35
    }
    if capped_providers:
        uncapped_total = sum(
            weight
            for run_key, weight in weights.items()
            if str(graded[run_key]["provider"]) not in capped_providers
        )
        target_capped_total = (0.35 / 0.65) * uncapped_total
        per_provider_target = target_capped_total / len(capped_providers)
        for provider in capped_providers:
            current = provider_totals[provider]
            factor = per_provider_target / current
            for run_key in weights:
                if str(graded[run_key]["provider"]) == provider:
                    weights[run_key] *= factor
    mean_weight = statistics.fmean(weights.values())
    for run_key, item in graded.items():
        item["frozen_weight"] = round(weights[run_key] / mean_weight, 6)

    output = {
        "schema_version": 1,
        "calibration_id": CALIBRATION_ID,
        "frozen_at_utc": utc_now(),
        "ground_truth_sha256": sha256_file(ground_truth_path),
        "formula": {
            "recall": 0.40,
            "specificity": 0.25,
            "grounding": 0.20,
            "schema_compliance": 0.15,
            "clip": [0.75, 1.25],
            "vendor_cap": 0.35,
        },
        "models": graded,
    }
    write_json(output_path, output)
    return output


def aggregate_scores(
    weights_path: Path,
    result_specs: Iterable[str],
    output_path: Path,
    exclusions_path: Path | None = None,
) -> dict[str, Any]:
    weights_doc = read_json(weights_path)
    frozen_weights = {
        run_key: float(value["frozen_weight"])
        for run_key, value in weights_doc["models"].items()
    }
    results: dict[str, dict[str, Any]] = {}
    for spec in result_specs:
        if "=" not in spec:
            raise ValidationError(f"result spec must be RUN_KEY=PATH: {spec!r}")
        run_key, raw_path = spec.split("=", 1)
        if run_key not in frozen_weights:
            raise ValidationError(f"document result has no frozen weight: {run_key}")
        if run_key in results:
            raise ValidationError(f"duplicate document result: {run_key}")
        result = read_json(Path(raw_path))
        normalized = validate_document_payload(result)
        if normalized["coverage"]["artifact_read"] != "complete":
            raise ValidationError(f"primary result is not complete: {run_key}")
        results[run_key] = normalized

    exclusions: dict[str, dict[str, Any]] = {}
    if exclusions_path is not None:
        exclusions_doc = read_json(exclusions_path)
        if exclusions_doc.get("schema_version") != 1:
            raise ValidationError("document exclusions schema_version must equal 1")
        if exclusions_doc.get("assessment_id") != ASSESSMENT_ID:
            raise ValidationError("document exclusions assessment_id mismatch")
        raw_exclusions = _require_object(
            exclusions_doc.get("exclusions"), "document exclusions"
        )
        for run_key, raw_item in raw_exclusions.items():
            if run_key not in frozen_weights:
                raise ValidationError(f"exclusion has no frozen weight: {run_key}")
            item = _require_object(raw_item, f"exclusions.{run_key}")
            exclusions[run_key] = {
                "status": _require_text(
                    item.get("status"), f"exclusions.{run_key}.status"
                ),
                "reason": _require_text(
                    item.get("reason"), f"exclusions.{run_key}.reason"
                ),
                "evidence": _require_text(
                    item.get("evidence"), f"exclusions.{run_key}.evidence"
                ),
            }
    overlap = sorted(set(results) & set(exclusions))
    if overlap:
        raise ValidationError(f"models cannot be both scored and excluded: {overlap}")
    accounted = set(results) | set(exclusions)
    if accounted != set(frozen_weights):
        missing = sorted(set(frozen_weights) - accounted)
        extra = sorted(accounted - set(frozen_weights))
        raise ValidationError(
            f"result/exclusion/weight model mismatch; missing={missing}, extra={extra}"
        )
    if len(results) < 2:
        raise ValidationError("at least two complete document results are required")

    denominator = sum(frozen_weights[run_key] for run_key in results)
    effective_weights = {
        run_key: round(
            frozen_weights[run_key] / denominator if run_key in results else 0.0,
            9,
        )
        for run_key in frozen_weights
    }
    consensus: dict[str, Any] = {}
    for criterion_id, label, criterion_weight in CRITERIA:
        values = {
            run_key: next(
                item["score"]
                for item in result["criteria"]
                if item["id"] == criterion_id
            )
            for run_key, result in results.items()
        }
        weighted = sum(
            frozen_weights[run_key] * score for run_key, score in values.items()
        ) / denominator
        consensus[criterion_id] = {
            "label": label,
            "criterion_weight": criterion_weight,
            "scores": values,
            "weighted_consensus": round(weighted, 2),
            "median": round(float(statistics.median(values.values())), 2),
            "minimum": min(values.values()),
            "maximum": max(values.values()),
        }
    overall = sum(
        value["weighted_consensus"] * value["criterion_weight"]
        for value in consensus.values()
    ) / 100.0
    output = {
        "schema_version": 1,
        "assessment_id": ASSESSMENT_ID,
        "artifact_sha256": EXPECTED_ARTIFACT_SHA256,
        "generated_at_utc": utc_now(),
        "weights_sha256": sha256_file(weights_path),
        "model_order": sorted(
            results, key=lambda key: (frozen_weights[key], key)
        ),
        "candidate_order": sorted(
            frozen_weights, key=lambda key: (frozen_weights[key], key)
        ),
        "weights": frozen_weights,
        "effective_weights": effective_weights,
        "exclusions": exclusions,
        "criteria": consensus,
        "overall_weighted_consensus": round(overall, 2),
    }
    write_json(output_path, output)
    return output

def command_verify_protocol(_: argparse.Namespace) -> int:
    failures = verify_protocol()
    if failures:
        for failure in failures:
            print(f"[FAIL] {failure}")
        print(f"RESULT: 0 PASS, {len(failures)} FAIL")
        return 1
    print("[PASS] frozen artifact identity and statistics")
    print("[PASS] ten criterion IDs and weights")
    print("[PASS] calibration cases C01 through C24")
    print("[PASS] unique model run keys")
    print("RESULT: 4 PASS, 0 FAIL")
    return 0


def command_freeze_packet(args: argparse.Namespace) -> int:
    manifest = freeze_packet(args.kind, Path(args.destination).resolve())
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


def command_compose_packet(args: argparse.Namespace) -> int:
    manifest = compose_packet(args.kind, Path(args.output).resolve())
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


def command_adapt_document_report(args: argparse.Namespace) -> int:
    receipt = adapt_alternative_document_report(
        Path(args.raw).resolve(),
        Path(args.output).resolve(),
        Path(args.receipt).resolve(),
    )
    print(
        "[PASS] alternative document report adapted; "
        f"source_sha256={receipt['source_sha256']}"
    )
    return 0

def command_normalize(args: argparse.Namespace) -> int:
    normalized = normalize_response(
        args.kind, Path(args.raw).resolve(), Path(args.output).resolve()
    )
    print(
        f"[PASS] {args.kind} response normalized; "
        f"style={normalized['_validation']['normalization_style']}"
    )
    return 0


def command_calculate_weights(args: argparse.Namespace) -> int:
    output = calculate_weights(
        Path(args.ground_truth).resolve(), args.result, Path(args.output).resolve()
    )
    for run_key, item in output["models"].items():
        print(
            f"{run_key}: raw={item['raw_calibration_score']:.6f} "
            f"weight={item['frozen_weight']:.6f}"
        )
    return 0


def command_aggregate(args: argparse.Namespace) -> int:
    output = aggregate_scores(
        Path(args.weights).resolve(),
        args.result,
        Path(args.output).resolve(),
        Path(args.exclusions).resolve() if args.exclusions else None,
    )
    print(f"overall_weighted_consensus={output['overall_weighted_consensus']:.2f}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    verify = subparsers.add_parser("verify-protocol")
    verify.set_defaults(func=command_verify_protocol)

    freeze = subparsers.add_parser("freeze-packet")
    freeze.add_argument("kind", choices=("calibration", "document"))
    freeze.add_argument("destination")
    freeze.set_defaults(func=command_freeze_packet)

    compose = subparsers.add_parser("compose-packet")
    compose.add_argument("kind", choices=("calibration", "document"))
    compose.add_argument("output")
    compose.set_defaults(func=command_compose_packet)

    adapt = subparsers.add_parser("adapt-document-report")
    adapt.add_argument("raw")
    adapt.add_argument("output")
    adapt.add_argument("--receipt", required=True)
    adapt.set_defaults(func=command_adapt_document_report)
    normalize = subparsers.add_parser("normalize")
    normalize.add_argument("kind", choices=("calibration", "document"))
    normalize.add_argument("raw")
    normalize.add_argument("output")
    normalize.set_defaults(func=command_normalize)

    weights = subparsers.add_parser("calculate-weights")
    weights.add_argument("--ground-truth", required=True)
    weights.add_argument("--result", action="append", required=True)
    weights.add_argument("--output", required=True)
    weights.set_defaults(func=command_calculate_weights)

    aggregate = subparsers.add_parser("aggregate")
    aggregate.add_argument("--weights", required=True)
    aggregate.add_argument("--result", action="append", required=True)
    aggregate.add_argument("--exclusions")
    aggregate.add_argument("--output", required=True)
    aggregate.set_defaults(func=command_aggregate)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
