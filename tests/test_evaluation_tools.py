from __future__ import annotations

import importlib.util
import json
import shutil
import unittest
import uuid
from contextlib import contextmanager
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "scripts" / "evaluation_tools.py"
SPEC = importlib.util.spec_from_file_location("evaluation_tools", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
evaluation_tools = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(evaluation_tools)


@contextmanager
def writable_temporary_directory():
    """Create a test directory that inherits usable Windows sandbox ACLs."""
    parent = ROOT / ".test-tmp"
    parent.mkdir(exist_ok=True)
    path = parent / uuid.uuid4().hex
    path.mkdir()
    try:
        yield str(path)
    finally:
        shutil.rmtree(path)
        if parent.is_dir() and not any(parent.iterdir()):
            parent.rmdir()


def valid_model() -> dict[str, object]:
    return {
        "display_name": "Test Model",
        "model_id": "test-model",
        "reasoning_mode": "test",
    }


def valid_calibration() -> dict[str, object]:
    return {
        "schema_version": "1.0",
        "calibration_id": evaluation_tools.CALIBRATION_ID,
        "model_reported": valid_model(),
        "cases": [
            {
                "case_id": case_id,
                "classification": "clean",
                "severity": "none",
                "explanation": "The passage is internally sound.",
                "suggested_correction": None,
                "confidence": "high",
            }
            for case_id in evaluation_tools.CASE_IDS
        ],
    }


def valid_document() -> dict[str, object]:
    return {
        "schema_version": "1.0",
        "assessment_id": evaluation_tools.ASSESSMENT_ID,
        "artifact_sha256": evaluation_tools.EXPECTED_ARTIFACT_SHA256,
        "model_reported": valid_model(),
        "coverage": {
            "artifact_read": "complete",
            "sections_reviewed": "1-60 and appendices",
            "limitations": [],
        },
        "criteria": [
            {
                "id": criterion_id,
                "score": 10,
                "confidence": "high",
                "summary": "No material defect found.",
                "deductions": [],
            }
            for criterion_id in evaluation_tools.CRITERION_IDS
        ],
        "top_strengths": ["A", "B", "C"],
        "highest_priority_improvements": [],
        "overall_comment": "Strong overall.",
    }


class EvaluationToolsTests(unittest.TestCase):
    def test_protocol_is_internally_consistent(self) -> None:
        self.assertEqual(evaluation_tools.verify_protocol(), [])

    def test_exact_json_parser(self) -> None:
        payload, style, compliance = evaluation_tools.parse_response_text(
            json.dumps(valid_calibration())
        )
        self.assertEqual(payload["calibration_id"], evaluation_tools.CALIBRATION_ID)
        self.assertEqual(style, "exact_json")
        self.assertEqual(compliance, 1.0)

    def test_fenced_json_parser(self) -> None:
        text = "```json\n" + json.dumps(valid_calibration()) + "\n```"
        _, style, compliance = evaluation_tools.parse_response_text(text)
        self.assertEqual(style, "json_fence")
        self.assertEqual(compliance, 0.95)

    def test_supervisor_contract_wrapper_parser(self) -> None:
        text = (
            "REPORT_STATUS: COMPLETE\n"
            "MODEL: claude-sonnet-5\n"
            "EFFORT: max\n\n"
            "{\"schema_version\": \"1.0\"}\n"
        )
        value, style, compliance = evaluation_tools.parse_response_text(text)
        self.assertEqual(value["schema_version"], "1.0")
        self.assertEqual(style, "supervisor_contract_plus_exact_json")
        self.assertEqual(compliance, 1.0)

    def test_document_score_below_ten_requires_deduction(self) -> None:
        payload = valid_document()
        payload["criteria"][0]["score"] = 9  # type: ignore[index]
        with self.assertRaises(evaluation_tools.ValidationError):
            evaluation_tools.validate_document_payload(payload)

    def test_document_overall_is_computed(self) -> None:
        normalized = evaluation_tools.validate_document_payload(valid_document())
        self.assertEqual(normalized["computed_overall"], 10.0)

    def test_aggregate_accepts_a_document_exclusion_with_zero_effective_weight(self) -> None:
        with writable_temporary_directory() as directory:
            root = Path(directory)
            weights = {
                "schema_version": 1,
                "models": {
                    "gemini-3.6-flash": {"frozen_weight": 0.9},
                    "qwen-3.8-max-preview-web": {"frozen_weight": 1.0},
                    "deepseek-v4-pro-web": {"frozen_weight": 1.1},
                },
            }
            weights_path = root / "weights.json"
            weights_path.write_text(json.dumps(weights), encoding="utf-8")
            result_specs = []
            for run_key in ("gemini-3.6-flash", "qwen-3.8-max-preview-web"):
                path = root / f"{run_key}.json"
                path.write_text(json.dumps(valid_document()), encoding="utf-8")
                result_specs.append(f"{run_key}={path}")
            exclusions = {
                "schema_version": 1,
                "assessment_id": evaluation_tools.ASSESSMENT_ID,
                "exclusions": {
                    "deepseek-v4-pro-web": {
                        "status": "excluded_technical_failure",
                        "reason": "Provider context limit.",
                        "evidence": "runs/deepseek/failure.json",
                    }
                },
            }
            exclusions_path = root / "exclusions.json"
            exclusions_path.write_text(json.dumps(exclusions), encoding="utf-8")
            output = evaluation_tools.aggregate_scores(
                weights_path,
                result_specs,
                root / "aggregate.json",
                exclusions_path,
            )
            self.assertEqual(
                output["model_order"],
                ["gemini-3.6-flash", "qwen-3.8-max-preview-web"],
            )
            self.assertEqual(
                output["effective_weights"]["deepseek-v4-pro-web"], 0.0
            )
            self.assertAlmostEqual(sum(output["effective_weights"].values()), 1.0)

    def test_aggregate_rejects_an_unaccounted_weighted_model(self) -> None:
        with writable_temporary_directory() as directory:
            root = Path(directory)
            weights_path = root / "weights.json"
            weights_path.write_text(
                json.dumps(
                    {
                        "models": {
                            "gemini-3.6-flash": {"frozen_weight": 1.0},
                            "qwen-3.8-max-preview-web": {"frozen_weight": 1.0},
                            "deepseek-v4-pro-web": {"frozen_weight": 1.0},
                        }
                    }
                ),
                encoding="utf-8",
            )
            result_specs = []
            for run_key in ("gemini-3.6-flash", "qwen-3.8-max-preview-web"):
                path = root / f"{run_key}.json"
                path.write_text(json.dumps(valid_document()), encoding="utf-8")
                result_specs.append(f"{run_key}={path}")
            with self.assertRaises(evaluation_tools.ValidationError):
                evaluation_tools.aggregate_scores(
                    weights_path, result_specs, root / "aggregate.json"
                )

    def test_alternative_document_adapter_preserves_scores(self) -> None:
        with writable_temporary_directory() as directory:
            root = Path(directory)
            payload = {
                "artifact_read": {
                    "sha256": evaluation_tools.EXPECTED_ARTIFACT_SHA256,
                    "read_status": "complete",
                    "sections_reviewed": "1-60 and appendices",
                    "limitations": ["Offline."],
                },
                "model_reported": valid_model(),
                "criteria": [
                    {
                        "id": criterion_id,
                        "score": 9,
                        "justification": "Strong with one localized issue.",
                        "deductions": [
                            {
                                "severity": "minor",
                                "confidence": "medium",
                                "location": "Section 1.",
                                "evidence": "A bounded issue is present.",
                                "correction": "Correct the bounded issue.",
                            }
                        ],
                    }
                    for criterion_id in evaluation_tools.CRITERION_IDS
                ],
                "summary": {
                    "strengths": ["A", "B", "C"],
                    "most_important_improvements": ["1", "2", "3", "4", "5", "6"],
                    "residual_uncertainty": ["Offline only."],
                },
            }
            raw = root / "raw.md"
            raw.write_text(
                "REPORT_STATUS: COMPLETE\nMODEL: test-model\nEFFORT: max\n"
                + json.dumps(payload),
                encoding="utf-8",
            )
            output = root / "adapted.json"
            receipt = root / "receipt.json"
            evaluation_tools.adapt_alternative_document_report(
                raw, output, receipt
            )
            adapted = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(
                [item["score"] for item in adapted["criteria"]], [9] * 10
            )
            self.assertEqual(adapted["criteria"][0]["confidence"], "medium")
            self.assertEqual(len(adapted["highest_priority_improvements"]), 5)
            receipt_data = json.loads(receipt.read_text(encoding="utf-8"))
            self.assertEqual(
                receipt_data["arrays_retained_only_in_raw_response"][
                    "extra_improvements_after_five"
                ],
                ["6"],
            )

    def test_compose_document_packet_is_manifested(self) -> None:
        with writable_temporary_directory() as directory:
            output = Path(directory) / "document-packet.md"
            manifest = evaluation_tools.compose_packet("document", output)
            text = output.read_text(encoding="utf-8")
            self.assertIn("BEGIN FROZEN FILE: ASSESSMENT_PROMPT.md", text)
            self.assertIn("BEGIN FROZEN FILE: RUBRIC.md", text)
            self.assertIn("BEGIN FROZEN FILE: extended_notes_on_ai_en_v1.0.md", text)
            self.assertEqual(manifest["combined_sha256"], evaluation_tools.sha256_file(output))
            self.assertTrue(output.with_name(output.name + ".manifest.json").is_file())

    def test_freeze_packet_contains_only_expected_document_files(self) -> None:
        with writable_temporary_directory() as directory:
            destination = Path(directory) / "packet"
            manifest = evaluation_tools.freeze_packet("document", destination)
            names = {item["name"] for item in manifest["files"]}
            self.assertEqual(
                names,
                {"PROMPT.md", "RUBRIC.md", "extended_notes_on_ai_en_v1.0.md"},
            )
            self.assertTrue((destination / "PACKET_MANIFEST.json").is_file())


if __name__ == "__main__":
    unittest.main()
