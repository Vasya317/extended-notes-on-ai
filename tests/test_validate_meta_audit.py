from __future__ import annotations

import importlib.util
import json
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "scripts" / "validate_meta_audit.py"
SPEC = importlib.util.spec_from_file_location("validate_meta_audit", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
validate_meta_audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(validate_meta_audit)


class MetaAuditValidationTests(unittest.TestCase):
    def setUp(self) -> None:
        root = ROOT / "evaluations" / "en-v1.0"
        self.payload = json.loads((root / "META_AUDIT.json").read_text("utf-8"))
        self.aggregate = json.loads((root / "AGGREGATE.json").read_text("utf-8"))
        self.validation = validate_meta_audit.validate_meta_payload(
            self.payload, self.aggregate
        )

    def test_meta_audit_covers_every_moderate_deduction(self) -> None:
        self.assertEqual(
            self.validation["moderate_check_counts"],
            {
                "expected_total": 14,
                "actual_total": 14,
                "by_verdict": {"partly_supported": 6, "supported": 8},
            },
        )
        self.assertEqual(self.validation["errors"], [])

    def test_meta_auditor_summary_mismatch_is_disclosed(self) -> None:
        self.assertEqual(self.validation["status"], "pass_with_warning")
        self.assertEqual(
            [item["code"] for item in self.validation["warnings"]],
            ["summary_moderate_count_mismatch", "summary_minor_count_mismatch"],
        )


if __name__ == "__main__":
    unittest.main()
