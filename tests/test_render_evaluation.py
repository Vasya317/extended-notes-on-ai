from __future__ import annotations

import importlib.util
import re
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "scripts" / "render_evaluation.py"
SPEC = importlib.util.spec_from_file_location("render_evaluation", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
render_evaluation = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(render_evaluation)


class RenderEvaluationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.block = render_evaluation.render_block(
            ROOT / "evaluations" / "en-v1.0" / "AGGREGATE.json",
            ROOT / "evaluations" / "en-v1.0" / "calibration" / "WEIGHTS.json",
            link_prefix="",
        )

    def test_primary_columns_follow_frozen_calibration_order(self) -> None:
        header = next(
            line for line in self.block.splitlines() if line.startswith("| Criterion |")
        )
        labels = [
            "Gemini 3.6 Flash",
            "Claude Fable 5",
            "Qwen3.8 Max Preview",
            "GPT-5.6 Sol",
        ]
        offsets = [header.index(label) for label in labels]
        self.assertEqual(offsets, sorted(offsets))
        self.assertTrue(header.endswith("| Weighted consensus |"))

    def test_block_exposes_methodology_logs_and_nonparticipants(self) -> None:
        self.assertIn("Weighted consensus: 8.93/10", self.block)
        self.assertIn("Effective consensus share", self.block)
        self.assertIn("evaluations/en-v1.0/META_AUDIT.json", self.block)
        self.assertIn("evaluations/en-v1.0/META_AUDIT_VALIDATION.json", self.block)
        self.assertIn("DeepSeek V4-Pro is N/A, not a low score", self.block)
        self.assertIn("GLM-5.2", self.block)
        self.assertIn("Kimi K2.6", self.block)
        self.assertIn("MiniMax M3", self.block)
        self.assertIn("Claude Opus 5 meta-auditor", self.block)
        self.assertIn("Meta-audit removed the sole deduction", self.block)
        self.assertIn("## Reproducible multi-model review", self.block)
        self.assertIn(
            "<summary><strong>Open the complete score table and deduction summaries</strong></summary>",
            self.block,
        )
        self.assertIn("On any device, click the score", self.block)

    def test_primary_markdown_table_has_six_columns(self) -> None:
        lines = self.block.splitlines()
        start = next(i for i, line in enumerate(lines) if line.startswith("| Criterion |"))
        end = next(
            i for i, line in enumerate(lines[start:], start)
            if line.startswith("| Effective consensus share |")
        )
        self.assertTrue(all(line.count("|") == 7 for line in lines[start : end + 1]))

    def test_scores_below_ten_are_links_with_hover_titles(self) -> None:
        aggregate = render_evaluation.read_json(
            ROOT / "evaluations" / "en-v1.0" / "AGGREGATE.json"
        )
        results = render_evaluation.load_results(aggregate["model_order"])
        expected = sum(
            1
            for result in results.values()
            for item in result["criteria"]
            if float(item["score"]) < 10
        )
        pattern = re.compile(
            r'\[(\d+(?:\.\d+)?)\]\('
            r'(evaluations/en-v1\.0/runs/[^/]+/document/normalized\.json) '
            r'"([^"]+)"\)'
        )
        links = pattern.findall(self.block)

        self.assertEqual(len(links), expected)
        self.assertTrue(all(float(score) < 10 for score, _, _ in links))
        self.assertTrue(all(title.strip() for _, _, title in links))
        self.assertTrue(all((ROOT / target).is_file() for _, target, _ in links))
        self.assertNotRegex(
            self.block,
            r'\[10(?:\.0+)?\]\([^)]*normalized\.json',
        )
        self.assertNotIn("<abbr", self.block)
        self.assertIn("Scores below 10 are links", self.block)

    def test_injection_without_markers_uses_contents_anchor(self) -> None:
        temporary_root = ROOT / "tmp"
        temporary_root.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=temporary_root) as temp_dir:
            readme = Path(temp_dir) / "README.md"
            readme.write_text(
                "# Example\n\n## Inside the notes\n\nPreview.\n\n## Complete contents\n",
                encoding="utf-8",
            )
            render_evaluation.inject_readme(readme, self.block)
            updated = readme.read_text(encoding="utf-8")

        self.assertLess(
            updated.index(render_evaluation.START_MARKER),
            updated.index("## Complete contents"),
        )
        self.assertGreater(
            updated.index(render_evaluation.START_MARKER),
            updated.index("## Inside the notes"),
        )

    def test_disclosure_and_public_text_are_clean(self) -> None:
        self.assertIn("Vasily Stodolsky designed the project", self.block)
        self.assertIn("not human peer review", self.block)
        self.assertIn("not provider endorsements", self.block)
        self.assertNotIn("В·", self.block)
        self.assertNotIn("вЂ", self.block)
        self.assertNotIn("overall 8.05", self.block)
        self.assertNotIn("\ufffd", self.block)


if __name__ == "__main__":
    unittest.main()
