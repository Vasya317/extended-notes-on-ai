from __future__ import annotations

import argparse
import html
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
EVAL_ROOT = ROOT / "evaluations" / "en-v1.0"
START_MARKER = "<!-- MODEL-ASSESSMENT:START -->"
END_MARKER = "<!-- MODEL-ASSESSMENT:END -->"


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"JSON root must be an object: {path}")
    return value


def model_manifest() -> dict[str, dict[str, Any]]:
    document = read_json(EVAL_ROOT / "models.json")
    return {str(item["run_key"]): item for item in document["models"]}


def primary_order(
    models: dict[str, dict[str, Any]], aggregation: dict[str, Any] | None
) -> list[str]:
    if aggregation is not None:
        order = [str(item) for item in aggregation["model_order"]]
        if any(item not in models for item in order):
            raise ValueError("aggregation references an unknown model")
        return order
    candidates = [
        item
        for item in models.values()
        if str(item.get("panel", "")).startswith("primary")
    ]
    return [
        str(item["run_key"])
        for item in sorted(candidates, key=lambda item: int(item["display_order"]))
    ]


def load_results(order: list[str]) -> dict[str, dict[str, Any]]:
    results: dict[str, dict[str, Any]] = {}
    for run_key in order:
        path = EVAL_ROOT / "runs" / run_key / "document" / "normalized.json"
        if path.is_file():
            results[run_key] = read_json(path)
    return results


def load_meta_checks() -> dict[tuple[str, str], list[dict[str, Any]]]:
    path = EVAL_ROOT / "META_AUDIT.json"
    if not path.is_file():
        return {}
    document = read_json(path)
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for item in document.get("finding_checks", []):
        key = (str(item["source_model"]), str(item["criterion"]))
        grouped.setdefault(key, []).append(item)
    return grouped


def deduction_tooltip(
    item: dict[str, Any],
    run_key: str,
    checks: list[dict[str, Any]],
) -> str:
    deductions = item.get("deductions", [])
    if not deductions:
        if run_key == "gemini-3.6-flash":
            return (
                "No deductions reported. Meta-audit: retained under the frozen rules "
                "but disclosed as a non-discriminating all-10 outlier."
            )
        return "No deductions reported."
    if len(deductions) == 1 and any(
        check.get("publication_effect") == "remove tooltip" for check in checks
    ):
        return (
            "Meta-audit removed the sole deduction from this hover summary as "
            "unsupported. The immutable source score and raw log remain unchanged."
        )
    fragments = [
        f"{deduction['severity']}: "
        f"{str(deduction['location']).replace(chr(0xFFFD), '§')} — "
        f"{deduction['finding']}"
        for deduction in deductions
    ]
    if checks:
        verdicts: dict[str, int] = {}
        for check in checks:
            verdict = str(check["verdict"]).replace("_", " ")
            verdicts[verdict] = verdicts.get(verdict, 0) + 1
        summary = ", ".join(
            f"{count} {verdict}" for verdict, count in sorted(verdicts.items())
        )
        fragments.append(
            f"Meta-audit checked {len(checks)} deduction(s): {summary}."
        )
    text = " / ".join(fragments)
    return text if len(text) <= 700 else text[:697] + "..."


def score_cell(
    result: dict[str, Any] | None,
    criterion_id: str,
    run_key: str,
    checks: list[dict[str, Any]],
    link_prefix: str,
) -> str:
    if result is None:
        return "Pending"
    item = next(value for value in result["criteria"] if value["id"] == criterion_id)
    score = item["score"]
    if float(score) >= 10:
        return str(score)
    title = html.escape(deduction_tooltip(item, run_key, checks), quote=True)
    result_link = link(
        link_prefix,
        f"evaluations/en-v1.0/runs/{run_key}/document/normalized.json",
    )
    return f'[{score}]({result_link} "{title}")'


def overall_cell(result: dict[str, Any] | None) -> str:
    if result is None:
        return "Pending"
    return f'{float(result["computed_overall"]):.2f}'


def link(prefix: str, value: str) -> str:
    return prefix + value


def render_block(
    aggregation_path: Path | None = None,
    weights_path: Path | None = None,
    *,
    link_prefix: str = "../../",
) -> str:
    models = model_manifest()
    aggregation = read_json(aggregation_path) if aggregation_path else None
    weights = read_json(weights_path) if weights_path else None
    order = primary_order(models, aggregation)
    results = load_results(order)
    meta_checks = load_meta_checks()
    consensus_summary = (
        f"{aggregation['overall_weighted_consensus']:.2f}/10 from "
        f"{len(order)} complete full-document assessments"
        if aggregation is not None
        else "pending final aggregation"
    )

    heading_cells = ["Criterion"]
    for run_key in order:
        item = models[run_key]
        result_link = link(
            link_prefix,
            f"evaluations/en-v1.0/runs/{run_key}/document/normalized.json",
        )
        heading_cells.append(
            f"[{item['public_label']}]({result_link})"
            f"<br><sub>{item['planned_surface']}</sub>"
        )
    heading_cells.append("Weighted consensus")
    lines = [
        START_MARKER,
        "## Reproducible multi-model review",
        "",
        "**English edition v1.0 · immutable artifact · SHA-256 "
        "`a9fdbc80fadac3c826966d35595cd41a9b4216864c0de2606823ea1f6f284759`**",
        "",
        f"**Weighted consensus: {consensus_summary}.**",
        "",
        "This is a disclosed AI-model assessment, not human peer review or proof",
        "of correctness. Every included evaluator receives the same frozen artifact,",
        "rubric, and blind calibration packet. Columns are ordered by calibration",
        "performance within this assessment, not by a claimed universal intelligence",
        "ranking. Full scores, localized deductions, execution surfaces, and raw",
        "logs remain public below.",
        "",
        f"[Exact prompt]({link(link_prefix, 'evaluations/en-v1.0/PROMPT.md')}) · "
        f"[Anchored rubric]({link(link_prefix, 'evaluations/en-v1.0/RUBRIC.md')}) · "
        f"[Methodology]({link(link_prefix, 'evaluations/en-v1.0/METHODOLOGY.md')}) · "
        f"[Access and surfaces]({link(link_prefix, 'evaluations/en-v1.0/ACCESS.md')}) · "
        f"[Meta-audit]({link(link_prefix, 'evaluations/en-v1.0/META_AUDIT.json')}) · "
        f"[Validation receipt]({link(link_prefix, 'evaluations/en-v1.0/META_AUDIT_VALIDATION.json')}) · "
        f"[All logs]({link(link_prefix, 'evaluations/en-v1.0/runs/')})",
        "",
        "<details>",
        "<summary><strong>Open the complete score table and deduction summaries</strong></summary>",
        "",
        "Scores below 10 are links. On desktop, hover for the localized deduction.",
        "On any device, click the score to open that model's complete assessment log.",
        "",
        "| " + " | ".join(heading_cells) + " |",
        "| " + " | ".join(["---"] + ["---:"] * (len(heading_cells) - 1)) + " |",
    ]

    criteria = [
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
    ]
    for criterion_id, label, criterion_weight in criteria:
        cells = [f"{label} ({criterion_weight}%)"]
        cells.extend(
            score_cell(
                results.get(run_key),
                criterion_id,
                run_key,
                meta_checks.get((run_key, criterion_id), []),
                link_prefix,
            )
            for run_key in order
        )
        consensus = (
            f"{aggregation['criteria'][criterion_id]['weighted_consensus']:.2f}"
            if aggregation is not None
            else "Pending"
        )
        cells.append(consensus)
        lines.append("| " + " | ".join(cells) + " |")

    overall = ["**Overall (criterion-weighted)**"]
    overall.extend(overall_cell(results.get(run_key)) for run_key in order)
    overall.append(
        f"**{aggregation['overall_weighted_consensus']:.2f}**"
        if aggregation is not None
        else "**Pending**"
    )
    lines.append("| " + " | ".join(overall) + " |")

    calibration = ["Calibration weight"]
    for run_key in order:
        if weights is None or run_key not in weights.get("models", {}):
            calibration.append("Pending")
        else:
            calibration.append(f"{weights['models'][run_key]['frozen_weight']:.3f}")
    calibration.append("—")
    lines.append("| " + " | ".join(calibration) + " |")

    effective = ["Effective consensus share"]
    for run_key in order:
        if aggregation is None:
            effective.append("Pending")
        else:
            effective.append(
                f"{100 * aggregation['effective_weights'][run_key]:.2f}%"
            )
    effective.append("100%")
    lines.append("| " + " | ".join(effective) + " |")
    lines.extend(
        [
            "",
            "DeepSeek V4-Pro is N/A, not a low score: its official web surface",
            "rejected the complete packet as 78% over the accepted limit. GLM-5.2,",
            "Kimi K2.6, MiniMax M3, and the Sonnet pilot are documented below but",
            "never enter the weighted consensus.",
            "",
            "The independent Opus meta-audit reproduced the 8.93 arithmetic and",
            "verified the strongest convergences: duplicated passages, wrong semantic",
            "cross-link destinations, coarse source attribution, and malformed ranges.",
            "It checked all 14 moderate deductions, retained all four scored runs, and",
            "marked one unsupported Qwen deduction for removal from hover text.",
            "",
            "</details>",
        ]
    )

    lines.extend(
        [
            "",
            "<details>",
            "<summary><strong>Execution surfaces, eligibility, and logs</strong></summary>",
            "",
            "| Model | Exact identity evidence | Surface | Access | Status and logs |",
            "|---|---|---|---|---|",
        ]
    )
    for item in sorted(models.values(), key=lambda value: int(value["display_order"])):
        run_key = str(item["run_key"])
        identity = item.get("exact_model_id") or item.get("visible_ui_label") or "UI label only"
        run_directory = EVAL_ROOT / "runs" / run_key
        if run_directory.is_dir():
            run_link = link(link_prefix, f"evaluations/en-v1.0/runs/{run_key}/")
            status_and_log = f"{item['status']} · [log directory]({run_link})"
        else:
            status_and_log = f"{item['status']} · no public run log"
        lines.append(
            "| "
            + " | ".join(
                [
                    str(item["public_label"]),
                    f"`{identity}`",
                    str(item["planned_surface"]),
                    str(item["access_type"]),
                    status_and_log,
                ]
            )
            + " |"
        )
    lines.extend(
        [
            "",
            "Partial-context and technically invalid runs are retained separately and",
            "receive zero primary-consensus weight. Model families are capped at 35%",
            "of total weight. Raw responses, normalized JSON, hashes, visible model",
            "labels, reasoning settings, timestamps, and execution surfaces are retained.",
            "",
            "Vasily Stodolsky designed the project, set the scope and acceptance rules,",
            "reviewed the stages, and remains the responsible editor. GPT-5.6 Sol Max",
            "was the primary production and release-assembly model; Claude Opus 5 Max",
            "independently audited the editions and this assessment. Gemini, Qwen,",
            "Claude Fable, and GPT supplied the displayed document judgments.",
            "The scores are not provider endorsements. See the repository's",
            f"[AI methodology and disclosure]({link(link_prefix, 'docs/AI-METHODOLOGY.md')}).",
            "",
            "</details>",
            END_MARKER,
            "",
        ]
    )
    return "\n".join(lines)


def inject_readme(readme_path: Path, block: str) -> None:
    text = readme_path.read_text(encoding="utf-8")
    if START_MARKER in text or END_MARKER in text:
        start = text.index(START_MARKER)
        end = text.index(END_MARKER, start) + len(END_MARKER)
        updated = text[:start] + block.strip() + text[end:]
    else:
        anchor = "## Complete contents"
        if text.count(anchor) != 1:
            raise ValueError("README assessment insertion point is missing or ambiguous")
        updated = text.replace(anchor, block.strip() + "\n\n" + anchor, 1)
    readme_path.write_text(updated.rstrip() + "\n", encoding="utf-8", newline="\n")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--aggregation")
    parser.add_argument("--weights")
    parser.add_argument("--link-prefix", default="../../")
    parser.add_argument("--inject-readme", action="store_true")
    args = parser.parse_args()
    block = render_block(
        Path(args.aggregation).resolve() if args.aggregation else None,
        Path(args.weights).resolve() if args.weights else None,
        link_prefix=args.link_prefix,
    )
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("# Assessment block preview\n\n" + block, encoding="utf-8", newline="\n")
    if args.inject_readme:
        inject_readme(ROOT / "README.md", render_block(
            Path(args.aggregation).resolve() if args.aggregation else None,
            Path(args.weights).resolve() if args.weights else None,
            link_prefix="",
        ))
    print(f"WROTE={output}")
    print(f"PRIMARY_COLUMNS={len(primary_order(model_manifest(), read_json(Path(args.aggregation).resolve()) if args.aggregation else None))}")
    print(f"README_INJECTED={args.inject_readme}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())