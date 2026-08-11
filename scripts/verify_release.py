from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

from pypdf import PdfReader


ROOT = Path(__file__).resolve().parents[1]
EVAL_ROOT = ROOT / "evaluations" / "en-v1.0"

RELEASES = [
    {
        "key": "English v1.0",
        "markdown": ROOT / "extended_notes_on_ai_en_v1.0.md",
        "pdf": ROOT / "output" / "pdf" / "extended_notes_on_ai_en_v1.0.pdf",
        "title": "Extended Notes on AI",
        "version_marker": "**English edition:** v1.0",
        "language": "en",
        "pages": 268,
        "markdown_sha256": "A9FDBC80FADAC3C826966D35595CD41A9B4216864C0DE2606823EA1F6F284759",
        "bytes": 8_639_267,
        "sha256": "16CF74E0BAF117298115AC9F9891EB4965240D27C2932974C4FC8F1413398A0E",
        "links": 4_520,
    },
    {
        "key": "Russian v6",
        "markdown": ROOT / "extended_notes_on_ai_ru_v6.md",
        "pdf": ROOT / "output" / "pdf" / "extended_notes_on_ai_ru_v6.pdf",
        "title": "\u0420\u0430\u0441\u0448\u0438\u0440\u0435\u043d\u043d\u044b\u0439 \u043a\u043e\u043d\u0441\u043f\u0435\u043a\u0442 \u043f\u043e \u0438\u0441\u043a\u0443\u0441\u0441\u0442\u0432\u0435\u043d\u043d\u043e\u043c\u0443 \u0438\u043d\u0442\u0435\u043b\u043b\u0435\u043a\u0442\u0443",
        "version_marker": "**\u0412\u0435\u0440\u0441\u0438\u044f \u0438\u0437\u0434\u0430\u043d\u0438\u044f:** v6",
        "language": "ru",
        "pages": 284,
        "markdown_sha256": "FAE7FBA0108F3C1640E5B53645346AC32D910C536263CE3CF17B72A8BEA10828",
        "bytes": 8_929_414,
        "sha256": "08640F301EDFD6EB20C9C0C9D0A105CD30DA59D1B3244ABCBEF68691547F92CB",
        "links": 4_533,
    },
]

PUBLIC_ENGLISH_FILES = [
    ROOT / "README.md",
    ROOT / "CHANGES.md",
    ROOT / "LICENSE.md",
    ROOT / "LICENSE-CODE.md",
    ROOT / "SHA256SUMS.txt",
    ROOT / "CONTRIBUTING.md",
    ROOT / "docs" / "AI-METHODOLOGY.md",
    ROOT / "docs" / "VALIDATION.md",
    ROOT / "assets" / "README.md",
    EVAL_ROOT / "README.md",
    EVAL_ROOT / "ACCESS.md",
    EVAL_ROOT / "METHODOLOGY.md",
    EVAL_ROOT / "MODEL_MANIFEST.md",
    EVAL_ROOT / "PROMPT.md",
    EVAL_ROOT / "RUBRIC.md",
    EVAL_ROOT / "META_AUDIT_PROMPT.md",
    EVAL_ROOT / "PREVIEW.md",
    EVAL_ROOT / "models.json",
    EVAL_ROOT / "META_AUDIT.json",
    EVAL_ROOT / "META_AUDIT_VALIDATION.json",
]

failures: list[str] = []
passes: list[str] = []

CANONICAL_OWNER_EMAIL = "37618262+Vasya317@users.noreply.github.com"
OWNER_AUTHOR_NAMES = {"vasily", "vasily stodolsky", "vasya317"}
FORBIDDEN_GIT_IDENTITIES = {"vasya713", "vstodolsky@nes.ru"}


def check(condition: bool, label: str, detail: str = "") -> None:
    if condition:
        passes.append(label)
        print(f"[PASS] {label}")
    else:
        message = f"{label}: {detail}" if detail else label
        failures.append(message)
        print(f"[FAIL] {message}")


def verify_git_identity() -> None:
    result = subprocess.run(
        [
            "git",
            "log",
            "HEAD",
            "--format=%H%x1f%an%x1f%ae%x1f%B%x1e",
        ],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    check(
        result.returncode == 0,
        "repository: Git history is readable",
        result.stderr.strip(),
    )
    if result.returncode != 0:
        return

    violations: list[str] = []
    record_count = 0
    for raw_record in result.stdout.split("\x1e"):
        record = raw_record.strip("\r\n")
        if not record:
            continue
        fields = record.split("\x1f", 3)
        if len(fields) != 4:
            violations.append("unparseable Git log record")
            continue
        commit, author_name, author_email, message = fields
        record_count += 1
        searchable = "\n".join((author_name, author_email, message)).casefold()
        matched = sorted(
            identity for identity in FORBIDDEN_GIT_IDENTITIES if identity in searchable
        )
        if matched:
            violations.append(f"{commit[:12]} contains {', '.join(matched)}")
        if (
            author_name.casefold() in OWNER_AUTHOR_NAMES
            and author_email.casefold() != CANONICAL_OWNER_EMAIL.casefold()
        ):
            violations.append(
                f"{commit[:12]} maps owner name {author_name!r} to {author_email!r}"
            )

    check(record_count > 0, "repository: Git identity guard inspected commits", str(record_count))
    check(
        not violations,
        "repository: forbidden Git identities are absent",
        "; ".join(violations),
    )

    mailmap = ROOT / ".mailmap"
    expected_mapping = (
        "Vasily Stodolsky "
        f"<{CANONICAL_OWNER_EMAIL}> <vstodolsky@nes.ru>"
    )
    check(mailmap.is_file(), "repository: .mailmap exists", str(mailmap))
    if mailmap.is_file():
        entries = {
            line.strip()
            for line in mailmap.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        }
        check(
            expected_mapping in entries,
            "repository: legacy owner email maps to Vasya317 identity",
            repr(sorted(entries)),
        )


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def canonical_markdown_sha256(path: Path) -> str:
    data = path.read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest().upper()


def outline_count(items: list[object]) -> int:
    return sum(outline_count(item) if isinstance(item, list) else 1 for item in items)


def source_targets(text: str) -> tuple[set[str], set[str]]:
    definitions = set(re.findall(r"\{#([a-z0-9-]+)\}", text))
    definitions.update(re.findall(r'id="([a-z0-9-]+)"', text))
    references = set(re.findall(r"\]\(#([a-z0-9-]+)\)", text))
    return definitions, references


def link_stats(reader: PdfReader) -> tuple[int, int]:
    total = 0
    malformed = 0
    for page in reader.pages:
        for reference in page.get("/Annots") or []:
            annotation = reference.get_object()
            if annotation.get("/Subtype") == "/Link":
                total += 1
                if annotation.get("/Dest") is None and annotation.get("/A") is None:
                    malformed += 1
    return total, malformed


verify_git_identity()


for release in RELEASES:
    key = release["key"]
    markdown = release["markdown"]
    pdf = release["pdf"]

    check(markdown.is_file(), f"{key}: Markdown exists", str(markdown))
    check(pdf.is_file(), f"{key}: PDF exists", str(pdf))
    if not markdown.is_file() or not pdf.is_file():
        continue

    text = markdown.read_text(encoding="utf-8")
    first_line = text.splitlines()[0] if text else ""
    check(first_line == f"# {release['title']}", f"{key}: exact visible title", first_line)
    check(release["version_marker"] in text, f"{key}: exact version marker")
    check("Vasily Stodolsky" in text, f"{key}: author present")
    check("ai-disclosure" in text, f"{key}: AI disclosure anchor present")
    check("\u2013" not in text and "\u2014" not in text, f"{key}: forbidden dash characters absent")

    section_numbers = [
        int(value)
        for value in re.findall(r"^### §(\d+)\.", text, flags=re.MULTILINE)
    ]
    check(
        section_numbers == list(range(1, 61)),
        f"{key}: sections 1 through 60 are complete and ordered",
        repr(section_numbers),
    )

    term_ids = set(re.findall(r"\{#(t[0-3]-[a-z0-9-]+)\}", text))
    short_term_ids = {value for value in term_ids if value.endswith("-kratko")}
    full_term_ids = term_ids - short_term_ids
    level_counts = [
        sum(value.startswith(f"t{level}-") for value in full_term_ids)
        for level in range(4)
    ]
    check(len(full_term_ids) == 218, f"{key}: 218 full term cards", str(len(full_term_ids)))
    check(len(short_term_ids) == 12, f"{key}: 12 short term cards", str(len(short_term_ids)))
    check(
        level_counts == [27, 99, 31, 61],
        f"{key}: term-card level counts are 27/99/31/61",
        repr(level_counts),
    )

    definitions, references = source_targets(text)
    broken = sorted(references - definitions)
    check(not broken, f"{key}: internal Markdown targets resolve", repr(broken[:20]))
    source_ids = {value for value in definitions if re.fullmatch(r"src-\d+[a-z]*", value)}
    check(len(source_ids) == 137, f"{key}: 137 bibliography source anchors", str(len(source_ids)))

    markdown_hash = canonical_markdown_sha256(markdown)
    check(markdown_hash == release["markdown_sha256"], f"{key}: canonical LF Markdown SHA-256", markdown_hash)
    check(pdf.stat().st_size == release["bytes"], f"{key}: release byte count", str(pdf.stat().st_size))
    check(sha256(pdf) == release["sha256"], f"{key}: release SHA-256", sha256(pdf))

    reader = PdfReader(pdf)
    check(not reader.is_encrypted, f"{key}: PDF is not encrypted")
    check(len(reader.pages) == release["pages"], f"{key}: page count", str(len(reader.pages)))
    metadata = reader.metadata or {}
    check(str(metadata.get("/Title")) == release["title"], f"{key}: PDF title metadata", str(metadata.get("/Title")))
    check(str(metadata.get("/Author")) == "Vasily Stodolsky", f"{key}: PDF author metadata")
    root = reader.trailer["/Root"]
    check(str(root.get("/Lang")) == release["language"], f"{key}: PDF language", str(root.get("/Lang")))
    check(bool(root.get("/MarkInfo")), f"{key}: tagged PDF marker")
    preferences = root.get("/ViewerPreferences")
    if hasattr(preferences, "get_object"):
        preferences = preferences.get_object()
    display_title = bool(preferences and preferences.get("/DisplayDocTitle"))
    check(display_title, f"{key}: DisplayDocTitle enabled")

    dimensions = {
        (round(float(page.mediabox.width), 2), round(float(page.mediabox.height), 2))
        for page in reader.pages
    }
    check(dimensions == {(595.92, 842.88)}, f"{key}: one nominal A4 page size", repr(dimensions))
    check(outline_count(reader.outline) == 460, f"{key}: 460 outline items", str(outline_count(reader.outline)))
    total_links, malformed_links = link_stats(reader)
    check(total_links == release["links"], f"{key}: link annotation count", str(total_links))
    check(malformed_links == 0, f"{key}: malformed link annotations absent", str(malformed_links))

readme = (ROOT / "README.md").read_text(encoding="utf-8")
en_position = readme.find("extended_notes_on_ai_en_v1.0")
ru_position = readme.find("extended_notes_on_ai_ru_v6")
check(en_position >= 0 and ru_position >= 0 and en_position < ru_position, "README: English v1.0 precedes Russian v6")
check("CHANGES.md" in readme, "README: CHANGES link present")
check("AI-METHODOLOGY.md" in readme, "README: AI methodology link present")
check("Author and Responsible Editor" in readme, "README: responsible authorship stated")
check("## Who this is for" in readme, "README: intended audience stated")
check("## Inside the notes" in readme, "README: visual preview section present")
check("releases/download/v1.0/extended_notes_on_ai_en_v1.0.pdf" in readme, "README: versioned English PDF link")
check("releases/download/v1.0/extended_notes_on_ai_ru_v6.pdf" in readme, "README: versioned Russian PDF link")
check("SHA256SUMS.txt" in readme and (ROOT / "SHA256SUMS.txt").is_file(), "README: release checksums linked")
for preview_name in (
    "preview-transformer.png",
    "preview-numerical-walkthrough.png",
    "preview-vector-rag.png",
):
    check(
        f"assets/{preview_name}" in readme and (ROOT / "assets" / preview_name).is_file(),
        f"README: preview asset present: {preview_name}",
    )
check((ROOT / "LICENSE.md").is_file(), "repository: content license present")
check((ROOT / "LICENSE-CODE.md").is_file(), "repository: code license present")
check("CC BY 4.0" in (ROOT / "LICENSE.md").read_text(encoding="utf-8"), "repository: CC BY 4.0 scope stated")
check("MIT License" in (ROOT / "LICENSE-CODE.md").read_text(encoding="utf-8"), "repository: MIT terms stated")
check("license: CC-BY-4.0" in (ROOT / "CITATION.cff").read_text(encoding="utf-8"), "citation: content license declared")
check("## Share, correct, or adapt" in readme, "README: reuse and correction routes stated")
issue_forms = [
    "factual-correction.yml",
    "broken-link.yml",
    "translation-issue.yml",
    "pdf-defect.yml",
    "config.yml",
]
check(
    all((ROOT / ".github" / "ISSUE_TEMPLATE" / name).is_file() for name in issue_forms),
    "repository: structured issue forms present",
)
checksum_expected = [
    f"{RELEASES[0]['markdown_sha256'].lower()}  extended_notes_on_ai_en_v1.0.md",
    f"{RELEASES[1]['markdown_sha256'].lower()}  extended_notes_on_ai_ru_v6.md",
    f"{RELEASES[0]['sha256'].lower()}  output/pdf/extended_notes_on_ai_en_v1.0.pdf",
    f"{RELEASES[1]['sha256'].lower()}  output/pdf/extended_notes_on_ai_ru_v6.pdf",
]
checksum_path = ROOT / "SHA256SUMS.txt"
check(
    checksum_path.is_file()
    and checksum_path.read_text(encoding="utf-8").splitlines() == checksum_expected,
    "repository: checksum manifest matches official artifacts",
)

assessment_start = "<!-- MODEL-ASSESSMENT:START -->"
assessment_end = "<!-- MODEL-ASSESSMENT:END -->"
check(readme.count(assessment_start) == 1, "README: one assessment start marker")
check(readme.count(assessment_end) == 1, "README: one assessment end marker")
check(
    readme.find("## Read or download") < readme.find(assessment_start),
    "README: read and download links precede assessment",
)
assessment_lines = readme[
    readme.index(assessment_start) : readme.index(assessment_end)
].splitlines()
assessment_text = "\n".join(assessment_lines)
table_start = next(
    (index for index, line in enumerate(assessment_lines) if line.startswith("| Criterion |")),
    -1,
)
table_end = next(
    (
        index
        for index, line in enumerate(assessment_lines)
        if line.startswith("| Effective consensus share |")
    ),
    -1,
)
check(table_start >= 0 and table_end >= table_start, "README: assessment score table exists")
if table_start >= 0 and table_end >= table_start:
    score_table = assessment_lines[table_start : table_end + 1]
    check(len(score_table) == 15, "README: assessment score table has 15 rows", str(len(score_table)))
    check(
        all(line.count("|") == 7 for line in score_table),
        "README: assessment table has six stable columns",
    )
    header = score_table[0]
    labels = ["Gemini 3.6 Flash", "Claude Fable 5", "Qwen3.8 Max Preview", "GPT-5.6 Sol"]
    positions = [header.find(label) for label in labels]
    check(
        all(position >= 0 for position in positions) and positions == sorted(positions),
        "README: model columns follow frozen calibration order",
        repr(positions),
    )
check("\ufffd" not in readme, "README: replacement characters absent")
check("Weighted consensus: 8.93/10" in readme, "README: final consensus displayed")
check("## Reproducible multi-model review" in readme, "README: reproducible review heading")
check("Open the complete score table and deduction summaries" in readme, "README: assessment table is collapsible")
check("DeepSeek V4-Pro is N/A, not a low score" in readme, "README: DeepSeek N/A disclosed")
check("Vasily Stodolsky designed the project" in readme, "README: evaluation authorship disclosed")

artifact_record = json.loads((EVAL_ROOT / "ARTIFACT.json").read_text(encoding="utf-8"))
check(
    artifact_record["sha256"] == sha256(ROOT / "extended_notes_on_ai_en_v1.0.md").lower(),
    "Evaluation: immutable artifact hash matches",
)
aggregate = json.loads((EVAL_ROOT / "AGGREGATE.json").read_text(encoding="utf-8"))
check(aggregate["overall_weighted_consensus"] == 8.93, "Evaluation: aggregate is 8.93")

score_link_pattern = re.compile(
    r'\[(?P<score>\d+(?:\.\d+)?)\]\('
    r'(?P<target>evaluations/en-v1\.0/runs/[^/]+/document/normalized\.json) '
    r'"(?P<title>[^"]+)"\)'
)
score_links = list(score_link_pattern.finditer(assessment_text))
expected_score_links = 0
for run_key in aggregate["model_order"]:
    result = json.loads(
        (EVAL_ROOT / "runs" / run_key / "document" / "normalized.json").read_text(
            encoding="utf-8"
        )
    )
    expected_score_links += sum(
        float(item["score"]) < 10 for item in result["criteria"]
    )
check(
    len(score_links) == expected_score_links,
    "README: every sub-10 score is a discoverable hover link",
    f"{len(score_links)} / {expected_score_links}",
)
check(
    all(float(match.group("score")) < 10 for match in score_links),
    "README: score links are limited to deductions below 10",
)
check(
    all(match.group("title").strip() for match in score_links),
    "README: every score link carries a non-empty hover title",
)
check("<abbr" not in assessment_text, "README: GitHub-stripped abbr tooltips absent")
check(
    "Scores below 10 are links" in assessment_text,
    "README: score interaction guidance present",
)
check(
    re.search(
        r'\[10(?:\.0+)?\]\([^)]*normalized\.json',
        assessment_text,
    )
    is None,
    "README: perfect scores remain plain text",
)
meta_validation = json.loads(
    (EVAL_ROOT / "META_AUDIT_VALIDATION.json").read_text(encoding="utf-8")
)
check(meta_validation["errors"] == [], "Evaluation: meta-audit has no validation errors")
check(
    meta_validation["moderate_check_counts"]["actual_total"] == 14,
    "Evaluation: all 14 moderate deductions were checked",
)
check(
    meta_validation["finding_severity_counts"] == {"minor": 21, "moderate": 14},
    "Evaluation: structured meta-audit count is 14 moderate and 21 minor",
)
check(
    {item["code"] for item in meta_validation["warnings"]}
    == {"summary_moderate_count_mismatch", "summary_minor_count_mismatch"},
    "Evaluation: both Opus prose count warnings are disclosed",
)

readme_links = [
    match.group("target")
    for match in re.finditer(
        r'\[[^\]]+\]\((?P<target>\S+)(?:\s+"[^"]*")?\)',
        readme,
    )
]
local_readme_links = [
    target
    for target in readme_links
    if not target.startswith(("http://", "https://", "#"))
]
missing_readme_targets = []
for target in local_readme_links:
    path_text = target.split("?", 1)[0].split("#", 1)[0]
    if path_text and not (ROOT / path_text).exists():
        missing_readme_targets.append(target)
check(
    not missing_readme_targets,
    "README: all local file links resolve",
    repr(missing_readme_targets),
)

toc_pattern = re.compile(
    r"^- \[\u00a7(\d+)\. ([^\]]+)\]"
    r"\((extended_notes_on_ai_en_v1\.0\.md)\?plain=1#L(\d+)\)"
    r" \u00b7 \[RU\]"
    r"\((extended_notes_on_ai_ru_v6\.md)\?plain=1#L(\d+)\)$"
)
toc_rows = [
    match
    for line in readme.splitlines()
    if (match := toc_pattern.match(line)) is not None
]
check(len(toc_rows) == 60, "README: 60 bilingual contents rows", str(len(toc_rows)))
bad_toc_targets = []
for match in toc_rows:
    section, title, en_file, en_line, ru_file, ru_line = match.groups()
    en_lines = (ROOT / en_file).read_text(encoding="utf-8").splitlines()
    ru_lines = (ROOT / ru_file).read_text(encoding="utf-8").splitlines()
    en_index = int(en_line) - 1
    ru_index = int(ru_line) - 1
    en_prefix = f"### \u00a7{section}. {title}"
    ru_prefix = f"### \u00a7{section}. "
    if en_index >= len(en_lines) or not en_lines[en_index].startswith(en_prefix):
        bad_toc_targets.append(f"EN \u00a7{section} L{en_line}")
    if ru_index >= len(ru_lines) or not ru_lines[ru_index].startswith(ru_prefix):
        bad_toc_targets.append(f"RU \u00a7{section} L{ru_line}")
check(
    not bad_toc_targets,
    "README: all bilingual contents line targets are exact",
    repr(bad_toc_targets),
)

for path in PUBLIC_ENGLISH_FILES:
    check(path.is_file(), f"Public support file exists: {path.relative_to(ROOT)}")
    if path.is_file():
        text = path.read_text(encoding="utf-8")
        cyrillic = re.findall(r"[\u0400-\u04ff]", text)
        check(not cyrillic, f"Public support file is English-only: {path.relative_to(ROOT)}", f"{len(cyrillic)} Cyrillic characters")

evaluation_text = "\n".join(
    path.read_text(encoding="utf-8", errors="replace")
    for path in EVAL_ROOT.rglob("*")
    if path.is_file() and path.suffix.lower() in {".md", ".json"}
)
sensitive_patterns = {
    "consumer email": r"[A-Z0-9._%+-]+@(?:gmail|outlook|yahoo|protonmail)\.com",
    "local user profile": r"C:\\Users\\Admin",
    "known account identifier": r"vc5993233",
}
for label, pattern in sensitive_patterns.items():
    check(
        re.search(pattern, evaluation_text, flags=re.IGNORECASE) is None,
        f"Evaluation: no {label} in public text logs",
    )

obsolete = [
    ROOT / "output" / "pdf" / "how_modern_ai_works_en_v1.0.pdf",
    ROOT / "output" / "pdf" / "kak_rabotaet_ai_ru_v6.pdf",
]
check(not any(path.exists() for path in obsolete), "Obsolete pre-title PDFs are absent from release output")

print()
print(f"RESULT: {len(passes)} PASS, {len(failures)} FAIL")
if failures:
    for failure in failures:
        print(f" - {failure}")
    sys.exit(1)
