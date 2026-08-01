from __future__ import annotations

import hashlib
import re
import sys
from pathlib import Path

from pypdf import PdfReader


ROOT = Path(__file__).resolve().parents[1]

RELEASES = [
    {
        "key": "English v1.0",
        "markdown": ROOT / "extended_notes_on_ai_en_v1.0.md",
        "pdf": ROOT / "output" / "pdf" / "extended_notes_on_ai_en_v1.0.pdf",
        "title": "Extended Notes on AI",
        "version_marker": "**English edition:** v1.0",
        "language": "en",
        "pages": 268,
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
        "bytes": 8_929_414,
        "sha256": "08640F301EDFD6EB20C9C0C9D0A105CD30DA59D1B3244ABCBEF68691547F92CB",
        "links": 4_533,
    },
]

PUBLIC_ENGLISH_FILES = [
    ROOT / "README.md",
    ROOT / "CHANGES.md",
    ROOT / "LICENSE.md",
    ROOT / "CONTRIBUTING.md",
    ROOT / "docs" / "AI-METHODOLOGY.md",
    ROOT / "docs" / "VALIDATION.md",
    ROOT / "assets" / "README.md",
]

failures: list[str] = []
passes: list[str] = []


def check(condition: bool, label: str, detail: str = "") -> None:
    if condition:
        passes.append(label)
        print(f"[PASS] {label}")
    else:
        message = f"{label}: {detail}" if detail else label
        failures.append(message)
        print(f"[FAIL] {message}")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest().upper()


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

readme_links = re.findall(r"\[[^\]]+\]\(([^)]+)\)", readme)
local_readme_links = [
    target
    for target in readme_links
    if not target.startswith(("http://", "https://", "#"))
]
missing_readme_targets = []
for target in local_readme_links:
    path_text = target.split("?", 1)[0].split("#", 1)[0]
    if path_text and not (ROOT / path_text).is_file():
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
