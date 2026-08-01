# Release validation

This page records the checks applied to the public release candidates. It is a verification summary, not a claim that the books are error-free.

## Artifacts

| Edition | File | Pages | Bytes | SHA-256 |
|---|---|---:|---:|---|
| English v1.0, primary | `output/pdf/extended_notes_on_ai_en_v1.0.pdf` | 268 | 8,639,267 | `16CF74E0BAF117298115AC9F9891EB4965240D27C2932974C4FC8F1413398A0E` |
| Russian v6, second | `output/pdf/extended_notes_on_ai_ru_v6.pdf` | 284 | 8,929,414 | `08640F301EDFD6EB20C9C0C9D0A105CD30DA59D1B3244ABCBEF68691547F92CB` |

## Source validation

- Russian edition: 53 of 53 applicable automated acceptance checks passed; 2 intentionally inapplicable checks were skipped.
- English edition: all 14 translation batches passed structural comparison.
- Cross-edition validation found zero errors in anchors, link targets, code fences, HTML ids, term numbers, section references, and table-row parity.
- English reader-facing text contains no Cyrillic and neither edition contains U+2013 or U+2014 dash characters.
- The approved title-only rename changed exactly one source line per edition. A frozen before/after diff showed no other prose, anchor, link, number, or card change.

## PDF structure

| Check | English v1.0 | Russian v6 |
|---|---:|---:|
| Outline items | 460 | 460 |
| Link annotations | 4,520 | 4,533 |
| Malformed link annotations | 0 | 0 |
| HTML ids / internal targets | 572 / 572 | 572 / 572 |
| External links | 137 | 137 |
| Classified callout blocks | 263 | 263 |
| Generated PDF TOC entries | 84 | 84 |
| Empty pages | 0 | 0 |
| Replacement characters | 0 | 0 |

Both PDFs are unencrypted, tagged, language-labelled, and use one consistent nominal A4 page size. The viewer preference `/DisplayDocTitle` is explicitly enabled. Every non-title page has a versioned running header and footer; title pages have neither.

## Visual validation

All 552 pages were rendered with Poppler and checked for consistent dimensions, near-blank pages, and ink touching the physical edge. No edge collision or blank-page defect was found.

A detailed human-in-the-loop visual sample covered both title pages, both contents systems, all Part openers, term cards, code listings, dense tables, the changelog, bibliography, number mapping, and both final pages. No clipping, overlap, broken table, or footer collision was found.

## Independent model audit

Claude Opus 5 Max performed a final read-only PDF release audit.

- Verdict: `GO`
- P0: 0
- P1: 0
- P2: 0
- P3: 4 informational notes

The independent model directly viewed 56 representative Poppler-rendered pages. Its environment could not invoke Poppler itself, so binary metadata and all-page structural counts were corroborated from the frozen measurement record rather than independently recomputed by that model. The local release pipeline independently recomputed those values with `pypdf`, `pdfplumber`, Poppler, and `pdfinfo`.

The informational notes concerned historical v5 entries in the changelog, Chromium's nominal A4 dimensions, the explained difference in link-annotation rectangles between editions, and whether `/DisplayDocTitle` had been measured. The last item was subsequently confirmed directly: it is enabled.

## Reproduce the checks

Install the pinned Python dependencies and run:

```bash
python -m pip install -r requirements.txt
python scripts/verify_release.py
```

To rebuild both PDFs:

```bash
python -m playwright install chromium
python scripts/build_pdfs.py
```

The checked-in PDF hashes identify the official artifacts. A local rebuild may differ byte-for-byte because the PDF creation timestamp is generated at build time; layout and structural checks remain reproducible.
