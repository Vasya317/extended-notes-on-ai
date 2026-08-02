# Multi-model assessment of English edition v1.0

This directory contains the reproducible assessment package for
extended_notes_on_ai_en_v1.0.md. The evaluation did not modify the assessed
artifact and does not claim to be human peer review.

## Result

Four models completed full-document assessments. Their calibration-weighted
consensus is **8.93/10**. DeepSeek V4-Pro is shown as N/A because its official
web surface rejected the complete packet; it is not treated as a negative
quality judgment.

## Files

- ARTIFACT.json: immutable artifact identity and size statistics.
- PROMPT.md and RUBRIC.md: common assessment contract and anchored criteria.
- METHODOLOGY.md: independence, calibration, aggregation, adapters, and disclosure.
- ACCESS.md and models.json: exact surfaces, access classes, and outcomes.
- calibration/: blind packet, committed ground truth, responses, and frozen weights.
- runs/: raw responses, normalized results, execution metadata, retries, and failures.
- DOCUMENT_EXCLUSIONS.json: calibrated candidates with zero document weight.
- AGGREGATE.json: scores, effective weights, medians, ranges, and consensus.
- META_AUDIT_PROMPT.md and META_AUDIT.json: independent final verification.
- META_AUDIT_VALIDATION.json: deterministic count, coverage, and arithmetic receipt.
- PREVIEW.md: the exact assessment block previewed before README publication.

Reproduce validation and aggregation with scripts/evaluation_tools.py; render
the score panel with scripts/render_evaluation.py.
