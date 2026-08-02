# Multi-model assessment methodology

## Purpose and claim boundary

This protocol compares how several AI models assess one immutable version of a
technical document. It is not human peer review, proof of correctness, a
benchmark of general intelligence, or a substitute for checking primary
sources.

## Immutable artifact

Every included document run evaluated the exact file and SHA-256 recorded in
ARTIFACT.json. A changed artifact requires a new assessment version. The
evaluated Markdown file was not modified by this assessment.

## Independence

- Every model received the same artifact, prompt, rubric, and output schema.
- Runs used isolated new sessions and could not see other responses, scores,
  weights, or calibration ground truth before their included document run.
- External search was disabled. No silent provider or model fallback was
  accepted.
- Failed, partial, interrupted, pilot, and local-runtime attempts are retained
  as N/A and have zero document weight.
- One clean replacement was allowed for a technically invalid attempt and was
  accepted regardless of score.

The first Qwen document response contained malformed JSON; one precommitted
retry produced the included result. The first Fable and GPT processes were
interrupted by a user-turn transition before producing a response. A later GPT
launch failed locally before any model event because the sandbox blocked the
CLI state database. None of these attempts contributes scores.

## Execution surfaces

Official headless CLIs were used for Claude Fable 5 and GPT-5.6 Sol. Official
signed-in web interfaces were used when they were the verified free
first-party route for Gemini, Qwen, and DeepSeek. Visible web labels are not
silently converted into undocumented API IDs.

Surface differences and provider-side attachment retrieval remain confounders.
The complete packet size, visible label, reasoning mode, timestamps, hashes,
and capture method are disclosed per run.

## Blind calibration and frozen weights

Each calibrated model first reviewed the same 24-case packet containing clean
controls and seeded defects. Ground truth remained hidden until all eligible
calibration responses were frozen.

The five eligible raw calibration scores were 0.961111 for Gemini, 0.964444
for Fable, 0.977778 for Qwen, 0.977778 for DeepSeek, and 0.994444 for
GPT. Their mean was 0.975111. Division by that mean produced the frozen
weights 0.985643, 0.989061, 1.002735, 1.002735, and 1.019826. No weight
reached the clipping boundary and no provider reached the 35% cap.

The raw calibration score was:

    C_m = 0.40 * recall_m
        + 0.25 * specificity_m
        + 0.20 * grounding_m
        + 0.15 * schema_m

Scores were divided by the panel mean, clipped to [0.75, 1.25], and frozen
before document scoring. No vendor may exceed 35% of primary weight. The
frozen file is calibration/WEIGHTS.json; the ground-truth hash was committed
before model runs.

## Document aggregation

Individual criterion scores are integers from 1 through 10. For an eligible
criterion score score_m,c:

    consensus_c = sum(weight_m * score_m,c) / sum(weight_m)

When a calibrated candidate has no valid full-document response, its effective
document weight is zero and the surviving frozen weights are renormalized.
DOCUMENT_EXCLUSIONS.json must account for every such candidate. The final
overall value applies the criterion weights in RUBRIC.md; no model supplies
that overall consensus.

Primary columns are ordered by frozen calibration weight from lower to higher.
This is a local measurement choice, not a universal ranking.

## Response normalization and adapters

Raw responses are immutable. Ordinary exact or extractable JSON is validated
without changing scores.

- Fable completed with the selected CLI setting --effort max but printed
  EFFORT: high in its service envelope. The raw mismatch is retained; the
  invocation receipt is authoritative for the actual setting.
- GPT returned all ten scores and localized findings in a complete alternative
  JSON layout. The public contract-adapter.json maps fields mechanically:
  scores are copied unchanged, justification becomes summary, correction
  becomes suggested_correction, and no finding is semantically rewritten.
  Arrays longer than the target contract are retained in raw form and listed
  in the adapter receipt.

These format issues are disclosed and do not trigger score-aware reruns.

## Validation and meta-audit

A run is eligible only when artifact identity, complete coverage, ten ordered
criteria, score ranges, localized deductions, model/surface evidence, and raw
hash retention are checkable. Automated validation checks structure, not
truth.

A separate Claude Opus 5 Max meta-audit received the immutable document,
reports, weights, exclusions, and adapters. It did not add a score column. In
a read-only headless run it used targeted navigation over about 2,300 document
lines, checked every one of the 14 moderate deductions and 21 additional minor
deductions, recomputed every aggregate value, and returned
`pass_with_disclosures` with no blocking issue. Its structured checks contain
21 supported, 11 partly supported, two not verifiable, and one unsupported
finding. The unsupported Qwen finding is omitted from hover text without
changing Qwen's immutable score or log.

The raw Opus response is retained unchanged. A deterministic validation
receipt records two non-blocking count errors in its prose summary: it says
seven rather than eight moderate findings were supported, and 18 rather than
21 minor findings were checked. Published counts come from the structured
`finding_checks` array. Gemini remains included under the frozen rules but is
disclosed as a non-discriminating all-10 outlier.

## Disclosure and retention

Vasily Stodolsky designed the project, selected the scope and acceptance rules,
reviewed the stages, and remains the responsible editor. AI models assisted
with document production, translation, validation, evaluation, and release
assembly in the roles disclosed in the repository.

The public package retains prompts, rubric, calibration packet and ground
truth, raw responses, normalized JSON, weights, aggregation, execution
metadata, failure evidence, adapter receipts, and the final meta-audit.
Account emails, OAuth material, API keys, and local profile paths are excluded.
