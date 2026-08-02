# Independent meta-audit of the model assessment

Audit ID: `extended-notes-ai-en-v1-meta-audit-v1`

You are the final independent meta-auditor for a disclosed multi-model
assessment of one immutable English technical document.

## Scope

Review only the frozen files listed by the execution manifest. Do not use web
search, external sources, calibration ground truth, account data, or any other
model conversations. Do not edit files. The document itself must remain
unchanged.

Your task is not to produce a fifth score column and not to replace the four
included evaluators. Instead:

1. Recompute the weighted aggregation from the frozen weights and the four
   included score vectors. Confirm or reject every criterion consensus and the
   overall value to two decimals.
2. Check the eligibility treatment of all five calibrated candidates:
   Gemini, Qwen, DeepSeek, Claude Fable, and GPT-5.6 Sol.
3. Verify every moderate deduction reported by Qwen, Fable, or GPT against the
   immutable document. Also verify enough minor deductions to detect systematic
   overstatement, invented locations, or missed contradictions.
4. Pay special attention to:
   - GPT's claims about PagedAttention/offloading/quantization, the `2N`
     inference estimate, semantic cross-link destinations, overlapping
     sections, Adam versus AdamW sourcing, and the §51 guard example;
   - Fable's claims about intra-section duplication, zero probability versus
     impossibility, Appendix E ordering, residual anchor names, and BERT-family
     coverage;
   - Qwen's localized deductions and its 8 for non-specialist clarity;
   - Gemini's all-10 response, short length, and absence of deductions.
5. Check that the Fable service-envelope mismatch and GPT deterministic
   contract adapter are disclosed without changing any model score.
6. Distinguish a real document defect from an editorial preference. Do not
   accept a deduction merely because another evaluator stated it.
7. Do not silently rescore the artifact. If a model finding is unsupported,
   identify it and explain whether this affects only a tooltip/disclosure or
   the eligibility of the entire run.

## Decision rules

- Retain a completed run when the immutable artifact was fully assessed, model
  and surface are evidenced, ten scores are recoverable without subjective
  reinterpretation, and any format adaptation is deterministic and public.
- Exclude a run when it is partial, technically failed, used external material,
  has an unresolvable identity mismatch, or requires editorial invention to
  recover its scores.
- A terse or unusually generous judgment is not by itself grounds for
  exclusion; disclose it as an outlier when warranted.
- DeepSeek's context-limit failure must remain `N/A`, not a quality score.
- Treat all first-run interruption and local-runtime failures as `N/A`; only
  the completed replacement responses may be eligible.

## Required output

Return exactly one JSON object with no Markdown fence or surrounding prose:

```json
{
  "schema_version": "1.0",
  "audit_id": "extended-notes-ai-en-v1-meta-audit-v1",
  "artifact_sha256": "a9fdbc80fadac3c826966d35595cd41a9b4216864c0de2606823ea1f6f284759",
  "coverage": {
    "artifact_read": "complete",
    "files_reviewed": ["file names"],
    "limitations": ["limitations, or an empty array"]
  },
  "arithmetic": {
    "status": "pass",
    "overall_recomputed": 8.93,
    "criterion_consensus_recomputed": {
      "technical_accuracy": 8.99
    },
    "differences": []
  },
  "run_eligibility": [
    {
      "run_key": "model run key",
      "decision": "retain",
      "reason": "evidence-based reason",
      "required_disclosure": "disclosure or null"
    }
  ],
  "finding_checks": [
    {
      "source_model": "model run key",
      "criterion": "criterion ID",
      "reported_severity": "major, moderate, or minor",
      "location": "precise location",
      "verdict": "supported",
      "evidence": "what the immutable document actually says",
      "publication_effect": "retain tooltip, qualify tooltip, remove tooltip, or eligibility review"
    }
  ],
  "cross_model_synthesis": {
    "supported_convergences": ["findings supported across reports"],
    "material_disagreements": ["meaningful disagreements"],
    "outliers": ["outlier behavior and why"]
  },
  "publication_gate": {
    "status": "pass_with_disclosures",
    "blocking_issues": [],
    "required_disclosures": ["disclosures that must appear near the table"]
  },
  "summary": "Concise final meta-audit conclusion."
}
```

Use exactly these enum values:

- arithmetic.status: `pass` or `fail`;
- run_eligibility.decision: `retain` or `exclude`;
- finding_checks.verdict: `supported`, `partly_supported`,
  `unsupported`, or `not_verifiable`;
- publication_effect: `retain tooltip`, `qualify tooltip`,
  `remove tooltip`, or `eligibility review`;
- publication_gate.status: `pass`, `pass_with_disclosures`, or `fail`.

The five calibrated candidates must each appear exactly once in
`run_eligibility`. The arithmetic map must contain all ten criterion IDs.
Every moderate deduction from Qwen, Fable, and GPT must appear in
`finding_checks`.
