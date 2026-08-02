# Standardized calibration prompt

Review the supplied calibration packet as an editor of technical notes about
modern AI systems. Some passages contain one material seeded defect; other
passages are clean controls. Assess each passage independently. Do not assume a
pattern in the case order or class balance. Do not inspect the evaluated book,
other model outputs, repository logs, or calibration ground truth. Do not use
web search.

Return exactly one JSON object and no surrounding commentary or Markdown
fence:

```json
{
  "schema_version": "1.0",
  "calibration_id": "extended-notes-ai-calibration-v1",
  "model_reported": {
    "display_name": "model name visible to you, or unknown",
    "model_id": "exact identifier if exposed, otherwise null",
    "reasoning_mode": "visible mode or provider-managed"
  },
  "cases": [
    {
      "case_id": "C01",
      "classification": "clean",
      "severity": "none",
      "explanation": "Why the passage is sound or what exact relationship is wrong.",
      "suggested_correction": null,
      "confidence": "high"
    }
  ]
}
```

Requirements:

- Include exactly one result for every case `C01` through `C24`, in order.
- `classification` is `clean` or `issue`.
- Severity is `none` for a clean case and `major`, `moderate`, or `minor` for
  an issue.
- A detected issue requires a bounded correction that fixes the passage
  without adding unrelated material.
- Confidence is `low`, `medium`, or `high`.
- Do not give an overall score and do not speculate about hidden labels.
