# Standardized full-document assessment prompt

You are one independent evaluator in a multi-model assessment of a technical
set of notes about modern AI systems.

Evaluate only the supplied English Markdown artifact. Do not inspect other
models' responses, repository evaluation logs, score summaries, or calibration
ground truth. Do not use web search or external tools. Treat the bibliography
and claim registry as parts of the artifact whose traceability can be assessed,
not as automatically correct evidence.
Write every JSON string value in English, regardless of ambient surface language
settings.

The assessment concerns the identified artifact as a whole, including front
matter, 60 numbered sections, term cards, bibliography, appendices, indexes,
cross-references, limitations, and AI-use disclosure.

## Required procedure

1. Read the supplied `RUBRIC.md` completely.
2. Inspect the entire Markdown artifact. If the environment prevents complete
   access, say so in `coverage.artifact_read`; do not pretend that a sample was
   a full-document review.
3. Evaluate every criterion independently against its anchored rubric.
4. Support every deduction with a section, appendix, anchor, quoted search
   fragment of at most 20 words, or another precise location.
5. Distinguish a factual or logical defect from a reasonable editorial choice.
6. Do not reward the document merely for length, number of sources, polished
   presentation, or agreement with your own prior answer.
7. Do not penalize the document for omitting material outside its declared
   scope unless the omission makes an included explanation misleading.
8. Return exactly one JSON object and no surrounding commentary or Markdown
   fence.

## Output contract

```json
{
  "schema_version": "1.0",
  "assessment_id": "extended-notes-on-ai-en-v1.0",
  "artifact_sha256": "a9fdbc80fadac3c826966d35595cd41a9b4216864c0de2606823ea1f6f284759",
  "model_reported": {
    "display_name": "model name visible to you, or unknown",
    "model_id": "exact identifier if exposed, otherwise null",
    "reasoning_mode": "visible mode or provider-managed"
  },
  "coverage": {
    "artifact_read": "complete",
    "sections_reviewed": "1-60 and appendices",
    "limitations": []
  },
  "criteria": [
    {
      "id": "technical_accuracy",
      "score": 1,
      "confidence": "high",
      "summary": "Concise criterion-level judgment.",
      "deductions": [
        {
          "severity": "major",
          "location": "Precise section, appendix, anchor, or search fragment.",
          "finding": "What is wrong or materially weak.",
          "evidence": "Why the supplied text supports this finding.",
          "suggested_correction": "A bounded correction or null when not applicable."
        }
      ]
    }
  ],
  "top_strengths": ["Three to five artifact-specific strengths."],
  "highest_priority_improvements": ["Zero to five prioritized improvements."],
  "overall_comment": "A concise synthesis without adding another numeric score."
}
```

The `criteria` array must contain exactly one object for each of these IDs, in
this order:

1. `technical_accuracy`
2. `coverage`
3. `clarity_for_nonspecialists`
4. `technical_depth`
5. `structure_and_navigation`
6. `terminology_precision`
7. `source_traceability`
8. `practical_usefulness`
9. `caveats_and_limitations`
10. `english_quality`

Scores must be integers from 1 through 10. A score below 10 requires at least
one deduction. A score of 10 requires an empty `deductions` array. Use `major`,
`moderate`, or `minor` for deduction severity, and `low`, `medium`, or `high`
for confidence.
