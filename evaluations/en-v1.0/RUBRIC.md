# Anchored assessment rubric

## Shared score anchors

The same meaning applies across all ten criteria.

| Score | Anchor |
|---:|---|
| 10 | Exceptional for the declared scope. No material defect found after a complete review; only negligible preferences, if any. |
| 9 | Strong and dependable. One or a few minor localized weaknesses do not materially hinder use. |
| 8 | Very good. Several localized weaknesses or one moderate limitation are present, but the criterion remains dependable overall. |
| 7 | Solid but uneven. Important weaknesses require reader caution or targeted revision. |
| 6 | Mixed. Material gaps, inaccuracies, or usability problems recur, although substantial useful content remains. |
| 5 | Borderline. The criterion is unreliable in notable areas and needs significant revision. |
| 4 | Weak. Major problems affect broad ranges or central explanations. |
| 3 | Seriously deficient. A reader cannot rely on much of the relevant material without independent checking. |
| 2 | Severe failure across most of the criterion. |
| 1 | Unusable or fundamentally misleading for the criterion. |

Do not use a score of 10 merely because no problem was found in a sample. A 10
requires complete coverage and high confidence.

## Criteria and overall weights

### 1. Technical accuracy (`technical_accuracy`) · 20%

Correctness of explanations, relationships, formulas, numerical examples,
implementation claims, and distinctions between stable principles and dated
facts. Penalize contradictions and confident overstatement. Do not require web
verification when web access is disabled; record uncertainty instead.

### 2. Coverage (`coverage`) · 12%

Completeness relative to the document's declared path from neural-network
mechanics through Transformers, training, RAG, agents, serving, safety,
evaluation, and reference architectures. Judge conceptual continuity and
material omissions, not encyclopedic breadth.

### 3. Clarity for non-specialists (`clarity_for_nonspecialists`) · 12%

Whether an engaged reader without formal ML training can understand a term at
first meaningful use, follow prerequisites, and distinguish intuition from
mechanism. Examples should reduce rather than relocate ambiguity.

### 4. Technical depth (`technical_depth`) · 10%

Whether explanations go beyond labels and slogans to mechanisms, trade-offs,
failure modes, quantitative anchors, and engineering consequences appropriate
to the declared scope.

### 5. Structure and navigation (`structure_and_navigation`) · 8%

Logical section sequence, visible book map, headings, indexes, cross-links,
appendices, and the ability to follow a topic distributed across sections.

### 6. Terminology precision (`terminology_precision`) · 10%

Consistency and correctness of definitions, acronyms, term cards, distinctions,
and naming across the main text, glossary, indexes, and cross-references.

### 7. Source traceability (`source_traceability`) · 12%

Whether consequential claims can be traced through source markers,
bibliography entries, and the claim registry. Counts alone do not demonstrate
support. Penalize dangling references, ambiguous attribution, or sources that
do not appear to support the attached claim.

### 8. Practical usefulness (`practical_usefulness`) · 6%

Usefulness for study, implementation planning, system design, debugging,
evaluation, and informed technical discussion. Reward actionable constraints
and decision trade-offs, not prescriptive certainty.

### 9. Caveats and limitations (`caveats_and_limitations`) · 5%

Visibility and adequacy of uncertainty, scope limits, safety boundaries,
changing market facts, implementation dependence, and known failure modes.

### 10. English quality (`english_quality`) · 5%

Readable and idiomatic technical English, grammatical correctness, stable
capitalization and hyphenation, natural transitions, and absence of translation
artifacts that obscure meaning. Style preferences without usability impact are
minor at most.

The model does not provide a separate overall number. The project script
computes a criterion-weighted overall value from the ten validated scores.
