# AI methodology and disclaimer

## Human authorship and responsibility

Vasily Stodolsky conceived the project, defined its technical specifications and quality bar, selected the scope, approved each stage, and serves as Author and Responsible Editor. He bears final responsibility for the published editions.

AI systems were used as tools, not as autonomous authors or sources of authority.

## Models and roles

### GPT-5.6 Sol Max

Used as the primary executor for:

- structural and terminological editing;
- implementation of the term-card system;
- Russian-to-English translation;
- automated validation and regression checks;
- release assembly and repository preparation.

### Claude Opus 5 Max

Used as the independent auditor and PDF specialist for:

- full and focused audits of Russian edition v6;
- full and closure audits of English edition v1.0;
- design and implementation of the shared PDF build pipeline;
- independent visual and structural review of the release PDFs.

Audit findings were not accepted automatically. They were checked against the source editions, primary references where applicable, and automated acceptance criteria before any change was retained.

## Quality controls

The workflow separated execution from review:

1. a primary model performed a bounded task against a written specification;
2. automated checks tested counts, anchors, links, numbering, terminology, and forbidden regressions;
3. an independent model audited the result without write access;
4. the human editor approved decisions and retained final responsibility;
5. PDFs were rendered and inspected both structurally and visually.

The two editions preserve explicit versioning. English v1.0 is the primary public edition; Russian v6 is the second edition and the semantic source from which the English edition was translated.

## Limits of AI assistance

Language models can introduce plausible but incorrect statements, omit context, normalize away important distinctions, or fail to notice layout problems. Multi-stage review reduces these risks but does not eliminate them. Readers should verify changing facts, model specifications, licenses, API availability, and safety requirements against the cited primary sources at the time of use.

## Disclaimer

This repository provides educational material. It is not legal, medical, financial, security, or other professional advice. Applying any described method in a real system requires independent validation of data, model quality, safety, cost, privacy, security, and compliance.
