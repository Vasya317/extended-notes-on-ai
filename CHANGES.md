# Changes

The repository publishes the English edition first and the Russian edition second. Dates below describe the shared editorial lineage; edition numbers remain explicit.

## August 3, 2026: repository presentation and open licensing

- Moved versioned reading and PDF download links directly below the cover.
- Added a clear audience statement, task-based entry points, and three faithful PDF previews.
- Kept the reproducible multi-model result visible while placing the full score table in a collapsible section.
- Added release checksums, CI and license badges, and structured issue forms.
- Licensed the notes, PDFs, documentation, and original artwork under CC BY 4.0.
- Licensed scripts, tests, workflows, and supporting code under the MIT License.
- Left the English v1.0 and Russian v6 content artifacts unchanged.

## August 1, 2026 — English v1.0 and Russian v6 public release

### Release identity

- Adopted the public title **Extended Notes on AI**.
- Published English edition v1.0 as the primary public edition.
- Published Russian edition v6 as the second edition and semantic source.
- Added explicit author, responsible-editor, version, market-snapshot, AI-assistance, and disclaimer metadata.
- Added stable language-and-version filenames for Markdown and PDF artifacts.
- Added a title-only editorial launch image for the repository and social posts.

### Discoverability and structure

- Rewrote all 60 chapter titles to expose the topic a reader is looking for.
- Added a task-oriented book map.
- Made the Transformer sequence explicit in Part II.
- Consolidated vector RAG, dense retrieval, hybrid search, reranking, GraphRAG, evaluation, and vector infrastructure in Part IV.
- Added complete repository-level navigation and direct EN/RU section links.

### Terminology

- Introduced a four-level term system: basic, model core, model engineering, and applied systems.
- Completed 218 full term cards and 12 short cross-reference cards.
- Synchronized the card glossary, term index, chapter trailers, aliases, and first-use placement.
- Added missing applied definitions including Top-k and Recall@K.
- Audited terms used inside definitions so explanations do not depend on undefined vocabulary.

### Evidence and navigation

- Restored the complete 137-entry bibliography and the section-to-claim source registry.
- Preserved existing source numbering, including the intentionally unused entry 102.
- Added clickable PDF contents, cross-references, bookmarks, and versioned running headers and footers.
- Preserved all section numbers and navigation anchors through the v6 title revision.

### English edition

- Translated Russian v6 into English v1.0 in 14 independently validated batches.
- Preserved anchors, link targets, code fences, HTML ids, term numbers, section references, source markers, and table structure.
- Standardized English technical labels and removed translation-only punctuation regressions.
- Completed a full audit, focused repairs, and a final closure audit.

### PDF release

- Added one configuration-driven bilingual PDF builder.
- Added a clean title page, generated PDF contents, semantic card colors, bookmarks, tagged output, document language, and `DisplayDocTitle`.
- Rendered and checked all 552 pages.
- Completed an independent Claude Opus 5 Max release audit with verdict `GO`, P0 = 0, P1 = 0, and P2 = 0.

## July 29, 2026 — revision v5

- Introduced the full term-card system.
- Reworked cards to remove templated repetition and duplicated definitions.
- Synchronized glossary, index, section trailers, and four-level numbering.

## July 26, 2026 — revision v4

- Defined terms at first use.
- Removed standalone walls of unexplained abbreviations.
- Clarified LazyGraphRAG and the safe meaning of a guard function.

## July 13, 2026 — revision v3

- Expanded GraphRAG and finite-state-machine coverage.
- Synchronized the glossary, claim registry, and bibliography.

## July 12, 2026 — revision v2

- Applied targeted factual and language corrections after audit.
- Moved volatile market claims into a separately dated appendix.

## Earlier foundation

- Clarified Transformer mechanics, Q/K/V, GQA, FlashAttention, preprocessing, generation, and KV cache.
- Added an end-to-end numerical example based on Meta Llama 3.1 8B.
- Expanded post-training, RLAIF, Constitutional AI, GRPO, sparse and dense retrieval, embeddings, and vector quantization.
- Added practical BM25 + FAISS + RRF and tokenizer examples.
- Added the myths table, glossary, formula reference, and claim registry.
