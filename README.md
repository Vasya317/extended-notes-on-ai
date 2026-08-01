<div align="center">

# Extended Notes on AI

**A bilingual, source-backed technical guide from neural-network mechanics and Transformer internals to RAG, agents, inference infrastructure, safety, evaluation, and reference architectures.**

**English edition v1.0 (primary) · Russian edition v6 (second)**

[![English edition](https://img.shields.io/badge/English-v1.0-1b4f8a)](extended_notes_on_ai_en_v1.0.md)
[![Russian edition](https://img.shields.io/badge/Russian-v6-0f6f6a)](extended_notes_on_ai_ru_v6.md)
[![Chapters](https://img.shields.io/badge/technical_chapters-60-5b3f8a)](#complete-contents)
[![Term cards](https://img.shields.io/badge/term_cards-230-8a5a2b)](#what-is-inside)
[![Sources](https://img.shields.io/badge/bibliography-137_sources-2f6b3a)](#evidence-and-validation)

</div>

![Extended Notes on AI, English v1.0 and Russian v6](assets/extended-notes-on-ai-social.png)

## Read or download

| Edition | Read in the repository | Download the release PDF | Pages |
|---|---|---|---:|
| **English v1.0 · primary** | [Markdown](extended_notes_on_ai_en_v1.0.md) | [PDF](https://raw.githubusercontent.com/Vasya317/extended-notes-on-ai/main/output/pdf/extended_notes_on_ai_en_v1.0.pdf) | 268 |
| **Russian v6 · second** | [Markdown](extended_notes_on_ai_ru_v6.md) | [PDF](https://raw.githubusercontent.com/Vasya317/extended-notes-on-ai/main/output/pdf/extended_notes_on_ai_ru_v6.pdf) | 284 |

The English edition is presented first throughout the public release. Both editions share the same 60-section architecture, source registry, glossary system, and four-level term-card numbering.

## What is inside

- **60 technical chapters** organized into six parts.
- **230 term cards:** 218 full definitions and 12 short cross-reference cards.
- **137 bibliography entries** with source markers connected to a section-by-section claim registry.
- **A practical book map** for readers who want to jump directly to Transformers, vector RAG, MCP, agents, serving, safety, or project architecture.
- **Worked numerical examples**, including an end-to-end walkthrough grounded in the official Meta Llama 3.1 8B configuration.
- **Engineering callouts** that separate stable foundations, implementation choices, and dated market snapshots.
- **Two audited PDF editions** with clickable navigation, bookmarks, versioned headers and footers, and synchronized end matter.

## Start by task

| Goal | Recommended starting point |
|---|---|
| Follow one request from text to generated answer | [§1. Inference: From Request to Response](extended_notes_on_ai_en_v1.0.md?plain=1#L167), then §§8, 14, and 15 |
| Understand a Transformer block | [§9. How a Transformer Works](extended_notes_on_ai_en_v1.0.md?plain=1#L1696), then §§10–13 and 18 |
| Build or evaluate vector RAG | [§32. Vector RAG](extended_notes_on_ai_en_v1.0.md?plain=1#L3932), then §§34–44 |
| Design tools, MCP, and agent loops | [§45. Tools and MCP](extended_notes_on_ai_en_v1.0.md?plain=1#L5082), then §§46 and 49–53 |
| Reason about serving, safety, and observability | [§48. Reliability, Safety, and Control](extended_notes_on_ai_en_v1.0.md?plain=1#L5265), then §§54–56 |
| Compare project architectures | [§60. Reference Architectures for AI Systems](extended_notes_on_ai_en_v1.0.md?plain=1#L6289) |

## Complete contents

Each entry opens the exact source line for the English section and provides a direct link to the corresponding Russian section.

<details>
<summary><strong>Part I. The Neural Network as a Computing System</strong></summary>

- [§1. Inference: From Request to Response](extended_notes_on_ai_en_v1.0.md?plain=1#L167) · [RU](extended_notes_on_ai_ru_v6.md?plain=1#L167)
- [§2. What It Technically Means for a Model to "Think"](extended_notes_on_ai_en_v1.0.md?plain=1#L369) · [RU](extended_notes_on_ai_ru_v6.md?plain=1#L369)
- [§3. Artificial Neuron, Layer, and Network Depth](extended_notes_on_ai_en_v1.0.md?plain=1#L553) · [RU](extended_notes_on_ai_ru_v6.md?plain=1#L553)
- [§4. Tensors, Parameters, and Computation State](extended_notes_on_ai_en_v1.0.md?plain=1#L852) · [RU](extended_notes_on_ai_ru_v6.md?plain=1#L852)
- [§5. Training: Loss Function, Gradient, and Optimizer](extended_notes_on_ai_en_v1.0.md?plain=1#L1138) · [RU](extended_notes_on_ai_ru_v6.md?plain=1#L1138)
- [§6. Training Modes and Sources of Training Signal](extended_notes_on_ai_en_v1.0.md?plain=1#L1298) · [RU](extended_notes_on_ai_ru_v6.md?plain=1#L1299)
- [§7. Neural Network Families and Their Uses](extended_notes_on_ai_en_v1.0.md?plain=1#L1413) · [RU](extended_notes_on_ai_ru_v6.md?plain=1#L1414)
- [§8. Tokens, IDs, and Embeddings](extended_notes_on_ai_en_v1.0.md?plain=1#L1560) · [RU](extended_notes_on_ai_ru_v6.md?plain=1#L1561)

</details>

<details>
<summary><strong>Part II. Transformer, Internal Representations, and Inference</strong></summary>

- [§9. How a Transformer Works: Anatomy of a Block](extended_notes_on_ai_en_v1.0.md?plain=1#L1696) · [RU](extended_notes_on_ai_ru_v6.md?plain=1#L1697)
- [§10. Self-Attention: Q, K, V, and Weighting](extended_notes_on_ai_en_v1.0.md?plain=1#L1789) · [RU](extended_notes_on_ai_ru_v6.md?plain=1#L1790)
- [§11. Multi-Head Attention: Dimensions, Cost, and Limitations](extended_notes_on_ai_en_v1.0.md?plain=1#L1893) · [RU](extended_notes_on_ai_ru_v6.md?plain=1#L1894)
- [§12. Positional Information, Causal Mask, and Context](extended_notes_on_ai_en_v1.0.md?plain=1#L1987) · [RU](extended_notes_on_ai_ru_v6.md?plain=1#L1988)
- [§13. MLP and SwiGLU in a Transformer Block](extended_notes_on_ai_en_v1.0.md?plain=1#L2041) · [RU](extended_notes_on_ai_ru_v6.md?plain=1#L2042)
- [§14. End-to-End Request Walkthrough in Numbers](extended_notes_on_ai_en_v1.0.md?plain=1#L2105) · [RU](extended_notes_on_ai_ru_v6.md?plain=1#L2106)
- [§15. From Hidden State to the Next Token](extended_notes_on_ai_en_v1.0.md?plain=1#L2214) · [RU](extended_notes_on_ai_ru_v6.md?plain=1#L2215)
- [§16. Where Knowledge Comes From and Why the Model Makes Mistakes](extended_notes_on_ai_en_v1.0.md?plain=1#L2330) · [RU](extended_notes_on_ai_ru_v6.md?plain=1#L2331)
- [§17. Parameters, Memory, and Computational Cost](extended_notes_on_ai_en_v1.0.md?plain=1#L2392) · [RU](extended_notes_on_ai_ru_v6.md?plain=1#L2393)
- [§18. Self-Attention in Numbers: Shapes and Operations](extended_notes_on_ai_en_v1.0.md?plain=1#L2616) · [RU](extended_notes_on_ai_ru_v6.md?plain=1#L2617)
- [§19. GQA, MQA, RoPE, and Context Optimizations](extended_notes_on_ai_en_v1.0.md?plain=1#L2728) · [RU](extended_notes_on_ai_ru_v6.md?plain=1#L2729)
- [§20. Features and Circuits in Internal Representations](extended_notes_on_ai_en_v1.0.md?plain=1#L2805) · [RU](extended_notes_on_ai_ru_v6.md?plain=1#L2806)
- [§21. Prefill, Decode, and KV Cache in Inference](extended_notes_on_ai_en_v1.0.md?plain=1#L2863) · [RU](extended_notes_on_ai_ru_v6.md?plain=1#L2864)
- [§22. Decoding: Temperature, Top-k, Top-p, and Penalties](extended_notes_on_ai_en_v1.0.md?plain=1#L2994) · [RU](extended_notes_on_ai_ru_v6.md?plain=1#L2995)

</details>

<details>
<summary><strong>Part III. Pretraining, Post-Training, Reasoning, and Model Adaptation</strong></summary>

- [§23. Language Model Pretraining](extended_notes_on_ai_en_v1.0.md?plain=1#L3163) · [RU](extended_notes_on_ai_ru_v6.md?plain=1#L3164)
- [§24. Assistant Post-Training and Behavior Alignment](extended_notes_on_ai_en_v1.0.md?plain=1#L3247) · [RU](extended_notes_on_ai_ru_v6.md?plain=1#L3248)
- [§25. Model Reasoning and Test-Time Compute](extended_notes_on_ai_en_v1.0.md?plain=1#L3439) · [RU](extended_notes_on_ai_ru_v6.md?plain=1#L3440)
- [§26. Prompting, Retrieval, Fine-Tuning, and Model Compression](extended_notes_on_ai_en_v1.0.md?plain=1#L3509) · [RU](extended_notes_on_ai_ru_v6.md?plain=1#L3510)
- [§27. Training Corpus and Pretraining Data](extended_notes_on_ai_en_v1.0.md?plain=1#L3614) · [RU](extended_notes_on_ai_ru_v6.md?plain=1#L3615)
- [§28. Distributed Training of Large Models](extended_notes_on_ai_en_v1.0.md?plain=1#L3664) · [RU](extended_notes_on_ai_ru_v6.md?plain=1#L3665)
- [§29. SFT, Preferences, and RLVR: The Post-Training Stack](extended_notes_on_ai_en_v1.0.md?plain=1#L3742) · [RU](extended_notes_on_ai_ru_v6.md?plain=1#L3743)
- [§30. Search, Verification, and Routing in Reasoning Systems](extended_notes_on_ai_en_v1.0.md?plain=1#L3805) · [RU](extended_notes_on_ai_ru_v6.md?plain=1#L3806)
- [§31. Context as a Limited Computational Resource](extended_notes_on_ai_en_v1.0.md?plain=1#L3856) · [RU](extended_notes_on_ai_ru_v6.md?plain=1#L3857)

</details>

<details>
<summary><strong>Part IV. Search, Information Retrieval, and RAG</strong></summary>

- [§32. Vector RAG: The Pipeline from Document to Answer](extended_notes_on_ai_en_v1.0.md?plain=1#L3932) · [RU](extended_notes_on_ai_ru_v6.md?plain=1#L3933)
- [§33. BM25 and Learned Sparse Retrieval](extended_notes_on_ai_en_v1.0.md?plain=1#L4086) · [RU](extended_notes_on_ai_ru_v6.md?plain=1#L4087)
- [§34. Embeddings and Dense Vector Search](extended_notes_on_ai_en_v1.0.md?plain=1#L4162) · [RU](extended_notes_on_ai_ru_v6.md?plain=1#L4163)
- [§35. FAISS: Exact and Approximate Vector Search](extended_notes_on_ai_en_v1.0.md?plain=1#L4243) · [RU](extended_notes_on_ai_ru_v6.md?plain=1#L4244)
- [§36. HNSW, IVF, and PQ: Approximate Search Indexes](extended_notes_on_ai_en_v1.0.md?plain=1#L4289) · [RU](extended_notes_on_ai_ru_v6.md?plain=1#L4290)
- [§37. Hybrid Search: BM25, Vectors, and RRF](extended_notes_on_ai_en_v1.0.md?plain=1#L4373) · [RU](extended_notes_on_ai_ru_v6.md?plain=1#L4374)
- [§38. Reranking: Cross-Encoder, ColBERT, and Cascade](extended_notes_on_ai_en_v1.0.md?plain=1#L4501) · [RU](extended_notes_on_ai_ru_v6.md?plain=1#L4502)
- [§39. Documents for RAG: Parsing, OCR, Chunks, and Metadata](extended_notes_on_ai_en_v1.0.md?plain=1#L4559) · [RU](extended_notes_on_ai_ru_v6.md?plain=1#L4560)
- [§40. Query Rewriting, HyDE, and Multi-Step Retrieval](extended_notes_on_ai_en_v1.0.md?plain=1#L4625) · [RU](extended_notes_on_ai_ru_v6.md?plain=1#L4626)
- [§41. GraphRAG and Retrieval over Structured Data](extended_notes_on_ai_en_v1.0.md?plain=1#L4717) · [RU](extended_notes_on_ai_ru_v6.md?plain=1#L4718)
- [§42. Source-Grounded Answers and Verifiable Citations](extended_notes_on_ai_en_v1.0.md?plain=1#L4866) · [RU](extended_notes_on_ai_ru_v6.md?plain=1#L4867)
- [§43. RAG Evaluation: Retrieval, Generation, and a Test Set](extended_notes_on_ai_en_v1.0.md?plain=1#L4916) · [RU](extended_notes_on_ai_ru_v6.md?plain=1#L4917)
- [§44. Vector Infrastructure: Storage, Migration, and Cost](extended_notes_on_ai_en_v1.0.md?plain=1#L4992) · [RU](extended_notes_on_ai_ru_v6.md?plain=1#L4993)

</details>

<details>
<summary><strong>Part V. Tools, MCP, Agents, Model Serving, Safety, Observability, and Multimodality</strong></summary>

- [§45. Tools and MCP: Actions Outside the Model](extended_notes_on_ai_en_v1.0.md?plain=1#L5082) · [RU](extended_notes_on_ai_ru_v6.md?plain=1#L5083)
- [§46. Agent Systems: Loop, Planning, and Verification](extended_notes_on_ai_en_v1.0.md?plain=1#L5165) · [RU](extended_notes_on_ai_ru_v6.md?plain=1#L5166)
- [§47. Multimodal Models: Text, Images, and Audio](extended_notes_on_ai_en_v1.0.md?plain=1#L5221) · [RU](extended_notes_on_ai_ru_v6.md?plain=1#L5222)
- [§48. Reliability, Safety, and Control in AI Systems](extended_notes_on_ai_en_v1.0.md?plain=1#L5265) · [RU](extended_notes_on_ai_ru_v6.md?plain=1#L5266)
- [§49. Function Calling: Schema, Validation, and Side Effects](extended_notes_on_ai_en_v1.0.md?plain=1#L5338) · [RU](extended_notes_on_ai_ru_v6.md?plain=1#L5339)
- [§50. MCP and Connectors: Roles, Transport, and Operations](extended_notes_on_ai_en_v1.0.md?plain=1#L5418) · [RU](extended_notes_on_ai_ru_v6.md?plain=1#L5419)
- [§51. Workflow, Finite-State Machine, and Agent](extended_notes_on_ai_en_v1.0.md?plain=1#L5485) · [RU](extended_notes_on_ai_ru_v6.md?plain=1#L5486)
- [§52. Agent Memory: Writing, Retrieval, and Forgetting](extended_notes_on_ai_en_v1.0.md?plain=1#L5626) · [RU](extended_notes_on_ai_ru_v6.md?plain=1#L5627)
- [§53. Agent Security and Prompt Injection](extended_notes_on_ai_en_v1.0.md?plain=1#L5675) · [RU](extended_notes_on_ai_ru_v6.md?plain=1#L5676)
- [§54. LLM Serving: Memory, Batching, and Latency](extended_notes_on_ai_en_v1.0.md?plain=1#L5742) · [RU](extended_notes_on_ai_ru_v6.md?plain=1#L5743)
- [§55. Model Optimization: Quantization, Distillation, and Routing](extended_notes_on_ai_en_v1.0.md?plain=1#L5802) · [RU](extended_notes_on_ai_ru_v6.md?plain=1#L5803)
- [§56. Observability, Tracing, and Quality Evaluation](extended_notes_on_ai_en_v1.0.md?plain=1#L5860) · [RU](extended_notes_on_ai_ru_v6.md?plain=1#L5861)
- [§57. Document AI: Images, Documents, OCR, and Audio](extended_notes_on_ai_en_v1.0.md?plain=1#L5922) · [RU](extended_notes_on_ai_ru_v6.md?plain=1#L5923)

</details>

<details>
<summary><strong>Part VI. SOTA, Project Development, and Reference Architectures</strong></summary>

- [§58. Evaluating SOTA for an AI Project](extended_notes_on_ai_en_v1.0.md?plain=1#L6009) · [RU](extended_notes_on_ai_ru_v6.md?plain=1#L6010)
- [§59. Development Plan for an Existing AI Project](extended_notes_on_ai_en_v1.0.md?plain=1#L6161) · [RU](extended_notes_on_ai_ru_v6.md?plain=1#L6162)
- [§60. Reference Architectures for AI Systems](extended_notes_on_ai_en_v1.0.md?plain=1#L6289) · [RU](extended_notes_on_ai_ru_v6.md?plain=1#L6290)

</details>

## Latest changes

The August 1, 2026 release:

- introduced the public title **Extended Notes on AI**;
- published English edition v1.0 from the audited Russian v6 source;
- renamed all 60 chapters for discoverability and added a task-oriented book map;
- completed and synchronized the four-level system of 230 term cards;
- restored and verified the full bibliography and section-to-source registry;
- added clickable PDF navigation, versioned metadata, and a reproducible bilingual build;
- passed automated structural validation and independent Claude Opus 5 Max release audits.

See the full [release history and change log](CHANGES.md).

## Evidence and validation

The release is hash-pinned and checked in CI.

- Russian source: **53/53 applicable automated acceptance checks passed**; 2 checks were intentionally inapplicable.
- English translation: **14/14 batches passed** structural comparison.
- PDF structure: **460 bookmarks per edition**, 4,520 EN and 4,533 RU link annotations, and zero malformed links.
- Full-page render QA: all **552 pages** checked; zero blank-page or edge-collision defects.
- Independent PDF release audit: **GO**, with P0 = 0, P1 = 0, and P2 = 0.

Details, scope limits, hashes, and exact counts are documented in [Release validation](docs/VALIDATION.md).

## Rebuild and verify

Python 3.12 is recommended.

```bash
python -m pip install -r requirements.txt
python scripts/verify_release.py
```

To regenerate both PDFs:

```bash
python -m playwright install chromium
python scripts/build_pdfs.py
```

The checked-in PDF hashes identify the official artifacts. Rebuilds preserve layout and structure; byte-level hashes may differ because PDF creation timestamps are generated at build time.

## Authorship, AI assistance, and disclaimer

**Author and Responsible Editor:** Vasily Stodolsky.

Vasily Stodolsky defined the concept, specifications, quality requirements, and scope, approved each stage, and bears final editorial responsibility. GPT-5.6 Sol Max was the primary executor for structural and terminological editing, translation, automated checks, and release assembly. Claude Opus 5 Max independently audited both editions and built and reviewed the PDF pipeline.

AI output was treated as a draft or audit signal, never as an authority. Findings were retained only after verification against the source, automated criteria, and cited primary material where applicable.

Read the full [AI methodology and disclaimer](docs/AI-METHODOLOGY.md).

## Citation

Use the repository's [CITATION.cff](CITATION.cff), or cite the exact edition you consulted:

> Stodolsky, Vasily. *Extended Notes on AI*. English edition v1.0, 2026.

## Contributing

Factual corrections, reproducible layout defects, and broken-link reports are welcome. Please read [CONTRIBUTING.md](CONTRIBUTING.md) before opening an issue or pull request.

## Copyright

Copyright © 2026 Vasily Stodolsky. All rights reserved. Public access permits reading, evaluation, and citation; it does not grant a license to redistribute or modify substantial portions. See [LICENSE.md](LICENSE.md).
