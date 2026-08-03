<div align="center">

# Extended Notes on AI

**Free, source-backed technical notes on how modern AI systems work, from neural-network mechanics and Transformer internals to vector RAG, agents, inference infrastructure, safety, and evaluation.**

**English edition v1.0 (primary) · Russian edition v6 (second)**

[![Read English](https://img.shields.io/badge/Read-English_v1.0-1b4f8a)](extended_notes_on_ai_en_v1.0.md)
[![Download English PDF](https://img.shields.io/badge/Download-English_PDF-0b6e4f)](https://github.com/Vasya317/extended-notes-on-ai/releases/download/v1.0/extended_notes_on_ai_en_v1.0.pdf)

[![Read Russian](https://img.shields.io/badge/Read-Russian_v6-0f6f6a)](extended_notes_on_ai_ru_v6.md)
[![Download Russian PDF](https://img.shields.io/badge/Download-Russian_PDF-0b6e4f)](https://github.com/Vasya317/extended-notes-on-ai/releases/download/v1.0/extended_notes_on_ai_ru_v6.pdf)

[![Chapters](https://img.shields.io/badge/technical_chapters-60-5b3f8a)](#complete-contents)
[![Term cards](https://img.shields.io/badge/term_cards-230-8a5a2b)](#what-is-inside)
[![Sources](https://img.shields.io/badge/bibliography-137_sources-2f6b3a)](#evidence-and-validation)
[![Verify release](https://github.com/Vasya317/extended-notes-on-ai/actions/workflows/verify.yml/badge.svg?branch=main)](https://github.com/Vasya317/extended-notes-on-ai/actions/workflows/verify.yml)
[![Content license](https://img.shields.io/badge/content-CC_BY_4.0-2f6b3a)](LICENSE.md)
[![Code license](https://img.shields.io/badge/code-MIT-2f6b3a)](LICENSE-CODE.md)

</div>

![Extended Notes on AI](assets/extended-notes-on-ai-social.png)

## Read or download

| Edition | Read in the repository | Download the versioned PDF | Pages |
|---|---|---|---:|
| **English v1.0 · primary** | [Markdown](extended_notes_on_ai_en_v1.0.md) | [PDF](https://github.com/Vasya317/extended-notes-on-ai/releases/download/v1.0/extended_notes_on_ai_en_v1.0.pdf) | 268 |
| **Russian v6 · second** | [Markdown](extended_notes_on_ai_ru_v6.md) | [PDF](https://github.com/Vasya317/extended-notes-on-ai/releases/download/v1.0/extended_notes_on_ai_ru_v6.pdf) | 284 |

The English edition is presented first throughout the public release. Both editions share the same 60-section architecture, source registry, glossary system, and four-level term-card numbering. Release assets are versioned and covered by [SHA-256 checksums](SHA256SUMS.txt).

## Who this is for

- Software engineers and technical leads who need a structured route from model mechanics to production systems.
- Students and newcomers who are comfortable with basic algebra and code but do not yet have a complete map of modern AI.
- Practitioners who want a source-backed reference for Transformers, retrieval, agents, serving, safety, and evaluation.

The notes are designed for study and engineering reference. They do not replace the cited primary sources, implementation documentation, or human peer review.

## Start by task

| Goal | Recommended starting point |
|---|---|
| Follow one request from text to generated answer | [§1. Inference: From Request to Response](extended_notes_on_ai_en_v1.0.md?plain=1#L167), then §§8, 14, and 15 |
| Understand a Transformer block | [§9. How a Transformer Works](extended_notes_on_ai_en_v1.0.md?plain=1#L1696), then §§10-13 and 18 |
| Build or evaluate vector RAG | [§32. Vector RAG](extended_notes_on_ai_en_v1.0.md?plain=1#L3932), then §§34-44 |
| Design tools, MCP, and agent loops | [§45. Tools and MCP](extended_notes_on_ai_en_v1.0.md?plain=1#L5082), then §§46 and 49-53 |
| Reason about serving, safety, and observability | [§48. Reliability, Safety, and Control](extended_notes_on_ai_en_v1.0.md?plain=1#L5265), then §§54-56 |
| Compare project architectures | [§60. Reference Architectures for AI Systems](extended_notes_on_ai_en_v1.0.md?plain=1#L6289) |

## What is inside

- **60 technical chapters** organized into six parts.
- **230 term cards:** 218 full definitions and 12 short cross-reference cards.
- **137 bibliography entries** with source markers connected to a section-by-section claim registry.
- **A practical reading map** for readers who want to jump directly to Transformers, vector RAG, MCP, agents, serving, safety, or project architecture.
- **Worked numerical examples**, including an end-to-end walkthrough grounded in the official Meta Llama 3.1 8B configuration.
- **Engineering callouts** that separate stable foundations, implementation choices, and dated market snapshots.
- **Two audited PDF editions** with clickable navigation, bookmarks, versioned headers and footers, and synchronized end matter.

## Inside the notes

<table>
<tr>
<td width="33%"><a href="extended_notes_on_ai_en_v1.0.md?plain=1#L1696"><img src="assets/preview-transformer.png" alt="Transformer chapter and term card preview" width="100%"></a></td>
<td width="33%"><a href="extended_notes_on_ai_en_v1.0.md?plain=1#L2105"><img src="assets/preview-numerical-walkthrough.png" alt="Numerical Llama 3.1 8B walkthrough preview" width="100%"></a></td>
<td width="33%"><a href="extended_notes_on_ai_en_v1.0.md?plain=1#L3932"><img src="assets/preview-vector-rag.png" alt="Vector RAG chapter and term card preview" width="100%"></a></td>
</tr>
<tr>
<td><strong>Transformer anatomy</strong><br>Mechanics, dimensions, and linked terminology.</td>
<td><strong>Worked numbers</strong><br>A request walkthrough grounded in Llama 3.1 8B.</td>
<td><strong>Vector RAG</strong><br>The path from documents and retrieval to a grounded answer.</td>
</tr>
</table>

<!-- MODEL-ASSESSMENT:START -->
## Reproducible multi-model review

**English edition v1.0 · immutable artifact · SHA-256 `a9fdbc80fadac3c826966d35595cd41a9b4216864c0de2606823ea1f6f284759`**

**Weighted consensus: 8.93/10 from 4 complete full-document assessments.**

This is a disclosed AI-model assessment, not human peer review or proof
of correctness. Every included evaluator receives the same frozen artifact,
rubric, and blind calibration packet. Columns are ordered by calibration
performance within this assessment, not by a claimed universal intelligence
ranking. Full scores, localized deductions, execution surfaces, and raw
logs remain public below.

[Exact prompt](evaluations/en-v1.0/PROMPT.md) · [Anchored rubric](evaluations/en-v1.0/RUBRIC.md) · [Methodology](evaluations/en-v1.0/METHODOLOGY.md) · [Access and surfaces](evaluations/en-v1.0/ACCESS.md) · [Meta-audit](evaluations/en-v1.0/META_AUDIT.json) · [Validation receipt](evaluations/en-v1.0/META_AUDIT_VALIDATION.json) · [All logs](evaluations/en-v1.0/runs/)

<details>
<summary><strong>Open the complete score table and deduction summaries</strong></summary>

Scores below 10 are links. On desktop, hover for the localized deduction.
On any device, click the score to open that model's complete assessment log.

| Criterion | [Gemini 3.6 Flash](evaluations/en-v1.0/runs/gemini-3.6-flash/document/normalized.json)<br><sub>Gemini Web</sub> | [Claude Fable 5](evaluations/en-v1.0/runs/claude-fable-5/document/normalized.json)<br><sub>Claude Code CLI, headless</sub> | [Qwen3.8 Max Preview](evaluations/en-v1.0/runs/qwen-3.8-max-preview-web/document/normalized.json)<br><sub>Qwen Studio Web</sub> | [GPT-5.6 Sol](evaluations/en-v1.0/runs/gpt-5.6-sol/document/normalized.json)<br><sub>Codex CLI, headless</sub> | Weighted consensus |
| --- | ---: | ---: | ---: | ---: | ---: |
| Technical accuracy (20%) | 10 | [9](evaluations/en-v1.0/runs/claude-fable-5/document/normalized.json "minor: Term 0.13, section 1: &quot;Zero corresponds to an impossible outcome under the given scheme&quot; — The definitional gloss states the implication in the direction that does not hold in general: impossibility implies probability zero, but probability zero does not generally imply impossibility. / Meta-audit checked 1 deduction(s): 1 partly supported.") | [9](evaluations/en-v1.0/runs/qwen-3.8-max-preview-web/document/normalized.json "minor: §7, linear attention formula block — The denominator phi(q_t)^T z_t could theoretically approach zero, but no mention is made of numerical stability or epsilon handling for this edge case. / Meta-audit checked 1 deduction(s): 1 supported.") | [8](evaluations/en-v1.0/runs/gpt-5.6-sol/document/normalized.json "moderate: §19, bullet beginning “Quantization, offloading, and PagedAttention reduce KV-cache memory consumption”. — The sentence groups three mechanisms as if each reduced the logical KV payload. Quantization can reduce bytes per cached element; offloading primarily reduces accelerator residency by moving bytes elsewhere; PagedAttention primarily improves placement, fragmentation, allocation, and batching for the same logical cache. The document&#x27;s own §54 description correctly says that PagedAttention reduces fragmentation rather than the logical cache size. The same sentence also implies that all three may degrade quality, although exact PagedAttention placement and ordinary offloading ...") | 8.99 |
| Coverage (12%) | 10 | [9](evaluations/en-v1.0/runs/claude-fable-5/document/normalized.json "minor: Sections 34 and 38; search fragment &quot;Contextualized Late Interaction over BERT&quot; — Encoder-only (BERT-family) pretraining, such as masked-language-modeling, is never introduced although Part IV&#x27;s retrieval models (SBERT, cross-encoders, ColBERT) are built on such encoders. / Meta-audit checked 1 deduction(s): 1 partly supported.") | [9](evaluations/en-v1.0/runs/qwen-3.8-max-preview-web/document/normalized.json "minor: §47, Multimodal Models: Text, Images, and Audio — The multimodal section is comparatively brief relative to the depth given to text-centric RAG and serving topics, covering vision, audio, and world models in a single section without worked numerical examples.") | [8](evaluations/en-v1.0/runs/gpt-5.6-sol/document/normalized.json "moderate: §7 “Neural Network Families and Their Uses”, §19 discussion of linear attention and SSM/Mamba, §47 “Multimodal Models”, and §57 “Document AI”. — CNNs, RNNs, graph networks, state-space models, multimodal fusion, and audio or vision training are introduced largely through compact definitions and pipeline descriptions. They do not receive the comparable numerical walkthroughs, architectural alternatives, objective-function discussion, or operational trade-off analysis given to decoder-only Transformers and RAG. For a document framed as extended notes on modern AI, this leaves breadth strong but uneven. / Meta-audit checked 1 deduction(s): 1 partly supported.") | 8.99 |
| Clarity for non-specialists (12%) | 10 | [9](evaluations/en-v1.0/runs/claude-fable-5/document/normalized.json "minor: Recurring card template; e.g., Term 2.29: &quot;First, the stored coefficients... This shows that a model combines&quot; — The mandatory &quot;First... Then... This shows that...&quot; cadence in nearly all 218 full cards becomes repetitive and sometimes re-narrates the sentence immediately above, padding simple ideas rather than reducing ambiguity. / Meta-audit checked 1 deduction(s): 1 supported.") | [8](evaluations/en-v1.0/runs/qwen-3.8-max-preview-web/document/normalized.json "moderate: Term cards throughout, e.g. Term 0.14 probability distribution in §1 — Some How to understand it paragraphs extend to five or six sentences of analogy plus counterfactual reasoning, which can relocate rather than reduce ambiguity for a first-time reader. / minor: §14, End-to-End Request Walkthrough in Numbers — The worked example assumes the reader can follow tensor shape notation and hexadecimal-free arithmetic without a preceding warm-up exercise at a smaller scale. / Meta-audit checked 1 deduction(s): 1 supported.") | [8](evaluations/en-v1.0/runs/gpt-5.6-sol/document/normalized.json "moderate: Overlapping chapter pairs, especially §23 and §27 on pretraining data, §24 and §29 on post-training, and §25 and §30 on test-time reasoning. — The earlier and later members of these pairs repeat definitions, process stages, benefits, and caveats with only partial differentiation between overview and deep-dive roles. Similar repeated explanations occur inside the RAG chapters. A newcomer must determine whether repeated material introduces a distinction or merely restates earlier prose, increasing cognitive load in an already very long artifact. / minor: §3 Term 0.05 example beginning “A matrix of shape `[128256, 4096]` accepts a vector…” and Term 1.56 example beginning “A matrix ...") | 8.74 |
| Technical depth (10%) | 10 | [9](evaluations/en-v1.0/runs/claude-fable-5/document/normalized.json "minor: Sections 24 and 29 (&quot;policy optimization&quot; with KL constraint) and section 47 — A few advanced areas stay at overview level relative to the book&#x27;s usual depth: the classic RLHF policy-update algorithm (clipped policy-gradient mechanics) is never described, and section 47 defers most multimodal internals.") | [9](evaluations/en-v1.0/runs/qwen-3.8-max-preview-web/document/normalized.json "minor: §28, Distributed Training of Large Models — The section describes parallelism types and memory consumers but does not provide a concrete numerical example of memory breakdown for a specific training configuration, unlike the inference-side calculations in §17 and §21.") | [8](evaluations/en-v1.0/runs/gpt-5.6-sol/document/normalized.json "moderate: §19 passages on linear attention and “SSM and Mamba”, together with §§47 and 57. — These topics are described primarily through definitions and qualitative comparisons. The artifact does not derive a state-space update, compare recurrent state and KV-cache memory numerically, show the approximation involved in a linear-attention variant, or trace multimodal tensor shapes and training losses through a concrete architecture. That treatment is materially shallower than §§9–19 on standard Transformers. / Meta-audit checked 1 deduction(s): 1 partly supported.") | 8.99 |
| Structure and navigation (8%) | 10 | [8](evaluations/en-v1.0/runs/claude-fable-5/document/normalized.json "moderate: Sections 25, 26, 33, 39, 42, 44, 46; e.g., the LoRA block &quot;r ≪ min(d_in, d_out)&quot; appears twice in section 26 — Several sections contain a narrative pass and a reference pass that repeat identical headings, formula blocks, or lists verbatim, reading as unmerged editing layers rather than deliberate summary. / minor: Appendix E; rows run sections 1-16, 23-26, 32, 45-48, then 17-22 — The claim registry preserves the legacy v4 ordering, so rows are non-monotonic in the current section numbering and lookup by section number requires scanning. / Meta-audit checked 2 deduction(s): 2 supported.") | [9](evaluations/en-v1.0/runs/qwen-3.8-max-preview-web/document/normalized.json "minor: Appendix C, Thematic Index — The thematic index links to glossary anchors (gloss-en-NNN) rather than to the main-text term cards, creating a parallel navigation path that does not directly reach the fuller treatment in the sections. / Meta-audit checked 1 deduction(s): 1 supported.") | [7](evaluations/en-v1.0/runs/gpt-5.6-sol/document/normalized.json "moderate: Repeated semantic cross-link errors, including §25 “build a search tree ([§32])”, §26 and §32 “RAG ([§33])”, §44 “operational APIs ([§22])”, §52 “resembles RAG ([§33])”, and §59 “Use an API ([§22]) … RAG ([§33])”. — The anchors exist, so automated target-existence validation passes, but the destinations are conceptually wrong. Search-tree reasoning belongs with §30 rather than Vector RAG §32; RAG belongs to §32 rather than BM25 §33; and operational APIs or tool calls belong with §§45, 49, or 50 rather than decoding §22. The pattern appears in multiple main-text sections and therefore makes navigation unreliable. / moderate: Macrostructure around §§23–30 and repeated material acr...") | 8.49 |
| Terminology precision (10%) | 10 | [9](evaluations/en-v1.0/runs/claude-fable-5/document/normalized.json "minor: Card titles &quot;Decoder-only&quot;, &quot;Prefill&quot;, &quot;Softmax&quot; versus lowercase norms; anchors &quot;#t1-02-kratko&quot; and &quot;{#ru-index}&quot; — Small residual inconsistencies: card-title capitalization varies without a stated rule, and internal anchor names retain Russian-era artifacts, including the &quot;-kratko&quot; suffix on short cards and &quot;#ru-index&quot; on the English alphabetical index. / Meta-audit checked 1 deduction(s): 1 supported.") | [9](evaluations/en-v1.0/runs/qwen-3.8-max-preview-web/document/normalized.json "minor: §13 and §7, usage of MLP — MLP is used both for the general multi-layer perceptron architecture family and for the specific feed-forward sublayer within a Transformer block. While the term card acknowledges this, the dual usage in running text could momentarily confuse a reader encountering both senses in close proximity. / Meta-audit checked 1 deduction(s): 1 supported.") | [8](evaluations/en-v1.0/runs/gpt-5.6-sol/document/normalized.json "moderate: §7 sentence beginning “A feedforward network … is a sequence of fully connected layers”. — A feedforward network is defined by an acyclic direction of computation, not by exclusive use of fully connected layers. Convolutional feedforward networks and other directed acyclic architectures are counterexamples. A sequence of fully connected layers is specifically an MLP, which the next sentence separately names. / minor: §3 Term 0.11 sentence “It is applied between matrix transformations with a bias.” — Bias is not a defining requirement for a nonlinear activation. The document later analyzes a Llama-style MLP whose projections are bias-free, so this wording also conflicts with its ...") | 8.99 |
| Source traceability (12%) | 10 | [9](evaluations/en-v1.0/runs/claude-fable-5/document/normalized.json "minor: Appendix D.5, &quot;Sources: [82], [83]&quot; for softmax with temperature — A mathematical definition is attributed to two vendor implementation documents rather than a canonical source, weakening provenance for a foundational formula. / minor: Section 41; &quot;The comparison is based on the mechanics of basic RAG&quot; followed by seven markers — A few dense passages cite source blocks at paragraph or table level, leaving the mapping from individual claims or table rows to specific sources to reader inference. / Meta-audit checked 1 deduction(s): 1 supported.") | [9](evaluations/en-v1.0/runs/qwen-3.8-max-preview-web/document/normalized.json "minor: §46, Agent Systems: Loop, Planning, and Verification — Several architectural claims about agent loop design and memory taxonomy are attributed only to [[17]] and [[95]] at the section level in the registry, without inline markers distinguishing which specific claim derives from which source. / Meta-audit checked 1 deduction(s): 1 partly supported.") | [7](evaluations/en-v1.0/runs/gpt-5.6-sol/document/normalized.json "moderate: Appendix E source-registry row for §32 and the production claims throughout §32 “Vector RAG: The Pipeline from Document to Answer”. — The registry maps the long section primarily to Lewis et al. [8]. That paper supports the foundational RAG concept, but it is not a source for every operational assertion about parsing, OCR, metadata design, tenant filtering, vector infrastructure, ingestion, and production evaluation in the chapter. Similar section-level bundles make it difficult to determine which source supports which granular statement. / moderate: §4 Term 1.65 and the paragraph ending with source [75]; bibliography entry [75] “Adam: A Method for Stochastic Optimization”. — Th...") | 8.74 |
| Practical usefulness (6%) | 10 | [9](evaluations/en-v1.0/runs/claude-fable-5/document/normalized.json "minor: Section 37 mini-example, &quot;pip install faiss-cpu rank-bm25 sentence-transformers&quot; — The runnable hybrid-search example installs unpinned latest packages, so outputs may drift over time, a reproducibility concern the document itself raises for the tokenizer example but does not apply here. / Meta-audit checked 1 deduction(s): 1 partly supported.") | [9](evaluations/en-v1.0/runs/qwen-3.8-max-preview-web/document/normalized.json "minor: §60, Reference Architectures for AI Systems — The reference architectures are presented as text-based pipeline descriptions rather than visual diagrams, which may slow comprehension for readers planning system design.") | [8](evaluations/en-v1.0/runs/gpt-5.6-sol/document/normalized.json "moderate: §51 code block beginning `def guard(state, event, ctx):`. — The state table says code checks authentication, ownership, authorization, version, rule compliance, draft integrity, confirmation binding, and postconditions at different transitions. The sample guard enforces authorization, current version, approval binding, and idempotency only for `WAITING_CONFIRMATION + approved`; every other transition merely checks `schema_valid`. As a reusable safety example, the code therefore does not implement the event-specific invariants described immediately above it. / Meta-audit checked 1 deduction(s): 1 supported.") | 8.99 |
| Caveats and limitations (5%) | 10 | 10 | 10 | [9](evaluations/en-v1.0/runs/gpt-5.6-sol/document/normalized.json "minor: §60 anti-pattern bullet “Vector retrieval alone, without a lexical signal or golden set”. — This combines two independent concerns and implies that dense-only retrieval is inherently an anti-pattern. Dense-only retrieval can be appropriate for some corpora and workloads; the absence of a representative evaluation set is the more general problem. Whether a lexical branch is needed should depend on identifier density, vocabulary mismatch, measured recall, latency, and cost. / Meta-audit checked 1 deduction(s): 1 partly supported.") | 9.74 |
| English quality (5%) | 10 | [9](evaluations/en-v1.0/runs/claude-fable-5/document/normalized.json "minor: Term 3.34 example, &quot;creates one payment of 500 rubles&quot;; recurring &quot;This shows that&quot; cadence — A few residual traces of the Russian source and a formulaic template cadence remain; none affect comprehension. / Meta-audit checked 1 deduction(s): 1 not verifiable.") | [9](evaluations/en-v1.0/runs/qwen-3.8-max-preview-web/document/normalized.json "Meta-audit removed the sole deduction from this hover summary as unsupported. The immutable source score and raw log remain unchanged.") | [8](evaluations/en-v1.0/runs/gpt-5.6-sol/document/normalized.json "moderate: Term cards throughout §§3–60, repeatedly using the sequence “First … Then … This shows that …”. — The rigid template is repeated across a very large number of cards, even when the concept does not require a procedural example. Combined with frequent re-expansion of abbreviations and duplicated chapter material, it produces mechanical cadence and unnecessary length. The prose remains understandable, but it reads more like uniformly generated instructional scaffolding than final editorial English. / minor: §58 “without rewriting the fundamental §[§1](#p1)-60” and Appendix D “Where: §[§3](#p3)-5.” — The phrases are malformed English and expose broken Markdown composition. “Fundamen...") | 8.99 |
| **Overall (criterion-weighted)** | 10.00 | 8.97 | 8.93 | 7.85 | **8.93** |
| Calibration weight | 0.986 | 0.989 | 1.003 | 1.020 | — |
| Effective consensus share | 24.66% | 24.74% | 25.09% | 25.51% | 100% |

DeepSeek V4-Pro is N/A, not a low score: its official web surface
rejected the complete packet as 78% over the accepted limit. GLM-5.2,
Kimi K2.6, MiniMax M3, and the Sonnet pilot are documented below but
never enter the weighted consensus.

The independent Opus meta-audit reproduced the 8.93 arithmetic and
verified the strongest convergences: duplicated passages, wrong semantic
cross-link destinations, coarse source attribution, and malformed ranges.
It checked all 14 moderate deductions, retained all four scored runs, and
marked one unsupported Qwen deduction for removal from hover text.

</details>

<details>
<summary><strong>Execution surfaces, eligibility, and logs</strong></summary>

| Model | Exact identity evidence | Surface | Access | Status and logs |
|---|---|---|---|---|
| Gemini 3.6 Flash | `3.6 Flash` | Gemini Web | signed-in free web access | complete · exact JSON · overall 10.00 · [log directory](evaluations/en-v1.0/runs/gemini-3.6-flash/) |
| Qwen3.8 Max Preview | `Qwen3.8-Max-Preview` | Qwen Studio Web | signed-in free web access | complete after one precommitted schema retry · overall 8.93 · [log directory](evaluations/en-v1.0/runs/qwen-3.8-max-preview-web/) |
| DeepSeek V4-Pro | `deepseek-v4-pro` | DeepSeek Web | signed-in free web access | N/A · full packet rejected as 78% over the surface limit · [log directory](evaluations/en-v1.0/runs/deepseek-v4-pro-web/) |
| GLM-5.2 | `GLM-5.2` | Z.ai Web | signed-in free web access | N/A · two calibration attempts stalled without output · [log directory](evaluations/en-v1.0/runs/glm-5.2-web/) |
| Claude Fable 5 | `claude-fable-5` | Claude Code CLI, headless | paid Max subscription | complete · service-envelope effort-label mismatch disclosed · overall 8.97 · [log directory](evaluations/en-v1.0/runs/claude-fable-5/) |
| GPT-5.6 Sol | `gpt-5.6-sol` | Codex CLI, headless | paid ChatGPT Pro subscription | complete · deterministic public contract adapter · overall 7.85 · [log directory](evaluations/en-v1.0/runs/gpt-5.6-sol/) |
| Kimi K2.6 | `kimi-k2.6` | Kimi Chat Web | signed-in free web access | N/A · no full immutable-artifact run scheduled · no public run log |
| MiniMax M3 | `MiniMax-M3` | official API or MiniMax Code | paid Token Plan; no verified permanent free full-document route | N/A · not run to avoid unapproved usage charges · no public run log |
| Claude Sonnet 5 pilot | `claude-sonnet-5` | Claude Code CLI, headless | paid Max subscription | N/A · pilot only; never eligible for document consensus · no public run log |
| Claude Opus 5 meta-auditor | `claude-opus-5` | Claude Code CLI, headless | paid Max subscription | complete · pass_with_disclosures · 35 finding checks · [log directory](evaluations/en-v1.0/runs/claude-opus-5-meta/) |

Partial-context and technically invalid runs are retained separately and
receive zero primary-consensus weight. Model families are capped at 35%
of total weight. Raw responses, normalized JSON, hashes, visible model
labels, reasoning settings, timestamps, and execution surfaces are retained.

Vasily Stodolsky designed the project, set the scope and acceptance rules,
reviewed the stages, and remains the responsible editor. GPT-5.6 Sol Max
was the primary production and release-assembly model; Claude Opus 5 Max
independently audited the editions and this assessment. Gemini, Qwen,
Claude Fable, and GPT supplied the displayed document judgments.
The scores are not provider endorsements. See the repository's
[AI methodology and disclosure](docs/AI-METHODOLOGY.md).

</details>
<!-- MODEL-ASSESSMENT:END -->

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

The August 3, 2026 repository presentation update:

- placed versioned reading and PDF download links near the top;
- added an audience statement, task-based entry points, and PDF previews;
- made the full model-assessment table collapsible while retaining all logs;
- added checksums, issue forms, CI visibility, and open-license metadata;
- adopted CC BY 4.0 for publication content and MIT for software.

The English v1.0 and Russian v6 content artifacts were not changed. See the full [release history and change log](CHANGES.md).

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

## Share, correct, or adapt

- **Share an exact edition:** use the [v1.0 release page](https://github.com/Vasya317/extended-notes-on-ai/releases/tag/v1.0) or its versioned assets and [SHA-256 checksums](SHA256SUMS.txt).
- **Report a correction:** open the [structured issue chooser](https://github.com/Vasya317/extended-notes-on-ai/issues/new/choose) for a factual error, broken link, translation mismatch, or PDF defect.
- **Create derivative material:** fork the repository, keep attribution, identify the edition used, and state your changes. CC BY 4.0 permits translation, adaptation, excerpts, and teaching materials.
- **Contribute upstream:** read [CONTRIBUTING.md](CONTRIBUTING.md), preserve anchors and edition metadata, and run the release verifier before a pull request.

## License

The notes, PDFs, documentation, and original artwork are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Software in the repository is licensed under the [MIT License](LICENSE-CODE.md). Redistribution, corrections, and derivative works are welcome under the applicable attribution terms. See [LICENSE.md](LICENSE.md) for scope and third-party exclusions.
