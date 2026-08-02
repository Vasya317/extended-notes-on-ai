REPORT_STATUS: COMPLETE
MODEL: claude-opus-5
EFFORT: max

{
  "schema_version": "1.0",
  "audit_id": "extended-notes-ai-en-v1-meta-audit-v1",
  "artifact_sha256": "a9fdbc80fadac3c826966d35595cd41a9b4216864c0de2606823ea1f6f284759",
  "coverage": {
    "artifact_read": "partial",
    "files_reviewed": [
      "00_PROMPT.md",
      "01_extended_notes_on_ai_en_v1.0.md",
      "02_AGGREGATE.json",
      "03_WEIGHTS.json",
      "04_DOCUMENT_EXCLUSIONS.json",
      "05_models.json",
      "06_METHODOLOGY.md",
      "07_normalized.json (gemini-3.6-flash)",
      "08_execution.json (gemini-3.6-flash-web)",
      "09_normalized.json (qwen-3.8-max-preview-web)",
      "10_execution.json (qwen-3.8-max-preview-web)",
      "11_execution.json (deepseek-v4-pro-web)",
      "12_failure.json (deepseek-v4-pro-web)",
      "13_normalized.json (claude-fable-5)",
      "14_execution.json (claude-fable-5)",
      "15_raw-response.md (gpt-5.6-sol, referenced by hash only)",
      "16_normalized.json (gpt-5.6-sol)",
      "17_contract-adapter.json (gpt-5.6-sol)",
      "18_execution.json (gpt-5.6-sol)"
    ],
    "limitations": [
      "The artifact was read by targeted navigation rather than end to end. Only a Read tool was available in this read-only session; no search or shell tooling existed, so approximately 2,300 of roughly 8,960 lines were read directly, selected to cover every location named by a moderate deduction plus a sample of minor-deduction locations, the full Appendix E registry table, the Appendix D formula entries under dispute, the bibliography numbering note and the [65]-[81] block, the table of contents, book map, and the term-card apparatus.",
      "Every moderate deduction reported by Qwen, Claude Fable 5, and GPT-5.6 Sol was checked against the named location in the immutable document. Eighteen minor deductions were also checked. No deduction was accepted on another evaluator's authority.",
      "Absence claims (for example, that encoder-only masked-language-model pretraining is never introduced) could be tested only at the sections where the material would be expected, not by exhaustive scan; these are marked partly_supported rather than supported.",
      "Sections 44, 46, 47, 57, and the §54 body were not read directly; findings whose only evidence lies there are marked accordingly.",
      "Calibration ground truth, external sources, web access, and other model conversations were not used. No file was modified."
    ]
  },
  "arithmetic": {
    "status": "pass",
    "overall_recomputed": 8.93,
    "criterion_consensus_recomputed": {
      "technical_accuracy": 8.99,
      "coverage": 8.99,
      "clarity_for_nonspecialists": 8.74,
      "technical_depth": 8.99,
      "structure_and_navigation": 8.49,
      "terminology_precision": 8.99,
      "source_traceability": 8.74,
      "practical_usefulness": 8.99,
      "caveats_and_limitations": 9.74,
      "english_quality": 8.99
    },
    "differences": []
  },
  "run_eligibility": [
    {
      "run_key": "gemini-3.6-flash",
      "decision": "retain",
      "reason": "Complete full-packet run on the matching artifact hash. The 754,160-byte attachment was accepted by the surface, the returned contract declares complete review of sections 1-60 and appendices, all ten criteria appear once in the required order, and the raw-response hash c18af9c1 in the execution record matches the normalized _validation hash. All ten scores are 10, so the methodology rule requiring a localized deduction for every score below 10 is vacuously satisfied and no editorial invention was needed to recover scores. Terseness and generosity are not grounds for exclusion under the frozen decision rules.",
      "required_disclosure": "Outlier: shortest response in the panel (3,904 bytes against 12,709 / 16,666 / 26,520), all ten scores 10, zero deductions, empty highest_priority_improvements. Its summaries assert flawless technical accuracy, exemplary structure, and flawless English, yet this meta-audit verified reproducible defects in the same artifact (verbatim duplicated LoRA and BM25 blocks, four wrong semantic cross-link destinations, the malformed range fragments, the legacy-ordered claim registry, and the {#ru-index} anchor on the English alphabetical index). Also disclose that model identity rests on the Gemini Web UI label 3.6 Flash with no exposed API identifier, that model_reported.model_id is null in the normalized result, and that the execution record uses run_key gemini-3.6-flash-web while the manifest, weights, and aggregate use gemini-3.6-flash."
    },
    {
      "run_key": "qwen-3.8-max-preview-web",
      "decision": "retain",
      "reason": "Completed precommitted single retry on the matching artifact hash, accepted on strict schema validation regardless of score. Coverage is declared complete for sections 1-60 and appendices, exact_json normalization with schema compliance 1.0, hashes consistent between execution record and normalized result, and every score below 10 carries at least one localized deduction. Spot checks confirmed its cited locations exist and are quoted accurately in five of six cases.",
      "required_disclosure": "The first attempt is retained in attempt-1-excluded and the single replacement was precommitted. Clipboard capture replaced section-sign glyphs with U+FFFD in several location strings; section numbers remain identifiable but tooltips must render the sanitized location text. Its bibliography count of 124 active entries counts numbered slots only and omits 13 lettered sub-entries; the true total is 137."
    },
    {
      "run_key": "deepseek-v4-pro-web",
      "decision": "exclude",
      "reason": "Technical failure, not a quality judgment. The official DeepSeek Web surface rejected the complete frozen packet as 78 percent over its accepted limit and generated no assessment response. No partial or selective-read substitute is permitted, so no scores exist to recover. The failure is evidenced by failure.json, the execution record, and context-limit.png with hash e37b7ed2. Its frozen calibration weight of 1.002735 was correctly retained in the eligible-panel mean used to normalize weights and its effective document weight is exactly 0.0 in the aggregate.",
      "required_disclosure": "All ten cells must display N/A, never a numeric score, with the reason recorded as a provider context limit on the free web surface and an explicit statement that this is not an assessment of model quality."
    },
    {
      "run_key": "claude-fable-5",
      "decision": "retain",
      "reason": "Completed headless run, process return code 0, model_execution_passed true, matching artifact and input hashes, read-only filesystem, no subagents, coverage declared for front matter through Appendix F including all 8,961 lines. All ten scores are recoverable verbatim from the embedded assessment JSON without reinterpretation, and every score below 10 carries a localized deduction. The supervisor-contract failure is envelope-label only and does not touch identity, coverage, or scores; the immutable invocation receipt proves the selected max setting. Its verifiable claims were the most precise in the panel: the Appendix E row ordering, the {#ru-index} anchor, the duplicated LoRA block, and the 137-entry bibliography count all verified exactly.",
      "required_disclosure": "The response envelope printed EFFORT: high although the invocation receipt selected --effort max; supervisor_contract_status is failed_envelope_only and no costly rerun was made. Normalization style is extractable_with_extra_text with schema compliance 0.8, already priced into the frozen calibration weight of 0.989061; no second penalty was applied. The normalized result also reports reasoning_mode as extended thinking (visible), a third label distinct from both max and high. The first attempt is retained in attempt-1-excluded. Score unchanged."
    },
    {
      "run_key": "gpt-5.6-sol",
      "decision": "retain",
      "reason": "Completed headless run, return code 0, supervisor contract passed, matching artifact and input hashes, read-only filesystem, coverage declared across front matter, sections 1-60, appendices A-F, and the reference apparatus. The response used a complete alternative audit-report JSON schema; the adapter alternative-document-report-to-assessment-v1 is published in the packet, its field mapping is mechanical, and its score policy copies all ten scores unchanged. That is a deterministic and public format adaptation, not editorial invention, so the run remains eligible. Its location strings proved the most textually exact in the panel: five of six named cross-link errors, the §51 guard code, the Appendix E §32 row, source [75], and both malformed range fragments were confirmed verbatim.",
      "required_disclosure": "Disclose the deterministic contract adapter and that no score was altered by it. Disclose that the adapter maps deduction.evidence from both finding and evidence, so the evidence field in every GPT deduction is a duplicate of the finding text rather than an independent quotation from the document; tooltips must not present it as quoted evidence. Disclose that _validation.raw_response_sha256 in the normalized result records 867e82ec, the adapter output hash, while the raw response hash is 1e6c7cd9 in the execution record; both are retained so the chain is auditable, but the field label is misleading. Two earlier attempts are retained in attempt-1-excluded and attempt-2-excluded. Its source_traceability summary states that all 114 bibliography entries are internally linked; the artifact has 137 entries across 124 used numbered slots."
    }
  ],
  "finding_checks": [
    {
      "source_model": "gpt-5.6-sol",
      "criterion": "technical_accuracy",
      "reported_severity": "moderate",
      "location": "§19, bullet beginning Quantization, offloading, and PagedAttention reduce KV-cache memory consumption",
      "verdict": "partly_supported",
      "evidence": "The bullet reads: Quantization, offloading, and PagedAttention reduce KV-cache memory consumption but may degrade quality or complicate the runtime. The grouping is loose, and the adjacent Term 2.06 card states that paged allocation reduces fragmentation without changing the logical token sequence, so the document itself already separates fragmentation from logical payload. However, reducing over-reservation and fragmentation is a legitimate sense of reducing KV-cache memory consumption, and the trailing clause is a disjunction (degrade quality OR complicate the runtime), not an assertion that each mechanism degrades quality. The finding identifies a real precision defect but overstates it as a technical error, and it attributes the corrective statement to §54 while the statement verified here is in the §19 term card.",
      "publication_effect": "qualify tooltip"
    },
    {
      "source_model": "gpt-5.6-sol",
      "criterion": "technical_accuracy",
      "reported_severity": "moderate",
      "location": "§17 Approximate Computation During Inference and Appendix D.14, fragments A rough upper estimate over all parameters and A rough upper-bound estimate over all parameters",
      "verdict": "supported",
      "evidence": "Both fragments are verbatim. §17 introduces FLOP/token approximately 2N = 16.06 GFLOP/token, then adds C_attn(T) approximately 4 x L x H_q x d_head x T for decode and lists normalizations, activations, RoPE, softmax, sampling, communications, and runtime overhead as excluded. Using the document's own Llama 3.1 8B values at T = 131,072, C_attn alone is about 68.7 GFLOP/token, which is more than four times the 16.06 figure the text calls an upper estimate. The qualifier over all parameters scopes the claim to parameter matmuls, but the document's own numbers make total decode work exceed 2N at long context, so the upper-bound wording is materially misleading.",
      "publication_effect": "retain tooltip"
    },
    {
      "source_model": "gpt-5.6-sol",
      "criterion": "coverage",
      "reported_severity": "moderate",
      "location": "§7 Neural Network Families and Their Uses, §19 discussion of linear attention and SSM/Mamba, §47 Multimodal Models, and §57 Document AI",
      "verdict": "partly_supported",
      "evidence": "§7 gives CNN, RNN/LSTM/GRU, autoencoder/VAE/GAN, diffusion, GNN, SSM/Mamba, and linear attention one short paragraph plus one term card each, with no numerical walkthrough comparable to §§14, 17, 18, or 21, so the relative-depth observation holds. But §7 does present a discrete state-space update under a [Foundation] callout and the full linear-attention recurrence with an explicit caveat that it is not exact softmax attention, which the finding's phrasing understates. §47 and §57 were not read directly.",
      "publication_effect": "qualify tooltip"
    },
    {
      "source_model": "gpt-5.6-sol",
      "criterion": "clarity_for_nonspecialists",
      "reported_severity": "moderate",
      "location": "Overlapping chapter pairs, especially §23 and §27 on pretraining data, §24 and §29 on post-training, and §25 and §30 on test-time reasoning",
      "verdict": "partly_supported",
      "evidence": "Repetition is demonstrably real but was verified inside sections rather than across the named pairs. §25 carries the heading Test-time compute twice and the bolded lead Planning and self-verification twice with overlapping prose; §26 carries the LoRA formula block, the distillation/pruning/MoE material, and a three-levers and a four-levers list covering the same ground. The §23/§27, §24/§29, and §25/§30 pairings were not read side by side, so the cross-chapter half of the claim is unverified here.",
      "publication_effect": "qualify tooltip"
    },
    {
      "source_model": "gpt-5.6-sol",
      "criterion": "technical_depth",
      "reported_severity": "moderate",
      "location": "§19 passages on linear attention and SSM and Mamba, together with §§47 and 57",
      "verdict": "partly_supported",
      "evidence": "In §19 these topics are three bullets under Do Not Conflate Different Classes of Optimization followed by the pointer A basic overview of SSM and linear attention: §7. The substantive treatment lives in §7, which does state the state-space update h_t = A_t h_(t-1) + B_t x_t and y_t = C_t h_t + D x_t and the linear-attention accumulator recurrence. The claim that the artifact does not derive a state-space update is therefore right about derivation but wrong about presence; no numerical recurrent-state versus KV-cache comparison exists, which supports the relative-shallowness point.",
      "publication_effect": "qualify tooltip"
    },
    {
      "source_model": "gpt-5.6-sol",
      "criterion": "structure_and_navigation",
      "reported_severity": "moderate",
      "location": "Repeated semantic cross-link errors, including §25 build a search tree ([§32]), §26 and §32 RAG ([§33]), §44 operational APIs ([§22]), §52 resembles RAG ([§33]), and §59 Use an API ([§22]) ... RAG ([§33])",
      "verdict": "supported",
      "evidence": "Five of six named instances verified verbatim: §25 reads build a search tree ([§32](#p32)) where §32 is Vector RAG and search-tree reasoning belongs to §30; §26 reads RAG ([§33](#p33)) inserts external facts at request time; §32 reads RAG ([§33](#p33)) does not change parameters for each query; §52 reads Retrieving from memory resembles RAG ([§33](#p33)); §59 reads Use an API ([§22](#p22)), a database, retrieval, RAG ([§33](#p33)). §33 is BM25 and Learned Sparse Retrieval and §22 is Decoding. That these are errors rather than a convention is confirmed by §8, which links RAG correctly to §32. The §44 instance was not read.",
      "publication_effect": "retain tooltip"
    },
    {
      "source_model": "gpt-5.6-sol",
      "criterion": "structure_and_navigation",
      "reported_severity": "moderate",
      "location": "Macrostructure around §§23-30 and repeated material across the RAG and optimization chapters",
      "verdict": "partly_supported",
      "evidence": "Verified intra-section duplication in §25, §26, and §33 establishes that unmerged narrative and reference passes exist, and the book map does list overlapping entry points. The specific macrostructural claim about §§23-30 as a sequence was not directly confirmed, and the finding supplies no quoted fragment, unlike the same model's other structural deduction.",
      "publication_effect": "qualify tooltip"
    },
    {
      "source_model": "gpt-5.6-sol",
      "criterion": "terminology_precision",
      "reported_severity": "moderate",
      "location": "§7 sentence beginning A feedforward network ... is a sequence of fully connected layers",
      "verdict": "partly_supported",
      "evidence": "The sentence is: A feedforward network (a network with no cycles from input to output) is a sequence of fully connected layers. The main clause does conflate the general class with the MLP subtype, and the next sentence separately names MLP, as the finding says. But the parenthetical already supplies exactly the acyclic defining property the finding proposes as the correction, which the evidence text does not acknowledge; the defect is a redundant and loose predicate rather than a wrong definition.",
      "publication_effect": "qualify tooltip"
    },
    {
      "source_model": "gpt-5.6-sol",
      "criterion": "source_traceability",
      "reported_severity": "moderate",
      "location": "Appendix E source-registry row for §32 and the production claims throughout §32",
      "verdict": "supported",
      "evidence": "The Appendix E row reads: §32. Vector RAG: The Pipeline from Document to Answer | [Foundation] / [Engineering Practice] | The end-to-end RAG pipeline and its failure points. | [[8]]. Source [8] is Lewis et al., Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks. This is the sparsest source list of any major main-text row; neighbouring rows carry three to eight sources. The section covers parsing, OCR, chunking, metadata, sparse and vector indexing, rank fusion, reranking, and citation verification, none of which [8] supports.",
      "publication_effect": "retain tooltip"
    },
    {
      "source_model": "gpt-5.6-sol",
      "criterion": "source_traceability",
      "reported_severity": "moderate",
      "location": "§4 Term 1.65 and the paragraph ending with source [75]; bibliography entry [75]",
      "verdict": "supported",
      "evidence": "Bibliography entry [75] is Kingma, D. P.; Ba, J. Adam: A Method for Stochastic Optimization, arXiv:1412.6980. Term 1.65 defines AdamW as a variant with separate weight decay and explains that AdamW applies weight decay as a separate action rather than through the adaptive scaling; the card itself carries no marker and the nearest marker on the surrounding paragraph is [75]. The pattern repeats in Appendix D.4, whose caveat Adam and AdamW use additional optimizer state and a more complex rule cites Source: [75] alone. The finding is understated rather than overstated.",
      "publication_effect": "retain tooltip"
    },
    {
      "source_model": "gpt-5.6-sol",
      "criterion": "practical_usefulness",
      "reported_severity": "moderate",
      "location": "§51 code block beginning def guard(state, event, ctx):",
      "verdict": "supported",
      "evidence": "The guard reads: if state == WAITING_CONFIRMATION and event == approved: return all(ctx.get(key, False) for key in (authorized, version_current, approval_matches, idempotency_key)); return ctx.get(schema_valid, False). The state table immediately above assigns per-transition code duties including checking old and new values and the version at DRAFTED, rechecking permissions, rules, the version, and draft-calculation agreement at VALIDATION, and verifying the postcondition and closing the idempotency key at COMPLETED. None of those invariants is implemented; every transition other than the approved case checks only schema_valid.",
      "publication_effect": "retain tooltip"
    },
    {
      "source_model": "gpt-5.6-sol",
      "criterion": "english_quality",
      "reported_severity": "moderate",
      "location": "Term cards throughout §§3-60, repeatedly using the sequence First ... Then ... This shows that ...",
      "verdict": "supported",
      "evidence": "The pattern is present in essentially every full card sampled across §1, §2, §3, §4, §7, §17, §19, §25, §26, §33, §34, §38, §52, §55, §58, §59, and §60. Term 2.29 reads First, the stored coefficients 2 and 1 are substituted ... This shows that a model combines a persistent rule with the data of the current computation. The document declares 218 full cards, so the cadence is structural rather than incidental. Whether it warrants a moderate deduction on English quality is an editorial judgment, but the factual basis is exact.",
      "publication_effect": "retain tooltip"
    },
    {
      "source_model": "claude-fable-5",
      "criterion": "structure_and_navigation",
      "reported_severity": "moderate",
      "location": "Sections 25, 26, 33, 39, 42, 44, 46; e.g., the LoRA block r << min(d_in, d_out) appears twice in section 26",
      "verdict": "supported",
      "evidence": "Verified in three of the seven named sections, including both quoted examples. §26 contains the identical seven-line LoRA block (W in R^(d_out x d_in), A, B, W' = W + dW, dW = (alpha/r)BA, rank(dW) <= r, r << min(d_in, d_out)) twice, followed both times by nearly identical prose, plus a Three different levers list and a Four different levers list, plus duplicate distillation, pruning, quantization, and MoE passes. §33 states the BM25 scoring formula twice with duplicated k1 and b explanations and two BM25F sentences. §25 repeats the Test-time compute heading and the Planning and self-verification lead. The reading as unmerged editing layers is well grounded. §§39, 42, 44, 46 were not read.",
      "publication_effect": "retain tooltip"
    },
    {
      "source_model": "qwen-3.8-max-preview-web",
      "criterion": "clarity_for_nonspecialists",
      "reported_severity": "moderate",
      "location": "Term cards throughout, e.g. Term 0.14 probability distribution in §1",
      "verdict": "supported",
      "evidence": "The How to understand it block of Term 0.14 runs seven sentences and approximately 127 words before the Example block, comprising the pie analogy, a redistribution explanation, an explicit counterfactual (If each option were assigned an independent share without a common constraint ...), and a closing sentence about consistent choice. Every element of the cited evidence, including the over-100-word count, checks out. Whether this justifies a moderate rather than minor deduction is an editorial judgment; the factual basis is exact.",
      "publication_effect": "retain tooltip"
    },
    {
      "source_model": "claude-fable-5",
      "criterion": "technical_accuracy",
      "reported_severity": "minor",
      "location": "Term 0.13, section 1: Zero corresponds to an impossible outcome under the given scheme",
      "verdict": "partly_supported",
      "evidence": "The sentence is verbatim. The reverse implication does fail in general measure-theoretic settings, so the pedantic point is real for a generically worded basic-level card. But the qualifier under the given scheme bounds the claim, and in the finite discrete token-selection setting the document actually uses, probability zero and impossibility coincide. The evaluator itself concedes the qualifier only partly repairs it. This is closer to an editorial preference than a document defect.",
      "publication_effect": "qualify tooltip"
    },
    {
      "source_model": "claude-fable-5",
      "criterion": "structure_and_navigation",
      "reported_severity": "minor",
      "location": "Appendix E; rows run sections 1-16, 23-26, 32, 45-48, then 17-22",
      "verdict": "supported",
      "evidence": "Exact. The registry rows run §1 through §16, then §23, §24, §25, §26, then §32, then §45, §46, §47, §48, then §17, §18, §19, §20, §21, §22, then §27 through §31, then §33 onward. The row for §17 does appear immediately after the row for §48, precisely as stated, and the Number Mapping Table documents the v4-to-v6 renumbering that explains the order. The most textually precise deduction in the entire panel.",
      "publication_effect": "retain tooltip"
    },
    {
      "source_model": "claude-fable-5",
      "criterion": "terminology_precision",
      "reported_severity": "minor",
      "location": "Card titles versus lowercase norms; anchors #t1-02-kratko and {#ru-index}",
      "verdict": "supported",
      "evidence": "Both anchor artifacts verified. Short cards carry the Russian-era suffix, for example [Term 1.02] context has anchor {#t1-02-kratko} and the short cards for tokens, tokenization, token ID, embedding, Transformer, sampling, and KV cache follow the same pattern. The English alphabetical index heading is Alphabetical Index of Term Cards {#ru-index}, while the Thematic Index heading is {#en-index}, so the two anchors are effectively inverted legacy names.",
      "publication_effect": "retain tooltip"
    },
    {
      "source_model": "claude-fable-5",
      "criterion": "source_traceability",
      "reported_severity": "minor",
      "location": "Appendix D.5, Sources: [82], [83] for softmax with temperature",
      "verdict": "supported",
      "evidence": "Appendix D.5 Softmax with Temperature gives p_i = exp(z_i / tau) / sum_j exp(z_j / tau) and next_token = argmax_i z_i, and its source line reads Sources: [[82]], [[83]]. No canonical or textbook source is attached to a foundational mathematical definition. Both this evaluator and GPT independently describe [82] as Hugging Face generation-configuration documentation, which is consistent with the bibliography's use of a /transformers/main/ URL for that entry.",
      "publication_effect": "retain tooltip"
    },
    {
      "source_model": "claude-fable-5",
      "criterion": "coverage",
      "reported_severity": "minor",
      "location": "Sections 34 and 38; search fragment Contextualized Late Interaction over BERT",
      "verdict": "partly_supported",
      "evidence": "The quoted fragment is verbatim in the §38 ColBERT card, and §34 does build dense retrieval on independently trained encoders. §7's family list (MLP, CNN, RNN/LSTM/GRU, autoencoder/VAE/GAN, diffusion, GNN, SSM/Mamba, linear attention, Transformer) contains no encoder-only or masked-language-model entry, which is consistent with the claimed prerequisite gap. The absence could not be confirmed exhaustively across all 60 sections and appendices with the tooling available.",
      "publication_effect": "qualify tooltip"
    },
    {
      "source_model": "claude-fable-5",
      "criterion": "practical_usefulness",
      "reported_severity": "minor",
      "location": "Section 37 mini-example, pip install faiss-cpu rank-bm25 sentence-transformers",
      "verdict": "partly_supported",
      "evidence": "The install line is verbatim and carries no version pins. The comparison half of the evidence, that the section 22 tokenizer experiment advises replacing main with a pinned revision, could not be confirmed: §22 is Decoding: Temperature, Top-k, Top-p, and Penalties, and the tokenizer experiment is listed in the Appendix F changelog without a section number. The contrast may be mislocated even though the primary observation holds.",
      "publication_effect": "qualify tooltip"
    },
    {
      "source_model": "claude-fable-5",
      "criterion": "clarity_for_nonspecialists",
      "reported_severity": "minor",
      "location": "Recurring card template; e.g., Term 2.29 First, the stored coefficients ... This shows that a model combines",
      "verdict": "supported",
      "evidence": "Term 2.29 reads exactly: First, the stored coefficients 2 and 1 are substituted into the rule; then only the input changes. Training could find different coefficients ... This shows that a model combines a persistent rule with the data of the current computation. The template recurs in every full card sampled. Converges with the GPT english_quality moderate on the same pattern, differing only in assigned severity.",
      "publication_effect": "retain tooltip"
    },
    {
      "source_model": "claude-fable-5",
      "criterion": "english_quality",
      "reported_severity": "minor",
      "location": "Term 3.34 example, creates one payment of 500 rubles; recurring This shows that cadence",
      "verdict": "not_verifiable",
      "evidence": "The cadence half is confirmed throughout the sampled cards. The currency example could not be checked: Term 3.34 is idempotency, listed in the §51 section term list, and that card was not among the passages read in this session. No contradicting text was found.",
      "publication_effect": "qualify tooltip"
    },
    {
      "source_model": "qwen-3.8-max-preview-web",
      "criterion": "technical_accuracy",
      "reported_severity": "minor",
      "location": "§7, linear attention formula block",
      "verdict": "supported",
      "evidence": "The block reads S_t = S_(t-1) + phi(k_t) v_t^T, z_t = z_(t-1) + phi(k_t), y_t = phi(q_t)^T S_t / (phi(q_t)^T z_t), with no epsilon and no numerical-stability note. The location is §7 as stated, not §19. The contrast drawn with the GRPO formula, which the evaluator says includes an explicit epsilon, was not independently checked in §24/§29.",
      "publication_effect": "retain tooltip"
    },
    {
      "source_model": "qwen-3.8-max-preview-web",
      "criterion": "structure_and_navigation",
      "reported_severity": "minor",
      "location": "Appendix C, Thematic Index",
      "verdict": "supported",
      "evidence": "The Thematic Index entry is [ANN](#gloss-en-006), exactly as quoted, and the surrounding entries follow the same gloss-en-NNN pattern. The index does route to one-line glossary definitions rather than to full term cards. Mitigating context the deduction omits: the index states its own behavior in its lede, The links lead to brief English definitions below, so this is a declared design choice rather than a broken link, and the parallel Alphabetical Index of Term Cards does link to full cards.",
      "publication_effect": "qualify tooltip"
    },
    {
      "source_model": "qwen-3.8-max-preview-web",
      "criterion": "terminology_precision",
      "reported_severity": "minor",
      "location": "§13 and §7, usage of MLP",
      "verdict": "supported",
      "evidence": "Both quotations are verbatim: §7 reads An MLP ([Term 1.17]) appears inside almost every Transformer block, and the table of contents titles §13 MLP and SwiGLU in a Transformer Block. The dual use of the abbreviation for the architecture family and for the Transformer sublayer is real. The severity assigned is proportionate.",
      "publication_effect": "retain tooltip"
    },
    {
      "source_model": "qwen-3.8-max-preview-web",
      "criterion": "source_traceability",
      "reported_severity": "minor",
      "location": "§46 Agent Systems, four-type memory taxonomy and registry attribution",
      "verdict": "partly_supported",
      "evidence": "The §52 registry row does read [[96]], [[97]], [[63]] as claimed, and the four-type taxonomy in §52 (working, episodic, semantic, procedural) carries no inline marker there either. But the §46 registry row lists four sources, [[17]], [[20]], [[21]], [[95]], not only [[17]] and [[95]] as the evidence states, and §46 itself was not read, so the claim that the taxonomy first appears there without markers is unconfirmed.",
      "publication_effect": "qualify tooltip"
    },
    {
      "source_model": "qwen-3.8-max-preview-web",
      "criterion": "english_quality",
      "reported_severity": "minor",
      "location": "Scattered term cards, e.g. Term 1.09 in §1, Term 0.08 in §4",
      "verdict": "unsupported",
      "evidence": "The cited sentence is: This picture shows what must survive the end of a response: the parameters remain in the model file, while the input and intermediate values can be released. It is 27 words, contains no conditional, and resolves in one clause pair. The stated threshold of exceeding 40 words with multiple embedded clauses is not met; the longest sentence anywhere in that card is about 27 words, and the conditional the evidence describes belongs to a different, later sentence. Term 0.08 in §4 was not read, so the second location is untested. This is the one clear evidentiary overstatement found in the panel.",
      "publication_effect": "remove tooltip"
    },
    {
      "source_model": "gpt-5.6-sol",
      "criterion": "structure_and_navigation",
      "reported_severity": "minor",
      "location": "§58 fragment the fundamental §[§1](#p1)-60 and Appendix D fragment Where: §[§3](#p3)-5.",
      "verdict": "supported",
      "evidence": "Both verbatim. §58 reads: This approach allows the market snapshot to be updated without rewriting the fundamental §[§1](#p1)-60. Appendix D.1 reads: Where: §[§3](#p3)-5. Both expose Markdown composition in rendered prose and make only the first endpoint clickable.",
      "publication_effect": "retain tooltip"
    },
    {
      "source_model": "gpt-5.6-sol",
      "criterion": "english_quality",
      "reported_severity": "minor",
      "location": "§58 without rewriting the fundamental §[§1](#p1)-60 and Appendix D Where: §[§3](#p3)-5.",
      "verdict": "supported",
      "evidence": "Same two fragments, verified verbatim. The claim that fundamental lacks a noun in the §58 sentence is correct as written.",
      "publication_effect": "retain tooltip"
    },
    {
      "source_model": "gpt-5.6-sol",
      "criterion": "terminology_precision",
      "reported_severity": "minor",
      "location": "§3 Term 0.11 sentence It is applied between matrix transformations with a bias.",
      "verdict": "supported",
      "evidence": "Verbatim in the nonlinearity card. Bias is indeed not a defining requirement for an activation, and the document later analyses a Llama-style gated MLP whose gate, up, and down projections are bias-free, so the wording conflicts with the artifact's own worked architecture.",
      "publication_effect": "retain tooltip"
    },
    {
      "source_model": "gpt-5.6-sol",
      "criterion": "terminology_precision",
      "reported_severity": "minor",
      "location": "§34 Term 3.09 definition beginning Dense retrieval encodes queries and documents with independent encoders",
      "verdict": "supported",
      "evidence": "The definition reads: Dense retrieval encodes queries and documents with independent encoders as compact vectors and then ranks documents by vector similarity. The card is titled dense retrieval; dual encoder and the section lead likewise bundles the two, so the general method and the dual-encoder implementation are treated as one. Shared-tower variants are not mentioned. Minor severity is proportionate.",
      "publication_effect": "retain tooltip"
    },
    {
      "source_model": "gpt-5.6-sol",
      "criterion": "source_traceability",
      "reported_severity": "minor",
      "location": "Bibliography entries [77] and [82], whose URLs contain blob/main and /transformers/main/",
      "verdict": "supported",
      "evidence": "Entry [77] is Hugging Face Transformers, Llama Implementation, with URL .../transformers/blob/main/src/transformers/models/llama/modeling_llama.py, a mutable branch, and it is cited for implementation claims in §18 and in the Appendix D.12 and D.13 source lines. Entry [76] is Meta, Llama 3.1 8B Official config.json, pinned to commit 13f04ed6f85ef2aa2fd11b960a275c3e31a8069e, exactly the better practice the finding cites.",
      "publication_effect": "retain tooltip"
    },
    {
      "source_model": "gpt-5.6-sol",
      "criterion": "english_quality",
      "reported_severity": "minor",
      "location": "§4 Term 1.65 explanation beginning It is like two navigators that keep a record of recent slopes but account differently for the steady reduction of settings.",
      "verdict": "supported",
      "evidence": "Verbatim. The phrase steady reduction of settings is a non-idiomatic rendering of weight decay, and it sits directly beside the precise technical sentence AdamW applies weight decay as a separate action rather than passing it through the gradient's adaptive scaling, which makes the contrast visible.",
      "publication_effect": "retain tooltip"
    },
    {
      "source_model": "gpt-5.6-sol",
      "criterion": "caveats_and_limitations",
      "reported_severity": "minor",
      "location": "§60 anti-pattern bullet Vector retrieval alone, without a lexical signal or golden set",
      "verdict": "partly_supported",
      "evidence": "The bullet is verbatim in §60.7 and does bundle two independent concerns. But the categorical reading is mitigated elsewhere in the artifact: §33 states that hybrid search rather than a choice between lexical and vector approaches serves as the baseline for enterprise search, and its Where BM25 outperforms embeddings passage gives the identifier-density and rare-term conditions the finding asks for. The bullet is a compressed checklist entry, not an unqualified rule.",
      "publication_effect": "qualify tooltip"
    },
    {
      "source_model": "gpt-5.6-sol",
      "criterion": "clarity_for_nonspecialists",
      "reported_severity": "minor",
      "location": "§3 Term 0.05 example and Term 1.56 example, matrix shapes [128256, 4096] versus [4096, 128256]",
      "verdict": "not_verifiable",
      "evidence": "Neither card was read directly in this session. Related evidence is mixed: Term 1.09 in §1 uses an embedding table of shape [128256, 4096] as a lookup, and §18 writes attention projections in row-vector form as Q = XW_Q, K = XW_K, V = XW_V, so both orientations do appear in the artifact. The specific pairing and the claim that the convention switch is undeclared were not confirmed.",
      "publication_effect": "qualify tooltip"
    }
  ],
  "cross_model_synthesis": {
    "supported_convergences": [
      "Intra-section duplication is the strongest convergence in the panel and is fully verified. Claude Fable 5 calls it moderate under structure_and_navigation and GPT-5.6 Sol raises it under clarity, structure, and english_quality. The verbatim duplicate LoRA formula block in §26, the twice-stated BM25 formula in §33, the doubled Test-time compute and Planning and self-verification headings in §25, and the parallel three-levers and four-levers lists in §26 confirm unmerged narrative and reference passes.",
      "The rigid First ... Then ... This shows that ... term-card cadence is independently reported by Claude Fable 5 (minor, clarity) and GPT-5.6 Sol (moderate, english_quality) and is verified across every sampled full card in a declared 218-card system.",
      "Uneven depth outside the decoder-only Transformer and RAG core is reported by all three deducting models: Qwen on §47 multimodal brevity and §28 lacking a training-memory worked example, Claude Fable 5 on §§24, 29, and 47, and GPT-5.6 Sol on §§7, 19, 47, and 57. §7's one-paragraph-plus-one-card treatment of each non-Transformer family confirms the shared observation.",
      "Section-level rather than claim-level source attribution is flagged by Qwen (§46 memory taxonomy), Claude Fable 5 (§41 comparison table under a single seven-marker block), and GPT-5.6 Sol (Appendix E §32 row mapping an entire operational chapter to Lewis et al. [8]). The §32 registry row is verified as the sparsest major-section row in the registry.",
      "Mutable or non-canonical source URLs are flagged by Claude Fable 5 (Appendix D.5 citing [82] and [83] for a mathematical definition) and GPT-5.6 Sol ([77] and [82] on mutable branches), with entry [76] verified as the pinned-revision counterexample both models cite.",
      "The caveat apparatus is the one criterion where all four models agree at the top of the scale: three tens and one nine, with the stability labels, dated market snapshot with per-entry confirmation status, and the not-included lists after every capacity calculation verified in §17, Appendix D.12, and Appendix D.13."
    ],
    "material_disagreements": [
      "Bibliography size: Claude Fable 5 reports 137 entries, Qwen reports 124 active entries, and GPT-5.6 Sol reports 114. The artifact resolves this: the numbering note records that [102] is unused and that numbering runs through [125], giving 124 used numbered slots, and ten of those slots expand into lettered sub-entries ([54a-b], [56a-b], [59a-b], [62a-b], [64a-b], [66a-b], [67a-b], [69a-b], [70a-c], [121a-d]) for a total of 137. Claude Fable 5 is exactly right, Qwen counted numbered slots only, and GPT's 114 matches nothing in the artifact.",
      "The 2N inference estimate: Claude Fable 5 states in its technical_accuracy summary that the 2N, 6ND, and 20N heuristics carry correct caveats, while GPT-5.6 Sol raises the upper-bound wording as a moderate deduction. GPT is right on the merits: with the document's own C_attn(T) term and Llama 3.1 8B values, decode work at 131,072 positions is roughly 68.7 GFLOP/token against the 16.06 GFLOP/token labelled a rough upper estimate.",
      "Semantic cross-link destinations: GPT-5.6 Sol is the only model to detect that RAG links to §33 (BM25), that API links to §22 (Decoding), and that a reasoning search tree links to §32 (Vector RAG). Five of its six named instances are verified verbatim, and §8's correct RAG link to §32 proves these are errors rather than convention. Gemini scored structure 10 and Qwen scored it 9 while missing this entirely; Qwen's structure deduction addresses a declared index design choice instead.",
      "Structure and navigation overall spans the full observed range, 7 to 10, the widest spread of any criterion. The verified defect inventory (duplicated blocks, wrong link destinations, malformed range fragments, legacy-ordered registry, inverted index anchors) is materially closer to GPT's 7 and Claude Fable 5's 8 than to Gemini's 10.",
      "Clarity for non-specialists: Qwen's 8 rests on over-extended analogy paragraphs, GPT's 8 on repetition and an undeclared matrix convention, and Claude Fable 5's 9 on the opposite reading that the cards show outstanding first-use discipline. Both the over-length (Term 0.14 at about 127 words) and the discipline (every term introduced at first use in the sampled sections) are verifiable, so this is a genuine weighting difference rather than a factual conflict."
    ],
    "outliers": [
      "Gemini 3.6 Flash is the clear outlier: all ten scores at 10, zero deductions, an empty improvements array, and a 3,904-byte response against 12,709 for Qwen, 16,666 for Claude Fable 5, and 26,520 for GPT-5.6 Sol. Its summaries assert that structural integrity is exemplary, that source traceability is fully traceable with a complete claim registry, and that the English is flawless. This meta-audit verified concrete counterexamples to each: four wrong semantic cross-link destinations, an Appendix E row mapping the whole of §32 to a single source, and the malformed §[§1](#p1)-60 and Where: §[§3](#p3)-5. fragments. The run is retained because terseness and generosity are not exclusion grounds under the frozen rules, but it contributes 24.66 percent of panel weight while providing no localized evidence, and its column should be marked as non-discriminating.",
      "GPT-5.6 Sol is the opposite-direction outlier, the strictest scorer in every criterion and the sole 7 in two of them. Its located quotations are the most exact in the panel, but three of its twelve moderate deductions are only partly supported (the PagedAttention grouping, the feedforward-network definition, and the linear-attention and SSM depth claim, the last contradicted by the state-space update actually present in §7), and its source_traceability summary miscounts the bibliography. Its self-reported confidence is medium on coverage, technical_depth, and english_quality, which correlates with where its findings verified least cleanly.",
      "Qwen 3.8 Max Preview is the only model whose evidence string failed verification outright: the sentence it cites as exceeding 40 words with multiple embedded clauses is 27 words with no conditional. One clear overstatement in eleven deductions is not a systematic pattern, and its other locations verified accurately, but the affected tooltip should be removed rather than qualified.",
      "Claude Fable 5 shows the highest location precision in the panel (Appendix E ordering, the {#ru-index} anchor, the duplicated LoRA block, and the 137-entry bibliography count all exact) while carrying the panel's only supervisor-contract failure and the lowest schema compliance at 0.8. Precision of findings and envelope compliance are independent here, and the calibration weight already accounts for the schema behavior."
    ]
  },
  "publication_gate": {
    "status": "pass_with_disclosures",
    "blocking_issues": [],
    "required_disclosures": [
      "DeepSeek V4-Pro shows N/A in all ten cells with zero effective weight. The cause is a provider context limit on the free web surface, which rejected the complete frozen packet as 78 percent over its accepted limit before any evaluation; no response was generated. This is not a quality assessment and must never be rendered as a score or a blank.",
      "Claude Fable 5: the response envelope printed EFFORT: high although the invocation receipt selected max, so supervisor_contract_status is failed_envelope_only. The embedded assessment JSON validates independently, the artifact and input hashes match, and no score was changed; no rerun was made. Normalization was extractable_with_extra_text at 0.8 schema compliance, already reflected in the frozen calibration weight of 0.989061 and not penalized a second time.",
      "GPT-5.6 Sol responded in a complete alternative audit-report JSON schema and was converted by the published deterministic adapter alternative-document-report-to-assessment-v1, which copied all ten scores unchanged. The adapter maps deduction.evidence from both finding and evidence, so every GPT evidence field is a duplicate of its finding text and must not be presented in a tooltip as an independent quotation from the document; the model's location fields do contain verbatim quotations and were verified as such.",
      "GPT-5.6 Sol: the normalized result records _validation.raw_response_sha256 as 867e82ec, which is the adapter output hash, while the raw response hash is 1e6c7cd9. Both are retained, so the chain is auditable, but the field label should be corrected or annotated in the published package.",
      "Gemini 3.6 Flash is disclosed as a non-discriminating outlier: shortest response, all ten scores at 10, no deductions, and no improvement suggestions, against verified reproducible defects in the same artifact. Its identity rests on the web UI label 3.6 Flash with no exposed API identifier, its normalized model_id is null, and its execution record uses run_key gemini-3.6-flash-web while the manifest and aggregate use gemini-3.6-flash; the naming should be reconciled before publication.",
      "Qwen 3.8 Max Preview: clipboard capture replaced section-sign glyphs with U+FFFD in several location strings, and the run is a single precommitted retry accepted on schema validation regardless of score, with the first attempt retained. Its english_quality minor deduction on Term 1.09 is unsupported and that tooltip should be removed.",
      "Column ordering is by frozen calibration score, ascending, and is local to this assessment. It must be labelled as not a ranking of general model intelligence, per the ordering rule in models.json and the methodology.",
      "Weight provenance should be shown: raw calibration scores 0.961111 (Gemini), 0.977778 (Qwen and DeepSeek), 0.964444 (Claude Fable 5), and 0.994444 (GPT-5.6 Sol), each divided by the five-model eligible-panel mean of 0.975111, none reaching the [0.75, 1.25] clip, no vendor exceeding the 35 percent cap (maximum 25.51 percent), and DeepSeek renormalized to zero for the document phase only.",
      "The evaluators disagree on the size of the bibliography (114, 124, and 137). The artifact contains 137 entries across 124 used numbered slots, with [102] documented as unused and numbering running through [125]. Any published figure should use 137 and note the lettered sub-entries.",
      "The strongest cross-model convergences, verified independently here against the immutable document, should be surfaced near the table: verbatim intra-section duplication, wrong semantic cross-link destinations, section-level rather than claim-level source attribution, and the two malformed section-range fragments."
    ]
  },
  "summary": "Arithmetic passes without a single discrepancy. Effective weights renormalize the four frozen calibration weights over the included panel to a sum of exactly 1.0 with DeepSeek at zero; all ten criterion consensus values and the 8.93 overall reproduce to two decimals on both unrounded and rounded inputs, the medians and observed ranges are correct, each model's self-computed overall matches the rubric weights (10.0, 8.93, 8.97, 7.85), and every raw calibration score reproduces from the published 40/25/20/15 formula. Eligibility is correctly handled for all five calibrated candidates: four completed runs retained, DeepSeek excluded as a technical failure with N/A preserved rather than converted into a quality score. All fourteen moderate deductions from Qwen, Claude Fable 5, and GPT-5.6 Sol were checked against the artifact, along with eighteen minor ones. Seven moderates verified as supported, including GPT's repeated wrong cross-link destinations (five of six instances verbatim, with §8's correct RAG link proving they are errors), the §51 guard that omits the invariants its own state table describes, the Appendix E row mapping all of §32 to Lewis et al. [8], the AdamW claim resting on the Adam paper [75], and Claude Fable 5's duplication finding confirmed in §§25, 26, and 33. Six moderates are partly supported, generally because the evaluator's evidence omitted mitigating text already present in the artifact. One minor deduction, Qwen's 40-word sentence claim on Term 1.09, is unsupported: the cited sentence is 27 words with no conditional, and that tooltip should be removed. No invented location was found in any moderate deduction. The Fable service-envelope mismatch and the GPT deterministic contract adapter are both disclosable without touching any score, and I add two provenance items the packet did not flag: GPT's adapter duplicates finding text into every evidence field, and GPT's normalized result labels the adapter output hash as the raw-response hash. Gemini's all-ten column stands as the panel's material anomaly, contradicted by at least five reproducible defects verified here, but under the frozen decision rules it is disclosed as an outlier rather than excluded. The assessment is publishable with the disclosures listed above."
}
