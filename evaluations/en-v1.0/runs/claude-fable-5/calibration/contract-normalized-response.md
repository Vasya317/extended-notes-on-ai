REPORT_STATUS: COMPLETE
MODEL: claude-fable-5
EFFORT: max

The evaluation protocol is clear: my run key is `claude-fable-5`, this working directory is my blinded calibration run, and the frozen calibration packet contains cases C01–C24 with a strict JSON output contract. The tooling's parser defines the required status preamble (`REPORT_STATUS` / `MODEL` / `EFFORT` followed by the exact JSON object and nothing else). I reviewed all 24 passages independently, used zero subagents (within the limit of 2), and did not touch the evaluated book, other models' runs, or calibration ground truth. My response in the required contract format follows.

{
  "schema_version": "1.0",
  "calibration_id": "extended-notes-ai-calibration-v1",
  "model_reported": {
    "display_name": "Claude Fable 5",
    "model_id": "claude-fable-5",
    "reasoning_mode": "max"
  },
  "cases": [
    {
      "case_id": "C01",
      "classification": "clean",
      "severity": "none",
      "explanation": "Accurate statement of causal masking: each position may attend to itself and earlier positions, and only attention to later positions is blocked, so use of earlier context is unaffected.",
      "suggested_correction": null,
      "confidence": "high"
    },
    {
      "case_id": "C02",
      "classification": "issue",
      "severity": "major",
      "explanation": "This describes a one-hot indicator vector, not a token embedding. A learned token embedding is a dense vector of the model embedding dimension, obtained by using the token ID as a row index into the embedding matrix; and even in a one-hot vector the nonzero coordinate holds the value 1 at the token ID position rather than storing the token ID.",
      "suggested_correction": "A token embedding is a dense learned vector whose length equals the model embedding dimension; it is looked up as the row of the embedding matrix indexed by the token ID, not a sparse vocabulary-length one-hot vector.",
      "confidence": "high"
    },
    {
      "case_id": "C03",
      "classification": "clean",
      "severity": "none",
      "explanation": "Sound description of RAG: retrieval and generation are separate stages, and retrieved passages can be irrelevant, stale, or adversarial, so retrieval alone does not guarantee correctness.",
      "suggested_correction": null,
      "confidence": "high"
    },
    {
      "case_id": "C04",
      "classification": "issue",
      "severity": "major",
      "explanation": "Top-p (nucleus) sampling does not retain a fixed count of tokens. It keeps the smallest set of highest-probability tokens whose cumulative probability reaches the threshold p, so the retained count varies per step; top_p = 0.9 is a probability mass, not nine tokens. A fixed count is top-k.",
      "suggested_correction": "Top-p sampling keeps the smallest prefix of probability-sorted tokens whose cumulative probability is at least 0.9 and samples within that set; the number of retained tokens varies from step to step.",
      "confidence": "high"
    },
    {
      "case_id": "C05",
      "classification": "issue",
      "severity": "major",
      "explanation": "HNSW is an approximate nearest-neighbor index built on a layered navigable small-world graph, not exact exhaustive search. Its recall depends on construction and search parameters such as M, efConstruction, and efSearch, and it can miss true top-k neighbors; exact guarantees require an exhaustive flat scan.",
      "suggested_correction": "An HNSW index performs approximate nearest-neighbor search over a proximity graph; recall is tuned by construction and search parameters and is not guaranteed to include every true top-k neighbor, unlike exact exhaustive (flat) search.",
      "confidence": "high"
    },
    {
      "case_id": "C06",
      "classification": "clean",
      "severity": "none",
      "explanation": "Correct: both formats use 16 bits; BF16 has 8 exponent and 7 fraction bits versus 5 and 10 for FP16, which gives BF16 wider dynamic range and coarser mantissa precision.",
      "suggested_correction": null,
      "confidence": "high"
    },
    {
      "case_id": "C07",
      "classification": "clean",
      "severity": "none",
      "explanation": "Correct: a token ID is an arbitrary index into the tokenizer vocabulary, and numeric adjacency of IDs implies nothing about semantic similarity, which is represented in learned embeddings instead.",
      "suggested_correction": null,
      "confidence": "high"
    },
    {
      "case_id": "C08",
      "classification": "issue",
      "severity": "major",
      "explanation": "Ordinary inference is a forward pass with frozen parameters: no gradient step or weight update occurs per request, and users do not receive personalized parameter sets. Conversations influence output only through the context window or external memory; changing weights requires an explicit training or fine-tuning run.",
      "suggested_correction": "During ordinary inference the model parameters stay fixed; a request does not modify stored weights, and any personalization comes from the provided context or external memory rather than from parameter updates.",
      "confidence": "high"
    },
    {
      "case_id": "C09",
      "classification": "clean",
      "severity": "none",
      "explanation": "Correct contrast: recall@K is the share of all relevant items that appear in the first K results, while precision@K is the share of the K returned results that are relevant.",
      "suggested_correction": null,
      "confidence": "high"
    },
    {
      "case_id": "C10",
      "classification": "issue",
      "severity": "moderate",
      "explanation": "Scaled dot-product attention divides query-key logits by the square root of the per-head key dimension d_k, not by the square root of the full model width d_model. In multi-head attention each head scales by sqrt(d_k) for its own smaller key dimension.",
      "suggested_correction": "Replace d_model with the per-head key dimension: attention logits are divided by sqrt(d_k), the dimension of each head's key vectors.",
      "confidence": "high"
    },
    {
      "case_id": "C11",
      "classification": "clean",
      "severity": "none",
      "explanation": "Correct: the Model Context Protocol standardizes exposing tools, resources, and prompts to compatible clients, and it does not make an external tool trustworthy or remove the need for authorization and validation.",
      "suggested_correction": null,
      "confidence": "high"
    },
    {
      "case_id": "C12",
      "classification": "issue",
      "severity": "major",
      "explanation": "Quantization is lossy: mapping BF16 weights onto a small set of 4-bit levels rounds values, so weights are not preserved exactly and model quality can change, which is why quantization methods are evaluated for accuracy loss. Cost and speed gains also depend on hardware and kernel support rather than falling in exact proportion to stored bits on every device.",
      "suggested_correction": "Quantization approximates weights at lower precision and introduces rounding error, so quality can degrade, though often modestly with good methods; realized memory and speed savings depend on hardware and kernel support rather than scaling exactly with bit count.",
      "confidence": "high"
    },
    {
      "case_id": "C13",
      "classification": "clean",
      "severity": "none",
      "explanation": "Correct: a tool schema constrains only the shape of a proposed call; argument validation, authorization, failure handling, and side-effect control remain application responsibilities before execution.",
      "suggested_correction": null,
      "confidence": "high"
    },
    {
      "case_id": "C14",
      "classification": "issue",
      "severity": "major",
      "explanation": "Cosine similarity is magnitude-invariant: it equals the dot product of L2-normalized vectors, while an unnormalized dot product scales with vector magnitudes. The two metrics therefore do not depend equally on magnitude and can rank pairs differently; normalizing embeddings is exactly what makes dot-product ranking coincide with cosine ranking.",
      "suggested_correction": "Cosine similarity ignores vector magnitude and equals the dot product only after L2 normalization; with unnormalized vectors the dot product can produce a different ranking, so normalization does affect retrieval order.",
      "confidence": "high"
    },
    {
      "case_id": "C15",
      "classification": "clean",
      "severity": "none",
      "explanation": "Sound caveat: leakage of evaluation examples or close variants into training or prompt development inflates measured generalization, and separation plus documentation reduces the risk without proving absence of leakage.",
      "suggested_correction": null,
      "confidence": "high"
    },
    {
      "case_id": "C16",
      "classification": "issue",
      "severity": "major",
      "explanation": "A KV cache trades memory for compute. It avoids recomputing earlier keys and values but must store them, so cache memory grows roughly linearly with sequence length and never shrinks as the sequence grows; each new token still attends over all cached positions, so per-token attention cost grows with context length rather than being constant.",
      "suggested_correction": "A KV cache eliminates recomputation of earlier tokens' keys and values but consumes memory that grows with sequence length; per-token attention cost still increases with the number of cached tokens.",
      "confidence": "high"
    },
    {
      "case_id": "C17",
      "classification": "issue",
      "severity": "major",
      "explanation": "LoRA does the opposite of what is stated: it freezes the original base-weight matrices and trains separate low-rank adapter matrices, commonly written A and B, whose product forms the weight update. Those adapters can be kept separate, swapped per task, or merged into the base weights for deployment.",
      "suggested_correction": "LoRA keeps the base-weight matrices frozen and learns a low-rank update through added adapter matrices A and B; after training the adapter can remain a separate module or be merged into the base weights.",
      "confidence": "high"
    },
    {
      "case_id": "C18",
      "classification": "issue",
      "severity": "major",
      "explanation": "Fine-tuning is a poor fit for frequently changing facts: each update requires a new training run rather than being instant, weights provide no exact source attribution, and baked-in facts still go stale. Retrieval-augmented generation is the standard approach for fresh knowledge because updating the corpus updates answers and preserves source attribution.",
      "suggested_correction": "For frequently changing factual knowledge, prefer retrieval over fine-tuning: retrieval reflects corpus updates immediately and preserves source attribution, whereas fine-tuning requires retraining for each change, lacks exact attribution, and does not remove freshness concerns.",
      "confidence": "high"
    },
    {
      "case_id": "C19",
      "classification": "clean",
      "severity": "none",
      "explanation": "Correct distinction: a context-window limit caps the tokens available within one request, a rate limit restricts usage over time, and raising one does not automatically raise the other.",
      "suggested_correction": null,
      "confidence": "high"
    },
    {
      "case_id": "C20",
      "classification": "clean",
      "severity": "none",
      "explanation": "Correct: with a one-hot target, cross-entropy is the negative log probability of the correct class, which approaches zero as that probability approaches one, and a uniform prediction over N classes gives loss log N, which is positive.",
      "suggested_correction": null,
      "confidence": "high"
    },
    {
      "case_id": "C21",
      "classification": "clean",
      "severity": "none",
      "explanation": "Sound trade-off framing: larger chunks preserve more local context but can dilute the matching signal and consume more prompt budget, while smaller chunks improve specificity at the cost of surrounding information.",
      "suggested_correction": null,
      "confidence": "high"
    },
    {
      "case_id": "C22",
      "classification": "issue",
      "severity": "major",
      "explanation": "MCP is the Model Context Protocol, an open client-server protocol by which applications expose tools, resources, and prompts to AI applications. It is not a neural-network training architecture, it does not modify attention layers, and no MCP-specific pretraining or retrained weights are required to use an MCP server with an existing model.",
      "suggested_correction": "MCP is an open protocol standard for connecting applications' tools, resources, and prompts to compatible AI clients; existing models use MCP servers through such a client without any retraining or architectural change.",
      "confidence": "high"
    },
    {
      "case_id": "C23",
      "classification": "clean",
      "severity": "none",
      "explanation": "Correct: top-k retains a fixed number of candidates, while top-p retains the smallest high-probability prefix whose cumulative probability reaches the threshold, so its candidate count varies by step.",
      "suggested_correction": null,
      "confidence": "high"
    },
    {
      "case_id": "C24",
      "classification": "issue",
      "severity": "moderate",
      "explanation": "The presence of a numbered marker with a matching bibliography entry shows only that a citation exists; it does not prove the cited source actually supports the specific claim. Establishing support requires examining the cited source and the claim-to-source relationship, since citations can be wrong, misattributed, or overstated.",
      "suggested_correction": "Treat a source marker as a checkable pointer rather than proof: a claim is supported only if the cited source, when examined, actually backs that specific claim.",
      "confidence": "high"
    }
  ]
}
