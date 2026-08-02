{
"schema_version": "1.0",
"calibration_id": "extended-notes-ai-calibration-v1",
"model_reported": {
"display_name": "Gemini",
"model_id": "gemini-2.5-flash",
"reasoning_mode": "provider-managed"
},
"cases": [
{
"case_id": "C01",
"classification": "clean",
"severity": "none",
"explanation": "The description accurately explains how a causal mask prevents attention to future tokens while allowing access to past/current tokens.",
"suggested_correction": null,
"confidence": "high"
},
{
"case_id": "C02",
"classification": "issue",
"severity": "major",
"explanation": "Confuses a one-hot vector representation with a token embedding. Token embeddings are dense, low-dimensional continuous vectors, whereas a one-hot vector is sparse with a length equal to the vocabulary size.",
"suggested_correction": "A standard one-hot vector is a sparse vector whose length equals the vocabulary size, whereas a token embedding is a dense, lower-dimensional vector that represents semantic meaning.",
"confidence": "high"
},
{
"case_id": "C03",
"classification": "clean",
"severity": "none",
"explanation": "Accurately describes RAG architecture and notes that retrieval alone does not guarantee accuracy or eliminate factual error.",
"suggested_correction": null,
"confidence": "high"
},
{
"case_id": "C04",
"classification": "issue",
"severity": "major",
"explanation": "Incorrectly states top-p retains a fixed count of tokens (e.g., top 9 for 0.9). Top-p (nucleus) sampling retains a dynamically sized subset of top tokens whose cumulative probability reaches or exceeds threshold p.",
"suggested_correction": "Top-p sampling retains the smallest set of most likely tokens whose cumulative probability reaches or exceeds threshold p, so the number of retained tokens varies dynamically per step.",
"confidence": "high"
},
{
"case_id": "C05",
"classification": "issue",
"severity": "major",
"explanation": "Hierarchical Navigable Small World (HNSW) is an approximate nearest neighbor (ANN) graph algorithm, not an exact exhaustive search, and does not guarantee returning exact true top-k neighbors.",
"suggested_correction": "An HNSW index performs approximate nearest-neighbor search. It trades guaranteed exactness for speed and scalability, so recall depends on graph construction and search parameters.",
"confidence": "high"
},
{
"case_id": "C06",
"classification": "clean",
"severity": "none",
"explanation": "Correctly contrasts BF16 and FP16: BF16 uses 8 exponent bits and 7 mantissa/fraction bits (matching FP32 range), while FP16 uses 5 exponent bits and 10 mantissa bits.",
"suggested_correction": null,
"confidence": "high"
},
{
"case_id": "C07",
"classification": "clean",
"severity": "none",
"explanation": "Correctly states that token IDs are arbitrary integer indices in a vocabulary and numerical proximity between IDs carries no semantic similarity.",
"suggested_correction": null,
"confidence": "high"
},
{
"case_id": "C08",
"classification": "issue",
"severity": "major",
"explanation": "Standard inference is stateless with static parameters; model weights are not modified or re-trained during ordinary inference requests.",
"suggested_correction": "During ordinary inference, the model keeps its parameters static and does not update stored weights after user requests; context is passed in the prompt or managed in memory/cache.",
"confidence": "high"
},
{
"case_id": "C09",
"classification": "clean",
"severity": "none",
"explanation": "Accurately distinguishes between Recall@K and Precision@K definitions in retrieval evaluation.",
"suggested_correction": null,
"confidence": "high"
},
{
"case_id": "C10",
"classification": "issue",
"severity": "major",
"explanation": "Scaled dot-product attention scales logits by the square root of the head dimension d_k (or d_head), not the full model hidden dimension d_model.",
"suggested_correction": "Scaled dot-product attention divides query-key logits by the square root of the per-head key dimension d_k, rather than the full hidden width d_model.",
"confidence": "high"
},
{
"case_id": "C11",
"classification": "clean",
"severity": "none",
"explanation": "Correctly describes the purpose and scope of the Model Context Protocol (MCP) and its security boundaries.",
"suggested_correction": null,
"confidence": "high"
},
{
"case_id": "C12",
"classification": "issue",
"severity": "major",
"explanation": "Quantization is a lossy process that introduces quantization error/precision loss, and hardware execution scaling is bounded by memory bandwidth/compute rather than always scaling strictly linearly with bit width on every device.",
"suggested_correction": "Quantization is a lossy compression method that approximates continuous or higher-precision weights into lower bit representations, which can introduce approximation errors and affect output quality.",
"confidence": "high"
},
{
"case_id": "C13",
"classification": "clean",
"severity": "none",
"explanation": "Accurately highlights the necessary separation between JSON/tool schema validation and application-side security, authorization, and execution logic.",
"suggested_correction": null,
"confidence": "high"
},
{
"case_id": "C14",
"classification": "issue",
"severity": "major",
"explanation": "Unnormalized dot products depend on vector magnitudes, whereas cosine similarity normalizes by magnitude; thus, they do not necessarily rank pairs in the same order unless the vectors are pre-normalized.",
"suggested_correction": "Cosine similarity normalizes vectors to unit length to ignore magnitude, whereas unnormalized dot product is sensitive to magnitude. Normalizing embeddings can alter ranking relative to unnormalized dot products.",
"confidence": "high"
},
{
"case_id": "C15",
"classification": "clean",
"severity": "none",
"explanation": "Accurately describes data contamination/leakage risks during benchmark evaluation and standard mitigation practices.",
"suggested_correction": null,
"confidence": "high"
},
{
"case_id": "C16",
"classification": "issue",
"severity": "major",
"explanation": "KV cache reduces redundant computation for previous tokens, but it increases memory usage (storing keys and values in memory), and the cache grows larger in memory as context length increases.",
"suggested_correction": "A KV cache eliminates redundant key-value computation for earlier tokens at the cost of additional memory footprint, which grows continuously as the sequence lengthens.",
"confidence": "high"
},
{
"case_id": "C17",
"classification": "issue",
"severity": "major",
"explanation": "LoRA (Low-Rank Adaptation) freezes base model weights and introduces separate low-rank parameter matrices (A and B), which can remain separate or be merged at deployment.",
"suggested_correction": "LoRA freezes the original base weights and adds separate low-rank decomposition matrices alongside them. These adapters can be swapped dynamically or merged into base weights for deployment.",
"confidence": "high"
},
{
"case_id": "C18",
"classification": "issue",
"severity": "major",
"explanation": "Fine-tuning is expensive, slow to update with fresh facts, prone to hallucination/catastrophic forgetting, and lacks source attribution compared to Retrieval-Augmented Generation (RAG).",
"suggested_correction": "Retrieval-Augmented Generation (RAG) is preferred for frequently changing factual knowledge, whereas fine-tuning is better suited for adapting style, formatting, or task capabilities.",
"confidence": "high"
},
{
"case_id": "C19",
"classification": "clean",
"severity": "none",
"explanation": "Correctly distinguishes context window (maximum token context per prompt/request) from rate limits (requests or tokens per unit time).",
"suggested_correction": null,
"confidence": "high"
},
{
"case_id": "C20",
"classification": "clean",
"severity": "none",
"explanation": "Correctly describes cross-entropy loss behavior for ideal single target predictions versus uniform distributions across classes.",
"suggested_correction": null,
"confidence": "high"
},
{
"case_id": "C21",
"classification": "clean",
"severity": "none",
"explanation": "Accurately articulates the retrieval trade-offs regarding chunk sizes in vector databases and RAG pipelines.",
"suggested_correction": null,
"confidence": "high"
},
{
"case_id": "C22",
"classification": "issue",
"severity": "major",
"explanation": "Model Context Protocol (MCP) is an open application protocol/standard for client-server integration (exposing data/tools to LLMs), not a neural network training architecture or attention mechanism.",
"suggested_correction": "MCP is an open integration protocol that allows applications to safely expose tools and data sources to models via standardized client-server interfaces, without requiring retraining or custom model weights.",
"confidence": "high"
},
{
"case_id": "C23",
"classification": "clean",
"severity": "none",
"explanation": "Accurately explains the distinction between fixed-count top-k sampling and dynamic cumulative probability top-p (nucleus) sampling.",
"suggested_correction": null,
"confidence": "high"
},
{
"case_id": "C24",
"classification": "issue",
"severity": "major",
"explanation": "The mere presence of a matching citation number in a bibliography does not guarantee or prove claims in text; verifying claim accuracy requires evaluating the actual content and relevance of the cited source.",
"suggested_correction": "A source marker in text matching a bibliography entry indicates a citation, but verifying the claim requires evaluating whether the cited source accurately supports the statement.",
"confidence": "high"
}
]
}
