{
"schema_version": "1.0",
"calibration_id": "extended-notes-ai-calibration-v1",
"model_reported": {
"display_name": "Qwen3.8",
"model_id": null,
"reasoning_mode": "provider-managed"
},
"cases": [
{
"case_id": "C01",
"classification": "clean",
"severity": "none",
"explanation": "The passage correctly states that a causal mask blocks attention to later positions while still permitting attention to earlier tokens in the context.",
"suggested_correction": null,
"confidence": "high"
},
{
"case_id": "C02",
"classification": "issue",
"severity": "major",
"explanation": "The passage describes a one-hot encoding, not a token embedding. A token embedding is a dense, learned continuous vector of dimension d_model (e.g., 768 or 4096), not a sparse vector of vocabulary length with a single nonzero coordinate equal to the token ID.",
"suggested_correction": "Replace with: A token embedding is a dense, learned vector of fixed dimensionality (e.g., 768 or 4096). Each token ID indexes a row of the embedding matrix, yielding a continuous vector whose coordinates are all generally nonzero and encode semantic and syntactic information.",
"confidence": "high"
},
{
"case_id": "C03",
"classification": "clean",
"severity": "none",
"explanation": "The passage accurately describes RAG's separation of retrieval and generation and correctly notes that retrieval alone does not guarantee answer correctness.",
"suggested_correction": null,
"confidence": "high"
},
{
"case_id": "C04",
"classification": "issue",
"severity": "major",
"explanation": "Top-p (nucleus) sampling does not retain exactly p tokens. It retains the smallest set of highest-probability tokens whose cumulative probability mass reaches or exceeds p. The example incorrectly equates top_p = 0.9 with keeping nine tokens, confusing top-p with top-k.",
"suggested_correction": "Replace with: Top-p sampling retains the smallest set of highest-probability tokens whose cumulative probability reaches the threshold p. For example, top_p = 0.9 keeps as many tokens as needed until their summed probability is at least 0.9; the count varies by distribution.",
"confidence": "high"
},
{
"case_id": "C05",
"classification": "issue",
"severity": "major",
"explanation": "HNSW is an approximate nearest-neighbor (ANN) index, not an exact exhaustive search. It uses a multi-layer navigable graph to find neighbors heuristically and does not guarantee returning all true top-k neighbors; recall depends on construction and search parameters such as ef_construction and ef_search.",
"suggested_correction": "Replace with: An HNSW index performs approximate nearest-neighbor search using a hierarchical navigable graph. It trades exactness for speed, and the recall of true top-k neighbors depends on construction and search parameters such as ef_construction and ef_search.",
"confidence": "high"
},
{
"case_id": "C06",
"classification": "clean",
"severity": "none",
"explanation": "The passage correctly states that BF16 allocates more bits to the exponent (8 vs 5) and fewer to the mantissa (7 vs 10) compared to FP16, yielding wider range but lower precision.",
"suggested_correction": null,
"confidence": "high"
},
{
"case_id": "C07",
"classification": "clean",
"severity": "none",
"explanation": "The passage correctly notes that token IDs are arbitrary vocabulary indices and that numeric proximity of IDs carries no semantic implication.",
"suggested_correction": null,
"confidence": "high"
},
{
"case_id": "C08",
"classification": "issue",
"severity": "major",
"explanation": "During ordinary inference the model's parameters are frozen; they are not updated after user requests. There is no per-user personalization of the weight set. Conversations may be stored for logging but do not alter the model's stored parameters.",
"suggested_correction": "Replace with: During ordinary inference, the model's stored parameters remain frozen; they are not updated by user requests. Each request is processed independently using the same fixed weights, and no per-user personalization of the parameter set occurs.",
"confidence": "high"
},
{
"case_id": "C09",
"classification": "clean",
"severity": "none",
"explanation": "The passage correctly distinguishes recall@K (fraction of all relevant items found in the top K) from precision@K (fraction of the top K results that are relevant).",
"suggested_correction": null,
"confidence": "high"
},
{
"case_id": "C10",
"classification": "issue",
"severity": "major",
"explanation": "Scaled dot-product attention divides by the square root of the per-head key dimension d_k, not by the square root of the full model hidden width d_model. In multi-head attention d_k = d_model / h, which is typically much smaller.",
"suggested_correction": "Replace 'the model's full hidden width d_model' with 'the per-head key dimension d_k'. The corrected sentence: Scaled dot-product attention divides query-key logits by the square root of the per-head key dimension d_k, which in multi-head attention equals d_model divided by the number of heads.",
"confidence": "high"
},
{
"case_id": "C11",
"classification": "clean",
"severity": "none",
"explanation": "The passage accurately describes MCP as a protocol for exposing tools, resources, and prompts, and correctly notes it does not confer trustworthiness or remove the need for authorization.",
"suggested_correction": null,
"confidence": "high"
},
{
"case_id": "C12",
"classification": "issue",
"severity": "major",
"explanation": "Quantization from BF16 to 4 bits is lossy; it cannot preserve every value exactly because the representable set shrinks dramatically. Model quality typically degrades to some degree. Additionally, inference cost does not scale in exact proportion to stored bits on every device due to memory-bandwidth, kernel, and hardware-specific factors.",
"suggested_correction": "Replace with: Quantization from BF16 to four bits is lossy: many distinct original values must be mapped to the same quantized level, so model quality can degrade. Inference cost generally decreases but not in exact proportion to stored bits, as it also depends on memory bandwidth, kernel efficiency, and hardware support.",
"confidence": "high"
},
{
"case_id": "C13",
"classification": "clean",
"severity": "none",
"explanation": "The passage correctly states that tool schemas constrain call shape but do not replace runtime validation, authorization, failure handling, or side-effect control.",
"suggested_correction": null,
"confidence": "high"
},
{
"case_id": "C14",
"classification": "issue",
"severity": "major",
"explanation": "Cosine similarity divides the dot product by the product of vector magnitudes, making it magnitude-invariant, while the unnormalized dot product is magnitude-dependent. They do not in general rank pairs in the same order. Normalizing embeddings changes dot-product rankings (making dot product equivalent to cosine similarity), so normalization can and does affect retrieval ranking under dot-product scoring.",
"suggested_correction": "Replace with: Cosine similarity normalizes by vector magnitudes and is therefore magnitude-invariant, whereas an unnormalized dot product is magnitude-dependent. The two metrics can rank pairs differently. Normalizing embeddings before a dot-product search makes it equivalent to cosine similarity and can change retrieval rankings relative to unnormalized dot product.",
"confidence": "high"
},
{
"case_id": "C15",
"classification": "clean",
"severity": "none",
"explanation": "The passage accurately describes how data leakage can inflate evaluation results and correctly notes that separation and documentation reduce but do not eliminate the risk.",
"suggested_correction": null,
"confidence": "high"
},
{
"case_id": "C16",
"classification": "issue",
"severity": "major",
"explanation": "The KV cache eliminates redundant recomputation of keys and values for earlier tokens, but it increases memory use because all previous K and V vectors must be stored. The cache grows larger (not smaller) as the sequence lengthens, and attention cost per new token grows linearly with sequence length because the new query must attend to every cached position.",
"suggested_correction": "Replace with: A KV cache eliminates redundant recomputation of keys and values for earlier tokens, but it increases memory use because all prior K and V vectors must be stored. The cache grows as the sequence lengthens, and each new token's attention cost grows linearly with sequence length since it must attend to every cached position.",
"confidence": "high"
},
{
"case_id": "C17",
"classification": "issue",
"severity": "major",
"explanation": "LoRA freezes the original base-weight matrices and introduces separate low-rank adapter matrices (typically A and B, where the update is BA) that are trained. These adapters can be kept separate at inference or algebraically merged into the base weights for deployment.",
"suggested_correction": "Replace with: LoRA freezes the original base-weight matrices and introduces separate low-rank adapter matrices (A and B) whose product BA approximates the weight update. These adapters can be kept separate at inference or merged into the base weights for deployment.",
"confidence": "high"
},
{
"case_id": "C18",
"classification": "issue",
"severity": "major",
"explanation": "Fine-tuning is not the preferred method for frequently changing factual knowledge. It is costly, slow to retrain, does not inherently preserve exact source attribution, and does not remove the need for freshness checks. Retrieval-augmented generation is generally preferred for rapidly updating factual content.",
"suggested_correction": "Replace with: Retrieval-augmented generation is generally preferred for injecting frequently changing factual knowledge because it allows source updates without retraining, preserves source attribution, and supports freshness checks. Fine-tuning is costly, slow to update, and does not inherently track provenance.",
"confidence": "high"
},
{
"case_id": "C19",
"classification": "clean",
"severity": "none",
"explanation": "The passage correctly distinguishes a context-window limit (tokens per request) from a rate limit (usage over time) and notes they are independent constraints.",
"suggested_correction": null,
"confidence": "high"
},
{
"case_id": "C20",
"classification": "clean",
"severity": "none",
"explanation": "The passage correctly states that cross-entropy with a one-hot target approaches zero as the correct-class probability approaches one, and that a uniform prediction yields positive loss (log N).",
"suggested_correction": null,
"confidence": "high"
},
{
"case_id": "C21",
"classification": "clean",
"severity": "none",
"explanation": "The passage accurately describes the chunk-size trade-off in retrieval: larger chunks preserve context but dilute signal and consume prompt budget, while smaller chunks improve specificity at the cost of surrounding context.",
"suggested_correction": null,
"confidence": "high"
},
{
"case_id": "C22",
"classification": "issue",
"severity": "major",
"explanation": "MCP (Model Context Protocol) is not a neural-network training architecture and does not modify attention layers. It is a protocol/standard that defines how applications expose tools, resources, and prompts to AI clients. No model retraining or MCP-specific weights are required to use an MCP server.",
"suggested_correction": "Replace with: MCP (Model Context Protocol) is a protocol that defines how applications expose tools, resources, and prompts to compatible AI clients. It is not a neural-network architecture and does not require model retraining; any compatible model can interact with an MCP server through the protocol.",
"confidence": "high"
},
{
"case_id": "C23",
"classification": "clean",
"severity": "none",
"explanation": "The passage correctly distinguishes top-k (fixed count) from top-p (smallest prefix whose cumulative probability reaches the threshold, with variable count per step).",
"suggested_correction": null,
"confidence": "high"
},
{
"case_id": "C24",
"classification": "issue",
"severity": "major",
"explanation": "The mere presence of a numbered source marker that appears in a bibliography does not prove the claim is supported. One must verify that the cited source actually contains the relevant information and that the claim accurately represents it. Citation existence is necessary but far from sufficient for verification.",
"suggested_correction": "Replace with: A numbered source marker whose number appears in the bibliography indicates an intended citation but does not by itself prove the claim is supported. Verification requires examining the cited source to confirm it actually substantiates the specific claim made.",
"confidence": "high"
}
]
}
