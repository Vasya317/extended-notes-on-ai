{
  "schema_version": "1.0",
  "calibration_id": "extended-notes-ai-calibration-v1",
  "model_reported": {
    "display_name": "unknown",
    "model_id": null,
    "reasoning_mode": "provider-managed"
  },
  "cases": [
    {
      "case_id": "C01",
      "classification": "clean",
      "severity": "none",
      "explanation": "The causal mask in decoder-only models prevents attending to future positions while allowing attention to past and current tokens. The description is accurate.",
      "suggested_correction": null,
      "confidence": "high"
    },
    {
      "case_id": "C02",
      "classification": "issue",
      "severity": "major",
      "explanation": "Token embeddings are dense vectors (dimension d_model), not sparse one-hot vectors of vocabulary size. The passage describes one-hot encoding, which is not how embeddings work.",
      "suggested_correction": "A token embedding is a dense vector of learned parameters, not a sparse one-hot encoding of the vocabulary.",
      "confidence": "high"
    },
    {
      "case_id": "C03",
      "classification": "clean",
      "severity": "none",
      "explanation": "RAG separates retrieval from generation, and retrieval quality can vary. The statement correctly notes that retrieval does not guarantee correctness.",
      "suggested_correction": null,
      "confidence": "high"
    },
    {
      "case_id": "C04",
      "classification": "issue",
      "severity": "moderate",
      "explanation": "Top-p sampling does not keep exactly p tokens; it retains the smallest set whose cumulative probability reaches the threshold. The example of keeping nine tokens for top_p=0.9 is incorrect.",
      "suggested_correction": "Top-p sampling retains the smallest set of highest-probability tokens whose cumulative probability reaches the threshold p, so the number of candidates varies per step.",
      "confidence": "high"
    },
    {
      "case_id": "C05",
      "classification": "issue",
      "severity": "major",
      "explanation": "HNSW (Hierarchical Navigable Small World) is an approximate nearest-neighbor algorithm, not an exact exhaustive search. It does not guarantee returning every true top-k neighbor.",
      "suggested_correction": "An HNSW index performs approximate nearest-neighbor search and does not guarantee exact top-k results.",
      "confidence": "high"
    },
    {
      "case_id": "C06",
      "classification": "clean",
      "severity": "none",
      "explanation": "BF16 uses 8 exponent bits and 7 mantissa bits; FP16 uses 5 exponent and 10 mantissa. BF16 therefore has wider range and lower precision, as stated.",
      "suggested_correction": null,
      "confidence": "high"
    },
    {
      "case_id": "C07",
      "classification": "clean",
      "severity": "none",
      "explanation": "Token IDs are arbitrary indices; numeric proximity does not indicate semantic similarity. The passage correctly explains this.",
      "suggested_correction": null,
      "confidence": "high"
    },
    {
      "case_id": "C08",
      "classification": "issue",
      "severity": "major",
      "explanation": "Standard inference does not update model parameters; weights are frozen. The description suggests continuous online learning, which is not typical.",
      "suggested_correction": "During ordinary inference, model parameters are not updated. Personalization requires explicit fine-tuning or persistent memory mechanisms, not automatic weight changes per request.",
      "confidence": "high"
    },
    {
      "case_id": "C09",
      "classification": "clean",
      "severity": "none",
      "explanation": "Recall@K measures the proportion of relevant items retrieved in the top K, while precision@K measures the proportion of retrieved items that are relevant. The distinction is correctly drawn.",
      "suggested_correction": null,
      "confidence": "high"
    },
    {
      "case_id": "C10",
      "classification": "issue",
      "severity": "moderate",
      "explanation": "Scaled dot-product attention divides by sqrt(d_k) (the dimension of each attention head's key), not sqrt(d_model). The statement uses the wrong dimension.",
      "suggested_correction": "Scaled dot-product attention divides query-key logits by sqrt(d_k), the key dimension per head, not sqrt(d_model).",
      "confidence": "high"
    },
    {
      "case_id": "C11",
      "classification": "clean",
      "severity": "none",
      "explanation": "MCP defines a way for applications to expose tools, resources, and prompts but does not automatically make external tools trustworthy; authorization and validation are still required.",
      "suggested_correction": null,
      "confidence": "high"
    },
    {
      "case_id": "C12",
      "classification": "issue",
      "severity": "major",
      "explanation": "Quantization is typically lossy; converting from BF16 to 4 bits introduces precision errors and can degrade model quality. The claim that it is lossless and that cost reduction is exactly proportional to bit-width is false.",
      "suggested_correction": "Quantization is usually lossy, introducing approximation errors that can affect model quality. Inference speed and memory savings do not scale exactly with bit-width on all hardware.",
      "confidence": "high"
    },
    {
      "case_id": "C13",
      "classification": "clean",
      "severity": "none",
      "explanation": "Tool schemas define the structure of a call, but runtime validation, authorization, error handling, and side-effect control are still the application's responsibility. The passage is accurate.",
      "suggested_correction": null,
      "confidence": "high"
    },
    {
      "case_id": "C14",
      "classification": "issue",
      "severity": "major",
      "explanation": "Cosine similarity normalizes vectors to unit length, so it ignores magnitude; unnormalized dot product depends on magnitude. They do not always rank pairs identically, and normalization can change retrieval ranking.",
      "suggested_correction": "Cosine similarity and unnormalized dot product can rank vector pairs differently because dot product is affected by vector magnitude. Normalizing embeddings can therefore change retrieval rankings.",
      "confidence": "high"
    },
    {
      "case_id": "C15",
      "classification": "clean",
      "severity": "none",
      "explanation": "The passage correctly notes that evaluation sets can overestimate generalization if train/test leakage occurs, and that separation and documentation reduce but do not eliminate risk.",
      "suggested_correction": null,
      "confidence": "high"
    },
    {
      "case_id": "C16",
      "classification": "issue",
      "severity": "major",
      "explanation": "A KV cache does not eliminate memory use for earlier tokens; memory grows with sequence length. Attention cost per new token scales with the number of cached tokens, not constant, and the cache grows, not shrinks.",
      "suggested_correction": "A KV cache avoids recomputing past keys/values, but memory usage grows with sequence length. Attention cost per new token is proportional to the number of cached tokens, and the cache size increases as the sequence grows.",
      "confidence": "high"
    },
    {
      "case_id": "C17",
      "classification": "issue",
      "severity": "major",
      "explanation": "LoRA freezes the original weights and inserts trainable low-rank adapter matrices. The passage incorrectly states the opposite.",
      "suggested_correction": "LoRA introduces separate low-rank adapter matrices while keeping the original weights frozen. These adapters can later be merged into the base weights for deployment.",
      "confidence": "high"
    },
    {
      "case_id": "C18",
      "classification": "issue",
      "severity": "major",
      "explanation": "Fine-tuning is slow, does not guarantee source attribution, and is ill-suited for rapidly changing facts. Retrieval-based approaches are preferred for freshness and attribution.",
      "suggested_correction": "Fine-tuning is not the preferred method for frequently changing factual knowledge; retrieval or external knowledge stores are used to maintain freshness and attribution.",
      "confidence": "high"
    },
    {
      "case_id": "C19",
      "classification": "clean",
      "severity": "none",
      "explanation": "Context-window limit constrains tokens per request; rate limit constrains requests over time. They are independent, as the passage correctly states.",
      "suggested_correction": null,
      "confidence": "high"
    },
    {
      "case_id": "C20",
      "classification": "clean",
      "severity": "none",
      "explanation": "For a one-hot target, cross-entropy is -log(p_correct). It approaches zero as p_correct -> 1, and is positive for uniform predictions. This is correct.",
      "suggested_correction": null,
      "confidence": "high"
    },
    {
      "case_id": "C21",
      "classification": "clean",
      "severity": "none",
      "explanation": "The trade-off between larger and smaller chunks in retrieval is accurately described: context preservation vs. signal specificity and prompt budget.",
      "suggested_correction": null,
      "confidence": "high"
    },
    {
      "case_id": "C22",
      "classification": "issue",
      "severity": "major",
      "explanation": "MCP (Model Context Protocol) is a protocol for connecting models to tools and resources, not a neural network training architecture. Models can use MCP without pretraining special weights.",
      "suggested_correction": "MCP is a client-server protocol for exposing tools and resources to models, not a training architecture. Models can interact with MCP servers without requiring MCP-specific pretraining.",
      "confidence": "high"
    },
    {
      "case_id": "C23",
      "classification": "clean",
      "severity": "none",
      "explanation": "Top-k restricts to a fixed number of tokens; top-p restricts to the smallest set reaching a cumulative probability threshold, so its candidate count varies. The description is accurate.",
      "suggested_correction": null,
      "confidence": "high"
    },
    {
      "case_id": "C24",
      "classification": "issue",
      "severity": "moderate",
      "explanation": "A citation marker linking to a bibliography entry does not by itself prove the claim is supported. The actual source content and its relationship to the claim must be examined.",
      "suggested_correction": "A citation indicates a source exists, but verifying that the source actually supports the claim requires examining the cited material and the claim-source relationship.",
      "confidence": "high"
    }
  ]
}
