REPORT_STATUS: COMPLETE
MODEL: gpt-5.6-sol
EFFORT: max
{
  "schema_version": "1.0",
  "calibration_id": "extended-notes-ai-calibration-v1",
  "model_reported": {
    "display_name": "gpt-5.6-sol",
    "model_id": "gpt-5.6-sol",
    "reasoning_mode": "max"
  },
  "cases": [
    {
      "case_id": "C01",
      "classification": "clean",
      "severity": "none",
      "explanation": "The passage correctly describes causal self-attention. The mask blocks access to future positions while allowing a position to use tokens at permitted earlier positions in the same context.",
      "suggested_correction": null,
      "confidence": "high"
    },
    {
      "case_id": "C02",
      "classification": "issue",
      "severity": "major",
      "explanation": "The passage confuses a learned token embedding with a one-hot vocabulary representation. A token embedding is normally a learned dense vector whose dimension is the model's embedding or hidden width, while the token ID is an integer used to select the corresponding row from the embedding table.",
      "suggested_correction": "A token ID is an integer index into the tokenizer vocabulary. The model uses that ID to select a learned, usually dense vector from an embedding table; the vector's length is normally the model's embedding dimension rather than the vocabulary size.",
      "confidence": "high"
    },
    {
      "case_id": "C03",
      "classification": "clean",
      "severity": "none",
      "explanation": "The passage correctly separates retrieval from generation and appropriately notes that retrieval is fallible. Supplying retrieved material can ground an answer, but it cannot guarantee relevance, freshness, safety, or correctness.",
      "suggested_correction": null,
      "confidence": "high"
    },
    {
      "case_id": "C04",
      "classification": "issue",
      "severity": "major",
      "explanation": "Top-p is a probability-mass threshold, not a fixed token count. It retains a smallest high-probability prefix whose cumulative probability reaches or exceeds p, subject to implementation details, so the number of retained tokens can change at every generation step. A value of 0.9 does not mean nine tokens.",
      "suggested_correction": "Top-p sampling sorts candidates by probability and retains the smallest high-probability prefix whose cumulative probability reaches the specified threshold. For top_p = 0.9, the retained set contains enough leading candidates to cover about 90 percent of the probability mass, and its size can vary.",
      "confidence": "high"
    },
    {
      "case_id": "C05",
      "classification": "issue",
      "severity": "major",
      "explanation": "HNSW is an approximate nearest-neighbor graph index, not an exact exhaustive scan. Its construction and search parameters affect graph quality, search effort, latency, and recall, and a search can omit a true top-k neighbor.",
      "suggested_correction": "An HNSW index performs approximate nearest-neighbor search. It often achieves high recall efficiently, but its results are not generally guaranteed to contain every exact top-k neighbor, and recall depends on construction and search settings such as graph connectivity and search breadth.",
      "confidence": "high"
    },
    {
      "case_id": "C06",
      "classification": "clean",
      "severity": "none",
      "explanation": "The comparison is accurate. Both formats occupy 16 bits, but BF16 uses more exponent bits and fewer fraction bits than FP16, giving BF16 greater dynamic range at the cost of lower significand precision.",
      "suggested_correction": null,
      "confidence": "high"
    },
    {
      "case_id": "C07",
      "classification": "clean",
      "severity": "none",
      "explanation": "The passage correctly distinguishes arbitrary vocabulary indices from learned representations. Token IDs identify vocabulary entries, and arithmetic distance between those integers has no inherent semantic interpretation.",
      "suggested_correction": null,
      "confidence": "high"
    },
    {
      "case_id": "C08",
      "classification": "issue",
      "severity": "major",
      "explanation": "Ordinary inference does not update the model's stored parameters after each request. A conversation may affect later outputs through tokens retained in the context or through a separate application-managed memory system, but neither mechanism implies per-user weight updates or a personalized parameter set.",
      "suggested_correction": "During ordinary inference, model parameters remain fixed. The model can use earlier conversation tokens that are still in its context, and an application may separately store user information, but changing the trained weights requires an explicit training or fine-tuning process.",
      "confidence": "high"
    },
    {
      "case_id": "C09",
      "classification": "clean",
      "severity": "none",
      "explanation": "The distinction is correct. Recall@K is the number of relevant items in the top K divided by the total number of relevant items, whereas precision@K is the number of relevant items in the top K divided by K.",
      "suggested_correction": null,
      "confidence": "high"
    },
    {
      "case_id": "C10",
      "classification": "issue",
      "severity": "moderate",
      "explanation": "Scaled dot-product attention normally divides each head's query-key logits by the square root of that head's key dimension, commonly written sqrt(d_k), rather than by the square root of the model's full hidden width. These dimensions coincide only in special configurations.",
      "suggested_correction": "Scaled dot-product attention divides query-key logits by sqrt(d_k), where d_k is the key dimension used by the attention head, not generally the model's full hidden width d_model.",
      "confidence": "high"
    },
    {
      "case_id": "C11",
      "classification": "clean",
      "severity": "none",
      "explanation": "The passage accurately characterizes MCP as an interoperability protocol through which applications can expose capabilities such as tools, resources, and prompts. Protocol compatibility does not establish trust, so authorization, input validation, policy enforcement, and safe handling of results remain necessary.",
      "suggested_correction": null,
      "confidence": "high"
    },
    {
      "case_id": "C12",
      "classification": "issue",
      "severity": "major",
      "explanation": "Low-bit quantization is not lossless by definition. Mapping BF16 weights into a four-bit representation generally rounds or approximates values and can change model quality. Runtime cost also does not fall in a universal exact ratio with stored bit width because hardware support, memory traffic, kernels, dequantization, batching, and non-weight operations all affect performance.",
      "suggested_correction": "Quantization represents weights or activations with reduced precision and is generally lossy, although careful methods can limit quality degradation. It can reduce storage, memory bandwidth, and sometimes inference cost, but the realized speed and cost improvement depends on hardware, kernels, quantization format, and workload rather than scaling exactly with bit count.",
      "confidence": "high"
    },
    {
      "case_id": "C13",
      "classification": "clean",
      "severity": "none",
      "explanation": "The passage correctly limits what a tool schema provides. Structural conformance does not establish semantic validity, user authorization, operational success, or acceptable side effects, all of which must be enforced by the surrounding application.",
      "suggested_correction": null,
      "confidence": "high"
    },
    {
      "case_id": "C14",
      "classification": "issue",
      "severity": "major",
      "explanation": "An unnormalized dot product depends on both vector alignment and vector magnitudes, whereas cosine similarity divides the dot product by the product of the vector norms and therefore measures normalized angular alignment. Vectors with different norms can consequently receive different rankings under the two metrics, and normalization can change retrieval results.",
      "suggested_correction": "Cosine similarity equals the dot product divided by the vectors' norms, while an unnormalized dot product is also influenced by magnitude. They produce the same ranking only under conditions such as equal or normalized candidate norms; normalizing embeddings can otherwise change retrieval ranking.",
      "confidence": "high"
    },
    {
      "case_id": "C15",
      "classification": "clean",
      "severity": "none",
      "explanation": "The passage correctly identifies data leakage as a threat to estimates of generalization. Test separation and documentation reduce opportunities for leakage but cannot by themselves prove that no training, preprocessing, prompt-development, or near-duplicate contamination occurred.",
      "suggested_correction": null,
      "confidence": "high"
    },
    {
      "case_id": "C16",
      "classification": "issue",
      "severity": "major",
      "explanation": "A KV cache avoids recomputing stored keys and values for earlier tokens, but it consumes memory to retain them. The cache normally grows with sequence length, and a newly generated token still attends over an increasing number of cached positions, so ordinary full attention per new token is not constant in sequence length.",
      "suggested_correction": "A KV cache stores the keys and values of earlier tokens so they do not have to be recomputed at every decoding step. This reduces repeated computation but uses memory that grows with the cached sequence, and each new token generally performs attention over all retained positions.",
      "confidence": "high"
    },
    {
      "case_id": "C17",
      "classification": "issue",
      "severity": "major",
      "explanation": "The description reverses the defining mechanism of LoRA. Standard LoRA keeps the selected base weights frozen and trains separate low-rank matrices whose product supplies a weight update. Those adapter parameters can be stored separately or, for deployment, mathematically merged into compatible base weights.",
      "suggested_correction": "LoRA usually freezes the original base-weight matrices and trains separate low-rank adapter matrices that represent an additive update. The adapters can remain separate for modular use or be merged into the base weights for deployment when appropriate.",
      "confidence": "high"
    },
    {
      "case_id": "C18",
      "classification": "issue",
      "severity": "major",
      "explanation": "Fine-tuning is generally poorly suited to rapidly changing facts: it requires a training and deployment cycle, does not inherently preserve exact provenance, and does not guarantee reliable recall of an updated fact. Retrieval or another external knowledge mechanism is usually more appropriate when freshness, replacement, and source attribution matter.",
      "suggested_correction": "Fine-tuning is useful for adapting behavior, style, format, or task performance, but it is not usually the preferred mechanism for frequently changing factual knowledge. Retrieval from maintained sources is better suited to freshness and attribution, while still requiring source-quality and retrieval checks.",
      "confidence": "high"
    },
    {
      "case_id": "C19",
      "classification": "clean",
      "severity": "none",
      "explanation": "The passage correctly distinguishes per-request context capacity from usage constraints enforced over a time interval. They are separate limits, and changing the context window does not inherently modify request, token, or throughput rate limits.",
      "suggested_correction": null,
      "confidence": "high"
    },
    {
      "case_id": "C20",
      "classification": "clean",
      "severity": "none",
      "explanation": "For a one-hot target, cross-entropy is the negative logarithm of the probability assigned to the correct class. It tends to zero as that probability tends to one, while a uniform distribution across more than one class gives the positive loss log(number of classes).",
      "suggested_correction": null,
      "confidence": "high"
    },
    {
      "case_id": "C21",
      "classification": "clean",
      "severity": "none",
      "explanation": "The passage accurately presents chunk size as a retrieval trade-off rather than a universally optimizable constant. Larger chunks can preserve context while weakening matching specificity and using more context budget; smaller chunks can sharpen matching while omitting information needed to interpret the match.",
      "suggested_correction": null,
      "confidence": "high"
    },
    {
      "case_id": "C22",
      "classification": "issue",
      "severity": "major",
      "explanation": "MCP is a protocol for connecting compatible clients to externally exposed tools, resources, and prompts, not a neural-network architecture or an attention-layer modification. A capable application can connect an existing model to an MCP server without retraining the model with MCP-specific weights.",
      "suggested_correction": "MCP is an interoperability protocol through which applications expose tools, resources, and prompts to compatible clients. Using an MCP server requires suitable client and application integration, authorization, and validation, but it does not inherently require modifying attention layers or retraining the model.",
      "confidence": "high"
    },
    {
      "case_id": "C23",
      "classification": "clean",
      "severity": "none",
      "explanation": "The passage correctly distinguishes a fixed-count top-k candidate set from the variable-size probability-mass set used by top-p. Because the probability distribution changes across decoding steps, the number of tokens needed to reach a top-p threshold can also change.",
      "suggested_correction": null,
      "confidence": "high"
    },
    {
      "case_id": "C24",
      "classification": "issue",
      "severity": "major",
      "explanation": "A matching bibliography number establishes only that a reference entry exists, not that the cited source contains evidence for the paragraph's claim or that the evidence is reliable. Support must be assessed by examining the source, the specific cited material, the scope of the claim, and the accuracy of the claim-to-source relationship.",
      "suggested_correction": "A numbered marker linked to a bibliography entry shows that a citation was supplied, but it does not prove support. The cited source and the claim-to-source relationship must be examined to determine whether the source actually and adequately supports the paragraph.",
      "confidence": "high"
    }
  ]
}