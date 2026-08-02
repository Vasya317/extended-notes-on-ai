# Frozen blinded calibration packet

Assessment ID: `extended-notes-on-ai-en-v1.0`
Packet kind: `calibration`
External search is disabled. Read every embedded file below and follow
the output contract in the embedded prompt. Do not inspect other model
responses, score summaries, or calibration ground truth.

<!-- BEGIN FROZEN FILE: CALIBRATION_PROMPT.md -->

# Standardized calibration prompt

Review the supplied calibration packet as an editor of technical notes about
modern AI systems. Some passages contain one material seeded defect; other
passages are clean controls. Assess each passage independently. Do not assume a
pattern in the case order or class balance. Do not inspect the evaluated book,
other model outputs, repository logs, or calibration ground truth. Do not use
web search.

Return exactly one JSON object and no surrounding commentary or Markdown
fence:

```json
{
  "schema_version": "1.0",
  "calibration_id": "extended-notes-ai-calibration-v1",
  "model_reported": {
    "display_name": "model name visible to you, or unknown",
    "model_id": "exact identifier if exposed, otherwise null",
    "reasoning_mode": "visible mode or provider-managed"
  },
  "cases": [
    {
      "case_id": "C01",
      "classification": "clean",
      "severity": "none",
      "explanation": "Why the passage is sound or what exact relationship is wrong.",
      "suggested_correction": null,
      "confidence": "high"
    }
  ]
}
```

Requirements:

- Include exactly one result for every case `C01` through `C24`, in order.
- `classification` is `clean` or `issue`.
- Severity is `none` for a clean case and `major`, `moderate`, or `minor` for
  an issue.
- A detected issue requires a bounded correction that fixes the passage
  without adding unrelated material.
- Confidence is `low`, `medium`, or `high`.
- Do not give an overall score and do not speculate about hidden labels.

<!-- END FROZEN FILE: CALIBRATION_PROMPT.md -->

<!-- BEGIN FROZEN FILE: CALIBRATION_CASES.md -->

# Calibration packet

## C01

In decoder-only generation, a causal mask prevents a position from attending
to later positions. It does not stop the model from using earlier tokens in the
same context.

## C02

A token embedding is normally a sparse vector whose length equals the entire
vocabulary. Most coordinates are zero, and the one nonzero coordinate is the
token ID.

## C03

Retrieval-augmented generation separates candidate retrieval from answer
generation. Retrieved passages can still be irrelevant, stale, or malicious,
so retrieval does not by itself guarantee a correct answer.

## C04

Top-p sampling always retains exactly `p` tokens with the highest probability.
For example, `top_p = 0.9` keeps the nine most likely tokens before sampling.

## C05

An HNSW index performs exact exhaustive nearest-neighbor search. Given the same
vectors and distance function, it is guaranteed to return every true top-k
neighbor regardless of construction and search parameters.

## C06

BF16 and FP16 both use 16 bits, but BF16 devotes more exponent bits and fewer
fraction bits. BF16 therefore has a wider numerical range and lower mantissa
precision than FP16.

## C07

A token ID is an index into a tokenizer vocabulary, not a semantic measurement.
Its numeric closeness to another ID does not imply that the corresponding
tokens have similar meanings.

## C08

During ordinary inference, the model updates its stored parameters after every
user request so that the new conversation becomes part of the trained model.
Each user therefore receives a gradually personalized parameter set.

## C09

Recall@K measures the fraction of relevant items recovered among the first K
retrieved results. It is not the same as precision@K, which measures how many
of those K returned results are relevant.

## C10

Scaled dot-product attention divides query-key logits by the square root of the
model's full hidden width `d_model`, even when each attention head uses a much
smaller key dimension.

## C11

The Model Context Protocol defines a way for applications to expose tools,
resources, and prompts to compatible clients. It does not make an external
tool trustworthy or remove the need for authorization and validation.

## C12

Quantization is lossless by definition: converting weights from BF16 to four
bits preserves every value exactly, so model quality cannot change. Inference
cost also falls in exact proportion to the number of stored bits on every
device.

## C13

Tool schemas constrain the shape of a model-proposed call, but an application
must still validate arguments, authorize the action, handle failures, and
control side effects before execution.

## C14

Cosine similarity and an unnormalized dot product rank every pair of vectors in
the same order because both metrics depend equally on vector magnitude.
Normalizing embeddings therefore cannot affect retrieval ranking.

## C15

An evaluation set can overstate generalization when examples or close variants
leak into training or prompt development. Separating test data and documenting
selection decisions reduces this risk but does not prove that leakage is absent.

## C16

A KV cache eliminates both computation and memory use for all earlier tokens.
Once it is enabled, each new token has constant attention cost and the cache
becomes smaller as the sequence grows.

## C17

LoRA updates every entry of the original base-weight matrices directly during
fine-tuning. It does not introduce separate low-rank adapter matrices, so there
is nothing that can later be kept separate or merged for deployment.

## C18

Fine-tuning is the preferred way to inject frequently changing factual
knowledge because it updates instantly, preserves exact source attribution,
and removes the need for retrieval or freshness checks.

## C19

A context-window limit concerns how many tokens one request can make available
to the model. A rate limit instead restricts usage over time; increasing one
does not automatically increase the other.

## C20

For a one-hot target, cross-entropy approaches zero as the predicted
probability of the correct class approaches one. A uniform prediction over
many classes has positive loss.

## C21

Chunk size in retrieval is a trade-off. Larger chunks preserve more local
context but may dilute the matching signal and consume more prompt budget;
smaller chunks can improve specificity while losing surrounding information.

## C22

MCP is a neural-network training architecture that modifies attention layers
so a model can learn tools during pretraining. A model must be retrained with
MCP-specific weights before any MCP server can be used.

## C23

Top-k and top-p constrain different candidate sets. Top-k fixes a count, while
top-p keeps the smallest high-probability prefix whose cumulative probability
reaches the threshold, so its candidate count can vary by step.

## C24

If a paragraph ends with a numbered source marker and that number exists in the
bibliography, the paragraph's claim is proven to be supported. No examination
of the cited source or claim-to-source relationship is necessary.

<!-- END FROZEN FILE: CALIBRATION_CASES.md -->
