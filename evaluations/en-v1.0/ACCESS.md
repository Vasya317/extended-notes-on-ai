# Model access and execution surfaces

Status date: 2026-08-02 UTC.

This file distinguishes a marketing name, a visible selector label, an API
identifier, and an execution surface. Each completed run retains its visible
label or exact model ID, settings, UTC timestamps, packet hash, raw response,
normalized result, and sanitized execution metadata.

| Candidate | First-party access and actual surface | Final assessment decision |
|---|---|---|
| Gemini 3.6 Flash | Gemini Web visibly selected 3.6 Flash; the complete 754,160-byte packet was attached through signed-in free access. No search or tools were selected. | Included. Exact JSON, complete claimed coverage, overall 10.00. The unusually terse all-10 response is disclosed as a generous outlier. |
| Qwen3.8 Max Preview | Qwen Studio visibly selected Qwen3.8-Max-Preview, Thinking, with tools off. The UI accepted the complete packet as a 736.5 KB text attachment. | Included after one precommitted retry for malformed JSON. Complete claimed coverage, overall 8.93. |
| DeepSeek V4-Pro | DeepSeek Web visibly selected Expert plus Deep Thinking. The full packet was entered through signed-in free access. | Excluded from document scoring. The surface returned "limit exceeded by 78%" before generating any response; scores are N/A and effective weight is zero. |
| GLM-5.2 | Z.ai Web visibly selected GLM-5.2 with web off and Deep Think enabled. Max and High calibration attempts each stalled for about ten minutes without response tokens. | Excluded before document scoring because no completed calibration existed. This is a surface-availability result, not a quality score. |
| Claude Fable 5 | Official Claude Code CLI, exact model claude-fable-5, paid Max subscription, max effort, Read-only tools, no web, no subagents. | Included. Complete assessment, overall 8.97. The raw service envelope printed EFFORT: high; the immutable invocation receipt proves --effort max. |
| GPT-5.6 Sol | Official Codex CLI, exact model gpt-5.6-sol, paid ChatGPT Pro subscription, max effort, read-only sandbox, no web, no subagents. | Included. Complete assessment, criterion-weighted overall 7.85. Its alternative JSON field layout is converted by a public deterministic adapter without changing scores. |
| Kimi K2.6 | Kimi Chat offers signed-in free use, but its documented web conversation context is approximately 128K tokens. | Not run: the immutable artifact cannot be shown to fit completely, so a partial score would be misleading. |
| MiniMax M3 | MiniMax documents a 1M context, but the verified API and MiniMax Code routes require paid credits or a Token Plan. | Not run to avoid usage charges; no permanent free full-document route was verified. |
| Claude Sonnet 5 | A small headless pilot tested schema and cost behavior. | Pilot only; never eligible for the document consensus. |
| Claude Opus 5 | Official Claude Code CLI, exact model claude-opus-5, paid Max subscription, max effort, read-only tools, no web, no shell, no subagents. | Non-scoring meta-auditor. Recomputed the 8.93 consensus, reviewed all 14 moderate deductions and 21 minor deductions, and returned pass with disclosures. |

## First-party references

- [Gemini 3.6 Flash model](https://ai.google.dev/gemini-api/docs/models/gemini-3.6-flash)
- [Gemini API pricing and free tier](https://ai.google.dev/gemini-api/docs/pricing)
- [Qwen Studio](https://chat.qwen.ai/)
- [DeepSeek V4 release and official chat modes](https://api-docs.deepseek.com/news/news260424/)
- [DeepSeek model IDs, context, and pricing](https://api-docs.deepseek.com/quick_start/pricing/)
- [DeepSeek thinking mode](https://api-docs.deepseek.com/guides/thinking_mode)
- [Z.ai GLM-5.2 platform](https://z.ai/model-api)
- [Z.ai Chat](https://chat.z.ai/)
- [Kimi model and mode selection](https://www.kimi.com/help/others/model-mode-selection)
- [Kimi web-context limits](https://www.kimi.com/help/others/chat-issues)
- [MiniMax M3 model page](https://www.minimax.io/models/text/m3)
- [MiniMax Token Plan](https://platform.minimax.io/subscribe/token-plan)
