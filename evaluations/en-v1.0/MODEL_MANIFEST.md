# Model panel and execution manifest

Inclusion was determined by frozen preflight rules, complete-document evidence,
and response validation, never by a desired score or provider reputation.

| Run key | Public label | Surface | Access | Document result |
|---|---|---|---|---|
| gemini-3.6-flash | Gemini 3.6 Flash | Gemini Web | Signed-in free | Included · 10.00 |
| claude-fable-5 | Claude Fable 5 | Claude Code CLI, headless | Paid Max | Included · 8.97 |
| deepseek-v4-pro-web | DeepSeek V4-Pro | DeepSeek Web, Expert + Deep Thinking | Signed-in free | N/A · context-limit failure |
| qwen-3.8-max-preview-web | Qwen3.8 Max Preview | Qwen Studio Web, Thinking | Signed-in free | Included · 8.93 |
| gpt-5.6-sol | GPT-5.6 Sol | Codex CLI, headless | Paid ChatGPT Pro | Included · 7.85 |
| glm-5.2-web | GLM-5.2 | Z.ai Web | Signed-in free | N/A · calibration stalls |
| kimi-k2.6-web | Kimi K2.6 | Kimi Chat Web | Signed-in free | N/A · insufficient proven context |
| minimax-m3 | MiniMax M3 | API or MiniMax Code | Paid route | N/A · not run |
| claude-sonnet-5-pilot | Claude Sonnet 5 pilot | Claude Code CLI, headless | Paid Max | N/A · excluded pilot |
| claude-opus-5-meta | Claude Opus 5 meta-auditor | Claude Code CLI, headless | Paid Max | Non-scoring · pass with disclosures |

Scored columns are ordered by frozen calibration weight from lower to higher:
Gemini, Fable, Qwen, GPT. DeepSeek retained its frozen calibration record but
receives zero effective document weight because no document response exists.
This ordering is local to this assessment and is not a ranking of general
intelligence.

Every run directory retains sanitized identity and surface evidence, access
class, reasoning setting, packet and artifact hashes, UTC timestamps, raw
response, normalized result, and any failure, retry, or adapter receipt.
