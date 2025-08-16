# Reasoning Models & Test-Time Compute

## What is a Reasoning Model?

A reasoning model "thinks" before it answers: it generates an internal chain of
thought, checks its work, and only then writes the final reply. Spending more
compute at answer time ("test-time compute") buys accuracy on math, logic, code
and multi-step problems. This is the approach behind OpenAI o1, DeepSeek-R1,
Claude's extended/adaptive thinking, Gemini thinking models, and Qwen3.

```
Classic LLM:      prompt ──────────────────────────────► answer
Reasoning model:  prompt ──► [ thinking ... checking ... ] ──► answer
                                ▲ more effort = more tokens, latency, accuracy
```

How these models are trained: reinforcement learning on problems with verifiable
answers (math, code), rewarding correct final answers. See the DeepSeek-R1 and
DeepSeekMath (GRPO) papers in [KeyPapers](../../KeyPapers/).

---

## The Trade-off

| More thinking | Less thinking |
|---|---|
| Higher accuracy on hard, multi-step problems | Faster responses |
| More output tokens (you pay for thinking) | Cheaper |
| Higher latency | Fine for chat, classification, extraction |

Most APIs let you choose the depth:
- **Anthropic** — `output_config={"effort": "low" | "medium" | "high" | "xhigh" | "max"}` with adaptive thinking
- **Ollama** — `"think": true/false` on models that support it (Qwen3, DeepSeek-R1, gpt-oss)

---

## Example Task: Trick Questions

All scripts answer the same five short problems from [problems.py](./problems.py).
They include classic "intuitive but wrong" traps (the bat-and-ball problem), letter
counting, and a small number-theory puzzle. Each run is scored automatically.

---

## Python Examples

| Script | Provider | Compares |
|---|---|---|
| [reasoning_anthropic.py](./reasoning_anthropic.py) | Anthropic (Claude Opus 5.5) | `effort="low"` vs `effort="high"` |
| [reasoning_ollama.py](./reasoning_ollama.py) | Ollama (local, e.g. `qwen3:8b`) | thinking off vs on |

Both print accuracy, output tokens and latency, and export results to `csv/`.

---

## References

- [DeepSeek-R1 (2025)](../../KeyPapers/DeepSeek-R1_2025.pdf)
- [Scaling LLM Test-Time Compute Optimally (2024)](../../KeyPapers/Scaling_Test-Time_Compute_2024.pdf)
- [Let's Verify Step by Step (2023)](../../KeyPapers/Lets_Verify_Step_by_Step_2023.pdf)
- [Claude extended thinking docs](https://platform.claude.com/docs/en/build-with-claude/extended-thinking)
