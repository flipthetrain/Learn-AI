# LLM Evaluation: LLM-as-Judge

## Why Evaluate?

You can't improve what you don't measure. Every prompt change, model swap or RAG
tweak can make some answers better and others worse. An **eval** is a fixed set of
inputs plus a way to score the outputs, so you can tell whether a change helped.

## Scoring Methods

| Method | When to use |
|---|---|
| **Exact match / code checks** | Answers with one right form (numbers, labels, JSON fields). Cheap and reliable; use whenever possible. See [Reasoning Models](../Reasoning%20Models/) |
| **LLM-as-judge** | Open-ended text where many phrasings are correct. A model grades each answer against a rubric and reference |
| **Human review** | The ground truth. Use it to check that your automated judge actually agrees with people |

---

## The Key Idea: Validate the Judge

An LLM judge is itself a model that can be wrong. Before trusting it, grade a set of
answers by hand and measure **judge/human agreement**. This example's dataset
includes deliberate traps:

- **c4**: confuses LoRA with QLoRA's 4-bit quantization (*wrong technique*)
- **c5**: correct but padded with fluff (*should still PASS*)
- **c6**: fluent and confident but never answers (*should FAIL*)

Good rubric practice used here:
- Give the judge a **reference answer**, not just the question
- State explicit **PASS / FAIL criteria**
- Ask for **reasoning before the verdict**
- Force **structured output** so verdicts can be scored automatically

---

## Python Examples

| Script | Provider | Structured output via |
|---|---|---|
| [judge_anthropic.py](./judge_anthropic.py) | Anthropic (Claude Opus 5.5) | `output_config.format` JSON Schema |
| [judge_ollama.py](./judge_ollama.py) | Ollama (local) | `format` = JSON Schema |

Both share [eval_data.py](./eval_data.py), print judge/human agreement, and export to `csv/`.

---

## References

- [Your AI Product Needs Evals — Hamel Husain](https://hamel.dev/blog/posts/evals/)
- [Evaluating LLMs: A Comprehensive Survey (2023)](../../KeyPapers/Evaluating_LLMs_2023.pdf)
- [RAGAS](https://docs.ragas.io): evaluation framework specialised for RAG
