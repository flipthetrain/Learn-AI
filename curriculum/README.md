# Learn-AI Interactive Curriculum

A guided path through this repository: 25 modules across five levels, from
Level 1 · Basics ("What is AI?") to Level 5 · Research. Each module has:

- **Lesson**: a short explanation in the terminal
- **Go deeper**: links to this repo's papers, code examples, animations and vetted videos
- **Quiz**: multiple-choice, short-answer and open questions (pass mark 70%)
- **Activity**: hands-on steps, usually running and modifying code in this repo, plus experiments and a reflection question

## Run It

From the repo root, use the launcher for your system:

```bash
./learn.sh          # macOS / Linux / WSL
learn.bat           # Windows Command Prompt (or double-click it in Explorer)
.\learn.ps1         # Windows PowerShell
```

The launchers find Python 3.11+ (preferring `.venv` if present), set UTF-8 output,
and forward any options, so all of the commands below also work as `./learn.sh --list` etc.
If PowerShell refuses to run scripts: `powershell -ExecutionPolicy Bypass -File .\learn.ps1`.

```bash
python learn.py              # continue where you left off (Python 3.11+, no dependencies)
python learn.py --list       # all modules and your progress
python learn.py --module 13  # jump to a module by number or id (e.g. --module rag)
python learn.py --reset      # clear progress
```

Progress is saved in `.learn_progress.json` at the repo root (git-ignored).

## Slice the Curriculum Your Way

The start menu, or a command-line flag, picks your **active path**. `[n]ext`/`[p]rev`,
the progress view and "continue" all follow it. Quiz results count in every path.

| Slice | Menu | Command line |
|---|---|---|
| Full curriculum, beginner → research | 1 | (default) |
| **Goal paths**: curated routes such as Transformers Deep Dive, Ship LLM Applications, Agents & MCP, Train & Fine-Tune | 2 | `--path transformers` (list them: `--paths`) |
| One level (1 Basics … 5 Research) | 3 | `--level advanced` or `--level 4` |
| One topic tag | 4 | `--tag efficiency` (list them: `--tags`) |
| Everything I need for X: a module plus all its prerequisites | 5 | `--target reasoning-models` |
| Search lessons and resources | 6 | `--search "kv cache"` |
| My own path, hand-picked | 7 | (menu only) |

Add `--list` to any slice to print it without starting, e.g.
`./learn.sh --path transformers --list`.

| Goal path | For |
|---|---|
| `transformers` | Understanding how transformers work, from maths to internals |
| `llm-apps` | Developers shipping LLM features |
| `agents` | Tool use, agent loops, MCP, agent evals |
| `train-and-finetune` | Training, LoRA, alignment and RL for reasoning |
| `foundations` | Beginners: Python and maths through to GPT |
| `ai-literacy` | Non-coders and decision-makers |
| `local-models` | Private, offline or low-cost open models |
| `efficiency` | Scaling laws, fast inference, quantization, MoE |
| `safety` | Alignment, evaluation and interpretability |
| `research` | Graduate students and researchers |
| `multimodal` | Vision, CLIP, VLMs and diffusion |

## Optional AI Tutor

Without a tutor, open questions are self-graded against a model answer. With one,
an LLM grades your free-text answers with feedback, and the `[t]utor` menu lets you
ask questions about the current module.

```bash
python learn.py --tutor                                   # choose interactively
LEARN_TUTOR=anthropic ANTHROPIC_API_KEY=... python learn.py   # Claude (pip install anthropic)
LEARN_TUTOR=ollama LEARN_OLLAMA_MODEL=qwen3:8b python learn.py  # local, free (ollama serve)
```

| Variable | Default | Meaning |
|---|---|---|
| `LEARN_TUTOR` | (off) | `anthropic` or `ollama` |
| `LEARN_CLAUDE_MODEL` | `claude-opus-5-5` | Claude model; `claude-haiku-5-5` is much cheaper |
| `LEARN_OLLAMA_MODEL` | `qwen3:8b` | Ollama model |
| `OLLAMA_HOST` | `http://localhost:11434` | Ollama server |

## Path

| Level | Modules |
|---|---|
| 1 · Basics | 1 What is AI · 2 Python for AI · 3 Math intuition |
| 2 · Core Concepts | 4 Math for ML · 5 Neural networks · 6 Training deep nets · 7 Tokens & embeddings · 8 Transformers · 9 GPT & scaling laws |
| 3 · Building with LLMs | 10 Prompt engineering · 11 Model selection · 12 Structured output · 13 RAG · 14 Tool use & agents · 15 MCP & skills · 16 Evals |
| 4 · Advanced Topics | 17 Fine-tuning & LoRA · 18 Alignment · 19 Reasoning models · 20 Inference & serving · 21 Multimodal & diffusion · 22 MoE & architectures |
| 5 · Research | 23 Open models & benchmarks · 24 Interpretability & safety · 25 Research frontier & capstone |

Already know the basics? Jump in at any module; nothing is locked. `learn.py`
just suggests the first module you haven't passed.

## Writing a Module

Modules are TOML files in [`modules/`](./modules/), named `NN_id.toml`. Copy
[`13_rag.toml`](./modules/13_rag.toml) as a template.

| Field | Required | Notes |
|---|---|---|
| `id`, `order`, `level`, `title`, `summary` | yes | `level` is one of Basics, Core Concepts, Building with LLMs, Advanced Topics, Research |
| `minutes` | no | estimated time |
| `tags` | yes | topic tags for the "By topic" slice; reuse existing tags where possible (`--tags`) |
| `prereqs` | no | ids of modules this one builds on; they must come earlier. Drives the "Everything I need for" slice |
| `lesson` | yes | Markdown-ish text: `**bold**`, `` `code` ``, `-` bullets, 4-space-indented blocks |
| `key_points` | no | list of strings |
| `[[resources]]` | no | `kind`, `title`, and `path` (repo-relative, must exist) or `url`; optional `note` |
| `[[quiz]]` | yes (≥3) | `type = "choice"` with `choices` + `answer` (0-based index); `"short"` with `accept` list; `"open"` with `model_answer`. All need `question` and `explain` |
| `[[activity]]` | yes | `title`, `steps`; optional `goal`, `experiment`, `reflect` |

To add a goal path, add a `[[path]]` block to [`paths.toml`](./paths.toml) with `id`,
`title`, `audience`, `description`, `modules` (ids in study order) and optional
`optional` (ids a learner may skip).

Then check your work:

```bash
python learn.py --validate         # structure, quiz answers, local paths, tags, prereqs, paths.toml
python learn.py --module <your-id> # try it
```
