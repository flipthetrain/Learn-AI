# Learn AI

This document provides a curated list of resources for learning Artificial Intelligence (AI) and Large Language Models (LLMs), organized by academic level and topic.

## Start Here: Interactive Curriculum

Clone the repo and start it with the launcher for your system:

| System | Command |
|---|---|
| macOS / Linux / WSL | `./learn.sh` |
| Windows (Command Prompt, or double-click) | `learn.bat` |
| Windows (PowerShell) | `.\learn.ps1` |
| Any (Python 3.11+ already on PATH) | `python learn.py` |

The launchers find Python 3.11+ (using the repo's `.venv` if you've made one), set up UTF-8 output, and pass options through, e.g. `./learn.sh --list` or `learn.bat --tutor`. If PowerShell blocks the script, run `powershell -ExecutionPolicy Bypass -File .\learn.ps1`.

`learn.py` takes you through 25 modules, from "What is AI?" to research frontiers. You can follow them in order or slice them: by goal path (e.g. *Transformers Deep Dive*, *Ship LLM Applications*), level, topic, "everything I need for module X", search, or your own hand-picked list. Each module has a short lesson, links into this repo's papers, code and videos, a quiz, and a hands-on activity. When you pass a module's quiz it suggests the next one. Your progress is saved, and an optional AI tutor (Claude or a local Ollama model) can grade free-text answers and answer your questions. It needs Python 3.11+ and nothing else. See [curriculum/README.md](./curriculum/README.md).

## Table of Contents

- [Start Here: Interactive Curriculum](#start-here-interactive-curriculum)
- [Recommended Learning Order](#recommended-learning-order)
- [Level 1: Basics](#level-1-basics)
  - [Introduction to Programming](#introduction-to-programming)
  - [Introduction to AI Concepts](#introduction-to-ai-concepts)
  - [Mathematics Foundations](#mathematics-foundations)
  - [Computer Science Basics](#computer-science-basics)
- [Level 2: Core Concepts](#level-2-core-concepts)
  - [Essential Mathematics](#essential-mathematics)
  - [Essential Python](#essential-python)
  - [Foundational AI & Deep Learning](#foundational-ai--deep-learning)
  - [Foundational Papers](#foundational-papers)
- [Level 3: Building with LLMs](#level-3-building-with-llms)
  - [Prompt Engineering & API Usage](#prompt-engineering--api-usage)
  - [Model Selection & Cost Guidance](#model-selection--cost-guidance)
  - [RAG & Knowledge Systems](#rag--knowledge-systems)
  - [Building LLM Applications](#building-llm-applications)
  - [Model Context Protocol (MCP) & Agent Skills](#model-context-protocol-mcp--agent-skills)
  - [Evaluating LLM Applications](#evaluating-llm-applications)
- [Level 4: Advanced Topics](#level-4-advanced-topics)
  - [Advanced Language Models](#advanced-language-models)
  - [Key Methods & Optimizations](#key-methods--optimizations)
  - [Reasoning Models & Test-Time Compute](#reasoning-models--test-time-compute)
  - [Inference & Serving](#inference--serving)
  - [Multimodal Models](#multimodal-models)
  - [Image Generation & Diffusion](#image-generation--diffusion)
  - [AI Agents](#ai-agents)
  - [AI Ethics & Safety](#ai-ethics--safety)
  - [AI Tools & Frameworks](#ai-tools--frameworks)
  - [Practical Code Examples](#practical-code-examples)
  - [Manim Animations](#manim-animations)
- [Level 5: Research](#level-5-research)
  - [Surveys and Overviews](#surveys-and-overviews)
  - [Specialized Topics](#specialized-topics)
  - [Open Models (2024–2025)](#open-models-20242025)
  - [Interpretability](#interpretability)
  - [Benchmarks & Measuring Progress](#benchmarks--measuring-progress)
- [Key Contributors & Resources](#key-contributors--resources)
  - [Key Personalities & Labs](#key-personalities--labs)
  - [YouTube Channels](#youtube-channels)
  - [Free Books, Courses & Reading](#free-books-courses--reading)
- [How to Contribute](#how-to-contribute)
- [Glossary](#glossary)
- [License](#license)

## Recommended Learning Order

A structured path for learning AI, especially focusing on LLMs. The guide is organised into five levels. If you mainly want to build applications, you can go straight from Level 1 to Level 3 and come back to Level 2 later. The [interactive curriculum](#start-here-interactive-curriculum) also offers goal-based paths through the same material.

1.  **Basics (Level 1)**:
    *   **Programming**: Learn enough Python to read and run the examples in this repo.
    *   **AI Concepts**: Understand what AI, machine learning and LLMs are, and what they can and can't do.
    *   **Math Intuition**: Get comfortable with functions, vectors and probability. Intuition first, notation later.

2.  **Core Concepts (Level 2)**:
    *   **Mathematics**: Solidify your understanding of Linear Algebra, Calculus, Probability, and Statistics.
    *   **Python**: Become proficient in Python and its scientific computing libraries (NumPy, PyTorch).
    *   **Deep Learning Basics**: Learn about neural networks, backpropagation, and fundamental architectures. Work through Andrej Karpathy's "Neural Networks: Zero to Hero".
    *   **Transformers**: Understand the Transformer architecture, which is the foundation of modern LLMs. Watch 3Blue1Brown's transformer chapters, then read "Attention Is All You Need".

3.  **Building with LLMs (Level 3)**:
    *   **Prompt Engineering**: Learn systematic techniques for getting reliable, high-quality outputs from LLMs.
    *   **Model Selection**: Understand the cost/capability tradeoffs between frontier APIs (Claude, GPT, Gemini) and local open-weight models (Llama, Qwen, DeepSeek, Gemma, gpt-oss).
    *   **RAG**: Build retrieval-augmented systems that give models access to your own documents and data.
    *   **LLM Application Frameworks**: Get hands-on with LangChain, LlamaIndex, and Ollama to ship real applications quickly.
    *   **Agents & Tool Use**: Learn how LLMs can call external tools, browse the web, and complete multi-step tasks autonomously.
    *   **MCP & Evals**: Connect agents to tools with the Model Context Protocol, and measure quality with evals before shipping.

4.  **Advanced Topics (Level 4)**:
    *   **GPT Series**: Read the foundational GPT papers (GPT-1, GPT-2, GPT-3) to understand the evolution of generative pre-trained models.
    *   **Fine-tuning & RLHF**: Learn about techniques like fine-tuning, Reinforcement Learning from Human Feedback (RLHF), and parameter-efficient methods (LoRA).
    *   **Reasoning Models**: Understand how RL on verifiable rewards (DeepSeek-R1, GRPO) produces models that "think" before answering, and how to trade test-time compute for accuracy.
    *   **Multimodal Models**: Understand how vision encoders are connected to LLMs, and how to use image inputs via the OpenAI and Anthropic APIs.
    *   **LLM Development**: Watch courses on building and developing LLMs to translate theory into practice (Stanford CS336 is the most complete).

5.  **Research (Level 5)**:
    *   **Efficiency**: Study methods for making LLMs more efficient (e.g., FlashAttention, PagedAttention, speculative decoding).
    *   **Scaling Laws**: Understand how loss scales with parameters, data and compute (Kaplan, Chinchilla), and how test-time compute adds a new axis.
    *   **Safety & Interpretability**: Explore research on AI alignment, constitutional AI, sparse autoencoders, and circuit tracing.
    *   **Surveys**: Read recent survey papers to get a broad overview of the state-of-the-art.

---

## Level 1: Basics

Start here if you're new to programming or AI. No prior experience assumed.

### Introduction to Programming

*   **Books:**
    *   **Think Python: How to Think Like a Computer Scientist (Downey)** - [🌐 Online, 3rd edition](https://greenteapress.com/wp/think-python-3rd-edition/): Free, beginner-friendly introduction to programming with Python.
*   **Videos:**
    *   [Python for Beginners - Programming with Mosh](https://www.youtube.com/watch?v=_uQrJ0TkZlc): Complete beginner-friendly Python tutorial (6 hours).
    *   [CS50: Introduction to Computer Science - Harvard](https://www.youtube.com/playlist?list=PLhQjrBD2T380F_inVRXMIHCqLaNUd7bN4): World-famous introduction to computer science and programming.
    *   [Code.org - High School Curriculum](https://code.org/en-US/curriculum/high-school): Interactive high school programming curriculum.

### Introduction to AI Concepts

*   **Videos & Courses:**
    *   [Elements of AI - University of Helsinki](https://www.elementsofai.com/): Free online course combining theory with practical exercises, suitable for high school students.
    *   [MIT OpenCourseWare - Artificial Intelligence](https://ocw.mit.edu/search/?d=Electrical%20Engineering%20and%20Computer%20Science&t=Artificial%20Intelligence): Comprehensive AI courses from MIT.
    *   [AI for Everyone - Andrew Ng (Coursera)](https://www.coursera.org/learn/ai-for-everyone): Non-technical introduction to AI fundamentals.
    *   [CrashCourse - Artificial Intelligence](https://www.youtube.com/playlist?list=PL8dPuuaLjXtO65LeD2p4_Sb5XQ51par_b): Engaging video series explaining AI concepts.
    *   [How Machines Learn - CGP Grey](https://www.youtube.com/watch?v=R9OHn5ZF4Uo): Simple, entertaining explanation of how machine learning systems are trained.
    *   [Large Language Models explained briefly - 3Blue1Brown](https://www.youtube.com/watch?v=LPZh9BOjkQs): An 8-minute visual introduction to how chatbots like ChatGPT and Claude work.
    *   [But what is a neural network? - 3Blue1Brown](https://www.youtube.com/watch?v=aircAruvnKk): The classic visual introduction to neural networks.

### Mathematics Foundations

*   **Videos:**
    *   [Algebra I & II - Khan Academy](https://www.khanacademy.org/math/algebra): Essential algebraic foundations for AI.
    *   [Statistics & Probability - Khan Academy](https://www.khanacademy.org/math/statistics-probability): Statistical concepts needed for understanding AI.
    *   [Precalculus - Khan Academy](https://www.khanacademy.org/math/precalculus): Functions and mathematical thinking.

### Computer Science Basics

*   **Books:**
    *   **Computer Science Illuminated (Dale & Lewis)**: Comprehensive introduction to computer science principles.
*   **Videos:**
    *   [Crash Course Computer Science](https://www.youtube.com/playlist?list=PL8dPuuaLjXtNlUrzyH5r6jN9ulIgZBpdo): Comprehensive overview of computer science history and fundamentals.
    *   [How Computers Work - Code.org](https://www.youtube.com/playlist?list=PLzdnOPI1iJNcsRwJhvksEo1tJqjIqWbN-): Understanding hardware and software basics.

---

## Level 2: Core Concepts

How it actually works: the maths, neural networks, embeddings and the transformer architecture, plus the papers that introduced them.

### Essential Mathematics
*   **Videos:**
    *   [Linear Algebra Fundamentals — 3Blue1Brown](https://www.youtube.com/watch?v=fNk_zzaMoSs&list=PLZHQObOWTQDPD3MizzM2xVFitgF8hE_ab)
    *   [Calculus Essentials — 3Blue1Brown](https://www.youtube.com/watch?v=WUvTyaaNkzM&list=PLZHQObOWTQDMsr9K-rj53DwVRMYO3t5Yr)
    *   [Statistics and Probability — Khan Academy](https://www.youtube.com/watch?v=uhxtUt_-GyM&list=PL1328115D3D8A2566)
    *   [Backpropagation, intuitively — 3Blue1Brown](https://www.youtube.com/watch?v=Ilg3gGewQ5U)
*   **Free Books:**
    *   **[Mathematics for Machine Learning (Deisenroth, Faisal & Ong)](https://mml-book.github.io/)** — linear algebra, calculus and probability written specifically for ML.

### Essential Python
*   **Videos:**
    *   [Python Full Course for Beginners — Programming with Mosh](https://www.youtube.com/watch?v=K5KVEU3aaeQ)
    *   [Python NumPy Tutorial — freeCodeCamp](https://www.youtube.com/watch?v=QUT1VHiLmmI)
    *   [PyTorch for Deep Learning — freeCodeCamp](https://www.youtube.com/watch?v=V_xro1bcAuA)

### Foundational AI & Deep Learning
*   **Videos & Courses:**
    *   [Neural Networks: Zero to Hero — Andrej Karpathy (playlist)](https://www.youtube.com/playlist?list=PLAqhIrjkxbuWI23v9cThsA9GvCAUhRvKZ): The best hands-on path from backprop to GPT. Start here.
        *   [The spelled-out intro to neural networks and backpropagation: building micrograd](https://www.youtube.com/watch?v=VMj-3S1tku0)
        *   [Let's build GPT: from scratch, in code, spelled out](https://www.youtube.com/watch?v=kCc8FmEb1nY)
        *   [Let's build the GPT Tokenizer](https://www.youtube.com/watch?v=zduSFxRajkE) — pairs with the [BPE animation](./resources/Manim%20Animations/tokenization_bpe.py).
        *   [Let's reproduce GPT-2 (124M)](https://www.youtube.com/watch?v=l8pRSuU81PU)
    *   [Neural Networks — 3Blue1Brown (playlist)](https://www.youtube.com/playlist?list=PLZHQObOWTQDNU6R1_67000Dx_ZCJB-3pi), especially:
        *   [Transformers, the tech behind LLMs (Chapter 5)](https://www.youtube.com/watch?v=wjZofJX0v4M)
        *   [Attention in transformers, step-by-step (Chapter 6)](https://www.youtube.com/watch?v=eMlx5fFNoYc)
    *   [MIT 6.S191: Introduction to Deep Learning (playlist)](https://www.youtube.com/playlist?list=PLtBw6njQRU-rwp5__7C0oIVt26ZgjG9NI): Fast-paced university intro course, updated yearly.
    *   [LSTM is dead. Long Live Transformers! — Leo Dirac](https://www.youtube.com/watch?v=S27pHKBEp30): Why transformers replaced RNNs.
    *   [Practical Deep Learning for Coders — fast.ai](https://course.fast.ai): Free top-down course; train real models in the first lesson.
*   **Readings:**
    *   [The Illustrated Transformer — Jay Alammar](https://jalammar.github.io/illustrated-transformer/): The classic diagram-by-diagram walkthrough.
    *   [The Annotated Transformer — Harvard NLP](https://nlp.seas.harvard.edu/annotated-transformer/): "Attention Is All You Need" as runnable PyTorch, line by line.
*   **Code Examples:**
    *   [XOR Neural Network](./resources/Python%20Code/XOR%20Neural%20Network/) — a neural net trained with backprop from scratch in NumPy.
    *   [Positional Encoding](./resources/Python%20Code/Positional%20Encoding/) — the sinusoidal encoding from "Attention Is All You Need", plotted.
    *   [Semantic Encoding](./resources/Python%20Code/Semantic%20Encoding/) — contextual embeddings from BERT, OpenAI, Voyage (Anthropic), Azure, AWS and Ollama.

### Foundational Papers
*   **[A Neural Probabilistic Language Model (2003) by Bengio et al.](./resources/KeyPapers/A_Neural_Probabilistic_Language_Model_2003.pdf)** ([External](https://www.jmlr.org/papers/volume3/bengio03a/bengio03a.pdf)) — The first neural language model with learned word embeddings.
*   **[Efficient Estimation of Word Representations in Vector Space (2013) by Mikolov et al.](./resources/KeyPapers/Efficient_Estimation_of_Word_Representations_in_Vector_Space_2013.pdf)** ([External](https://arxiv.org/abs/1301.3781)) — Word2Vec; efficient word embeddings.
*   **[Sequence to Sequence Learning with Neural Networks (2014) by Sutskever et al.](./resources/KeyPapers/Sequence_to_Sequence_Learning_with_Neural_Networks_2014.pdf)** ([External](https://arxiv.org/abs/1409.3215)) — Encoder–decoder LSTMs for translation; the seq2seq template transformers inherited.
*   **[Neural Machine Translation by Jointly Learning to Align and Translate (2014) by Bahdanau et al.](./resources/KeyPapers/Neural_Machine_Translation_by_Jointly_Learning_to_Align_and_Translate_2014.pdf)** ([External](https://arxiv.org/abs/1409.0473)) — Introduced the attention mechanism.
*   **[Adam: A Method for Stochastic Optimization (2014) by Kingma & Ba](./resources/KeyPapers/Adam_A_Method_for_Stochastic_Optimization_2014.pdf)** ([External](https://arxiv.org/abs/1412.6980)) — The default optimizer for training neural networks, LLMs included.
*   **[Deep Residual Learning for Image Recognition (ResNet, 2015) by He et al.](./resources/KeyPapers/ResNet_Deep_Residual_Learning_for_Image_Recognition_2015.pdf)** ([External](https://arxiv.org/abs/1512.03385)) — Residual connections, which every transformer block uses.
*   **[Attention Is All You Need (2017) by Vaswani et al.](./resources/KeyPapers/Attention_Is_All_You_Need_2017.pdf)** ([External](https://arxiv.org/abs/1706.03762)) — Introduced the Transformer architecture.
*   **[BERT: Pre-training of Deep Bidirectional Transformers (2018) by Devlin et al.](./resources/KeyPapers/BERT_2018.pdf)** ([External](https://arxiv.org/abs/1810.04805)) — Bidirectional pre-training for representation learning.
*   **[Improving Language Understanding by Generative Pre-Training (2018) by Radford et al.](./resources/KeyPapers/Improving_Language_Understanding_by_Generative_Pre-Training_2018.pdf)** ([External](https://openai.com/research/language-unsupervised)) — Early GPT demonstration of generative pre-training.
*   **[Language Models are Unsupervised Multitask Learners (GPT-2, 2019)](./resources/KeyPapers/Language_Models_are_Unsupervised_Multitask_Learners_2019.pdf)** ([External](https://openai.com/research/better-language-models)) — Scaling LMs for generalization.
*   **[Language Models are Few-Shot Learners (GPT-3, 2020) by Brown et al.](./resources/KeyPapers/GPT3_Language_Models_are_Few_Shot_Learners_2020.pdf)** ([External](https://arxiv.org/abs/2005.14165)) — Few-shot capabilities emerge at scale.
*   **[Scaling Laws for Neural Language Models (2020) by Kaplan et al.](./resources/KeyPapers/Scaling_Laws_for_Neural_Language_Models_2020.pdf)** ([External](https://arxiv.org/abs/2001.08361)) — Loss falls as a predictable power law in parameters, data and compute.
*   **[Training Compute-Optimal Large Language Models (Chinchilla, 2022) by Hoffmann et al.](./resources/KeyPapers/Chinchilla_Training_Compute-Optimal_LLMs_2022.pdf)** ([External](https://arxiv.org/abs/2203.15556)) — For a fixed compute budget, scale data and parameters together (~20 tokens per parameter).
*   **[RoFormer: Rotary Position Embedding (RoPE, 2021) by Su et al.](./resources/KeyPapers/RoFormer_Rotary_Position_Embedding_2021.pdf)** ([External](https://arxiv.org/abs/2104.09864)) — The positional encoding used by Llama, Qwen, DeepSeek and most modern LLMs. Compare with the [Positional Encoding](./resources/Python%20Code/Positional%20Encoding/) example.

---

## Level 3: Building with LLMs

For people who want to **build and ship real LLM applications**. Prerequisites: basic Python (Level 1) and a rough idea of what a transformer is (Level 2 helps but isn't required). No deep math required.

### Prompt Engineering & API Usage
*   **Courses & Guides:**
    *   [ChatGPT Prompt Engineering for Developers — DeepLearning.AI](https://www.deeplearning.ai/short-courses/chatgpt-prompt-engineering-for-developers/): Free short course covering zero-shot, few-shot, chain-of-thought, and system prompts.
    *   [Anthropic Prompt Engineering Guide](https://platform.claude.com/docs/en/build-with-claude/prompt-engineering/overview): Comprehensive techniques specific to Claude models.
    *   [Anthropic Courses (GitHub)](https://github.com/anthropics/courses): Free notebooks covering API fundamentals, prompt engineering, real-world prompting, prompt evaluations and tool use.
    *   [Anthropic Academy](https://anthropic.skilljar.com): Free self-paced courses on the Claude API, MCP and Claude Code.
    *   [OpenAI Prompt Engineering Guide](https://developers.openai.com/api/docs/guides/prompt-engineering): Official OpenAI best practices with concrete examples.
    *   [Effective Context Engineering for AI Agents — Anthropic](https://www.anthropic.com/research/effective-context-engineering-for-ai-agents): The successor to prompt engineering for agents: deciding what goes into the context window at each step.
*   **Videos:**
    *   [Intro to Large Language Models — Andrej Karpathy](https://www.youtube.com/watch?v=zjkBMFhNj_g): One-hour, non-technical overview of how LLMs work and where they are going.
    *   [Deep Dive into LLMs like ChatGPT — Andrej Karpathy](https://www.youtube.com/watch?v=7xTGNNLPyMI): 3.5 hours covering pre-training, post-training, RL and reasoning models (2025).
    *   [How I use LLMs — Andrej Karpathy](https://www.youtube.com/watch?v=EWvNQjAaOHw): Practical tour of using LLMs day to day.
*   **Key Techniques:**
    *   **Zero-shot prompting** — ask directly with no examples.
    *   **Few-shot prompting** — provide 2–5 input/output examples to steer behaviour.
    *   **Chain-of-thought** — add "think step by step" to improve reasoning on complex tasks. Reasoning models (see [Reasoning Models](#reasoning-models--test-time-compute)) now do this internally; with them, use the API's thinking/effort setting instead.
    *   **System prompts** — set persona, output format, and constraints at the conversation level.
    *   **Structured output** — use JSON Schema or tool-use to get reliably parseable responses. See [Structured Output examples](./resources/Python%20Code/Structured%20Output/).

### Model Selection & Cost Guidance

Choosing the right model for a task is a key production skill. The landscape divides into two categories:

#### Frontier API Models (hosted, no GPU required)

Model names change every few months, so think in **tiers** and check the provider's official list before you pick one. Snapshot as of December 2026:

| Tier | Anthropic | OpenAI | Google | Best For |
|---|---|---|---|---|
| Most capable | `claude-fable-5-2` ($8 / $40) | GPT-6.x family | Gemini 4 family | Hardest reasoning, long-horizon agents, research |
| Flagship | `claude-opus-5-5` ($4 / $20) | GPT-6.x family | Gemini 4 family | Complex coding, agents, long documents |
| Balanced | `claude-sonnet-5-5` ($2 / $10) | GPT-6.x family | Gemini 3.x Flash | Most production workloads |
| Fast & cheap | `claude-haiku-5-5` ($0.10 / $0.50) | smaller GPT-6.x variants | Gemini 3.x Flash-Lite | Classification, extraction, high volume |

Prices are USD per 1M input / output tokens. All current Claude models have a 1M-token context window and built-in adaptive thinking.
Official lists: [Claude models](https://platform.claude.com/docs/en/models/overview) · [OpenAI models](https://developers.openai.com/api/docs/models) · [Gemini models](https://aistudio.google.com/docs/models).

**When to use a frontier API:**
- You need the best possible quality right now
- You don't have a GPU or don't want to manage infrastructure
- Your use case involves < a few million tokens/day (cost is still manageable)
- You need multimodal input (images, audio, video)
- You need a frontier reasoning model for hard, multi-step problems

#### Open-Weight Local Models (self-hosted)

| Model Family | Sizes | Best For |
|---|---|---|
| Qwen 3 / Qwen 4 (Alibaba) | 0.6B–235B, dense and MoE | Strong all-rounders; thinking/non-thinking modes; good coding variants |
| DeepSeek V3 / R1 / V4 | Large MoE + small distills | Frontier-class open reasoning; R1 distills run on a laptop |
| OpenAI gpt-oss | 20B, 120B MoE | OpenAI's open-weight reasoning models; Apache 2.0 |
| Meta Llama 3.x / 4 | 8B–405B | General purpose; huge fine-tuning ecosystem |
| Google Gemma 3 | 1B–27B | Small, efficient, multimodal; good for fine-tuning |
| Mistral / Mixtral | 7B–large MoE | Efficient European open models |
| Microsoft Phi-4 | ~4B–14B | Strong performance at very small sizes; edge deployment |
| AI2 OLMo 2 | 7B–32B | **Fully** open: weights, training data and code. Best for research |

Browse everything Ollama can run at [ollama.com/library](https://ollama.com/library).

**When to use a local model:**
- Data privacy / compliance — data must not leave your network
- High volume — inference costs at scale make self-hosting cheaper
- Customisation — you plan to fine-tune on proprietary data
- Offline / edge deployment — no internet connection available

**Running local models with Ollama:**
```bash
# Install: https://ollama.com
ollama pull qwen3:8b        # download the model
ollama run qwen3:8b         # interactive chat
ollama serve                # start local API at http://localhost:11434
```
Ollama exposes a REST API compatible with the OpenAI client library, making it easy to swap between local and cloud models in code.

*   **Resources:**
    *   [Ollama — Run LLMs Locally](https://ollama.com): Easiest way to run open-weight models on your laptop.
    *   [LMStudio — GUI for Local LLMs](https://lmstudio.ai): Desktop app for downloading and chatting with local models, no CLI needed.
    *   [Artificial Analysis LLM Benchmarks](https://artificialanalysis.ai): Independent speed, quality, and cost comparisons across hosted models.

### RAG & Knowledge Systems

RAG (Retrieval-Augmented Generation) lets a model answer questions about documents it never saw during training. It is the most widely used pattern for grounding LLM outputs in your own data.

*   **Videos:**
    *   [Learn RAG From Scratch — freeCodeCamp (by a LangChain engineer)](https://www.youtube.com/watch?v=sVcwVQRHIc8): 2.5-hour course building RAG incrementally from first principles.
    *   [Building RAG Applications — DeepLearning.AI](https://www.deeplearning.ai/short-courses/building-evaluating-advanced-rag/): Short course covering naive RAG, advanced retrieval, and evaluation.
*   **Vector Databases** (where embeddings are stored):
    *   [Chroma](https://www.trychroma.com) — lightweight, runs in-process, great for prototyping.
    *   [Qdrant](https://qdrant.tech) — production-grade, self-hostable or cloud.
    *   [Pinecone](https://www.pinecone.io) — managed cloud service, minimal ops overhead.
    *   [pgvector](https://github.com/pgvector/pgvector) — vector search inside PostgreSQL; good if you already use Postgres.
*   **Papers:**
    *   **[RAG: Retrieval-Augmented Generation (2020)](./resources/KeyPapers/RAG_Retrieval-Augmented_Generation_2020.pdf)** — the original Lewis et al. paper.
    *   **[Lost in the Middle: How Language Models Use Long Contexts (2023) by Liu et al.](./resources/KeyPapers/Lost_in_the_Middle_2023.pdf)** ([External](https://arxiv.org/abs/2307.03172)) — Models use information at the start and end of the context best; put key retrieved passages there.
*   **Animation:** [rag_pipeline.py](./resources/Manim%20Animations/rag_pipeline.py) — the index → retrieve → generate flow.
*   **Code Examples:** [RAG Pipeline](./resources/Python%20Code/RAG%20Pipeline/) — local, OpenAI, Anthropic, and Ollama implementations.

### Building LLM Applications
*   **Frameworks:**
    *   **[LangChain](https://python.langchain.com)** — composable chains and agents; large ecosystem of integrations. Best for quickly assembling pipelines from pre-built components.
    *   **[LlamaIndex](https://www.llamaindex.ai)** — focused on data ingestion, indexing, and retrieval. Excels at connecting LLMs to structured and unstructured data sources (PDFs, databases, APIs). Strong RAG primitives.
    *   **[LangGraph](https://langchain-ai.github.io/langgraph/)** — extends LangChain with stateful, graph-based agent workflows. Use when you need branching logic, loops, human-in-the-loop steps, or multi-agent coordination.
    *   **[Ollama](https://ollama.com)** — run open-weight models locally with a simple CLI and OpenAI-compatible REST API. Ideal for privacy-sensitive or offline use cases.
    *   **[Hugging Face Transformers](https://huggingface.co/docs/transformers)** — the standard library for loading, fine-tuning, and running open-weight models in Python.
*   **Courses & Videos:**
    *   [LangChain for LLM Application Development — DeepLearning.AI (course)](https://www.deeplearning.ai/courses/langchain)
    *   [Introduction to LangGraph — LangChain Academy (course)](https://academy.langchain.com/courses/intro-to-langgraph)
    *   [LlamaIndex overview & use cases — Sophia Yang](https://www.youtube.com/watch?v=cNMYeW2mpBs)
    *   [Ollama Course: Build AI Apps Locally — freeCodeCamp](https://www.youtube.com/watch?v=GWB9ApTPTv4)
    *   [Hugging Face LLM Course](https://huggingface.co/learn/llm-course): Free course on Transformers, fine-tuning and building with open models.
*   **Code Examples:**
    *   [Agent Tool Use](./resources/Python%20Code/Agent%20Tool%20Use/) — OpenAI and Anthropic function calling.
    *   [Structured Output](./resources/Python%20Code/Structured%20Output/) — JSON extraction with OpenAI, Anthropic, and Ollama.

### Model Context Protocol (MCP) & Agent Skills

The **Model Context Protocol** is an open standard, introduced by Anthropic in late 2024 and now supported across the industry, for connecting AI applications to tools and data. Write a tool once as an MCP server and any MCP client (Claude Code, Claude Desktop, IDEs, other vendors' agents, your own code) can discover and call it. Where hand-written tool use hard-codes schemas into each agent, MCP makes tools pluggable.

**Agent Skills** package instructions, scripts and resources into a folder an agent loads only when a task needs it. This keeps the context window small while giving the agent deep, task-specific know-how.

*   **Docs & Courses:**
    *   [modelcontextprotocol.io](https://modelcontextprotocol.io): The specification, SDKs and server registry.
    *   [Hugging Face MCP Course](https://huggingface.co/learn/mcp-course): Free course from MCP theory to building servers and clients.
    *   [Hugging Face Context Course](https://huggingface.co/learn/context-course): Context engineering for coding agents: skills, MCP, plugins and sub-agents.
    *   [Introduction to Model Context Protocol — Anthropic (Coursera)](https://www.coursera.org/learn/introduction-to-model-context-protocol)
    *   [Agent Skills — Claude docs](https://platform.claude.com/docs/en/agents-and-tools/agent-skills/overview)
*   **Videos:**
    *   [Building Agents with Model Context Protocol — full workshop, Mahesh Murag (Anthropic)](https://www.youtube.com/watch?v=kQmXtrmQ5Zg)
*   **Code Example:** [MCP Server](./resources/Python%20Code/MCP%20Server/) — an MCP server plus a Claude client that discovers and calls its tools.

### Evaluating LLM Applications

LLM output is non-deterministic and open-ended, so "it looked fine when I tried it" doesn't hold up in production. An **eval** is a fixed set of inputs plus a scoring method (code checks, an LLM judge, or human review) that you rerun after every prompt, model or retrieval change.

*   **Readings:**
    *   [Your AI Product Needs Evals — Hamel Husain](https://hamel.dev/blog/posts/evals/): The most-cited practical guide to building evals.
    *   [Anthropic Courses: Prompt Evaluations (GitHub)](https://github.com/anthropics/courses): Hands-on notebooks for code-graded and model-graded evals.
*   **Tools:** [RAGAS](https://docs.ragas.io) (RAG metrics), [LangSmith](https://smith.langchain.com) (tracing + evals), [Weights & Biases](https://wandb.ai).
*   **Code Example:** [LLM Evaluation](./resources/Python%20Code/LLM%20Evaluation/) — an LLM-as-judge with a rubric, structured verdicts, and judge/human agreement measurement.

---

## Level 4: Advanced Topics

How models are trained, fine-tuned, aligned and served, plus reasoning models, multimodal models and agents in depth.

### Advanced Language Models
*   **Papers:**
    *   **[Transformer-XL (2019) by Dai et al.](./resources/KeyPapers/Transformer-XL_2019.pdf)** ([External](https://arxiv.org/abs/1901.02860)) — Long-context modeling with recurrence and relative positions.
    *   **[T5: Text-to-Text Transfer Transformer (2020) by Raffel et al.](./resources/KeyPapers/Exploring_the_Limits_of_Transfer_Learning_with_a_Unified_Text-to-Text_Transformer_2020.pdf)** ([External](https://arxiv.org/abs/1910.10683)) — Unified text-to-text framework.
    *   **[ELECTRA (2020) by Clark et al.](./resources/KeyPapers/ELECTRA_2020.pdf)** ([External](https://arxiv.org/abs/2003.10555)) — Sample-efficient pre-training via replaced-token detection.
*   **Courses & Videos:**
    *   [Stanford CS336: Language Modeling from Scratch (playlist)](https://www.youtube.com/playlist?list=PLoROMvodv4rOY23Y0BoGoBGgQ1zmU_MT_) ([course site](https://cs336.stanford.edu/)) — Percy Liang & Tatsunori Hashimoto's full graduate course: tokenization, architectures, GPUs and kernels, scaling laws, data, and alignment. The most complete free LLM course.
    *   [Stanford CS25: Transformers United](https://web.stanford.edu/class/cs25/) — seminar series with guest talks from the researchers behind major models.
    *   [Stanford CS229: Building Large Language Models — Yann Dubois](https://www.youtube.com/watch?v=9vM4p9NN0Ts)
    *   [Developing Large Language Models in Python — NeuralNine](https://www.youtube.com/watch?v=s5nq-a1wpPY)
    *   [Create a Large Language Model from Scratch — FreeCodeCamp](https://www.youtube.com/watch?v=UU1WVnMk4E8)

### Key Methods & Optimizations
*   **Papers:**
    *   **[Training language models to follow instructions with human feedback (2022)](./resources/KeyPapers/Training_language_models_to_follow_instructions_with_human_feedback_2022.pdf)** ([External](https://arxiv.org/abs/2203.02155)) — RLHF for alignment and helpfulness.
    *   **[LoRA: Low-Rank Adaptation of Large Language Models (2021)](./resources/KeyPapers/LoRA_Low-Rank_Adaptation_of_Large_Language_Models_2021.pdf)** ([External](https://arxiv.org/abs/2106.09685)) — Parameter-efficient fine-tuning.
    *   **[QLoRA: Efficient Finetuning of Quantized LLMs (2023) by Dettmers et al.](./resources/KeyPapers/QLoRA_Efficient_Finetuning_of_Quantized_LLMs_2023.pdf)** ([External](https://arxiv.org/abs/2305.14314)) — 4-bit quantization + LoRA; fine-tune 65B models on a single GPU.
    *   **[FlashAttention (2022) by Dao et al.](./resources/KeyPapers/FlashAttention_Fast_and_Memory-Efficient_Exact_Attention_2022.pdf)** ([External](https://arxiv.org/abs/2205.14135)) — Fast, memory-efficient attention implementation.
    *   **[Chain-of-Thought Prompting (2022) by Wei et al.](./resources/KeyPapers/Chain-of-Thought_Prompting_Elicits_Reasoning_in_Large_Language_Models_2022.pdf)** ([External](https://arxiv.org/abs/2201.11903)) — Improves reasoning via stepwise prompting.
    *   **[Direct Preference Optimization (2023) by Rafailov et al.](./resources/KeyPapers/DPO_Direct_Preference_Optimization_2023.pdf)** ([External](https://arxiv.org/abs/2305.18290)) — Simpler alternative to RLHF; optimises preferences directly without a reward model.
    *   **[RAG: Retrieval-Augmented Generation (2020) by Lewis et al.](./resources/KeyPapers/RAG_Retrieval-Augmented_Generation_2020.pdf)** ([External](https://arxiv.org/abs/2005.11401)) — Combines dense retrieval with generation for knowledge-intensive tasks.
    *   **[Self-Consistency Improves Chain of Thought Reasoning (2022) by Wang et al.](./resources/KeyPapers/Self-Consistency_Improves_Chain_of_Thought_Reasoning_2022.pdf)** ([External](https://arxiv.org/abs/2203.11171)) — Sample several reasoning paths and take the majority answer.
    *   **[Tree of Thoughts (2023) by Yao et al.](./resources/KeyPapers/Tree_of_Thoughts_2023.pdf)** ([External](https://arxiv.org/abs/2305.10601)) — Search over branching reasoning steps instead of a single chain.
*   **Videos:**
    *   [Fine-tuning Large Language Models w/ Example Code — Shaw Talebi](https://www.youtube.com/watch?v=eC6Hd1hFvos)
    *   [RLHF: From Zero to ChatGPT — Hugging Face](https://www.youtube.com/watch?v=2MBJOuVq380)
*   **Code & Animation:** [LoRA Fine-Tuning](./resources/Python%20Code/LoRA%20Fine-Tuning/) · [lora_rank_decomposition.py](./resources/Manim%20Animations/lora_rank_decomposition.py)

### Reasoning Models & Test-Time Compute

Since late 2024 the biggest capability gains have come from **reasoning models**: LLMs trained with reinforcement learning on problems with verifiable answers (math, code) to produce a long internal chain of thought before answering. Instead of only scaling training compute, they scale **test-time compute**: more thinking per question buys more accuracy. Every frontier lab now ships them, and most APIs expose a "thinking" or "effort" setting.

*   **Papers:**
    *   **[Let's Verify Step by Step (2023) by Lightman et al.](./resources/KeyPapers/Lets_Verify_Step_by_Step_2023.pdf)** ([External](https://arxiv.org/abs/2305.20050)) — Process reward models: rewarding each reasoning step beats rewarding only the final answer.
    *   **[DeepSeekMath (2024) by Shao et al.](./resources/KeyPapers/DeepSeekMath_GRPO_2024.pdf)** ([External](https://arxiv.org/abs/2402.03300)) — Introduced GRPO, the critic-free RL algorithm now widely used to train reasoning models.
    *   **[Scaling LLM Test-Time Compute Optimally (2024) by Snell et al.](./resources/KeyPapers/Scaling_Test-Time_Compute_2024.pdf)** ([External](https://arxiv.org/abs/2408.03314)) — When spending more compute at inference beats using a bigger model.
    *   **[DeepSeek-R1 (2025) by DeepSeek-AI](./resources/KeyPapers/DeepSeek-R1_2025.pdf)** ([External](https://arxiv.org/abs/2501.12948)) — Reasoning emerges from pure RL on verifiable rewards; the first open frontier-class reasoning model.
    *   **[Does Reinforcement Learning Really Incentivize Reasoning Capacity in LLMs Beyond the Base Model? (2025) by Yue et al.](./resources/KeyPapers/Does_RL_Really_Incentivize_Reasoning_2025.pdf)** ([External](https://arxiv.org/abs/2504.13837)) — NeurIPS 2025: RL mostly makes good reasoning paths more likely rather than creating new ones. A useful counterpoint.
*   **Videos:** [Deep Dive into LLMs like ChatGPT — Andrej Karpathy](https://www.youtube.com/watch?v=7xTGNNLPyMI) (the RL and "thinking" chapters).
*   **Code Example:** [Reasoning Models](./resources/Python%20Code/Reasoning%20Models/) — the same problems at low vs high effort (Claude) and with thinking off vs on (local Qwen3 / DeepSeek-R1 via Ollama).

### Inference & Serving

How models are run efficiently once trained. This is where most production cost lives.

*   **Papers:**
    *   **[Fast Inference from Transformers via Speculative Decoding (2022) by Leviathan et al.](./resources/KeyPapers/Speculative_Decoding_2022.pdf)** ([External](https://arxiv.org/abs/2211.17192)) — A small draft model proposes tokens that the large model verifies in parallel; 2–3× faster with identical output.
    *   **[Efficient Memory Management for LLM Serving with PagedAttention (vLLM, 2023) by Kwon et al.](./resources/KeyPapers/vLLM_PagedAttention_2023.pdf)** ([External](https://arxiv.org/abs/2309.06180)) — Virtual-memory-style KV-cache paging; the basis of vLLM.
    *   **[FlashAttention (2022)](./resources/KeyPapers/FlashAttention_Fast_and_Memory-Efficient_Exact_Attention_2022.pdf)** and **[QLoRA (2023)](./resources/KeyPapers/QLoRA_Efficient_Finetuning_of_Quantized_LLMs_2023.pdf)** — see above.
*   **Tools:** [vLLM](https://github.com/vllm-project/vllm), [Ollama](https://ollama.com), [LMStudio](https://lmstudio.ai).

### Multimodal Models

Multimodal models process more than one type of input — typically text combined with images, audio, or video. Since 2023 this has become a mainstream capability of frontier models rather than a research specialty.

**How vision-language models work:**

Early approaches (CLIP, Flamingo) aligned a separate vision encoder with a language model via a learned projection. Modern frontier models (GPT, Claude, Gemini) go further, natively interleaving image tokens with text tokens in a unified architecture, enabling richer reasoning over mixed-modal inputs.

```
Image → [Vision Encoder] → image tokens ─┐
                                          ├─► [LLM] → text response
Text  → [Tokenizer]      → text tokens  ─┘
```

**What models support (typical, as of late 2026; check each provider's docs):**

| Model family | Images | Video | Audio | Documents (PDF) |
|---|---|---|---|---|
| OpenAI GPT (current) | Yes | Yes | Yes | Yes |
| Anthropic Claude (current) | Yes | No | No | Yes (native PDF input) |
| Google Gemini (current) | Yes | Yes | Yes | Yes |
| Open: Qwen-VL, Gemma 3, Llama 4, LLaVA | Yes | Some | Some | Via images |

**Common use cases:**
- Document understanding (invoices, forms, charts, slide decks)
- Image captioning and visual Q&A
- Screenshot-to-code
- Medical imaging analysis
- Video summarisation

*   **Key Papers:**
    *   **[An Image is Worth 16x16 Words: Vision Transformer (ViT, 2020) by Dosovitskiy et al.](./resources/KeyPapers/ViT_An_Image_is_Worth_16x16_Words_2020.pdf)** ([External](https://arxiv.org/abs/2010.11929)) — Applies a plain transformer to image patches; the vision encoder in most multimodal LLMs.
    *   **[CLIP: Learning Transferable Visual Models from Natural Language Supervision (2021) by Radford et al.](./resources/KeyPapers/CLIP_Learning_Transferable_Visual_Models_2021.pdf)** ([External](https://arxiv.org/abs/2103.00020)) — Contrastive pretraining to align image and text embeddings; the foundation of most vision-language work.
    *   **[Flamingo: A Visual Language Model for Few-Shot Learning (2022) by Alayrac et al.](https://arxiv.org/abs/2204.14198)** — DeepMind's approach to interleaving visual features with a frozen LLM for few-shot multimodal tasks.
    *   **[LLaVA: Visual Instruction Tuning (2023) by Liu et al.](./resources/KeyPapers/LLaVA_Visual_Instruction_Tuning_2023.pdf)** ([External](https://arxiv.org/abs/2304.08485)) — Instruction-tuned open-source vision-language model; approachable architecture for understanding how vision is connected to an LLM.
    *   **[GPT-4 Technical Report (2023)](./resources/KeyPapers/GPT-4_Technical_Report_2023.pdf)** ([External](https://arxiv.org/abs/2303.08774)) — Covers GPT-4V multimodal capabilities alongside language benchmarks.
*   **Videos:**
    *   [Coding a Multimodal (Vision) Language Model from scratch in PyTorch — Umar Jamil](https://www.youtube.com/watch?v=vAmKB7iPkWw)
    *   [State of GPT — Andrej Karpathy (Microsoft Build 2023)](https://www.youtube.com/watch?v=bZQun8Y4L2A): How GPT assistants are trained (pre-training, SFT, reward modelling, RLHF) and how to use them well.
*   **Practical API usage:**

    ```python
    # OpenAI — pass an image URL or base64-encoded image
    from openai import OpenAI
    client = OpenAI()
    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[{
            "role": "user",
            "content": [
                {"type": "text",      "text": "What is in this image?"},
                {"type": "image_url", "image_url": {"url": "https://example.com/image.jpg"}},
            ],
        }],
    )

    # Anthropic — same pattern with base64 source
    import anthropic, base64
    client = anthropic.Anthropic()
    with open("image.jpg", "rb") as f:
        img_data = base64.standard_b64encode(f.read()).decode("utf-8")
    response = client.messages.create(
        model="claude-opus-5-5",
        max_tokens=16000,
        messages=[{
            "role": "user",
            "content": [
                {"type": "image",  "source": {"type": "base64", "media_type": "image/jpeg", "data": img_data}},
                {"type": "text",   "text": "What is in this image?"},
            ],
        }],
    )
    ```

### Image Generation & Diffusion

Text-to-image (and video) models like Stable Diffusion, Midjourney, DALL·E, Imagen and Sora mostly use **diffusion**: start from noise and repeatedly denoise toward an image that matches the prompt.

*   **Papers:**
    *   **[Denoising Diffusion Probabilistic Models (DDPM, 2020) by Ho et al.](./resources/KeyPapers/DDPM_Denoising_Diffusion_Probabilistic_Models_2020.pdf)** ([External](https://arxiv.org/abs/2006.11239)) — The paper that made diffusion models practical.
    *   **[High-Resolution Image Synthesis with Latent Diffusion Models (2021) by Rombach et al.](./resources/KeyPapers/Latent_Diffusion_Models_2021.pdf)** ([External](https://arxiv.org/abs/2112.10752)) — Diffuse in a compressed latent space instead of pixels; the basis of Stable Diffusion.
*   **Course:** [Hugging Face Diffusion Models Course](https://github.com/huggingface/diffusion-models-class)

### AI Agents

AI agents are LLMs that can take actions — calling tools, browsing the web, writing and executing code, and coordinating with other agents — to complete multi-step goals autonomously. This is now a core topic in applied AI, not just a research curiosity.

**The agent loop:**
1. Model receives a goal from the user
2. Model decides what tool(s) to call and with what arguments
3. Tool results are fed back to the model
4. Model reasons over results, calls more tools or produces a final answer

*   **Papers:**
    *   **[ReAct: Synergizing Reasoning and Acting in Language Models (2022) by Yao et al.](./resources/KeyPapers/ReAct_Synergizing_Reasoning_and_Acting_2022.pdf)** ([External](https://arxiv.org/abs/2210.03629)) — Introduced the Reason + Act loop that underpins most agent frameworks.
    *   **[Toolformer (2023) by Schick et al.](./resources/KeyPapers/Toolformer_2023.pdf)** ([External](https://arxiv.org/abs/2302.04761)) — Training LLMs to teach themselves which APIs to call and when.
*   **Guides:**
    *   [Building Effective Agents — Anthropic](https://www.anthropic.com/research/building-effective-agents): Start with simple workflows (prompt chaining, routing, orchestrator–workers) and add autonomy only when needed. Essential reading.
    *   [Hugging Face Agents Course](https://huggingface.co/learn/agents-course): Free course on agent fundamentals and frameworks.
*   **Videos:**
    *   [Tips for building AI agents — Anthropic](https://www.youtube.com/watch?v=LP5OCa20Zpg)
    *   [What's next for AI agentic workflows — Andrew Ng (Sequoia)](https://www.youtube.com/watch?v=sal78ACtGTc)
    *   [Building Agents with Model Context Protocol — Anthropic workshop](https://www.youtube.com/watch?v=kQmXtrmQ5Zg)
    *   [Learn LangGraph — The Easy Way (AI with Misbah)](https://www.youtube.com/watch?v=R8KB-Zcynxc)
    *   [AI Agentic Design Patterns with AutoGen — DeepLearning.AI (course)](https://www.deeplearning.ai/courses/ai-agentic-design-patterns-with-autogen)
*   **Frameworks:**
    *   **[LangGraph](https://langchain-ai.github.io/langgraph/)** — graph-based stateful agents with branching, loops, and human-in-the-loop support.
    *   **[AutoGen (Microsoft)](https://microsoft.github.io/autogen/)** — multi-agent conversation framework where agents collaborate, critique, and verify each other.
    *   **[CrewAI](https://www.crewai.com)** — role-based multi-agent teams; good for structured pipelines (researcher → writer → reviewer).
    *   **[Anthropic tool use](https://platform.claude.com/docs/en/agents-and-tools/tool-use/overview)** — native tool use with Claude models; clean API for single-agent patterns.
    *   **[Claude Agent SDK](https://code.claude.com/docs/en/agent-sdk/overview)** — the Claude Code agent harness as a library, with built-in file, shell and web tools, sub-agents and MCP.
*   **Code Examples:** [Agent Tool Use](./resources/Python%20Code/Agent%20Tool%20Use/) — OpenAI function calling and Anthropic tool use, side by side. [MCP Server](./resources/Python%20Code/MCP%20Server/) — the same idea with tools discovered over MCP.

### AI Ethics & Safety
*   **Papers:**
    *   **[Constitutional AI: Harmlessness from AI Feedback (2022)](./resources/KeyPapers/Constitutional_AI_Harmlessness_from_AI_Feedback_2022.pdf)** ([External](https://arxiv.org/abs/2212.08073)) — Anthropic's method for training helpful, harmless models using AI-generated feedback.
    *   **[Collective Constitutional AI: Aligning a Language Model with Public Input](https://www.anthropic.com/research/collective-constitutional-ai-aligning-a-language-model-with-public-input)** — Extending Constitutional AI with democratically-sourced values.
    *   **[Sleeper Agents: Training Deceptive LLMs that Persist Through Safety Training (2024) by Hubinger et al.](./resources/KeyPapers/Sleeper_Agents_2024.pdf)** ([External](https://arxiv.org/abs/2401.05566)) — Backdoored behaviour can survive standard safety fine-tuning.
    *   **[Alignment faking in large language models (2024)](https://www.anthropic.com/research/alignment-faking)** — A model selectively complying with training objectives to avoid being modified.
*   **Videos:**
    *   [Intro to AI Safety, Remastered — Robert Miles](https://www.youtube.com/watch?v=pYXy-A4siMw): Clear, accessible introduction to why AI alignment is hard.

### AI Tools & Frameworks

This section covers the production tooling layer — the libraries and platforms used to build, deploy, and evaluate LLM applications at scale.

*   **Orchestration & Application Frameworks:**
    *   **[LangChain](https://python.langchain.com)** — composable chains, retrieval, agents, and a large integration ecosystem. One of the most widely used LLM application frameworks.
    *   **[LlamaIndex](https://www.llamaindex.ai)** — specialises in data ingestion, indexing, and retrieval. Stronger than LangChain for connecting LLMs to complex data sources (PDFs, SQL, APIs, knowledge graphs). Includes LlamaParse for structured document extraction.
    *   **[LangGraph](https://langchain-ai.github.io/langgraph/)** — stateful, graph-based agent workflows built on top of LangChain. Use it when your agents need branching, retry logic, multi-step planning, or human-in-the-loop interrupts.
*   **Local Model Serving:**
    *   **[Ollama](https://ollama.com)** — run open-weight models (LLaMA, Mistral, Phi, Gemma, Qwen, etc.) locally with a single command. Exposes an OpenAI-compatible REST API so you can swap cloud/local with one line of code. Supports GPU and CPU inference on Mac, Windows, and Linux.
    *   **[vLLM](https://github.com/vllm-project/vllm)** — high-throughput inference server for production deployments; supports continuous batching and paged attention.
    *   **[LMStudio](https://lmstudio.ai)** — GUI desktop app for downloading, managing, and chatting with local models; no CLI required.
*   **Model Training & Fine-tuning:**
    *   **[Hugging Face Transformers](https://huggingface.co/docs/transformers)** — standard library for loading and fine-tuning open-weight models.
    *   **[PEFT](https://huggingface.co/docs/peft)** — HuggingFace's Parameter-Efficient Fine-Tuning library (LoRA, QLoRA, prefix tuning).
    *   **[TRL](https://huggingface.co/docs/trl)** — Transformer Reinforcement Learning; includes SFT, DPO, and PPO trainers built on top of PEFT.
*   **Evaluation:**
    *   **[RAGAS](https://docs.ragas.io)** — automated evaluation framework for RAG pipelines (faithfulness, answer relevancy, context precision).
    *   **[LangSmith](https://smith.langchain.com)** — tracing, debugging, and evaluation platform for LangChain applications.
    *   **[Weights & Biases](https://wandb.ai)** — experiment tracking and model evaluation; widely used for fine-tuning runs.
*   **Agent Protocols:**
    *   **[Model Context Protocol](https://modelcontextprotocol.io)** — the standard for connecting agents to tools and data. See [MCP & Agent Skills](#model-context-protocol-mcp--agent-skills).
*   **Courses & Videos:**
    *   [What Is LangChain? — Greg Kamradt](https://www.youtube.com/watch?v=_v_fgW2SkkQ)
    *   [Hugging Face LLM Course](https://huggingface.co/learn/llm-course)
    *   [Ollama Course: Build AI Apps Locally — freeCodeCamp](https://www.youtube.com/watch?v=GWB9ApTPTv4)

### Practical Code Examples
*   **[RAG Pipeline](./resources/Python%20Code/RAG%20Pipeline/)** — Retrieval-Augmented Generation with local BERT, OpenAI, Anthropic, and Ollama backends.
*   **[Agent Tool Use](./resources/Python%20Code/Agent%20Tool%20Use/)** — Function calling / tool use with OpenAI and Anthropic.
*   **[Structured Output](./resources/Python%20Code/Structured%20Output/)** — JSON Schema extraction with OpenAI (strict mode), Anthropic (tool use pattern), and Ollama.
*   **[LoRA Fine-Tuning](./resources/Python%20Code/LoRA%20Fine-Tuning/)** — LoRA fine-tuning with HuggingFace PEFT on a small local model (the readme explains how QLoRA extends it).
*   **[Reasoning Models](./resources/Python%20Code/Reasoning%20Models/)** — accuracy vs. token cost at different thinking/effort levels (Anthropic, Ollama).
*   **[MCP Server](./resources/Python%20Code/MCP%20Server/)** — a Model Context Protocol server and a Claude client that uses its tools.
*   **[LLM Evaluation](./resources/Python%20Code/LLM%20Evaluation/)** — LLM-as-judge grading with judge/human agreement (Anthropic, Ollama).
*   **[XOR Neural Network](./resources/Python%20Code/XOR%20Neural%20Network/)**, **[Positional Encoding](./resources/Python%20Code/Positional%20Encoding/)**, **[Semantic Encoding](./resources/Python%20Code/Semantic%20Encoding/)** — fundamentals; see [Foundational AI & Deep Learning](#foundational-ai--deep-learning).

> Run [`imports.py`](./resources/Python%20Code/imports.py) first to install every dependency.

### Manim Animations

Programmatic animations of concepts that benefit most from visualisation.
Built with [Manim Community Edition](https://www.manim.community/) — the same library used by 3Blue1Brown.

> **Setup:** requires `pip install manim` plus FFmpeg and a LaTeX distribution.
> See [Manim Animations/readme.md](./resources/Manim%20Animations/readme.md) for full install instructions.

| Animation | Concept | Render command |
|---|---|---|
| [lora_rank_decomposition.py](./resources/Manim%20Animations/lora_rank_decomposition.py) | How A×B approximates a weight update | `manim -ql lora_rank_decomposition.py LoRARankDecomposition` |
| [rag_pipeline.py](./resources/Manim%20Animations/rag_pipeline.py) | Full index → retrieve → generate flow | `manim -ql rag_pipeline.py RAGPipeline` |
| [tokenization_bpe.py](./resources/Manim%20Animations/tokenization_bpe.py) | BPE merges turning characters into tokens | `manim -ql tokenization_bpe.py TokenizationBPE` |
| [moe_expert_routing.py](./resources/Manim%20Animations/moe_expert_routing.py) | Sparse top-k routing in Mixtral-style MoE | `manim -ql moe_expert_routing.py MoEExpertRouting` |
| [transformer_attention.py](./resources/Manim%20Animations/transformer_attention.py) | Scaled dot-product self-attention | `manim -ql transformer_attention.py TransformerAttention` |

---

## Level 5: Research

Surveys, frontier technical reports, interpretability and benchmarks: reading at the edge of the field.

### Surveys and Overviews
*   **[A Survey of Large Language Models (2023)](./resources/KeyPapers/Survey_of_LLMs_2023.pdf)** ([External](https://arxiv.org/abs/2303.18223))
*   **[A Comprehensive Overview of Large Language Models (2023)](./resources/KeyPapers/Comprehensive_Overview_of_LLMs_2023.pdf)** ([External](https://arxiv.org/abs/2307.06435))
*   **[Evaluating Large Language Models: A Comprehensive Survey (2023)](./resources/KeyPapers/Evaluating_LLMs_2023.pdf)** ([External](https://arxiv.org/abs/2310.19736))
*   **[Efficient Large Language Models: A Survey (2023)](./resources/KeyPapers/Efficient_LLMs_2023.pdf)** ([External](https://arxiv.org/abs/2312.03863))
*   **[Formal Aspects of Language Modeling (2023) by Cotterell et al.](./resources/KeyPapers/Formal_Aspects_of_Language_Modeling_2023.pdf)** ([External](https://arxiv.org/abs/2311.04329)) — ETH Zürich lecture notes giving a rigorous, mathematical treatment of language models.
*   **[Annotated History of Modern AI and Deep Learning (2022) by Schmidhuber](./resources/KeyPapers/Annotated_History_of_Modern_AI_2022.pdf)** ([External](https://arxiv.org/abs/2212.11279))

### Specialized Topics
*   **[GPT-4 Technical Report (2023) by OpenAI](./resources/KeyPapers/GPT-4_Technical_Report_2023.pdf)** ([External](https://arxiv.org/abs/2303.08774)) — Architecture, capabilities, and alignment of GPT-4.
*   **[LLaMA 2 (2023) by Touvron et al.](./resources/KeyPapers/LLaMA_2_2023.pdf)** ([External](https://arxiv.org/abs/2307.09288)) — Open-weight models 7B–70B with safety fine-tuning; foundation for most open-source LLM work.
*   **[Mixtral of Experts (2024) by Mistral AI](./resources/KeyPapers/Mixtral_of_Experts_2024.pdf)** ([External](https://arxiv.org/abs/2401.04088)) — Sparse mixture-of-experts; strong performance with less active compute.
*   **[Mamba: Linear-Time Sequence Modeling (2023) by Gu & Dao](./resources/KeyPapers/Mamba_Linear-Time_Sequence_Modeling_2023.pdf)** ([External](https://arxiv.org/abs/2312.00752)) — State-space model alternative to transformers; linear scaling with sequence length.

### Open Models (2024–2025)

Technical reports from open-weight labs are the most detailed public descriptions of how frontier-scale models are actually built.

*   **[The Llama 3 Herd of Models (2024) by Meta](./resources/KeyPapers/Llama_3_Herd_of_Models_2024.pdf)** ([External](https://arxiv.org/abs/2407.21783)) — A 90-page, end-to-end account of pre-training, post-training and infrastructure for a 405B model.
*   **[DeepSeek-V3 Technical Report (2024)](./resources/KeyPapers/DeepSeek-V3_Technical_Report_2024.pdf)** ([External](https://arxiv.org/abs/2412.19437)) — 671B MoE trained at a fraction of typical cost: multi-head latent attention, FP8 training, multi-token prediction.
*   **[2 OLMo 2 Furious (OLMo 2, 2025) by AI2](./resources/KeyPapers/OLMo_2_2025.pdf)** ([External](https://arxiv.org/abs/2501.00656)) — Fully open: weights, data, code and training logs.
*   **[Qwen3 Technical Report (2025) by Alibaba](./resources/KeyPapers/Qwen3_Technical_Report_2025.pdf)** ([External](https://arxiv.org/abs/2505.09388)) — Dense and MoE models with switchable thinking and non-thinking modes.

### Interpretability

Understanding what is happening *inside* a model: which features it represents and how it computes answers.

*   **[Towards Monosemanticity (2023)](https://transformer-circuits.pub/2023/monosemantic-features)** — Sparse autoencoders decompose neurons into interpretable features.
*   **[Scaling Monosemanticity (2024)](https://transformer-circuits.pub/2024/scaling-monosemanticity/)** / **[Mapping the Mind of a Large Language Model](https://www.anthropic.com/research/mapping-mind-language-model)** — Millions of features extracted from Claude 3 Sonnet.
*   **[On the Biology of a Large Language Model (2025)](https://transformer-circuits.pub/2025/attribution-graphs/biology.html)** ([summary](https://www.anthropic.com/research/tracing-thoughts-language-model)) — Circuit tracing shows models planning ahead (e.g. picking rhymes before writing a line) and doing multi-step reasoning internally.
*   **[Open-source circuit tracing tools](https://www.anthropic.com/research/open-source-circuit-tracing)** — Generate and explore attribution graphs for open-weight models yourself on Neuronpedia.
*   **[Emotion concepts and their function in a large language model](https://www.anthropic.com/research/emotion-concepts-function)** — Anthropic interpretability research on how emotion-related representations affect model behaviour.

### Benchmarks & Measuring Progress

*   **[SWE-bench (2023) by Jimenez et al.](./resources/KeyPapers/SWE-bench_2023.pdf)** ([External](https://arxiv.org/abs/2310.06770)) — Resolve real GitHub issues in real repositories; the standard coding-agent benchmark.
*   **[τ-bench (2024) by Yao et al.](./resources/KeyPapers/Tau-bench_Tool-Agent-User_Interaction_2024.pdf)** ([External](https://arxiv.org/abs/2406.12045)) — Agents must use tools and follow policy while talking with a simulated user.
*   **[Measuring AI Ability to Complete Long Tasks (2025) by METR](./resources/KeyPapers/METR_Measuring_AI_Ability_to_Complete_Long_Tasks_2025.pdf)** ([External](https://arxiv.org/abs/2503.14499)) — The length of task (in human time) that agents complete has been doubling roughly every 7 months.
*   **[Evaluating LLMs: A Comprehensive Survey (2023)](./resources/KeyPapers/Evaluating_LLMs_2023.pdf)** — see Surveys above.

---

## Key Contributors & Resources

### Key Personalities & Labs
*   **Andrej Karpathy**: Founding member of OpenAI and former Director of AI at Tesla, known for his excellent explanations of deep learning concepts.
*   **Andrew Ng**: Co-founder of Google Brain and Coursera, a leading educator in AI and machine learning.
*   **Anthropic**: An AI safety and research company, focused on building reliable, interpretable, and steerable AI systems.
*   **DeepMind**: A subsidiary of Google, known for cutting-edge research in deep learning and reinforcement learning.
*   **Hugging Face**: A company and community building tools for the future of AI, most notably the Transformers library.

### YouTube Channels
*   **[Andrej Karpathy](https://www.youtube.com/@karpathy)**: In-depth lectures on building neural networks from scratch.
*   **[3Blue1Brown](https://www.youtube.com/@3blue1brown)**: Visual and intuitive explanations of complex math topics relevant to AI.
*   **[DeepLearning.AI](https://www.youtube.com/@DeepLearningAI)**: Courses and specializations from Andrew Ng and other experts.
*   **[FreeCodeCamp](https://www.youtube.com/@freecodecamp)**: Comprehensive tutorials on Python, PyTorch, and building LLMs.
*   **[Stanford Online](https://www.youtube.com/@stanfordonline)**: University-level courses on AI, deep learning, and NLP (CS336, CS229, CS224N, CS25).
*   **[Umar Jamil](https://www.youtube.com/@umarjamilai)**: Long-form, from-scratch PyTorch implementations of transformers, LLaMA, diffusion and VLMs.
*   **[Anthropic](https://www.youtube.com/@anthropic-ai)**: Talks on building agents, MCP, interpretability and safety.
*   **[Robert Miles AI Safety](https://www.youtube.com/@RobertMilesAI)**: Accessible explanations of AI alignment problems.

### Free Books, Courses & Reading

*   **Books (free online):**
    *   **[Understanding Deep Learning (Prince, 2023)](https://udlbook.github.io/udlbook/)** — Modern, beautifully illustrated textbook with notebooks; covers transformers and diffusion.
    *   **[Speech and Language Processing, 3rd ed. draft (Jurafsky & Martin)](https://web.stanford.edu/~jurafsky/slp3/)** — The standard NLP textbook, continuously updated for LLMs.
    *   **[Dive into Deep Learning](https://d2l.ai)** — Interactive book with runnable code in PyTorch, JAX and TensorFlow.
    *   **[Deep Learning (Goodfellow, Bengio & Courville)](https://www.deeplearningbook.org)** — The classic theory reference.
*   **Hands-on repositories:**
    *   **[Build a Large Language Model (From Scratch) — Sebastian Raschka](https://github.com/rasbt/LLMs-from-scratch)** — Code for the book; build, pre-train and fine-tune a GPT step by step.
    *   **[LLM Course — Maxime Labonne](https://github.com/mlabonne/llm-course)** — Roadmaps and Colab notebooks for LLM fundamentals, fine-tuning and deployment.
    *   **[nanochat — Andrej Karpathy](https://github.com/karpathy/nanochat)** — A minimal, full-stack ChatGPT-style pipeline (tokenizer → pre-training → SFT → RL → chat UI) you can train yourself.
*   **Blogs:**
    *   **[Lil'Log — Lilian Weng](https://lilianweng.github.io)** — In-depth, well-referenced survey posts on agents, RLHF, diffusion, hallucination and more.
    *   **[Transformer Circuits Thread](https://transformer-circuits.pub)** — Anthropic's interpretability research publications.

---

## How to Contribute

If you know of additional high-quality, freely available resources, please open a pull request or an issue.

## Glossary

**Artificial Intelligence (AI):** The field of creating systems that can perform tasks typically requiring human intelligence, such as reasoning, learning, and problem-solving.
**Machine Learning (ML):** A subset of AI focused on algorithms that learn patterns from data to make predictions or decisions without being explicitly programmed.
**Deep Learning:** A branch of ML using neural networks with many layers to model complex patterns in data.
**Neural Network:** A computational model inspired by the human brain, consisting of interconnected nodes (neurons) that process information in layers.
**Transformer:** A neural network architecture based on self-attention mechanisms, enabling efficient modeling of sequential data. Introduced in "Attention Is All You Need" (2017).
**Attention Mechanism:** A technique allowing models to focus on relevant parts of input sequences when making predictions, crucial for transformers.
**Word Embedding:** A representation of words as dense vectors in continuous space, capturing semantic relationships (e.g., Word2Vec, GloVe).
**Pre-training:** Training a model on a large, generic dataset to learn general features before fine-tuning on a specific task.
**Fine-tuning:** Adapting a pre-trained model to a specific task or dataset by continuing training on new data.
**Large Language Model (LLM):** A neural network trained on vast text corpora to generate and understand human language (e.g., GPT, BERT, T5).
**BERT:** Bidirectional Encoder Representations from Transformers; a transformer-based model pre-trained for language understanding tasks.
**GPT:** Generative Pre-trained Transformer; a family of transformer-based models for text generation and understanding (e.g., GPT-2, GPT-3).
**Few-shot Learning:** The ability of a model to generalize to new tasks given only a few examples.
**RLHF (Reinforcement Learning from Human Feedback):** A training approach where models are optimized using feedback from human evaluators, often for alignment and safety.
**LoRA (Low-Rank Adaptation):** A parameter-efficient fine-tuning method for large models, using low-rank updates to reduce resource requirements.
**FlashAttention:** An efficient implementation of the attention mechanism that reduces memory usage and increases speed.
**Chain-of-Thought Prompting:** A prompting technique that encourages models to reason step-by-step, improving performance on complex tasks.
**Capstone Project:** A comprehensive, practical project that integrates and applies learned skills, often as a final challenge in a curriculum.
**Dataset:** A collection of data used for training or evaluating machine learning models.
**Tokenization:** The process of breaking text into smaller units (tokens), such as words or subwords, for model input.
**Supervised Learning:** ML where models are trained on labeled data (input-output pairs).
**Unsupervised Learning:** ML where models find patterns in unlabeled data.
**Transfer Learning:** Leveraging knowledge from one task or dataset to improve performance on another, often via pre-training and fine-tuning.
**Overfitting:** When a model learns noise or details specific to the training data, reducing its ability to generalize.
**Underfitting:** When a model is too simple to capture underlying patterns in the data, resulting in poor performance.
**RAG (Retrieval-Augmented Generation):** A pattern where a retrieval system fetches relevant documents at query time and passes them as context to an LLM, grounding responses in external knowledge without retraining.
**Vector Database:** A database optimised for storing and searching high-dimensional embedding vectors by similarity (e.g., Chroma, Qdrant, Pinecone, pgvector).
**Embedding:** A dense numerical vector representing the meaning of a piece of text, image, or other data; similar items have vectors that are close together in the embedding space.
**AI Agent:** An LLM system that can take actions — calling tools, APIs, or other models — and iterate through a reasoning loop to complete multi-step goals autonomously.
**Tool Use / Function Calling:** A capability where a model outputs structured calls to external functions (e.g., search, calculator, database query) and incorporates their results into its reasoning.
**DPO (Direct Preference Optimization):** A fine-tuning method that optimises model outputs to match human preferences directly, without training a separate reward model as in RLHF.
**QLoRA:** Combines 4-bit quantization of the base model with LoRA adapters, dramatically reducing GPU memory requirements for fine-tuning large models.
**Mixture of Experts (MoE):** A model architecture where different subsets of parameters ("experts") are activated for different inputs, allowing a very large total parameter count while keeping per-token compute constant.
**Quantization:** Reducing the numerical precision of model weights (e.g., from 32-bit float to 4-bit integer) to shrink memory footprint and speed up inference, with a small quality tradeoff.
**Prompt Engineering:** The practice of crafting input prompts to reliably elicit desired behaviours from an LLM, without changing the model's weights.
**Context Window:** The maximum number of tokens an LLM can process in a single call, encompassing both the input prompt and the generated output.
**Structured Output:** Constraining an LLM's response to a specific format (typically JSON) that can be parsed programmatically, using JSON Schema, tool use, or format parameters.
**Multimodal Model:** An AI model that accepts more than one type of input — typically text combined with images, audio, or video — and reasons over them jointly to produce a response.
**Vision Encoder:** A neural network (often a Vision Transformer or CNN) that converts an image into a sequence of embedding vectors that a language model can process alongside text tokens.
**CLIP:** Contrastive Language-Image Pretraining; a model trained to align image and text embeddings so that an image and its description are close together in the same vector space.
**Reasoning Model:** An LLM trained (typically with reinforcement learning on verifiable problems) to produce an internal chain of thought before answering, trading extra inference-time tokens for accuracy.
**Test-Time Compute:** Computation spent while answering (longer reasoning, multiple samples, search) rather than during training; a second axis for scaling model performance.
**GRPO (Group Relative Policy Optimization):** An RL algorithm that scores a group of sampled answers relative to each other, removing the need for a separate value/critic model. Widely used to train reasoning models.
**Scaling Laws:** Empirical power-law relationships between model loss and parameters, data and compute, used to plan training runs (see Kaplan 2020 and Chinchilla 2022).
**MCP (Model Context Protocol):** An open protocol for connecting AI applications to external tools, resources and prompts through standard servers and clients.
**Agent Skill:** A packaged folder of instructions, scripts and resources that an agent loads on demand when a task needs it.
**Context Engineering:** Deciding what information (instructions, retrieved documents, tool results, memory) goes into the model's context window at each step of an application or agent.
**Eval (Evaluation):** A fixed set of inputs plus a scoring method (code checks, LLM-as-judge or human review) used to measure whether a change to a model, prompt or system improved it.
**LLM-as-Judge:** Using a language model with a rubric to grade other model outputs; must itself be validated against human judgments.
**Speculative Decoding:** Speeding up generation by having a small draft model propose tokens that the large model verifies in parallel.
**KV Cache:** Stored attention keys and values for previous tokens, reused during generation so each new token doesn't recompute the whole sequence.
**RoPE (Rotary Position Embedding):** A positional encoding that rotates query/key vectors by position-dependent angles; used by most modern LLMs.
**Diffusion Model:** A generative model that learns to reverse a gradual noising process, producing images (or audio/video) by iteratively denoising random noise.
**Sparse Autoencoder (SAE):** An interpretability tool that decomposes a model's internal activations into a larger set of sparse, human-interpretable features.
**Token:** The basic unit of text that a language model processes; typically a word fragment (e.g. "transform" + "er"). Most models use Byte-Pair Encoding (BPE) to build their vocabulary of 30k–100k+ tokens.

## License

This repository contains links to publicly available educational resources. The individual resources maintain their own licenses. Please check individual resources for their specific licensing terms.