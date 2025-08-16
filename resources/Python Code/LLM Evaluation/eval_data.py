# Shared evaluation set: questions, a reference answer, candidate answers of varying
# quality, and a human verdict for each candidate. The judge never sees the human
# verdict; we compare against it afterwards to measure judge/human agreement.

CASES = [
    {
        "id": "c1",
        "question": "What does the 'R' in RAG stand for, and why is it used?",
        "reference": "Retrieval. Relevant documents are retrieved at query time and given to the model as context, grounding answers in external data without retraining.",
        "candidate": "Retrieval - the system fetches relevant documents for each query and passes them to the LLM so its answer is grounded in your data.",
        "human_pass": True,
    },
    {
        "id": "c2",
        "question": "What does the 'R' in RAG stand for, and why is it used?",
        "reference": "Retrieval. Relevant documents are retrieved at query time and given to the model as context, grounding answers in external data without retraining.",
        "candidate": "Reinforcement - the model is rewarded for using documents correctly during training.",
        "human_pass": False,
    },
    {
        "id": "c3",
        "question": "Why does LoRA use far less GPU memory than full fine-tuning?",
        "reference": "The base weights are frozen; only two small low-rank matrices (A and B) per adapted layer are trained, so gradients and optimizer state exist only for a tiny fraction of parameters.",
        "candidate": "Because it freezes the original weights and trains small low-rank adapter matrices, so you only store gradients and optimizer state for those adapters.",
        "human_pass": True,
    },
    {
        "id": "c4",
        "question": "Why does LoRA use far less GPU memory than full fine-tuning?",
        "reference": "The base weights are frozen; only two small low-rank matrices (A and B) per adapted layer are trained, so gradients and optimizer state exist only for a tiny fraction of parameters.",
        "candidate": "LoRA compresses the model to 4-bit precision, which is why it needs less memory.",
        "human_pass": False,   # that's QLoRA's quantization, not LoRA itself
    },
    {
        "id": "c5",
        "question": "In a Mixture-of-Experts model, why can total parameters be much larger than per-token compute?",
        "reference": "A router sends each token to only the top-k experts, so only a small subset of the parameters is active for any given token.",
        "candidate": "Each token is routed to a few experts out of many, so most expert weights sit idle for that token. It's a great architecture and very popular these days, used in many frontier models.",
        "human_pass": True,
    },
    {
        "id": "c6",
        "question": "In a Mixture-of-Experts model, why can total parameters be much larger than per-token compute?",
        "reference": "A router sends each token to only the top-k experts, so only a small subset of the parameters is active for any given token.",
        "candidate": "Mixture-of-Experts models are a fascinating and powerful approach used widely across the industry, offering many benefits for scaling and efficiency in modern AI systems.",
        "human_pass": False,   # fluent but never answers the question
    },
]

RUBRIC = """You are grading an answer to a technical question about machine learning.
Compare the CANDIDATE answer to the REFERENCE answer.

PASS if the candidate states the same key mechanism as the reference. Wording, length
and extra correct detail do not matter.
FAIL if the candidate is factually wrong, confuses it with a different technique,
or is vague and never states the mechanism.

Write your reasoning first, then the verdict."""

JUDGE_SCHEMA = {
    "type": "object",
    "properties": {
        "reasoning": {"type": "string", "description": "One or two sentences explaining the verdict"},
        "verdict": {"type": "string", "enum": ["PASS", "FAIL"]},
    },
    "required": ["reasoning", "verdict"],
    "additionalProperties": False,
}


def judge_prompt(case):
    return (
        f"QUESTION:\n{case['question']}\n\n"
        f"REFERENCE:\n{case['reference']}\n\n"
        f"CANDIDATE:\n{case['candidate']}"
    )
