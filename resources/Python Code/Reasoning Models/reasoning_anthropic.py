import os
import csv
import time

from problems import PROBLEMS, ANSWER_INSTRUCTION, extract_answer, is_correct

exception_log = os.path.splitext(os.path.basename(__file__))[0] + '_exceptions.txt'

def log_exception(e):
    with open(exception_log, 'a') as f:
        f.write(str(e) + '\n')

# Claude reasoning models think before they answer. On current models thinking is
# "adaptive": the model decides how much to think, and you steer the depth with
# output_config.effort (low | medium | high | xhigh | max). This script runs the same
# problems at two effort levels so you can compare accuracy, latency and token spend.
MODEL = 'claude-opus-5-5'
EFFORT_LEVELS = ['low', 'high']

try:
    import anthropic

    api_key = os.getenv('ANTHROPIC_API_KEY') or input('Enter your Anthropic API key: ')
    client = anthropic.Anthropic(api_key=api_key)

    results = []

    for effort in EFFORT_LEVELS:
        print(f"\n{'#'*60}\n# effort = {effort}\n{'#'*60}")
        for problem in PROBLEMS:
            start = time.time()
            # beta endpoint + fallbacks: if a safety classifier declines the request,
            # the API retries it on a fallback model inside the same call.
            response = client.beta.messages.create(
                model=MODEL,
                max_tokens=16000,
                thinking={"type": "adaptive", "display": "summarized"},  # show a summary of the reasoning
                output_config={"effort": effort},
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
                messages=[{
                    "role": "user",
                    "content": f"{problem['question']}\n\n{ANSWER_INSTRUCTION}",
                }],
            )
            elapsed = time.time() - start

            if response.stop_reason == "refusal":
                print(f"[{problem['id']}] refused: {response.stop_details}")
                continue

            thinking = "".join(b.thinking for b in response.content if b.type == "thinking")
            text = "".join(b.text for b in response.content if b.type == "text")
            predicted = extract_answer(text)
            correct = is_correct(predicted, problem["answer"])

            print(f"\n[{problem['id']}] {problem['question'][:70]}...")
            if thinking:
                print(f"  thinking summary : {thinking[:200].strip()}...")
            print(f"  answer           : {predicted}  ({'correct' if correct else 'WRONG, expected ' + problem['answer']})")
            print(f"  output tokens    : {response.usage.output_tokens}  (includes thinking)")
            print(f"  latency          : {elapsed:.1f}s")

            results.append({
                "provider": "anthropic",
                "model": MODEL,
                "effort": effort,
                "problem_id": problem["id"],
                "expected": problem["answer"],
                "predicted": predicted,
                "correct": correct,
                "output_tokens": response.usage.output_tokens,
                "latency_s": round(elapsed, 2),
            })

    # Summary per effort level
    print(f"\n{'='*60}")
    for effort in EFFORT_LEVELS:
        rows = [r for r in results if r["effort"] == effort]
        if rows:
            acc = sum(r["correct"] for r in rows) / len(rows)
            toks = sum(r["output_tokens"] for r in rows) / len(rows)
            lat = sum(r["latency_s"] for r in rows) / len(rows)
            print(f"effort={effort:<5} accuracy={acc:.0%}  avg output tokens={toks:.0f}  avg latency={lat:.1f}s")

    csv_dir = os.path.join(os.path.dirname(__file__), 'csv')
    os.makedirs(csv_dir, exist_ok=True)
    csv_path = os.path.join(csv_dir, os.path.splitext(os.path.basename(__file__))[0] + '.csv')
    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)
    print(f"\nResults exported to {csv_path}")

except Exception as e:
    print(f"An error occurred. See {exception_log} for details.")
    log_exception(e)
    raise
