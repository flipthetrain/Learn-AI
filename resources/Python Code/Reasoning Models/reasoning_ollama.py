import os
import csv
import time
import requests

from problems import PROBLEMS, ANSWER_INSTRUCTION, extract_answer, is_correct

exception_log = os.path.splitext(os.path.basename(__file__))[0] + '_exceptions.txt'

def log_exception(e):
    with open(exception_log, 'a') as f:
        f.write(str(e) + '\n')

# Open-weight reasoning models (DeepSeek-R1 distills, Qwen3, gpt-oss, ...) can run
# locally with Ollama. Passing "think": true asks Ollama to separate the model's
# reasoning into message.thinking; "think": false skips it on models that allow that.
# This script runs each problem with thinking on and off so you can compare.
#
#   ollama pull qwen3:8b      (or deepseek-r1:8b)

try:
    default_base = 'http://localhost:11434'
    base_url = input(f'Enter Ollama base URL [{default_base}]: ').strip() or default_base
    model = input('Reasoning model [qwen3:8b]: ').strip() or 'qwen3:8b'

    results = []

    for think in [False, True]:
        print(f"\n{'#'*60}\n# think = {think}\n{'#'*60}")
        for problem in PROBLEMS:
            start = time.time()
            resp = requests.post(
                f'{base_url}/api/chat',
                json={
                    "model": model,
                    "stream": False,
                    "think": think,
                    "messages": [{
                        "role": "user",
                        "content": f"{problem['question']}\n\n{ANSWER_INSTRUCTION}",
                    }],
                },
                timeout=600,
            )
            resp.raise_for_status()
            data = resp.json()
            elapsed = time.time() - start

            thinking = data["message"].get("thinking", "") or ""
            text = data["message"]["content"]
            predicted = extract_answer(text)
            correct = is_correct(predicted, problem["answer"])

            print(f"\n[{problem['id']}] {problem['question'][:70]}...")
            if thinking:
                print(f"  thinking         : {thinking[:200].strip()}...")
            print(f"  answer           : {predicted}  ({'correct' if correct else 'WRONG, expected ' + problem['answer']})")
            print(f"  output tokens    : {data.get('eval_count')}")
            print(f"  latency          : {elapsed:.1f}s")

            results.append({
                "provider": "ollama",
                "model": model,
                "effort": "think" if think else "no-think",
                "problem_id": problem["id"],
                "expected": problem["answer"],
                "predicted": predicted,
                "correct": correct,
                "output_tokens": data.get("eval_count"),
                "latency_s": round(elapsed, 2),
            })

    print(f"\n{'='*60}")
    for mode in ["no-think", "think"]:
        rows = [r for r in results if r["effort"] == mode]
        acc = sum(r["correct"] for r in rows) / len(rows)
        print(f"{mode:<9} accuracy={acc:.0%}")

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
