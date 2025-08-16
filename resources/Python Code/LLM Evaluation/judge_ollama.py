import os
import csv
import json
import requests

from eval_data import CASES, RUBRIC, JUDGE_SCHEMA, judge_prompt

exception_log = os.path.splitext(os.path.basename(__file__))[0] + '_exceptions.txt'

def log_exception(e):
    with open(exception_log, 'a') as f:
        f.write(str(e) + '\n')

# Same judge, running on a local model. Passing a JSON Schema as "format" makes
# Ollama constrain the output to that schema. Smaller local judges usually agree
# with humans less often; the agreement score shows you by how much.

try:
    default_base = 'http://localhost:11434'
    base_url = input(f'Enter Ollama base URL [{default_base}]: ').strip() or default_base
    model = input('Judge model [qwen3:8b]: ').strip() or 'qwen3:8b'

    results = []

    for case in CASES:
        resp = requests.post(
            f'{base_url}/api/chat',
            json={
                "model": model,
                "stream": False,
                "format": JUDGE_SCHEMA,   # schema-constrained JSON
                "messages": [
                    {"role": "system", "content": RUBRIC},
                    {"role": "user", "content": judge_prompt(case)},
                ],
            },
            timeout=600,
        )
        resp.raise_for_status()
        grade = json.loads(resp.json()["message"]["content"])
        judge_pass = grade["verdict"] == "PASS"
        agrees = judge_pass == case["human_pass"]

        print(f"\n[{case['id']}] {case['candidate'][:70]}...")
        print(f"  judge : {grade['verdict']}  -  {grade['reasoning']}")
        print(f"  human : {'PASS' if case['human_pass'] else 'FAIL'}   {'agree' if agrees else 'DISAGREE'}")

        results.append({
            "provider": "ollama",
            "model": model,
            "case_id": case["id"],
            "judge_verdict": grade["verdict"],
            "human_verdict": "PASS" if case["human_pass"] else "FAIL",
            "agrees": agrees,
            "reasoning": grade["reasoning"],
        })

    agreement = sum(r["agrees"] for r in results) / len(results)
    print(f"\n{'='*60}\nJudge/human agreement: {agreement:.0%} ({sum(r['agrees'] for r in results)}/{len(results)})")

    csv_dir = os.path.join(os.path.dirname(__file__), 'csv')
    os.makedirs(csv_dir, exist_ok=True)
    csv_path = os.path.join(csv_dir, os.path.splitext(os.path.basename(__file__))[0] + '.csv')
    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)
    print(f"Results exported to {csv_path}")

except Exception as e:
    print(f"An error occurred. See {exception_log} for details.")
    log_exception(e)
    raise
