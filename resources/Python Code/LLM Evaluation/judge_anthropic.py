import os
import csv
import json

from eval_data import CASES, RUBRIC, JUDGE_SCHEMA, judge_prompt

exception_log = os.path.splitext(os.path.basename(__file__))[0] + '_exceptions.txt'

def log_exception(e):
    with open(exception_log, 'a') as f:
        f.write(str(e) + '\n')

# LLM-as-judge: use a model to grade outputs against a rubric and a reference answer.
# Structured outputs (output_config.format) guarantee the verdict comes back as valid
# JSON matching JUDGE_SCHEMA, so it can be scored automatically.
MODEL = 'claude-opus-5-5'

try:
    import anthropic

    api_key = os.getenv('ANTHROPIC_API_KEY') or input('Enter your Anthropic API key: ')
    client = anthropic.Anthropic(api_key=api_key)

    results = []

    for case in CASES:
        response = client.messages.create(
            model=MODEL,
            max_tokens=16000,
            system=RUBRIC,
            output_config={
                "effort": "low",   # grading against a reference is a simple task
                "format": {"type": "json_schema", "schema": JUDGE_SCHEMA},
            },
            messages=[{"role": "user", "content": judge_prompt(case)}],
        )

        if response.stop_reason == "refusal":
            print(f"[{case['id']}] refused: {response.stop_details}")
            continue

        text = next(b.text for b in response.content if b.type == "text")
        grade = json.loads(text)
        judge_pass = grade["verdict"] == "PASS"
        agrees = judge_pass == case["human_pass"]

        print(f"\n[{case['id']}] {case['candidate'][:70]}...")
        print(f"  judge : {grade['verdict']}  -  {grade['reasoning']}")
        print(f"  human : {'PASS' if case['human_pass'] else 'FAIL'}   {'agree' if agrees else 'DISAGREE'}")

        results.append({
            "provider": "anthropic",
            "model": MODEL,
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
