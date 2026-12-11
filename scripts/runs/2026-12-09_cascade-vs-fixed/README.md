# cascade-vs-fixed (2026-12-09)

**Intent:** measure per-step routing in PromptChain. A `cascade` step runs the Ralph ladder
cheapest first and keeps the first answer that passes the task's own tests. The fixed arm runs
one tier (the baseline) for every task. Both arms use one objective check: the MBPP asserts run
against the generated code in a subprocess.

**Trigger:** PRD `model_routing_flywheel_2026-11-27`, task T6. Gyasi chose PromptChain as the
first harness and `cloud-top` (kimi-k3, thinking on) as the baseline.

**Data:** MBPP sanitized test split, 257 tasks, pulled from the Hugging Face datasets server:

```bash
for o in 0 100 200; do
  curl -s "https://datasets-server.huggingface.co/rows?dataset=google-research-datasets/mbpp&config=sanitized&split=test&offset=$o&length=100" -o rows-$o.json
done
python3 -c "import json,glob; json.dump([r['row'] for f in sorted(glob.glob('rows-*.json')) for r in json.load(open(f))['rows']], open('mbpp-sanitized-test.json','w'))"
```

**Run:**

```bash
python3 scripts/runs/2026-12-09_cascade-vs-fixed/run.py \
  --data mbpp-sanitized-test.json --tiers ~/.dev-kid/ralph-tiers.json \
  --ladder local-fast,local-think,cloud-mid,cloud-mid-think,cloud-top --baseline cloud-top \
  --api-base <governor ollama URL> --limit 5 --out results.jsonl
```

Models and thinking switches come from `ralph-tiers.json` (the `artisan` role). The script
names no model. Each routed run goes to `llm-snitch route-log` (source `promptchain-mbpp`).

When the governor refuses a local model for lack of free memory (`model_too_large`), the tier
waits 120 s and retries, up to 30 times. The routed arm then climbs only on a failed test.

**Expected output:** one `[i/N]` progress line per task with both arms' results and an ETA.
At the end it prints a JSON summary per arm: tasks passed, wall time and answering tier. Per
model it adds the calls, completion tokens, reasoning characters, seconds and errors.
`results.jsonl` holds one row per task and arm, with every call.

**Pilot (5 tasks, 0-4):** both arms passed 5 of 5. The routed arm answered every task on
`local-fast` (ornith-1.5-35b, thinking off, 0 reasoning characters): 5 calls, 397 output
tokens, 7.6 s model time. The fixed arm: 5 kimi-k3 calls with thinking on (180-1,394
reasoning characters), 1,638 output tokens, 13.8 s model time.
