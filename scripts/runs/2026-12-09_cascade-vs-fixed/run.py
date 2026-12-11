"""cascade-vs-fixed — MBPP tasks: a cascade over the Ralph ladder against one fixed tier.

Both arms answer each task once per tier they run. One objective check grades every
answer: the task's own assert tests run against the generated code. The routed arm
is a PromptChain ``cascade`` over the ladder tiers, cheapest first, and sends each run to
``llm-snitch route-log``. The fixed arm runs only the baseline tier. Models, thinking
switches and tier order come from ralph-tiers.json; this script names no model.
"""
from promptchain.observability import init_mlflow; init_mlflow()

import argparse
import asyncio
import json
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import litellm

from promptchain import PromptChain
from promptchain.utils.cascade import CascadeExhausted, cascade, route_log_sink

CHECK_TIMEOUT_SEC = 15
# The governor refuses a local model while the Mac lacks free memory and asks for a
# retry after 120 s. The routed arm waits instead of escalating, so a climb always
# means a failed test.
REFUSAL_MARK = "model_too_large"
REFUSAL_WAIT_SEC = 120
REFUSAL_MAX_WAITS = 30
CALLS: list = []


def load_ladder(path: Path, names: list, baseline: str):
    tiers = {t["name"]: t for t in json.loads(path.read_text())["tiers"]}
    for n in [*names, baseline]:
        if n not in tiers or "artisan" not in (tiers[n].get("models") or {}):
            raise SystemExit(f"tier {n!r} is not a model tier in {path}")
    return tiers


def make_tier(tier: dict, api_base: str):
    model = tier["models"]["artisan"].split("/", 1)[1]
    think = (tier.get("think") or {}).get("artisan")
    params = {"api_base": api_base}
    if think is not None:
        params["think"] = think

    async def _run(prompt: str) -> str:
        t0 = time.time()
        call = {"model": model, "think": think, "refusal_waits": 0}
        CALLS.append(call)
        while True:
            try:
                resp = await litellm.acompletion(model=f"ollama_chat/{model}",
                                                 messages=[{"role": "user", "content": prompt}], **params)
                break
            except Exception as e:
                if REFUSAL_MARK in str(e) and call["refusal_waits"] < REFUSAL_MAX_WAITS:
                    call["refusal_waits"] += 1
                    print(f"  governor refused {model} (no free memory); wait {call['refusal_waits']}"
                          f"/{REFUSAL_MAX_WAITS}, {REFUSAL_WAIT_SEC}s", flush=True)
                    await asyncio.sleep(REFUSAL_WAIT_SEC)
                    continue
                call.update(error=f"{type(e).__name__}: {e}"[:300], seconds=round(time.time() - t0, 2))
                raise
        msg, usage = resp.choices[0].message, getattr(resp, "usage", None)
        call.update(prompt_tokens=getattr(usage, "prompt_tokens", None),
                    completion_tokens=getattr(usage, "completion_tokens", None),
                    reasoning_chars=len(getattr(msg, "reasoning_content", None) or ""),
                    finish_reason=resp.choices[0].finish_reason,
                    seconds=round(time.time() - t0, 2))
        if resp.choices[0].finish_reason == "length" or not (msg.content or "").strip():
            raise ValueError(f"truncated or empty reply (finish_reason={call['finish_reason']})")
        return msg.content

    _run.__name__ = tier["name"]
    return _run


def prompt_for(task: dict) -> str:
    tests = "\n".join(task["test_list"])
    return (f"{task['prompt']}\nYour code must pass these tests:\n{tests}\n"
            "Reply with the complete Python code in one ```python block.")


def extract_code(text: str) -> str:
    blocks = re.findall(r"```(?:python|py)?[ \t]*\n(.*?)```", text, re.S)
    return max(blocks, key=len) if blocks else text


def make_check(task: dict):
    def _check(_input: str, output: str):
        src = "\n".join(task["test_imports"]) + "\n" + extract_code(output) + "\n\n" + \
            "\n".join(task["test_list"]) + "\n"
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "solution_test.py"
            f.write_text(src)
            try:
                p = subprocess.run([sys.executable, "-I", str(f)], cwd=d, capture_output=True,
                                   text=True, timeout=CHECK_TIMEOUT_SEC)
            except subprocess.TimeoutExpired:
                return False, f"tests timed out after {CHECK_TIMEOUT_SEC}s"
        if p.returncode == 0:
            return True, "tests pass"
        return False, (p.stderr.strip().splitlines() or ["exit %d" % p.returncode])[-1][:200]
    return _check


async def run_task(task, ladder, baseline_tier, sink):
    check = make_check(task)
    prompt = prompt_for(task)
    rows = []

    CALLS.clear()
    step = cascade(ladder, check=check, name=f"mbpp-{task['task_id']}",
                   labels=[t.__name__ for t in ladder], on_result=sink)
    chain = PromptChain(models=[], instructions=[step], verbose=False)
    t0 = time.time()
    try:
        await chain.process_prompt_async(prompt)
    except CascadeExhausted:
        pass
    r = step.last_result
    rows.append({"arm": "routed", "task_id": task["task_id"], "passed": r.output is not None,
                 "answered_by": r.answered_by, "wall_s": round(time.time() - t0, 2),
                 "attempts": [{"tier": a.label, "passed": a.passed, "reason": a.reason,
                               "error": a.error} for a in r.attempts],
                 "calls": list(CALLS)})

    CALLS.clear()
    t0 = time.time()
    try:
        out = await baseline_tier(prompt)
        passed, reason = check(prompt, out)
        err = None
    except Exception as e:  # a failed baseline call is a failed task, recorded with its error
        passed, reason, err = False, "tier raised", f"{type(e).__name__}: {e}"[:300]
    rows.append({"arm": "fixed", "task_id": task["task_id"], "passed": passed,
                 "answered_by": baseline_tier.__name__ if passed else None,
                 "wall_s": round(time.time() - t0, 2),
                 "attempts": [{"tier": baseline_tier.__name__, "passed": passed, "reason": reason,
                               "error": err}],
                 "calls": list(CALLS)})
    return rows


def summarize(rows):
    out = {}
    for arm in ("routed", "fixed"):
        rs = [r for r in rows if r["arm"] == arm]
        calls = [c for r in rs for c in r["calls"]]
        by_model = {}
        for c in calls:
            m = by_model.setdefault(c["model"], {"calls": 0, "completion_tokens": 0,
                                                 "reasoning_chars": 0, "seconds": 0.0, "errors": 0})
            m["calls"] += 1
            m["completion_tokens"] += c.get("completion_tokens") or 0
            m["reasoning_chars"] += c.get("reasoning_chars") or 0
            m["seconds"] = round(m["seconds"] + (c.get("seconds") or 0), 1)
            m["errors"] += 1 if "error" in c else 0
        answered = {}
        for r in rs:
            answered[r["answered_by"] or "none"] = answered.get(r["answered_by"] or "none", 0) + 1
        out[arm] = {"tasks": len(rs), "passed": sum(r["passed"] for r in rs),
                    "wall_s": round(sum(r["wall_s"] for r in rs), 1),
                    "answered_by": answered, "by_model": by_model}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", required=True, help="MBPP sanitized test rows (JSON list)")
    ap.add_argument("--tiers", required=True, help="ralph-tiers.json")
    ap.add_argument("--ladder", required=True, help="comma-separated tier names, cheapest first")
    ap.add_argument("--baseline", required=True, help="tier name for the fixed arm")
    ap.add_argument("--api-base", required=True, help="Ollama endpoint (the Atelier governor)")
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--limit", type=int, required=True)
    ap.add_argument("--out", required=True, help="results JSONL")
    a = ap.parse_args()

    names = [n.strip() for n in a.ladder.split(",") if n.strip()]
    tiers = load_ladder(Path(a.tiers), names, a.baseline)
    ladder = [make_tier(tiers[n], a.api_base) for n in names]
    baseline = make_tier(tiers[a.baseline], a.api_base)
    sink = route_log_sink(source="promptchain-mbpp", project="cascade-vs-fixed")
    tasks = json.loads(Path(a.data).read_text())[a.offset:a.offset + a.limit]

    rows, t_start = [], time.time()
    with open(a.out, "a") as fh:
        for i, task in enumerate(tasks, 1):
            task_rows = asyncio.run(run_task(task, ladder, baseline, sink))
            for r in task_rows:
                fh.write(json.dumps(r) + "\n")
            fh.flush()
            rows.extend(task_rows)
            done = time.time() - t_start
            eta = done / i * (len(tasks) - i)
            rt, fx = task_rows
            print(f"[{i}/{len(tasks)}] task {task['task_id']}: routed={'PASS' if rt['passed'] else 'FAIL'}"
                  f" via {rt['answered_by']} ({len(rt['calls'])} calls, {rt['wall_s']}s) | "
                  f"fixed={'PASS' if fx['passed'] else 'FAIL'} ({fx['wall_s']}s) | "
                  f"elapsed {done:.0f}s, ETA {eta:.0f}s", flush=True)
    print(json.dumps(summarize(rows), indent=2), flush=True)


if __name__ == "__main__":
    main()
