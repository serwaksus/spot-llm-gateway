#!/usr/bin/env python3
"""
Harness² Self-Evolving Meta-Optimizer (`harness2/meta_optimizer.py`)!

Closed-loop Harness² evolution cycle:
  1. Fetches real user corrections (`flywheel_events`), `flywheel_pairs`, and failure telemetry
     from `qwen-gateway` (`/harness2/flywheel`, zero secrets!).
  2. Asks our strongest model (`qwen-titan` or `qwen4-35b-pro`) to synthesize 1-2 ultra-concise,
     generalizable engineering rules addressing recurring root causes.
  3. Runs our objective `harness2/golden_bench.py` BEFORE and WITH the candidate rule.
  4. Promotes the rule into `qwen-gateway` (`/harness2/rules`) ONLY IF `pass@1` >= baseline
     with 0 regressions (or dry-runs when `--dry-run` is passed).

Usage:
  python3 harness2/meta_optimizer.py --dry-run
  python3 harness2/meta_optimizer.py --meta-model qwen-titan --eval-model qwen4-35b-abliterated
"""
import argparse
import json
import os
import re
import urllib.request

from golden_bench import GATEWAY_URL, call_chat, load_api_key, run_benchmark


def gw_request(path: str, api_key: str, method: str = "GET", payload: dict | None = None) -> dict:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Authorization": f"Bearer {api_key}"}
    if data is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(f"{GATEWAY_URL}{path}", data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _extract_rule_json(txt: str) -> dict | None:
    if not txt:
        return None
    dec = json.JSONDecoder()
    start = 0
    while True:
        pos = txt.find("{", start)
        if pos < 0:
            return None
        try:
            obj, _ = dec.raw_decode(txt, pos)
            if isinstance(obj, dict) and obj.get("name") and obj.get("rule_text"):
                return obj
        except Exception:
            pass
        start = pos + 1


def propose_rule(meta_model: str, events: list[dict], pairs: list[dict], telemetry: dict, api_key: str) -> dict | None:
    if not events and not pairs:
        print("No flywheel failure events yet — nothing to optimize.")
        return None
    digest = []
    for e in events[:12]:
        digest.append(f"- User correction: {e['user_correction'][:200]} (after: {e['prev_asst'][:160]})")
    for p in pairs[:6]:
        digest.append(f"- Escalation ({p['source']}): task={p['prompt_ctx'][:180]}")
    prompt = (
        "You are a Harness² Meta-Engineer analyzing recurring failures of an AI coding/ops agent.\n"
        f"Telemetry: {json.dumps(telemetry)}\n"
        "Recent failure/correction samples:\n" + "\n".join(digest) + "\n\n"
        "Propose ONE concise, high-leverage, generalizable rule (<= 180 chars) that prevents the most frequent recurring mistake.\n"
        'Return ONLY valid JSON: {"name": "short_snake_id", "scope": "global", "rule_text": "..."}'
    )
    msg, _ = call_chat(meta_model, [{"role": "user", "content": prompt}], api_key, max_tokens=1024)
    txt = (msg.get("content") or msg.get("reasoning_content") or "").strip()
    return _extract_rule_json(txt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta-model", default="deepseek-v4.1-max")
    ap.add_argument("--eval-model", default="deepseek-v4.1-flash-1214")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--min-delta", type=float, default=0.0, help="Minimum pass@1 improvement to promote")
    args = ap.parse_args()

    api_key = load_api_key()
    fw = gw_request("/harness2/flywheel?limit=40", api_key)
    events, pairs = fw.get("events") or [], fw.get("pairs") or []
    h2 = fw.get("harness2") or {}
    print(f"Loaded flywheel: {len(events)} events, {len(pairs)} on-policy pairs | telemetry={h2.get('telemetry')}", flush=True)

    cand = propose_rule(args.meta_model, events, pairs, h2.get("telemetry") or {}, api_key)
    if not cand:
        print("No candidate rule generated.")
        return
    print("Candidate Harness² rule:", json.dumps(cand, ensure_ascii=False), flush=True)
    if args.dry_run:
        return

    print(f"\n=== Baseline Golden Bench ({args.eval_model}) ===", flush=True)
    base = run_benchmark(args.eval_model)
    print(f"\n=== Candidate Golden Bench (+ rule `{cand['name']}`) ===", flush=True)
    trial = run_benchmark(args.eval_model, system_extra=f"<qwen_harness_rules>\n- ({cand['name']}) {cand['rule_text']}\n</qwen_harness_rules>")

    delta = round(trial["pass_at_1"] - base["pass_at_1"], 1)
    # Check zero regressions on previously passing tasks
    base_ok = {r["id"] for r in base["results"] if r["ok"]}
    trial_ok = {r["id"] for r in trial["results"] if r["ok"]}
    regressions = sorted(base_ok - trial_ok)
    print(f"\nMETA-GATE: base={base['pass_at_1']}% -> trial={trial['pass_at_1']}% (delta={delta:+.1f}%, regressions={regressions})")

    if delta >= args.min_delta and not regressions:
        res = gw_request("/harness2/rules", api_key, method="POST", payload={
            "name": cand["name"],
            "scope": cand.get("scope", "global"),
            "rule_text": cand["rule_text"],
            "score_delta": delta,
            "active": True,
        })
        print("PROMOTED Harness² rule live:", res)
    else:
        print("REJECTED candidate rule (failed zero-regression gate).")


if __name__ == "__main__":
    main()
