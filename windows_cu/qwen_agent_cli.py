#!/usr/bin/env python3
"""
Standalone Autonomous Coding CLI Agent (`qwen_agent_cli.py`) powered by Qwen Gateway v5.9.0 + Super-Harness!

Runs a true Verification-Gated Agent Loop ("Done means verify_gate is GREEN"):
  1. Turn 1 automatically builds `repo_map` (PageRank AST architecture map)
  2. Executes edits via `safe_edit_file` (atomic + AST/ruff check + auto-rollback)
  3. Runs commands via `run_utf8_cmd` (zero PowerShell quoting bugs!)
  4. Never stops until `verify_gate` passes (or max_turns reached); uses `qwen-apex` so stuck loops
     auto-escalate from L4 `Qwen4-35B` to A100 `Ornith-1.5-122B`!

Usage:
  python qwen_agent_cli.py "Fix UTF-8 handling in parser.py" --repo . --verify "pytest -q" --model qwen-apex
"""
import argparse
import json
import os
import sys
import urllib.request
from pathlib import Path

from super_harness_mcp import TOOLS, handle_tool, tool_repo_map, tool_verify_gate, _load_gw_key

OPENAI_TOOLS = [
    {"type": "function", "function": {"name": t["name"], "description": t["description"], "parameters": t["inputSchema"]}}
    for t in TOOLS if t["name"] != "worktree_best_of_n"
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task", help="Engineering task description")
    ap.add_argument("--repo", default=".")
    ap.add_argument("--verify", default="", help="Verification command (auto-detected if omitted)")
    ap.add_argument("--model", default="deepseek-v4.1-flash-1214")
    ap.add_argument("--max-turns", type=int, default=14)
    args = ap.parse_args()

    api_key = _load_gw_key()
    if not api_key:
        print("ERROR: Set QWEN_API_KEY or create ~/.config/qwen4-gateway/api_key", file=sys.stderr)
        sys.exit(2)
    gw_url = os.environ.get("QWEN_GATEWAY_URL", "https://your-gateway.example.com")
    repo = str(Path(args.repo).expanduser().resolve())
    rmap = tool_repo_map(repo, max_chars=5500).get("map", "")

    messages = [
        {
            "role": "system",
            "content": (
                f"You are an autonomous software engineer working inside `{repo}`. "
                "Always edit files via `safe_edit_file` (never via shell redirection) and verify via `verify_gate` BEFORE claiming done.\n\n"
                f"{rmap}"
            ),
        },
        {"role": "user", "content": args.task + (f"\n\nVerification command: `{args.verify}`" if args.verify else "")},
    ]

    for turn in range(1, args.max_turns + 1):
        req = urllib.request.Request(
            f"{gw_url}/v1/chat/completions",
            data=json.dumps({"model": args.model, "messages": messages, "tools": OPENAI_TOOLS, "temperature": 0.3}).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
        )
        with urllib.request.urlopen(req, timeout=300) as resp:
            backend = resp.headers.get("X-Qwen-Backend", "")
            esc = resp.headers.get("X-Qwen-Escalated", "")
            data = json.loads(resp.read().decode("utf-8"))
        msg = (data.get("choices") or [{}])[0].get("message") or {}
        tcs = msg.get("tool_calls") or []
        print(f"\n[Turn {turn}/{args.max_turns} | {backend}{' ESC=' + esc if esc else ''}] tools={len(tcs)}", flush=True)
        asst_msg = {"role": "assistant", "content": msg.get("content")}
        if tcs:
            asst_msg["tool_calls"] = tcs
            if msg.get("reasoning_content"):
                asst_msg["reasoning_content"] = msg["reasoning_content"]
        messages.append(asst_msg)

        if not tcs:
            # Enforce Verification Gate before exiting!
            vg = tool_verify_gate(repo, args.verify)
            print(f"[VERIFY GATE] {vg.get('status')} (exit={vg.get('exit_code')})", flush=True)
            if vg.get("ok"):
                print("\n=== FINAL ANSWER ===\n" + (msg.get("content") or ""))
                sys.exit(0)
            for prev in messages:
                if prev.get("role") == "assistant" and "reasoning_content" in prev:
                    prev.pop("reasoning_content", None)
            messages.append({
                "role": "user",
                "content": f"[Automated Verification Gate FAILED (`{vg.get('verify_cmd')}`, exit={vg.get('exit_code')})]:\n{(vg.get('stdout') or '')[-1500:]}\n{(vg.get('stderr') or '')[-1500:]}\nFix the remaining failure and re-verify.",
            })
            continue

        for tc in tcs:
            fn = tc.get("function") or {}
            tname = fn.get("name", "")
            try:
                targs = json.loads(fn.get("arguments") or "{}")
            except Exception:
                targs = {}
            if tname in ("repo_map", "verify_gate") and "root_dir" not in targs:
                targs["root_dir"] = repo
            if tname == "run_utf8_cmd" and "cwd" not in targs:
                targs["cwd"] = repo
            content, is_err = handle_tool(tname, targs)
            out_txt = content[0]["text"] if content else ""
            print(f"  -> {tname} ({'ERR' if is_err else 'OK'}): {out_txt[:140].replace(chr(10), ' ')}", flush=True)
            messages.append({"role": "tool", "tool_call_id": tc.get("id", "call_0"), "content": out_txt})

    print("Reached max_turns without GREEN verify_gate.", file=sys.stderr)
    sys.exit(1)


if __name__ == "__main__":
    main()
