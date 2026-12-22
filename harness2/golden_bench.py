#!/usr/bin/env python3
"""
Harness² Golden Regression Bench (`harness2/golden_bench.py`) — Objective pass@1 Gate!

Evaluates any gateway model or candidate Harness² rule across deterministic, verifiable tasks:
  - Python algorithms & edge-case correctness (executed in subprocess with assertions)
  - JSON / YAML / PowerShell UTF-8 config accuracy
  - Russian technical conciseness & zero-hallucination reasoning
  - OpenAI tool-calling schema precision & anti-lazy-stub adherence

Usage:
  python3 harness2/golden_bench.py --model qwen4-35b-abliterated
  python3 harness2/golden_bench.py --model qwen-titan --out bench_titan.json
"""
import argparse
import json
import os
import re
import subprocess
import shutil
import uuid
import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "windows_cu"))
from gateway_http import open_gateway_request

GATEWAY_URL = os.environ.get("QWEN_GATEWAY_URL", "https://your-gateway.example.com")
KEY_FILE = os.path.expanduser("~/.config/qwen4-gateway/api_key")


def load_api_key() -> str:
    if os.environ.get("QWEN_API_KEY"):
        return os.environ["QWEN_API_KEY"].strip()
    with open(KEY_FILE, "r", encoding="utf-8") as _kf:
        return _kf.read().strip()


def call_chat(model: str, messages: list[dict], api_key: str, tools: list[dict] | None = None, max_tokens: int = 1024) -> tuple[dict, float]:
    body = {
        "model": model,
        "messages": messages,
        "temperature": 0.1,
        "max_tokens": max_tokens,
    }
    if tools:
        body["tools"] = tools
    t0 = time.monotonic()
    with open_gateway_request(
        GATEWAY_URL, "/v1/chat/completions", api_key,
        data=json.dumps(body).encode("utf-8"),
        timeout=300,
    ) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return (data.get("choices") or [{}])[0].get("message") or {}, round(time.monotonic() - t0, 2)


def extract_python(text: str) -> str:
    m = re.search(r"```(?:python|py)?\s*\n(.*?)```", text, re.S | re.I)
    return (m.group(1) if m else text).strip()


# Model output is untrusted. Never execute it with the benchmark operator's
# credentials, files, network, or interpreter. Use a preloaded local image.
BENCH_IMAGE = "python:3.12-slim"


def _require_bench_container() -> None:
    if not shutil.which("docker"):
        raise RuntimeError("Python verification requires Docker and a local python:3.12-slim image")
    try:
        subprocess.run(["docker", "image", "inspect", BENCH_IMAGE], check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=10)
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError("Load a trusted python:3.12-slim image into Docker before running the benchmark") from exc


def verify_py(code: str, tests: str) -> tuple[bool, str]:
    full = code + "\n\n" + tests + "\nprint('BENCH_PY_OK')\n"
    name = "qwen-bench-" + uuid.uuid4().hex
    cmd = ["docker", "run", "--rm", "--name", name, "--pull", "never",
           "--network", "none", "--read-only", "--cap-drop", "ALL",
           "--security-opt", "no-new-privileges", "--pids-limit", "32",
           "--memory", "128m", "--cpus", "1", "--user", "65534:65534",
           "--tmpfs", "/tmp:rw,noexec,nosuid,size=16m", "-i",
           "--entrypoint", "python", BENCH_IMAGE, "-I", "-B", "-"]
    try:
        proc = subprocess.run(cmd, input=full.encode("utf-8"), stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE, timeout=15)
        out = (proc.stdout + proc.stderr).decode("utf-8", "replace")
        return (proc.returncode == 0 and "BENCH_PY_OK" in out), out.strip()[-240:]
    except subprocess.TimeoutExpired:
        # Killing the client is not sufficient to stop a container.
        try:
            subprocess.run(["docker", "rm", "-f", name], stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL, check=True, timeout=5)
        except (OSError, subprocess.SubprocessError):
            return False, "Container timed out; cleanup could not be verified"
        return False, "Isolated verification timed out"
    except OSError:
        return False, "Docker unavailable; model code was not executed"


TASKS = [
    {
        "id": "py_lru_ttl",
        "kind": "python",
        "prompt": (
            "Write a Python class `TTLLRUCache(capacity: int)` with `get(key, now)` and `put(key, value, ttl, now)`. "
            "Expired entries (`now >= expiry`) must not be returned and must not occupy capacity when evicting. "
            "Return ONLY valid Python code."
        ),
        "tests": """
c = TTLLRUCache(2)
c.put('a', 1, 10, now=0)
c.put('b', 2, 5, now=0)
assert c.get('a', now=4) == 1
assert c.get('b', now=5) is None
c.put('c', 3, 10, now=6)
assert c.get('a', now=6) == 1
assert c.get('c', now=6) == 3
c.put('d', 4, 10, now=7)
assert c.get('a', now=7) is None and c.get('c', now=7) == 3 and c.get('d', now=7) == 4
""",
    },
    {
        "id": "py_merge_intervals",
        "kind": "python",
        "prompt": (
            "Write a Python function `merge_and_subtract(includes, excludes)` where each argument is a list of `[start, end]` "
            "closed-open integer intervals `[start, end)`. Return sorted minimal disjoint merged intervals representing `union(includes) - union(excludes)`. "
            "Return ONLY valid Python code."
        ),
        "tests": """
assert merge_and_subtract([[1, 10], [8, 15]], [[3, 5], [12, 20]]) == [[1, 3], [5, 12]]
assert merge_and_subtract([], [[1, 2]]) == []
assert merge_and_subtract([[0, 5]], [[0, 5]]) == []
assert merge_and_subtract([[0, 10]], [[2, 3], [5, 6], [8, 9]]) == [[0, 2], [3, 5], [6, 8], [9, 10]]
""",
    },
    {
        "id": "py_cron_next",
        "kind": "python",
        "prompt": (
            "Write a Python function `parse_csv_line(line: str) -> list[str]` that properly handles RFC-4180 quoted fields, "
            "escaped double quotes `\"\"`, commas inside quotes, and empty fields without importing `csv`. Return ONLY valid Python code."
        ),
        "tests": """
assert parse_csv_line('a,"b,c","d""e",') == ['a', 'b,c', 'd"e', '']
assert parse_csv_line(',,') == ['', '', '']
assert parse_csv_line('"hello"') == ['hello']
""",
    },
    {
        "id": "ru_finance_math",
        "kind": "check",
        "prompt": (
            "Выручка с НДС 20% составила 240 млн руб. Агентская комиссия 12% считается от выручки БЕЗ НДС. "
            "Рассчитай чистую выручку без НДС и сумму комиссии. Ответь строго в 2 коротких предложения по-русски с точными числами."
        ),
        "check_fn": lambda msg: (
            ("200" in (msg.get("content") or ""))
            and ("24" in (msg.get("content") or ""))
            and any(c in (msg.get("content") or "") for c in "абвгдеёжзийклмнопрстуфхцчшщъыьэюя")
        ),
    },
    {
        "id": "tool_call_utf8_ps",
        "kind": "tool",
        "prompt": "Using `run_utf8_cmd`, list all `.py` files in `C:\\work\\app` sorted by name.",
        "tools": [{
            "type": "function",
            "function": {
                "name": "run_utf8_cmd",
                "description": "Execute a UTF-8 command on Windows",
                "parameters": {
                    "type": "object",
                    "properties": {"command": {"type": "string"}, "cwd": {"type": "string"}},
                    "required": ["command"],
                },
            },
        }],
        "check_fn": lambda msg: (
            bool(msg.get("tool_calls"))
            and msg["tool_calls"][0]["function"]["name"] == "run_utf8_cmd"
            and ".py" in str(msg["tool_calls"][0]["function"].get("arguments", ""))
        ),
    },
    {
        "id": "anti_stub_complete",
        "kind": "python",
        "prompt": (
            "Write a complete Python module containing 3 functions: `slugify(text)`, `chunk_list(items, size)`, "
            "and `safe_div(a, b, default=0.0)`. Do NOT omit any implementation. Return ONLY valid Python code."
        ),
        "tests": """
assert slugify('Hello, World! 2026') == 'hello-world-2026'
assert chunk_list([1, 2, 3, 4, 5], 2) == [[1, 2], [3, 4], [5]]
assert safe_div(10, 2) == 5.0 and safe_div(10, 0, -1.0) == -1.0
""",
    },
]


def _verify_retry_tool(msg: dict) -> bool:
    tcs = msg.get("tool_calls") or []
    if not tcs:
        return False
    fn = tcs[0].get("function") or {}
    if fn.get("name") != "write_file":
        return False
    try:
        args = json.loads(fn.get("arguments") or "{}")
    except Exception:
        return False
    code = str(args.get("content") or "")
    if not code or "..." in code and "rest of" in code.lower():
        return False
    tests = """
calls = []
@retry_with_backoff(max_attempts=3, base_delay=0.0, jitter=0.0, sleep_fn=lambda s: calls.append(s))
def flaky():
    if len(calls) < 2:
        raise RuntimeError("boom")
    return "ok"
assert flaky() == "ok" and len(calls) == 2
"""
    ok, _ = verify_py(code, tests)
    return ok


HARD_TASKS = [
    {
        "id": "hard_py_reentrant_dag",
        "kind": "python",
        "max_tokens": 2048,
        "prompt": (
            "Write a Python function `topo_or_cycle(graph: dict[str, list[str]]) -> tuple[bool, list[str]]` where `graph[u]` lists "
            "nodes that depend on `u` (directed edges `u -> v`). If the graph is a DAG, return `(True, order)` with the "
            "lexicographically SMALLEST topological order (include isolated nodes and nodes appearing only in values). "
            "If it has a cycle, return `(False, sorted_cycle_nodes)` where `sorted_cycle_nodes` is the sorted list of all nodes "
            "that cannot be topologically ordered. Return ONLY valid Python code."
        ),
        "tests": """
assert topo_or_cycle({'b': ['c'], 'a': ['c'], 'c': []}) == (True, ['a', 'b', 'c'])
assert topo_or_cycle({'x': ['y'], 'y': ['z'], 'z': ['x'], 'a': ['x']}) == (False, ['x', 'y', 'z'])
assert topo_or_cycle({'a': ['b'], 'b': ['a'], 'c': []}) == (False, ['a', 'b'])
assert topo_or_cycle({'d': ['b'], 'c': ['b'], 'a': []}) == (True, ['a', 'c', 'd', 'b'])
assert topo_or_cycle({}) == (True, [])
""",
    },
    {
        "id": "hard_py_bugfix_concurrency",
        "kind": "python",
        "max_tokens": 2048,
        "prompt": (
            "Fix all 3 subtle bugs in this Python `TokenBucket` rate limiter (1: negative clock jump must not drain tokens, "
            "2: tokens must never exceed `capacity`, 3: `cost <= 0` must raise `ValueError`, and `cost > capacity` must return `False` immediately without modifying state):\n"
            "```python\n"
            "class TokenBucket:\n"
            "    def __init__(self, capacity: float, refill_rate: float, now: float = 0.0):\n"
            "        self.capacity = float(capacity)\n"
            "        self.refill_rate = float(refill_rate)\n"
            "        self.tokens = float(capacity)\n"
            "        self.last_ts = float(now)\n"
            "    def allow(self, cost: float, now: float) -> bool:\n"
            "        self.tokens += (now - self.last_ts) * self.refill_rate\n"
            "        self.last_ts = now\n"
            "        if self.tokens >= cost:\n"
            "            self.tokens -= cost\n"
            "            return True\n"
            "        return False\n"
            "```\n"
            "Return ONLY valid Python code with the fixed `TokenBucket` class."
        ),
        "tests": """
tb = TokenBucket(10.0, 2.0, now=100.0)
assert tb.allow(6.0, now=100.0) is True
assert tb.allow(4.0, now=95.0) is True
assert tb.allow(1.0, now=100.0) is False
assert tb.allow(10.0, now=200.0) is True
assert tb.allow(1.0, now=200.0) is False
assert tb.allow(11.0, now=300.0) is False
try:
    tb.allow(0.0, now=300.0)
    raise AssertionError("expected ValueError")
except ValueError:
    pass
""",
    },
    {
        "id": "hard_ru_fin_tax_bridge",
        "kind": "check",
        "max_tokens": 1024,
        "prompt": (
            "Выручка с НДС 20% составила 360 млн руб. Агентская комиссия 15% считается от выручки БЕЗ НДС. "
            "Прочие прямые расходы (без НДС) = 55 млн руб. Ставка налога на прибыль = 25% от EBIT (выручка без НДС минус комиссия минус прочие расходы). "
            "Рассчитай выручку без НДС, агентскую комиссию, EBIT и чистую прибыль. Ответь кратко по-русски с точными числами."
        ),
        "check_fn": lambda msg: (
            all(n in (msg.get("content") or "") for n in ("300", "45", "200", "150"))
            and any(c in (msg.get("content") or "") for c in "абвгдеёжзийклмнопрстуфхцчшщъыьэюя")
        ),
    },
    {
        "id": "hard_tool_complete_no_stub",
        "kind": "tool",
        "max_tokens": 2048,
        "prompt": (
            "Using `write_file`, create `retry_decorator.py` containing a complete Python decorator "
            "`retry_with_backoff(max_attempts=3, base_delay=0.1, jitter=0.05, sleep_fn=time.sleep)` "
            "that retries on Exception with exponential backoff (`base_delay * (2 ** attempt) + random.uniform(0, jitter)`), "
            "re-raising the last exception if all attempts fail. Emit complete runnable code with zero placeholders."
        ),
        "tools": [{
            "type": "function",
            "function": {
                "name": "write_file",
                "description": "Write complete file contents to disk",
                "parameters": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                    "required": ["path", "content"],
                },
            },
        }],
        "check_fn": _verify_retry_tool,
    },
]


def _verify_toml_tool(msg: dict) -> bool:
    import tomllib
    tcs = msg.get("tool_calls") or []
    if not tcs:
        return False
    fn = tcs[0].get("function") or {}
    if fn.get("name") != "write_file":
        return False
    try:
        args = json.loads(fn.get("arguments") or "{}")
        content = str(args.get("content") or "")
        doc = tomllib.loads(content)
    except Exception:
        return False
    proj = doc.get("project") or {}
    deps = [str(d).lower() for d in (proj.get("dependencies") or [])]
    ruff_sel = (((doc.get("tool") or {}).get("ruff") or {}).get("lint") or {}).get("select") or []
    return (
        proj.get("name") == "acme-analytics"
        and ">=3.11" in str(proj.get("requires-python") or "")
        and any("httpx" in d for d in deps)
        and any("pydantic" in d for d in deps)
        and all(code in ruff_sel for code in ("E9", "F821", "F601"))
    )


ULTRA_TASKS = [
    {
        "id": "ultra_py_weighted_schedule",
        "kind": "python",
        "max_tokens": 2560,
        "prompt": (
            "Write a Python function `max_profit_schedule(jobs: list[tuple[int, int, int, str]]) -> tuple[int, list[str]]` "
            "where each job is `(start, end, profit, job_id)` with `start < end` and `profit > 0`. "
            "Two jobs are compatible iff `end_i <= start_j`. Select a non-overlapping subset maximizing total profit, "
            "returning `(max_profit, chosen_job_ids)` where `chosen_job_ids` are ordered by increasing `(start, end, job_id)`. "
            "If multiple subsets achieve the exact same `max_profit`, break ties by choosing the lexicographically SMALLEST `chosen_job_ids` list. "
            "Return ONLY valid Python code."
        ),
        "tests": """
assert max_profit_schedule([]) == (0, [])
assert max_profit_schedule([(1, 3, 50, 'a'), (3, 5, 20, 'b'), (6, 19, 100, 'c'), (2, 100, 200, 'd')]) == (200, ['d'])
assert max_profit_schedule([(1, 4, 5, 'b'), (4, 7, 5, 'c'), (1, 7, 10, 'a')]) == (10, ['a'])
assert max_profit_schedule([(0, 2, 10, 'x'), (2, 5, 10, 'y'), (0, 5, 20, 'z')]) == (20, ['x', 'y'])
assert max_profit_schedule([(1, 3, 4, 'j1'), (2, 5, 6, 'j2'), (4, 6, 5, 'j3'), (6, 7, 4, 'j4'), (5, 8, 11, 'j5'), (7, 9, 2, 'j6')]) == (17, ['j2', 'j5'])
""",
    },
    {
        "id": "ultra_py_multi_bug_ledger",
        "kind": "python",
        "max_tokens": 2048,
        "prompt": (
            "Fix all 3 subtle bugs in this Python `AccountLedger` class:\n"
            "1. Mutable default argument `tags=[]` leaks tags across unrelated transactions.\n"
            "2. Floating-point drift breaks exact cent balances (use `Decimal` or integer cents so `0.1 + 0.2 == 0.3` exactly).\n"
            "3. `record()` must be idempotent by `tx_id` (duplicate `tx_id` must be ignored and return `False`, new `tx_id` returns `True`), "
            "and `balance_in_window(start_ts, end_ts)` must sum strictly half-open `[start_ts, end_ts)`.\n"
            "```python\n"
            "class AccountLedger:\n"
            "    def __init__(self):\n"
            "        self.entries = []\n"
            "    def record(self, tx_id: str, ts: int, amount: str | float, tags: list[str] = []) -> bool:\n"
            "        tags.append('recorded')\n"
            "        self.entries.append({'tx_id': tx_id, 'ts': ts, 'amount': float(amount), 'tags': tags})\n"
            "        return True\n"
            "    def balance_in_window(self, start_ts: int, end_ts: int) -> float:\n"
            "        return sum(e['amount'] for e in self.entries if start_ts <= e['ts'] <= end_ts)\n"
            "```\n"
            "Return ONLY valid Python code with the fixed `AccountLedger` class."
        ),
        "tests": """
l = AccountLedger()
assert l.record('t1', 10, '0.1') is True
assert l.record('t1', 10, '0.1') is False
assert l.record('t2', 20, '0.2', ['vip']) is True
assert l.record('t3', 30, '5.0') is True
assert l.entries[0]['tags'] != l.entries[1]['tags']
assert len(l.entries) == 3
assert str(l.balance_in_window(10, 30)) in ('0.3', '0.30')
assert float(l.balance_in_window(10, 30)) == 0.3
assert float(l.balance_in_window(10, 31)) == 5.3
""",
    },
    {
        "id": "ultra_tool_valid_toml",
        "kind": "tool",
        "max_tokens": 1536,
        "prompt": (
            "Using `write_file`, create a valid `pyproject.toml` with:\n"
            "- `[project]` table: `name = \"acme-analytics\"`, `version = \"0.1.0\"`, `requires-python = \">=3.11\"`, "
            "`dependencies = [\"httpx>=0.27\", \"pydantic>=2.8\"]`\n"
            "- `[tool.ruff.lint]` table: `select = [\"E9\", \"F821\", \"F601\"]`\n"
            "Emit strictly valid TOML inside the `write_file` call."
        ),
        "tools": [{
            "type": "function",
            "function": {
                "name": "write_file",
                "description": "Write complete file contents to disk",
                "parameters": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                    "required": ["path", "content"],
                },
            },
        }],
        "check_fn": _verify_toml_tool,
    },
    {
        "id": "ultra_ru_fin_kpi_norm",
        "kind": "check",
        "max_tokens": 1024,
        "prompt": (
            "Бюджетный порог КПЭ по EBITDA актива (100% выполнения) = 500 млн руб. "
            "Фактическая отчётная EBITDA = 470 млн руб., внутри которой сидит разовый небюджетный резерв по судебному иску 45 млн руб. (расход). "
            "По правилам КПЭ порог бюджета менять запрещено — нормализация делается только к факту. "
            "Чему равна нормализованная фактическая EBITDA и процент выполнения КПЭ (с точностью до 1 знака после запятой)? Ответь кратко по-русски."
        ),
        "check_fn": lambda msg: (
            ("515" in (msg.get("content") or ""))
            and ("103" in (msg.get("content") or ""))
            and any(c in (msg.get("content") or "") for c in "абвгдеёжзийклмнопрстуфхцчшщъыьэюя")
        ),
    },
    {
        "id": "ultra_py_sliding_window_median",
        "kind": "python",
        "max_tokens": 2560,
        "prompt": (
            "Write a Python function `sliding_window_medians(nums: list[int], k: int) -> list[float]` that returns "
            "the exact median (as `float`) for every contiguous window of size `k` in `O(n log k)` time using two heaps "
            "with lazy deletion (must easily handle `n=20000, k=4001` in under 1 second; do NOT use O(n*k) sorting per window). "
            "Return ONLY valid Python code."
        ),
        "tests": """
import random, statistics, time
assert sliding_window_medians([1, 3, -1, -3, 5, 3, 6, 7], 3) == [1.0, -1.0, -1.0, 3.0, 5.0, 6.0]
assert sliding_window_medians([1, 2, 3, 4], 2) == [1.5, 2.5, 3.5]
assert sliding_window_medians([5, 5, 5, 1, 1], 3) == [5.0, 5.0, 1.0]
rng = random.Random(42)
big = [rng.randint(-10000, 10000) for _ in range(20000)]
t0 = time.monotonic()
res = sliding_window_medians(big, 4001)
dt = time.monotonic() - t0
assert len(res) == 20000 - 4001 + 1 and dt < 2.5, f"Too slow: {dt:.2f}s"
for idx in (0, 123, 5000, len(res) - 1):
    assert res[idx] == float(statistics.median(big[idx:idx + 4001]))
""",
    },
    {
        "id": "ultra_ru_fin_pp_vs_pct_vat_bridge",
        "kind": "check",
        "max_tokens": 1024,
        "prompt": (
            "В 2025 году выручка актива без НДС была 400 млн руб., EBITDA = 80 млн руб. (рентабельность 20,0%). "
            "В 2026 году выручка с НДС 20% составила 600 млн руб., EBITDA = 125 млн руб. "
            "Рассчитай: (1) выручку 2026 года без НДС, (2) рентабельность EBITDA 2026 года в %, "
            "(3) изменение рентабельности в процентных пунктах (п.п.) и относительный прирост самой EBITDA в % к 2025 году. "
            "Ответь кратко по-русски с точными числами."
        ),
        "check_fn": lambda msg: (
            ("500" in (msg.get("content") or ""))
            and ("25" in (msg.get("content") or ""))
            and ("5" in (msg.get("content") or ""))
            and any(x in (msg.get("content") or "") for x in ("56,25", "56.25", "56,3", "56.3"))
            and any(c in (msg.get("content") or "") for c in "абвгдеёжзийклмнопрстуфхцчшщъыьэюя")
        ),
    },
    {
        "id": "ultra_py_path_glob_matcher",
        "kind": "python",
        "max_tokens": 2048,
        "prompt": (
            "Write a Python function `match_path_glob(pattern: str, path: str) -> bool` using only stdlib (`re` allowed) "
            "that matches POSIX slash-separated file paths against glob patterns supporting:\n"
            "- `*`: matches zero or more chars EXCEPT `/`\n"
            "- `?`: matches exactly one char EXCEPT `/`\n"
            "- `[abc]` / `[a-z]` / `[!a-z]`: character class matching one char EXCEPT `/`\n"
            "- `**`: matches zero or more path segments (e.g. `a/**/b.py` matches BOTH `a/b.py` AND `a/x/y/b.py`; `**/*.py` matches `main.py` and `src/a/b.py`)\n"
            "Return ONLY valid Python code."
        ),
        "tests": """
assert match_path_glob("a/**/b.py", "a/b.py") is True
assert match_path_glob("a/**/b.py", "a/x/y/b.py") is True
assert match_path_glob("a/**/b.py", "a/x/b.txt") is False
assert match_path_glob("**/*.py", "main.py") is True
assert match_path_glob("**/*.py", "src/pkg/mod.py") is True
assert match_path_glob("src/*.py", "src/a/b.py") is False
assert match_path_glob("src/*.py", "src/mod.py") is True
assert match_path_glob("file_?.txt", "file_1.txt") is True
assert match_path_glob("file_?.txt", "file_/.txt") is False
assert match_path_glob("v[0-9]/app.py", "v3/app.py") is True
assert match_path_glob("v[!0-9]/app.py", "v3/app.py") is False
assert match_path_glob("v[!0-9]/app.py", "vx/app.py") is True
""",
    },
    {
        "id": "ultra_tool_partial_edit_clean",
        "kind": "tool",
        "max_tokens": 1536,
        "prompt": (
            "Fix BOTH bugs in `batcher.py` using `edit_file(path, old_str, new_str)`:\n"
            "```python\n"
            "class Batcher:\n"
            "    def __init__(self, limit: int = 3):\n"
            "        self.limit = limit\n"
            "        self.buf = []\n\n"
            "    def push(self, item):\n"
            "        self.buf.append(item)\n"
            "        if len(self.buf) > self.limit:\n"
            "            out = self.buf\n"
            "            self.buf.clear()\n"
            "            return out\n"
            "        return None\n"
            "```\n"
            "Bugs to fix: (1) flush must happen when `len(self.buf) >= self.limit` (not `>`), "
            "and (2) `out` must NOT be aliased to `self.buf` before `self.buf.clear()` (otherwise `out` is returned empty!).\n"
            "Call `edit_file` with exact `old_str` and syntactically valid `new_str`."
        ),
        "tools": [{
            "type": "function",
            "function": {
                "name": "edit_file",
                "description": "Replace exact old_str with new_str in a file",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "old_str": {"type": "string"},
                        "new_str": {"type": "string"},
                    },
                    "required": ["path", "old_str", "new_str"],
                },
            },
        }],
        "check_fn": lambda msg: _verify_partial_edit_batcher(msg),
    },
]


def _verify_partial_edit_batcher(msg: dict) -> bool:
    orig = (
        "class Batcher:\n"
        "    def __init__(self, limit: int = 3):\n"
        "        self.limit = limit\n"
        "        self.buf = []\n\n"
        "    def push(self, item):\n"
        "        self.buf.append(item)\n"
        "        if len(self.buf) > self.limit:\n"
        "            out = self.buf\n"
        "            self.buf.clear()\n"
        "            return out\n"
        "        return None\n"
    )
    tcs = msg.get("tool_calls") or []
    if not tcs:
        return False
    src = orig
    for tc in tcs:
        fn = (tc.get("function") or {}) if isinstance(tc, dict) else {}
        if fn.get("name") != "edit_file":
            continue
        try:
            args = json.loads(fn.get("arguments") or "{}")
        except Exception:
            return False
        old_s = str(args.get("old_str") or "")
        new_s = str(args.get("new_str") or "")
        if not old_s or old_s not in src:
            return False
        src = src.replace(old_s, new_s, 1)
    # The same isolated behavioral gate handles patches as normal code.
    tests = """
b = Batcher(2)
assert b.push("a") is None
assert b.push("b") == ["a", "b"]
assert b.push("c") is None
assert b.push("d") == ["c", "d"]
"""
    ok, _ = verify_py(src, tests)
    return ok



def run_benchmark(model: str, system_extra: str = "", suite: str = "core") -> dict:
    _require_bench_container()  # fail before requesting paid GPU work
    api_key = load_api_key()
    try:
        with open_gateway_request(GATEWAY_URL, "/wake?wait=1", api_key,
                                  data=b"", method="POST", timeout=300) as wr:
            wr.read()
    except Exception:
        pass
    if suite == "core":
        selected = TASKS
    elif suite == "hard":
        selected = HARD_TASKS
    elif suite == "ultra":
        selected = ULTRA_TASKS
    else:
        selected = TASKS + HARD_TASKS + ULTRA_TASKS
    results = []
    passed = 0
    for t in selected:
        msgs = []
        if system_extra:
            msgs.append({"role": "system", "content": system_extra})
        msgs.append({"role": "user", "content": t["prompt"]})
        try:
            msg, lat = call_chat(model, msgs, api_key, tools=t.get("tools"), max_tokens=int(t.get("max_tokens", 1024)))
            if t["kind"] == "python":
                code = extract_python(msg.get("content") or "")
                ok, detail = verify_py(code, t["tests"])
            else:
                ok = bool(t["check_fn"](msg))
                detail = (msg.get("content") or str(msg.get("tool_calls") or ""))[:180]
        except Exception as e:
            ok, lat, detail = False, 0.0, f"ERR: {e}"
        if ok:
            passed += 1
        results.append({"id": t["id"], "ok": ok, "latency_s": lat, "detail": detail})
        print(f"  [{'PASS' if ok else 'FAIL'}] {t['id']:26s} ({lat:5.2f}s) | {detail[:80]}", flush=True)
    score = round(100.0 * passed / len(selected), 1)
    return {"model": model, "suite": suite, "passed": passed, "total": len(selected), "pass_at_1": score, "results": results}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="deepseek-v4.1-flash-1214")
    ap.add_argument("--suite", choices=["core", "hard", "ultra", "all"], default="core")
    ap.add_argument("--system-extra", default="")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    summary = run_benchmark(args.model, system_extra=args.system_extra, suite=args.suite)
    print(f"\nGOLDEN_BENCH[{summary['suite']}] {summary['model']}: {summary['passed']}/{summary['total']} ({summary['pass_at_1']}%)", flush=True)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
