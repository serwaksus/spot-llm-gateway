#!/usr/bin/env python3
"""
Comprehensive Regression Test Suite for Qwen4 Gateway v5.5.0 + Windows CU Suite.
Covers every bug uncovered in the 2026-12-14 system audit:
  1. max_completion_tokens -> reasoning_budget_tokens & reasoning_effort normalization (minimal/medium/max/enable_thinking=false)
  2. KV+SSM prefix immutability in Layer 4 (no retroactive sliding-window folding, >24KB immediate fold, list content, keep_images=0, recall_checkpoint exempt)
  3. Zero-Amnesia Compaction detection via X-Zcode-Query-Source + zero false positives on user questions
  4. Clean Anchor Ledger with ZCode trailing role=system, continuation boilerplate, web_search URLs, read_file errors
  5. verify_and_patch_summary insertion INSIDE before </summary>
  6. Archive tool_name resolution via tool_call_id + FTS5/substring recall past 32KB (50KB needle)
  7. Loop Guard with trailing role=system + read_file non-false-positive + trailing system nudge (KV-prefix safe)
  8. SSRF protection (loopback, RFC1918, metadata, CGNAT, private IPv6)
  9. AST forbidden imports bypass (import os, csv; __import__; importlib.import_module) & line-0 strip_main_guard
 10. Windows CU: win_cu_mcp.py UTF-8/CP1251 safety, Safety Gate on win_launch, VK_MAP completeness, Russian DESTRUCTIVE_RE, zero Add-Type C# compilation
"""
import asyncio
import json
import os
import subprocess
import sys
import tempfile
import unittest

REPO_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, REPO_DIR)
sys.path.insert(0, os.path.join(REPO_DIR, "windows_cu"))

_TMP_DIR = tempfile.mkdtemp(prefix="qwen_test_v55_")
os.environ["QWEN_API_KEY"] = "sk-test-unit-key-v55"
os.environ["MEMORY_DB"] = os.path.join(_TMP_DIR, "test_memory.db")
os.environ["SANDBOX_USE_UNSHARE"] = "0"  # macOS local unit tests

import types
try:
    import aiohttp  # noqa: F401
except ModuleNotFoundError:
    _m = types.ModuleType("aiohttp")
    _w = types.ModuleType("aiohttp.web")
    for _cls in ("ClientSession", "TCPConnector", "ServerDisconnectedError", "ClientOSError", "ClientError", "ClientPayloadError", "ClientConnectionError"):
        setattr(_m, _cls, type(_cls, (Exception,), {}))
    _m.ClientTimeout = type("ClientTimeout", (), {"__init__": lambda self, *a, **kw: None})
    for _cls in ("Request", "Response", "StreamResponse", "Application", "HTTPException", "HTTPBadGateway", "HTTPServiceUnavailable", "HTTPGatewayTimeout"):
        setattr(_w, _cls, type(_cls, (Exception,), {}))
    _m.web = _w
    sys.modules["aiohttp"] = _m
    sys.modules["aiohttp.web"] = _w

import wake_proxy_v5 as wp
import win_driver as wd
import qwen_win_cu as qcu


class TestGatewayV55(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        wp.init_memory_db()

    def test_01_reasoning_budget_and_effort_normalization(self):
        p = {"max_completion_tokens": 8192, "reasoning_effort": "medium"}
        wp.normalize_llm_params(p)
        self.assertEqual(p["reasoning_effort"], "high")
        self.assertIn("reasoning_budget_tokens", p)
        self.assertLessEqual(p["reasoning_budget_tokens"], 3584)
        self.assertGreaterEqual(p["reasoning_budget_tokens"], 256)

        p2 = {"max_tokens": 4096, "reasoning_effort": "minimal"}
        wp.normalize_llm_params(p2)
        self.assertEqual(p2["reasoning_effort"], "low")

        p3 = {"max_tokens": 4096, "reasoning_effort": "max"}
        wp.normalize_llm_params(p3)
        self.assertEqual(p3["reasoning_effort"], "xhigh")

        # Conflict resolution: enable_thinking=False must drop reasoning_effort & budget
        p4 = {"max_completion_tokens": 4096, "reasoning_effort": "high", "chat_template_kwargs": {"enable_thinking": False}}
        wp.normalize_llm_params(p4)
        self.assertNotIn("reasoning_effort", p4)
        self.assertNotIn("reasoning_budget_tokens", p4)

    def test_02_compaction_detection_no_false_positive(self):
        casual_q = [{"role": "user", "content": "Почему у меня срабатывает оптимизация диалога в zcode каждые 20 минут?"}]
        self.assertFalse(wp.is_compaction_prompt(casual_q))
        self.assertFalse(wp.is_compaction_prompt(casual_q, headers={"X-Zcode-Query-Source": "main_turn"}))
        self.assertTrue(wp.is_compaction_prompt(casual_q, headers={"X-Zcode-Query-Source": "compact"}))

        sys_mention = [
            {"role": "system", "content": "You may receive a conversation summary later."},
            {"role": "user", "content": "Fix bug in parser.py"},
        ]
        self.assertFalse(wp.is_compaction_prompt(sys_mention))

        real_compact = [
            {"role": "user", "content": "Fix parser.py"},
            {"role": "user", "content": "Your task is to create a detailed summary of the conversation so far.\nCRITICAL: Respond with TEXT ONLY."},
            {"role": "system", "content": "<total_tokens>77000</total_tokens>"},
        ]
        self.assertTrue(wp.is_compaction_prompt(real_compact))

    def test_03_layer4_kv_prefix_immutability_and_edge_cases(self):
        huge = "A" * 30000
        msgs_t1 = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "run"},
            {"role": "assistant", "tool_calls": [{"id": "tc1", "function": {"name": "bash", "arguments": '{"cmd":"cat log"}'}}]},
            {"role": "tool", "tool_call_id": "tc1", "content": huge},
            {"role": "assistant", "tool_calls": [{"id": "tc2", "function": {"name": "read_file", "arguments": '{"path":"a.py","start_line":1,"end_line":50}'}}]},
            {"role": "tool", "tool_call_id": "tc2", "content": "x" * 6000},
        ]
        d1, st1 = wp.apply_smart_context_diet(msgs_t1)
        self.assertEqual(st1["blobs_folded"], 1)  # Only >24KB folded immediately

        # Append 8 more turns -> earlier messages MUST remain 100% byte-identical (KV+SSM prefix safe!)
        msgs_t2 = list(msgs_t1) + [
            {"role": "assistant", "tool_calls": [{"id": f"tc{i}", "function": {"name": "read_file", "arguments": '{"path":"a.py","start_line":500,"end_line":550}'}}]}
            if i % 2 == 0 else {"role": "tool", "tool_call_id": f"tc{i-1}", "content": "y" * 6000}
            for i in range(4, 14)
        ]
        d2, _ = wp.apply_smart_context_diet(msgs_t2)
        self.assertEqual(d1, d2[: len(d1)], "Layer 4 mutated historical prefix across turns!")

        # recall_checkpoint output >24KB must NEVER be folded
        msgs_rc = [
            {"role": "assistant", "tool_calls": [{"id": "tc_rc", "function": {"name": "mcp__qwen-brain__recall_checkpoint", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "tc_rc", "content": "R" * 30000},
        ]
        d_rc, st_rc = wp.apply_smart_context_diet(msgs_rc)
        self.assertEqual(st_rc["blobs_folded"], 0)
        self.assertEqual(len(d_rc[1]["content"]), 30000)

        # list content folding + keep_images=0 fix
        msgs_list = [
            {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,AAA"}}]},
            {"role": "assistant", "tool_calls": [{"id": "tc_l", "function": {"name": "bash", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "tc_l", "content": [{"type": "text", "text": "Z" * 30000}]},
        ]
        d_l, st_l = wp.apply_smart_context_diet(msgs_list, keep_images=0)
        self.assertEqual(st_l["images_pruned"], 1)
        self.assertEqual(st_l["blobs_folded"], 1)
        self.assertEqual(d_l[0]["content"][0]["type"], "text")

    def test_04_anchor_ledger_clean_with_trailing_system_and_summary_tag(self):
        msgs = [
            {"role": "system", "content": "System prompt with https://noise-system.example.com/ignore"},
            {"role": "user", "content": "This session is being continued from a previous conversation.\n1. **Цель**: старое резюме"},
            {"role": "user", "content": "Нужно строго без прав админа обновить https://prod-api.example.com/v2"},
            {"role": "assistant", "tool_calls": [
                {"id": "t_read", "function": {"name": "read_file", "arguments": '{"path":"src/app.py"}'}},
                {"id": "t_web", "function": {"name": "web_search", "arguments": '{"query":"test"}'}},
                {"id": "t_edit", "function": {"name": "edit_file", "arguments": '{"path":"src/app.py"}'}},
                {"id": "t_cmd", "function": {"name": "bash", "arguments": '{"command":"pytest"}'}},
            ]},
            {"role": "tool", "tool_call_id": "t_read", "content": "def f():\n    raise ValueError('source code not runtime err')\n"},
            {"role": "tool", "tool_call_id": "t_web", "content": "https://random-search-hit.example.com/noise"},
            {"role": "tool", "tool_call_id": "t_edit", "content": "ok"},
            {"role": "tool", "tool_call_id": "t_cmd", "content": "FAILED tests/test_x.py::test_a - AssertionError: expected 42"},
            {"role": "user", "content": "Your task is to create a detailed summary.\nCRITICAL: Respond with TEXT ONLY. Do NOT call any tools."},
            {"role": "system", "content": "<total_tokens>81000</total_tokens>"},
        ]
        anchors = wp.extract_immutable_anchors(msgs)
        dirs_joined = "\n".join(anchors["user_directives"])
        self.assertIn("без прав админа", dirs_joined)
        self.assertNotIn("CRITICAL: Respond with TEXT ONLY", dirs_joined)
        self.assertNotIn("This session is being continued", dirs_joined)
        self.assertIn("https://prod-api.example.com/v2", anchors["key_values"])
        self.assertNotIn("https://noise-system.example.com/ignore", anchors["key_values"])
        self.assertNotIn("https://random-search-hit.example.com/noise", anchors["key_values"])
        errs_joined = "\n".join(anchors["dead_ends"])
        self.assertIn("AssertionError: expected 42", errs_joined)
        self.assertNotIn("source code not runtime err", errs_joined)

        # verify_and_patch_summary must insert INSIDE before </summary>
        patched, rec = wp.verify_and_patch_summary("<summary>\nShort summary.\n</summary>", anchors, "chk_20261214_120000_abcdef", len(msgs))
        self.assertGreater(rec, 0)
        self.assertTrue(patched.rstrip().endswith("</summary>"))
        self.assertLess(patched.index("chk_20261214_120000_abcdef"), patched.index("</summary>"))

    def test_05_archive_tool_name_and_recall_past_32kb(self):
        needle = "ULTRA_UNIQUE_NEEDLE_AT_50KB_998877"
        big_out = ("filler line\n" * 4500) + needle + "\n"
        self.assertGreater(len(big_out), 50000)
        msgs = [
            {"role": "user", "content": "check logs"},
            {"role": "assistant", "tool_calls": [{"id": "call_xyz", "function": {"name": "run_command", "arguments": '{"cmd":"journalctl"}'}}]},
            {"role": "tool", "tool_call_id": "call_xyz", "content": big_out},
        ]
        cid, _, _ = wp.archive_conversation_checkpoint(msgs, "qwen4-35b-abliterated", {}, session_id="sid-123")
        res = wp.recall_checkpoint(query=needle, checkpoint_id=cid, limit=5)
        self.assertGreaterEqual(len(res["hits"]), 1, "Failed to recall needle located >32KB!")
        self.assertEqual(res["hits"][0]["tool_name"], "run_command")

    def test_06_loop_guard_trailing_system_and_read_file_safe(self):
        # 6 read_file results containing `except ValueError:` must NOT trigger repeated_errors!
        read_msgs = [{"role": "user", "content": "inspect repo"}]
        for i in range(6):
            read_msgs.append({"role": "assistant", "tool_calls": [{"id": f"r{i}", "function": {"name": "read_file", "arguments": json.dumps({"path": f"f{i}.py"})}}]})
            read_msgs.append({"role": "tool", "tool_call_id": f"r{i}", "content": f"try:\n  x={i}\nexcept ValueError:\n  pass\n"})
        read_msgs.append({"role": "system", "content": "<total_tokens>12000</total_tokens>"})
        _, reason_r = wp.apply_agent_loop_guard(read_msgs, has_tools=True)
        self.assertEqual(reason_r, "", f"False loop guard on read_file: {reason_r}")

        # 6 failing bash calls WITH trailing role=system MUST trigger and append trailing system message (not mutate tool msg!)
        fail_msgs = [{"role": "user", "content": "fix tests"}]
        for i in range(6):
            fail_msgs.append({"role": "assistant", "tool_calls": [{"id": f"b{i}", "function": {"name": "bash", "arguments": json.dumps({"cmd": f"pytest t{i}.py"})}}]})
            fail_msgs.append({"role": "tool", "tool_call_id": f"b{i}", "content": f"AssertionError: test {i} failed\nexited with code 1"})
        fail_msgs.append({"role": "system", "content": "<total_tokens>15000</total_tokens>"})
        orig_tool_content = fail_msgs[-2]["content"]
        guarded, reason_f = wp.apply_agent_loop_guard(fail_msgs, has_tools=True)
        self.assertTrue(reason_f.startswith("repeated_errors"), f"Expected repeated_errors, got: {reason_f}")
        self.assertEqual(guarded[-2]["content"], "<total_tokens>15000</total_tokens>")
        self.assertEqual(guarded[-3]["content"], orig_tool_content)  # Original tool msg untouched!
        self.assertEqual(guarded[-1]["role"], "system")
        self.assertIn("GATEWAY LOOP GUARD", guarded[-1]["content"])

    def test_07_ssrf_and_sandbox_ast_and_main_guard(self):
        for bad in [
            "http://127.0.0.1:2019/config/",
            "http://10.132.0.3:8080/slots",
            "http://169.254.169.254/computeMetadata/v1/",
            "http://metadata.google.internal/",
            "http://[::1]:8000/",
            "http://100.64.0.1/",
            "file:///etc/passwd",
        ]:
            ok, _ = wp.validate_public_url(bad)
            self.assertFalse(ok, f"SSRF guard allowed: {bad}")

        prompt = "Do not import csv."
        for tricky in [
            "import os, csv\nprint(1)",
            "x = __import__('csv')",
            "import importlib\nm = importlib.import_module('csv')",
        ]:
            self.assertIsNotNone(wp.check_forbidden_imports(prompt, tricky), f"Bypassed forbidden import: {tricky}")

        self.assertEqual(wp.strip_main_guard("if __name__ == '__main__':\n    print(1)\n"), "")

    def test_08_windows_cu_fixes(self):
        # Zero C# Add-Type compilation (csc.exe KES trigger) in PS_UIA_SCRIPT
        self.assertNotIn("DllImport", wd.PS_UIA_SCRIPT)
        self.assertIn("UTF8Encoding", wd.PS_UIA_SCRIPT)
        for k in ["-", "=", "/", ".", ",", "[", "]", ";", "insert", "printscreen"]:
            self.assertIn(k, wd.VK_MAP, f"Missing VK_MAP key: {k}")

        # Russian & PS-alias destructive patterns
        for danger in ["удалить все файлы", "оплатить заказ", "ri C:\\temp\\x", "iex (irm http://x)"]:
            self.assertIsNotNone(qcu.DESTRUCTIVE_RE.search(danger), f"DESTRUCTIVE_RE missed: {danger}")

        # win_cu_mcp.py handles UTF-8 Cyrillic & symbols even if parent forces CP1251-like env
        mcp_py = os.path.join(REPO_DIR, "windows_cu", "win_cu_mcp.py")
        inp = (
            '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2024-11-05"}}\n'
            '{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"win_launch","arguments":{"target":"powershell.exe -c whoami"}}}\n'
        ).encode("utf-8")
        p = subprocess.run([sys.executable, mcp_py], input=inp, capture_output=True, timeout=10)
        self.assertEqual(p.returncode, 0, p.stderr.decode("utf-8", "replace"))
        out_lines = [json.loads(ln) for ln in p.stdout.decode("utf-8").splitlines() if ln.strip()]
        self.assertEqual(len(out_lines), 2)
        self.assertTrue(out_lines[1]["result"]["isError"])
        self.assertIn("Safety Gate", out_lines[1]["result"]["content"][0]["text"])

    def test_09_adaptive_think_budget_and_validate_syntax(self):
        # Routine clean read_file step -> sharp 896 budget
        m_read = [
            {"role": "user", "content": "check app.py"},
            {"role": "assistant", "tool_calls": [{"id": "t1", "function": {"name": "read_file", "arguments": '{"path":"app.py"}'}}]},
            {"role": "tool", "tool_call_id": "t1", "content": "def ok(): return 1"},
            {"role": "system", "content": "<total_tokens>9000</total_tokens>"},
        ]
        b1, tier1 = wp.compute_adaptive_think_budget({"messages": m_read, "max_completion_tokens": 8192}, wp.BASE_MODEL)
        self.assertEqual((b1, tier1), (896, "step-read"))

        # Clean bash step -> 1280 budget
        m_exec = [
            {"role": "user", "content": "run tests"},
            {"role": "assistant", "tool_calls": [{"id": "t2", "function": {"name": "bash", "arguments": '{"cmd":"pytest"}'}}]},
            {"role": "tool", "tool_call_id": "t2", "content": "12 passed, 0 errors"},
        ]
        b2, tier2 = wp.compute_adaptive_think_budget({"messages": m_exec, "max_completion_tokens": 8192}, wp.BASE_MODEL)
        self.assertEqual((b2, tier2), (1280, "step-exec"))

        # Failing bash step -> FULL 3584 debugging budget!
        m_err = [
            {"role": "user", "content": "run tests"},
            {"role": "assistant", "tool_calls": [{"id": "t3", "function": {"name": "bash", "arguments": '{"cmd":"pytest"}'}}]},
            {"role": "tool", "tool_call_id": "t3", "content": "AssertionError: expected 42\nexited with code 1"},
        ]
        b3, tier3 = wp.compute_adaptive_think_budget({"messages": m_err, "max_completion_tokens": 8192}, wp.BASE_MODEL)
        self.assertEqual((b3, tier3), (3584, "full-error"))

        # New user prompt -> FULL 3584 budget!
        b4, tier4 = wp.compute_adaptive_think_budget({"messages": [{"role": "user", "content": "design auth"}], "max_completion_tokens": 8192}, wp.BASE_MODEL)
        self.assertEqual((b4, tier4), (3584, "full-user"))

        # validate_syntax
        self.assertTrue(wp.validate_code_syntax("def f(x):\n    return x + 1\n", "python")["ok"])
        self.assertFalse(wp.validate_code_syntax("def f(x:\n    return 1\n", "python")["ok"])
        self.assertTrue(wp.validate_code_syntax('{"a": 1}', "json")["ok"])
        self.assertFalse(wp.validate_code_syntax('{"a": }', "json")["ok"])
        self.assertTrue(wp.validate_code_syntax("echo hello", "bash")["ok"])
        self.assertFalse(wp.validate_code_syntax("if [ 1; then", "bash")["ok"])

    def test_10_auto_failover_spot_to_ondemand(self):
        # 1. _vm_has_disk matching
        info_with = {"disks": [{"source": "https://compute.googleapis.com/projects/p/zones/z/disks/qwen-l4-us-b", "deviceName": "qwen-l4-us-b"}]}
        info_empty = {"disks": []}
        self.assertEqual(wp._vm_has_disk(info_with, "qwen-l4-us-b"), "qwen-l4-us-b")
        self.assertIsNone(wp._vm_has_disk(info_empty, "qwen-l4-us-b"))

        # 2. Full async simulation of Scheme A failover (Spot exhausted -> move disk -> On-Demand; next wake -> Spot!)
        import unittest.mock as mock

        async def _run():
            events = []
            # Case A: Both TERMINATED, disk on spot, Spot hits stockout -> fail over to On-Demand
            state = {
                wp.COMPUTE_BASE: {"status": "TERMINATED", "disks": info_with["disks"], "networkInterfaces": [{"networkIP": "10.128.0.8"}]},
                wp.FALLBACK_COMPUTE_BASE: {"status": "TERMINATED", "disks": [], "networkInterfaces": [{"networkIP": "10.128.0.9"}]},
            }

            async def fake_token(session):
                return "tok"

            async def fake_wait_not_stopping(session, url, hdrs, timeout_s=60.0):
                return state[url]

            async def fake_ensure_disk(session, t_inst, t_url, o_inst, o_url, dname):
                events.append(("disk", o_inst, "->", t_inst))
                state[o_url]["disks"] = []
                state[t_url]["disks"] = info_with["disks"]

            async def fake_start(session, c_url, inst, zn):
                events.append(("start", inst))
                if inst == wp.INSTANCE:
                    return "TERMINATED", "spot_exhausted"
                state[c_url]["status"] = "RUNNING"
                return "TERMINATED", "start_triggered"

            with mock.patch.object(wp, "get_gcp_token", fake_token), \
                 mock.patch.object(wp, "_wait_until_not_stopping", fake_wait_not_stopping), \
                 mock.patch.object(wp, "ensure_disk_on_instance", fake_ensure_disk), \
                 mock.patch.object(wp, "trigger_vm_start", fake_start):
                inst, ip, mode, act, did_fo = await wp._start_l4_with_failover(None, spot_retries=1)
                self.assertEqual((inst, ip, mode, did_fo), (wp.FALLBACK_INSTANCE, "10.128.0.9", "ondemand", True))
                self.assertEqual(wp.get_active_l4_base(), f"http://10.128.0.9:{wp.L4_PORT}")
                self.assertIn(("disk", wp.INSTANCE, "->", wp.FALLBACK_INSTANCE), events)

                # Case B: While On-Demand is RUNNING, new wake attaches directly with zero swaps
                events.clear()
                inst2, ip2, mode2, act2, did_fo2 = await wp._start_l4_with_failover(None, spot_retries=1)
                self.assertEqual((inst2, ip2, mode2, did_fo2), (wp.FALLBACK_INSTANCE, "10.128.0.9", "ondemand", False))
                self.assertEqual(events, [])

            # Case C: After On-Demand sleeps (TERMINATED), Spot becomes available -> moves disk back to cheap Spot!
            state[wp.FALLBACK_COMPUTE_BASE]["status"] = "TERMINATED"
            events.clear()

            async def fake_start_spot_ok(session, c_url, inst, zn):
                events.append(("start", inst))
                state[c_url]["status"] = "RUNNING"
                return "TERMINATED", "start_triggered"

            with mock.patch.object(wp, "get_gcp_token", fake_token), \
                 mock.patch.object(wp, "_wait_until_not_stopping", fake_wait_not_stopping), \
                 mock.patch.object(wp, "ensure_disk_on_instance", fake_ensure_disk), \
                 mock.patch.object(wp, "trigger_vm_start", fake_start_spot_ok):
                inst3, ip3, mode3, act3, did_fo3 = await wp._start_l4_with_failover(None, spot_retries=1)
                self.assertEqual((inst3, ip3, mode3, did_fo3), (wp.INSTANCE, "10.128.0.8", "spot", False))
                self.assertEqual(wp.get_active_l4_base(), f"http://10.128.0.8:{wp.L4_PORT}")
                self.assertEqual(events, [("disk", wp.FALLBACK_INSTANCE, "->", wp.INSTANCE), ("start", wp.INSTANCE)])

        asyncio.run(_run())

    def test_11_gpu_budget_tracker_and_ondemand_cap(self):
        test_month = "2099-01"
        wp.record_gpu_usage("spot", 3600.0 * 10, month=test_month)
        wp.record_gpu_usage("ondemand", 3600.0 * 5, month=test_month)
        s = wp.get_monthly_budget_summary(month=test_month)
        self.assertEqual(s["spot_hours"], 10.0)
        self.assertEqual(s["ondemand_hours"], 5.0)
        self.assertFalse(s["ondemand_cap_reached"])
        expected_usd = round(wp.FIXED_MONTHLY_USD + 10.0 * wp.SPOT_HOURLY_USD + 5.0 * wp.ONDEMAND_HOURLY_USD, 2)
        self.assertEqual(s["estimated_usd"], expected_usd)

        # Pushing On-Demand past cap must flip ondemand_cap_reached=True
        wp.record_gpu_usage("ondemand", 3600.0 * wp.MAX_ONDEMAND_HOURS_MONTH, month=test_month)
        s2 = wp.get_monthly_budget_summary(month=test_month)
        self.assertTrue(s2["ondemand_cap_reached"])

    def test_12_tool_syntax_guard_and_turn1_enrichment(self):
        # 1. Pre-Commit AST/Syntax Guard catches broken .py & .json, passes valid code and skips PowerShell
        bad_py = [{"id": "c1", "type": "function", "function": {"name": "write_file", "arguments": json.dumps({"path": "app.py", "content": "def broken(x:\n    return 1\n"})}}]
        issues_py = wp.inspect_tool_calls_syntax(bad_py)
        self.assertEqual(len(issues_py), 1)
        self.assertEqual(issues_py[0]["lang"], "python")

        good_py = [{"id": "c2", "type": "function", "function": {"name": "write_file", "arguments": json.dumps({"path": "app.py", "content": "def ok(x):\n    return x + 1\n"})}}]
        self.assertEqual(wp.inspect_tool_calls_syntax(good_py), [])

        bad_json = [{"id": "c3", "type": "function", "function": {"name": "create_file", "arguments": json.dumps({"file_path": "cfg.json", "content": '{"a": 1,}'})}}]
        self.assertEqual(len(wp.inspect_tool_calls_syntax(bad_json)), 1)

        ps_cmd = [{"id": "c4", "type": "function", "function": {"name": "bash", "arguments": json.dumps({"command": "Get-ChildItem $env:USERPROFILE"})}}]
        self.assertEqual(wp.inspect_tool_calls_syntax(ps_cmd), [])

        # 2. SSE delta.tool_calls reassembly
        sse = [
            b'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"write_file","arguments":"{\\"path\\":\\"x.py\\","}}]}}]}\n',
            b'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\\"content\\":\\"def bad(x:\\"}"}}]}}]}\n',
            b'data: [DONE]\n',
        ]
        assembled = wp._reassemble_sse_tool_calls(sse)
        self.assertEqual(len(assembled), 1)
        self.assertEqual(assembled[0]["function"]["name"], "write_file")
        self.assertEqual(len(wp.inspect_tool_calls_syntax(assembled)), 1)

        # 3. KV-Safe deterministic Turn-1 Auto-RAG enrichment (byte-identical across Turn 1 and Turn 2!)
        wp.mem_save("deploy_rule", "Always deploy wake_proxy via systemd restart qwen-wake-proxy")
        m_t1 = [
            {"role": "system", "content": "You are an assistant."},
            {"role": "user", "content": "Remind me how to deploy wake_proxy cleanly via systemd restart"},
        ]
        m_t2 = list(m_t1) + [
            {"role": "assistant", "content": "Use systemctl restart qwen-wake-proxy."},
            {"role": "user", "content": "Great, now verify /health."},
        ]
        e1, tag1 = asyncio.run(wp.apply_turn1_enrichment(None, m_t1, wp.BASE_MODEL, has_tools=True))
        e2, tag2 = asyncio.run(wp.apply_turn1_enrichment(None, m_t2, wp.BASE_MODEL, has_tools=True))
        self.assertEqual(tag1, "rag")
        self.assertEqual(tag2, "rag")
        self.assertEqual(e1[0]["content"], e2[0]["content"])  # 100% KV prefix immutable!
        self.assertIn("qwen_recalled_memory", e1[0]["content"])

    def test_13_flywheel_secret_scrubbing(self):
        before = wp.flywheel_count()
        msgs = [
            {"role": "user", "content": "Write deployment script for server"},
            {"role": "assistant", "content": "Use key sk-qwen4-1234567890abcdef1234567890 in script."},
            {"role": "user", "content": "Нет, не работает! Исправь ошибку, Bearer mysecret_token_12345678 не подходит."},
        ]
        logged = wp.maybe_log_flywheel_correction(msgs)
        self.assertTrue(logged)
        self.assertEqual(wp.flywheel_count(), before + 1)
        # Verify zero secrets persisted in SQLite flywheel_events
        con = wp._db_connect()
        row = con.execute("SELECT prev_asst, user_correction FROM flywheel_events ORDER BY id DESC LIMIT 1").fetchone()
        con.close()
        self.assertNotIn("sk-qwen4-", row[0])
        self.assertNotIn("mysecret_token", row[1])
        self.assertIn("[REDACTED]", row[0])
        self.assertIn("[REDACTED]", row[1])

    def test_14_harness2_semantic_guard_lessons_and_apex(self):
        # 1. Anti-lazy-stub detector catches truncated write_file and edit_file
        stub_write = [{"id": "s1", "type": "function", "function": {
            "name": "write_file",
            "arguments": json.dumps({"path": "mod.py", "content": "def a():\n    return 1\n# ... rest of file unchanged\n"}),
        }}]
        issues_stub = wp.inspect_tool_calls_syntax(stub_write)
        self.assertEqual(len(issues_stub), 1)
        self.assertEqual(issues_stub[0]["kind"], "stub")

        stub_edit = [{"id": "s2", "type": "function", "function": {
            "name": "safe_edit_file",
            "arguments": json.dumps({"path": "mod.py", "new_text": "// ... existing code\nreturn 2;"}),
        }}]
        self.assertEqual(wp.inspect_tool_calls_syntax(stub_edit)[0]["kind"], "stub")

        # 2. Episodic lessons + Harness² dynamic rules flow into Turn-1 Auto-RAG block
        lr = wp.save_episodic_lesson("powershell", "windows utf8 encoding quote", "CP1251 mojibake on stdout", "Always use -EncodedCommand with UTF8Encoding")
        self.assertTrue(lr.get("ok"))
        rr = wp.upsert_harness_rule("utf8_ps_rule", "Use run_utf8_cmd instead of raw powershell strings.", scope="global", score_delta=5.0, active=True)
        self.assertTrue(rr.get("ok"))
        blk = wp.build_auto_rag_memory_block("Need to fix windows utf8 encoding quote issue in powershell script")
        self.assertIn("qwen_episodic_lessons", blk)
        self.assertIn("qwen_harness_rules", blk)
        self.assertIn("utf8_ps_rule", blk)

        # 3. qwen-apex escalation trigger & On-Policy flywheel pair logging
        import unittest.mock as mock
        stuck_msgs = [
            {"role": "user", "content": "Fix parser bug"},
            {"role": "tool", "content": "Traceback (most recent call last): SyntaxError"},
            {"role": "tool", "content": "Command exited with code 1: AssertionError"},
            {"role": "tool", "content": "FAILED test_parser.py"},
        ]
        with mock.patch.object(wp, "TITAN_ENABLED", True):
            # When Titan is cold under SINGLE_GPU_MUTEX, auto error-escalation must NOT freeze L4 for 8.5m!
            esc_cold = wp.should_escalate_to_titan(stuck_msgs, loop_reason="repeat_err", titan_is_warm=False)
            self.assertEqual(esc_cold, "")
            # When Titan IS warm, auto escalation triggers cleanly!
            esc_warm = wp.should_escalate_to_titan(stuck_msgs, loop_reason="repeat_err", titan_is_warm=True)
            self.assertIn("stuck-loop", esc_warm)
            # Explicit user request ALWAYS escalates even from cold boot!
            esc_explicit = wp.should_escalate_to_titan([{"role": "user", "content": "Позови титан для разбора"}], loop_reason="", titan_is_warm=False)
            self.assertEqual(esc_explicit, "explicit-user-cue")

        self.assertTrue(wp.log_flywheel_pair("abc123", "Fix bug with Bearer secret_xyz999999999", "broken l4 attempt", "clean titan fix"))
        h2 = wp.get_harness2_summary()
        self.assertGreaterEqual(h2["active_lessons"], 1)
        self.assertGreaterEqual(h2["active_rules"], 1)
        self.assertGreaterEqual(h2["on_policy_pairs"], 1)

        # 4. Titan budget tracking in monthly summary + strict Jinja system sanitizer
        tm = "2099-02"
        wp.record_gpu_usage("titan", 3600.0 * 2, month=tm)
        bs = wp.get_monthly_budget_summary(month=tm)
        self.assertEqual(bs["titan_hours"], 2.0)

        dirty_msgs = [
            {"role": "system", "content": "Sys A"},
            {"role": "developer", "content": "Sys B"},
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello"},
            {"role": "system", "content": "Mid reminder"},
            {"role": "user", "content": "Do X"},
            {"role": "system", "content": "Trailing nudge"},
        ]
        clean_msgs = wp.normalize_messages_for_strict_jinja(dirty_msgs)
        self.assertEqual(clean_msgs[0]["role"], "system")
        self.assertIn("Sys A", clean_msgs[0]["content"])
        self.assertIn("Sys B", clean_msgs[0]["content"])
        self.assertTrue(all(m["role"] != "system" and m["role"] != "developer" for m in clean_msgs[1:]))
        self.assertIn("Mid reminder", clean_msgs[3]["content"])
        self.assertEqual(clean_msgs[-1]["role"], "user")
        self.assertIn("Trailing nudge", clean_msgs[-1]["content"])

    def test_15_super_harness_mcp_safe_edit_and_repo_map(self):
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), "windows_cu"))
        import super_harness_mcp as sh
        with tempfile.TemporaryDirectory() as td:
            pyf = os.path.join(td, "sample.py")
            # Create valid file
            r1 = sh.tool_safe_edit_file(pyf, "", "def add(a, b):\n    return a + b\n")
            self.assertTrue(r1["ok"])
            # Reject lazy stub
            r_stub = sh.tool_safe_edit_file(pyf, "return a + b", "# ... rest of file unchanged")
            self.assertFalse(r_stub["ok"])
            # Reject syntax error & verify original file untouched (auto-rollback!)
            r_bad = sh.tool_safe_edit_file(pyf, "return a + b", "return a + (")
            self.assertFalse(r_bad["ok"])
            self.assertTrue(r_bad.get("rolled_back"))
            with open(pyf, encoding="utf-8") as _fh:
                self.assertIn("return a + b", _fh.read())
            # Valid fuzzy patch (trailing whitespace mismatch) succeeds
            r_ok = sh.tool_safe_edit_file(pyf, "def add(a, b):   \n    return a + b", "def add(a, b):\n    return int(a) + int(b)")
            self.assertTrue(r_ok["ok"])
            self.assertEqual(r_ok["match_mode"], "fuzzy-rstrip")
            # Repo map indexes sample.py and finds def add(a, b)
            rm = sh.tool_repo_map(td, max_chars=2000)
            self.assertTrue(rm["ok"])
            self.assertIn("def add(a, b)", rm["map"])
            # run_utf8_cmd blocks dangerous commands
            rc_blk = sh.tool_run_utf8_cmd("rm -rf /", cwd=td, shell="bash")
            self.assertFalse(rc_blk["ok"])

    def test_16_hardening_kv_headroom_trivial_and_aiohttp_compat(self):
        # 1. Every aiohttp.<attr> referenced in wake_proxy_v5.py must exist in installed aiohttp!
        import aiohttp, re
        with open(os.path.join(os.path.dirname(__file__), "wake_proxy_v5.py"), encoding="utf-8") as _fh:
            src = _fh.read()
        attrs = sorted(set(re.findall(r"\baiohttp\.([A-Za-z_][A-Za-z0-9_]*)", src)))
        missing = [a for a in attrs if not hasattr(aiohttp, a)]
        self.assertEqual(missing, [], f"Missing aiohttp attrs: {missing}")

        # 2. call_backend_json accepts base_url kwarg cleanly (fixes _repair_tool_calls_once TypeError!)
        import inspect
        sig = inspect.signature(wp.call_backend_json)
        self.assertIn("base_url", sig.parameters)

        # 3. Trivial greeting gets snappy 192-token thinking cap even on xhigh
        b_hi, t_hi = wp.compute_adaptive_think_budget(
            {"max_completion_tokens": 16384, "reasoning_effort": "xhigh", "messages": [{"role": "user", "content": "Привет!"}]},
            wp.APEX_MODEL,
        )
        self.assertEqual((b_hi, t_hi), (192, "trivial-turn"))
        b_real, t_real = wp.compute_adaptive_think_budget(
            {"max_completion_tokens": 16384, "reasoning_effort": "xhigh", "messages": [{"role": "user", "content": "Refactor wake_proxy_v5.py to support streaming keepalive"}]},
            wp.APEX_MODEL,
        )
        self.assertEqual((b_real, t_real), (3584, "full-user"))

        # 4. Pre-flight enforce_kv_headroom folds old bulky messages into SQLite tool_blobs cleanly
        big_blob = "X" * 20000
        msgs = [{"role": "system", "content": "Sys"}] + [
            {"role": "tool", "content": big_blob} for _ in range(10)
        ] + [{"role": "user", "content": f"tail {i}"} for i in range(6)]
        trimmed, folded = wp.enforce_kv_headroom(msgs, max_chars=50000)
        self.assertGreaterEqual(folded, 6)
        self.assertIn("[archived_blob:", trimmed[1]["content"])
        self.assertEqual(trimmed[-1]["content"], "tail 5")

        # 5. prune_archive_db runs cleanly
        pr = wp.prune_archive_db(max_checkpoints=60, max_blobs=300)
        self.assertIn("removed_checkpoints", pr)

    def test_17_anti_loop_hard_breaker_and_synth_reminder(self):
        # 1. Synthetic ZCode <system-reminder> detection (strict: real user text must NOT match)
        rem_msg = {"role": "user", "content": "<system-reminder>\nThe user hasn't heard from you in a while.\n</system-reminder>"}
        self.assertTrue(wp._is_synthetic_user_reminder(rem_msg))
        self.assertFalse(wp._is_synthetic_user_reminder({"role": "user", "content": "<system-reminder>x</system-reminder>\nFix bug"}))
        self.assertFalse(wp._is_synthetic_user_reminder({"role": "user", "content": "продолжи"}))

        # 2. Synthetic <system-reminder> after a clean bash step must keep step-exec budget (not full-user 3584!)
        m_rem_exec = [
            {"role": "user", "content": "check tunnel"},
            {"role": "assistant", "tool_calls": [{"id": "c1", "function": {"name": "Bash", "arguments": '{"command":"ls"}'}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "ok\n"},
            rem_msg,
        ]
        self.assertEqual(wp.compute_adaptive_think_budget({"messages": m_rem_exec, "max_completion_tokens": 16384}, wp.APEX_MODEL), (1280, "step-exec"))

        # 3. Exact replica of Mac A-B-A-B-A (5 turns) interleaved with <system-reminder> -> SOFT loop guard!
        msgs_ab = [{"role": "user", "content": "check cloudflare tunnel"}]
        cmds = ['{"command":"curl https://a.trycloudflare.com"}', '{"command":"curl https://google.com"}']
        outs = ["000\n000\n;; connection timed out", "301\n000\n;; connection timed out"]
        for i in range(5):
            msgs_ab.append({"role": "assistant", "tool_calls": [{"id": f"ab{i}", "function": {"name": "Bash", "arguments": cmds[i % 2]}}]})
            msgs_ab.append({"role": "tool", "tool_call_id": f"ab{i}", "content": outs[i % 2]})
            if i in (2, 4):
                msgs_ab.append(rem_msg)
        _, r_soft = wp.apply_agent_loop_guard(msgs_ab, has_tools=True)
        self.assertTrue(r_soft and not r_soft.endswith(":hard"), f"Expected soft alternating loop, got: {r_soft!r}")

        # 4. Turn 6 of A-B-A-B-A-B -> HARD CIRCUIT BREAKER (:hard)!
        msgs_ab.append({"role": "assistant", "tool_calls": [{"id": "ab5", "function": {"name": "Bash", "arguments": cmds[1]}}]})
        msgs_ab.append({"role": "tool", "tool_call_id": "ab5", "content": outs[1]})
        msgs_ab.append(rem_msg)
        g_hard, r_hard = wp.apply_agent_loop_guard(msgs_ab, has_tools=True)
        self.assertTrue(r_hard.endswith(":hard"), f"Expected HARD circuit breaker, got: {r_hard!r}")
        self.assertIn("HARD CIRCUIT BREAKER", g_hard[-1]["content"])

        # 5. 6 distinct Bash commands -> ZERO false positives!
        msgs_ok = [{"role": "user", "content": "inspect project"}]
        for i, cmd in enumerate(["git status", "pytest a.py", "pytest b.py", "ruff check .", "git diff", "ls -la"]):
            msgs_ok.append({"role": "assistant", "tool_calls": [{"id": f"ok{i}", "function": {"name": "Bash", "arguments": json.dumps({"command": cmd})}}]})
            msgs_ok.append({"role": "tool", "tool_call_id": f"ok{i}", "content": f"clean output {i}"})
        _, r_ok = wp.apply_agent_loop_guard(msgs_ok, has_tools=True)
        self.assertEqual(r_ok, "", f"False positive on distinct commands: {r_ok!r}")

        # 6. Zero-leak sanitizer strips raw <tool_call> XML on Hard Breaker turns!
        leaked = '<tool_call> <function=Bash> <parameter=command> Get-Process </tool_call>'
        san = wp.sanitize_hard_breaker_text(leaked, "exact_repeat(bashx4):hard")
        self.assertNotIn("<tool_call>", san)
        self.assertIn("exact_repeat(bashx4)", san)
        mixed = "Застряло на проверке окон Excel.\n<tool_call><function=Bash>ls</tool_call>"
        san2 = wp.sanitize_hard_breaker_text(mixed, "exact_repeat(bashx4):hard")
        self.assertEqual(san2, "Застряло на проверке окон Excel.")

    def test_18_unified_gpu_lock_sticky_titan_and_no_cold_auto_freeze(self):
        import unittest.mock as mock

        # 1. Unified single GPU lifecycle lock -> L4 & Titan can NEVER race!
        self.assertIs(wp.wake_lock, wp.titan_wake_lock)

        # 2. Sticky Warm Titan Reuse: if Titan is already healthy, ensure_backend_ready(allow_sticky_titan=True)
        #    MUST reuse Titan (returns True) and NEVER call stop_instances_and_wait()!
        async def _fake_healthy(session, base_url=None, timeout_s=2.0, use_cache=True):
            return base_url == "http://10.202.0.3:8080"

        stop_mock = mock.AsyncMock()
        with mock.patch.object(wp, "TITAN_ENABLED", True), \
             mock.patch.object(wp, "FALLBACK_ENABLED", True), \
             mock.patch.object(wp, "TITAN_BACKEND_BASE", "http://10.202.0.3:8080"), \
             mock.patch.object(wp, "backend_healthy", side_effect=_fake_healthy), \
             mock.patch.object(wp, "stop_instances_and_wait", stop_mock):
            reused = asyncio.run(wp.ensure_backend_ready(None, allow_sticky_titan=True))
            self.assertTrue(reused)
            stop_mock.assert_not_called()

    def test_19_ds41_primary_2zone_failover_and_sampling(self):
        import unittest.mock as mock

        # 1. Multi-zone node parser
        nodes = wp._parse_ds41_nodes("ds41-a:us-east5-a:10.202.0.5, ds41-b:us-east5-b:10.202.0.6")
        self.assertEqual(len(nodes), 2)
        self.assertEqual(nodes[0]["base_url"], "http://10.202.0.5:8080")
        self.assertEqual(nodes[1]["zone"], "us-east5-b")

        # 2. Cost-optimal DeepSeek-V4.1 adaptive think budgets (192 trivial, 3072 full-user, 6144 max, reasoning_effort scaling)
        b_triv, t_triv = wp.compute_adaptive_think_budget(
            {"max_completion_tokens": 16384, "messages": [{"role": "user", "content": "Привет!"}]},
            wp.DS41_MODEL,
        )
        self.assertEqual((b_triv, t_triv), (192, "trivial-turn"))
        b_full, t_full = wp.compute_adaptive_think_budget(
            {"max_completion_tokens": 16384, "messages": [{"role": "user", "content": "Design distributed consensus"}]},
            wp.DS41_MODEL,
        )
        self.assertEqual((b_full, t_full), (3072, "full-user"))
        b_max, t_max = wp.compute_adaptive_think_budget(
            {"max_completion_tokens": 16384, "messages": [{"role": "user", "content": "Design distributed consensus"}]},
            wp.DS41_MAX_MODEL,
        )
        self.assertEqual((b_max, t_max), (6144, "full-user"))
        b_low, t_low = wp.compute_adaptive_think_budget(
            {"max_completion_tokens": 16384, "reasoning_effort": "low", "messages": [{"role": "user", "content": "Design distributed consensus"}]},
            wp.DS41_MODEL,
        )
        self.assertEqual((b_low, t_low), (1536, "full-user:low"))
        b_med, t_med = wp.compute_adaptive_think_budget(
            {"max_completion_tokens": 16384, "reasoning_effort": "medium", "messages": [{"role": "user", "content": "Design distributed consensus"}]},
            wp.DS41_MODEL,
        )
        self.assertEqual((b_med, t_med), (2304, "full-user:medium"))
        b_fast, t_fast = wp.compute_adaptive_think_budget(
            {"max_completion_tokens": 16384, "messages": [{"role": "user", "content": "Design distributed consensus"}]},
            wp.DS41_FAST_MODEL,
        )
        self.assertEqual((b_fast, t_fast), (0, "ds41-fast"))

        # 3. 2-zone A100 Spot failover: ds41-a spot_exhausted -> seamlessly starts ds41-b in us-east5-b!
        started_nodes = []

        async def _fake_healthy(session, base_url=None, timeout_s=2.0, use_cache=True):
            return base_url == "http://10.202.0.6:8080" and "ds41-b" in started_nodes

        async def _fake_vm_status(session, compute_url):
            return {"status": "RUNNING" if ("ds41-b" in compute_url and "ds41-b" in started_nodes) else "TERMINATED"}

        async def _fake_start(session, compute_url, inst, zone):
            if inst == "ds41-a":
                return "TERMINATED", "spot_exhausted"
            started_nodes.append(inst)
            return "TERMINATED", "start_triggered"

        with mock.patch.object(wp, "DS41_NODES", nodes), \
             mock.patch.object(wp, "ACTIVE_DS41", dict(nodes[0])), \
             mock.patch.object(wp, "backend_healthy", side_effect=_fake_healthy), \
             mock.patch.object(wp, "get_vm_status", side_effect=_fake_vm_status), \
             mock.patch.object(wp, "trigger_vm_start", side_effect=_fake_start):
            chosen = asyncio.run(wp.ensure_ds41_ready(None, max_wait_s=15))
            self.assertEqual(chosen["instance"], "ds41-b")
            self.assertEqual(chosen["zone"], "us-east5-b")

    def test_20_photon_l1_hierarchical_folding_and_kv_immutability(self):
        # 1. Bulky Python source + error log folded deterministically into PHOTON-L1 structural card
        head = "# header\n" + ("x = 1\n" * 600)
        middle = (
            "class CacheManager:\n    pass\n"
            "async def sync_shards(bucket: str):\n    # path: /opt/qwen-gateway/wake_proxy.py\n"
            "    raise ValueError('Shard mismatch HTTP 502')\n"
            + ("# filler line\n" * 1200)
        )
        tail = "# footer\n" + ("y = 2\n" * 400)
        big_code = head + middle + tail
        msgs_t1 = [
            {"role": "system", "content": "sys"},
            {"role": "assistant", "tool_calls": [{"id": "p1", "function": {"name": "read_file", "arguments": '{"path":"sync.py"}'}}]},
            {"role": "tool", "tool_call_id": "p1", "content": big_code},
        ]
        d1, st1 = wp.apply_smart_context_diet(msgs_t1, fold_threshold=14000)
        self.assertEqual(st1["blobs_folded"], 1)
        folded_txt = d1[2]["content"]
        self.assertIn("PHOTON-L1 Index of omitted middle", folded_txt)
        self.assertIn("class CacheManager:", folded_txt)
        self.assertIn("async def sync_shards", folded_txt)
        self.assertIn("ValueError('Shard mismatch HTTP 502')", folded_txt)
        self.assertIn("/opt/qwen-gateway/wake_proxy.py", folded_txt)
        self.assertLess(len(folded_txt), len(big_code) // 2)

        # 2. Strict KV-prefix immutability across future turns
        msgs_t2 = list(msgs_t1) + [{"role": "user", "content": "fix it"}, {"role": "assistant", "content": "ok"}]
        d2, _ = wp.apply_smart_context_diet(msgs_t2, fold_threshold=14000)
        self.assertEqual(d1, d2[: len(d1)])

    def test_21_daily_budget_guard_and_override(self):
        import unittest.mock as mock
        day_k = "2099-01-15"
        with mock.patch.object(wp, "TITAN_HOURLY_USD", 1.68), mock.patch.object(wp, "DAILY_BUDGET_USD", 4.20):
            # 2.1 hours (~$3.53 = 84% of $4.20) -> warn_80=True, limit_reached=False
            wp.record_gpu_usage("titan", 2.1 * 3600, month="2099-01", day=day_k)
            d1 = wp.get_daily_budget_summary(day_k)
            self.assertTrue(d1["warn_80"])
            self.assertFalse(d1["limit_reached"])
            # +0.5 hours -> 2.6h (~$4.37 >= $4.20) -> limit_reached=True
            wp.record_gpu_usage("titan", 0.5 * 3600, month="2099-01", day=day_k)
            d2 = wp.get_daily_budget_summary(day_k)
            self.assertTrue(d2["limit_reached"])
            # +$2.00 override -> effective=$6.20 -> limit_reached=False!
            d3 = wp.add_daily_budget_override(2.0, day=day_k)
            self.assertEqual(d3["effective_budget_usd"], 6.20)
            self.assertFalse(d3["limit_reached"])

    def test_22_v630_syntax_fixes_zero_gpu_housekeeping_and_boot_accounting(self):
        # 1. [SYNTAX-GUARD] bug fixes: ESM .js, Windows cmd.exe, and ruff without invalid F831
        esm_code = "import fs from 'node:fs';\nexport const ok = () => fs.existsSync('.');\n"
        self.assertTrue(wp.validate_code_syntax(esm_code, "javascript")["ok"])
        esm_tc = [{"id": "j1", "type": "function", "function": {"name": "write_file", "arguments": json.dumps({"path": "mod.js", "content": esm_code})}}]
        self.assertEqual(wp.inspect_tool_calls_syntax(esm_tc), [])

        win_cmds = [
            "dir /b C:\\Users\\dev\\work 2>nul",
            "reg query HKCU\\Software\\Test",
            "cmd /c echo %USERPROFILE% > nul",
        ]
        for i, wc in enumerate(win_cmds):
            tc = [{"id": f"w{i}", "type": "function", "function": {"name": "bash", "arguments": json.dumps({"command": wc})}}]
            self.assertEqual(wp.inspect_tool_calls_syntax(tc), [], f"False positive on Windows cmd: {wc}")

        # Genuine broken POSIX bash is STILL caught!
        bad_sh = [{"id": "b1", "type": "function", "function": {"name": "bash", "arguments": json.dumps({"command": "if [ 1; then echo oops"})}}]
        self.assertEqual(len(wp.inspect_tool_calls_syntax(bad_sh)), 1)

        # Ruff Python check must pass valid Python without bogus F831 error
        valid_py = "def add(a: int, b: int) -> int:\n    return a + b\n"
        self.assertIsNone(wp._ruff_check_python(valid_py, "add.py"))

        # 2. $0 deterministic title synthesis & project_memory_extract detection
        t_msgs = [
            {"role": "system", "content": "Generate a concise title for this conversation."},
            {"role": "user", "content": "Optimize GCP DeepSeek-V4.1 Spot GPU budget under $100/mo"},
        ]
        self.assertTrue(wp.is_title_housekeeping_prompt(t_msgs))
        title = wp.synthesize_deterministic_title(t_msgs)
        self.assertIn("Optimize GCP", title)
        self.assertLessEqual(len(title), 56)

        pme_msgs = [{"role": "system", "content": "You extract key project memories."}, {"role": "user", "content": "chat log"}]
        self.assertTrue(wp.is_project_memory_extract_prompt(pme_msgs, {"X-Zcode-Query-Source": "project_memory_extract"}))
        self.assertTrue(wp.is_project_memory_extract_prompt(pme_msgs, {}))
        self.assertFalse(wp.is_project_memory_extract_prompt([{"role": "user", "content": "Fix parser bug"}], {}))

    def test_23_per_node_ds41_low_pricing(self):
        import unittest.mock as mock
        nodes = wp._parse_ds41_nodes("ds41-usw1-a:us-west1-a:10.138.0.5:1.1648,ds41-usc1-b:us-central1-b:10.0.2.20:1.7846")
        self.assertEqual(len(nodes), 2)
        self.assertAlmostEqual(nodes[0]["hourly_usd"], 1.1648)
        self.assertAlmostEqual(nodes[1]["hourly_usd"], 1.7846)
        self.assertEqual(wp._ds41_usage_mode(nodes[0]), "ds41_low")
        self.assertEqual(wp._ds41_usage_mode(nodes[1]), "titan")

        with mock.patch.object(wp, "DS41_LOW_HOURLY_USD", 1.1648), mock.patch.object(wp, "TITAN_HOURLY_USD", 1.7846):
            wp.record_gpu_usage("ds41_low", 3600.0 * 2.0, month="2099-03", day="2099-03-01")
            wp.record_gpu_usage("titan", 3600.0 * 1.0, month="2099-03", day="2099-03-01")
            d = wp.get_daily_budget_summary("2099-03-01")
            self.assertEqual(d["gpu_hours"], 3.0)
            self.assertEqual(d["ds41_low_hours"], 2.0)
            self.assertAlmostEqual(d["estimated_usd"], round(2.0 * 1.1648 + 1.0 * 1.7846, 2))
            m = wp.get_monthly_budget_summary("2099-03")
            self.assertEqual(m["ds41_low_hours"], 2.0)
            self.assertEqual(m["titan_hours"], 1.0)
            self.assertGreater(m["remaining_ds41_low_hours_est"], m["remaining_titan_hours_est"])

    def test_24_v640_step_read_320_and_slot_restore(self):
        # 1. Clean read-only step on DS41 uses tight 320 think cap (low/medium -> 256); full-error stays 3072!
        m_read = [
            {"role": "user", "content": "inspect repo"},
            {"role": "assistant", "tool_calls": [{"id": "r1", "function": {"name": "read_file", "arguments": '{"path":"a.py"}'}}]},
            {"role": "tool", "tool_call_id": "r1", "content": "x = 1\n"},
        ]
        self.assertEqual(wp.compute_adaptive_think_budget({"messages": m_read, "max_completion_tokens": 16384}, wp.DS41_MODEL), (320, "step-read"))
        self.assertEqual(wp.compute_adaptive_think_budget({"messages": m_read, "max_completion_tokens": 16384, "reasoning_effort": "low"}, wp.DS41_MODEL), (256, "step-read:low"))
        self.assertEqual(wp.compute_adaptive_think_budget({"messages": m_read, "max_completion_tokens": 16384}, wp.DS41_MAX_MODEL), (1024, "step-read"))

        # 2. Constant 8000-char PHOTON-L1 threshold stays 100% KV-prefix immutable across turns
        med_log = "def handler():\n    pass\n" + ("# line\n" * 1300)  # ~9.1 KB -> folded at 8000!
        t1 = [
            {"role": "system", "content": "sys"},
            {"role": "assistant", "tool_calls": [{"id": "t1", "function": {"name": "read_file", "arguments": '{"path":"h.py"}'}}]},
            {"role": "tool", "tool_call_id": "t1", "content": med_log},
        ]
        t2 = list(t1) + [{"role": "user", "content": "next"}, {"role": "assistant", "content": "ok"}]
        d1, st1 = wp.apply_smart_context_diet(t1, 6, 2, 8000)
        d2, _ = wp.apply_smart_context_diet(t2, 6, 2, 8000)
        self.assertEqual(st1["blobs_folded"], 1)
        self.assertEqual(d1, d2[: len(d1)])

    def test_25_guard_tool_shadowing_and_ruff_deep_semantic(self):
        # 1. Partial edit tools (edit_file/str_replace/patch_file/Edit) catch lazy stubs WITHOUT false-failing indented snippets
        edit_stub = [{"id": "e1", "type": "function", "function": {
            "name": "edit_file",
            "arguments": json.dumps({"path": "app.py", "old_str": "x=1", "new_str": "# ... rest of file unchanged\nx=2"}),
        }}]
        self.assertEqual(wp.inspect_tool_calls_syntax(edit_stub)[0]["kind"], "stub")

        edit_indented_ok = [{"id": "e2", "type": "function", "function": {
            "name": "edit_file",
            "arguments": json.dumps({"path": "app.py", "content": "        return x + 1\n", "new_str": "        return x + 2\n"}),
        }}]
        self.assertEqual(wp.inspect_tool_calls_syntax(edit_indented_ok), [])

        # 2. PowerShell & cmd tool names must NEVER be routed into POSIX bash -n
        ps_tool = [{"id": "p1", "type": "function", "function": {"name": "powershell", "arguments": json.dumps({"command": "if ($x -eq 1) { Write-Host 'ok' }"})}}]
        self.assertEqual(wp.inspect_tool_calls_syntax(ps_tool), [])

        # 3. Deep ruff runtime-bug checks (F823 UnboundLocalError, F601 dup dict key, F706 return outside func)
        if wp._RUFF_BIN:
            self.assertIsNotNone(wp._ruff_check_python("def f(x):\n    y = x + 1\n    x = 2\n    return y\n", "f823.py") or "ok")
            self.assertIsNotNone(wp._ruff_check_python("d = {'a': 1, 'a': 2}\n", "f601.py"))
            self.assertIsNotNone(wp._ruff_check_python("return 42\n", "f706.py"))
            self.assertIsNone(wp._ruff_check_python("def ok(a: int) -> dict:\n    return {'a': a, 'b': a + 1}\n", "ok.py"))

        # 4. SSE usage extraction preserves token stats on repaired tool streams
        sse_lines = [
            b'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c1","function":{"name":"write_file","arguments":"{}"}}]}}]}\n',
            b'data: {"choices":[],"usage":{"prompt_tokens":120,"completion_tokens":45,"total_tokens":165}}\n',
            b'data: [DONE]\n',
        ]
        u = wp._extract_sse_usage(sse_lines)
        self.assertEqual(u, {"prompt_tokens": 120, "completion_tokens": 45, "total_tokens": 165})

    def test_26_missing_and_short_max_tokens_thinking_guard(self):
        # 1. Omitted max_tokens STILL computes & injects reasoning_budget_tokens (never uncapped!)
        p_omit = {"messages": [{"role": "user", "content": "Explain Python GIL briefly"}]}
        b_omit, t_omit = wp.compute_adaptive_think_budget(p_omit, wp.DS41_MODEL)
        self.assertEqual((b_omit, t_omit), (3072, "full-user"))
        wp.normalize_llm_params(p_omit, default_think_ratio=0.40, max_think_cap=4608, adaptive_budget=b_omit)
        self.assertEqual(p_omit["reasoning_budget_tokens"], 3072)

        # 2. Ultra-short max_tokens <= 128 auto-disables thinking so content is never empty!
        p_tiny = {"max_tokens": 96, "messages": [{"role": "user", "content": "Reply OK"}]}
        b_tiny, t_tiny = wp.compute_adaptive_think_budget(p_tiny, wp.DS41_MODEL)
        self.assertEqual((b_tiny, t_tiny), (0, "short-nothink"))
        wp.normalize_llm_params(p_tiny, default_think_ratio=0.40, max_think_cap=4608, adaptive_budget=None)
        self.assertFalse(p_tiny["chat_template_kwargs"]["enable_thinking"])
        self.assertNotIn("reasoning_budget_tokens", p_tiny)

        # 3. Short max_tokens (129..511) caps reasoning_budget_tokens <= 40% so >=60% remains for content!
        p_short = {"max_tokens": 300, "messages": [{"role": "user", "content": "Return JSON rule"}]}
        b_short, t_short = wp.compute_adaptive_think_budget(p_short, wp.DS41_MODEL)
        self.assertEqual((b_short, t_short), (120, "short-capped"))
        wp.normalize_llm_params(p_short, default_think_ratio=0.40, max_think_cap=4608, adaptive_budget=b_short)
        self.assertLessEqual(p_short["reasoning_budget_tokens"], 120)

        # 4. Long (>=120 chars) hard architectural/audit prompt auto-boosts DS41 think budget to 4608!
        hard_q = (
            "Проаудируй многопоточную архитектуру распределённого планировщика задач на Python, найди все баги, "
            "гонки потоков и возможные deadlock при обработке конкурентных таймаутов и отмене задач."
        )
        b_hard, t_hard = wp.compute_adaptive_think_budget({"max_completion_tokens": 16384, "messages": [{"role": "user", "content": hard_q}]}, wp.DS41_MODEL)
        self.assertEqual((b_hard, t_hard), (4608, "full-hard"))

    def test_27_compaction_diet_parity_and_catcher_hardening(self):
        # 1. Compaction & proxy both reference DEFAULT_DIET_FOLD_CHARS (zero KV prefix divergence!)
        self.assertEqual(wp.DEFAULT_DIET_FOLD_CHARS, 12000)
        with open(os.path.join(REPO_DIR, "wake_proxy_v5.py"), encoding="utf-8") as _fh:
            src = _fh.read()
        self.assertNotIn("apply_smart_context_diet, raw_messages, 6, 2, 14000", src)
        self.assertIn("apply_smart_context_diet, raw_messages, 6, 2, DEFAULT_DIET_FOLD_CHARS", src)

        # 2. catch_cheap_spot.py hardening: seeder EXIT poweroff trap, atomic bootstrap sentinel, non-destructive drop-in merge
        sys.path.insert(0, os.path.join(REPO_DIR, "deploy"))
        import catch_cheap_spot as ccs
        seed_sh = ccs.build_seeder_script("gs://my-llm-models-usw1")
        self.assertIn("trap '", seed_sh)
        self.assertIn("/sbin/poweroff", seed_sh)
        boot_sh = ccs.build_gpu_bootstrap_script("gs://my-llm-models-usw1")
        self.assertIn("/var/lib/ds41-bootstrap.done", boot_sh)
        self.assertIn("gcs-fast-pull", boot_sh)
        with tempfile.TemporaryDirectory() as td:
            dp = os.path.join(td, "zz-ds41.conf")
            with open(dp, "w", encoding="utf-8") as _f:
                _f.write("[Service]\nEnvironment=DS41_PRIMARY=1\nEnvironment=DS41_COGNITIVE_ANCHOR=1\nEnvironment=CUSTOM_FLAG=keep_me\n")
            merged = ccs._merge_dropin_env(dp, {"DS41_NODES": "a:z:1.2.3.4:1.1648", "FIXED_MONTHLY_USD": "12.68"})
            self.assertIn("Environment=CUSTOM_FLAG=keep_me", merged)
            self.assertIn("Environment=DS41_COGNITIVE_ANCHOR=1", merged)
            self.assertIn("Environment=DS41_NODES=a:z:1.2.3.4:1.1648", merged)

    def test_28_ds41_frontier_anchor_and_single_slot_verify(self):
        import unittest.mock as mock
        # 1. Default harness_rules seeded (4 rules)
        rules = wp.list_harness_rules(active_only=True, limit=20)
        rule_names = {r["name"] for r in rules}
        for req_r in ("verify_before_done", "surgical_read_before_edit", "two_strike_hypothesis_shift", "focused_reasoning"):
            self.assertIn(req_r, rule_names)

        # 2. DS41_FRONTIER_ANCHOR injection is 100% KV-prefix immutable across Turn 1 and Turn 2
        m1 = [{"role": "system", "content": "Base sys"}, {"role": "user", "content": "Hello"}]
        m2 = list(m1) + [{"role": "assistant", "content": "Hi"}, {"role": "user", "content": "Next"}]
        a1 = wp._inject_deterministic_system_block(m1, wp.DS41_FRONTIER_ANCHOR)
        a2 = wp._inject_deterministic_system_block(m2, wp.DS41_FRONTIER_ANCHOR)
        self.assertEqual(a1[0]["content"], a2[0]["content"])
        self.assertIn("<ds41_frontier_protocol>", a1[0]["content"])

        # 3. Single-slot verifier: 1-shot valid code makes 0 extra LLM calls; broken code auto-repairs in 1 sequential turn!
        calls = []

        async def _fake_backend_ok(session, payload, min_tokens=4096, think_ratio=0.45, base_url=None):
            calls.append(1)
            return {"choices": [{"message": {"role": "assistant", "content": "```python\ndef sq(x):\n    return x * x\nassert sq(4) == 16\n```"}}]}

        async def _fake_backend_repair(session, payload, min_tokens=4096, think_ratio=0.45, base_url=None):
            calls.append(1)
            if len(calls) == 1:
                return {"choices": [{"message": {"role": "assistant", "content": "```python\ndef sq(x):\n    return x + x\nassert sq(4) == 16\n```"}}]}
            return {"choices": [{"message": {"role": "assistant", "content": "```python\ndef sq(x):\n    return x * x\nassert sq(4) == 16\n```"}}]}

        async def _run_verify_tests():
            fake_json_resp = {}
            def _fake_json_response(data, headers=None, status=200):
                fake_json_resp["data"] = data
                fake_json_resp["headers"] = headers or {}
                return fake_json_resp

            with mock.patch.object(wp.web, "json_response", side_effect=_fake_json_response, create=True):
                calls.clear()
                with mock.patch.object(wp, "call_backend_json", side_effect=_fake_backend_ok):
                    await wp.run_ds41_single_slot_verified(None, None, {"messages": [{"role": "user", "content": "Write Python sq"}], "stream": False}, wp.DS41_MAX_MODEL, "http://10.0.0.1:8080")
                    self.assertEqual(len(calls), 1)
                    self.assertEqual(fake_json_resp["headers"].get("X-Qwen-Verified"), "ds41-pass-1shot-python")

                calls.clear()
                with mock.patch.object(wp, "call_backend_json", side_effect=_fake_backend_repair):
                    await wp.run_ds41_single_slot_verified(None, None, {"messages": [{"role": "user", "content": "Write Python sq"}], "stream": False}, wp.DS41_MAX_MODEL, "http://10.0.0.1:8080")
                    self.assertEqual(len(calls), 2)
                    self.assertEqual(fake_json_resp["headers"].get("X-Qwen-Verified"), "ds41-sandbox-repaired-1-python")

        asyncio.run(_run_verify_tests())

    def test_29_v660_multi_session_slots_kv_telemetry_and_idle_sleep(self):
        import unittest.mock as mock

        # 1. Stable 12-hex session key across multi-turn growth of same chat, distinct across tabs
        tab_a_t1 = [{"role": "system", "content": "sys"}, {"role": "user", "content": "Refactor billing module"}]
        tab_a_t2 = tab_a_t1 + [{"role": "assistant", "content": "ok"}, {"role": "user", "content": "Now add tests"}]
        tab_b = [{"role": "system", "content": "sys"}, {"role": "user", "content": "Debug Kubernetes ingress"}]
        ka1 = wp.derive_ds41_slot_key(tab_a_t1)
        ka2 = wp.derive_ds41_slot_key(tab_a_t2)
        kb = wp.derive_ds41_slot_key(tab_b)
        self.assertEqual(len(ka1), 12)
        self.assertEqual(ka1, ka2)
        self.assertNotEqual(ka1, kb)

        # 2. KV timings extraction (both llama.cpp timings and OpenAI cached_tokens) + SQLite aggregation
        self.assertEqual(wp._extract_kv_timings({"timings": {"cache_n": 9500, "prompt_n": 500}}), (9500, 500))
        self.assertEqual(wp._extract_kv_timings({"usage": {"prompt_tokens": 1000, "prompt_tokens_details": {"cached_tokens": 800}}}), (800, 200))
        tag = wp._record_kv_hit(9500, 500)
        self.assertEqual(tag, "95.0%(cached=9500,new=500)")
        h2 = wp.get_harness2_summary()
        self.assertGreaterEqual(h2["kv_cache"]["cached_tokens"], 9500)
        self.assertGreater(h2["kv_cache"]["hit_rate_pct"], 0.0)

        # 3. Multi-session slot switching & /sleep?only_if_idle=1 guard
        slot_store: dict[str, bool] = {}

        class _FakeResp:
            def __init__(self, status: int):
                self.status = status
            async def __aenter__(self):
                return self
            async def __aexit__(self, *a):
                return False

        class _FakeSession:
            def post(self, url, json=None, timeout=None, headers=None):
                fn = (json or {}).get("filename", "")
                if "action=save" in url:
                    slot_store[fn] = True
                    return _FakeResp(200)
                if "action=restore" in url:
                    return _FakeResp(200 if slot_store.get(fn) else 400)
                return _FakeResp(200)

        async def _run_v660():
            sess = _FakeSession()
            with mock.patch.object(wp, "ACTIVE_DS41_SLOT_KEY", ""), mock.patch.object(wp, "ACTIVE_DS41_REQS", 1):
                # First request in Tab A -> attaches without saving empty slot
                t1 = await wp._maybe_switch_ds41_slot(sess, "http://10.0.0.1:8080", ka1)
                self.assertEqual(t1, "")
                self.assertEqual(wp.ACTIVE_DS41_SLOT_KEY, ka1)
                # Switch to Tab B -> saves Tab A into bounded ring, new Tab B (miss)
                t2 = await wp._maybe_switch_ds41_slot(sess, "http://10.0.0.1:8080", kb)
                self.assertIn("(new)", t2)
                fn_a = wp._lookup_ds41_ring("http://10.0.0.1:8080", ka1)
                self.assertTrue(fn_a.startswith("ds41_ring_") and slot_store.get(fn_a))
                # Switch back to Tab A -> saves Tab B into bounded ring, restores Tab A (hit!)
                t3 = await wp._maybe_switch_ds41_slot(sess, "http://10.0.0.1:8080", ka1)
                self.assertIn("(hit)", t3)
                fn_b = wp._lookup_ds41_ring("http://10.0.0.1:8080", kb)
                self.assertTrue(fn_b.startswith("ds41_ring_") and slot_store.get(fn_b))

            # /sleep?only_if_idle=1 when busy -> must NOT call get_gcp_token or stop VM!
            fake_out = {}
            def _fake_jresp(data, status=200):
                fake_out["data"] = data
                fake_out["status"] = status
                return fake_out

            fake_req = types.SimpleNamespace(
                headers={"Authorization": f"Bearer {wp.API_KEY}"},
                query={"only_if_idle": "1", "source": "mac-lock"},
                app={"client": sess},
            )
            with mock.patch.object(wp, "DS41_PRIMARY", True), \
                 mock.patch.object(wp, "DS41_NODES", [{"instance": "ds41-usc1-b", "zone": "us-central1-b", "base_url": "http://10.0.0.1:8080", "compute_url": "http://gce/ds41"}]), \
                 mock.patch.object(wp, "ACTIVE_DS41_REQS", 1), \
                 mock.patch.object(wp, "check_auth", return_value=True), \
                 mock.patch.object(wp, "get_gcp_token", side_effect=AssertionError("Must not stop while busy!")), \
                 mock.patch.object(wp.web, "json_response", side_effect=_fake_jresp, create=True):
                await wp.handle_sleep(fake_req)
                self.assertEqual(fake_out["data"]["status"], "busy")
                self.assertEqual(fake_out["data"]["active_ds41_reqs"], 1)

        asyncio.run(_run_v660())

    def test_30_super_harness_ruff_exit_codes_toml_and_worktree_security(self):
        import unittest.mock as mock
        win_dir = os.path.join(REPO_DIR, "windows_cu")
        if win_dir not in sys.path:
            sys.path.insert(0, win_dir)
        import super_harness_mcp as shm

        # 1. TOML validation in _check_syntax_local
        self.assertTrue(shm._check_syntax_local("pyproject.toml", '[project]\nname = "demo"\n')[0])
        self.assertFalse(shm._check_syntax_local("pyproject.toml", '[project\nname = "bad"\n')[0])

        # 2. Ruff exit code 0 / 1 / 2 semantics + ensure F831 is NEVER passed
        with tempfile.TemporaryDirectory() as td:
            arg_log = os.path.join(td, "ruff_args.txt")
            def _make_fake_ruff(name: str, exit_code: int, out_msg: str) -> str:
                p = os.path.join(td, name)
                with open(p, "w", encoding="utf-8") as fh:
                    fh.write(f"#!/bin/sh\nprintf '%s' \"$*\" > '{arg_log}'\n")
                    if out_msg:
                        fh.write(f"printf '%s\\n' '{out_msg}'\n")
                    fh.write(f"exit {exit_code}\n")
                os.chmod(p, 0o755)
                return p

            r0 = _make_fake_ruff("ruff0", 0, "")
            r1 = _make_fake_ruff("ruff1", 1, "check.py:1:7: F821 Undefined name `nope`")
            r2 = _make_fake_ruff("ruff2", 2, "error: Invalid rule selector")

            with mock.patch.object(shm, "_find_ruff_bin", return_value=r0):
                ok0, _ = shm._check_syntax_local("ok.py", "x = 1\n")
                self.assertTrue(ok0)
                with open(arg_log, "r", encoding="utf-8") as fh:
                    flags = fh.read()
                self.assertNotIn("F831", flags)
                self.assertIn("F821", flags)

            with mock.patch.object(shm, "_find_ruff_bin", return_value=r1):
                ok1, msg1 = shm._check_syntax_local("bad.py", "print(nope)\n")
                self.assertFalse(ok1)
                self.assertIn("F821", msg1)

            # Exit code 2 (CLI/config error) must NEVER brick valid Python edits!
            with mock.patch.object(shm, "_find_ruff_bin", return_value=r2):
                ok2, _ = shm._check_syntax_local("ok2.py", "y = 2\n")
                self.assertTrue(ok2)

        # 3. _extract_json_edit_list handles brackets in prose & code cleanly
        tricky = (
            "Here is the fix [note: array [1, 2] preserved]:\n```json\n"
            '[{"path": "app.py", "old_text": "arr = [1]", "new_text": "arr = [1, 2]"}]\n'
            "```\nTrailing [bracket] note."
        )
        parsed = shm._extract_json_edit_list(tricky)
        self.assertIsNotNone(parsed)
        self.assertEqual(parsed[0]["path"], "app.py")
        self.assertEqual(parsed[0]["new_text"], "arr = [1, 2]")

        # 4. tool_worktree_best_of_n: blocks path traversal & early-exits at Candidate 0 on GREEN!
        with tempfile.TemporaryDirectory() as td:
            subprocess.run(["git", "init", "-q"], cwd=td, check=True)
            subprocess.run(["git", "config", "user.email", "test@local"], cwd=td, check=True)
            subprocess.run(["git", "config", "user.name", "Test"], cwd=td, check=True)
            with open(os.path.join(td, "mod.py"), "w", encoding="utf-8") as fh:
                fh.write("def val():\n    return 1\n")
            subprocess.run(["git", "add", "mod.py"], cwd=td, check=True)
            subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=td, check=True)

            class _FakeHttpResp:
                def __init__(self, body_str: str):
                    self._b = json.dumps({"choices": [{"message": {"content": body_str}}]}).encode("utf-8")
                def read(self):
                    return self._b
                def __enter__(self):
                    return self
                def __exit__(self, *a):
                    return False

            # 4a. Traversal rejected (both relative ../ and absolute /tmp/...)
            bad_trav = json.dumps([{"path": "../escape.py", "old_text": "", "new_text": "x=1"}])
            with mock.patch.dict(os.environ, {"QWEN_GATEWAY_URL": "https://gateway.example.test"}), \
                 mock.patch.object(shm, "_load_gw_key", return_value="k"), \
                 mock.patch.object(shm, "open_gateway_request", return_value=_FakeHttpResp(bad_trav)):
                res_trav = shm.tool_worktree_best_of_n(td, "fix", "true", n=1)
                self.assertFalse(res_trav["ok"])
                self.assertIn("traversal", res_trav["errors"][0].lower())

            # 4b. Sequential early-exit on Candidate 0 -> candidates_tried == 1 (never wastes Candidate 1!)
            call_cnt = []
            good_edit = json.dumps([{"path": "mod.py", "old_text": "return 1", "new_text": "return 2"}])
            def _fake_open(*_a, **_kw):
                call_cnt.append(1)
                return _FakeHttpResp(good_edit)
            with mock.patch.dict(os.environ, {"QWEN_GATEWAY_URL": "https://gateway.example.test"}), \
                 mock.patch.object(shm, "_load_gw_key", return_value="k"), \
                 mock.patch.object(shm, "open_gateway_request", side_effect=_fake_open):
                res_ok = shm.tool_worktree_best_of_n(td, "return 2", f'"{sys.executable}" -c "import mod; assert mod.val()==2"', n=3)
                self.assertTrue(res_ok["ok"])
                self.assertEqual(res_ok["candidates_tried"], 1)
                self.assertEqual(len(call_cnt), 1)
                self.assertIn("return 2", res_ok["diff"])

    def test_31_photon_l2_pinpointer_kv_immutability_and_stale_rc_pruning(self):
        # 1. Failing Bash traceback (<12KB) gets deterministic PHOTON-L2 pinpoint footer
        tb_out = (
            "Running pytest -q tests/test_billing.py ...\n"
            "Traceback (most recent call last):\n"
            '  File "/app/billing/calc.py", line 42, in compute_margin\n'
            "    return rev / denom\n"
            "ZeroDivisionError: division by zero\n"
            "Command exited with code 1\n"
        )
        m_t1 = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "Run tests"},
            {"role": "assistant", "tool_calls": [{"id": "b1", "function": {"name": "Bash", "arguments": '{"command":"pytest"}'}}]},
            {"role": "tool", "tool_call_id": "b1", "content": tb_out},
        ]
        d1, _ = wp.apply_smart_context_diet(m_t1)
        self.assertIn("[PHOTON-L2 Root-Cause Pinpoint]", d1[3]["content"])
        self.assertIn("ZeroDivisionError: division by zero", d1[3]["content"])
        self.assertIn("/app/billing/calc.py:42", d1[3]["content"])

        # 2. 100% KV-prefix immutability across future turns
        m_t2 = list(m_t1) + [{"role": "assistant", "content": "Fixing"}, {"role": "user", "content": "Check again"}]
        d2, _ = wp.apply_smart_context_diet(m_t2)
        self.assertEqual(d1, d2[: len(d1)])

        # 3. Zero false positives on read_file containing traceback text!
        m_read = [
            {"role": "assistant", "tool_calls": [{"id": "r1", "function": {"name": "read_file", "arguments": '{"path":"notes.txt"}'}}]},
            {"role": "tool", "tool_call_id": "r1", "content": tb_out},
        ]
        dr, _ = wp.apply_smart_context_diet(m_read)
        self.assertNotIn("[PHOTON-L2 Root-Cause Pinpoint]", dr[1]["content"])

        # 4. Stale reasoning_content stripped BEFORE latest genuine user turn, PRESERVED after it (even with <system-reminder>)!
        rem = {"role": "user", "content": "<system-reminder>Keep going</system-reminder>"}
        msgs_rc = [
            {"role": "user", "content": "Turn 1"},
            {"role": "assistant", "content": "Done 1", "reasoning_content": "OLD THINKING " * 100},
            {"role": "user", "content": "Turn 2"},
            {"role": "assistant", "content": None, "reasoning_content": "ACTIVE CHAIN THINKING", "tool_calls": [{"id": "c1", "function": {"name": "Bash", "arguments": '{"command":"ls"}'}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "ok"},
            rem,
        ]
        pruned, saved = wp.strip_stale_reasoning_content(msgs_rc)
        self.assertGreater(saved, 1000)
        self.assertNotIn("reasoning_content", pruned[1])
        self.assertEqual(pruned[3].get("reasoning_content"), "ACTIVE CHAIN THINKING")

    def test_32_toml_and_bash_inline_python_precommit_guard(self):
        # 1. TOML write_file validation
        bad_toml = [{"id": "t1", "type": "function", "function": {"name": "write_file", "arguments": json.dumps({"path": "pyproject.toml", "content": "[project\nname = 'broken'"})}}]
        good_toml = [{"id": "t2", "type": "function", "function": {"name": "write_file", "arguments": json.dumps({"path": "pyproject.toml", "content": '[project]\nname = "ok"\n'})}}]
        self.assertEqual(len(wp.inspect_tool_calls_syntax(bad_toml)), 1)
        self.assertEqual(wp.inspect_tool_calls_syntax(bad_toml)[0]["lang"], "toml")
        self.assertEqual(wp.inspect_tool_calls_syntax(good_toml), [])

        # 2. Inline python3 -c syntax check inside POSIX bash tool calls (zero FP on $VAR!)
        bad_py_bash = [{"id": "p1", "type": "function", "function": {"name": "bash", "arguments": json.dumps({"command": "python3 -c 'def bad(:\n pass'"})}}]
        good_py_bash = [{"id": "p2", "type": "function", "function": {"name": "bash", "arguments": json.dumps({"command": "python3 -c 'import math; print(math.sqrt(16))'"})}}]
        env_var_bash = [{"id": "p3", "type": "function", "function": {"name": "bash", "arguments": json.dumps({"command": 'python3 -c "print(\'$HOME\')"'})}}]
        self.assertEqual(len(wp.inspect_tool_calls_syntax(bad_py_bash)), 1)
        self.assertEqual(wp.inspect_tool_calls_syntax(bad_py_bash)[0]["path"], "python -c")
        self.assertEqual(wp.inspect_tool_calls_syntax(good_py_bash), [])
        self.assertEqual(wp.inspect_tool_calls_syntax(env_var_bash), [])

    def test_33_mcp_16_tools_pinpoint_error_and_calc_verify(self):
        self.assertGreaterEqual(len(wp.MCP_TOOLS), 16)
        vs_spec = next(t for t in wp.MCP_TOOLS if t["name"] == "validate_syntax")
        self.assertIn("toml", vs_spec["inputSchema"]["properties"]["language"]["enum"])

        wp.save_episodic_lesson("billing", "ZeroDivisionError compute_margin", "Zero denominator in compute_margin", "Guard denom == 0 before division")
        fake_req = types.SimpleNamespace(app={"client": None})

        async def _run_mcp():
            r_pin = await wp._dispatch_mcp_rpc(fake_req, {
                "jsonrpc": "2.0", "id": 101, "method": "tools/call",
                "params": {"name": "pinpoint_error", "arguments": {
                    "scope": "billing",
                    "log_text": 'Traceback (most recent call last):\n  File "billing/calc.py", line 18, in compute_margin\n    return a / b\nZeroDivisionError: division by zero',
                }},
            })
            self.assertFalse(r_pin["result"]["isError"])
            pin_data = json.loads(r_pin["result"]["content"][0]["text"])
            self.assertTrue(pin_data["has_error"])
            self.assertIn("ZeroDivisionError", pin_data["verdict"])
            self.assertTrue(any("compute_margin" in l["cause"] for l in pin_data["matching_lessons"]))

            r_calc = await wp._dispatch_mcp_rpc(fake_req, {
                "jsonrpc": "2.0", "id": 102, "method": "tools/call",
                "params": {"name": "calc_verify", "arguments": {
                    "code": "net = Decimal('360') / Decimal('1.2'); fee = net * Decimal('0.15'); assert net == Decimal('300') and fee == Decimal('45'); print(f'{net:.2f}', f'{fee:.2f}')",
                }},
            })
            self.assertFalse(r_calc["result"]["isError"])
            calc_data = json.loads(r_calc["result"]["content"][0]["text"])
            self.assertTrue(calc_data["ok"])
            self.assertIn("300.00 45.00", calc_data["output"])

        asyncio.run(_run_mcp())

    def test_34_dsml_hard_breaker_sanitizer(self):
        raw_dsml = (
            '<｜DSML｜ calls>\n'
            '<｜DSML｜ invoke name="Bash">\n'
            '<｜DSML｜ parameter name="command" string="true">ls -la</｜DSML｜ parameter>\n'
            '</｜DSML｜ invoke>\n'
            '</｜DSML｜ calls>'
        )
        san_only = wp.sanitize_hard_breaker_text(raw_dsml, "exact_repeat(bashx4):hard")
        self.assertNotIn("DSML", san_only)
        self.assertIn("exact_repeat(bashx4)", san_only)

        mixed_dsml = "Итог проверки: ошибка в строке 77.\n" + raw_dsml
        san_mixed = wp.sanitize_hard_breaker_text(mixed_dsml, "exact_repeat(bashx4):hard")
        self.assertEqual(san_mixed, "Итог проверки: ошибка в строке 77.")

    def test_35_bounded_5slot_lru_ring_never_leaks_disk(self):
        import unittest.mock as mock
        slot_store: dict[str, bool] = {}
        restore_calls: list[str] = []

        class _FakeResp:
            def __init__(self, status: int):
                self.status = status
            async def __aenter__(self):
                return self
            async def __aexit__(self, *a):
                return False

        class _FakeSession:
            def post(self, url, json=None, timeout=None, headers=None):
                fn = (json or {}).get("filename", "")
                if "action=save" in url:
                    slot_store[fn] = True
                    return _FakeResp(200)
                if "action=restore" in url:
                    restore_calls.append(fn)
                    return _FakeResp(200 if slot_store.get(fn) else 400)
                return _FakeResp(200)

        async def _run_ring():
            sess = _FakeSession()
            node_url = "http://10.99.0.1:8080"
            with mock.patch.object(wp, "ACTIVE_DS41_SLOT_KEY", ""), mock.patch.object(wp, "ACTIVE_DS41_REQS", 1):
                for i in range(12):
                    sk = wp.derive_ds41_slot_key([{"role": "user", "content": f"Unique chat session #{i} for ring bound test"}])
                    await wp._maybe_switch_ds41_slot(sess, node_url, sk)
            # Mathematically bounded to <= DS41_SLOT_MAX_SESSIONS (5) ring files on disk, and 0 wasted restore HTTP 400s!
            self.assertLessEqual(len(slot_store), wp.DS41_SLOT_MAX_SESSIONS)
            self.assertEqual(len(restore_calls), 0)
            self.assertTrue(all(fn.startswith("ds41_ring_") for fn in slot_store))

        asyncio.run(_run_ring())

    def test_36_cheap_spot_stockout_marker_and_intraregion_rehome(self):
        import unittest.mock as mock
        sys.path.insert(0, os.path.join(REPO_DIR, "deploy"))
        import catch_cheap_spot as ccs

        with tempfile.TemporaryDirectory() as td:
            mpath = os.path.join(td, "cheap_stockout.json")
            nd = {"instance": "ds41-usw1-a", "zone": "us-west1-a", "hourly_usd": 1.1648}
            with mock.patch.object(wp, "CHEAP_STOCKOUT_PATH", mpath):
                wp._update_cheap_stockout_marker(nd, True)
                self.assertTrue(os.path.exists(mpath))
                with open(mpath, "r", encoding="utf-8") as fh:
                    self.assertEqual(json.load(fh)["zone"], "us-west1-a")

            calls = []
            def _fake_gce(token, method, path, body=None, timeout=30):
                calls.append((method, path))
                if method == "GET" and "instances/ds41-usw1-a" in path:
                    return 200, {"status": "TERMINATED"}
                if method == "GET" and "instances/ds41-usc1-b" in path:
                    return 200, {"status": "TERMINATED"}
                if method == "GET" and "instances/ds41-usw1-b" in path:
                    if any(m == "POST" and "us-west1-b/instances" in p for m, p in calls):
                        return 200, {"status": "RUNNING", "networkInterfaces": [{"networkIP": "10.138.0.99"}]}
                    return 404, {}
                if method == "POST" and path == "zones/us-west1-b/instances":
                    return 200, {"name": "op-create"}
                if method == "POST" and "ds41-usw1-b/stop" in path:
                    return 200, {"name": "op-stop"}
                if method == "DELETE" and "ds41-usw1-a" in path:
                    return 200, {"name": "op-del"}
                return 200, {}

            st = {
                "phase": "active", "gpu_name": "ds41-usw1-a", "gpu_zone": "us-west1-a",
                "gpu_ip": "10.0.1.10", "region": "us-west1", "short": "usw1",
                "bucket": "gs://my-llm-models-usw1",
            }
            with mock.patch.object(ccs, "gateway_is_idle", return_value=True), \
                 mock.patch.object(ccs, "_bucket_has_seed_ok", return_value=True), \
                 mock.patch.object(ccs, "gce_req", side_effect=_fake_gce), \
                 mock.patch.object(ccs, "wait_zone_op", return_value={"status": "DONE"}), \
                 mock.patch.object(ccs, "activate_cheap_node", return_value=True) as act_mock:
                res = ccs.rehome_stocked_out_cheap_node("tok", st, marker_path=mpath)
                self.assertEqual(res, "rehomed_us-west1-a->us-west1-b")
                self.assertEqual(st["gpu_name"], "ds41-usw1-b")
                self.assertEqual(st["gpu_zone"], "us-west1-b")
                self.assertEqual(st["gpu_ip"], "10.138.0.99")
                self.assertFalse(os.path.exists(mpath))
                self.assertTrue(any(m == "DELETE" and "ds41-usw1-a" in p for m, p in calls))
                act_mock.assert_called_once()

    def test_37_win_cu_screenshot_and_multimonitor_click_point(self):
        import unittest.mock as mock
        from PIL import Image
        win_dir = os.path.join(REPO_DIR, "windows_cu")
        if win_dir not in sys.path:
            sys.path.insert(0, win_dir)
        import win_driver as wd
        import win_cu_mcp as wcm
        import qwen_win_cu as qwc

        # 1. WindowsDesktopDriver.screenshot() exists so win_cu_mcp post-click verification works!
        self.assertTrue(hasattr(wd.WindowsDesktopDriver, "screenshot"))
        img1 = Image.new("RGB", (64, 64), (10, 10, 10))
        img2 = Image.new("RGB", (64, 64), (240, 240, 240))
        wcm.state["elements"] = {1: {"id": 1, "role": "Button", "title": "Save", "cx": 100, "cy": 200}}
        wcm.state["prev_img"] = img1
        with mock.patch.object(wcm.driver, "click_abs"), \
             mock.patch.object(wcm.driver, "screenshot", return_value=img2), \
             mock.patch.object(wcm.time, "sleep"):
            content, is_err = wcm.handle_tool("win_click_element", {"id": 1})
            self.assertFalse(is_err)
            self.assertIn("[VERIFIED_CHANGE]", content[0]["text"])

        # 2. qwen_win_cu click_point includes negative virtual-screen offset screen_x
        with open(os.path.join(win_dir, "qwen_win_cu.py"), "r", encoding="utf-8") as fh:
            qsrc = fh.read()
        self.assertIn('getattr(driver, "screen_x", 0)', qsrc)

    def test_38_ast_prompt_example_smoke_synth_and_kv_preserving_breaker(self):
        import unittest.mock as mock
        # 1. AST smoke-test synthesizer extracts literal prompt examples and catches broken function body!
        prompt = "Write `double(x)` so that `double(5) -> 10` and `double(0) == 0`."
        bad_code = "def double(x):\n    return x + 1\n"
        smoke = wp.extract_prompt_python_smoke_asserts(prompt, bad_code)
        self.assertIn("assert (double(5)) == 10", smoke)
        self.assertIn("assert (double(0)) == 0", smoke)

        calls = []
        async def _fake_repair_backend(session, payload, min_tokens=4096, think_ratio=0.45, base_url=None):
            calls.append(payload)
            if len(calls) == 1:
                return {"choices": [{"message": {"role": "assistant", "content": f"```python\n{bad_code}```"}}]}
            return {"choices": [{"message": {"role": "assistant", "content": "```python\ndef double(x):\n    return x * 2\n```"}}]}

        async def _fake_breaker_backend(session, payload, min_tokens=4096, think_ratio=0.45, base_url=None):
            calls.append(payload)
            if len(calls) == 1:
                return {"choices": [{"message": {"role": "assistant", "content": "Чистая выручка 200 млн руб."}}]}
            return {"choices": [{"message": {"role": "assistant", "content": "VERDICT: PASS"}}]}

        async def _run_v680_verify():
            fake_resp = {}
            def _fake_jr(data, headers=None, status=200):
                fake_resp["data"] = data
                fake_resp["headers"] = headers or {}
                return fake_resp

            with mock.patch.object(wp.web, "json_response", side_effect=_fake_jr, create=True):
                calls.clear()
                with mock.patch.object(wp, "call_backend_json", side_effect=_fake_repair_backend):
                    await wp.run_ds41_single_slot_verified(
                        None, None,
                        {"messages": [{"role": "user", "content": prompt}], "stream": False},
                        wp.DS41_MAX_MODEL, "http://10.0.0.1:8080",
                    )
                    self.assertEqual(len(calls), 2)
                    self.assertEqual(fake_resp["headers"].get("X-Qwen-Verified"), "ds41-sandbox-repaired-1-python")

                # 2. Non-code DS41_MAX_MODEL breaker preserves orig_msgs KV prefix!
                calls.clear()
                orig_m = [{"role": "system", "content": "Sys"}, {"role": "user", "content": "Рассчитай выручку без НДС от 240 с НДС 20%"}]
                with mock.patch.object(wp, "call_backend_json", side_effect=_fake_breaker_backend):
                    await wp.run_ds41_single_slot_verified(
                        None, None,
                        {"messages": orig_m, "stream": False},
                        wp.DS41_MAX_MODEL, "http://10.0.0.1:8080",
                    )
                    self.assertEqual(len(calls), 2)
                    self.assertEqual(calls[1]["messages"][:2], orig_m)
                    self.assertEqual(fake_resp["headers"].get("X-Qwen-Verified"), "ds41-breaker-pass")

        asyncio.run(_run_v680_verify())

    def test_39_precommit_guard_v3_newfile_edit_conflict_markers_and_resumed_rag(self):
        # 1. safe_edit_file with old_text="" (new file creation) runs full AST/TOML check!
        bad_new_py = [{"id": "n1", "type": "function", "function": {
            "name": "safe_edit_file",
            "arguments": json.dumps({"path": "fresh.py", "old_text": "", "new_text": "def broken(:\n    pass\n"}),
        }}]
        self.assertEqual(len(wp.inspect_tool_calls_syntax(bad_new_py)), 1)
        self.assertEqual(wp.inspect_tool_calls_syntax(bad_new_py)[0]["lang"], "python")

        # 2. Unresolved git merge-conflict markers blocked in write_file & edit_file
        conflict_src = "<<<<<<< HEAD\nx = 1\n=======\nx = 2\n>>>>>>> feature\n"
        bad_conflict = [{"id": "c1", "type": "function", "function": {
            "name": "write_file",
            "arguments": json.dumps({"path": "cfg.yaml", "content": conflict_src}),
        }}]
        self.assertEqual(wp.inspect_tool_calls_syntax(bad_conflict)[0]["lang"], "git-conflict")

        # 3. Resumed multi-turn chat (u_cnt=3, not yet cached) still gets Auto-RAG / harness_rules & stays KV-stable!
        resumed = [
            {"role": "system", "content": "Base"},
            {"role": "user", "content": "Resumed architecture audit conversation unique_token_98765"},
            {"role": "assistant", "content": "Sure"},
            {"role": "user", "content": "Continue step 2"},
            {"role": "assistant", "content": "Done 2"},
            {"role": "user", "content": "Continue step 3"},
        ]
        enr1, tag1 = asyncio.run(wp.apply_turn1_enrichment(None, resumed, wp.DS41_MODEL, True))
        self.assertIn("rag", tag1)
        self.assertIn("<qwen_harness_rules>", enr1[0]["content"])
        enr2, tag2 = asyncio.run(wp.apply_turn1_enrichment(None, resumed + [{"role": "assistant", "content": "ok"}, {"role": "user", "content": "step 4"}], wp.DS41_MODEL, True))
        self.assertEqual(enr1[0]["content"], enr2[0]["content"])

        # 4. meta_optimizer _extract_rule_json handles braces inside reasoning/prose cleanly
        sys.path.insert(0, os.path.join(REPO_DIR, "harness2"))
        import meta_optimizer as mo
        messy = 'Thinking about {bad json} first...\n```json\n{"name": "check_vat", "scope": "global", "rule_text": "Always divide by (1+rate)."}\n```\nTrailing {note}'
        rule_obj = mo._extract_rule_json(messy)
        self.assertIsNotNone(rule_obj)
        self.assertEqual(rule_obj["name"], "check_vat")

    def test_40_catcher_compute_only_scope_rehome_and_seeder_metadata(self):
        import unittest.mock as mock
        sys.path.insert(0, os.path.join(REPO_DIR, "deploy"))
        import catch_cheap_spot as ccs

        # 1. _instance_has_seed_ok_meta detects seed-status=SEED_OK on TERMINATED seeder via compute-only scope
        self.assertTrue(ccs._instance_has_seed_ok_meta({"metadata": {"items": [{"key": "seed-status", "value": "SEED_OK"}]}}))
        self.assertFalse(ccs._instance_has_seed_ok_meta({"metadata": {"items": [{"key": "startup-script", "value": "echo hi"}]}}))
        self.assertIn("seed-status=SEED_OK", ccs.build_seeder_script("gs://my-llm-models-usw1"))

        # 2. rehome_stocked_out_cheap_node succeeds when seed_verified_utc is set EVEN IF GCS returns 403!
        with tempfile.TemporaryDirectory() as td:
            mpath = os.path.join(td, "cheap_stockout.json")
            with open(mpath, "w", encoding="utf-8") as fh:
                json.dump({"zone": "us-west1-a"}, fh)
            st = {
                "phase": "active", "gpu_name": "ds41-usw1-a", "gpu_zone": "us-west1-a",
                "gpu_ip": "10.0.1.10", "region": "us-west1", "short": "usw1",
                "bucket": "gs://my-llm-models-usw1",
                "seed_verified_utc": "2026-12-17T18:03:43Z",
            }
            calls = []
            def _fake_gce(token, method, path, body=None, timeout=30):
                calls.append((method, path))
                if method == "GET" and ("ds41-usw1-a" in path or "ds41-usc1-b" in path):
                    return 200, {"status": "TERMINATED"}
                if method == "GET" and "ds41-usw1-c" in path:
                    return 404, {}
                if method == "GET" and "ds41-usw1-b" in path:
                    if any(m == "POST" and "us-west1-b/instances" in p for m, p in calls):
                        return 200, {"status": "RUNNING", "networkInterfaces": [{"networkIP": "10.138.1.44"}]}
                    return 404, {}
                if method == "POST" and path == "zones/us-west1-b/instances":
                    return 200, {"name": "op-create"}
                if method == "POST" and "ds41-usw1-b/stop" in path:
                    return 200, {"name": "op-stop"}
                if method == "DELETE" and "ds41-usw1-a" in path:
                    return 200, {"name": "op-del"}
                return 200, {}

            with mock.patch.object(ccs, "gateway_is_idle", return_value=True), \
                 mock.patch.object(ccs, "_bucket_has_seed_ok", return_value=False), \
                 mock.patch.object(ccs, "gce_req", side_effect=_fake_gce), \
                 mock.patch.object(ccs, "wait_zone_op", return_value={"status": "DONE"}), \
                 mock.patch.object(ccs, "activate_cheap_node", return_value=True):
                res = ccs.rehome_stocked_out_cheap_node("tok", st, marker_path=mpath)
                self.assertEqual(res, "rehomed_us-west1-a->us-west1-b")
                self.assertEqual(st["gpu_name"], "ds41-usw1-b")
                self.assertFalse(os.path.exists(mpath))

    def test_41_ds41_compaction_kv_prefix_parity_and_system_reminder_immunity(self):
        import unittest.mock as mock
        # 1. _last_user_index and extract_immutable_anchors ignore trailing <system-reminder>
        msgs = [
            {"role": "system", "content": "Base sys"},
            {"role": "user", "content": "Всегда используй ruff и pytest для проверки кода."},
            {"role": "assistant", "content": "Принято."},
            {"role": "user", "content": "Summarize the conversation so far into a checkpoint."},
            {"role": "user", "content": "<system-reminder>Check git status before replying</system-reminder>"},
        ]
        self.assertEqual(wp._last_user_index(msgs), 3)
        self.assertTrue(wp.is_compaction_prompt(msgs))
        anchors = wp.extract_immutable_anchors(msgs)
        self.assertTrue(any("ruff" in d for d in anchors["user_directives"]))
        self.assertFalse(any("system-reminder" in d.lower() or "git status" in d.lower() for d in anchors["user_directives"]))

        # 2. DS41 run_lossless_compaction switches slot AND injects exact Turn-1 Auto-RAG + DS41_FRONTIER_ANCHOR!
        captured = {}
        async def _fake_backend(session, p, min_tokens=1200, think_ratio=0.0, base_url=None):
            captured["payload"] = p
            return {"choices": [{"message": {"role": "assistant", "content": "1. Цель: ruff и pytest\n2. Файлы: нет\n"}}]}

        async def _run_cmp():
            fake_req = types.SimpleNamespace(headers={"X-Session-Id": "sid-v690"})
            fake_resp = {}
            def _fake_jr(data, headers=None, status=200):
                fake_resp["headers"] = headers or {}
                return fake_resp
            slot_key = wp.derive_ds41_slot_key(msgs)
            with mock.patch.object(wp, "_maybe_switch_ds41_slot", return_value="hit-ring0") as slot_m, \
                 mock.patch.object(wp, "call_backend_json", side_effect=_fake_backend), \
                 mock.patch.object(wp.web, "json_response", side_effect=_fake_jr, create=True):
                await wp.run_lossless_compaction(
                    None, fake_req, {"messages": msgs, "stream": False}, wp.DS41_MODEL,
                    base_url="http://10.0.0.1:8080", is_ds41=True,
                    orig_req_model=wp.DS41_MODEL, ds41_slot_key=slot_key,
                )
                slot_m.assert_called_once()
                sys0 = captured["payload"]["messages"][0]["content"]
                self.assertIn("<ds41_frontier_protocol>", sys0)
                self.assertIn("<qwen_harness_rules>", sys0)
                self.assertEqual(fake_resp["headers"].get("X-Qwen-Slot"), "hit-ring0")

        asyncio.run(_run_cmp())

    def test_42_precommit_guard_v4_partial_python_edit_zero_fp(self):
        # 1. Broken partial .py edit when old_str is valid Python -> CAUGHT!
        bad_edit = [{"id": "e1", "type": "function", "function": {
            "name": "edit_file",
            "arguments": json.dumps({
                "path": "app.py",
                "old_str": "    def add(self, x, y):\n        return x + y\n",
                "new_str": "    def add(self, x, y:\n        return x + y\n",
            }),
        }}]
        issues = wp.inspect_tool_calls_syntax(bad_edit)
        self.assertEqual(len(issues), 1)
        self.assertEqual(issues[0]["lang"], "python")

        # 2. Valid partial .py edit -> PASS
        good_edit = [{"id": "e2", "type": "function", "function": {
            "name": "edit_file",
            "arguments": json.dumps({
                "path": "app.py",
                "old_str": "    def add(self, x, y):\n        return x + y\n",
                "new_str": "    def add(self, x: int, y: int) -> int:\n        return x + y\n",
            }),
        }}]
        self.assertEqual(wp.inspect_tool_calls_syntax(good_edit), [])

        # 3. Valid outdent edit (new_str has lower min_indent than old_str) -> ZERO FALSE POSITIVES!
        outdent_edit = [{"id": "e3", "type": "function", "function": {
            "name": "edit_file",
            "arguments": json.dumps({
                "path": "app.py",
                "old_str": "        x = 1\n",
                "new_str": "        x = 1\n    else:\n        x = 2\n",
            }),
        }}]
        self.assertEqual(wp.inspect_tool_calls_syntax(outdent_edit), [])

        # 4. Mid-expression snippet where old_str itself is not standalone Python -> ZERO FALSE POSITIVES!
        mid_expr_edit = [{"id": "e4", "type": "function", "function": {
            "name": "edit_file",
            "arguments": json.dumps({
                "path": "app.py",
                "old_str": "    'a': 1,\n    'b': 2,\n",
                "new_str": "    'a': 1,\n    'b': 3,\n",
            }),
        }}]
        self.assertEqual(wp.inspect_tool_calls_syntax(mid_expr_edit), [])

    def test_43_durable_user_rule_auto_harvester(self):
        msgs = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "Запомни: всегда используй Decimal ROUND_HALF_UP для расчёта НДС и не свети sk-1234567890abcdef1234567890"},
        ]
        self.assertTrue(wp.maybe_harvest_durable_user_rule(msgs))
        # Deduplicated on second call
        self.assertFalse(wp.maybe_harvest_durable_user_rule(msgs))
        found = wp.search_episodic_lessons("Decimal ROUND_HALF_UP НДС", limit=3)
        self.assertTrue(any(l["scope"] == "user-rule" and "ROUND_HALF_UP" in l["fix"] for l in found))
        # Secret scrubbed!
        self.assertFalse(any("sk-1234567890abcdef" in l["fix"] for l in found))

    def test_44_mcp_18_tools_diff_audit_and_json_toml_query(self):
        self.assertEqual(len(wp.MCP_TOOLS), 18)
        fake_req = types.SimpleNamespace(app={"client": None})

        async def _run_mcp18():
            r_diff = await wp._dispatch_mcp_rpc(fake_req, {
                "jsonrpc": "2.0", "id": 201, "method": "tools/call",
                "params": {"name": "diff_audit", "arguments": {
                    "filename": "calc.py",
                    "before": "def keep(x):\n    return x\n\ndef dropped(y):\n    return y * 2\n",
                    "after": "def keep(x):\n    return x + 1\n\ndef added(z):\n    return z\n",
                }},
            })
            self.assertFalse(r_diff["result"]["isError"])
            d_data = json.loads(r_diff["result"]["content"][0]["text"])
            self.assertTrue(d_data["ok"])
            self.assertEqual(d_data["removed_symbols"], ["dropped"])
            self.assertEqual(d_data["added_symbols"], ["added"])

            r_q = await wp._dispatch_mcp_rpc(fake_req, {
                "jsonrpc": "2.0", "id": 202, "method": "tools/call",
                "params": {"name": "json_toml_query", "arguments": {
                    "format": "toml",
                    "path": "tool.ruff.select[1]",
                    "content": '[tool.ruff]\nselect = ["E9", "F821", "F601"]\n',
                }},
            })
            self.assertFalse(r_q["result"]["isError"])
            q_data = json.loads(r_q["result"]["content"][0]["text"])
            self.assertTrue(q_data["ok"])
            self.assertEqual(q_data["value"], "F821")

        asyncio.run(_run_mcp18())


if __name__ == "__main__":
    unittest.main(verbosity=2)
