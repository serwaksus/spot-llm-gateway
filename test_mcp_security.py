"""Offline MCP contract, handler, credential routing and benchmark boundary tests."""
import asyncio
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import test_gateway_v55 as legacy
from PIL import Image

wp = legacy.wp
import super_harness_mcp as shm
import win_cu_mcp as wm
import gateway_http as gh
from harness2 import golden_bench as gb


class TestToolContracts(unittest.TestCase):
    def test_all_31_declarations_have_boolean_hints(self):
        declarations = wp.MCP_TOOLS + shm.TOOLS + wm.TOOLS
        self.assertEqual(len(declarations), 31)
        self.assertEqual(len({t["name"] for t in declarations}), 31)
        for t in declarations:
            with self.subTest(tool=t["name"]):
                a = t["annotations"]
                self.assertEqual(set(a), {"readOnlyHint", "destructiveHint", "idempotentHint", "openWorldHint"})
                self.assertTrue(all(type(v) is bool for v in a.values()))
        annotations = {t["name"]: t["annotations"] for t in declarations}
        for name in ("run_sandbox", "calc_verify", "run_utf8_cmd", "verify_gate",
                     "worktree_best_of_n", "win_click_point", "win_click_element", "win_hotkey", "win_type_text", "win_launch"):
            self.assertTrue(annotations[name]["destructiveHint"])
            self.assertFalse(annotations[name]["readOnlyHint"])
        for name in ("lesson_search", "pinpoint_error"):
            self.assertFalse(annotations[name]["idempotentHint"])
            self.assertFalse(annotations[name]["readOnlyHint"])

    def test_gateway_tools_dispatch_all_18(self):
        async def run():
            fake_req = SimpleNamespace(app={"client": None})
            async def call(name, args):
                response = await wp._dispatch_mcp_rpc(fake_req, {"jsonrpc":"2.0","id":1,
                    "method":"tools/call","params":{"name":name,"arguments":args}})
                self.assertFalse(response["result"]["isError"], (name,response))
                return json.loads(response["result"]["content"][0]["text"])
            listing = await wp._dispatch_mcp_rpc(fake_req, {"method":"tools/list","id":2})
            self.assertEqual(listing["result"]["tools"], wp.MCP_TOOLS)
            # Controlled fixture DB; do not contact any real provider.
            with mock.patch.object(wp,"multi_search",new=mock.AsyncMock(return_value=[{"title":"fixture"}])), \
                 mock.patch.object(wp,"fetch_clean_url",new=mock.AsyncMock(return_value={"text":"fixture"})):
                self.assertEqual((await call("web_search",{"query":"fixture"}))["results"][0]["title"],"fixture")
                self.assertEqual((await call("fetch_url",{"url":"https://example.test"}))["text"],"fixture")
            row = await call("memory_save",{"topic":"mcpfixture", "fact":"registryfixture"})
            self.assertTrue((await call("memory_search",{"query":"registryfixture"}))["memories"])
            self.assertEqual((await call("memory_delete",{"id":row["id"]}))["status"],"deleted")
            self.assertTrue((await call("run_sandbox",{"code":"print(42)","language":"python"}))["ok"])
            self.assertIn("f",str(await call("ast_outline",{"code":"def f(): return 1","language":"python"})))
            cid, _, _ = wp.archive_conversation_checkpoint([{"role":"user","content":"fixture_checkpoint"}],"fixture",{})
            self.assertIn(cid,str(await call("recall_checkpoint",{"checkpoint_id":cid})))
            self.assertIn("fixture_checkpoint",str(await call("get_archived_message",{"checkpoint_id":cid,"msg_idx":0})))
            blob = wp.save_tool_blob("fixture_blob")
            self.assertEqual((await call("get_tool_blob",{"blob_id":blob}))["text"],"fixture_blob")
            await call("validate_syntax",{"code":"x = 1","language":"python"})
            self.assertTrue((await call("lesson_save",{"scope":"mcpfixture","keywords":"fixture error","cause":"fixture error","fix":"correct fixture"}))["ok"])
            self.assertTrue((await call("lesson_search",{"query":"mcpfixture fixture error"}))["lessons"])
            self.assertIn("rules",await call("harness_rules_list",{}))
            self.assertTrue((await call("pinpoint_error",{"log_text":"ZeroDivisionError: division by zero","scope":"mcpfixture"}))["ok"])
            self.assertTrue((await call("calc_verify",{"code":"assert Decimal('0.1') + Decimal('0.2') == Decimal('0.3')"}))["ok"])
            self.assertTrue((await call("diff_audit",{"before":"x=1","after":"x=2"}))["ok"])
            self.assertEqual((await call("json_toml_query",{"content":'{"x":3}',"format":"json","path":"x"}))["value"],3)
        with tempfile.TemporaryDirectory() as d, mock.patch.object(wp,"MEM_DB",str(Path(d)/"memory.db")):
            wp.init_memory_db()
            asyncio.run(run())

    def test_super_harness_five_dispatchers(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); file=root/"f.py"; file.write_text("x = 1\n")
            cases = [
              ("repo_map",{"root_dir":tmp}),
              ("safe_edit_file",{"path":str(file),"old_text":"x = 1","new_text":"x = 2"}),
              ("run_utf8_cmd",{"command":'"'+sys.executable+'" -c "print(42)"',"cwd":tmp}),
              ("verify_gate",{"root_dir":tmp,"test_cmd":'"'+sys.executable+'" -c "assert True"'}),
            ]
            for name,args in cases:
                with self.subTest(tool=name):
                    content,error = shm.handle_tool(name,args)
                    self.assertFalse(error,content)
            self.assertEqual(file.read_text(),"x = 2\n")
            with mock.patch.object(shm,"tool_worktree_best_of_n",return_value={"ok":True,"diff":"fixture"}) as work:
                content,error=shm.handle_tool("worktree_best_of_n",{"root_dir":tmp,"task_prompt":"fixture","verify_cmd":"true","n":1})
                self.assertFalse(error,content); work.assert_called_once()

    def test_windows_eight_dispatchers_using_synthetic_screen(self):
        im=Image.new("RGB",(320,200),"white")
        fake=mock.Mock(screen_w=320,screen_h=200,screen_x=0,screen_y=0)
        fake.observe.return_value=(im,[{"id":1,"cx":50,"cy":40,"role":"Button","title":"fixture","left":40,"top":30,"right":60,"bottom":50}],"fixture")
        fake.screenshot.return_value=im
        fake.list_windows.return_value=["fixture"]
        state={"elements":{},"prev_img":None,"zoom_crop":None,"sx":1.0,"sy":1.0}
        with mock.patch.object(wm,"driver",fake),mock.patch.object(wm,"state",state), \
             mock.patch.object(wm,"draw_som_and_grid",return_value=im),mock.patch.object(wm.time,"sleep"):
            for name,args in [
                ("win_observe",{}),("win_click_element",{"id":1}),
                ("win_click_point",{"x_norm":0.5,"y_norm":0.5}),
                ("win_type_text",{"text":"fixture","id":1}),
                ("win_hotkey",{"combo":"ctrl+a"}),("win_scroll",{"dy":1}),
                ("win_launch",{"target":"notepad"}),("win_list_windows",{}),
            ]:
                with self.subTest(name=name):
                    content,error=wm.handle_tool(name,args)
                    self.assertFalse(error,content)
            fake.type_text.assert_called_once_with("fixture",False)
            fake.navigate.assert_called_once_with("notepad")
            _,error=wm.handle_tool("win_launch",{"target":"powershell.exe"})
            self.assertTrue(error)


class TestCredentialBoundary(unittest.TestCase):
    def test_reject_insecure_and_ambiguous_destinations(self):
        for url in ("", "http://example.test", "https://your-gateway.example.com/v1",
                    "https://a.example@b.example", "https://a.example?x=y",
                    "https://a.example/#frag", "https://a.example\\@b.example",
                    "https://a.example:bad", "https://a.example:0", "https://a.example\n"):
            with self.subTest(url=url),mock.patch.object(gh.urllib.request,"build_opener") as opener:
                with self.assertRaises(ValueError):
                    gh.open_gateway_request(url,"/v1/models","synthetic")
                opener.assert_not_called()

    def test_https_request_and_redirect_denied(self):
        with mock.patch.object(gh.urllib.request,"build_opener") as build:
            gh.open_gateway_request("https://gateway.example.test/v1/","/chat/completions",
                                    "synthetic",data=b"{}",timeout=12)
            no_redirect=build.call_args.args[0]
            req=build.return_value.open.call_args.args[0]
            self.assertEqual(req.full_url,"https://gateway.example.test/v1/chat/completions")
            self.assertEqual(req.get_header("Authorization"),"Bearer synthetic")
            self.assertIsNone(no_redirect.redirect_request(req,None,302,"",{},"https://other.example.test/"))
            self.assertIsNone(no_redirect.redirect_request(req,None,307,"",{},"http://gateway.example.test/"))
        with self.assertRaises(ValueError):
            gh.open_gateway_request("https://gateway.example.test","//evil.example","synthetic")


class TestBenchmarkIsolation(unittest.TestCase):
    def test_command_is_container_not_host_python(self):
        with mock.patch.object(gb.subprocess,"run",return_value=SimpleNamespace(returncode=0,stdout=b"BENCH_PY_OK",stderr=b"")) as run:
            self.assertTrue(gb.verify_py("x=1","assert x==1")[0])
            cmd=run.call_args.args[0]; kw=run.call_args.kwargs
            self.assertEqual(cmd[:2],["docker","run"])
            for arg in ("--network","none","--read-only","--cap-drop","ALL","--pull","never","65534:65534"):
                self.assertIn(arg,cmd)
            self.assertNotIn("-v",cmd); self.assertNotIn("--mount",cmd)
            self.assertIn(b"assert x==1",kw["input"])
    def test_missing_docker_never_falls_back_to_host(self):
        with mock.patch.object(gb.subprocess,"run",side_effect=FileNotFoundError) as run:
            self.assertFalse(gb.verify_py("print(1)","")[0]); run.assert_called_once()
        with mock.patch.object(gb.shutil,"which",return_value=None),mock.patch.object(gb,"load_api_key") as key:
            with self.assertRaises(RuntimeError): gb.run_benchmark("fixture")
            key.assert_not_called()
    def test_partial_edit_uses_container_verifier(self):
        msg={"tool_calls":[{"function":{"name":"edit_file","arguments":json.dumps({"old_str":"len(self.buf) > self.limit","new_str":"len(self.buf) >= self.limit"})}}]}
        with mock.patch.object(gb,"verify_py",return_value=(True,"ok")) as verify:
            self.assertTrue(gb._verify_partial_edit_batcher(msg))
            self.assertIn("len(self.buf) >= self.limit",verify.call_args.args[0])
            self.assertIn('b.push("d")',verify.call_args.args[1])
    def test_timeout_removes_only_own_container(self):
        with mock.patch.object(gb.subprocess,"run",side_effect=[subprocess.TimeoutExpired("docker",15),SimpleNamespace(returncode=0)]) as run:
            self.assertFalse(gb.verify_py("while True: pass","")[0])
            create=run.call_args_list[0].args[0]
            name=create[create.index("--name")+1]
            self.assertEqual(run.call_args_list[1].args[0],["docker","rm","-f",name])


if __name__ == "__main__":
    unittest.main()
