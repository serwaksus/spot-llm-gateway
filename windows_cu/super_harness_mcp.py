#!/usr/bin/env python3
"""
Local Windows/macOS Super-Harness stdio MCP Server (`super_harness_mcp.py`) for `zcode` & `OpenCode`!
Zero external pip dependencies required (stdlib only; uses `ruff` if installed).

Plugs directly into zcode or OpenCode `mcpServers`:
  "qwen-super-harness": { "command": "python", "args": ["C:\\qwen-cu\\super_harness_mcp.py"] }

Tools exposed ($0, local execution, forced UTF-8, zero PowerShell quoting hell!):
  1. repo_map(root_dir, max_chars)        : PageRank-ranked AST/symbol architecture map (~1.5K tokens)
  2. safe_edit_file(path, old, new, ...)  : Exact/fuzzy patch + anti-lazy-stub + instant syntax check + auto-rollback!
  3. run_utf8_cmd(command, cwd, shell)    : UTF-8 PowerShell (-EncodedCommand -> 0 quoting bugs!) / bash runner
  4. verify_gate(root_dir, test_cmd)      : Auto-detect pytest/unittest/npm/ruff or run custom GREEN/RED gate
  5. worktree_best_of_n(root_dir, ...)    : Parallel isolated git-worktree Best-of-N coding + verified GREEN diff!
"""
import ast
import base64
import concurrent.futures
import difflib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from gateway_http import open_gateway_request, gateway_base

# Force UTF-8 stdio on Russian Windows (prevents CP1251 mojibake & UnicodeEncodeError in zcode/OpenCode)
for _s in (sys.stdin, sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        try:
            _s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

IS_WINDOWS = (sys.platform == "win32")
CREATE_NO_WINDOW = 0x08000000 if IS_WINDOWS else 0
IGNORE_DIRS = {".git", "__pycache__", "node_modules", ".venv", "venv", "env", "dist", "build", "target", ".mypy_cache", ".pytest_cache", ".ruff_cache", ".next", ".idea", ".vscode"}
CODE_EXTS = {".py", ".js", ".ts", ".tsx", ".jsx", ".go", ".rs", ".ps1", ".sh", ".swift", ".c", ".cpp", ".h", ".hpp", ".java", ".cs"}

LAZY_STUB_RE = re.compile(
    r"^\s*(?:#|//|/\*)\s*(?:\.\.\.|…)\s*(?:rest\s+of|existing|remaining|unchanged|same\s+as\s+before|остальной\s+код|без\s+изменений)|"
    r"^\s*(?:#|//)\s*(?:TODO|FIXME)\s*:?\s*(?:implement\s+the\s+rest|add\s+remaining|дописать\s+остальное)",
    re.I | re.M,
)
DANGEROUS_CMD_RE = re.compile(
    r"(?:\bformat\s+[a-z]:|\bdiskpart\b|\brm\s+-rf\s+/(?:\s|$)|\bRemove-Item\b.*-Recurse.*\b[A-Za-z]:\\(?:Windows|Users)?(?:\s|$)|\bshutdown\s+/[sr]\b|\breg\s+delete\b.*HKLM)",
    re.I,
)


def _find_ruff_bin() -> str | None:
    ruff = shutil.which("ruff")
    if ruff:
        return ruff
    cand = Path(sys.executable).resolve().parent / ("ruff.exe" if IS_WINDOWS else "ruff")
    return str(cand) if cand.is_file() else None


def _check_syntax_local(path: str, text: str) -> tuple[bool, str]:
    ext = os.path.splitext(path.lower())[1]
    if ext == ".py":
        try:
            ast.parse(text, filename=path)
        except SyntaxError as e:
            return False, f"Python SyntaxError line {e.lineno}: {e.msg}"
        ruff = _find_ruff_bin()
        if ruff and len(text) < 200_000:
            try:
                p = subprocess.run(
                    [ruff, "check", "--no-cache", "--isolated", "--select=E9,F821,F822,F823,F601,F701,F702,F704,F706", "--stdin-filename", path, "-"],
                    input=text.encode("utf-8", "replace"),
                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=3, creationflags=CREATE_NO_WINDOW,
                )
                if p.returncode == 1:
                    out = (p.stdout or p.stderr).decode("utf-8", "replace").strip()
                    lines = [ln for ln in out.splitlines() if ln.strip() and not ln.startswith("Found ")][:4]
                    if lines:
                        return False, "ruff: " + " | ".join(lines)
            except Exception:
                pass
        return True, "py-ast-ok"
    if ext == ".json":
        try:
            json.loads(text)
            return True, "json-ok"
        except Exception as e:
            return False, f"JSON error: {e}"
    if ext == ".toml":
        try:
            import tomllib
            tomllib.loads(text)
            return True, "toml-ok"
        except ImportError:
            return True, "toml-unchecked"
        except Exception as e:
            return False, f"TOML error: {e}"
    if ext in (".yaml", ".yml"):
        try:
            import yaml  # type: ignore
            yaml.safe_load(text)
            return True, "yaml-ok"
        except ImportError:
            return True, "yaml-unchecked"
        except Exception as e:
            return False, f"YAML error: {e}"
    return True, "ok"


def tool_safe_edit_file(path: str, old_text: str, new_text: str, fuzzy: bool = True, dry_run: bool = False) -> dict:
    p = Path(path).expanduser()
    if LAZY_STUB_RE.search(new_text or ""):
        return {"ok": False, "error": "Blocked lazy placeholder stub in new_text. Emit complete replacement code."}

    # Create new file if old_text is empty and file doesn't exist yet
    if not p.exists():
        if old_text:
            return {"ok": False, "error": f"File not found: {p}"}
        ok_syn, syn_msg = _check_syntax_local(str(p), new_text)
        if not ok_syn:
            return {"ok": False, "error": f"Syntax check failed (not written): {syn_msg}"}
        if not dry_run:
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(new_text, encoding="utf-8", newline="\n")
        return {"ok": True, "action": "created", "path": str(p), "syntax": syn_msg, "dry_run": dry_run}

    raw = p.read_bytes()
    has_bom = raw.startswith(b"\xef\xbb\xbf")
    text = raw.decode("utf-8-sig" if has_bom else "utf-8", errors="replace")
    crlf = "\r\n" in text
    norm_text = text.replace("\r\n", "\n")
    norm_old = (old_text or "").replace("\r\n", "\n")
    norm_new = (new_text or "").replace("\r\n", "\n")

    if not norm_old:
        return {"ok": False, "error": "old_text is empty for existing file; pass exact target block to replace."}

    match_mode = "exact"
    cnt = norm_text.count(norm_old)
    if cnt == 1:
        updated = norm_text.replace(norm_old, norm_new, 1)
    elif cnt > 1:
        return {"ok": False, "error": f"Ambiguous old_text: matched {cnt} times. Include 2-3 surrounding lines."}
    elif fuzzy:
        # Whitespace-tolerant line-by-line matcher (fixes trailing spaces / minor indent mismatch)
        src_lines = norm_text.splitlines(keepends=True)
        old_lines = [ln.strip() for ln in norm_old.splitlines() if ln.strip() != ""]
        if not old_lines:
            return {"ok": False, "error": "old_text not found (empty after strip)."}
        matches = []
        n_old = len(norm_old.splitlines())
        old_stripped_all = [ln.rstrip() for ln in norm_old.splitlines()]
        for i in range(0, len(src_lines) - n_old + 1):
            window = [ln.rstrip() for ln in src_lines[i : i + n_old]]
            if window == old_stripped_all:
                matches.append((i, i + n_old))
        if len(matches) != 1:
            return {"ok": False, "error": f"old_text not found (fuzzy matches={len(matches)}). Check exact lines."}
        a, b = matches[0]
        match_mode = "fuzzy-rstrip"
        rep_block = norm_new if (norm_new.endswith("\n") or b == len(src_lines)) else norm_new + "\n"
        updated = "".join(src_lines[:a]) + rep_block + "".join(src_lines[b:])
    else:
        return {"ok": False, "error": "old_text not found in file."}

    ok_syn, syn_msg = _check_syntax_local(str(p), updated)
    if not ok_syn:
        return {"ok": False, "rolled_back": True, "error": f"Post-edit syntax validation failed -> ROLLED BACK: {syn_msg}"}

    diff_lines = list(difflib.unified_diff(
        norm_text.splitlines(), updated.splitlines(),
        fromfile=f"a/{p.name}", tofile=f"b/{p.name}", lineterm="", n=2,
    ))
    diff_preview = "\n".join(diff_lines[:80])

    if not dry_run:
        out_str = updated.replace("\n", "\r\n") if crlf else updated
        out_bytes = (b"\xef\xbb\xbf" if has_bom else b"") + out_str.encode("utf-8")
        tmp = p.with_suffix(p.suffix + ".qwen_tmp")
        tmp.write_bytes(out_bytes)
        os.replace(tmp, p)

    return {
        "ok": True,
        "path": str(p),
        "match_mode": match_mode,
        "syntax": syn_msg,
        "dry_run": dry_run,
        "diff": diff_preview,
    }


def _extract_symbols(path: Path) -> tuple[list[str], list[str]]:
    """Return (imports, symbol_signatures) for a source file."""
    try:
        txt = path.read_text(encoding="utf-8", errors="ignore")[:120_000]
    except Exception:
        return [], []
    ext = path.suffix.lower()
    imports, syms = [], []
    if ext == ".py":
        try:
            tree = ast.parse(txt)
            for node in tree.body:
                if isinstance(node, ast.Import):
                    for a in node.names:
                        imports.append(a.name.split(".")[0])
                elif isinstance(node, ast.ImportFrom) and node.module:
                    imports.append(node.module.split(".")[0])
                elif isinstance(node, ast.ClassDef):
                    meths = [m.name for m in node.body if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))][:8]
                    syms.append(f"class {node.name}({', '.join(meths)})" if meths else f"class {node.name}")
                elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    args = [a.arg for a in node.args.args][:5]
                    syms.append(f"def {node.name}({', '.join(args)})")
        except Exception:
            pass
    else:
        for m in re.finditer(r"(?:import\s+.*?from\s+['\"]([^'\"]+)['\"]|require\(['\"]([^'\"]+)['\"]\))", txt):
            mod = (m.group(1) or m.group(2) or "").split("/")[-1].split(".")[0]
            if mod:
                imports.append(mod)
        for m in re.finditer(r"(?m)^\s*(?:export\s+)?(?:async\s+)?(?:function|class|def|func|fn|struct|interface|type)\s+([A-Za-z_][A-Za-z0-9_]*)", txt):
            syms.append(m.group(0).strip()[:64])
    return imports, syms[:18]


def tool_repo_map(root_dir: str = ".", max_chars: int = 6000) -> dict:
    root = Path(root_dir).expanduser().resolve()
    if not root.exists():
        return {"ok": False, "error": f"Directory not found: {root}"}
    files: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in IGNORE_DIRS and not d.startswith(".")]
        for fn in filenames:
            fp = Path(dirpath) / fn
            if fp.suffix.lower() in CODE_EXTS and fp.stat().st_size < 500_000:
                files.append(fp)
            if len(files) >= 400:
                break
        if len(files) >= 400:
            break

    meta = {}
    inbound = {}
    for fp in files:
        rel = str(fp.relative_to(root)).replace("\\", "/")
        imps, syms = _extract_symbols(fp)
        meta[rel] = {"stem": fp.stem, "imports": imps, "syms": syms, "mtime": fp.stat().st_mtime}
        inbound[fp.stem] = inbound.get(fp.stem, 0)
    for info in meta.values():
        for imp in set(info["imports"]):
            if imp in inbound:
                inbound[imp] += 1

    ranked = sorted(
        meta.items(),
        key=lambda kv: (-inbound.get(kv[1]["stem"], 0), -len(kv[1]["syms"]), -kv[1]["mtime"]),
    )
    lines = [f"# Repo Map: {root.name} ({len(files)} code files indexed)"]
    total = len(lines[0])
    included = 0
    for rel, info in ranked:
        deg = inbound.get(info["stem"], 0)
        head = f"- {rel}" + (f" [refs={deg}]" if deg else "")
        body = "  " + "; ".join(info["syms"][:10]) if info["syms"] else ""
        block = head + ("\n" + body if body else "")
        if total + len(block) + 2 > max_chars:
            break
        lines.append(block)
        total += len(block) + 1
        included += 1
    return {"ok": True, "files_indexed": len(files), "files_shown": included, "map": "\n".join(lines)}


def tool_run_utf8_cmd(command: str, cwd: str = ".", shell: str = "auto", timeout_s: int = 60) -> dict:
    if DANGEROUS_CMD_RE.search(command or ""):
        return {"ok": False, "error": "Blocked by Super-Harness safety gate (destructive command pattern)."}
    work_dir = str(Path(cwd).expanduser().resolve())
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    use_ps = (shell == "powershell") or (shell == "auto" and IS_WINDOWS)
    t0 = time.monotonic()
    try:
        if use_ps:
            ps_body = (
                "[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)\n"
                "$OutputEncoding = [System.Text.UTF8Encoding]::new($false)\n"
                "$ErrorActionPreference = 'Continue'\n"
                + command
            )
            enc = base64.b64encode(ps_body.encode("utf-16-le")).decode("ascii")
            ps_bin = shutil.which("pwsh") or shutil.which("powershell") or "powershell"
            cmd_argv = [ps_bin, "-NoProfile", "-NonInteractive", "-EncodedCommand", enc]
        else:
            cmd_argv = ["bash", "-lc", command]
        p = subprocess.run(
            cmd_argv, cwd=work_dir, env=env,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            timeout=max(5, min(int(timeout_s), 300)),
            creationflags=CREATE_NO_WINDOW,
        )
        out = p.stdout.decode("utf-8", "replace")
        err = p.stderr.decode("utf-8", "replace")
        return {
            "ok": p.returncode == 0,
            "exit_code": p.returncode,
            "elapsed_s": round(time.monotonic() - t0, 2),
            "stdout": out[-8000:],
            "stderr": err[-4000:],
        }
    except subprocess.TimeoutExpired:
        return {"ok": False, "exit_code": -1, "error": f"Command timed out after {timeout_s}s"}
    except Exception as e:
        return {"ok": False, "exit_code": -1, "error": str(e)}


def tool_verify_gate(root_dir: str = ".", test_cmd: str = "") -> dict:
    root = Path(root_dir).expanduser().resolve()
    cmd = (test_cmd or "").strip()
    if not cmd:
        if (root / "pytest.ini").exists() or (root / "pyproject.toml").exists() or list(root.glob("test_*.py")) or (root / "tests").exists():
            if shutil.which("pytest"):
                cmd = "pytest -q"
            else:
                cmd = f'"{sys.executable}" -m unittest discover -v'
        elif (root / "package.json").exists():
            cmd = "npm test"
        elif (root / "Cargo.toml").exists():
            cmd = "cargo test"
        else:
            cmd = f'"{sys.executable}" -m compileall -q .'
    res = tool_run_utf8_cmd(cmd, cwd=str(root), timeout_s=120)
    res["status"] = "GREEN" if res.get("ok") else "RED"
    res["verify_cmd"] = cmd
    return res


def _load_gw_key() -> str:
    if os.environ.get("QWEN_API_KEY"):
        return os.environ["QWEN_API_KEY"].strip()
    p = Path.home() / ".config" / "qwen4-gateway" / "api_key"
    return p.read_text(encoding="utf-8").strip() if p.exists() else ""


def _extract_json_edit_list(txt: str) -> list[dict] | None:
    """Safely extract the first valid JSON array of edit dicts using JSONDecoder.raw_decode (immune to brackets in code/prose)."""
    if not txt:
        return None
    dec = json.JSONDecoder()
    start = 0
    while True:
        pos = txt.find("[", start)
        if pos < 0:
            return None
        try:
            obj, _ = dec.raw_decode(txt, pos)
            if isinstance(obj, list) and len(obj) > 0 and all(isinstance(x, dict) and isinstance(x.get("path"), str) for x in obj):
                return obj
        except Exception:
            pass
        start = pos + 1


def tool_worktree_best_of_n(root_dir: str, task_prompt: str, verify_cmd: str, n: int = 2, model: str = "deepseek-v4.1-flash-1214") -> dict:
    """Spawn up to N isolated git worktrees sequentially (KV-cache friendly for -np 1), early-exiting on first verified GREEN diff."""
    root = Path(root_dir).expanduser().resolve()
    if not (root / ".git").exists():
        return {"ok": False, "error": f"Not a git repository: {root}"}
    api_key = _load_gw_key()
    if not api_key:
        return {"ok": False, "error": "Missing QWEN_API_KEY (or ~/.config/qwen4-gateway/api_key)"}
    try:
        gw_url = gateway_base(os.environ.get("QWEN_GATEWAY_URL", ""))
    except ValueError as exc:
        return {"ok": False, "error": str(exc)}
    n = max(1, min(int(n), 3))
    rmap = tool_repo_map(str(root), max_chars=4500).get("map", "")
    temps = [0.25, 0.72, 0.95][:n]

    def run_candidate(idx: int, temp: float) -> dict:
        wt_dir = Path(tempfile.mkdtemp(prefix=f"qwen_wt_{idx}_"))
        try:
            subprocess.run(["git", "-C", str(root), "worktree", "add", "--detach", str(wt_dir), "HEAD"], check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=CREATE_NO_WINDOW)
            sys_msg = (
                "You are an autonomous coding worker inside an isolated git worktree. "
                "Return ONLY a JSON array of edits: [{\"path\": \"relative/path\", \"old_text\": \"...\", \"new_text\": \"...\"}]. "
                "Use empty old_text ONLY when creating a new file. No markdown prose outside JSON."
            )
            with open_gateway_request(
                gw_url, "/v1/chat/completions", api_key,
                data=json.dumps({
                    "model": model, "temperature": temp, "max_tokens": 4096,
                    "messages": [
                        {"role": "system", "content": sys_msg},
                        {"role": "user", "content": f"Repo map:\n{rmap}\n\nTask:\n{task_prompt}\nVerify command: {verify_cmd}"},
                    ],
                }).encode("utf-8"),
                timeout=240,
            ) as resp:
                txt = (json.loads(resp.read().decode("utf-8"))["choices"][0]["message"].get("content") or "").strip()
            edits = _extract_json_edit_list(txt)
            if not edits:
                return {"idx": idx, "ok": False, "error": "No valid JSON edit list returned"}
            wt_root = wt_dir.resolve()
            for ed in edits:
                rel_p = str(ed.get("path") or "").strip()
                if not rel_p or os.path.isabs(rel_p):
                    return {"idx": idx, "ok": False, "error": f"Unsafe edit path rejected: {rel_p!r}"}
                target_p = (wt_root / rel_p).resolve()
                if target_p == wt_root or not target_p.is_relative_to(wt_root):
                    return {"idx": idx, "ok": False, "error": f"Path traversal outside worktree rejected: {rel_p!r}"}
                er = tool_safe_edit_file(str(target_p), ed.get("old_text", ""), ed.get("new_text", ""))
                if not er.get("ok"):
                    return {"idx": idx, "ok": False, "error": f"Edit failed on {rel_p}: {er.get('error')}"}
            vg = tool_verify_gate(str(wt_dir), verify_cmd)
            diff_p = subprocess.run(["git", "-C", str(wt_dir), "diff"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=CREATE_NO_WINDOW)
            return {
                "idx": idx, "ok": bool(vg.get("ok")), "temp": temp,
                "verify": vg, "diff": diff_p.stdout.decode("utf-8", "replace")[:16000],
            }
        except Exception as e:
            return {"idx": idx, "ok": False, "error": str(e)}
        finally:
            subprocess.run(["git", "-C", str(root), "worktree", "remove", "--force", str(wt_dir)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=CREATE_NO_WINDOW)
            shutil.rmtree(wt_dir, ignore_errors=True)

    results = []
    for idx, temp in enumerate(temps):
        r = run_candidate(idx, temp)
        results.append(r)
        if r.get("ok") and r.get("diff"):
            return {"ok": True, "status": "GREEN", "winner_idx": idx, "diff": r["diff"], "candidates_tried": len(results)}
    return {"ok": False, "status": "RED", "candidates_tried": len(results), "errors": [r.get("error") or r.get("verify", {}).get("stderr", "")[:200] for r in results]}


TOOLS = [
    {
        "name": "repo_map",
        "annotations": {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False},
        "description": "Fast PageRank-ranked AST/symbol architecture map of a local repository (~1.5K tokens). Call ONCE at Turn 1 to understand the whole project immediately.",
        "inputSchema": {"type": "object", "properties": {"root_dir": {"type": "string", "default": "."}, "max_chars": {"type": "integer", "default": 6000}}},
    },
    {
        "name": "safe_edit_file",
        "annotations": {"readOnlyHint": False, "destructiveHint": True, "idempotentHint": False, "openWorldHint": False},
        "description": "Atomic exact/fuzzy file patcher with anti-lazy-stub guard, instant AST/ruff/JSON/TOML/YAML verification, and automatic rollback on syntax error (eliminates PowerShell quoting issues).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string"}, "old_text": {"type": "string"}, "new_text": {"type": "string"},
                "fuzzy": {"type": "boolean", "default": True}, "dry_run": {"type": "boolean", "default": False},
            },
            "required": ["path", "old_text", "new_text"],
        },
    },
    {
        "name": "run_utf8_cmd",
        "annotations": {"readOnlyHint": False, "destructiveHint": True, "idempotentHint": False, "openWorldHint": True},
        "description": "Run a shell command with forced UTF-8 encoding and PowerShell -EncodedCommand (zero CP1251 mojibake and zero quote-escaping bugs!).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "command": {"type": "string"}, "cwd": {"type": "string", "default": "."},
                "shell": {"type": "string", "enum": ["auto", "powershell", "bash"], "default": "auto"},
                "timeout_s": {"type": "integer", "default": 60},
            },
            "required": ["command"],
        },
    },
    {
        "name": "verify_gate",
        "annotations": {"readOnlyHint": False, "destructiveHint": True, "idempotentHint": False, "openWorldHint": True},
        "description": "Run project verification gate (auto-detects pytest/unittest/npm/cargo or runs custom test_cmd) and return structured GREEN/RED result.",
        "inputSchema": {"type": "object", "properties": {"root_dir": {"type": "string", "default": "."}, "test_cmd": {"type": "string", "default": ""}}},
    },
    {
        "name": "worktree_best_of_n",
        "annotations": {"readOnlyHint": False, "destructiveHint": True, "idempotentHint": False, "openWorldHint": True},
        "description": "Run up to N isolated git-worktree coding candidates sequentially (KV-cache friendly, early-exit on first GREEN), verify each, and return ONLY a verified GREEN git diff.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "root_dir": {"type": "string"}, "task_prompt": {"type": "string"}, "verify_cmd": {"type": "string"},
                "n": {"type": "integer", "default": 2}, "model": {"type": "string", "default": "deepseek-v4.1-flash-1214"},
            },
            "required": ["root_dir", "task_prompt", "verify_cmd"],
        },
    },
]


def send(obj: dict) -> None:
    sys.stdout.write(json.dumps(obj, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def handle_tool(name: str, args: dict) -> tuple[list[dict], bool]:
    if name == "repo_map":
        res = tool_repo_map(str(args.get("root_dir", ".")), int(args.get("max_chars", 6000)))
    elif name == "safe_edit_file":
        res = tool_safe_edit_file(
            str(args.get("path", "")), str(args.get("old_text", "")), str(args.get("new_text", "")),
            bool(args.get("fuzzy", True)), bool(args.get("dry_run", False)),
        )
    elif name == "run_utf8_cmd":
        res = tool_run_utf8_cmd(
            str(args.get("command", "")), str(args.get("cwd", ".")),
            str(args.get("shell", "auto")), int(args.get("timeout_s", 60)),
        )
    elif name == "verify_gate":
        res = tool_verify_gate(str(args.get("root_dir", ".")), str(args.get("test_cmd", "")))
    elif name == "worktree_best_of_n":
        res = tool_worktree_best_of_n(
            str(args.get("root_dir", ".")), str(args.get("task_prompt", "")),
            str(args.get("verify_cmd", "")), int(args.get("n", 2)), str(args.get("model", "deepseek-v4.1-flash-1214")),
        )
    else:
        return [{"type": "text", "text": f"Unknown tool: {name}"}], True
    return [{"type": "text", "text": json.dumps(res, ensure_ascii=False, indent=2)}], not bool(res.get("ok"))


def main() -> None:
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except Exception:
            continue
        method, rid, params = req.get("method", ""), req.get("id"), req.get("params") or {}
        if method.startswith("notifications/"):
            continue
        if method == "initialize":
            send({
                "jsonrpc": "2.0", "id": rid,
                "result": {
                    "protocolVersion": params.get("protocolVersion") or "2025-03-26",
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": {"name": "qwen-super-harness", "version": "1.2.0"},
                },
            })
        elif method == "ping":
            send({"jsonrpc": "2.0", "id": rid, "result": {}})
        elif method == "tools/list":
            send({"jsonrpc": "2.0", "id": rid, "result": {"tools": TOOLS}})
        elif method == "tools/call":
            try:
                content, is_err = handle_tool(params.get("name", ""), params.get("arguments") or {})
                send({"jsonrpc": "2.0", "id": rid, "result": {"content": content, "isError": is_err}})
            except Exception as e:
                send({"jsonrpc": "2.0", "id": rid, "result": {"content": [{"type": "text", "text": f"Error: {e}"}], "isError": True}})
        else:
            send({"jsonrpc": "2.0", "id": rid, "error": {"code": -32601, "message": f"Method not found: {method}"}})


if __name__ == "__main__":
    main()
