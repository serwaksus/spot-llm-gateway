#!/usr/bin/env python3
"""
Local stdio MCP Server for `zcode` on Windows (`win_cu_mcp.py`)!
Plugs directly into zcode's mcpServers config on your Windows work laptop:
  "win-computer-use": { "command": "python", "args": ["C:\\qwen-cu\\win_cu_mcp.py"] }

Gives Qwen4 inside zcode direct native Windows Desktop Vision + Set-of-Mark UI Automation:
  - win_observe(zoom_cell?)     : Annotated Set-of-Mark screenshot (base64 JPEG image) + numbered UIA element list + screen diff!
  - win_click_element(id, btn)  : Pixel-exact UIA badge click
  - win_click_point(x, y, btn)  : Normalized coordinate click (supports active zoom crop!)
  - win_type_text(text, id, enter) : Russian & English Unicode typing
  - win_hotkey(combo)           : ctrl+s, ctrl+l, alt+tab, win+r, enter...
  - win_scroll(dy)              : Scroll active window
  - win_launch(target)          : Open app or URL
  - win_list_windows()          : List open Windows windows
"""
import json, re, sys, time
from qwen_win_cu import DESTRUCTIVE_RE, draw_som_and_grid, img_to_jpeg_b64, parse_zoom_box, screen_rms_diff_pct
from win_driver import WindowsDesktopDriver

# CRITICAL on Russian Windows: force UTF-8 stdio so zcode (Node.js UTF-8) never hits CP1251 UnicodeEncodeError or mojibake!
for _stream in (sys.stdin, sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

BLOCKED_LAUNCH_RE = re.compile(r"(?:^|[\\/])(?:cmd|powershell|pwsh|wscript|cscript|mshta|regedit|reg|format|diskpart)(?:\.exe)?\b", re.I)

TOOLS = [
    {"name": "win_observe", "annotations": {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": True}, "description": "Capture current Windows screen with Set-of-Mark [1]..[N] UI Automation badges, interactive elements list, and before/after screen diff. Pass zoom_cell='A1'..'D4' for high-res zoom crop or 'reset'.", "inputSchema": {"type": "object", "properties": {"zoom_cell": {"type": "string"}}}},
    {"name": "win_click_element", "annotations": {"readOnlyHint": False, "destructiveHint": True, "idempotentHint": False, "openWorldHint": True}, "description": "Click Windows UI element by Set-of-Mark badge ID from last win_observe.", "inputSchema": {"type": "object", "properties": {"id": {"type": "integer"}, "button": {"type": "string", "enum": ["single", "double", "right"]}}, "required": ["id"]}},
    {"name": "win_click_point", "annotations": {"readOnlyHint": False, "destructiveHint": True, "idempotentHint": False, "openWorldHint": True}, "description": "Click normalized (x_norm, y_norm in 0..1) on current screen or active zoom crop.", "inputSchema": {"type": "object", "properties": {"x_norm": {"type": "number"}, "y_norm": {"type": "number"}, "button": {"type": "string", "enum": ["single", "double", "right"]}}, "required": ["x_norm", "y_norm"]}},
    {"name": "win_type_text", "annotations": {"readOnlyHint": False, "destructiveHint": True, "idempotentHint": False, "openWorldHint": True}, "description": "Type Unicode text (Russian or English). Optional badge id to click first, optional press_enter.", "inputSchema": {"type": "object", "properties": {"text": {"type": "string"}, "id": {"type": "integer"}, "press_enter": {"type": "boolean"}}, "required": ["text"]}},
    {"name": "win_hotkey", "annotations": {"readOnlyHint": False, "destructiveHint": True, "idempotentHint": False, "openWorldHint": True}, "description": "Send Windows shortcut (ctrl+c, ctrl+v, ctrl+l, alt+tab, win+r, enter, esc).", "inputSchema": {"type": "object", "properties": {"combo": {"type": "string"}}, "required": ["combo"]}},
    {"name": "win_scroll", "annotations": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": False, "openWorldHint": True}, "description": "Scroll wheel (negative = down, positive = up).", "inputSchema": {"type": "object", "properties": {"dy": {"type": "integer"}}, "required": ["dy"]}},
    {"name": "win_launch", "annotations": {"readOnlyHint": False, "destructiveHint": True, "idempotentHint": False, "openWorldHint": True}, "description": "Open a Windows application or URL (e.g. 'notepad', 'excel', 'https://...').", "inputSchema": {"type": "object", "properties": {"target": {"type": "string"}}, "required": ["target"]}},
    {"name": "win_list_windows", "annotations": {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": True}, "description": "List titles of open Windows desktop windows.", "inputSchema": {"type": "object", "properties": {}}},
]

driver = WindowsDesktopDriver()
state = {"elements": {}, "prev_img": None, "zoom_crop": None, "sx": 1.0, "sy": 1.0}


def send(obj):
    sys.stdout.write(json.dumps(obj, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def handle_tool(name: str, args: dict):
    if name == "win_observe":
        raw_img, elems, meta = driver.observe()
        diff_pct = screen_rms_diff_pct(state["prev_img"], raw_img)
        state["prev_img"] = raw_img
        state["elements"] = {e["id"]: e for e in elems}
        state["sx"] = raw_img.width / float(max(1, driver.screen_w))
        state["sy"] = raw_img.height / float(max(1, driver.screen_h))
        zc = (args.get("zoom_cell") or "").strip()
        if zc.lower() == "reset":
            state["zoom_crop"] = None
        elif zc:
            state["zoom_crop"] = parse_zoom_box(zc, raw_img.width, raw_img.height)
        if state["zoom_crop"]:
            zx0, zy0, zx1, zy1 = state["zoom_crop"]
            ann = draw_som_and_grid(raw_img.crop((zx0, zy0, zx1, zy1)), [], show_grid=True)
            txt = f"ZOOM CROP ({zx0},{zy0})..({zx1},{zy1}) | diff={diff_pct}% | Use win_click_point(x_norm, y_norm)"
        else:
            ann = draw_som_and_grid(raw_img, elems, state["sx"], state["sy"], show_grid=(len(elems) < 4))
            lines = "\n".join(f"[{e['id']}] {e['role']} \"{e['title']}\" @({e['cx']},{e['cy']})" for e in elems[:80])
            txt = f"{meta} | screen_diff={diff_pct}%\nElements:\n{lines}"
        b64 = img_to_jpeg_b64(ann, max_w=1280, quality=82)
        return [
            {"type": "image", "data": b64, "mimeType": "image/jpeg"},
            {"type": "text", "text": txt},
        ], False

    if name == "win_click_element":
        el = state["elements"].get(int(args["id"]))
        if not el:
            return [{"type": "text", "text": f"Error: element id {args['id']} not found. Call win_observe first."}], True
        before_img = state.get("prev_img")
        driver.click_abs(el["cx"], el["cy"], args.get("button", "single"))
        state["zoom_crop"] = None
        # Post-click Action Verification (250ms visual RMS diff so agent knows immediately if click took effect!)
        time.sleep(0.25)
        try:
            after_img = driver.screenshot()
            vdiff = screen_rms_diff_pct(before_img, after_img) if before_img is not None else -1.0
            state["prev_img"] = after_img
            vnote = f" | visual_diff={vdiff}%" + (" [NO_VISUAL_CHANGE - verify focus/target!]" if 0.0 <= vdiff < 0.15 else " [VERIFIED_CHANGE]")
        except Exception:
            vnote = ""
        return [{"type": "text", "text": f"Clicked [{el['id']}] {el['role']} \"{el['title']}\" @({el['cx']},{el['cy']}){vnote}"}], False

    if name == "win_click_point":
        xn, yn = min(1.0, max(0.0, float(args["x_norm"]))), min(1.0, max(0.0, float(args["y_norm"])))
        if state["zoom_crop"]:
            zx0, zy0, zx1, zy1 = state["zoom_crop"]
            lx = driver.screen_x + (zx0 + xn * (zx1 - zx0)) / max(1e-6, state["sx"])
            ly = driver.screen_y + (zy0 + yn * (zy1 - zy0)) / max(1e-6, state["sy"])
            state["zoom_crop"] = None
        else:
            lx = driver.screen_x + xn * max(1, driver.screen_w)
            ly = driver.screen_y + yn * max(1, driver.screen_h)
        before_img = state.get("prev_img")
        driver.click_abs(lx, ly, args.get("button", "single"))
        time.sleep(0.25)
        try:
            after_img = driver.screenshot()
            vdiff = screen_rms_diff_pct(before_img, after_img) if before_img is not None else -1.0
            state["prev_img"] = after_img
            vnote = f" | visual_diff={vdiff}%" + (" [NO_VISUAL_CHANGE - verify focus/target!]" if 0.0 <= vdiff < 0.15 else " [VERIFIED_CHANGE]")
        except Exception:
            vnote = ""
        return [{"type": "text", "text": f"Clicked point ({int(lx)}, {int(ly)}){vnote}"}], False

    if name == "win_type_text":
        if args.get("id") is not None:
            el = state["elements"].get(int(args["id"]))
            if el:
                driver.click_abs(el["cx"], el["cy"], "single")
                time.sleep(0.15)
        driver.type_text(str(args["text"]), bool(args.get("press_enter", False)))
        state["zoom_crop"] = None
        return [{"type": "text", "text": f"Typed {args['text']!r}"}], False

    if name == "win_hotkey":
        driver.hotkey(str(args["combo"]))
        return [{"type": "text", "text": f"Sent hotkey {args['combo']}"}], False

    if name == "win_scroll":
        driver.scroll(int(args["dy"]))
        return [{"type": "text", "text": f"Scrolled dy={args['dy']}"}], False

    if name == "win_launch":
        target = str(args["target"]).strip()
        if BLOCKED_LAUNCH_RE.search(target) or DESTRUCTIVE_RE.search(target):
            return [{"type": "text", "text": f"Blocked by MCP Safety Gate: refusing to launch `{target}` without explicit user action."}], True
        driver.navigate(target)
        return [{"type": "text", "text": f"Launched {target}"}], False

    if name == "win_list_windows":
        return [{"type": "text", "text": json.dumps(driver.list_windows(), ensure_ascii=False)}], False

    return [{"type": "text", "text": f"Unknown tool: {name}"}], True


def main():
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
            send({"jsonrpc": "2.0", "id": rid, "result": {"protocolVersion": params.get("protocolVersion") or "2024-11-05", "capabilities": {"tools": {}}, "serverInfo": {"name": "qwen-win-computer-use", "version": "1.0.0"}}})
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
