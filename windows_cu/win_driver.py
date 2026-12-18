#!/usr/bin/env python3
"""
Windows 10/11 Native UI Automation + DPI-Aware Win32 Input Driver for Qwen4 Computer Use.
- Zero admin rights required; works on corporate Windows laptops!
- Per-Monitor DPI Awareness v2 (exact pixel mapping on 125% / 150% / 200% laptop screens!).
- UI Automation element tree: uses `uiautomation` if installed (<40ms), else built-in PowerShell
  UIAutomationClient fallback (0 extra pip packages needed beyond Pillow!).
- Unicode-safe typing via Win32 SendInput KEYEVENTF_UNICODE (works with Russian Cyrillic + English
  regardless of active keyboard layout!).
"""
import ctypes
import json
import os
import subprocess
import sys
import time
from PIL import Image, ImageGrab

IS_WINDOWS = (sys.platform == "win32")

# Pure-.NET PowerShell UI Automation dumper: ZERO C# Add-Type / ZERO csc.exe (safe under Kaspersky KES!), UTF-8 output!
PS_UIA_SCRIPT = r"""
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
$OutputEncoding = [System.Text.UTF8Encoding]::new($false)
Add-Type -AssemblyName UIAutomationClient
Add-Type -AssemblyName UIAutomationTypes
$vx = [int]$env:QWEN_VX; $vy = [int]$env:QWEN_VY
$sw = [int]$env:QWEN_SW; $sh = [int]$env:QWEN_SH
$hwndVal = [Int64]$env:QWEN_HWND
$root = $null
if ($hwndVal -ne 0) {
    try { $root = [System.Windows.Automation.AutomationElement]::FromHandle([IntPtr]$hwndVal) } catch {}
}
if (-not $root) { $root = [System.Windows.Automation.AutomationElement]::FocusedElement }
$winTitle = if ($root) { $root.Current.Name } else { "Desktop" }

$wanted = @("Button","Edit","ComboBox","CheckBox","RadioButton","TabItem","MenuItem","Hyperlink","ListItem","DataItem","TreeItem","Slider","SplitButton","Document")
$q = New-Object System.Collections.Queue
if ($root) { $q.Enqueue(@($root, 0)) }
$walker = [System.Windows.Automation.TreeWalker]::ControlViewWalker
$items = New-Object System.Collections.ArrayList
$visited = 0
while ($q.Count -gt 0 -and $visited -lt 900 -and $items.Count -lt 120) {
    $pair = $q.Dequeue()
    $el = $pair[0]; $depth = $pair[1]; $visited++
    try {
        $ct = $el.Current.ControlType.ProgrammaticName -replace '^ControlType\.',''
        $rect = $el.Current.BoundingRectangle
        $off = $el.Current.IsOffscreen
        if ($depth -gt 0 -and -not $off -and ($wanted -contains $ct) -and $rect.Width -ge 6 -and $rect.Height -ge 6 -and $rect.Left -ge ($vx - 10) -and $rect.Top -ge ($vy - 10) -and $rect.Left -lt ($vx + $sw) -and $rect.Top -lt ($vy + $sh)) {
            $name = ($el.Current.Name + "").Trim()
            if ($name.Length -gt 64) { $name = $name.Substring(0, 64) }
            $obj = [PSCustomObject]@{
                role = $ct; title = $name;
                x = [int]$rect.Left; y = [int]$rect.Top;
                w = [int]$rect.Width; h = [int]$rect.Height;
                cx = [int]($rect.Left + $rect.Width / 2);
                cy = [int]($rect.Top + $rect.Height / 2)
            }
            [void]$items.Add($obj)
        }
        if ($depth -lt 10) {
            $ch = $walker.GetFirstChild($el)
            $cnt = 0
            while ($ch -ne $null -and $cnt -lt 60) {
                $q.Enqueue(@($ch, $depth + 1))
                $ch = $walker.GetNextSibling($ch)
                $cnt++
            }
        }
    } catch {}
}
$payload = [PSCustomObject]@{
    front_app = $winTitle; screen_w = $sw; screen_h = $sh; elements = $items
} | ConvertTo-Json -Depth 4 -Compress
Write-Output ("QWEN_UIA_JSON:" + $payload)
"""

# Win32 SendInput structs & full VK map (active on Windows)
VK_MAP = {
    "backspace": 0x08, "tab": 0x09, "enter": 0x0D, "return": 0x0D,
    "shift": 0x10, "ctrl": 0x11, "control": 0x11, "alt": 0x12, "esc": 0x1B, "escape": 0x1B,
    "space": 0x20, "pageup": 0x21, "pagedown": 0x22, "end": 0x23, "home": 0x24,
    "left": 0x25, "up": 0x26, "right": 0x27, "down": 0x28,
    "printscreen": 0x2C, "prtsc": 0x2C, "insert": 0x2D, "ins": 0x2D, "delete": 0x2E, "del": 0x2E,
    "win": 0x5B, "meta": 0x5B, "cmd": 0x11,  # Map cmd -> ctrl cleanly for cross-platform prompts!
    ";": 0xBA, "semicolon": 0xBA, "=": 0xBB, "equal": 0xBB, "plus": 0xBB,
    ",": 0xBC, "comma": 0xBC, "-": 0xBD, "minus": 0xBD, ".": 0xBE, "period": 0xBE,
    "/": 0xBF, "slash": 0xBF, "`": 0xC0, "grave": 0xC0,
    "[": 0xDB, "lbracket": 0xDB, "\\": 0xDC, "backslash": 0xDC, "]": 0xDD, "rbracket": 0xDD, "'": 0xDE, "quote": 0xDE,
    **{f"f{i}": 0x6F + i for i in range(1, 13)},
    **{str(i): 0x30 + i for i in range(10)},
    **{chr(c): c - 32 for c in range(ord("a"), ord("z") + 1)},
}


if IS_WINDOWS:
    PUL = ctypes.POINTER(ctypes.c_ulong)

    class MOUSEINPUT(ctypes.Structure):
        _fields_ = [("dx", ctypes.c_long), ("dy", ctypes.c_long), ("mouseData", ctypes.c_ulong),
                    ("dwFlags", ctypes.c_ulong), ("time", ctypes.c_ulong), ("dwExtraInfo", PUL)]

    class KEYBDINPUT(ctypes.Structure):
        _fields_ = [("wVk", ctypes.c_ushort), ("wScan", ctypes.c_ushort), ("dwFlags", ctypes.c_ulong),
                    ("time", ctypes.c_ulong), ("dwExtraInfo", PUL)]

    class HARDWAREINPUT(ctypes.Structure):
        _fields_ = [("uMsg", ctypes.c_ulong), ("wParamL", ctypes.c_short), ("wParamH", ctypes.c_ushort)]

    class _INPUTunion(ctypes.Union):
        _fields_ = [("mi", MOUSEINPUT), ("ki", KEYBDINPUT), ("hi", HARDWAREINPUT)]

    class INPUT(ctypes.Structure):
        _fields_ = [("type", ctypes.c_ulong), ("union", _INPUTunion)]


class WindowsDesktopDriver:
    def __init__(self):
        self.screen_x = 0
        self.screen_y = 0
        self.screen_w = 1920
        self.screen_h = 1080
        self._has_uia = False
        self._has_mss = False
        self.last_uipi_warning = ""
        if IS_WINDOWS:
            try:
                # Per-Monitor DPI Awareness v2 (-4)
                ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
            except Exception:
                try:
                    ctypes.windll.user32.SetProcessDPIAware()
                except Exception:
                    pass
            self._refresh_screen_bounds()
            try:
                import uiautomation  # noqa: F401
                self._has_uia = True
            except Exception:
                pass
            try:
                import mss  # noqa: F401
                self._has_mss = True
            except Exception:
                pass

    def _refresh_screen_bounds(self):
        if not IS_WINDOWS:
            return
        u32 = ctypes.windll.user32
        # Virtual desktop bounds (SM_XVIRTUALSCREEN=76, SM_YVIRTUALSCREEN=77, SM_CXVIRTUALSCREEN=78, SM_CYVIRTUALSCREEN=79)
        vx = u32.GetSystemMetrics(76)
        vy = u32.GetSystemMetrics(77)
        vw = u32.GetSystemMetrics(78) or u32.GetSystemMetrics(0)
        vh = u32.GetSystemMetrics(79) or u32.GetSystemMetrics(1)
        self.screen_x = int(vx)
        self.screen_y = int(vy)
        self.screen_w = max(1, int(vw or 1920))
        self.screen_h = max(1, int(vh or 1080))

    def _capture_screen(self) -> Image.Image:
        if self._has_mss:
            import mss
            with mss.mss() as sct:
                # sct.monitors[0] is the full virtual multi-monitor bounding box!
                mon = sct.monitors[0] if len(sct.monitors) > 0 else sct.monitors[1]
                self.screen_x = int(mon.get("left", 0))
                self.screen_y = int(mon.get("top", 0))
                self.screen_w = max(1, int(mon.get("width", self.screen_w)))
                self.screen_h = max(1, int(mon.get("height", self.screen_h)))
                raw = sct.grab(mon)
                return Image.frombytes("RGB", raw.size, raw.bgra, "raw", "BGRX")
        return ImageGrab.grab(all_screens=True).convert("RGB")

    def screenshot(self) -> Image.Image:
        if not IS_WINDOWS:
            raise RuntimeError("WindowsDesktopDriver requires Windows 10/11")
        self._refresh_screen_bounds()
        return self._capture_screen()

    def _dump_uia_python(self) -> tuple[str, list[dict]]:
        import uiautomation as auto
        win = auto.GetForegroundControl()
        title = (win.Name or "Desktop") if win else "Desktop"
        wanted = {"ButtonControl", "EditControl", "ComboBoxControl", "CheckBoxControl",
                  "RadioButtonControl", "TabItemControl", "MenuItemControl", "HyperlinkControl",
                  "ListItemControl", "DataItemControl", "TreeItemControl", "SliderControl", "DocumentControl"}
        raw = []
        queue = [(win, 0)] if win else []
        visited = 0
        min_x, min_y = self.screen_x - 10, self.screen_y - 10
        max_x, max_y = self.screen_x + self.screen_w, self.screen_y + self.screen_h
        while queue and visited < 900 and len(raw) < 120:
            el, depth = queue.pop(0)
            visited += 1
            try:
                ct = el.ControlTypeName
                rect = el.BoundingRectangle
                if depth > 0 and not el.IsOffscreen and ct in wanted and rect:
                    w = rect.right - rect.left
                    h = rect.bottom - rect.top
                    if w >= 6 and h >= 6 and min_x <= rect.left < max_x and min_y <= rect.top < max_y:
                        raw.append({
                            "role": ct.replace("Control", ""),
                            "title": (el.Name or "").strip()[:64],
                            "x": int(rect.left - self.screen_x), "y": int(rect.top - self.screen_y),
                            "w": int(w), "h": int(h),
                            "cx": int(rect.left + w // 2), "cy": int(rect.top + h // 2),
                        })
                if depth < 10:
                    for ch in el.GetChildren()[:60]:
                        queue.append((ch, depth + 1))
            except Exception:
                pass
        return title, raw

    def _dump_uia_powershell(self) -> tuple[str, list[dict]]:
        hwnd = int(ctypes.windll.user32.GetForegroundWindow()) if IS_WINDOWS else 0
        env = dict(os.environ)
        env.update({
            "QWEN_VX": str(self.screen_x), "QWEN_VY": str(self.screen_y),
            "QWEN_SW": str(self.screen_w), "QWEN_SH": str(self.screen_h),
            "QWEN_HWND": str(hwnd),
        })
        p = subprocess.run(
            ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", PS_UIA_SCRIPT],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=8, env=env,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if p.returncode != 0 or not p.stdout:
            return f"UIA-err(rc={p.returncode})", []
        marker = "QWEN_UIA_JSON:"
        json_line = ""
        for ln in reversed(p.stdout.splitlines()):
            if marker in ln:
                json_line = ln.split(marker, 1)[1].strip()
                break
        if not json_line:
            return "UIA-parse-err", []
        data = json.loads(json_line)
        elems = data.get("elements") or []
        if isinstance(elems, dict):
            elems = [elems]
        for el in elems:
            el["x"] = int(el.get("x", 0)) - self.screen_x
            el["y"] = int(el.get("y", 0)) - self.screen_y
        return str(data.get("front_app") or "Desktop"), elems

    def observe(self) -> tuple[Image.Image, list[dict], str]:
        if not IS_WINDOWS:
            raise RuntimeError("WindowsDesktopDriver requires Windows 10/11")
        self._refresh_screen_bounds()
        img = self._capture_screen()
        uia_err = ""
        try:
            title, raw = self._dump_uia_python() if self._has_uia else self._dump_uia_powershell()
        except Exception as e:
            title, raw, uia_err = "Desktop", [], f" | uia_err={e}"

        # Reading-order sort & dedupe overlapping centers
        raw.sort(key=lambda e: (e["y"] // 24, e["x"]))
        out, seen = [], set()
        for e in raw:
            key = (e["cx"] // 10, e["cy"] // 10, e["role"])
            if key in seen:
                continue
            seen.add(key)
            e2 = dict(e, id=len(out) + 1)
            out.append(e2)
            if len(out) >= 95:
                break
        meta = (
            f"Windows Active Window: {title} | VirtualScreen: {self.screen_w}x{self.screen_h}"
            f"@({self.screen_x},{self.screen_y}) | UIA={'fast-py' if self._has_uia else 'ps-dotnet'}{uia_err}"
        )
        return img, out, meta

    def _send_inputs(self, arr) -> int:
        n = len(arr)
        inp_arr = (INPUT * n)(*arr)
        sent = int(ctypes.windll.user32.SendInput(n, ctypes.byref(inp_arr), ctypes.sizeof(INPUT)))
        if sent != n:
            self.last_uipi_warning = f"SendInput sent {sent}/{n} (target window may be elevated / UIPI blocked)"
        else:
            self.last_uipi_warning = ""
        return sent

    def click_abs(self, x: float, y: float, button: str = "single"):
        self._refresh_screen_bounds()
        sw = max(1, self.screen_w - 1)
        sh = max(1, self.screen_h - 1)
        ax = int(max(0, min(sw, x - self.screen_x)) * 65535 / sw)
        ay = int(max(0, min(sh, y - self.screen_y)) * 65535 / sh)
        # Move cursor using MOUSEEVENTF_MOVE (0x0001) | MOUSEEVENTF_VIRTUALDESK (0x4000) | MOUSEEVENTF_ABSOLUTE (0x8000)
        mv = INPUT(type=0)
        mv.union.mi = MOUSEINPUT(dx=ax, dy=ay, mouseData=0, dwFlags=0xC001, time=0, dwExtraInfo=None)
        self._send_inputs([mv])
        time.sleep(0.03)

        if button == "right":
            d_flag, u_flag, clicks = 0x0008, 0x0010, 1
        else:
            d_flag, u_flag, clicks = 0x0002, 0x0004, (2 if button == "double" else 1)

        for _ in range(clicks):
            dn = INPUT(type=0); dn.union.mi = MOUSEINPUT(dx=0, dy=0, mouseData=0, dwFlags=d_flag, time=0, dwExtraInfo=None)
            up = INPUT(type=0); up.union.mi = MOUSEINPUT(dx=0, dy=0, mouseData=0, dwFlags=u_flag, time=0, dwExtraInfo=None)
            self._send_inputs([dn])
            time.sleep(0.025)
            self._send_inputs([up])
            time.sleep(0.04)

    def type_text(self, text: str, press_enter: bool = False):
        # KEYEVENTF_UNICODE (0x0004) + UTF-16 surrogate pairs: 100% layout-independent Russian + English + emoji!
        for ch in text:
            if ch == "\r":
                continue
            if ch == "\n":
                self.hotkey("enter")
                continue
            if ch == "\t":
                self.hotkey("tab")
                continue
            utf16 = ch.encode("utf-16-le")
            units = [int.from_bytes(utf16[i : i + 2], "little") for i in range(0, len(utf16), 2)]
            events = []
            for code in units:
                dn = INPUT(type=1); dn.union.ki = KEYBDINPUT(wVk=0, wScan=code, dwFlags=0x0004, time=0, dwExtraInfo=None)
                events.append(dn)
            for code in units:
                up = INPUT(type=1); up.union.ki = KEYBDINPUT(wVk=0, wScan=code, dwFlags=0x0006, time=0, dwExtraInfo=None)
                events.append(up)
            self._send_inputs(events)
            time.sleep(0.01)
        if press_enter:
            self.hotkey("enter")

    def hotkey(self, combo: str):
        parts = [p.strip().lower() for p in combo.split("+") if p.strip()]
        vks = [VK_MAP[p] for p in parts if p in VK_MAP]
        if not vks:
            return
        downs = []
        for vk in vks:
            ev = INPUT(type=1); ev.union.ki = KEYBDINPUT(wVk=vk, wScan=0, dwFlags=0, time=0, dwExtraInfo=None)
            downs.append(ev)
        ups = []
        for vk in reversed(vks):
            ev = INPUT(type=1); ev.union.ki = KEYBDINPUT(wVk=vk, wScan=0, dwFlags=0x0002, time=0, dwExtraInfo=None)
            ups.append(ev)
        self._send_inputs(downs)
        time.sleep(0.03)
        self._send_inputs(ups)

    def scroll(self, dy: int):
        # 120 units per wheel notch in Win32
        delta = int(dy) * 120
        ev = INPUT(type=0)
        ev.union.mi = MOUSEINPUT(dx=0, dy=0, mouseData=ctypes.c_ulong(delta & 0xFFFFFFFF).value, dwFlags=0x0800, time=0, dwExtraInfo=None)
        self._send_inputs([ev])

    def navigate(self, url_or_app: str):
        os.startfile(url_or_app)

    def list_windows(self) -> list[str]:
        ps = (
            "[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false); "
            "Get-Process | Where-Object {$_.MainWindowTitle -ne ''} | Select-Object -ExpandProperty MainWindowTitle"
        )
        p = subprocess.run(
            ["powershell", "-NoProfile", "-Command", ps],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=5,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        return [l.strip() for l in p.stdout.splitlines() if l.strip()][:40]
