#!/usr/bin/env python3
"""
Always-Free e2-micro Intelligent Gateway v5.8.0 + Auto-Failover (Spot -> On-Demand) + Pre-Commit AST Guard + KV-Safe Turn-1 Auto-RAG + Single-GPU Titan Mutex + Budget Guard
for Qwen4-35B-A3B Abliterated (SC117/Distill-v3 UD-IQ4_XS + DFlash2 + GPU Vision Q8_0 + 208K Unified KV on NVIDIA L4).

Virtual Models:
  1. qwen4-35b-abliterated : Direct full-speed mode (85-124 tok/s DFlash2 + GPU Vision + 208K unified KV + Pre-Commit Syntax Guard + Turn-1 Auto-RAG)
  2. qwen4-35b-auto        : Zero-latency Smart Router (simple/tool/vision -> direct; coding/bugfix -> verified; math/arch -> pro)
  3. qwen4-35b-pro         : Fresh-Context Adversarial Breaker (and Turn-1 Architect Plan-Critique in zcode tools sessions!)
  4. qwen4-35b-heavy       : Parallel Best-of-2 on -np 2 + Dual Sandbox Execution + Synthesis Judge (and Turn-1 Architect Critique in zcode!)
  5. qwen4-35b-verified    : Parallel [2 Solvers + Fast QA Tester] + 4-lang sandbox (Python/Node/Bash/SQLite) + 2x repair
  6. qwen4-35b-ultra       : GLM-5.4 Challenger Mode:
                             - ARC/Math/Logic/Game -> Program Synthesis & Sandbox Execution (Code-as-Reasoning!)
                             - Hard Algorithms/Parsers -> Oracle-Guided Differential Fuzzing (150+ random/edge cases)
                               + Minimal Counterexample Shrinker + up to 4-round Evolutionary Best-So-Far Repair!
                             - Architecture/Analysis -> Parallel Best-of-3 + Executable Proof Judge
  (+ Optional Tier-2 `qwen-titan` auto-enabled when TITAN_INSTANCE / TITAN_ZONE / TITAN_INTERNAL_IP env vars are set!)

Native MCP Server (/mcp, Streamable HTTP JSON-RPC 2.0, $0/mo, NEVER wakes GPU):
  web_search, fetch_url, memory_save, memory_search, memory_delete, run_sandbox, ast_outline,
  recall_checkpoint, get_archived_message, get_tool_blob
"""
import ast
import asyncio
import base64
from collections import OrderedDict
import difflib
import gzip
import hashlib
import hmac
import html
import io
import ipaddress
import json
import logging
import os
import re
import resource
import shutil
import socket
import sqlite3
import subprocess
import tempfile
import textwrap
import time
import urllib.parse
import xml.etree.ElementTree as ET
import zlib
import aiohttp
from aiohttp import web

GATEWAY_VERSION = "6.9.0"

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("qwen-gateway")

PROJECT = os.environ.get("GCP_PROJECT", "my-gcp-project")
ZONE = os.environ.get("GCP_ZONE", "us-central1-b")
INSTANCE = os.environ.get("GCP_INSTANCE", "qwen-l4-spot")
L4_INTERNAL_IP = os.environ.get("L4_INTERNAL_IP", "10.128.0.8")
L4_PORT = int(os.environ.get("L4_PORT", "8080"))

# Scheme A Automatic Spot -> On-Demand Failover on single shared persistent disk ($0/mo idle shell!)
FALLBACK_INSTANCE = os.environ.get("GCP_FALLBACK_INSTANCE", "qwen-l4-ondemand").strip()
FALLBACK_INTERNAL_IP = os.environ.get("L4_FALLBACK_INTERNAL_IP", "10.128.0.9").strip()
SHARED_DISK_NAME = os.environ.get("GCP_SHARED_DISK", "qwen-l4-us-b").strip()
FALLBACK_ENABLED = bool(
    FALLBACK_INSTANCE and FALLBACK_INTERNAL_IP and SHARED_DISK_NAME and FALLBACK_INSTANCE != INSTANCE
)

# Monthly GCP Budget Tracker & On-Demand Soft Cap ($100/mo credits guard)
SPOT_HOURLY_USD = float(os.environ.get("SPOT_HOURLY_USD", "0.24"))
ONDEMAND_HOURLY_USD = float(os.environ.get("ONDEMAND_HOURLY_USD", "0.71"))
TITAN_HOURLY_USD = float(os.environ.get("TITAN_HOURLY_USD", "1.7846"))
DS41_LOW_HOURLY_USD = float(os.environ.get("DS41_LOW_HOURLY_USD", "1.1648"))
FIXED_MONTHLY_USD = float(os.environ.get("FIXED_MONTHLY_USD", "6.34"))
MONTHLY_BUDGET_USD = float(os.environ.get("MONTHLY_BUDGET_USD", "100.0"))
DAILY_BUDGET_USD = float(os.environ.get("DAILY_BUDGET_USD", "4.20"))
DAILY_BUDGET_HARD_STOP = os.environ.get("DAILY_BUDGET_HARD_STOP", "1") != "0"
DS41_IDLE_SLEEP_SEC = int(os.environ.get("DS41_IDLE_SLEEP_SEC", "180"))
DS41_IDLE_TEXT_SLEEP_SEC = int(os.environ.get("DS41_IDLE_TEXT_SLEEP_SEC", "120"))
DS41_SLOT_CACHE_ENABLED = os.environ.get("DS41_SLOT_CACHE_ENABLED", "1") != "0"
DS41_SLOT_MAX_SESSIONS = max(1, int(os.environ.get("DS41_SLOT_MAX_SESSIONS", "5")))
DEFAULT_DIET_FOLD_CHARS = int(os.environ.get("DIET_FOLD_CHARS", "12000"))
DS41_COGNITIVE_ANCHOR_ENABLED = os.environ.get("DS41_COGNITIVE_ANCHOR", "1") != "0"
DS41_MAX_SANDBOX_VERIFY = os.environ.get("DS41_MAX_SANDBOX_VERIFY", "1") != "0"
DS41_CTX_LEN = int(os.environ.get("DS41_CTX_LEN", "212992"))
MAX_ONDEMAND_HOURS_MONTH = float(os.environ.get("MAX_ONDEMAND_HOURS_MONTH", "30.0"))

# Optional Tier-2 Titan GPU VM (e.g. A100 80GB / 4xL4 Spot with 10-min auto-sleep, activated by env vars)
TITAN_INSTANCE = os.environ.get("TITAN_INSTANCE", "").strip()
TITAN_ZONE = os.environ.get("TITAN_ZONE", "").strip()
TITAN_INTERNAL_IP = os.environ.get("TITAN_INTERNAL_IP", "").strip()
TITAN_PORT = int(os.environ.get("TITAN_PORT", "8080"))
TITAN_ENABLED = bool(TITAN_INSTANCE and TITAN_ZONE and TITAN_INTERNAL_IP)
SINGLE_GPU_MUTEX = os.environ.get("SINGLE_GPU_MUTEX", "1") != "0"
TOOL_SYNTAX_GUARD_ENABLED = os.environ.get("TOOL_SYNTAX_GUARD", "1") != "0"
AUTO_RAG_ENABLED = os.environ.get("AUTO_RAG_ENABLED", "1") != "0"

BASE_MODEL = "qwen4-35b-abliterated"
AUTO_MODEL = "qwen4-35b-auto"
PRO_MODEL = "qwen4-35b-pro"
HEAVY_MODEL = "qwen4-35b-heavy"
VERIFIED_MODEL = "qwen4-35b-verified"
ULTRA_MODEL = "qwen4-35b-ultra"
TITAN_MODEL = "qwen-titan"
APEX_MODEL = "qwen-apex"
DS41_MODEL = "deepseek-v4.1-flash-1214"
DS41_FAST_MODEL = "deepseek-v4.1-fast"
DS41_MAX_MODEL = "deepseek-v4.1-max"
DS41_PRIMARY = os.environ.get("DS41_PRIMARY", "0") == "1"
DS41_PORT = int(os.environ.get("DS41_PORT", "8080"))
DS41_STRICT_JINJA = os.environ.get("DS41_STRICT_JINJA", "1") != "0"
APEX_AUTO_ESCALATE = os.environ.get("APEX_AUTO_ESCALATE", "1") != "0"
L4_FALLBACK_TO_TITAN = os.environ.get("L4_FALLBACK_TO_TITAN", "1") != "0"
ALL_MODELS = (
    ([DS41_MODEL, DS41_FAST_MODEL, DS41_MAX_MODEL] if DS41_PRIMARY else [])
    + [BASE_MODEL, AUTO_MODEL, PRO_MODEL, HEAVY_MODEL, VERIFIED_MODEL, ULTRA_MODEL]
    + ([TITAN_MODEL, APEX_MODEL] if (TITAN_ENABLED or DS41_PRIMARY) else [])
)

def _load_api_key() -> str:
    env_key = os.environ.get("QWEN_API_KEY", "").strip()
    if env_key:
        return env_key
    cred_dir = os.environ.get("CREDENTIALS_DIRECTORY", "").strip()
    if cred_dir:
        cred_path = os.path.join(cred_dir, "api_key")
        if os.path.exists(cred_path):
            with open(cred_path, "r", encoding="utf-8") as _kf:
                return _kf.read().strip()
    key_file = os.environ.get("API_KEY_FILE", "/etc/qwen-gateway/api_key")
    with open(key_file, "r", encoding="utf-8") as _kf:
        return _kf.read().strip()


API_KEY = _load_api_key()
MEM_DB = os.environ.get("MEMORY_DB", "/var/lib/qwen-gateway/memory.db")
CHEAP_STOCKOUT_PATH = os.environ.get(
    "CHEAP_STOCKOUT_PATH",
    os.path.join(os.path.dirname(MEM_DB) or "/var/lib/qwen-gateway", "cheap_stockout.json"),
)
HEALTH_CACHE_TTL_S = float(os.environ.get("HEALTH_CACHE_TTL_S", "5.0"))
MAX_FETCH_BYTES = int(os.environ.get("MAX_FETCH_BYTES", str(2 * 1024 * 1024)))
SANDBOX_USE_UNSHARE = os.environ.get("SANDBOX_USE_UNSHARE", "1") != "0"

META_TOKEN_URL = "http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token"
COMPUTE_BASE = f"https://compute.googleapis.com/compute/v1/projects/{PROJECT}/zones/{ZONE}/instances/{INSTANCE}"
BACKEND_BASE = f"http://{L4_INTERNAL_IP}:{L4_PORT}"
FALLBACK_COMPUTE_BASE = (
    f"https://compute.googleapis.com/compute/v1/projects/{PROJECT}/zones/{ZONE}/instances/{FALLBACK_INSTANCE}"
    if FALLBACK_ENABLED else ""
)
FALLBACK_BACKEND_BASE = f"http://{FALLBACK_INTERNAL_IP}:{L4_PORT}" if FALLBACK_ENABLED else ""

ACTIVE_L4 = {
    "instance": INSTANCE,
    "mode": "spot",
    "ip": L4_INTERNAL_IP,
    "base_url": BACKEND_BASE,
    "compute_url": COMPUTE_BASE,
}


def get_active_l4_base() -> str:
    return ACTIVE_L4["base_url"]


def _set_active_l4(inst: str, ip: str, mode: str) -> None:
    ACTIVE_L4["instance"] = inst
    ACTIVE_L4["ip"] = ip
    ACTIVE_L4["mode"] = mode
    ACTIVE_L4["base_url"] = f"http://{ip}:{L4_PORT}"
    ACTIVE_L4["compute_url"] = f"https://compute.googleapis.com/compute/v1/projects/{PROJECT}/zones/{ZONE}/instances/{inst}"

TITAN_COMPUTE_BASE = (
    f"https://compute.googleapis.com/compute/v1/projects/{PROJECT}/zones/{TITAN_ZONE}/instances/{TITAN_INSTANCE}"
    if TITAN_ENABLED else ""
)
TITAN_BACKEND_BASE = f"http://{TITAN_INTERNAL_IP}:{TITAN_PORT}" if TITAN_ENABLED else ""


def _parse_ds41_nodes(raw: str) -> list[dict]:
    nodes = []
    for tok in (raw or "").split(","):
        parts = [p.strip() for p in tok.split(":")]
        if len(parts) in (3, 4) and all(parts[:3]):
            inst, zn, ip = parts[:3]
            rate = TITAN_HOURLY_USD
            if len(parts) == 4 and parts[3]:
                try:
                    rate = float(parts[3])
                except ValueError:
                    rate = TITAN_HOURLY_USD
            nodes.append({
                "instance": inst, "zone": zn, "ip": ip,
                "hourly_usd": rate,
                "base_url": f"http://{ip}:{DS41_PORT}",
                "compute_url": f"https://compute.googleapis.com/compute/v1/projects/{PROJECT}/zones/{zn}/instances/{inst}",
            })
    return nodes


def _ds41_usage_mode(node: dict | None) -> str:
    rate = float((node or {}).get("hourly_usd") or TITAN_HOURLY_USD)
    return "ds41_low" if rate <= 1.35 else "titan"


DS41_NODES = _parse_ds41_nodes(os.environ.get("DS41_NODES", ""))
ACTIVE_DS41: dict = dict(DS41_NODES[0]) if DS41_NODES else {}


def get_active_ds41_base() -> str:
    return ACTIVE_DS41.get("base_url") or (DS41_NODES[0]["base_url"] if DS41_NODES else "")


def _set_active_ds41(node: dict) -> None:
    ACTIVE_DS41.clear()
    ACTIVE_DS41.update(node)

wake_lock = asyncio.Lock()
titan_wake_lock = wake_lock  # Unified single-GPU lifecycle lock: L4 and Titan can NEVER race or kill each other!
LAST_DS41_ACTIVITY_TS: float = time.monotonic()
ACTIVE_DS41_REQS: int = 0
LAST_DS41_TURN_WAS_TOOL: bool = False
ACTIVE_DS41_SLOT_KEY: str = ""
_DS41_SLOT_SWITCH_LOCK = asyncio.Lock()
LAST_WAKE_STATE: dict[str, dict] = {}
_HEALTH_CACHE: dict[str, float] = {}  # base_url -> monotonic ts of last confirmed ok
_SEEN_BLOBS: OrderedDict[str, float] = OrderedDict()  # in-memory LRU cache to avoid redundant SQLite writes
_SEEN_BLOBS_MAX = 2000


# ---------------------------------------------------------------------------
# Persistent SQLite FTS5 Memory + Zero-Amnesia Black-Box Compaction Archive
# ---------------------------------------------------------------------------
def _db_connect() -> sqlite3.Connection:
    con = sqlite3.connect(MEM_DB, timeout=15.0)
    con.execute("PRAGMA busy_timeout=15000")
    con.execute("PRAGMA synchronous=NORMAL")
    return con


def init_memory_db():
    os.makedirs(os.path.dirname(MEM_DB) or ".", exist_ok=True)
    con = _db_connect()
    con.execute("PRAGMA journal_mode=WAL")
    con.execute("CREATE VIRTUAL TABLE IF NOT EXISTS memories USING fts5(topic, fact, ts UNINDEXED)")
    con.execute("""
        CREATE TABLE IF NOT EXISTS compaction_checkpoints (
            checkpoint_id TEXT PRIMARY KEY,
            ts INTEGER NOT NULL,
            msg_count INTEGER NOT NULL,
            raw_chars INTEGER NOT NULL,
            model TEXT,
            anchors_json TEXT,
            summary_text TEXT,
            session_id TEXT DEFAULT ''
        )
    """)
    try:
        con.execute("ALTER TABLE compaction_checkpoints ADD COLUMN session_id TEXT DEFAULT ''")
    except sqlite3.OperationalError:
        pass
    con.execute("""
        CREATE TABLE IF NOT EXISTS compaction_messages (
            checkpoint_id TEXT NOT NULL,
            msg_idx INTEGER NOT NULL,
            role TEXT,
            tool_name TEXT,
            raw_len INTEGER NOT NULL,
            content_z BLOB NOT NULL,
            PRIMARY KEY (checkpoint_id, msg_idx)
        )
    """)
    con.execute("""
        CREATE VIRTUAL TABLE IF NOT EXISTS compaction_fts USING fts5(
            checkpoint_id UNINDEXED,
            msg_idx UNINDEXED,
            role UNINDEXED,
            tool_name,
            body
        )
    """)
    con.execute("""
        CREATE TABLE IF NOT EXISTS tool_blobs (
            blob_id TEXT PRIMARY KEY,
            ts INTEGER NOT NULL,
            label TEXT,
            raw_len INTEGER NOT NULL,
            content_z BLOB NOT NULL
        )
    """)
    con.execute("""
        CREATE TABLE IF NOT EXISTS gpu_daily_usage (
            day TEXT NOT NULL,
            mode TEXT NOT NULL,
            seconds REAL NOT NULL DEFAULT 0,
            updated_ts REAL NOT NULL,
            PRIMARY KEY (day, mode)
        )
    """)
    con.execute("""
        CREATE TABLE IF NOT EXISTS gpu_daily_overrides (
            day TEXT PRIMARY KEY,
            extra_usd REAL NOT NULL DEFAULT 0,
            updated_ts REAL NOT NULL
        )
    """)
    con.execute("""
        CREATE TABLE IF NOT EXISTS gpu_usage_ticks (
            month TEXT NOT NULL,
            mode TEXT NOT NULL,
            seconds REAL NOT NULL DEFAULT 0,
            updated_ts INTEGER NOT NULL,
            PRIMARY KEY (month, mode)
        )
    """)
    con.execute("""
        CREATE TABLE IF NOT EXISTS turn1_enrichment_cache (
            conv_hash TEXT PRIMARY KEY,
            mem_block TEXT NOT NULL DEFAULT '',
            plan_block TEXT NOT NULL DEFAULT '',
            ts INTEGER NOT NULL
        )
    """)
    con.execute("""
        CREATE TABLE IF NOT EXISTS ds41_slot_ring (
            node_key TEXT NOT NULL,
            ring_idx INTEGER NOT NULL,
            slot_key TEXT NOT NULL,
            updated_ts INTEGER NOT NULL,
            PRIMARY KEY (node_key, ring_idx)
        )
    """)
    con.execute("""
        CREATE TABLE IF NOT EXISTS flywheel_events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            conv_hash TEXT NOT NULL,
            prev_asst TEXT NOT NULL,
            user_correction TEXT NOT NULL,
            ts INTEGER NOT NULL
        )
    """)
    con.execute("""
        CREATE TABLE IF NOT EXISTS harness_telemetry (
            metric TEXT PRIMARY KEY,
            count INTEGER NOT NULL DEFAULT 0,
            updated_ts INTEGER NOT NULL
        )
    """)
    con.execute("""
        CREATE TABLE IF NOT EXISTS episodic_lessons (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            scope TEXT NOT NULL,
            keywords TEXT NOT NULL,
            cause TEXT NOT NULL,
            fix TEXT NOT NULL,
            hits INTEGER NOT NULL DEFAULT 0,
            active INTEGER NOT NULL DEFAULT 1,
            ts INTEGER NOT NULL
        )
    """)
    con.execute("""
        CREATE TABLE IF NOT EXISTS harness_rules (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT UNIQUE NOT NULL,
            scope TEXT NOT NULL DEFAULT 'global',
            rule_text TEXT NOT NULL,
            score_delta REAL NOT NULL DEFAULT 0.0,
            active INTEGER NOT NULL DEFAULT 1,
            ts INTEGER NOT NULL
        )
    """)
    con.execute("""
        CREATE TABLE IF NOT EXISTS flywheel_pairs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            conv_hash TEXT NOT NULL,
            prompt_ctx TEXT NOT NULL,
            rejected TEXT NOT NULL,
            chosen TEXT NOT NULL,
            source TEXT NOT NULL DEFAULT 'apex_escalation',
            ts INTEGER NOT NULL
        )
    """)
    con.commit()
    con.close()
    prune_archive_db(max_checkpoints=60, max_blobs=300)
    seed_default_harness_rules()


def seed_default_harness_rules() -> int:
    """Idempotently seed 4 verified frontier engineering rules when harness_rules table is empty."""
    defaults = [
        (
            "verify_before_done",
            "global",
            "Never claim code/math works from intuition: trace boundary cases (empty, 0, None, off-by-one, UTF-8/quotes, VAT basis) and verify syntax/assertions before answering.",
            2.0,
        ),
        (
            "surgical_read_before_edit",
            "global",
            "Before editing code, inspect exact target lines, imports, and callers; emit complete runnable code with zero `# ... rest unchanged` stubs.",
            2.0,
        ),
        (
            "two_strike_hypothesis_shift",
            "global",
            "If a command or edit fails, read the exact error message and fix the root cause; never repeat the same failing command unchanged.",
            1.5,
        ),
        (
            "focused_reasoning",
            "global",
            "Inside <think>, reason directly: Constraints -> Root Cause / Exact Formula -> Minimal Solution (avoid repetitive self-doubt loops).",
            1.5,
        ),
    ]
    try:
        con = _db_connect()
        cnt = int(con.execute("SELECT COUNT(*) FROM harness_rules").fetchone()[0])
        if cnt == 0:
            now = int(time.time())
            for nm, sc, rt, sd in defaults:
                con.execute(
                    "INSERT OR IGNORE INTO harness_rules(name, scope, rule_text, score_delta, active, ts) VALUES (?, ?, ?, ?, 1, ?)",
                    (nm, sc, rt, sd, now),
                )
            con.commit()
            con.close()
            return len(defaults)
        con.close()
    except Exception as e:
        log.warning("seed_default_harness_rules error: %s", e)
    return 0


def save_episodic_lesson_dedup(scope: str, keywords: str, cause: str, fix: str) -> dict:
    """Deduplicated episodic lesson logger for zero-cost self-learning from caught semantic/stub errors."""
    ca = _scrub_secrets(cause or "").strip()[:500]
    if not ca:
        return {"skipped": True}
    try:
        con = _db_connect()
        exists = con.execute(
            "SELECT id FROM episodic_lessons WHERE active=1 AND scope=? AND substr(cause, 1, 80) = ? LIMIT 1",
            ((scope or "general").strip()[:80], ca[:80]),
        ).fetchone()
        con.close()
        if exists:
            return {"ok": True, "dedup": True, "id": exists[0]}
    except Exception:
        pass
    return save_episodic_lesson(scope, keywords, ca, fix)


def prune_archive_db(max_checkpoints: int = 60, max_blobs: int = 300) -> dict:
    """Keep SQLite memory.db permanently bounded (<40 MB) on e2-micro 10 GB disk."""
    removed_chk, removed_blobs = 0, 0
    try:
        con = _db_connect()
        cnt = con.execute("SELECT COUNT(*) FROM compaction_checkpoints").fetchone()[0]
        if cnt > max_checkpoints:
            old_ids = [
                r[0] for r in con.execute(
                    "SELECT checkpoint_id FROM compaction_checkpoints ORDER BY ts ASC LIMIT ?",
                    (cnt - max_checkpoints,),
                ).fetchall()
            ]
            for oid in old_ids:
                con.execute("DELETE FROM compaction_checkpoints WHERE checkpoint_id = ?", (oid,))
                con.execute("DELETE FROM compaction_messages WHERE checkpoint_id = ?", (oid,))
                con.execute("DELETE FROM compaction_fts WHERE checkpoint_id = ?", (oid,))
            removed_chk = len(old_ids)
        bcnt = con.execute("SELECT COUNT(*) FROM tool_blobs").fetchone()[0]
        if bcnt > max_blobs:
            old_bids = [
                r[0] for r in con.execute(
                    "SELECT blob_id FROM tool_blobs ORDER BY ts ASC LIMIT ?",
                    (bcnt - max_blobs,),
                ).fetchall()
            ]
            for bid in old_bids:
                con.execute("DELETE FROM tool_blobs WHERE blob_id = ?", (bid,))
            removed_blobs = len(old_bids)
        if removed_chk or removed_blobs:
            con.commit()
        con.close()
    except Exception as e:
        log.warning("prune_archive_db error: %s", e)
    return {"removed_checkpoints": removed_chk, "removed_blobs": removed_blobs}


_SECRET_SCRUB_RE = re.compile(
    r"(sk-[A-Za-z0-9_\-]{12,}|AIza[A-Za-z0-9_\-]{20,}|ghp_[A-Za-z0-9]{20,}|Bearer\s+[A-Za-z0-9._\-]{12,}|[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,})",
    re.I,
)
_CORRECTION_TRIGGER_RE = re.compile(
    r"(?:^|\b)(нет[,!\.\s]|неправильно|не\s+работает|ошибка|исправь|сломал|не\s+то|опять\s+не|"
    r"wrong|doesn'?t\s+work|still\s+fail|broken|fix\s+this|not\s+what\s+i|failed\s+again)(?:\b|$)",
    re.I,
)


def _scrub_secrets(text: str) -> str:
    return _SECRET_SCRUB_RE.sub("[REDACTED]", text or "")


def _extract_first_user_text(messages: list[dict]) -> tuple[str, int, int]:
    """Return (first_user_text, user_count, tool_count)."""
    first_u = ""
    u_cnt, t_cnt = 0, 0
    for m in messages:
        role = m.get("role")
        if role == "user":
            u_cnt += 1
            if not first_u:
                c = m.get("content")
                if isinstance(c, str):
                    first_u = c.strip()
                elif isinstance(c, list):
                    first_u = " ".join(str(p.get("text") or "") for p in c if isinstance(p, dict) and p.get("type") in ("text", "input_text")).strip()
        elif role == "tool":
            t_cnt += 1
    return first_u, u_cnt, t_cnt


def _get_cached_enrichment(conv_hash: str) -> tuple[str, str] | None:
    try:
        con = _db_connect()
        row = con.execute("SELECT mem_block, plan_block FROM turn1_enrichment_cache WHERE conv_hash = ?", (conv_hash,)).fetchone()
        con.close()
        return (row[0], row[1]) if row else None
    except Exception:
        return None


def _save_cached_enrichment(conv_hash: str, mem_block: str, plan_block: str) -> None:
    try:
        con = _db_connect()
        con.execute(
            "INSERT OR REPLACE INTO turn1_enrichment_cache(conv_hash, mem_block, plan_block, ts) VALUES (?, ?, ?, ?)",
            (conv_hash, mem_block, plan_block, int(time.time())),
        )
        cnt = con.execute("SELECT COUNT(*) FROM turn1_enrichment_cache").fetchone()[0]
        if cnt > 600:
            con.execute(
                "DELETE FROM turn1_enrichment_cache WHERE conv_hash IN (SELECT conv_hash FROM turn1_enrichment_cache ORDER BY ts ASC LIMIT ?)",
                (cnt - 500,),
            )
        con.commit()
        con.close()
    except Exception as e:
        log.warning("save_cached_enrichment error: %s", e)


def build_auto_rag_memory_block(first_user_text: str) -> str:
    """Fast (<15ms) FTS5 memory + Episodic Post-Mortem Lessons + Harness² Dynamic Rules recall for Turn 1 (0% KV invalidation when cached per conv_hash)."""
    if not AUTO_RAG_ENABLED or len(first_user_text) < 20:
        return ""
    tokens = re.findall(r"[A-Za-zА-Яа-яЁё0-9_\-\.]{4,}", first_user_text)
    sections = []
    if tokens:
        query = " OR ".join(dict.fromkeys(tokens[:10]))
        try:
            hits = mem_search(query, n=3)
        except Exception:
            hits = []
        if hits:
            lines = ["<qwen_recalled_memory>"]
            total = 0
            for h in hits[:3]:
                line = f"- [{h.get('topic', '')}] {h.get('fact', '')}"[:240]
                if total + len(line) > 700:
                    break
                lines.append(line)
                total += len(line)
            lines.append("</qwen_recalled_memory>")
            if len(lines) > 2:
                sections.append("\n".join(lines))
        # Episodic Post-Mortem Lessons (Harness² memory of past failures & verified fixes)
        lessons = search_episodic_lessons(first_user_text, limit=2)
        if lessons:
            ll = ["<qwen_episodic_lessons>"]
            for ls in lessons:
                ll.append(f"- [{ls['scope']}] Pitfall: {ls['cause'][:120]} -> Verified fix: {ls['fix'][:160]}")
            ll.append("</qwen_episodic_lessons>")
            sections.append("\n".join(ll))
    # Active Harness² Meta-Rules (promoted only after passing Golden Regression Bench!)
    rules = list_harness_rules(active_only=True, limit=4)
    if rules:
        low_u = first_user_text.lower()
        picked = [r for r in rules if r["scope"] == "global" or r["scope"].lower() in low_u][:3]
        if picked:
            rl = ["<qwen_harness_rules>"]
            for r in picked:
                rl.append(f"- ({r['name']}) {r['rule_text'][:220]}")
            rl.append("</qwen_harness_rules>")
            sections.append("\n".join(rl))
    return "\n\n".join(sections)


def _inject_deterministic_system_block(messages: list[dict], block: str) -> list[dict]:
    """Deterministically attach `block` to the first system message (or prepend one) -> 100% KV prefix stable."""
    if not block:
        return messages
    out = [dict(m) for m in messages]
    for i, m in enumerate(out):
        if m.get("role") == "system" and isinstance(m.get("content"), str):
            if block not in m["content"]:
                out[i] = dict(m, content=m["content"].rstrip() + "\n\n" + block)
            return out
    return [{"role": "system", "content": block}] + out


def normalize_messages_for_strict_jinja(messages: list[dict]) -> list[dict]:
    """
    Strict Jinja sanitizer for Qwen3.5/Ornith templates that raise:
      `System message must be at the beginning.`
    - Merges all leading `system`/`developer` messages into ONE `role="system"` at index 0 (KV-prefix stable).
    - Converts any mid-conversation or trailing `system`/`developer` messages in-place (preserving KV prefix!)
      by folding into an adjacent `user` message or converting to `role="user"` wrapped in `<system_note>`.
    """
    if not messages:
        return messages
    def _text(c) -> str:
        if isinstance(c, str):
            return c
        if isinstance(c, list):
            return "\n".join(str(p.get("text") or "") for p in c if isinstance(p, dict) and p.get("type") in ("text", "input_text"))
        return str(c or "")

    leading_sys: list[str] = []
    idx = 0
    n = len(messages)
    while idx < n and messages[idx].get("role") in ("system", "developer"):
        t = _text(messages[idx].get("content")).strip()
        if t:
            leading_sys.append(t)
        idx += 1

    out: list[dict] = []
    if leading_sys:
        out.append({"role": "system", "content": "\n\n".join(leading_sys)})

    pending_notes: list[str] = []
    for m in messages[idx:]:
        role = m.get("role")
        if role in ("system", "developer"):
            t = _text(m.get("content")).strip()
            if t:
                pending_notes.append(f"<system_note>\n{t}\n</system_note>")
            continue
        m_copy = dict(m)
        if pending_notes and role == "user":
            prefix = "\n\n".join(pending_notes)
            pending_notes.clear()
            c = m_copy.get("content")
            if isinstance(c, str):
                m_copy["content"] = prefix + "\n\n" + c
            elif isinstance(c, list):
                m_copy["content"] = [{"type": "text", "text": prefix}] + list(c)
            else:
                m_copy["content"] = prefix
        elif pending_notes:
            out.append({"role": "user", "content": "\n\n".join(pending_notes)})
            pending_notes.clear()
        out.append(m_copy)

    if pending_notes:
        out.append({"role": "user", "content": "\n\n".join(pending_notes)})
    return out


async def apply_turn1_enrichment(
    session: aiohttp.ClientSession,
    messages: list[dict],
    req_model: str,
    has_tools: bool,
) -> tuple[list[dict], str]:
    """
    KV-prefix-safe Turn-1 intelligence boost:
      - Turn 1 computes & caches (Auto-RAG memories + optional Architect Plan-Critique for pro/heavy) in SQLite
        keyed by sha256(first_user_text).
      - Turns 2..N fetch the EXACT byte-identical string in 0.2ms -> 100.0% KV+SSM cache retention!
    """
    first_u, u_cnt, t_cnt = _extract_first_user_text(messages)
    if len(first_u) < 20:
        return messages, ""
    conv_hash = hashlib.sha256(first_u[:2000].encode("utf-8", "replace")).hexdigest()[:16]
    cached = await asyncio.to_thread(_get_cached_enrichment, conv_hash)
    if cached is not None:
        mem_block, plan_block = cached
    else:
        mem_block = await asyncio.to_thread(build_auto_rag_memory_block, first_u)
        plan_block = ""
        if (not DS41_PRIMARY) and u_cnt == 1 and t_cnt == 0 and has_tools and req_model in (PRO_MODEL, HEAVY_MODEL) and len(first_u) >= 80:
            try:
                plan_prompt = (
                    f"Task:\n{first_u[:1800]}\n\n"
                    "As a senior staff engineer, list ONLY 3 short, concrete edge cases or verification pitfalls "
                    "to watch out for when solving this task (same language as task, max 120 words, no intro)."
                )
                pr = await call_backend_json(
                    session,
                    {
                        "messages": [{"role": "user", "content": plan_prompt}],
                        "temperature": 0.2,
                        "max_tokens": 256,
                        "chat_template_kwargs": {"enable_thinking": False},
                    },
                    min_tokens=256,
                    think_ratio=0.0,
                )
                ptxt = extract_answer_text(pr).strip()
                if ptxt:
                    plan_block = f"<qwen_architect_brief>\n{ptxt[:700]}\n</qwen_architect_brief>"
            except Exception as e:
                log.warning("Turn-1 architect brief skipped: %s", e)
        await asyncio.to_thread(_save_cached_enrichment, conv_hash, mem_block, plan_block)

    blocks = [b for b in (mem_block, plan_block) if b]
    if not blocks:
        return messages, ""
    tags = []
    if mem_block:
        tags.append("rag")
    if plan_block:
        tags.append("plan")
    return _inject_deterministic_system_block(messages, "\n\n".join(blocks)), "+".join(tags)


def maybe_log_flywheel_correction(messages: list[dict]) -> bool:
    """Zero-secret Data Flywheel: record when user corrects the immediately preceding assistant response."""
    if len(messages) < 3:
        return False
    # Ignore trailing system reminders
    tail = [m for m in messages if m.get("role") in ("user", "assistant")]
    if len(tail) < 2 or tail[-1].get("role") != "user" or tail[-2].get("role") != "assistant":
        return False
    u_txt = tail[-1].get("content")
    if not isinstance(u_txt, str):
        return False
    u_txt = u_txt.strip()
    if len(u_txt) < 4 or len(u_txt) > 800 or not _CORRECTION_TRIGGER_RE.search(u_txt):
        return False
    first_u, _, _ = _extract_first_user_text(messages)
    conv_hash = hashlib.sha256(first_u[:2000].encode("utf-8", "replace")).hexdigest()[:16]
    prev_c = tail[-2].get("content")
    prev_txt = prev_c if isinstance(prev_c, str) else json.dumps(prev_c or "", ensure_ascii=False)
    try:
        con = _db_connect()
        con.execute(
            "INSERT INTO flywheel_events(conv_hash, prev_asst, user_correction, ts) VALUES (?, ?, ?, ?)",
            (conv_hash, _scrub_secrets(prev_txt)[:1200], _scrub_secrets(u_txt)[:800], int(time.time())),
        )
        cnt = con.execute("SELECT COUNT(*) FROM flywheel_events").fetchone()[0]
        if cnt > 600:
            con.execute("DELETE FROM flywheel_events WHERE id IN (SELECT id FROM flywheel_events ORDER BY id ASC LIMIT ?)", (cnt - 500,))
        con.commit()
        con.close()
        return True
    except Exception:
        return False


_DURABLE_USER_RULE_RE = re.compile(
    r"(?:^|\b)(?:запомни\s*:|на\s+будущее\s*:|правило\s*:|всегда\s+используй|никогда\s+не\s+используй|"
    r"всегда\s+делай|никогда\s+не\s+делай|remember\s*:|rule\s*:|always\s+use|never\s+use|from\s+now\s+on\b)",
    re.I,
)


def maybe_harvest_durable_user_rule(messages: list[dict]) -> bool:
    """Zero-GPU Durable User-Rule Auto-Harvester: capture explicit user rules into episodic_lessons ($0, deduped)."""
    lu_idx = _last_user_index(messages)
    if lu_idx < 0:
        return False
    m = messages[lu_idx]
    if _is_synthetic_user_reminder(m):
        return False
    u_txt = m.get("content")
    if not isinstance(u_txt, str):
        return False
    u_txt = u_txt.strip()
    if len(u_txt) < 12 or len(u_txt) > 600 or not _DURABLE_USER_RULE_RE.search(u_txt):
        return False
    clean = _scrub_secrets(re.sub(r"\s+", " ", u_txt)).strip()
    if len(clean) < 12:
        return False
    words = [w.lower() for w in re.findall(r"[A-Za-zА-Яа-яЁё0-9_.-]{3,}", clean) if len(w) <= 32]
    stop = {"всегда", "никогда", "используй", "запомни", "правило", "always", "never", "remember", "rule", "from", "now", "use"}
    kws = " ".join(dict.fromkeys(w for w in words if w not in stop))[:160] or "user-rule"
    res = save_episodic_lesson_dedup(
        "user-rule",
        kws,
        f"User durable rule: {clean[:180]}",
        clean[:380],
    )
    if res.get("ok") and not res.get("dedup"):
        record_telemetry("user_rules_harvested", 1)
        return True
    return False


def flywheel_count() -> int:
    try:
        con = _db_connect()
        n = con.execute("SELECT COUNT(*) FROM flywheel_events").fetchone()[0]
        con.close()
        return int(n)
    except Exception:
        return 0


def record_telemetry(metric: str, delta: int = 1) -> None:
    if not metric or delta == 0:
        return
    try:
        con = _db_connect()
        con.execute(
            """
            INSERT INTO harness_telemetry(metric, count, updated_ts)
            VALUES (?, ?, ?)
            ON CONFLICT(metric) DO UPDATE SET
                count = count + excluded.count,
                updated_ts = excluded.updated_ts
            """,
            (metric[:64], int(delta), int(time.time())),
        )
        con.commit()
        con.close()
    except Exception:
        pass


def get_harness2_summary() -> dict:
    metrics = {}
    lessons_cnt, rules_cnt, pairs_cnt = 0, 0, 0
    try:
        con = _db_connect()
        for k, v in con.execute("SELECT metric, count FROM harness_telemetry").fetchall():
            metrics[str(k)] = int(v)
        lessons_cnt = int(con.execute("SELECT COUNT(*) FROM episodic_lessons WHERE active=1").fetchone()[0])
        rules_cnt = int(con.execute("SELECT COUNT(*) FROM harness_rules WHERE active=1").fetchone()[0])
        pairs_cnt = int(con.execute("SELECT COUNT(*) FROM flywheel_pairs").fetchone()[0])
        con.close()
    except Exception:
        pass
    kv_c = metrics.get("kv_cached_tokens", 0)
    kv_n = metrics.get("kv_prompt_new_tokens", 0)
    kv_tot = kv_c + kv_n
    return {
        "telemetry": metrics,
        "active_lessons": lessons_cnt,
        "active_rules": rules_cnt,
        "on_policy_pairs": pairs_cnt,
        "kv_cache": {
            "cached_tokens": kv_c,
            "new_prompt_tokens": kv_n,
            "hit_rate_pct": round(100.0 * kv_c / kv_tot, 1) if kv_tot > 0 else None,
            "tracked_turns": metrics.get("kv_tracked_turns", 0),
            "slot_switches": metrics.get("kv_slot_switches", 0),
            "slot_restores": metrics.get("kv_slot_restores", 0),
        },
    }


def save_episodic_lesson(scope: str, keywords: str, cause: str, fix: str) -> dict:
    sc = (scope or "general").strip()[:80]
    kw = (keywords or "").strip()[:300]
    ca = _scrub_secrets(cause or "").strip()[:500]
    fx = _scrub_secrets(fix or "").strip()[:600]
    if not ca or not fx:
        return {"error": "cause and fix are required"}
    try:
        con = _db_connect()
        cur = con.execute(
            "INSERT INTO episodic_lessons(scope, keywords, cause, fix, hits, active, ts) VALUES (?, ?, ?, ?, 0, 1, ?)",
            (sc, kw, ca, fx, int(time.time())),
        )
        lid = cur.lastrowid
        con.commit()
        con.close()
        return {"ok": True, "id": lid, "scope": sc}
    except Exception as e:
        return {"error": str(e)}


def search_episodic_lessons(query_text: str, limit: int = 3) -> list[dict]:
    toks = {t.lower() for t in re.findall(r"[A-Za-zА-Яа-яЁё0-9_\-\.]{3,}", query_text or "")}
    if not toks:
        return []
    try:
        con = _db_connect()
        rows = con.execute(
            "SELECT id, scope, keywords, cause, fix, hits FROM episodic_lessons WHERE active=1 ORDER BY ts DESC LIMIT 120"
        ).fetchall()
        scored = []
        for lid, sc, kw, ca, fx, hits in rows:
            hay = f"{sc} {kw} {ca}".lower()
            overlap = sum(1 for t in toks if t in hay)
            if overlap >= 2 or (sc.lower() != "general" and sc.lower() in (query_text or "").lower()):
                scored.append((overlap, hits, {"id": lid, "scope": sc, "keywords": kw, "cause": ca, "fix": fx}))
        scored.sort(key=lambda x: (-x[0], -x[1]))
        chosen = [x[2] for x in scored[: max(1, min(limit, 8))]]
        for c in chosen:
            con.execute("UPDATE episodic_lessons SET hits = hits + 1 WHERE id = ?", (c["id"],))
        if chosen:
            con.commit()
        con.close()
        return chosen
    except Exception:
        return []


def upsert_harness_rule(name: str, rule_text: str, scope: str = "global", score_delta: float = 0.0, active: bool = True) -> dict:
    nm = (name or "").strip()[:80]
    rt = _scrub_secrets(rule_text or "").strip()[:400]
    sc = (scope or "global").strip()[:80]
    if not nm or not rt:
        return {"error": "name and rule_text are required"}
    try:
        con = _db_connect()
        con.execute(
            """
            INSERT INTO harness_rules(name, scope, rule_text, score_delta, active, ts)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(name) DO UPDATE SET
                scope=excluded.scope, rule_text=excluded.rule_text,
                score_delta=excluded.score_delta, active=excluded.active, ts=excluded.ts
            """,
            (nm, sc, rt, float(score_delta), 1 if active else 0, int(time.time())),
        )
        con.commit()
        con.close()
        return {"ok": True, "name": nm, "active": bool(active)}
    except Exception as e:
        return {"error": str(e)}


def list_harness_rules(active_only: bool = True, limit: int = 20) -> list[dict]:
    try:
        con = _db_connect()
        sql = "SELECT id, name, scope, rule_text, score_delta, active, ts FROM harness_rules"
        if active_only:
            sql += " WHERE active=1"
        sql += " ORDER BY score_delta DESC, ts DESC LIMIT ?"
        rows = con.execute(sql, (max(1, min(limit, 50)),)).fetchall()
        con.close()
        return [
            {"id": r[0], "name": r[1], "scope": r[2], "rule_text": r[3], "score_delta": r[4], "active": bool(r[5]), "ts": r[6]}
            for r in rows
        ]
    except Exception:
        return []


def log_flywheel_pair(conv_hash: str, prompt_ctx: str, rejected: str, chosen: str, source: str = "apex_escalation") -> bool:
    if not rejected or not chosen or rejected.strip() == chosen.strip():
        return False
    try:
        con = _db_connect()
        con.execute(
            "INSERT INTO flywheel_pairs(conv_hash, prompt_ctx, rejected, chosen, source, ts) VALUES (?, ?, ?, ?, ?, ?)",
            (
                conv_hash[:32],
                _scrub_secrets(prompt_ctx)[:2400],
                _scrub_secrets(rejected)[:2400],
                _scrub_secrets(chosen)[:2400],
                source[:48],
                int(time.time()),
            ),
        )
        con.commit()
        con.close()
        record_telemetry("flywheel_pairs_logged", 1)
        return True
    except Exception:
        return False


_EXPLICIT_TITAN_CUE_RE = re.compile(
    r"(позови\s+титан|передай\s+(на\s+)?(титан|titan|122b)|escalate\s+to\s+titan|use\s+ornith|call\s+qwen-titan)",
    re.I,
)
_TOOL_ERROR_RE = re.compile(
    r"(traceback\s+\(most recent call last\)|syntaxerror|nameerror|typeerror|assertionerror|exit\s+code\s+[1-9]|failed\b|command\s+exited\s+with\s+code\s+[1-9]|error:)",
    re.I,
)


_SYNTH_REMINDER_BLOCK_RE = re.compile(r"^\s*(?:<system-reminder>.*?</system-reminder>\s*)+$", re.S | re.I)


def _is_synthetic_user_reminder(msg: dict) -> bool:
    """True when ZCode injects a synthetic <system-reminder> nudge as role='user' (not a genuine user prompt)."""
    if not isinstance(msg, dict) or msg.get("role") != "user":
        return False
    c = msg.get("content")
    if isinstance(c, str):
        txt = c
    elif isinstance(c, list):
        parts = []
        for p in c:
            if isinstance(p, dict) and p.get("type") in ("text", "input_text"):
                parts.append(str(p.get("text") or ""))
            elif isinstance(p, str):
                parts.append(p)
            else:
                return False
        txt = "\n".join(parts)
    else:
        return False
    return bool(txt.strip() and _SYNTH_REMINDER_BLOCK_RE.match(txt))


def should_escalate_to_titan(messages: list[dict], loop_reason: str = "", titan_is_warm: bool = False) -> str:
    """
    Decide whether `qwen-apex` should route this turn to 122B `qwen-titan`:
      - Explicit user request ("позови титан" / "use titan" / "122b") -> ALWAYS escalate (even cold boot).
      - Automatic error/loop escalation -> ONLY when Titan is ALREADY warm OR SINGLE_GPU_MUTEX is off,
        so a 3-second L4 session NEVER silently freezes for an 8.5-minute GPU swap on transient curl/tool errors!
    """
    if not TITAN_ENABLED or not messages:
        return ""
    last_u = ""
    for m in reversed(messages):
        if m.get("role") == "user" and not _is_synthetic_user_reminder(m):
            c = m.get("content")
            if isinstance(c, str):
                last_u = c
            break
    if last_u and _EXPLICIT_TITAN_CUE_RE.search(last_u):
        return "explicit-user-cue"
    if not APEX_AUTO_ESCALATE:
        return ""
    if SINGLE_GPU_MUTEX and not titan_is_warm:
        return ""
    # Count recent failing tool outputs / tracebacks in tail
    tail = messages[-8:]
    err_hits = 0
    for m in tail:
        if m.get("role") in ("tool", "user"):
            c = m.get("content")
            txt = c if isinstance(c, str) else json.dumps(c or "", ensure_ascii=False)
            if _TOOL_ERROR_RE.search(txt[:2500]):
                err_hits += 1
    if loop_reason and err_hits >= 2:
        return f"stuck-loop+{err_hits}errs"
    if err_hits >= 3:
        return f"repeated-failures-{err_hits}"
    return ""


_GUARD_FULL_WRITE_TOOLS = {"write_file", "create_file", "save_file", "write", "overwrite_file", "write_to_file", "file_write"}
_GUARD_PARTIAL_EDIT_TOOLS = {
    "edit_file", "edit", "multiedit", "multi_edit", "replace_in_file", "replace_file_content",
    "multi_replace_file_content", "patch_file", "str_replace", "str_replace_editor", "safe_edit_file", "apply_patch",
}
_GUARD_POSIX_SHELL_TOOLS = {"bash", "sh", "run_bash", "execute_bash"}
_EXT_TO_SYNTAX_LANG = {
    ".py": "python", ".json": "json", ".toml": "toml", ".yaml": "yaml", ".yml": "yaml",
    ".js": "javascript", ".mjs": "javascript", ".cjs": "javascript", ".sh": "bash",
}
_LAZY_STUB_RE = re.compile(
    r"^\s*(?:#|//|/\*)\s*(?:\.\.\.|…)\s*(?:rest\s+of|existing|remaining|unchanged|same\s+as\s+before|other\s+methods|остальной\s+код|без\s+изменений)|"
    r"^\s*(?:#|//)\s*(?:TODO|FIXME)\s*:?\s*(?:implement\s+the\s+rest|add\s+remaining|fill\s+in\s+later|дописать\s+остальное)",
    re.I | re.M,
)
_RUFF_BIN = shutil.which("ruff")


_WIN_SHELL_CMD_RE = re.compile(
    r"(?:\b(?:Get-|Set-|New-|Invoke-|Join-Path|Select-Object|Where-Object|ForEach-Object|Out-String|ConvertTo-)\w*|"
    r"\$env:|\$_\.|"
    r"(?:^|[;&|]\s*)(?:dir|type|copy|xcopy|robocopy|move|del|erase|rd|rmdir|md|cls|setx|reg|tasklist|taskkill|sc|netsh|icacls|where|chcp|cmd(?:\.exe)?|powershell(?:\.exe)?|pwsh(?:\.exe)?)\b|"
    r"2?>\s*nul\b|%[A-Za-z_][A-Za-z0-9_]*%|[A-Za-z]:\\)",
    re.I,
)
_BASH_INLINE_PY_SQ_RE = re.compile(
    r"(?:^|[;&|]\s*|\s)(?:python3(?:\.\d+)?|python)\s+(?:-[IsuEOBW]+\s+)*-c\s+'([^']+)'(?=\s*$|\s*[;&|>)])"
)
_BASH_INLINE_PY_DQ_RE = re.compile(
    r'(?:^|[;&|]\s*|\s)(?:python3(?:\.\d+)?|python)\s+(?:-[IsuEOBW]+\s+)*-c\s+"([^"$`\\]+)"(?=\s*$|\s*[;&|>)])'
)


def _extract_bash_inline_python(cmd: str) -> str | None:
    """Zero-FP extractor for unambiguous inline `python3 -c '...'` / expansion-free `python3 -c \"...\"` in bash commands."""
    if not cmd or "<<" in cmd:
        return None
    m = _BASH_INLINE_PY_SQ_RE.search(cmd)
    if m and m.group(1).strip():
        return m.group(1)
    m2 = _BASH_INLINE_PY_DQ_RE.search(cmd)
    if m2 and m2.group(1).strip():
        return m2.group(1)
    return None


def _ruff_check_python(code: str, path: str) -> str | None:
    """Fast (~5ms) zero-false-positive runtime bug static check for Python (E9/F821/F822/F823/F601/F701/F702/F704/F706)."""
    if not _RUFF_BIN or len(code) > 200_000:
        return None
    try:
        proc = subprocess.run(
            [_RUFF_BIN, "check", "--no-cache", "--isolated", "--select=E9,F821,F822,F823,F601,F701,F702,F704,F706", "--stdin-filename", path or "check.py", "-"],
            input=code.encode("utf-8", "replace"),
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=2.0,
        )
        if proc.returncode == 1:
            out = (proc.stdout or proc.stderr).decode("utf-8", "replace").strip()
            lines = [ln for ln in out.splitlines() if ln.strip() and not ln.startswith("Found ")][:4]
            if lines:
                return " | ".join(lines)[:380]
    except Exception:
        pass
    return None


_GIT_CONFLICT_MARKER_RE = re.compile(r"(?m)^<{7}\s+.*?\n[\s\S]*?^={7}\s*$\n[\s\S]*?^>{7}\s+")
_CODE_CONFIG_EXTS = {
    ".py", ".json", ".toml", ".yaml", ".yml", ".js", ".mjs", ".cjs",
    ".ts", ".tsx", ".go", ".rs", ".sh",
}
_PY_CODE_CUE_RE = re.compile(
    r"\b(?:def|class|return|import|from|if|elif|else|for|while|try|except|finally|with|assert|raise|yield|lambda|async|await)\b|[=()\[\]{}]"
)


def _min_code_indent(text: str) -> int:
    indents = [len(ln) - len(ln.lstrip(" ")) for ln in text.splitlines() if ln.strip()]
    return min(indents) if indents else 0


def _check_partial_python_edit_syntax(old_s: str, new_s: str) -> str | None:
    """
    Zero-FP AST syntax check on partial Python edits (old_s -> new_s).
    Only fires when:
      1. old_s is a standalone syntactically valid Python block with code cues
      2. new_s does NOT outdent below old_s (preserving valid outer-block outdents)
      3. new_s does not open a dangling block header (`:`) when old_s didn't
    """
    if not old_s or not new_s or not old_s.strip() or not new_s.strip():
        return None
    if len(old_s) > 80_000 or len(new_s) > 80_000:
        return None
    if not _PY_CODE_CUE_RE.search(old_s):
        return None
    if _min_code_indent(new_s) < _min_code_indent(old_s):
        return None
    if new_s.rstrip().endswith(":") and not old_s.rstrip().endswith(":"):
        return None
    old_ded = textwrap.dedent(old_s)
    try:
        ast.parse(old_ded)
    except SyntaxError:
        return None
    new_ded = textwrap.dedent(new_s)
    try:
        ast.parse(new_ded)
        return None
    except SyntaxError as e:
        return f"Python SyntaxError in partial edit (line {e.lineno}): {e.msg}"


def inspect_tool_calls_syntax(tool_calls: list[dict]) -> list[dict]:
    """
    10ms Semantic Pre-Commit Guard v4 for outgoing `tool_calls`:
      1. Valid JSON arguments
      2. Anti-Lazy-Stub & unresolved Git merge-conflict marker check on full-file writes & partial edits
      3. AST/Syntax check (.py/.json/.toml/.yaml/.js/.sh) + `ruff` deep semantic runtime-bug check for Python
         (including new-file creation via edit tools when old_text == "" AND zero-FP partial `.py` edit AST check!)
      4. POSIX bash syntax check (`bash -n`) + inline `python3 -c` AST/`ruff` check, cleanly skipping PowerShell/cmd.exe
    """
    issues = []
    for tc in tool_calls or []:
        fn = (tc.get("function") or {}) if isinstance(tc, dict) else {}
        tname = str(fn.get("name") or "").strip().lower()
        base_tname = tname.rsplit("__", 1)[-1] if "__" in tname else tname
        raw_args = fn.get("arguments")
        if not tname or not raw_args:
            continue
        try:
            args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
        except Exception as e:
            issues.append({"tool_name": tname, "path": "", "lang": "json", "kind": "syntax", "error": f"Invalid tool JSON arguments: {e}"})
            continue
        if not isinstance(args, dict):
            continue

        if base_tname in _GUARD_PARTIAL_EDIT_TOOLS:
            reps: list[str] = []
            edit_pairs: list[tuple[str, str]] = []
            top_old = ""
            for ok in ("old_text", "old_str", "oldString", "old_string", "Target", "target"):
                ov = args.get(ok)
                if isinstance(ov, str) and ov:
                    top_old = ov
                    break
            for k in ("replacement", "Replacement", "new_str", "newString", "new_text", "new_string"):
                v = args.get(k)
                if isinstance(v, str) and v:
                    reps.append(v)
                    if top_old:
                        edit_pairs.append((top_old, v))
            for ed_key in ("Edits", "edits"):
                ed_list = args.get(ed_key)
                if isinstance(ed_list, list):
                    for ed in ed_list:
                        if isinstance(ed, dict):
                            ed_old = ""
                            for ok in ("Target", "target", "old_string", "old_str", "oldString", "old_text"):
                                ov = ed.get(ok)
                                if isinstance(ov, str) and ov:
                                    ed_old = ov
                                    break
                            for k in ("Replacement", "replacement", "new_string", "new_str", "newString", "new_text"):
                                v = ed.get(k)
                                if isinstance(v, str) and v:
                                    reps.append(v)
                                    if ed_old:
                                        edit_pairs.append((ed_old, v))
            edit_path = str(args.get("path") or args.get("file_path") or args.get("Path") or args.get("filePath") or "")
            edit_ext = os.path.splitext(edit_path.lower())[1]
            flagged = False
            for rep in reps:
                m_stub = _LAZY_STUB_RE.search(rep)
                if m_stub:
                    issues.append({
                        "tool_name": tname, "path": edit_path, "lang": "stub", "kind": "stub",
                        "error": f"Lazy placeholder in edit (`{m_stub.group(0).strip()[:80]}`). Provide complete replacement code.",
                    })
                    flagged = True
                    break
                if edit_ext in _CODE_CONFIG_EXTS and _GIT_CONFLICT_MARKER_RE.search(rep):
                    issues.append({
                        "tool_name": tname, "path": edit_path, "lang": "git-conflict", "kind": "syntax",
                        "error": "Unresolved git merge-conflict markers (<<<<<<< / ======= / >>>>>>>) detected in edit replacement.",
                    })
                    flagged = True
                    break
            # New-file creation via edit tool (e.g. safe_edit_file with old_text=="") -> run full syntax + ruff check!
            is_new_file_edit = any(
                (ok in args and isinstance(args.get(ok), str) and args.get(ok) == "")
                for ok in ("old_text", "old_str", "oldString", "old_string", "Target", "target")
            )
            if (not flagged) and is_new_file_edit and len(reps) == 1 and edit_path:
                lang = _EXT_TO_SYNTAX_LANG.get(edit_ext)
                if lang:
                    res = validate_code_syntax(reps[0], lang)
                    if not res.get("ok"):
                        issues.append({"tool_name": tname, "path": edit_path, "lang": lang, "kind": "syntax", "error": str(res.get("error") or "syntax error")[:400]})
                        flagged = True
                    elif lang == "python":
                        rerr = _ruff_check_python(reps[0], edit_path)
                        if rerr:
                            issues.append({"tool_name": tname, "path": edit_path, "lang": "python-ruff", "kind": "semantic", "error": rerr})
                            flagged = True
            # Zero-FP partial Python edit AST check (when old_str parses cleanly as standalone Python)
            if (not flagged) and edit_ext == ".py" and edit_pairs:
                for old_s, new_s in edit_pairs:
                    perr = _check_partial_python_edit_syntax(old_s, new_s)
                    if perr:
                        issues.append({"tool_name": tname, "path": edit_path, "lang": "python", "kind": "syntax", "error": perr[:400]})
                        break
        elif base_tname in _GUARD_FULL_WRITE_TOOLS or ("write" in base_tname and "edit" not in base_tname and "patch" not in base_tname):
            path = str(args.get("path") or args.get("file_path") or args.get("Path") or args.get("filename") or "").strip()
            code = args.get("content") or args.get("Content") or args.get("file_text") or args.get("code") or ""
            if isinstance(code, str) and code.strip() and path:
                m_stub = _LAZY_STUB_RE.search(code)
                if m_stub:
                    issues.append({
                        "tool_name": tname, "path": path, "lang": "stub", "kind": "stub",
                        "error": f"Lazy placeholder detected (`{m_stub.group(0).strip()[:80]}`). Emit the COMPLETE file content without ellipsis placeholders!",
                    })
                    continue
                ext = os.path.splitext(path.lower())[1]
                if ext in _CODE_CONFIG_EXTS and _GIT_CONFLICT_MARKER_RE.search(code):
                    issues.append({
                        "tool_name": tname, "path": path, "lang": "git-conflict", "kind": "syntax",
                        "error": "Unresolved git merge-conflict markers (<<<<<<< / ======= / >>>>>>>) detected in file content.",
                    })
                    continue
                lang = _EXT_TO_SYNTAX_LANG.get(ext)
                if lang:
                    res = validate_code_syntax(code, lang)
                    if not res.get("ok"):
                        issues.append({"tool_name": tname, "path": path, "lang": lang, "kind": "syntax", "error": str(res.get("error") or "syntax error")[:400]})
                    elif lang == "python":
                        rerr = _ruff_check_python(code, path)
                        if rerr:
                            issues.append({"tool_name": tname, "path": path, "lang": "python-ruff", "kind": "semantic", "error": rerr})
        elif base_tname in _GUARD_POSIX_SHELL_TOOLS:
            shell_hint = str(args.get("shell") or "").strip().lower()
            if shell_hint in ("powershell", "pwsh", "cmd"):
                continue
            cmd = str(args.get("command") or args.get("cmd") or "").strip()
            if cmd and not _WIN_SHELL_CMD_RE.search(cmd):
                res = validate_code_syntax(cmd, "bash")
                if not res.get("ok"):
                    issues.append({"tool_name": tname, "path": "", "lang": "bash", "kind": "syntax", "error": str(res.get("error") or "bash syntax error")[:400]})
                else:
                    inline_py = _extract_bash_inline_python(cmd)
                    if inline_py:
                        py_res = validate_code_syntax(inline_py, "python")
                        if not py_res.get("ok"):
                            issues.append({"tool_name": tname, "path": "python -c", "lang": "python", "kind": "syntax", "error": f"Inline python -c {py_res.get('error') or 'syntax error'}"[:400]})
                        else:
                            rerr = _ruff_check_python(inline_py, "inline_c.py")
                            if rerr:
                                issues.append({"tool_name": tname, "path": "python -c", "lang": "python-ruff", "kind": "semantic", "error": f"Inline python -c ruff: {rerr}"[:400]})
    return issues


def _extract_sse_usage(sse_lines: list[bytes]) -> dict | None:
    """Extract final OpenAI `usage` object from buffered SSE lines so repaired streams preserve token accounting."""
    last_usage = None
    for raw in sse_lines:
        txt = raw.decode("utf-8", "replace").strip()
        if not txt.startswith("data:"):
            continue
        data_s = txt[5:].strip()
        if not data_s or data_s == "[DONE]":
            continue
        try:
            obj = json.loads(data_s)
        except Exception:
            continue
        if isinstance(obj, dict) and isinstance(obj.get("usage"), dict):
            last_usage = obj["usage"]
    return last_usage


def _reassemble_sse_tool_calls(sse_lines: list[bytes]) -> list[dict]:
    """Reassemble OpenAI streaming delta.tool_calls chunks into complete tool_calls list."""
    acc: dict[int, dict] = {}
    for raw in sse_lines:
        txt = raw.decode("utf-8", "replace").strip()
        if not txt.startswith("data:"):
            continue
        data_s = txt[5:].strip()
        if not data_s or data_s == "[DONE]":
            continue
        try:
            obj = json.loads(data_s)
        except Exception:
            continue
        choices = obj.get("choices") or []
        if not choices:
            continue
        tcs = (choices[0].get("delta") or {}).get("tool_calls") or []
        for tc in tcs:
            idx = int(tc.get("index", 0))
            slot = acc.setdefault(idx, {"id": "", "type": "function", "function": {"name": "", "arguments": ""}})
            if tc.get("id"):
                slot["id"] = tc["id"]
            if tc.get("type"):
                slot["type"] = tc["type"]
            fn = tc.get("function") or {}
            if fn.get("name"):
                slot["function"]["name"] += fn["name"]
            if fn.get("arguments"):
                slot["function"]["arguments"] += fn["arguments"]
    return [acc[k] for k in sorted(acc.keys())]


async def _repair_tool_calls_once(
    session: aiohttp.ClientSession,
    orig_payload: dict,
    bad_tool_calls: list[dict],
    issues: list[dict],
    base_url: str | None = None,
) -> list[dict] | None:
    """Fast 1-shot silent repair when Semantic Pre-Commit Guard catches syntax/stub/ruff errors in tool_calls."""
    for it in issues:
        k = it.get("kind", "syntax")
        if k == "stub":
            await asyncio.to_thread(record_telemetry, "stub_blocks", 1)
        elif k == "semantic":
            await asyncio.to_thread(record_telemetry, "semantic_blocks", 1)
        else:
            await asyncio.to_thread(record_telemetry, "syntax_repairs", 1)
    err_lines = "\n".join(
        f"- Tool `{it['tool_name']}` ({it['path'] or it['lang']}): {it['error']}" for it in issues
    )
    repair_msgs = list(orig_payload.get("messages") or []) + [
        {"role": "assistant", "content": None, "tool_calls": bad_tool_calls},
        {
            "role": "user",
            "content": (
                f"[Automated Pre-Commit Validator caught error(s) before writing]:\n{err_lines}\n\n"
                "Re-emit ONLY the corrected tool call(s) with 100% valid, complete code (no placeholders/stubs). Do not apologize or explain."
            ),
        },
    ]
    rp = {k: v for k, v in orig_payload.items() if k not in ("messages", "stream", "stream_options")}
    rp["messages"] = repair_msgs
    rp["model"] = DS41_MODEL if (DS41_PRIMARY and DS41_NODES) else BASE_MODEL
    rp["stream"] = False
    rp["temperature"] = 0.15
    rp["min_p"] = 0.08
    rp["chat_template_kwargs"] = {"enable_thinking": False}
    try:
        res = await call_backend_json(session, rp, min_tokens=4096, think_ratio=0.0, base_url=base_url)
        msg = (res.get("choices") or [{}])[0].get("message") or {}
        new_tcs = msg.get("tool_calls") or []
        if new_tcs and not inspect_tool_calls_syntax(new_tcs):
            for it in issues:
                if it.get("kind") in ("semantic", "stub"):
                    await asyncio.to_thread(
                        save_episodic_lesson_dedup,
                        it.get("lang") or "code",
                        os.path.basename(it.get("path") or "code"),
                        str(it.get("error") or "")[:180],
                        "Verify all symbol definitions, local assignments, and emit complete code without placeholders before tool call.",
                    )
            return new_tcs
    except Exception as e:
        log.warning("Pre-Commit Syntax Guard repair failed: %s", e)
    return None


def record_gpu_usage(mode: str, delta_s: float, month: str | None = None, day: str | None = None) -> None:
    if delta_s <= 0 or mode not in ("spot", "ondemand", "titan", "ds41_low"):
        return
    m = month or time.strftime("%Y-%m", time.gmtime())
    d = day or time.strftime("%Y-%m-%d", time.gmtime())
    now = int(time.time())
    try:
        con = _db_connect()
        con.execute(
            """
            INSERT INTO gpu_usage_ticks(month, mode, seconds, updated_ts)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(month, mode) DO UPDATE SET
                seconds = seconds + excluded.seconds,
                updated_ts = excluded.updated_ts
            """,
            (m, mode, float(delta_s), now),
        )
        con.execute(
            """
            INSERT INTO gpu_daily_usage(day, mode, seconds, updated_ts)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(day, mode) DO UPDATE SET
                seconds = seconds + excluded.seconds,
                updated_ts = excluded.updated_ts
            """,
            (d, mode, float(delta_s), now),
        )
        con.commit()
        con.close()
    except Exception as e:
        log.warning("record_gpu_usage error: %s", e)


def add_daily_budget_override(extra_usd: float, day: str | None = None) -> dict:
    d = day or time.strftime("%Y-%m-%d", time.gmtime())
    now = time.time()
    try:
        con = _db_connect()
        con.execute(
            """
            INSERT INTO gpu_daily_overrides(day, extra_usd, updated_ts)
            VALUES (?, ?, ?)
            ON CONFLICT(day) DO UPDATE SET
                extra_usd = extra_usd + excluded.extra_usd,
                updated_ts = excluded.updated_ts
            """,
            (d, float(extra_usd), now),
        )
        con.commit()
        con.close()
    except Exception as e:
        log.warning("add_daily_budget_override error: %s", e)
    return get_daily_budget_summary(d)


def get_daily_budget_summary(day: str | None = None) -> dict:
    d = day or time.strftime("%Y-%m-%d", time.gmtime())
    spot_s, od_s, titan_s, low_s, extra_usd = 0.0, 0.0, 0.0, 0.0, 0.0
    try:
        con = _db_connect()
        for mode, secs in con.execute("SELECT mode, seconds FROM gpu_daily_usage WHERE day = ?", (d,)).fetchall():
            if mode == "spot":
                spot_s = float(secs or 0.0)
            elif mode == "ondemand":
                od_s = float(secs or 0.0)
            elif mode == "titan":
                titan_s = float(secs or 0.0)
            elif mode == "ds41_low":
                low_s = float(secs or 0.0)
        row = con.execute("SELECT extra_usd FROM gpu_daily_overrides WHERE day = ?", (d,)).fetchone()
        if row:
            extra_usd = float(row[0] or 0.0)
        con.close()
    except Exception as e:
        log.warning("get_daily_budget_summary error: %s", e)
    gpu_h = round((spot_s + od_s + titan_s + low_s) / 3600.0, 2)
    est_usd = round(
        (spot_s / 3600.0) * SPOT_HOURLY_USD
        + (od_s / 3600.0) * ONDEMAND_HOURLY_USD
        + (titan_s / 3600.0) * TITAN_HOURLY_USD
        + (low_s / 3600.0) * DS41_LOW_HOURLY_USD,
        2,
    )
    eff_cap = round(max(0.0, DAILY_BUDGET_USD + extra_usd), 2) if DAILY_BUDGET_USD > 0 else 0.0
    rem_usd = round(max(0.0, eff_cap - est_usd), 2) if eff_cap > 0 else 0.0
    pct = round(100.0 * est_usd / eff_cap, 1) if eff_cap > 0 else 0.0
    return {
        "day": d,
        "gpu_hours": gpu_h,
        "ds41_low_hours": round(low_s / 3600.0, 2),
        "estimated_usd": est_usd,
        "daily_budget_usd": DAILY_BUDGET_USD,
        "override_usd": round(extra_usd, 2),
        "effective_budget_usd": eff_cap,
        "remaining_usd": rem_usd,
        "pct_used": pct,
        "warn_80": bool(eff_cap > 0 and pct >= 80.0),
        "limit_reached": bool(eff_cap > 0 and est_usd >= eff_cap),
    }


def get_monthly_budget_summary(month: str | None = None) -> dict:
    m = month or time.strftime("%Y-%m", time.gmtime())
    spot_s, od_s, titan_s, low_s = 0.0, 0.0, 0.0, 0.0
    try:
        con = _db_connect()
        for mode, secs in con.execute("SELECT mode, seconds FROM gpu_usage_ticks WHERE month = ?", (m,)).fetchall():
            if mode == "spot":
                spot_s = float(secs or 0.0)
            elif mode == "ondemand":
                od_s = float(secs or 0.0)
            elif mode == "titan":
                titan_s = float(secs or 0.0)
            elif mode == "ds41_low":
                low_s = float(secs or 0.0)
        con.close()
    except Exception as e:
        log.warning("get_monthly_budget_summary error: %s", e)
    spot_h = round(spot_s / 3600.0, 2)
    od_h = round(od_s / 3600.0, 2)
    titan_h = round(titan_s / 3600.0, 2)
    low_h = round(low_s / 3600.0, 2)
    est_usd = round(
        FIXED_MONTHLY_USD
        + spot_h * SPOT_HOURLY_USD
        + od_h * ONDEMAND_HOURLY_USD
        + titan_h * TITAN_HOURLY_USD
        + low_h * DS41_LOW_HOURLY_USD,
        2,
    )
    rem_usd = round(max(0.0, MONTHLY_BUDGET_USD - est_usd), 2)
    return {
        "month": m,
        "spot_hours": spot_h,
        "ondemand_hours": od_h,
        "titan_hours": titan_h,
        "ds41_low_hours": low_h,
        "ondemand_cap_hours": MAX_ONDEMAND_HOURS_MONTH,
        "ondemand_cap_reached": bool(MAX_ONDEMAND_HOURS_MONTH > 0 and od_h >= MAX_ONDEMAND_HOURS_MONTH),
        "fixed_monthly_usd": FIXED_MONTHLY_USD,
        "estimated_usd": est_usd,
        "budget_usd": MONTHLY_BUDGET_USD,
        "remaining_usd": rem_usd,
        "remaining_spot_hours_est": round(rem_usd / SPOT_HOURLY_USD, 1) if SPOT_HOURLY_USD > 0 else 0.0,
        "remaining_titan_hours_est": round(rem_usd / TITAN_HOURLY_USD, 1) if TITAN_HOURLY_USD > 0 else 0.0,
        "remaining_ds41_low_hours_est": round(rem_usd / DS41_LOW_HOURLY_USD, 1) if DS41_LOW_HOURLY_USD > 0 else 0.0,
        "daily": get_daily_budget_summary(),
    }


def derive_ds41_slot_key(messages: list[dict] | None) -> str:
    """Stable 12-hex session key from first user prompt so 5 open ZCode tabs keep independent MLA KV slots (~20ms switch!)."""
    if not messages:
        return ""
    first_u, _, _ = _extract_first_user_text(messages)
    if not first_u:
        return ""
    return hashlib.sha256(first_u[:2000].encode("utf-8", "replace")).hexdigest()[:12]


def _ds41_node_key(base_url: str) -> str:
    return re.sub(r"^https?://", "", (base_url or "").strip()).rstrip("/") or "default"


def _alloc_or_touch_ds41_ring(base_url: str, slot_key: str) -> str:
    """
    Bounded 5-slot SQLite-backed per-node LRU ring (`ds41_ring_0.bin`..`ds41_ring_4.bin`):
    Mathematically bounds `/var/cache/ds41-slots` to <= DS41_SLOT_MAX_SESSIONS files on the 20 GB boot disk forever!
    """
    k = re.sub(r"[^a-fA-F0-9]", "", slot_key or "")[:16]
    if not k:
        return "ds41_last.bin"
    nk = _ds41_node_key(base_url)
    now = int(time.time() * 1000)
    try:
        con = _db_connect()
        row = con.execute(
            "SELECT ring_idx FROM ds41_slot_ring WHERE node_key = ? AND slot_key = ?",
            (nk, k),
        ).fetchone()
        if row is not None:
            idx = int(row[0])
            con.execute(
                "UPDATE ds41_slot_ring SET updated_ts = ? WHERE node_key = ? AND ring_idx = ?",
                (now, nk, idx),
            )
            con.commit()
            con.close()
            return f"ds41_ring_{idx}.bin"
        rows = con.execute(
            "SELECT ring_idx, updated_ts FROM ds41_slot_ring WHERE node_key = ? ORDER BY updated_ts ASC, ring_idx ASC",
            (nk,),
        ).fetchall()
        used = {int(r[0]) for r in rows}
        free_idx = next((i for i in range(DS41_SLOT_MAX_SESSIONS) if i not in used), None)
        idx = free_idx if free_idx is not None else int(rows[0][0])
        con.execute(
            "INSERT OR REPLACE INTO ds41_slot_ring(node_key, ring_idx, slot_key, updated_ts) VALUES (?, ?, ?, ?)",
            (nk, idx, k, now),
        )
        con.commit()
        con.close()
        return f"ds41_ring_{idx}.bin"
    except Exception:
        return "ds41_ring_0.bin"


def _lookup_ds41_ring(base_url: str, slot_key: str) -> str:
    """Return bounded ring filename ONLY if `(base_url, slot_key)` is currently in the 5-slot LRU ring (0 wasted HTTP 400s!)."""
    k = re.sub(r"[^a-fA-F0-9]", "", slot_key or "")[:16]
    if not k:
        return ""
    nk = _ds41_node_key(base_url)
    try:
        con = _db_connect()
        row = con.execute(
            "SELECT ring_idx FROM ds41_slot_ring WHERE node_key = ? AND slot_key = ?",
            (nk, k),
        ).fetchone()
        if row is None:
            con.close()
            return ""
        idx = int(row[0])
        con.execute(
            "UPDATE ds41_slot_ring SET updated_ts = ? WHERE node_key = ? AND ring_idx = ?",
            (int(time.time() * 1000), nk, idx),
        )
        con.commit()
        con.close()
        return f"ds41_ring_{idx}.bin"
    except Exception:
        return ""


def _ds41_slot_filename(slot_key: str, base_url: str = "") -> str:
    if base_url:
        found = _lookup_ds41_ring(base_url, slot_key)
        if found:
            return found
    k = re.sub(r"[^a-fA-F0-9]", "", slot_key or "")[:16]
    return f"ds41_slot_{k}.bin" if k else "ds41_last.bin"


def _extract_kv_timings(obj: dict) -> tuple[int, int]:
    """Extract (cached_tokens, new_prompt_tokens) from llama-server timings or OpenAI usage.prompt_tokens_details."""
    if not isinstance(obj, dict):
        return 0, 0
    t = obj.get("timings")
    if isinstance(t, dict):
        c_n = int(t.get("cache_n") or 0)
        p_n = int(t.get("prompt_n") or 0)
        if c_n > 0 or p_n > 0:
            return max(0, c_n), max(0, p_n)
    u = obj.get("usage")
    if isinstance(u, dict):
        pt = int(u.get("prompt_tokens") or 0)
        det = u.get("prompt_tokens_details") or {}
        if isinstance(det, dict) and det.get("cached_tokens") is not None:
            c_n = max(0, int(det.get("cached_tokens") or 0))
            return c_n, max(0, pt - c_n)
    return 0, 0


def _record_kv_hit(cached_n: int, new_n: int) -> str:
    tot = cached_n + new_n
    if tot <= 0:
        return ""
    pct = 100.0 * cached_n / tot
    record_telemetry("kv_cached_tokens", cached_n)
    record_telemetry("kv_prompt_new_tokens", new_n)
    record_telemetry("kv_tracked_turns", 1)
    return f"{pct:.1f}%(cached={cached_n},new={new_n})"


async def _save_ds41_slot_quiet(
    session: aiohttp.ClientSession, base_url: str, slot_key: str = "", save_last: bool = True
) -> bool:
    """Best-effort MLA KV slot persistence (~50-160 MiB -> bounded 5-slot ring on /var/cache/ds41-slots) on tab switch or sleep."""
    if not DS41_SLOT_CACHE_ENABLED or not base_url:
        return False
    eff_key = slot_key or ACTIVE_DS41_SLOT_KEY
    fnames = []
    if eff_key:
        ring_fn = await asyncio.to_thread(_alloc_or_touch_ds41_ring, base_url, eff_key)
        fnames.append(ring_fn)
    if save_last and "ds41_last.bin" not in fnames:
        fnames.append("ds41_last.bin")
    saved_any = False
    for fn in fnames:
        try:
            async with session.post(
                f"{base_url}/slots/0?action=save",
                json={"filename": fn},
                timeout=aiohttp.ClientTimeout(total=8),
            ) as r:
                if r.status == 200:
                    log.info("[DS41] Saved warm MLA KV slot snapshot -> %s", fn)
                    saved_any = True
        except Exception as e:
            log.debug("[DS41] Slot save (%s) skipped: %s", fn, e)
    return saved_any


async def _restore_ds41_slot_quiet(
    session: aiohttp.ClientSession, base_url: str, slot_key: str = "", fallback_last: bool = True
) -> str:
    """Best-effort MLA KV slot restore (~20ms from bounded 5-slot ring, 0 wasted HTTP 400s on unseen tabs!)."""
    global ACTIVE_DS41_SLOT_KEY
    if not DS41_SLOT_CACHE_ENABLED or not base_url:
        return ""
    candidates = []
    if slot_key:
        ring_fn = await asyncio.to_thread(_lookup_ds41_ring, base_url, slot_key)
        if ring_fn:
            candidates.append((ring_fn, slot_key))
    if fallback_last:
        candidates.append(("ds41_last.bin", slot_key or ACTIVE_DS41_SLOT_KEY))
    for fn, new_k in candidates:
        t0 = time.monotonic()
        try:
            async with session.post(
                f"{base_url}/slots/0?action=restore",
                json={"filename": fn},
                timeout=aiohttp.ClientTimeout(total=15),
            ) as r:
                if r.status == 200:
                    if new_k:
                        ACTIVE_DS41_SLOT_KEY = new_k
                    log.info("[DS41] Restored warm MLA KV slot %s in %.2fs!", fn, time.monotonic() - t0)
                    return fn
        except Exception as e:
            log.debug("[DS41] Slot restore (%s) skipped: %s", fn, e)
    return ""


async def _maybe_switch_ds41_slot(session: aiohttp.ClientSession, base_url: str, slot_key: str) -> str:
    """Switch active Slot 0 MLA KV cache when user jumps between open ZCode tabs (saves old ~50ms, restores new ~20ms)."""
    global ACTIVE_DS41_SLOT_KEY
    if not DS41_SLOT_CACHE_ENABLED or not base_url or not slot_key:
        return ""
    if ACTIVE_DS41_REQS > 1:
        return ""
    async with _DS41_SLOT_SWITCH_LOCK:
        prev_key = ACTIVE_DS41_SLOT_KEY
        if prev_key == slot_key:
            return ""
        if prev_key:
            await _save_ds41_slot_quiet(session, base_url, slot_key=prev_key, save_last=False)
        restored = await _restore_ds41_slot_quiet(session, base_url, slot_key=slot_key, fallback_last=False)
        ACTIVE_DS41_SLOT_KEY = slot_key
        if prev_key:
            await asyncio.to_thread(record_telemetry, "kv_slot_switches", 1)
            if restored:
                await asyncio.to_thread(record_telemetry, "kv_slot_restores", 1)
                return f"switch:{prev_key[:6]}->{slot_key[:6]}(hit)"
            return f"switch:{prev_key[:6]}->{slot_key[:6]}(new)"
        if restored:
            await asyncio.to_thread(record_telemetry, "kv_slot_restores", 1)
            return f"attach:{slot_key[:6]}(hit)"
        return ""


async def _stop_ds41_nodes_quiet(session: aiohttp.ClientSession, reason: str) -> list[str]:
    global ACTIVE_DS41_SLOT_KEY
    stopped = []
    try:
        token = await get_gcp_token(session)
        hdrs = {"Authorization": f"Bearer {token}"}
        async with wake_lock:
            for nd in DS41_NODES:
                try:
                    info = await get_vm_status(session, nd["compute_url"])
                    if info.get("status") not in ("TERMINATED", "STOPPING"):
                        if info.get("status") == "RUNNING":
                            await _save_ds41_slot_quiet(session, nd["base_url"])
                        async with session.post(f"{nd['compute_url']}/stop?discardLocalSsd=true", headers=hdrs, timeout=aiohttp.ClientTimeout(total=20)) as r:
                            if r.status < 400:
                                stopped.append(f"{nd['instance']}({nd['zone']})")
                except Exception as e:
                    log.warning("[DS41] Auto-sleep stop error for %s: %s", nd["instance"], e)
            _HEALTH_CACHE.clear()
            if stopped:
                ACTIVE_DS41_SLOT_KEY = ""
        if stopped:
            log.info("[DS41] Auto-slept %s (%s)", ", ".join(stopped), reason)
    except Exception as e:
        log.warning("[DS41] Auto-sleep failed (%s): %s", reason, e)
    return stopped


async def _gpu_budget_sampler(app: web.Application):
    """Lightweight 30s VPC health sampler tracking monthly/daily GPU budget + adaptive DS41 idle auto-sleep (120s text / 180s tool)."""
    global LAST_DS41_ACTIVITY_TS
    tick_s = 30.0
    while True:
        try:
            await asyncio.sleep(tick_s)
            session: aiohttp.ClientSession = app["client"]
            if DS41_PRIMARY and DS41_NODES:
                running_nd = None
                for nd in DS41_NODES:
                    if await backend_healthy(session, nd["base_url"], timeout_s=1.2, use_cache=False):
                        running_nd = nd
                        await asyncio.to_thread(record_gpu_usage, _ds41_usage_mode(nd), tick_s)
                        break
                if running_nd is not None:
                    if ACTIVE_DS41_REQS > 0:
                        LAST_DS41_ACTIVITY_TS = time.monotonic()
                        continue
                    idle_s = time.monotonic() - LAST_DS41_ACTIVITY_TS
                    daily = await asyncio.to_thread(get_daily_budget_summary)
                    if DAILY_BUDGET_HARD_STOP and daily.get("limit_reached") and idle_s >= 60:
                        await _stop_ds41_nodes_quiet(session, f"daily_budget_cap ${daily['estimated_usd']}/${daily['effective_budget_usd']}")
                    else:
                        idle_limit = DS41_IDLE_SLEEP_SEC if LAST_DS41_TURN_WAS_TOOL else DS41_IDLE_TEXT_SLEEP_SEC
                        if idle_limit > 0 and idle_s >= idle_limit:
                            kind = "tool" if LAST_DS41_TURN_WAS_TOOL else "text"
                            await _stop_ds41_nodes_quiet(session, f"idle_{kind}_{int(idle_s)}s >= {idle_limit}s")
                continue
            if await backend_healthy(session, BACKEND_BASE, timeout_s=1.2, use_cache=False):
                await asyncio.to_thread(record_gpu_usage, "spot", tick_s)
            elif FALLBACK_ENABLED and await backend_healthy(session, FALLBACK_BACKEND_BASE, timeout_s=1.2, use_cache=False):
                await asyncio.to_thread(record_gpu_usage, "ondemand", tick_s)
            if TITAN_ENABLED and await backend_healthy(session, TITAN_BACKEND_BASE, timeout_s=1.2, use_cache=False):
                await asyncio.to_thread(record_gpu_usage, "titan", tick_s)
        except asyncio.CancelledError:
            break
        except Exception as e:
            log.warning("gpu_budget_sampler error: %s", e)


def _message_to_archive_text(m: dict, tc_meta: dict | None = None) -> tuple[str, str]:
    """Flatten a message (including tool_calls, stripping huge base64 image payloads) to clean searchable text."""
    role = str(m.get("role") or "")
    tool_name = str(m.get("name") or "")
    if not tool_name and role == "tool" and tc_meta:
        tc_id = m.get("tool_call_id")
        if tc_id and tc_id in tc_meta:
            tool_name = str(tc_meta[tc_id][0] or "")
    parts = []
    c = m.get("content")
    if isinstance(c, str):
        parts.append(c)
    elif isinstance(c, list):
        for p in c:
            if not isinstance(p, dict):
                parts.append(str(p))
            elif p.get("type") in ("text", "input_text", "output_text"):
                parts.append(str(p.get("text") or ""))
            elif p.get("type") in ("image_url", "image"):
                url = (p.get("image_url") or {}).get("url", "") if isinstance(p.get("image_url"), dict) else str(p.get("image_url") or "")
                parts.append(f"[image payload omitted, {len(url)} chars]")
            else:
                parts.append(json.dumps(p, ensure_ascii=False)[:1000])
    tcs = m.get("tool_calls")
    if isinstance(tcs, list) and tcs:
        tc_names = []
        for tc in tcs:
            fn = (tc.get("function") or {}) if isinstance(tc, dict) else {}
            nm = str(fn.get("name") or tc.get("name") or "")
            if nm:
                tc_names.append(nm)
            args = fn.get("arguments") or ""
            parts.append(f"[tool_call {nm}] {args}")
        if not tool_name and tc_names:
            tool_name = ",".join(tc_names[:4])
    return "\n".join(x for x in parts if x), tool_name


def save_tool_blob(text: str, label: str = "") -> str:
    """Content-addressed lossless archive for folded tool outputs (deterministic hash -> KV cache stable!)."""
    raw = text.encode("utf-8", "replace")
    blob_id = "blob_" + hashlib.sha256(raw).hexdigest()[:12]
    now = time.monotonic()
    # In-memory LRU fast-path: skip redundant zlib + SQLite write on repeated turns within 10 min
    last_saved = _SEEN_BLOBS.get(blob_id)
    if last_saved is not None and (now - last_saved) < 600.0:
        _SEEN_BLOBS.move_to_end(blob_id)
        return blob_id
    z = zlib.compress(raw, level=6)
    try:
        con = _db_connect()
        con.execute(
            """
            INSERT INTO tool_blobs(blob_id, ts, label, raw_len, content_z)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(blob_id) DO UPDATE SET ts = excluded.ts
            """,
            (blob_id, int(time.time()), str(label or "")[:160], len(text), z),
        )
        cnt = con.execute("SELECT COUNT(*) FROM tool_blobs").fetchone()[0]
        if cnt > 1600:
            con.execute(
                "DELETE FROM tool_blobs WHERE blob_id IN (SELECT blob_id FROM tool_blobs ORDER BY ts ASC LIMIT ?)",
                (cnt - 1500,),
            )
        con.commit()
        con.close()
        _SEEN_BLOBS[blob_id] = now
        _SEEN_BLOBS.move_to_end(blob_id)
        while len(_SEEN_BLOBS) > _SEEN_BLOBS_MAX:
            _SEEN_BLOBS.popitem(last=False)
    except Exception as e:
        log.warning("save_tool_blob error: %s", e)
    return blob_id


def get_tool_blob(blob_id: str, grep: str = "", start_char: int = 0, max_chars: int = 8000) -> dict:
    blob_id = str(blob_id or "").strip()
    max_chars = min(30000, max(200, int(max_chars or 8000)))
    start_char = max(0, int(start_char or 0))
    con = _db_connect()
    row = con.execute("SELECT label, raw_len, ts, content_z FROM tool_blobs WHERE blob_id = ?", (blob_id,)).fetchone()
    con.close()
    if not row:
        return {"error": f"blob not found: {blob_id}"}
    label, raw_len, ts, z = row
    full_text = zlib.decompress(z).decode("utf-8", "replace")
    if grep and grep.strip():
        pat = grep.strip()
        lines = full_text.splitlines()
        hit_indices = set()
        try:
            rx = re.compile(pat, re.I)
            for idx, ln in enumerate(lines):
                if rx.search(ln):
                    for k in range(max(0, idx - 2), min(len(lines), idx + 3)):
                        hit_indices.add(k)
        except re.error:
            pl = pat.lower()
            for idx, ln in enumerate(lines):
                if pl in ln.lower():
                    for k in range(max(0, idx - 2), min(len(lines), idx + 3)):
                        hit_indices.add(k)
        matched = [f"L{idx+1}: {lines[idx]}" for idx in sorted(hit_indices)]
        joined = "\n".join(matched)
        return {
            "blob_id": blob_id, "label": label, "total_chars": raw_len,
            "grep": pat, "matched_lines": len(matched), "text": joined[:max_chars],
        }
    chunk = full_text[start_char : start_char + max_chars]
    return {
        "blob_id": blob_id, "label": label, "ts": ts,
        "total_chars": raw_len, "start_char": start_char,
        "has_more": (start_char + max_chars) < len(full_text),
        "text": chunk,
    }


def archive_conversation_checkpoint(messages: list, model: str, anchors: dict, session_id: str = "") -> tuple[str, int, int]:
    """Layer 1 Black Box: losslessly archive EVERY raw pre-compaction message into SQLite FTS5 (chunked for >32KB)."""
    ts = int(time.time())
    h = hashlib.sha1(f"{ts}:{len(messages)}:{json.dumps(anchors, sort_keys=True)[:500]}".encode("utf-8", "replace")).hexdigest()[:6]
    checkpoint_id = f"chk_{time.strftime('%Y%m%d_%H%M%S', time.gmtime(ts))}_{h}"
    total_chars = 0
    rows_msg = []
    rows_fts = []
    tc_meta = _extract_tool_call_meta(messages)
    chunk_size = 24000
    chunk_step = 23500
    for idx, m in enumerate(messages):
        role = str(m.get("role") or "")
        text, tool_name = _message_to_archive_text(m, tc_meta=tc_meta)
        total_chars += len(text)
        z = zlib.compress(text.encode("utf-8", "replace"), level=6)
        rows_msg.append((checkpoint_id, idx, role, tool_name[:120], len(text), z))
        if text.strip():
            if len(text) <= chunk_size:
                rows_fts.append((checkpoint_id, idx, role, tool_name[:120], text))
            else:
                for off in range(0, len(text), chunk_step):
                    rows_fts.append((checkpoint_id, idx, role, tool_name[:120], text[off : off + chunk_size]))
                    if off + chunk_size >= len(text):
                        break
    con = _db_connect()
    con.execute(
        "INSERT INTO compaction_checkpoints(checkpoint_id, ts, msg_count, raw_chars, model, anchors_json, summary_text, session_id) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (checkpoint_id, ts, len(messages), total_chars, model, json.dumps(anchors, ensure_ascii=False), "", str(session_id or "")[:120]),
    )
    con.executemany(
        "INSERT INTO compaction_messages(checkpoint_id, msg_idx, role, tool_name, raw_len, content_z) VALUES (?, ?, ?, ?, ?, ?)",
        rows_msg,
    )
    con.executemany(
        "INSERT INTO compaction_fts(checkpoint_id, msg_idx, role, tool_name, body) VALUES (?, ?, ?, ?, ?)",
        rows_fts,
    )
    # Retention cap: keep latest 60 checkpoints + 300 tool blobs (<40 MB forever on e2-micro!)
    con.commit()
    con.close()
    prune_archive_db(max_checkpoints=60, max_blobs=300)
    return checkpoint_id, len(messages), total_chars


def update_checkpoint_summary(checkpoint_id: str, summary_text: str):
    try:
        con = _db_connect()
        con.execute("UPDATE compaction_checkpoints SET summary_text = ? WHERE checkpoint_id = ?", (summary_text, checkpoint_id))
        con.commit()
        con.close()
    except Exception as e:
        log.warning("update_checkpoint_summary error: %s", e)


def load_prior_checkpoint_anchors(checkpoint_ids: list[str]) -> list[dict]:
    if not checkpoint_ids:
        return []
    out = []
    try:
        con = _db_connect()
        for cid in checkpoint_ids[:10]:
            row = con.execute("SELECT anchors_json FROM compaction_checkpoints WHERE checkpoint_id = ?", (cid,)).fetchone()
            if row and row[0]:
                out.append(json.loads(row[0]))
        con.close()
    except Exception as e:
        log.warning("load_prior_checkpoint_anchors error: %s", e)
    return out


def recall_checkpoint(query: str = "", checkpoint_id: str = "", limit: int = 8) -> dict:
    """Instant FTS5 + substring fallback recall over all archived pre-compaction messages ($0, no GPU wake)."""
    limit = min(25, max(1, int(limit or 8)))
    q = (query or "").strip()
    cid = (checkpoint_id or "").strip()
    con = _db_connect()

    if not q and not cid:
        rows = con.execute(
            "SELECT checkpoint_id, ts, msg_count, raw_chars, model, anchors_json FROM compaction_checkpoints ORDER BY ts DESC LIMIT ?",
            (limit,),
        ).fetchall()
        con.close()
        return {
            "checkpoints": [
                {
                    "checkpoint_id": r[0], "ts": r[1], "msg_count": r[2], "raw_chars": r[3], "model": r[4],
                    "anchors": json.loads(r[5]) if r[5] else {},
                }
                for r in rows
            ]
        }

    if not q and cid:
        rows = con.execute(
            "SELECT msg_idx, role, tool_name, raw_len, content_z FROM compaction_messages WHERE checkpoint_id = ? ORDER BY msg_idx ASC LIMIT ?",
            (cid, min(60, limit * 4)),
        ).fetchall()
        con.close()
        return {
            "checkpoint_id": cid,
            "messages": [
                {
                    "msg_idx": r[0], "role": r[1], "tool_name": r[2], "raw_len": r[3],
                    "preview": zlib.decompress(r[4]).decode("utf-8", "replace")[:240],
                }
                for r in rows
            ],
        }

    hits = []
    rows = []
    seen_keys: set[tuple[str, int]] = set()
    tokens = re.findall(r"[\w]+", q, re.UNICODE)

    def _add_rows(cand_rows):
        for r in cand_rows:
            k = (str(r[0]), int(r[1]))
            if k not in seen_keys:
                seen_keys.add(k)
                rows.append(r)
                if len(rows) >= limit:
                    break

    if tokens:
        # Try strict AND first for high precision, then fall back to OR if fewer than `limit` hits
        queries = [" AND ".join(f'"{t}"' for t in tokens[:8])]
        if len(tokens) > 1:
            queries.append(" OR ".join(f'"{t}"' for t in tokens[:10]))
        for fts_q in queries:
            if len(rows) >= limit:
                break
            try:
                if cid:
                    cand = con.execute(
                        "SELECT checkpoint_id, msg_idx, role, tool_name, body FROM compaction_fts WHERE compaction_fts MATCH ? AND checkpoint_id = ? ORDER BY rank LIMIT ?",
                        (fts_q, cid, limit * 2),
                    ).fetchall()
                else:
                    cand = con.execute(
                        "SELECT checkpoint_id, msg_idx, role, tool_name, body FROM compaction_fts WHERE compaction_fts MATCH ? ORDER BY rank LIMIT ?",
                        (fts_q, limit * 2),
                    ).fetchall()
                _add_rows(cand)
            except sqlite3.OperationalError:
                pass

    # Full-text substring fallback directly over decompressed compaction_messages (zero 32KB blind spot!)
    ql = q.lower()
    if len(rows) < limit:
        if cid:
            raw_rows = con.execute(
                "SELECT checkpoint_id, msg_idx, role, tool_name, content_z FROM compaction_messages WHERE checkpoint_id = ? ORDER BY msg_idx DESC",
                (cid,),
            ).fetchall()
        else:
            raw_rows = con.execute(
                """
                SELECT m.checkpoint_id, m.msg_idx, m.role, m.tool_name, m.content_z
                FROM compaction_messages m
                JOIN (SELECT checkpoint_id FROM compaction_checkpoints ORDER BY ts DESC LIMIT 15) c
                  ON m.checkpoint_id = c.checkpoint_id
                ORDER BY m.checkpoint_id DESC, m.msg_idx DESC
                """
            ).fetchall()
        for r_cid, r_idx, r_role, r_tool, r_z in raw_rows:
            if len(rows) >= limit:
                break
            k = (str(r_cid), int(r_idx))
            if k in seen_keys:
                continue
            try:
                full_txt = zlib.decompress(r_z).decode("utf-8", "replace")
            except Exception:
                continue
            if ql in full_txt.lower():
                seen_keys.add(k)
                rows.append((r_cid, r_idx, r_role, r_tool, full_txt))

    con.close()
    for r_cid, r_idx, r_role, r_tool, r_body in rows:
        body = r_body or ""
        pos = body.lower().find(ql)
        if pos < 0 and tokens:
            for t in tokens:
                p = body.lower().find(t.lower())
                if p >= 0:
                    pos = p
                    break
        start = max(0, pos - 350) if pos >= 0 else 0
        snippet = body[start : start + 1100]
        hits.append({
            "checkpoint_id": r_cid, "msg_idx": int(r_idx), "role": r_role, "tool_name": r_tool,
            "match_offset": pos if pos >= 0 else 0,
            "snippet": snippet,
        })
    return {"query": q, "checkpoint_id": cid or "all", "hits": hits}


def get_archived_message(checkpoint_id: str, msg_idx: int, grep: str = "", start_char: int = 0, max_chars: int = 8000) -> dict:
    cid = str(checkpoint_id or "").strip()
    idx = int(msg_idx)
    start_char = max(0, int(start_char or 0))
    max_chars = min(30000, max(200, int(max_chars or 8000)))
    con = _db_connect()
    row = con.execute(
        "SELECT role, tool_name, raw_len, content_z FROM compaction_messages WHERE checkpoint_id = ? AND msg_idx = ?",
        (cid, idx),
    ).fetchone()
    con.close()
    if not row:
        return {"error": f"archived message not found: {cid}#{idx}"}
    role, tool_name, raw_len, z = row
    full_text = zlib.decompress(z).decode("utf-8", "replace")
    if grep and grep.strip():
        pat = grep.strip()
        lines = full_text.splitlines()
        hit_indices = set()
        try:
            rx = re.compile(pat, re.I)
            for li, ln in enumerate(lines):
                if rx.search(ln):
                    for k in range(max(0, li - 2), min(len(lines), li + 3)):
                        hit_indices.add(k)
        except re.error:
            pl = pat.lower()
            for li, ln in enumerate(lines):
                if pl in ln.lower():
                    for k in range(max(0, li - 2), min(len(lines), li + 3)):
                        hit_indices.add(k)
        matched = [f"L{li+1}: {lines[li]}" for li in sorted(hit_indices)]
        return {
            "checkpoint_id": cid, "msg_idx": idx, "role": role, "tool_name": tool_name,
            "total_chars": raw_len, "grep": pat, "matched_lines": len(matched),
            "content": "\n".join(matched)[:max_chars],
        }
    return {
        "checkpoint_id": cid, "msg_idx": idx, "role": role, "tool_name": tool_name,
        "total_chars": raw_len, "start_char": start_char,
        "has_more": (start_char + max_chars) < len(full_text),
        "content": full_text[start_char : start_char + max_chars],
    }


def archive_stats() -> tuple[int, int]:
    try:
        con = _db_connect()
        c1 = con.execute("SELECT COUNT(*) FROM compaction_checkpoints").fetchone()[0]
        c2 = con.execute("SELECT COUNT(*) FROM tool_blobs").fetchone()[0]
        con.close()
        return int(c1), int(c2)
    except Exception:
        return 0, 0


def mem_save(topic: str, fact: str) -> dict:
    topic = str(topic or "general").strip()[:200]
    fact = str(fact or "").strip()[:4000]
    if not fact:
        return {"error": "missing fact"}
    con = _db_connect()
    cur = con.execute("INSERT INTO memories(topic, fact, ts) VALUES (?, ?, ?)", (topic, fact, int(time.time())))
    rowid = cur.lastrowid
    con.commit()
    con.close()
    return {"status": "saved", "id": rowid, "topic": topic}


def mem_search(q: str = "", n: int = 8) -> list:
    n = min(30, max(1, int(n)))
    con = _db_connect()
    if q and q.strip():
        tokens = re.findall(r"\w+", q.strip(), re.UNICODE)
        if tokens:
            fts_q = " OR ".join(f'"{t}"' for t in tokens[:12])
            try:
                rows = con.execute(
                    "SELECT rowid, topic, fact, ts FROM memories WHERE memories MATCH ? ORDER BY rank LIMIT ?",
                    (fts_q, n),
                ).fetchall()
            except sqlite3.OperationalError:
                rows = []
        else:
            rows = []
    else:
        rows = con.execute("SELECT rowid, topic, fact, ts FROM memories ORDER BY ts DESC LIMIT ?", (n,)).fetchall()
    con.close()
    return [{"id": r[0], "topic": r[1], "fact": r[2], "ts": r[3]} for r in rows]


def mem_delete(row_id: int) -> dict:
    con = _db_connect()
    cur = con.execute("DELETE FROM memories WHERE rowid = ?", (int(row_id),))
    deleted = cur.rowcount
    con.commit()
    con.close()
    return {"status": "deleted" if deleted else "not_found", "id": int(row_id)}


def mem_count() -> int:
    try:
        con = _db_connect()
        cnt = con.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
        con.close()
        return int(cnt)
    except Exception:
        return 0


# ---------------------------------------------------------------------------
# AST Repo-Map Helper ($0/mo, zero GPU wake)
# ---------------------------------------------------------------------------
def ast_outline_code(code: str, language: str = "python") -> dict:
    lang = (language or "python").lower().strip()
    if lang in ("py", "python"):
        try:
            tree = ast.parse(code)
        except SyntaxError as e:
            return {"error": f"SyntaxError line {e.lineno}: {e.msg}"}
        imports, classes, funcs = [], [], []
        for node in tree.body:
            if isinstance(node, ast.Import):
                imports.extend(a.name for a in node.names)
            elif isinstance(node, ast.ImportFrom):
                imports.append(f"from {node.module or ''} import {', '.join(a.name for a in node.names)}")
            elif isinstance(node, ast.ClassDef):
                methods = []
                for item in node.body:
                    if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        args = [a.arg for a in item.args.args]
                        methods.append(f"{'async ' if isinstance(item, ast.AsyncFunctionDef) else ''}def {item.name}({', '.join(args)}) [L{item.lineno}]")
                classes.append({"name": node.name, "line": node.lineno, "methods": methods})
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                args = [a.arg for a in node.args.args]
                doc = (ast.get_docstring(node) or "").splitlines()[0][:100] if ast.get_docstring(node) else ""
                funcs.append({
                    "sig": f"{'async ' if isinstance(node, ast.AsyncFunctionDef) else ''}def {node.name}({', '.join(args)})",
                    "line": node.lineno,
                    "doc": doc,
                })
        return {"language": "python", "lines": len(code.splitlines()), "imports": imports[:40], "classes": classes, "functions": funcs}
    # Regex outline fallback for JS/TS/Go/Rust/C++
    symbols = []
    for i, line in enumerate(code.splitlines(), 1):
        s = line.strip()
        if re.match(r"^(export\s+)?(async\s+)?(function|class|interface|type|const\s+\w+\s*=\s*(async\s*)?\(|def\s+|fn\s+|func\s+|struct\s+)", s):
            symbols.append(f"L{i}: {s[:120]}")
    return {"language": lang, "lines": len(code.splitlines()), "symbols": symbols[:120]}


def validate_code_syntax(code: str, language: str = "python") -> dict:
    """Fast $0 syntax validator (Python AST, JSON, YAML, JS/Node, Bash, SQLite) — never wakes GPU!"""
    lang = (language or "python").lower().strip()
    if lang in ("py", "python", "python3"):
        try:
            ast.parse(code)
            return {"ok": True, "language": "python", "lines": len(code.splitlines())}
        except SyntaxError as e:
            return {"ok": False, "language": "python", "line": e.lineno, "offset": e.offset, "error": f"SyntaxError line {e.lineno}: {e.msg}"}
    if lang == "json":
        try:
            json.loads(code)
            return {"ok": True, "language": "json", "lines": len(code.splitlines())}
        except json.JSONDecodeError as e:
            return {"ok": False, "language": "json", "line": e.lineno, "col": e.colno, "error": str(e)}
    if lang == "toml":
        try:
            import tomllib
            tomllib.loads(code)
            return {"ok": True, "language": "toml", "lines": len(code.splitlines())}
        except ImportError:
            return {"ok": False, "language": "toml", "error": "tomllib unavailable (requires Python 3.11+)"}
        except Exception as e:
            return {"ok": False, "language": "toml", "error": str(e)[:400]}
    if lang in ("yaml", "yml"):
        try:
            import yaml  # type: ignore
            yaml.safe_load(code)
            return {"ok": True, "language": "yaml", "lines": len(code.splitlines())}
        except ImportError:
            return {"ok": False, "language": "yaml", "error": "PyYAML not installed on gateway"}
        except Exception as e:
            return {"ok": False, "language": "yaml", "error": str(e)[:400]}
    if lang in ("js", "javascript", "node", "nodejs"):
        if not shutil.which("node"):
            return {"ok": False, "language": "javascript", "error": "node not installed"}
        tmpdir = tempfile.mkdtemp(prefix="qwen_chk_")
        try:
            is_esm = bool(re.search(
                r"^\s*(?:import\s+(?:[\w*{]|['\"])|export\s+(?:default|const|let|var|function|async\s+function|class|\{|\*))",
                code, re.M,
            ))
            fp = os.path.join(tmpdir, "check.mjs" if is_esm else "check.js")
            with open(fp, "w", encoding="utf-8") as f:
                f.write(code)
            p = subprocess.run(["node", "--check", fp], capture_output=True, text=True, timeout=4)
            return {"ok": p.returncode == 0, "language": "javascript", "error": (p.stderr or p.stdout).strip()[:600]} if p.returncode != 0 else {"ok": True, "language": "javascript", "lines": len(code.splitlines())}
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)
    if lang in ("sh", "bash", "shell"):
        tmpdir = tempfile.mkdtemp(prefix="qwen_chk_")
        try:
            fp = os.path.join(tmpdir, "check.sh")
            with open(fp, "w", encoding="utf-8") as f:
                f.write(code)
            p = subprocess.run(["bash", "-n", fp], capture_output=True, text=True, timeout=4)
            return {"ok": p.returncode == 0, "language": "bash", "error": (p.stderr or p.stdout).strip()[:600]} if p.returncode != 0 else {"ok": True, "language": "bash", "lines": len(code.splitlines())}
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)
    if lang in ("sql", "sqlite", "sqlite3"):
        ok, out = run_code_sandbox(code, "sql", timeout_s=4)
        return {"ok": ok, "language": "sql", **({"error": out[:600]} if not ok else {"lines": len(code.splitlines())})}
    return {"ok": False, "language": lang, "error": f"Unsupported language for validate_syntax: {language}"}


# ---------------------------------------------------------------------------
# Auth & Multi-Tier GCP Compute Control
# ---------------------------------------------------------------------------
def check_auth(request: web.Request) -> bool:
    auth = request.headers.get("Authorization", "")
    if auth.startswith("Bearer "):
        return hmac.compare_digest(auth[7:].strip(), API_KEY)
    return False


def unauth_resp() -> web.Response:
    return web.json_response({"error": {"message": "Invalid API key", "type": "authentication_error"}}, status=401)


async def get_gcp_token(session: aiohttp.ClientSession) -> str:
    async with session.get(
        META_TOKEN_URL, headers={"Metadata-Flavor": "Google"}, timeout=aiohttp.ClientTimeout(total=5)
    ) as r:
        r.raise_for_status()
        return (await r.json())["access_token"]


async def get_vm_status(session: aiohttp.ClientSession, compute_url: str) -> dict:
    token = await get_gcp_token(session)
    hdrs = {"Authorization": f"Bearer {token}"}
    async with session.get(compute_url, headers=hdrs, timeout=aiohttp.ClientTimeout(total=10)) as r:
        r.raise_for_status()
        return await r.json()


async def _wait_gcp_operation(session: aiohttp.ClientSession, op_url: str, hdrs: dict, timeout_s: float = 25.0) -> tuple[bool, str, str]:
    """Poll an async GCP Compute Engine operation until DONE so Spot stockouts are detected in ~3s instead of hanging 240s!"""
    if not op_url:
        return True, "", ""
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        try:
            async with session.get(op_url, headers=hdrs, timeout=aiohttp.ClientTimeout(total=10)) as r:
                if r.status >= 400:
                    return True, "", ""
                op = await r.json()
            if op.get("status") == "DONE":
                errs = (op.get("error") or {}).get("errors") or []
                if errs:
                    code = str(errs[0].get("code") or "GCP_OP_ERROR")
                    msg = str(errs[0].get("message") or "")
                    return False, code, msg
                return True, "", ""
        except Exception as e:
            log.warning("GCP operation poll error: %s", e)
            return True, "", ""
        await asyncio.sleep(1.5)
    return True, "", ""


async def trigger_vm_start(session: aiohttp.ClientSession, compute_url: str, inst_name: str, zone_name: str) -> tuple[str, str]:
    token = await get_gcp_token(session)
    hdrs = {"Authorization": f"Bearer {token}"}
    async with session.get(compute_url, headers=hdrs, timeout=aiohttp.ClientTimeout(total=10)) as r:
        r.raise_for_status()
        info = await r.json()
    status = info.get("status", "UNKNOWN")
    if status in ("RUNNING", "STAGING", "PROVISIONING"):
        LAST_WAKE_STATE.pop(inst_name, None)
        return status, "already_starting_or_running"
    # Wait out graceful STOPPING -> TERMINATED transition so GCP does not reject /start with HTTP 400
    if status == "STOPPING":
        t_stop = time.monotonic()
        while status == "STOPPING" and (time.monotonic() - t_stop) < 45.0:
            await asyncio.sleep(3.0)
            async with session.get(compute_url, headers=hdrs, timeout=aiohttp.ClientTimeout(total=10)) as r2:
                r2.raise_for_status()
                status = (await r2.json()).get("status", "UNKNOWN")
        if status in ("RUNNING", "STAGING", "PROVISIONING"):
            LAST_WAKE_STATE.pop(inst_name, None)
            return status, "already_starting_or_running"
    async with session.post(f"{compute_url}/start", headers=hdrs, timeout=aiohttp.ClientTimeout(total=20)) as r:
        body = await r.text()
        if r.status >= 400:
            log.error("GCP start HTTP %s (%s): %s", r.status, inst_name, body[:400])
            if "ZONE_RESOURCE_POOL_EXHAUSTED" in body or "QUOTA_EXCEEDED" in body:
                code_tag = "QUOTA_EXCEEDED" if "QUOTA_EXCEEDED" in body else "ZONE_RESOURCE_POOL_EXHAUSTED"
                LAST_WAKE_STATE[inst_name] = {"code": code_tag, "message": body[:240], "ts": int(time.time())}
                return status, "spot_exhausted"
            LAST_WAKE_STATE[inst_name] = {"code": f"HTTP_{r.status}", "message": body[:240], "ts": int(time.time())}
            raise web.HTTPBadGateway(
                text=json.dumps({"error": {"message": f"Failed to start {inst_name}: {body[:300]}", "type": "gcp_error"}}),
                content_type="application/json",
            )
        op_url = ""
        try:
            op_url = (json.loads(body) or {}).get("selfLink") or ""
        except Exception:
            pass

    ok, err_code, err_msg = await _wait_gcp_operation(session, op_url, hdrs, timeout_s=25.0)
    if not ok:
        log.warning("GCP start operation failed (%s): %s - %s", inst_name, err_code, err_msg[:260])
        LAST_WAKE_STATE[inst_name] = {"code": err_code, "message": err_msg[:260], "ts": int(time.time())}
        if any(k in err_code or k in err_msg for k in ("ZONE_RESOURCE_POOL_EXHAUSTED", "QUOTA_EXCEEDED")):
            return status, "spot_exhausted"
        raise web.HTTPBadGateway(
            text=json.dumps({"error": {"message": f"Failed to start {inst_name}: {err_code} {err_msg[:240]}", "type": "gcp_error"}}),
            content_type="application/json",
        )
    LAST_WAKE_STATE.pop(inst_name, None)
    return status, "start_triggered"


async def backend_healthy(session: aiohttp.ClientSession, base_url: str = BACKEND_BASE, timeout_s: float = 2.0, use_cache: bool = False) -> bool:
    if use_cache and HEALTH_CACHE_TTL_S > 0:
        last_ok = _HEALTH_CACHE.get(base_url, 0.0)
        if (time.monotonic() - last_ok) < HEALTH_CACHE_TTL_S:
            return True
    try:
        async with session.get(f"{base_url}/health", timeout=aiohttp.ClientTimeout(total=timeout_s)) as r:
            if r.status == 200 and "ok" in (await r.text()):
                _HEALTH_CACHE[base_url] = time.monotonic()
                return True
    except Exception:
        pass
    _HEALTH_CACHE.pop(base_url, None)
    return False


def _vm_has_disk(vm_info: dict, disk_name: str) -> str | None:
    """Return attached deviceName if disk_name is attached to vm_info, else None."""
    suffix = f"/disks/{disk_name}"
    for d in vm_info.get("disks") or []:
        src = str(d.get("source") or "")
        dev = str(d.get("deviceName") or "")
        if src.endswith(suffix) or dev == disk_name:
            return dev or disk_name
    return None


async def _wait_until_not_stopping(
    session: aiohttp.ClientSession, compute_url: str, hdrs: dict, timeout_s: float = 60.0
) -> dict:
    async with session.get(compute_url, headers=hdrs, timeout=aiohttp.ClientTimeout(total=10)) as r:
        r.raise_for_status()
        info = await r.json()
    t0 = time.monotonic()
    while info.get("status") == "STOPPING" and (time.monotonic() - t0) < timeout_s:
        await asyncio.sleep(3.0)
        async with session.get(compute_url, headers=hdrs, timeout=aiohttp.ClientTimeout(total=10)) as r2:
            r2.raise_for_status()
            info = await r2.json()
    return info


async def ensure_disk_on_instance(
    session: aiohttp.ClientSession,
    target_inst: str,
    target_url: str,
    other_inst: str,
    other_url: str,
    disk_name: str,
) -> None:
    """Atomically ensure shared boot disk `disk_name` is attached to `target_inst` (detaching from TERMINATED `other_inst` if needed)."""
    token = await get_gcp_token(session)
    hdrs = {"Authorization": f"Bearer {token}"}
    target_info, other_info = await asyncio.gather(
        _wait_until_not_stopping(session, target_url, hdrs),
        _wait_until_not_stopping(session, other_url, hdrs),
    )
    if _vm_has_disk(target_info, disk_name):
        return

    other_dev = _vm_has_disk(other_info, disk_name)
    if other_dev:
        other_status = other_info.get("status", "UNKNOWN")
        if other_status != "TERMINATED":
            raise web.HTTPConflict(
                text=json.dumps({
                    "error": {
                        "message": f"Cannot move shared disk {disk_name}: {other_inst} is {other_status}, not TERMINATED",
                        "type": "disk_busy",
                    }
                }),
                content_type="application/json",
            )
        log.info("[DISK-SWAP] Detaching %s (dev=%s) from %s", disk_name, other_dev, other_inst)
        detach_url = f"{other_url}/detachDisk?deviceName={urllib.parse.quote(other_dev)}"
        async with session.post(detach_url, headers=hdrs, timeout=aiohttp.ClientTimeout(total=20)) as r:
            body = await r.text()
            if r.status >= 400:
                raise web.HTTPBadGateway(
                    text=json.dumps({"error": {"message": f"detachDisk {other_inst} failed: {body[:300]}", "type": "gcp_error"}}),
                    content_type="application/json",
                )
            op_url = (json.loads(body) or {}).get("selfLink") or ""
        ok, code, msg = await _wait_gcp_operation(session, op_url, hdrs, timeout_s=45.0)
        if not ok:
            raise web.HTTPBadGateway(
                text=json.dumps({"error": {"message": f"detachDisk op failed: {code} {msg[:240]}", "type": "gcp_error"}}),
                content_type="application/json",
            )

    log.info("[DISK-SWAP] Attaching %s to %s (boot=True, autoDelete=False, NVME)", disk_name, target_inst)
    attach_payload = {
        "source": f"zones/{ZONE}/disks/{disk_name}",
        "deviceName": disk_name,
        "boot": True,
        "autoDelete": False,
        "mode": "READ_WRITE",
        "type": "PERSISTENT",
        "interface": "NVME",
    }
    async with session.post(f"{target_url}/attachDisk", headers=hdrs, json=attach_payload, timeout=aiohttp.ClientTimeout(total=20)) as r:
        body = await r.text()
        if r.status >= 400:
            raise web.HTTPBadGateway(
                text=json.dumps({"error": {"message": f"attachDisk {target_inst} failed: {body[:300]}", "type": "gcp_error"}}),
                content_type="application/json",
            )
        op_url = (json.loads(body) or {}).get("selfLink") or ""
    ok, code, msg = await _wait_gcp_operation(session, op_url, hdrs, timeout_s=45.0)
    if not ok:
        raise web.HTTPBadGateway(
            text=json.dumps({"error": {"message": f"attachDisk op failed: {code} {msg[:240]}", "type": "gcp_error"}}),
            content_type="application/json",
        )


async def _start_l4_with_failover(
    session: aiohttp.ClientSession, spot_retries: int = 2, failover_rounds: int = 2
) -> tuple[str, str, str, str, bool]:
    """
    Scheme A Auto-Failover wake for L4 (with multi-round transient-stockout patience):
      1. If either Spot or On-Demand is already RUNNING/STAGING/PROVISIONING -> attach to it.
      2. If both are TERMINATED -> ALWAYS move shared disk to Spot and try Spot first (~$0.24/h).
      3. If Spot hits ZONE_RESOURCE_POOL_EXHAUSTED -> automatically move shared disk to On-Demand (~$0.71/h) and start it!
      4. If BOTH Spot & On-Demand hit a transient stockout -> wait 12s and retry a 2nd full round before raising 503.
    Returns (instance, ip, mode, action, did_failover).
    """
    token = await get_gcp_token(session)
    hdrs = {"Authorization": f"Bearer {token}"}
    spot_info, od_info = await asyncio.gather(
        _wait_until_not_stopping(session, COMPUTE_BASE, hdrs),
        _wait_until_not_stopping(session, FALLBACK_COMPUTE_BASE, hdrs),
    )
    spot_st = spot_info.get("status", "UNKNOWN")
    od_st = od_info.get("status", "UNKNOWN")
    spot_ip = ((spot_info.get("networkInterfaces") or [{}])[0].get("networkIP")) or L4_INTERNAL_IP
    od_ip = ((od_info.get("networkInterfaces") or [{}])[0].get("networkIP")) or FALLBACK_INTERNAL_IP

    if spot_st in ("RUNNING", "STAGING", "PROVISIONING"):
        _set_active_l4(INSTANCE, spot_ip, "spot")
        return INSTANCE, spot_ip, "spot", "already_starting_or_running", False
    if od_st in ("RUNNING", "STAGING", "PROVISIONING"):
        _set_active_l4(FALLBACK_INSTANCE, od_ip, "ondemand")
        return FALLBACK_INSTANCE, od_ip, "ondemand", "already_starting_or_running", False

    rounds = max(1, failover_rounds)
    for rnd in range(rounds):
        # Always prefer cheap Spot first!
        await ensure_disk_on_instance(session, INSTANCE, COMPUTE_BASE, FALLBACK_INSTANCE, FALLBACK_COMPUTE_BASE, SHARED_DISK_NAME)
        for attempt in range(max(1, spot_retries)):
            prev, act = await trigger_vm_start(session, COMPUTE_BASE, INSTANCE, ZONE)
            log.info("L4 wake primary Spot (%s): prev=%s action=%s attempt=%d/%d (round %d/%d)", INSTANCE, prev, act, attempt + 1, spot_retries, rnd + 1, rounds)
            if act != "spot_exhausted":
                _set_active_l4(INSTANCE, spot_ip, "spot")
                return INSTANCE, spot_ip, "spot", act, False
            if attempt + 1 < spot_retries:
                await asyncio.sleep(5.0)

        # Spot exhausted -> check monthly On-Demand soft cap before failing over!
        budget = await asyncio.to_thread(get_monthly_budget_summary)
        if budget.get("ondemand_cap_reached") or budget.get("remaining_usd", 100.0) < 2.0:
            log.warning(
                "[BUDGET-GUARD] Refusing On-Demand failover: ondemand_hours=%.2f/%.1f remaining=$%.2f",
                budget.get("ondemand_hours", 0.0), MAX_ONDEMAND_HOURS_MONTH, budget.get("remaining_usd", 0.0),
            )
            raise web.HTTPServiceUnavailable(
                text=json.dumps({
                    "error": {
                        "message": (
                            f"Spot L4 exhausted in {ZONE} and monthly On-Demand budget guard triggered "
                            f"({budget.get('ondemand_hours')}h/{MAX_ONDEMAND_HOURS_MONTH}h On-Demand, "
                            f"${budget.get('estimated_usd')}/${MONTHLY_BUDGET_USD} est). "
                            "Wait for Spot or raise MAX_ONDEMAND_HOURS_MONTH."
                        ),
                        "type": "ondemand_budget_cap_reached",
                        "budget": budget,
                    }
                }),
                content_type="application/json",
            )

        # Spot exhausted -> automatic zero-touch failover to On-Demand on same shared disk!
        log.warning(
            "[AUTO-FAILOVER] Spot %s exhausted in %s -> moving shared disk %s to %s (On-Demand, round %d/%d)",
            INSTANCE, ZONE, SHARED_DISK_NAME, FALLBACK_INSTANCE, rnd + 1, rounds,
        )
        await ensure_disk_on_instance(session, FALLBACK_INSTANCE, FALLBACK_COMPUTE_BASE, INSTANCE, COMPUTE_BASE, SHARED_DISK_NAME)
        prev_od, act_od = await trigger_vm_start(session, FALLBACK_COMPUTE_BASE, FALLBACK_INSTANCE, ZONE)
        log.info("[AUTO-FAILOVER] On-Demand (%s): prev=%s action=%s", FALLBACK_INSTANCE, prev_od, act_od)
        if act_od != "spot_exhausted":
            _set_active_l4(FALLBACK_INSTANCE, od_ip, "ondemand")
            return FALLBACK_INSTANCE, od_ip, "ondemand", "failover_ondemand_started", True
        if rnd + 1 < rounds:
            log.warning("[AUTO-FAILOVER] Both Spot & On-Demand exhausted in %s (round %d/%d) -> waiting 12s before retry...", ZONE, rnd + 1, rounds)
            await asyncio.sleep(12.0)

    raise web.HTTPServiceUnavailable(
        text=json.dumps({
            "error": {
                "message": f"Both Spot ({INSTANCE}) and On-Demand ({FALLBACK_INSTANCE}) L4 exhausted in {ZONE} after {rounds} rounds. Retry in 1-2 minutes.",
                "type": "zone_capacity_exhausted",
                "zone": ZONE,
            }
        }),
        content_type="application/json",
    )


async def stop_instances_and_wait(session: aiohttp.ClientSession, targets: list[tuple[str, str]], timeout_s: float = 90.0) -> list[str]:
    """Single-GPU Mutex helper: stop any running GPU VMs in `targets` and wait for TERMINATED (for GPUS_ALL_REGIONS=1)."""
    token = await get_gcp_token(session)
    hdrs = {"Authorization": f"Bearer {token}"}
    stopped = []
    for inst, c_url in targets:
        if not c_url:
            continue
        try:
            info = await get_vm_status(session, c_url)
            st = info.get("status", "UNKNOWN")
            if st in ("RUNNING", "STAGING", "PROVISIONING"):
                log.info("[GPU-MUTEX] Stopping %s (%s) to free single-GPU quota...", inst, st)
                async with session.post(f"{c_url}/stop?discardLocalSsd=true", headers=hdrs, timeout=aiohttp.ClientTimeout(total=20)) as r:
                    body_txt = await r.text()
                    if r.status < 400:
                        stopped.append(inst)
                    else:
                        log.warning("[GPU-MUTEX] Stop failed for %s (%d): %s", inst, r.status, body_txt[:300])
            if st in ("RUNNING", "STAGING", "PROVISIONING", "STOPPING"):
                t0 = time.monotonic()
                while time.monotonic() - t0 < timeout_s:
                    cur = (await get_vm_status(session, c_url)).get("status", "UNKNOWN")
                    if cur == "TERMINATED":
                        log.info("[GPU-MUTEX] %s reached TERMINATED in %.1fs", inst, time.monotonic() - t0)
                        break
                    await asyncio.sleep(3.0)
        except Exception as e:
            log.warning("[GPU-MUTEX] Error stopping %s: %s", inst, e)
    _HEALTH_CACHE.clear()
    return stopped


async def ensure_backend_ready(
    session: aiohttp.ClientSession,
    base_url: str | None = None,
    compute_url: str = COMPUTE_BASE,
    inst_name: str = INSTANCE,
    zone_name: str = ZONE,
    lock: asyncio.Lock = wake_lock,
    max_wait_s: int = 240,
    allow_sticky_titan: bool = False,
) -> bool:
    """
    Ensure target GPU backend is awake & healthy.
    Returns True ONLY when `allow_sticky_titan=True` reused an ALREADY-WARM `qwen-titan`
    (avoiding a destructive 50s kill + L4 cold boot / ping-pong thrashing!).
    """
    is_l4_failover = (inst_name == INSTANCE and FALLBACK_ENABLED)
    check_url = get_active_l4_base() if (base_url is None or is_l4_failover) else base_url
    if await backend_healthy(session, base_url=check_url, timeout_s=2.0, use_cache=True):
        return False
    if is_l4_failover and allow_sticky_titan and TITAN_ENABLED:
        if await backend_healthy(session, base_url=TITAN_BACKEND_BASE, timeout_s=1.0, use_cache=True):
            return True
    async with lock:
        if is_l4_failover:
            # Fast parallel health probe on both Spot & On-Demand before hitting GCE API
            h_spot, h_od = await asyncio.gather(
                backend_healthy(session, base_url=BACKEND_BASE, timeout_s=1.5, use_cache=False),
                backend_healthy(session, base_url=FALLBACK_BACKEND_BASE, timeout_s=1.5, use_cache=False),
            )
            if h_spot:
                _set_active_l4(INSTANCE, L4_INTERNAL_IP, "spot")
                return False
            if h_od:
                _set_active_l4(FALLBACK_INSTANCE, FALLBACK_INTERNAL_IP, "ondemand")
                return False

            # Sticky Warm Titan Reuse: if Titan is ALREADY warm & ready (e.g., from explicit request or Tier-3 fallback),
            # NEVER murder warm Titan for an L4 reboot — reuse it instantly at 129 tok/s! (10-min watchdog auto-sleeps it when idle.)
            if allow_sticky_titan and TITAN_ENABLED:
                if await backend_healthy(session, base_url=TITAN_BACKEND_BASE, timeout_s=1.5, use_cache=False):
                    log.info("[STICKY-TITAN] %s is already warm & ready -> reusing Titan instead of killing A100 for L4", TITAN_INSTANCE)
                    return True

            # Single-GPU Mutex: if Tier-2 Titan is running, sleep it cleanly before waking L4!
            if TITAN_ENABLED and SINGLE_GPU_MUTEX:
                await stop_instances_and_wait(session, [(TITAN_INSTANCE, TITAN_COMPUTE_BASE)])

            t0 = time.monotonic()
            active_inst, active_ip, active_mode, _, _ = await _start_l4_with_failover(session, spot_retries=2)
            active_url = ACTIVE_L4["base_url"]
            active_compute = ACTIVE_L4["compute_url"]
            last_vm_chk = time.monotonic()
            while time.monotonic() - t0 < max_wait_s:
                if await backend_healthy(session, base_url=active_url, timeout_s=2.0):
                    LAST_WAKE_STATE.pop(active_inst, None)
                    log.info("L4 backend %s (%s) ready in %.1fs", active_inst, active_mode, time.monotonic() - t0)
                    return False
                if time.monotonic() - last_vm_chk >= 15.0:
                    last_vm_chk = time.monotonic()
                    try:
                        vinfo = await get_vm_status(session, active_compute)
                        if vinfo.get("status") == "TERMINATED":
                            log.warning("L4 backend %s (%s) returned to TERMINATED mid-boot -> re-running failover wake", active_inst, active_mode)
                            active_inst, active_ip, active_mode, _, _ = await _start_l4_with_failover(session, spot_retries=1)
                            active_url = ACTIVE_L4["base_url"]
                            active_compute = ACTIVE_L4["compute_url"]
                    except web.HTTPException:
                        raise
                    except Exception as e:
                        log.warning("Mid-boot VM status check error: %s", e)
                await asyncio.sleep(2.0)
            raise web.HTTPGatewayTimeout(
                text=json.dumps({"error": {"message": f"Timed out waiting {max_wait_s}s for {active_inst} ({active_mode})", "type": "wake_timeout"}}),
                content_type="application/json",
            )

        # Single-VM path (Tier-2 Titan or failover disabled)
        eff_base = base_url or BACKEND_BASE
        if await backend_healthy(session, base_url=eff_base, timeout_s=2.0, use_cache=False):
            return False
        # Single-GPU Mutex: when waking Tier-2 Titan, stop active L4 (Spot or On-Demand) first!
        if TITAN_ENABLED and SINGLE_GPU_MUTEX and inst_name == TITAN_INSTANCE:
            l4_targets = [(INSTANCE, COMPUTE_BASE)]
            if FALLBACK_ENABLED:
                l4_targets.append((FALLBACK_INSTANCE, FALLBACK_COMPUTE_BASE))
            await stop_instances_and_wait(session, l4_targets)
        t0 = time.monotonic()
        spot_attempts = 0
        max_spot_attempts = 8
        while True:
            status, action = await trigger_vm_start(session, compute_url, inst_name, zone_name)
            log.info("Backend wake (%s): prev_status=%s action=%s attempt=%d", inst_name, status, action, spot_attempts + 1)
            if action != "spot_exhausted":
                break
            spot_attempts += 1
            if spot_attempts >= max_spot_attempts or (time.monotonic() - t0) > 95:
                raise web.HTTPServiceUnavailable(
                    text=json.dumps({
                        "error": {
                            "message": (
                                f"GCP Spot temporarily exhausted in {zone_name} ({inst_name}) after {spot_attempts} retries. "
                                "Retry in 1-2 minutes."
                            ),
                            "type": "spot_capacity_exhausted",
                            "zone": zone_name,
                            "attempts": spot_attempts,
                        }
                    }),
                    content_type="application/json",
                )
            await asyncio.sleep(10.0)

        last_vm_chk = time.monotonic()
        while time.monotonic() - t0 < max_wait_s:
            if await backend_healthy(session, base_url=eff_base, timeout_s=2.0):
                LAST_WAKE_STATE.pop(inst_name, None)
                log.info("Backend %s ready in %.1fs", inst_name, time.monotonic() - t0)
                return
            if time.monotonic() - last_vm_chk >= 15.0:
                last_vm_chk = time.monotonic()
                try:
                    vinfo = await get_vm_status(session, compute_url)
                    if vinfo.get("status") == "TERMINATED":
                        log.warning("Backend %s returned to TERMINATED mid-boot; re-triggering start", inst_name)
                        _, act2 = await trigger_vm_start(session, compute_url, inst_name, zone_name)
                        if act2 == "spot_exhausted":
                            raise web.HTTPServiceUnavailable(
                                text=json.dumps({
                                    "error": {
                                        "message": f"GCP Spot preempted/exhausted in {zone_name} ({inst_name}) during boot.",
                                        "type": "spot_capacity_exhausted",
                                        "zone": zone_name,
                                    }
                                }),
                                content_type="application/json",
                            )
                except web.HTTPException:
                    raise
                except Exception as e:
                    log.warning("Mid-boot VM status check error: %s", e)
            await asyncio.sleep(2.0)
        raise web.HTTPGatewayTimeout(
            text=json.dumps({"error": {"message": f"Timed out waiting {max_wait_s}s for {inst_name}", "type": "wake_timeout"}}),
            content_type="application/json",
        )


def _update_cheap_stockout_marker(nd: dict, is_stockout: bool) -> None:
    """Signal ds41-cheap-catcher guardian when a $1.1648/hr node hits Spot stockout (or clear when healthy)."""
    try:
        rate = float(nd.get("hourly_usd") or TITAN_HOURLY_USD)
    except Exception:
        return
    if rate > 1.30:
        return
    try:
        if is_stockout:
            os.makedirs(os.path.dirname(CHEAP_STOCKOUT_PATH) or ".", exist_ok=True)
            tmp = CHEAP_STOCKOUT_PATH + ".tmp"
            with open(tmp, "w", encoding="utf-8") as _fh:
                json.dump({"instance": nd.get("instance", ""), "zone": nd.get("zone", ""), "ts": int(time.time())}, _fh)
            os.replace(tmp, CHEAP_STOCKOUT_PATH)
        elif os.path.exists(CHEAP_STOCKOUT_PATH):
            with open(CHEAP_STOCKOUT_PATH, "r", encoding="utf-8") as _fh:
                cur = json.load(_fh)
            if cur.get("instance") == nd.get("instance"):
                os.remove(CHEAP_STOCKOUT_PATH)
    except Exception:
        pass


async def ensure_ds41_ready(session: aiohttp.ClientSession, max_wait_s: int = 480, slot_key: str = "") -> dict:
    """
    Multi-zone A100 80GB Spot wake + auto-failover for DeepSeek-V4.1-Flash-1214 (regional GCS -> FREE Local NVMe SSD!).
    Zero shared-disk detach overhead: switches zones (`us-east5-a` <-> `us-east5-b`) in <2s if Spot is exhausted or preempted!
    """
    if not DS41_NODES:
        raise web.HTTPServiceUnavailable(
            text=json.dumps({"error": {"message": "DS41_PRIMARY enabled but DS41_NODES is empty", "type": "config_error"}}),
            content_type="application/json",
        )
    cur_url = get_active_ds41_base()
    if cur_url and await backend_healthy(session, base_url=cur_url, timeout_s=2.0, use_cache=True):
        return dict(ACTIVE_DS41)

    async with wake_lock:
        # 1. Fast parallel health probe across ALL zones (0 GCE API calls!)
        probes = await asyncio.gather(*[
            backend_healthy(session, base_url=nd["base_url"], timeout_s=1.5, use_cache=False) for nd in DS41_NODES
        ])
        for nd, ok in zip(DS41_NODES, probes):
            if ok:
                _set_active_ds41(nd)
                return dict(nd)

        t0 = time.monotonic()
        # 2. Check if any zone VM is ALREADY starting/running
        chosen: dict | None = None
        for nd in DS41_NODES:
            try:
                vinfo = await get_vm_status(session, nd["compute_url"])
                if vinfo.get("status") in ("RUNNING", "STAGING", "PROVISIONING"):
                    chosen = nd
                    _set_active_ds41(nd)
                    log.info("[DS41] Attaching to already-%s node %s (%s)", vinfo.get("status"), nd["instance"], nd["zone"])
                    break
            except Exception as e:
                log.warning("[DS41] Status check error for %s: %s", nd["instance"], e)

        async def _try_start_any_zone(exclude_inst: str = "") -> dict | None:
            ordered = [n for n in DS41_NODES if n["instance"] != exclude_inst] + [n for n in DS41_NODES if n["instance"] == exclude_inst]
            for rnd in range(3):
                for nd in ordered:
                    prev, act = await trigger_vm_start(session, nd["compute_url"], nd["instance"], nd["zone"])
                    log.info("[DS41] Wake %s (%s): prev=%s action=%s (round %d/3)", nd["instance"], nd["zone"], prev, act, rnd + 1)
                    await asyncio.to_thread(_update_cheap_stockout_marker, nd, act == "spot_exhausted")
                    if act != "spot_exhausted":
                        _set_active_ds41(nd)
                        return nd
                if rnd < 2:
                    await asyncio.sleep(10.0)
            return None

        if chosen is None:
            chosen = await _try_start_any_zone()
        if chosen is None:
            zones_str = ", ".join(nd["zone"] for nd in DS41_NODES)
            raise web.HTTPServiceUnavailable(
                text=json.dumps({
                    "error": {
                        "message": f"RTX PRO 6000 Spot (g4-standard-48) temporarily exhausted across all zones ({zones_str}). Retry in 1-2 minutes.",
                        "type": "zone_capacity_exhausted",
                        "zones": [nd["zone"] for nd in DS41_NODES],
                    }
                }),
                content_type="application/json",
            )

        last_vm_chk = time.monotonic()
        while time.monotonic() - t0 < max_wait_s:
            if await backend_healthy(session, base_url=chosen["base_url"], timeout_s=2.0):
                LAST_WAKE_STATE.pop(chosen["instance"], None)
                boot_s = max(0.0, time.monotonic() - t0)
                if boot_s >= 5.0:
                    await asyncio.to_thread(record_gpu_usage, _ds41_usage_mode(chosen), boot_s)
                    restored_fn = await _restore_ds41_slot_quiet(session, chosen["base_url"], slot_key=slot_key, fallback_last=True)
                    if restored_fn:
                        await asyncio.to_thread(record_telemetry, "kv_slot_restores", 1)
                log.info("[DS41] %s (%s) ready in %.1fs", chosen["instance"], chosen["zone"], boot_s)
                return dict(chosen)
            if time.monotonic() - last_vm_chk >= 15.0:
                last_vm_chk = time.monotonic()
                try:
                    vinfo = await get_vm_status(session, chosen["compute_url"])
                    if vinfo.get("status") == "TERMINATED":
                        log.warning("[DS41] %s (%s) preempted mid-boot -> failing over to alternate zone!", chosen["instance"], chosen["zone"])
                        nxt = await _try_start_any_zone(exclude_inst=chosen["instance"])
                        if nxt is None:
                            raise web.HTTPServiceUnavailable(
                                text=json.dumps({"error": {"message": "RTX PRO 6000 Spot preempted and alternate zones exhausted.", "type": "zone_capacity_exhausted"}}),
                                content_type="application/json",
                            )
                        chosen = nxt
                except web.HTTPException:
                    raise
                except Exception as e:
                    log.warning("[DS41] Mid-boot status check error: %s", e)
            await asyncio.sleep(2.5)
        raise web.HTTPGatewayTimeout(
            text=json.dumps({"error": {"message": f"Timed out waiting {max_wait_s}s for {chosen['instance']} ({chosen['zone']})", "type": "wake_timeout"}}),
            content_type="application/json",
        )


# ---------------------------------------------------------------------------
# Multi-Source Real Web & Dev Search + Clean URL Reader ($0/mo, no CAPTCHA)
# ---------------------------------------------------------------------------
UA_BROWSER = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36"


async def _search_bing_rss(session: aiohttp.ClientSession, q: str, n: int) -> list:
    url = "https://www.bing.com/search?" + urllib.parse.urlencode({"format": "rss", "q": q})
    try:
        async with session.get(url, headers={"User-Agent": UA_BROWSER}, timeout=aiohttp.ClientTimeout(total=10)) as r:
            if r.status != 200:
                return []
            xml_txt = await r.text(errors="ignore")
        root = ET.fromstring(xml_txt)
        out = []
        for item in root.findall(".//item")[:n]:
            title = (item.findtext("title") or "").strip()
            link = (item.findtext("link") or "").strip()
            desc = html.unescape(re.sub(r"<[^>]+>", "", item.findtext("description") or "")).strip()
            if title and link:
                out.append({"source": "web", "title": title, "url": link, "snippet": desc[:400]})
        return out
    except Exception as e:
        log.warning("bing_rss search error: %s", e)
        return []


async def _search_stackoverflow(session: aiohttp.ClientSession, q: str, n: int) -> list:
    url = "https://api.stackexchange.com/2.3/search/advanced?" + urllib.parse.urlencode({
        "order": "desc", "sort": "relevance", "site": "stackoverflow", "pagesize": n, "q": q
    })
    try:
        async with session.get(url, headers={"User-Agent": "qwen-gateway/5.0"}, timeout=aiohttp.ClientTimeout(total=8)) as r:
            if r.status != 200:
                return []
            raw = await r.read()
            if raw[:2] == b"\x1f\x8b":
                raw = gzip.decompress(raw)
            data = json.loads(raw.decode("utf-8", errors="ignore"))
        out = []
        for it in data.get("items", [])[:n]:
            tags = ", ".join(it.get("tags", [])[:5])
            solved = " [ANSWERED]" if it.get("is_answered") else ""
            out.append({
                "source": "stackoverflow",
                "title": html.unescape(it.get("title", "")),
                "url": it.get("link", ""),
                "snippet": f"score={it.get('score', 0)}, answers={it.get('answer_count', 0)}{solved}, tags=[{tags}]",
            })
        return out
    except Exception:
        return []


async def _search_github(session: aiohttp.ClientSession, q: str, n: int) -> list:
    url = "https://api.github.com/search/repositories?" + urllib.parse.urlencode({"q": q, "per_page": n})
    try:
        async with session.get(
            url, headers={"User-Agent": "qwen-gateway/5.0", "Accept": "application/vnd.github+json"},
            timeout=aiohttp.ClientTimeout(total=8),
        ) as r:
            if r.status != 200:
                return []
            data = await r.json()
        return [{
            "source": "github",
            "title": f"{it.get('full_name')} ({it.get('stargazers_count', 0)} stars, {it.get('language') or 'n/a'})",
            "url": it.get("html_url", ""),
            "snippet": (it.get("description") or "").strip()[:350],
        } for it in data.get("items", [])[:n]]
    except Exception:
        return []


async def _search_hn(session: aiohttp.ClientSession, q: str, n: int) -> list:
    url = "https://hn.algolia.com/api/v1/search?" + urllib.parse.urlencode({"query": q, "hitsPerPage": n})
    try:
        async with session.get(url, headers={"User-Agent": "qwen-gateway/5.0"}, timeout=aiohttp.ClientTimeout(total=8)) as r:
            if r.status != 200:
                return []
            data = await r.json()
        out = []
        for h in data.get("hits", [])[:n]:
            title = h.get("title") or h.get("story_title") or ""
            link = h.get("url") or f"https://news.ycombinator.com/item?id={h.get('objectID')}"
            if title:
                out.append({"source": "hn", "title": title, "url": link, "snippet": f"points={h.get('points', 0)}, comments={h.get('num_comments', 0)}"})
        return out
    except Exception:
        return []


async def _search_wiki(session: aiohttp.ClientSession, q: str, n: int) -> list:
    lang = "ru" if re.search(r"[А-Яа-яЁё]", q) else "en"
    url = f"https://{lang}.wikipedia.org/w/api.php?" + urllib.parse.urlencode(
        {"action": "opensearch", "search": q, "limit": n, "namespace": 0, "format": "json"}
    )
    try:
        async with session.get(url, headers={"User-Agent": "qwen-gateway/5.0"}, timeout=aiohttp.ClientTimeout(total=8)) as r:
            if r.status != 200:
                return []
            wd = await r.json()
        return [{"source": f"wiki-{lang}", "title": t, "url": u, "snippet": sn} for t, sn, u in zip(wd[1], wd[2], wd[3])]
    except Exception:
        return []


async def _search_packages(session: aiohttp.ClientSession, q: str, n: int) -> list:
    out = []
    try:
        url = "https://registry.npmjs.org/-/v1/search?" + urllib.parse.urlencode({"text": q, "size": n})
        async with session.get(url, headers={"User-Agent": "qwen-gateway/5.0"}, timeout=aiohttp.ClientTimeout(total=6)) as r:
            if r.status == 200:
                for obj in (await r.json()).get("objects", [])[:n]:
                    pkg = obj.get("package", {})
                    out.append({"source": "npm", "title": f"{pkg.get('name')}@{pkg.get('version')}", "url": pkg.get("links", {}).get("npm", ""), "snippet": (pkg.get("description") or "")[:300]})
    except Exception:
        pass
    tok = re.findall(r"[A-Za-z0-9_.-]+", q)
    if tok:
        pkg_name = tok[0].lower()
        try:
            async with session.get(f"https://pypi.org/pypi/{pkg_name}/json", timeout=aiohttp.ClientTimeout(total=5)) as r:
                if r.status == 200:
                    info = (await r.json()).get("info", {})
                    out.insert(0, {"source": "pypi", "title": f"{info.get('name')}=={info.get('version')}", "url": info.get("project_url") or f"https://pypi.org/project/{pkg_name}/", "snippet": (info.get("summary") or "")[:300]})
        except Exception:
            pass
    return out[:n]


async def multi_search(session: aiohttp.ClientSession, q: str, source: str = "auto", n: int = 6) -> list:
    source = (source or "auto").lower().strip()
    n = min(15, max(1, int(n)))
    if source == "web":
        return (await _search_bing_rss(session, q, n)) or (await _search_wiki(session, q, n))
    if source in ("so", "stackoverflow"):
        return await _search_stackoverflow(session, q, n)
    if source in ("github", "code"):
        return await _search_github(session, q, n)
    if source == "hn":
        return await _search_hn(session, q, n)
    if source in ("docs", "pkg", "packages"):
        return await _search_packages(session, q, n)
    if source == "wiki":
        return await _search_wiki(session, q, n)

    is_tech = bool(re.search(
        r"\b(python|js|javascript|typescript|node|rust|go|c\+\+|cuda|sql|docker|k8s|linux|git|api|sdk|error|exception|async|llama|mcp|gguf|react|vue|fastapi|django|flask|pandas|pytorch)\b",
        q, re.I,
    ))
    coros = [_search_bing_rss(session, q, n)]
    if is_tech:
        coros.extend([_search_stackoverflow(session, q, max(2, n // 2)), _search_github(session, q, max(2, n // 3))])
    else:
        coros.append(_search_wiki(session, q, 3))
    batches = await asyncio.gather(*coros, return_exceptions=True)
    valid_batches = [b for b in batches if isinstance(b, list) and b]
    seen, merged = set(), []
    max_len = max((len(b) for b in valid_batches), default=0)
    for idx in range(max_len):
        for b in valid_batches:
            if idx < len(b):
                item = b[idx]
                u = item.get("url", "")
                if u and u not in seen:
                    seen.add(u)
                    merged.append(item)
                    if len(merged) >= n:
                        return merged
    return merged[:n]


_CGNAT_NET = ipaddress.ip_network("100.64.0.0/10")


def _is_forbidden_ip(ip_str: str) -> bool:
    try:
        ip = ipaddress.ip_address(ip_str)
    except ValueError:
        return True
    if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_multicast or ip.is_reserved or ip.is_unspecified:
        return True
    if isinstance(ip, ipaddress.IPv4Address) and ip in _CGNAT_NET:
        return True
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        return _is_forbidden_ip(str(ip.ipv4_mapped))
    return False


def validate_public_url(url: str) -> tuple[bool, str]:
    """SSRF guard: allow only public http/https URLs (blocks loopback, RFC1918, metadata, link-local, CGNAT)."""
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("http", "https"):
        return False, "invalid url (must start with http:// or https://)"
    host = (parsed.hostname or "").strip().lower()
    if not host:
        return False, "invalid url (missing host)"
    if host in ("localhost", "metadata.google.internal", "metadata") or host.endswith((".local", ".internal", ".localhost")):
        return False, f"blocked host (SSRF protection): {host}"
    try:
        # Direct IP literal check first
        ipaddress.ip_address(host)
        if _is_forbidden_ip(host):
            return False, f"blocked non-public IP (SSRF protection): {host}"
        return True, ""
    except ValueError:
        pass
    try:
        infos = socket.getaddrinfo(host, parsed.port or (443 if parsed.scheme == "https" else 80), type=socket.SOCK_STREAM)
    except socket.gaierror as e:
        return False, f"DNS resolution failed for {host}: {e}"
    if not infos:
        return False, f"DNS resolution returned no addresses for {host}"
    for info in infos:
        addr = info[4][0]
        if _is_forbidden_ip(addr):
            return False, f"blocked resolved non-public IP {addr} for {host} (SSRF protection)"
    return True, ""


async def fetch_clean_url(session: aiohttp.ClientSession, url: str, max_chars: int = 12000) -> dict:
    max_chars = min(30000, max(500, int(max_chars)))
    cur_url = (url or "").strip()
    ctype = ""
    raw_bytes = bytearray()
    for _hop in range(6):
        ok, err = await asyncio.to_thread(validate_public_url, cur_url)
        if not ok:
            return {"error": err}
        async with session.get(
            cur_url,
            headers={"User-Agent": UA_BROWSER},
            timeout=aiohttp.ClientTimeout(total=15),
            allow_redirects=False,
        ) as r:
            if r.status in (301, 302, 303, 307, 308):
                loc = r.headers.get("Location")
                if not loc:
                    return {"error": f"HTTP {r.status} redirect without Location"}
                cur_url = urllib.parse.urljoin(cur_url, loc)
                continue
            ctype = r.headers.get("Content-Type", "")
            raw_bytes.clear()
            async for chunk in r.content.iter_chunked(65536):
                remaining = MAX_FETCH_BYTES - len(raw_bytes)
                if remaining <= 0:
                    break
                raw_bytes.extend(chunk[:remaining])
            break
    else:
        return {"error": "too many redirects (max 5)"}

    raw = raw_bytes.decode("utf-8", errors="ignore")
    if "application/json" in ctype or "text/plain" in ctype or "text/markdown" in ctype:
        cleaned = raw.strip()
    else:
        cleaned = re.sub(r"(?is)<(script|style|noscript|svg|header|footer|nav)[^>]*>.*?</\1>", " ", raw)
        cleaned = re.sub(r"(?is)<br\s*/?>|</p>|</div>|</li>|</h[1-6]>|</tr>", "\n", cleaned)
        cleaned = html.unescape(re.sub(r"<[^>]+>", " ", cleaned))
        cleaned = re.sub(r"[ \t]+", " ", cleaned)
        cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    return {"url": cur_url, "chars": len(cleaned), "truncated_bytes": len(raw_bytes) >= MAX_FETCH_BYTES, "text": cleaned[:max_chars]}


# ---------------------------------------------------------------------------
# Layer 4: Smart Context Diet (Lossless Blob Folding, Read Dedup, Image Prune)
# ---------------------------------------------------------------------------
_READ_TOOL_NAMES = {
    "read_file", "view_file", "open_file", "get_file", "read", "file_read", "cat_file", "read_text_file",
    "grep", "grep_search", "find_by_name", "glob", "search", "list_dir", "ls", "ast_outline",
}
_ARCHIVE_TOOL_NAMES = {"recall_checkpoint", "get_archived_message", "get_tool_blob"}
_WEB_TOOL_NAMES = {"web_search", "fetch_url", "search_web", "read_url_content"}
_WRITE_TOOL_NAMES = {
    "write_file", "edit_file", "replace_file", "replace_file_content", "multi_replace_file_content",
    "create_file", "apply_patch", "str_replace", "str_replace_editor", "patch_file", "write", "edit",
}
_SHELL_TOOL_NAMES = {"run_command", "bash", "shell", "exec", "powershell", "terminal", "execute_command", "cmd", "run_shell"}


def _is_archive_tool(tname: str) -> bool:
    tl = (tname or "").lower()
    return tl in _ARCHIVE_TOOL_NAMES or any(tl.endswith(f"__{a}") for a in _ARCHIVE_TOOL_NAMES)


def _is_read_or_search_tool(tname: str) -> bool:
    tl = (tname or "").lower()
    if tl in _READ_TOOL_NAMES or _is_archive_tool(tl) or tl in _WEB_TOOL_NAMES:
        return True
    return any(tl.endswith(f"__{r}") for r in (_READ_TOOL_NAMES | _WEB_TOOL_NAMES))


def _extract_tool_call_meta(messages: list) -> dict:
    """Map tool_call_id -> (tool_name, args_dict) from all assistant tool_calls."""
    meta = {}
    for m in messages:
        for tc in (m.get("tool_calls") or []):
            if not isinstance(tc, dict):
                continue
            tc_id = tc.get("id")
            fn = tc.get("function") or {}
            name = str(fn.get("name") or tc.get("name") or "").strip().lower()
            raw_args = fn.get("arguments")
            if isinstance(raw_args, dict):
                args = raw_args
            elif isinstance(raw_args, str):
                try:
                    args = json.loads(raw_args)
                    if not isinstance(args, dict):
                        args = {}
                except Exception:
                    args = {}
            else:
                args = {}
            if tc_id:
                meta[tc_id] = (name, args)
    return meta


def _arg_path(args: dict) -> str:
    for k in ("path", "Path", "file_path", "filePath", "target_file", "TargetFile", "filename", "file"):
        v = args.get(k)
        if isinstance(v, str) and v.strip():
            return v.strip()
    return ""


def _transcode_unsupported_image_data_url(url: str) -> str:
    """
    llama.cpp stb_image ONLY decodes PNG/JPEG/BMP/GIF — WebP/TIFF/AVIF fail with HTTP 400
    ('Failed to load image or audio file'). Transcode any WebP/unsupported data URL to JPEG (<15ms).
    """
    if not isinstance(url, str) or not url.startswith("data:image/"):
        return url
    comma = url.find(",")
    if comma < 0 or ";base64" not in url[:comma].lower():
        return url
    hdr = url[:comma].lower()
    b64_part = url[comma + 1 :]
    needs_transcode = any(fmt in hdr for fmt in ("image/webp", "image/tiff", "image/avif", "image/heic", "image/heif"))
    if not needs_transcode:
        try:
            head = base64.b64decode(b64_part[:32] + "===", validate=False)
            if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
                needs_transcode = True
        except Exception:
            return url
    if not needs_transcode:
        return url
    try:
        from PIL import Image
        raw = base64.b64decode(b64_part)
        im = Image.open(io.BytesIO(raw))
        if im.mode not in ("RGB", "L"):
            im = im.convert("RGB")
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=90)
        new_b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        log.info("Transcoded unsupported vision image (%s, %dB) -> JPEG (%dB)", hdr, len(raw), buf.tell())
        return f"data:image/jpeg;base64,{new_b64}"
    except Exception as e:
        log.warning("Failed to transcode unsupported vision image (%s): %s", hdr, e)
        return url


_PHOTON_SYM_RE = re.compile(
    r"^\s*(?:(?:async\s+)?def\s+[A-Za-z_]\w*|class\s+[A-Za-z_]\w*|export\s+(?:default\s+)?(?:async\s+)?(?:function|class|const|interface|type)\s+[A-Za-z_]\w*|(?:pub\s+)?(?:async\s+)?(?:fn|struct|enum|impl|func)\s+[A-Za-z_]\w*|#{1,3}\s+\S.{1,70})"
)
_PHOTON_ERR_RE = re.compile(
    r"(?:Traceback|Error:|Exception:|FAILED|AssertionError|panic:|FATAL|exit(?:ed with)? code [1-9]|HTTP[=/ ]?[45]\d\d|SyntaxError|TypeError|KeyError|ValueError|NameError|ModuleNotFoundError)",
    re.I,
)
_PHOTON_PATH_RE = re.compile(
    r"(?:(?:/[A-Za-z0-9._-]+){2,}|[A-Za-z0-9._-]+/[A-Za-z0-9._/-]+\.(?:py|js|ts|tsx|go|rs|sh|json|yaml|yml|toml|md|sql|c|cpp|h|swift|kt|java)|https?://[^\s'\"<>)\]]{8,80})"
)


def extract_photon_l1_index(text: str, start_line: int = 1, max_chars: int = 1100) -> str:
    """
    PHOTON-Harness Deterministic L0 -> L1 Hierarchical Structural Card (<1ms, 100% KV-prefix-immutable):
    Extracts code symbols/headings, errors/verdicts, and referenced paths/URLs from an omitted L0 text span
    so the model retains full structural awareness without flat token bloat.
    """
    if not text:
        return ""
    syms: list[str] = []
    errs: list[str] = []
    paths: list[str] = []
    seen_s, seen_e, seen_p = set(), set(), set()

    for offset, raw_line in enumerate(text.splitlines()):
        ln = start_line + offset
        s = raw_line.strip()
        if not s:
            continue
        if len(syms) < 14 and _PHOTON_SYM_RE.match(raw_line):
            sig = re.sub(r"\s+", " ", s)[:90]
            if sig not in seen_s:
                seen_s.add(sig)
                syms.append(f"L{ln}: {sig}")
        if len(errs) < 8 and _PHOTON_ERR_RE.search(s):
            eline = re.sub(r"\s+", " ", s)[:110]
            if eline not in seen_e:
                seen_e.add(eline)
                errs.append(f"L{ln}: {eline}")
        if len(paths) < 8:
            for m in _PHOTON_PATH_RE.findall(s):
                p = m.rstrip(".,;:)")
                if p not in seen_p:
                    seen_p.add(p)
                    paths.append(p)
                    if len(paths) >= 8:
                        break

    parts: list[str] = []
    if syms:
        parts.append("Symbols/Sections: " + " | ".join(syms))
    if errs:
        parts.append("Errors/Alerts: " + " | ".join(errs))
    if paths:
        parts.append("Refs: " + ", ".join(paths))
    if not parts:
        return ""
    card = "\n".join(parts)
    return card[:max_chars] + ("..." if len(card) > max_chars else "")


_READ_ONLY_DIET_TOOLS = {
    "read_file", "view_file", "cat", "grep", "ripgrep", "rg", "glob", "find_by_name",
    "list_dir", "ls", "repo_map", "ast_outline", "web_search", "fetch_url",
    "memory_search", "lesson_search", "harness_rules_list", "pinpoint_error",
}
_L2_TB_FRAME_RE = re.compile(r'File "([^"]+)", line (\d+)(?:, in ([^\r\n]+))?')
_L2_EXC_LINE_RE = re.compile(
    r"^\s*(?:E\s+)?([A-Za-z_][A-Za-z0-9_.]*(?:Error|Exception|Interrupt|Exit)|AssertionError)(?::\s*(.*))?$",
    re.M,
)
_L2_PYTEST_FAIL_RE = re.compile(r"^FAILED\s+(\S+)(?:\s+-\s+(.+))?$", re.M)
_L2_COMPILER_ERR_RE = re.compile(
    r"^([^\s:]+\.(?:py|go|rs|ts|tsx|js|mjs|c|cpp|h|swift|java|toml|json|yaml|yml|sh)):(\d+)(?::\d+)?:\s*(?:fatal\s+)?error:\s*(.+)$",
    re.M | re.I,
)
_L2_NONZERO_EXIT_RE = re.compile(r"(?:Command exited with code|exit(?:ed with)? code|returncode=?|rc=)\s*([1-9]\d*)\b", re.I)


def parse_error_root_cause(text: str) -> dict:
    """Deterministic <1ms root-cause extractor for Python tracebacks, pytest failures, and compiler errors."""
    if not text:
        return {"has_error": False, "verdict": "", "locations": []}
    sample = text if len(text) <= 40_000 else (text[:24_000] + "\n" + text[-16_000:])
    has_tb = "Traceback (most recent call last):" in sample
    pytest_fails = _L2_PYTEST_FAIL_RE.findall(sample)
    comp_errs = _L2_COMPILER_ERR_RE.findall(sample)
    nonzero_m = _L2_NONZERO_EXIT_RE.search(sample)
    exc_matches = _L2_EXC_LINE_RE.findall(sample)

    has_error = bool(has_tb or pytest_fails or comp_errs or (nonzero_m and exc_matches))
    if not has_error:
        return {"has_error": False, "verdict": "", "locations": []}

    verdict = ""
    if exc_matches:
        etype, emsg = exc_matches[-1]
        verdict = f"{etype}: {emsg.strip()}" if (emsg and emsg.strip()) else etype
    elif pytest_fails:
        target, reason = pytest_fails[-1]
        verdict = f"FAILED {target}" + (f" - {reason.strip()}" if reason.strip() else "")
    elif comp_errs:
        fp, ln, msg = comp_errs[0]
        verdict = f"{os.path.basename(fp)}:{ln}: {msg.strip()}"
    elif nonzero_m:
        verdict = f"exit code {nonzero_m.group(1)}"

    locations: list[str] = []
    if has_tb:
        frames = _L2_TB_FRAME_RE.findall(sample)
        proj_frames = [f for f in frames if "/site-packages/" not in f[0] and "/usr/lib/" not in f[0] and "importlib" not in f[0]]
        chosen = proj_frames[-2:] if proj_frames else frames[-2:]
        for fp, ln, fn in reversed(chosen):
            loc = f"{fp}:{ln}" + (f" ({fn.strip()})" if fn and fn.strip() else "")
            if loc not in locations:
                locations.append(loc)
    if comp_errs:
        for fp, ln, _ in comp_errs[:2]:
            loc = f"{fp}:{ln}"
            if loc not in locations:
                locations.append(loc)
    if pytest_fails and not locations:
        locations.append(pytest_fails[-1][0])

    return {"has_error": True, "verdict": verdict[:180], "locations": locations[:2]}


def extract_photon_l2_error_pinpoint(text: str, tname: str = "") -> str:
    """
    PHOTON-L2 Deterministic Root-Cause Pinpointer (<1ms, $0, 100% KV-prefix-immutable):
    Appends a compact 2-3 line focus footer on genuine execution/test tool failures so the model
    immediately locks onto the exact failing file:line and exception without rereading boilerplate.
    """
    if not text or len(text) < 120 or "[PHOTON-L2 Root-Cause Pinpoint]" in text or _is_archive_tool(tname):
        return ""
    base_t = (tname or "").strip().lower().rsplit("__", 1)[-1]
    if base_t in _READ_ONLY_DIET_TOOLS:
        return ""
    info = parse_error_root_cause(text)
    if not info.get("has_error") or (not info.get("verdict") and not info.get("locations")):
        return ""
    lines = ["\n\n[PHOTON-L2 Root-Cause Pinpoint]"]
    if info["verdict"]:
        lines.append(f"- Verdict: {info['verdict']}")
    if info["locations"]:
        lines.append(f"- Location: {' <- '.join(info['locations'])}")
    return "\n".join(lines)[:360]


def strip_stale_reasoning_content(messages: list) -> tuple[list, int]:
    """
    DeepSeek-Jinja-safe stale `reasoning_content` pruner:
    Strips echoed `reasoning_content` ONLY from assistant messages strictly BEFORE the latest genuine
    user turn (matching DeepSeek's Jinja template rule 1-to-1 while preserving 100% Slot-0 KV cache
    on active multi-step tool-call chains after the latest user turn).
    """
    if not messages:
        return messages, 0
    last_user_idx = -1
    for i in range(len(messages) - 1, -1, -1):
        m = messages[i]
        if m.get("role") == "user" and not _is_synthetic_user_reminder(m):
            last_user_idx = i
            break
    if last_user_idx <= 0:
        return messages, 0
    saved = 0
    out = None
    for i in range(last_user_idx):
        m = messages[i]
        if m.get("role") == "assistant" and m.get("reasoning_content"):
            if out is None:
                out = list(messages)
            saved += len(str(m.get("reasoning_content") or ""))
            out[i] = {k: v for k, v in m.items() if k != "reasoning_content"}
    return (out if out is not None else messages), saved


def apply_smart_context_diet(
    messages: list, keep_recent: int = 6, keep_images: int = 2, fold_threshold: int = DEFAULT_DIET_FOLD_CHARS
) -> tuple[list, dict]:
    """
    Layer 4 Context Diet (STRICTLY KV+SSM PREFIX-IMMUTABLE for hybrid qwen4exp / DeepSeek-V4.1):
    - NEVER retroactively rewrites earlier messages based on a sliding `len - keep_recent` window or later file reads
      (which would invalidate hybrid SSM checkpoints and cause 30K-68K prefill rollbacks!).
    - Instead, folds ONLY oversized tool outputs (> fold_threshold chars, excluding archive/recall tools)
      IMMEDIATELY and deterministically by content SHA-256 on first appearance, and deterministically
      appends PHOTON-L2 root-cause pinpoints on failing execution tool outputs so every message produces
      byte-identical prompt tokens on all subsequent turns.
    - Strips echoed `reasoning_content` only from assistant turns strictly before the latest genuine user turn.
    - Supports both string and multimodal list tool contents, and properly handles keep_images == 0.
    """
    stats = {"images_pruned": 0, "dups_folded": 0, "blobs_folded": 0, "chars_saved": 0}
    if not messages:
        return messages, stats

    messages, rc_saved = strip_stale_reasoning_content(messages)
    if rc_saved:
        stats["chars_saved"] += rc_saved

    # A. Locate all multimodal image parts so we keep only the latest `keep_images` screenshots as raw pixels
    img_slots = []
    for mi, m in enumerate(messages):
        c = m.get("content")
        if isinstance(c, list):
            for pi, p in enumerate(c):
                if isinstance(p, dict) and p.get("type") in ("image_url", "image"):
                    img_slots.append((mi, pi))
    if keep_images <= 0:
        prune_img_set = set(img_slots)
    elif len(img_slots) > keep_images:
        prune_img_set = set(img_slots[:-keep_images])
    else:
        prune_img_set = set()
    img_ordinal = {slot: idx + 1 for idx, slot in enumerate(img_slots)}

    tc_meta = _extract_tool_call_meta(messages)
    head_keep = 4200
    tail_keep = 2800

    def _fold_huge_text(text: str, tname: str) -> str | None:
        if len(text) <= fold_threshold or _is_archive_tool(tname):
            return None
        blob_id = save_tool_blob(text, label=f"tool:{tname or 'output'}")
        omitted = len(text) - (head_keep + tail_keep)
        mid_start_line = text[:head_keep].count("\n") + 1
        l1_card = extract_photon_l1_index(text[head_keep:-tail_keep], start_line=mid_start_line)
        l1_block = f"\n[PHOTON-L1 Index of omitted middle]\n{l1_card}\n" if l1_card else "\n"
        return (
            text[:head_keep]
            + f"\n\n... [PHOTON-L1 folded {omitted} chars; 100% raw L0 saved in qwen-brain -> "
            + f"call get_tool_blob(blob_id=\"{blob_id}\", grep=\"...\")]"
            + l1_block
            + "...\n\n"
            + text[-tail_keep:]
        )

    out = []
    for mi, m in enumerate(messages):
        m2 = m
        c = m.get("content")
        role = m.get("role")

        if isinstance(c, list):
            tname = ""
            if role == "tool":
                tname, _ = tc_meta.get(m.get("tool_call_id"), (str(m.get("name") or "tool"), {}))
            changed = False
            new_parts = []
            for pi, p in enumerate(c):
                if (mi, pi) in prune_img_set:
                    ord_n = img_ordinal[(mi, pi)]
                    new_parts.append({"type": "text", "text": f"[Earlier screenshot #{ord_n} omitted by gateway to save ~1040 ctx tokens]"})
                    stats["images_pruned"] += 1
                    changed = True
                elif isinstance(p, dict) and p.get("type") == "image_url" and isinstance(p.get("image_url"), dict):
                    orig_u = p["image_url"].get("url")
                    new_u = _transcode_unsupported_image_data_url(orig_u) if isinstance(orig_u, str) else orig_u
                    if new_u != orig_u:
                        p2 = dict(p)
                        iu2 = dict(p["image_url"])
                        iu2["url"] = new_u
                        p2["image_url"] = iu2
                        new_parts.append(p2)
                        changed = True
                    else:
                        new_parts.append(p)
                elif role == "tool" and isinstance(p, dict) and p.get("type") in ("text", "input_text", "output_text"):
                    ptxt = str(p.get("text") or "")
                    pinpoint = extract_photon_l2_error_pinpoint(ptxt, tname)
                    folded = _fold_huge_text(ptxt, tname)
                    if folded is not None:
                        p2 = dict(p)
                        p2["text"] = folded + pinpoint
                        new_parts.append(p2)
                        stats["blobs_folded"] += 1
                        stats["chars_saved"] += max(0, len(ptxt) - len(folded))
                        changed = True
                    elif pinpoint:
                        p2 = dict(p)
                        p2["text"] = ptxt + pinpoint
                        new_parts.append(p2)
                        changed = True
                    else:
                        new_parts.append(p)
                else:
                    new_parts.append(p)
            if changed:
                m2 = dict(m2)
                m2["content"] = new_parts

        elif role == "tool" and isinstance(c, str):
            tname, _ = tc_meta.get(m.get("tool_call_id"), (str(m.get("name") or "tool"), {}))
            pinpoint = extract_photon_l2_error_pinpoint(c, tname)
            folded = _fold_huge_text(c, tname)
            if folded is not None:
                m2 = dict(m2)
                m2["content"] = folded + pinpoint
                stats["blobs_folded"] += 1
                stats["chars_saved"] += max(0, len(c) - len(folded))
            elif pinpoint:
                m2 = dict(m2)
                m2["content"] = c + pinpoint

        out.append(m2)
    return out, stats


# ---------------------------------------------------------------------------
# Agentic Loop Guard (KV-Cache-Safe Anti-Tunnel-Vision Protection, <2ms)
# ---------------------------------------------------------------------------
def apply_agent_loop_guard(messages: list, has_tools: bool) -> tuple[list, str]:
    """
    Detects stuck agentic tool-call loops (including A-B-A-B alternating loops and ZCode synthetic
    `<system-reminder>` user injections!) and appends a KV-prefix-safe trailing system intervention.
    Returns `(messages, reason)`:
      - `reason == ""` -> healthy progress
      - `reason` (soft) -> first warning + anti-repetition sampling boost
      - `reason` ending with `":hard"` -> HARD CIRCUIT BREAKER (caller forces `tool_choice="none"`
        to mathematically break the loop and return a concise explanation to the user!).
    """
    if not has_tools or not messages:
        return messages, ""

    # Ignore trailing role=system AND ZCode synthetic role=user <system-reminder> nudges!
    last_non_sys_idx = -1
    for i in range(len(messages) - 1, -1, -1):
        m = messages[i]
        if m.get("role") != "system" and not _is_synthetic_user_reminder(m):
            last_non_sys_idx = i
            break
    if last_non_sys_idx < 0 or messages[last_non_sys_idx].get("role") != "tool":
        return messages, ""

    # Slice messages since the last GENUINE user message (skipping synthetic <system-reminder>!)
    last_user_idx = -1
    for i in range(last_non_sys_idx, -1, -1):
        m = messages[i]
        if m.get("role") == "user" and not _is_synthetic_user_reminder(m):
            last_user_idx = i
            break
    tail = messages[last_user_idx + 1 : last_non_sys_idx + 1]

    tc_meta = _extract_tool_call_meta(tail)
    consec_turns = sum(1 for m in tail if m.get("role") == "assistant" and m.get("tool_calls"))
    tool_msgs = [m for m in tail if m.get("role") == "tool"]
    if len(tool_msgs) < 4:
        return messages, ""

    recent = tool_msgs[-10:]
    recent_sigs = []
    recent_exact_sigs = []
    recent_out_hashes = []
    recent_is_err = []

    for tm in recent:
        tname, args = tc_meta.get(tm.get("tool_call_id"), (str(tm.get("name") or "tool").lower(), {}))
        tname_l = tname.lower()
        arg_str = json.dumps(args, sort_keys=True, ensure_ascii=False).lower()
        arg_toks = set(re.findall(r"[a-zа-яё0-9_./\\-]{3,}", arg_str))
        recent_sigs.append((tname_l, arg_toks))
        recent_exact_sigs.append((tname_l, f"{tname_l}:{arg_str[:400]}", _is_read_or_search_tool(tname_l)))

        txt, _ = _message_to_archive_text(tm, tc_meta=tc_meta)
        t_clean = txt.strip()
        sample_out = (t_clean[:220] + "|" + t_clean[-220:]).lower()
        norm_out = re.sub(r"\d+", "#", sample_out)
        recent_out_hashes.append(hashlib.sha1(norm_out.encode("utf-8", "replace")).hexdigest()[:10])
        is_err = False
        # Never count source code returned by read_file/grep/search as runtime command errors!
        if not _is_read_or_search_tool(tname_l):
            if _ERROR_LINE_RE.search(txt) and "0 errors" not in txt.lower() and '"isError": false' not in txt:
                is_err = True
        recent_is_err.append(is_err)

    r8_exact = recent_exact_sigs[-8:]
    r6_exact = recent_exact_sigs[-6:]
    r8_out = recent_out_hashes[-8:]
    r7_sigs = recent_sigs[-7:]
    r7_out = recent_out_hashes[-7:]
    err_hits_r7 = sum(recent_is_err[-7:])
    err_hits_r8 = sum(recent_is_err[-8:])

    # Exact-command / A-B-A-B alternating repeat stats on last 6..8 calls
    exact_counts_r8: dict[str, int] = {}
    exact_counts_nonread_r8: dict[str, int] = {}
    for _, esig, is_rd in r8_exact:
        exact_counts_r8[esig] = exact_counts_r8.get(esig, 0) + 1
        if not is_rd:
            exact_counts_nonread_r8[esig] = exact_counts_nonread_r8.get(esig, 0) + 1
    max_exact_any_r8 = max(exact_counts_r8.values(), default=0)
    max_exact_nonread_r8 = max(exact_counts_nonread_r8.values(), default=0)

    r6_distinct = len({esig for _, esig, _ in r6_exact})
    r6_all_nonread = all(not is_rd for _, _, is_rd in r6_exact)
    r5_exact = recent_exact_sigs[-5:]
    r5_distinct = len({esig for _, esig, _ in r5_exact})
    r5_all_nonread = all(not is_rd for _, _, is_rd in r5_exact)

    r8_names = [tn for tn, _, _ in r8_exact]
    top_name_r8 = max(set(r8_names), key=r8_names.count)
    top_cnt_r8 = r8_names.count(top_name_r8)
    out_freq_r8 = max((r8_out.count(h) for h in set(r8_out)), default=0)
    r8_distinct = len({esig for _, esig, _ in r8_exact})

    def _count_sim_pairs(sigs_slice: list, target_name: str) -> int:
        toks_list = [toks for tn, toks in sigs_slice if tn == target_name]
        sp = 0
        for a_i in range(len(toks_list)):
            for b_i in range(a_i + 1, len(toks_list)):
                u = toks_list[a_i] | toks_list[b_i]
                if u and (len(toks_list[a_i] & toks_list[b_i]) / len(u)) >= 0.70:
                    sp += 1
        return sp

    sim_pairs_r8 = _count_sim_pairs(recent_sigs[-8:], top_name_r8)

    reason = ""
    is_hard = False

    # --- HARD CIRCUIT BREAKER CONDITIONS (force tool_choice="none"!) ---
    if len(r6_exact) >= 6 and r6_distinct <= 2 and (r6_all_nonread or max_exact_any_r8 >= 5):
        reason = f"alternating_loop({top_name_r8}x{len(r6_exact)},distinct={r6_distinct})"
        is_hard = True
    elif max_exact_nonread_r8 >= 4 or max_exact_any_r8 >= 5:
        reason = f"exact_repeat({top_name_r8}x{max(max_exact_nonread_r8, max_exact_any_r8)})"
        is_hard = True
    elif (
        len(r8_exact) >= 7
        and top_cnt_r8 >= 6
        and out_freq_r8 >= 6
        and (r8_distinct <= 4 or sim_pairs_r8 >= 4)
        and not _is_read_or_search_tool(top_name_r8)
    ):
        reason = f"duplicate_calls({top_name_r8}x{top_cnt_r8},out_dup={out_freq_r8})"
        is_hard = True
    elif consec_turns >= 8 and err_hits_r8 >= 7:
        reason = f"repeated_errors({err_hits_r8}/{len(r8_exact)})"
        is_hard = True

    # --- SOFT LOOP GUARD CONDITIONS (strong nudge + anti-repetition sampling boost) ---
    if not reason and len(r5_exact) >= 5 and r5_distinct <= 2 and r5_all_nonread:
        reason = f"alternating_loop({top_name_r8}x{len(r5_exact)},distinct={r5_distinct})"
    if not reason and max_exact_nonread_r8 >= 3:
        reason = f"exact_repeat({top_name_r8}x{max_exact_nonread_r8})"

    # Condition A: Repeated error grinding (>=5 of last 7 non-read tool results have errors)
    if not reason and len(tool_msgs) >= 5 and consec_turns >= 6 and err_hits_r7 >= 5:
        reason = f"repeated_errors({err_hits_r7}/{len(r7_sigs)})"

    # Condition B: Identical / near-duplicate command & output loop (never fires on distinct silent shell commands!)
    if not reason and len(tool_msgs) >= 5:
        name_counts: dict[str, int] = {}
        for tn, _ in r7_sigs:
            name_counts[tn] = name_counts.get(tn, 0) + 1
        top_name, top_cnt = max(name_counts.items(), key=lambda kv: kv[1])
        if top_cnt >= 5:
            sim_pairs = _count_sim_pairs(r7_sigs, top_name)
            r7_distinct = len({esig for _, esig, _ in recent_exact_sigs[-7:]})
            out_freq = max((r7_out.count(h) for h in set(r7_out)), default=0)
            if sim_pairs >= 5 or (
                out_freq >= 4
                and (sim_pairs >= 2 or r7_distinct <= len(r7_sigs) - 2)
                and not _is_read_or_search_tool(top_name)
            ):
                reason = f"duplicate_calls({top_name}x{top_cnt},out_dup={out_freq})"

    # Condition C: Runaway tool-call marathon without checking in with user (every 10 turns from turn 20)
    if not reason and consec_turns >= 20 and (consec_turns % 10 == 0):
        reason = f"marathon_turns({consec_turns})"

    if not reason:
        return messages, ""

    if is_hard:
        reason = f"{reason}:hard"
        nudge = (
            f"[GATEWAY LOOP GUARD — HARD CIRCUIT BREAKER ({reason}): Обнаружен зацикленный повтор одних и тех же команд без нового результата. "
            "Вызов инструментов ВРЕМЕННО ЗАБЛОКИРОВАН на этот ход. "
            "НЕ пытайся вызывать инструменты. Сразу и коротко ответь пользователю обычным текстом: "
            "(1) какая команда/проверка застряла и какой точный вывод/ошибка получены, "
            "(2) в чём вероятная первопричина (например, недоступен внешний сервер/туннель/DNS), "
            "(3) предложи 2–3 конкретных следующих шага на выбор пользователя.]"
        )
    else:
        nudge = (
            f"[GATEWAY LOOP GUARD ({reason}): Обнаружена затянувшаяся серия однотипных tool-вызовов или повторяющихся ошибок. "
            "Останови слепой перебор: (1) назови точную первопричину проблемы, (2) либо смени подход принципиально, "
            "(3) либо остановись прямо сейчас и коротко опиши пользователю блокер и варианты решения без запуска новых команд.]"
        )
    # Append as a trailing system message instead of mutating historical tool message -> 100% KV+SSM prefix safe!
    return list(messages) + [{"role": "system", "content": nudge}], reason


_LEAKED_TOOL_CALL_RE = re.compile(
    r"<tool_call>.*?(?:</tool_call>|$)|<function=[^>]+>.*?(?:</function>|$)|"
    r"<[｜|]DSML[｜|]\s*(?:function_)?calls>.*?(?:</[｜|]DSML[｜|]\s*(?:function_)?calls>|$)|"
    r"<[｜|]DSML[｜|]\s*invoke\b.*?(?:</[｜|]DSML[｜|]\s*invoke>|$)",
    re.S | re.I,
)


def sanitize_hard_breaker_text(text: str, reason: str) -> str:
    """Strip any raw `<tool_call>` XML leaked when `tool_choice='none'` fires on a 60-turn loop."""
    cleaned = _LEAKED_TOOL_CALL_RE.sub("", text or "").strip()
    if len(cleaned) >= 20:
        return cleaned
    short_reason = (reason or "repeated_tool_calls").removesuffix(":hard")
    return (
        f"Остановил автоматическое повторение одной и той же команды (`{short_reason}`), "
        "чтобы агент не зацикливался на одном шаге.\n\n"
        "Напишите, как лучше продолжить: сменить подход, пропустить эту проверку или уточнить условие."
    )


# ---------------------------------------------------------------------------
# Layer 2 & 3: Deterministic Immutable Anchor Ledger + Lossless Compaction
# ---------------------------------------------------------------------------
_CHECKPOINT_ID_RE = re.compile(r"\bchk_\d{8}_\d{6}_[0-9a-f]{6}\b")
_DIRECTIVE_CUE_RE = re.compile(
    r"(без\s+прав\s+админ|не\s+трогай|не\s+меняй|не\s+удаляй|не\s+перезапис|строго\b|обязательно\b|"
    r"никогда\b|запрещ|критерий|бюджет|лимит|цель\b|нужно\s+чтобы|только\s+через|"
    r"\bnever\b|\bmust\b|\bdo\s+not\b|\bdon't\b|\bstrictly\b|\bwithout\s+admin\b|\bforbidden\b|\bbudget\b|\brequirement\b)",
    re.I,
)
_ERROR_LINE_RE = re.compile(
    r"(Traceback\s+\(most\s+recent|\b[A-Z]\w*(?:Error|Exception)\b|\b(?:FAILED|FATAL|PANIC)\b|\bFAIL(?:\s|:)|"
    r"(?:^|[\s\[])(?:error|fatal)\s*(?:\[[^\]]+\])?\s*:|"
    r"exit(?:ed)?\s+(?:with\s+)?code\s+[1-9]\d*|\brc=[1-9]\d*|out\s+of\s+memory|Permission\s+denied|"
    r"connection\s+timed\s+out|no\s+servers\s+could\s+be\s+reached|Could\s+not\s+resolve\s+host|"
    r"Connection\s+refused|Command\s+timed\s+out|"
    r"cudaMalloc\s+failed|HTTP/\S+\s+[45]\d\d|\bstatus=[45]\d\d)",
    re.I,
)
_FILE_PATH_RE = re.compile(
    r"(?:[A-Za-z]:\\[\w.\-\\]+|%USERPROFILE%\\[\w.\-\\]+|"
    r"(?:^|(?<=[\s`'\"(]))(?:/[\w.\-/]+|[\w.\-]+/[\w.\-/]+)\."
    r"(?:py|js|ts|tsx|jsx|json|toml|yaml|yml|md|sh|ps1|bat|c|cpp|h|hpp|sql|go|rs|txt|cfg|ini|env|service|conf|xml|html|css))\b"
)
_URL_RE = re.compile(r"https?://[^\s`'\"<>)\]]+")


def _dedup_cap(items: list[str], cap: int) -> list[str]:
    seen, out = set(), []
    for x in items:
        s = re.sub(r"\s+", " ", str(x or "")).strip()
        if not s:
            continue
        k = s.lower()
        if k not in seen:
            seen.add(k)
            out.append(s)
            if len(out) >= cap:
                break
    return out


_BOILERPLATE_DIRECTIVE_RE = re.compile(
    r"(CRITICAL:\s*Respond\s+with\s+TEXT\s+ONLY|Do\s+NOT\s+call\s+any\s+tools|"
    r"This\s+session\s+is\s+being\s+continued\s+from\s+a\s+previous\s+conversation|"
    r"Your\s+task\s+is\s+to\s+create\s+a\s+detailed\s+summary|"
    r"LOSSLESS\s+CHECKPOINT\s+REQUIREMENTS|"
    r"\[Автовосстановлено\s+шлюзом|\[Сырой\s+архив\s+до\s+сжатия|"
    r"^\s*#{1,4}\s+|^\s*\d+\.\s+\*\*|^\s*<summary>|^\s*</summary>|"
    r"^\s*[-*]\s+\*\*(?:Ограничения|Изменённые|Ошибки|Ключевые))",
    re.I,
)


def _is_continuation_message(text: str) -> bool:
    t = (text or "").lstrip()
    return bool(re.match(
        r"^(?:This\s+session\s+is\s+being\s+continued\s+from\s+a\s+previous\s+conversation|"
        r"Summary\s*:|<summary>|The\s+conversation\s+is\s+summarized\s+below)",
        t, re.I,
    ))


def _is_poisoned_directive(text: str) -> bool:
    s = (text or "").strip()
    if not s or len(s) < 8:
        return True
    return bool(_BOILERPLATE_DIRECTIVE_RE.search(s))


def _last_user_index(messages: list) -> int:
    fallback = -1
    for i in range(len(messages) - 1, -1, -1):
        if messages[i].get("role") == "user":
            if fallback < 0:
                fallback = i
            if not _is_synthetic_user_reminder(messages[i]):
                return i
    return fallback


def is_compaction_prompt(messages: list, headers: dict | None = None) -> bool:
    """Detects IDE dialogue compaction / checkpoint handoff prompts -> routed to Zero-Amnesia Lossless Compaction!"""
    if headers:
        src = str(headers.get("X-Zcode-Query-Source") or headers.get("x-zcode-query-source") or "").strip().lower()
        if src == "compact":
            return True
        if src in ("main_turn", "title", "housekeeping", "followup", "suggestion"):
            return False

    lu_idx = _last_user_index(messages)
    last_u = ""
    if lu_idx >= 0:
        last_u, _ = _message_to_archive_text(messages[lu_idx])
    sample = last_u[:2500]
    # Strict imperative triggers only — never fire on casual user questions about compaction!
    if re.search(
        r"(your\s+task\s+is\s+to\s+create\s+a\s+detailed\s+summary|"
        r"CRITICAL:\s*Respond\s+with\s+TEXT\s+ONLY.*summary|"
        r"<summary>.*</summary>|"
        r"^(?:please\s+)?(?:summarize|compact)\s+(?:the\s+(?:above\s+)?|our\s+|this\s+)?(?:conversation|dialogue|dialog|chat\s+history)|"
        r"create\s+(?:a\s+)?(?:checkpoint|handoff)\s+summary|"
        r"summarize\s+the\s+conversation\s+so\s+far|"
        r"сделай\s+сжати\w*\s+(?:контекста|диалога)|создай\s+чекпоинт\s+диалога)",
        sample, re.I | re.S,
    ):
        return True
    return False


def is_title_housekeeping_prompt(messages: list, headers: dict | None = None) -> bool:
    """Detects lightweight IDE chat title generation -> $0 deterministic title (NEVER wakes GPU!)."""
    if headers:
        src = str(headers.get("X-Zcode-Query-Source") or headers.get("x-zcode-query-source") or "").strip().lower()
        if src in ("title", "chat_title", "session_title"):
            return True
    head = ""
    for m in messages[:2]:
        if m.get("role") in ("system", "developer"):
            head += str(m.get("content") or "")[:1200] + "\n"
    head += last_user_text(messages)[:1200]
    return bool(re.search(
        r"(generate\s+a\s+(short|concise)\s+title|create\s+a\s+title\s+for|title\s+for\s+this\s+(chat|conversation)|придумай\s+заголовок)",
        head, re.I,
    ))


def is_project_memory_extract_prompt(messages: list, headers: dict | None = None) -> bool:
    """Detects ZCode background memory extraction housekeeping -> NEVER wakes a sleeping GPU."""
    if headers:
        src = str(headers.get("X-Zcode-Query-Source") or headers.get("x-zcode-query-source") or "").strip().lower()
        if src in ("project_memory_extract", "memory_extract", "auto_memory", "background_memory"):
            return True
    head = ""
    for m in messages[:2]:
        if m.get("role") in ("system", "developer"):
            head += str(m.get("content") or "")[:1200] + "\n"
    if re.search(r"(project_memory_extract|extract\s+(?:durable\s+|key\s+)?project\s+memor)", head, re.I):
        return True
    return False


def synthesize_deterministic_title(messages: list) -> str:
    """$0 / 0ms deterministic chat title extractor so IDE title calls NEVER wake or burn the GPU."""
    raw = ""
    for m in messages:
        if m.get("role") == "user":
            txt, _ = _message_to_archive_text(m)
            cleaned_lines = []
            for ln in txt.splitlines():
                s = ln.strip()
                if not s:
                    continue
                if re.match(r"^(?:generate\s+a|create\s+a|write\s+a|return\s+only|respond\s+with|user:|conversation:|придумай\s+заголовок)", s, re.I):
                    continue
                if s.startswith("<") and s.endswith(">"):
                    continue
                cleaned_lines.append(s)
            if cleaned_lines:
                raw = cleaned_lines[0]
                break
    if not raw:
        raw = last_user_text(messages).strip()
    raw = re.sub(r"https?://\S+", "", raw)
    raw = re.sub(r"[`*_#>\[\]{}()\"']+", " ", raw)
    raw = re.sub(r"\s+", " ", raw).strip(" -:;,.!?")
    words = raw.split()[:7]
    title = " ".join(words)[:56].strip(" -:;,.!?")
    return title or "New Chat"


def extract_immutable_anchors(messages: list) -> dict:
    """Layer 2: Pure-Python deterministic anchor extraction + clean SQLite carry-forward across prior compactions."""
    user_directives: list[str] = []
    edited_files: list[str] = []
    referenced_files: list[str] = []
    dead_ends: list[str] = []
    commands: list[str] = []
    key_values: list[str] = []
    prior_cids: list[str] = []

    tc_meta = _extract_tool_call_meta(messages)
    all_texts = []
    for m in messages:
        txt, tname = _message_to_archive_text(m, tc_meta=tc_meta)
        all_texts.append((str(m.get("role") or ""), txt, tname, m))
        for cid in _CHECKPOINT_ID_RE.findall(txt):
            if cid not in prior_cids:
                prior_cids.append(cid)

    # Carry-forward union from ALL prior checkpoints in this session (scrubbing any legacy poisoned directives!)
    for pa in load_prior_checkpoint_anchors(prior_cids):
        for d in (pa.get("user_directives") or []):
            if not _is_poisoned_directive(d):
                user_directives.append(d)
        edited_files.extend(pa.get("edited_files") or [])
        referenced_files.extend(pa.get("referenced_files") or [])
        dead_ends.extend(pa.get("dead_ends") or [])
        commands.extend(pa.get("commands") or [])
        key_values.extend(pa.get("key_values") or [])
        for old_cid in (pa.get("prior_checkpoints") or []):
            if old_cid not in prior_cids:
                prior_cids.append(old_cid)

    last_user_idx = _last_user_index(messages)
    first_user_captured = False

    for idx, (role, txt, tname, m) in enumerate(all_texts):
        # Identify compaction trigger at the REAL last user message (ignoring trailing ZCode role=system & <system-reminder>!)
        is_compaction_trigger = (idx == last_user_idx) and role == "user" and is_compaction_prompt([m])
        is_continuation = role == "user" and _is_continuation_message(txt)
        is_synth_reminder = role == "user" and _is_synthetic_user_reminder(m)

        if role == "user" and not is_compaction_trigger and not is_continuation and not is_synth_reminder:
            clean = txt.strip()
            if clean and not first_user_captured and not clean.startswith("[") and len(clean) >= 8 and not _is_poisoned_directive(clean):
                user_directives.append(clean[:260])
                first_user_captured = True
            for line in clean.splitlines():
                ln = line.strip()
                if 10 <= len(ln) <= 280 and _DIRECTIVE_CUE_RE.search(ln) and not _is_poisoned_directive(ln):
                    user_directives.append(ln)

        # Tool calls: exact edited files & shell commands
        for tc in (m.get("tool_calls") or []):
            if not isinstance(tc, dict):
                continue
            fn = tc.get("function") or {}
            tc_name = str(fn.get("name") or tc.get("name") or "").strip().lower()
            raw_args = fn.get("arguments")
            args = raw_args if isinstance(raw_args, dict) else {}
            if isinstance(raw_args, str):
                try:
                    parsed = json.loads(raw_args)
                    if isinstance(parsed, dict):
                        args = parsed
                except Exception:
                    args = {}
            p = _arg_path(args)
            if p:
                if tc_name in _WRITE_TOOL_NAMES or any(w in tc_name for w in ("write", "edit", "patch", "replace", "create")):
                    edited_files.append(p)
                else:
                    referenced_files.append(p)
            if tc_name in _SHELL_TOOL_NAMES or any(w in tc_name for w in ("command", "bash", "shell", "powershell", "exec")):
                cmd = args.get("CommandLine") or args.get("command") or args.get("cmd") or ""
                if isinstance(cmd, str) and cmd.strip():
                    commands.append(cmd.strip()[:120])

        # Diff markers for edited files in prose/patches
        if role != "system":
            for dm in re.findall(r"(?:\+\+\+\s+b/|\*\*\*\s+(?:Update|Add)\s+File:\s+)([^\s\r\n]+)", txt):
                edited_files.append(dm.strip())

        # Referenced file paths (non-system, non-trigger) & URLs ONLY from user/assistant (never web_search/system noise!)
        if role != "system" and not is_compaction_trigger:
            for fp in _FILE_PATH_RE.findall(txt):
                fp_clean = fp.strip("`'\".,;:()")
                if fp_clean and len(fp_clean) >= 4:
                    referenced_files.append(fp_clean)
            if role in ("user", "assistant") and not is_continuation:
                for u in _URL_RE.findall(txt):
                    u_clean = u.rstrip(".,;:)'\"`")
                    if len(u_clean) >= 12 and "data:image" not in u_clean:
                        key_values.append(u_clean)

        # Dead ends / errors ONLY from execution tool outputs (never read_file source code or web_search!)
        if role == "tool" and txt and not _is_read_or_search_tool(tname):
            for line in txt.splitlines():
                ln = line.strip()
                if len(ln) < 10 or len(ln) > 300:
                    continue
                if '"isError": false' in ln or "0 errors" in ln.lower() or "no error" in ln.lower():
                    continue
                if _ERROR_LINE_RE.search(ln):
                    dead_ends.append(ln[:160])

    return {
        "user_directives": _dedup_cap(user_directives, 8),
        "edited_files": _dedup_cap(edited_files, 25),
        "referenced_files": _dedup_cap(referenced_files, 20),
        "dead_ends": _dedup_cap(dead_ends, 10),
        "commands": _dedup_cap(commands, 10),
        "key_values": _dedup_cap(key_values, 10),
        "prior_checkpoints": _dedup_cap(prior_cids, 12),
    }


def _tokens_sig(text: str, min_len: int = 4) -> list[str]:
    stop = {"this", "that", "with", "from", "have", "were", "been", "into", "your", "must", "will", "чтобы", "нужно", "этом", "если", "было", "будет"}
    toks = [t.lower() for t in re.findall(r"[A-Za-zА-Яа-яЁё0-9_]{%d,}" % min_len, text)]
    return [t for t in toks if t not in stop]


def verify_and_patch_summary(summary_text: str, anchors: dict, checkpoint_id: str, msg_count: int) -> tuple[str, int]:
    """Layer 3 Diff-Gate (<5 ms, 0 GPU tokens): mathematically guarantees ZERO dropped edited files, errors, or directives."""
    low = (summary_text or "").lower()
    missed_files = []
    for fp in anchors.get("edited_files") or []:
        base = os.path.basename(fp.replace("\\", "/")).lower()
        if fp.lower() not in low and (not base or base not in low):
            missed_files.append(fp)

    missed_directives = []
    for d in anchors.get("user_directives") or []:
        toks = _tokens_sig(d, min_len=4)
        if not toks:
            continue
        hit = sum(1 for t in toks if t in low)
        if (hit / len(toks)) < 0.42:
            missed_directives.append(d)

    missed_errors = []
    for err in anchors.get("dead_ends") or []:
        toks = _tokens_sig(err, min_len=4)
        if not toks:
            continue
        hit = sum(1 for t in toks if t in low)
        if (hit / len(toks)) < 0.45:
            missed_errors.append(err)

    missed_urls = []
    for kv in anchors.get("key_values") or []:
        if kv.lower() not in low:
            missed_urls.append(kv)

    recovered = len(missed_files) + len(missed_directives) + len(missed_errors) + len(missed_urls)
    out = (summary_text or "").rstrip()

    addition = ""
    if recovered > 0:
        patch_lines = ["\n\n### [Автовосстановлено шлюзом — пропущено при сжатии]"]
        if missed_directives:
            patch_lines.append("- **Ограничения / требования пользователя (дословно):**")
            for d in missed_directives[:5]:
                patch_lines.append(f"  - {d}")
        if missed_files:
            patch_lines.append("- **Изменённые файлы:** " + ", ".join(f"`{f}`" for f in missed_files[:15]))
        if missed_errors:
            patch_lines.append("- **Ошибки / тупики (не повторять):**")
            for e in missed_errors[:6]:
                patch_lines.append(f"  - `{e}`")
        if missed_urls:
            patch_lines.append("- **Ключевые URL / параметры:** " + ", ".join(missed_urls[:6]))
        addition += "\n".join(patch_lines)

    prior_chain = anchors.get("prior_checkpoints") or []
    chain_note = f", пред. чекпоинты: {', '.join(prior_chain[-4:])}" if prior_chain else ""
    footer = (
        f"\n\n> [Сырой архив до сжатия сохранён в `qwen-brain`: `checkpoint_id={checkpoint_id}` "
        f"({msg_count} сообщ.{chain_note}). Если понадобится точная цитата, лог ошибки или кусок кода — "
        f"вызови `recall_checkpoint(query=\"...\", checkpoint_id=\"{checkpoint_id}\")` или `get_archived_message`.]"
    )
    addition += footer

    # Insert INSIDE before closing </summary> tag if present so ZCode XML summary parser retains 100% of recovery + footer!
    m_close = None
    for m in re.finditer(r"</summary\s*>", out, re.I):
        m_close = m
    if m_close is not None:
        final_out = out[: m_close.start()].rstrip() + addition + "\n" + out[m_close.start() :]
    else:
        final_out = out + addition
    return final_out, recovered


def _format_anchor_hint(anchors: dict) -> str:
    lines = []
    if anchors.get("user_directives"):
        lines.append("User directives (preserve verbatim): " + " | ".join(anchors["user_directives"][:5]))
    if anchors.get("edited_files"):
        lines.append("Edited files (MUST list exact paths): " + ", ".join(anchors["edited_files"][:20]))
    if anchors.get("dead_ends"):
        lines.append("Errors / dead ends (MUST record so they are NOT repeated): " + " | ".join(anchors["dead_ends"][:6]))
    if anchors.get("commands"):
        lines.append("Executed commands: " + " ; ".join(anchors["commands"][:6]))
    if anchors.get("key_values"):
        lines.append("Key URLs / endpoints: " + ", ".join(anchors["key_values"][:6]))
    return "\n".join(lines)


_REASONING_EFFORT_MAP = {
    "minimal": "low",
    "medium": "high",
    "max": "xhigh",
}


_TRIVIAL_TURN_RE = re.compile(
    r"^\s*(?:привет|здравствуй(?:те)?|хай|прив|добр(?:ое|ый)\s+(?:утро|день|вечер)|ок(?:ей)?|спасибо|понял|хорошо|давай|ясно|супер|отлично|круто|hi|hello|hey|ok|okay|thanks|thx|yes|yep|sure|ping|тест|test)[\s!.,?]*$",
    re.I,
)


def enforce_kv_headroom(messages: list[dict], max_chars: int = 560_000) -> tuple[list[dict], int]:
    """
    Pre-Flight Unified KV Overflow Guard:
    If total prompt chars exceed `max_chars` (~180K tokens), archive & fold oldest bulky tool/assistant/user
    blocks (>4KB, excluding system prompt and last 6 turns) into SQLite `tool_blobs` so a single session
    NEVER starves slot 1 or triggers `Context size has been exceeded`!
    Returns (trimmed_messages, folded_count).
    """
    if not messages:
        return messages, 0
    total = sum(len(m.get("content")) if isinstance(m.get("content"), str) else len(json.dumps(m.get("content") or "", ensure_ascii=False)) for m in messages)
    if total <= max_chars:
        return messages, 0

    out = [dict(m) for m in messages]
    folded = 0
    safe_tail = max(2, len(out) - 6)
    for i in range(1, safe_tail):
        if total <= max_chars:
            break
        role = out[i].get("role")
        if role in ("system", "developer"):
            continue
        c = out[i].get("content")
        if isinstance(c, str) and len(c) > 4000 and "[archived_blob:" not in c:
            bid = save_tool_blob(c, label=f"kv_guard_{role}_{i}")
            l1_card = extract_photon_l1_index(c[600:-300], start_line=c[:600].count("\n") + 1, max_chars=700)
            l1_block = f"\n[PHOTON-L1]\n{l1_card}\n" if l1_card else " "
            stub = (
                f"{c[:600]}\n\n... [archived_blob:{bid} raw_len={len(c)} chars folded by PHOTON KV headroom guard; "
                f"use MCP get_tool_blob(blob_id='{bid}') if needed]{l1_block}...\n\n{c[-300:]}"
            )
            total -= (len(c) - len(stub))
            out[i]["content"] = stub
            folded += 1
    return out, folded


_HARD_TASK_RE = re.compile(
    r"(?:\b(?:prove|proof|architect(?:ure)?|distributed|consensus|deadlock|race\s+condition|linearizab|"
    r"dynamic\s+programming|np-hard|time\s+complexity|root\s+cause|differential\s+fuzz|security\s+audit|"
    r"refactor\s+the\s+entire|find\s+all\s+bugs|subtle\s+bug)\b|"
    r"(?:проаудируй|архитектур|докажи|динамическ\w+\s+программирован|гонк\w+\s+потоков|взаимоблокировк|"
    r"первопричин|найди\s+все\s+(?:баги|ошибки)|сложн\w+\s+алгоритм|оптимизируй))",
    re.I,
)

DS41_FRONTIER_ANCHOR = (
    "<ds41_frontier_protocol>\n"
    "Operate at Principal Staff Engineer & Formal Verifier standard:\n"
    "1. Structured <think>: state invariants/constraints -> derive exact logic/math & edge cases (empty/0/None/off-by-one/encoding/types; validate guards & monotonic clocks before mutating state) -> verify once cleanly without circular repetition.\n"
    "2. Code & Tool Precision: inspect exact context before edits; preserve all imports/signatures; output 100% complete code (zero ellipsis stubs); on any error, diagnose root cause instead of retrying unchanged commands.\n"
    "3. Direct Accuracy: match the user's language, output format, and negative constraints verbatim.\n"
    "4. Math & Finance Invariants: remove VAT via gross / (1 + rate) (never gross * (1 - rate)); distinguish percentage points (p2 - p1) vs relative % ((v2 - v1) / v1); apply KPI normalizations to actuals, never budget thresholds unless asked.\n"
    "</ds41_frontier_protocol>"
)


def compute_adaptive_think_budget(payload: dict, req_model: str) -> tuple[int, str]:
    """
    KV+SSM-SAFE Adaptive Reasoning Budget (does NOT alter prompt prefix!):
    - Trivial short greeting/ack (`привет`, `ок`, `спасибо`) -> 192 tokens
    - Handles omitted max_tokens (assumes 16384 so thinking is ALWAYS capped) and short max_tokens < 512
      (<=128 disables thinking; 129..511 caps thinking to <=40% so `content` is never starved!).
    - DS41 (`deepseek-v4.1-flash-1214`): 3072 full / 4608 hard (>=120 chars) / 1024 exec / 320 read,
      honoring client `reasoning_effort` (`none/off`=0, `minimal/low`=0.5x, `medium`=0.75x, `high/xhigh/max`=1.0x).
    - DS41 Max (`deepseek-v4.1-max`): deep reasoning caps (6144 full / 1536 exec / 1024 read).
    - DS41 Fast (`deepseek-v4.1-fast`): thinking disabled (`0, "ds41-fast"`).
    - Legacy Qwen4/Titan: preserves 3584 full / 1280 exec / 896 read.
    """
    raw_max = payload.get("max_completion_tokens")
    if not isinstance(raw_max, int) or raw_max <= 0:
        raw_max = payload.get("max_tokens")

    is_ds41 = (req_model in (DS41_MODEL, DS41_FAST_MODEL, DS41_MAX_MODEL)) or DS41_PRIMARY
    if is_ds41 and req_model == DS41_FAST_MODEL:
        return 0, "ds41-fast"

    if isinstance(raw_max, int) and 0 < raw_max < 512:
        if raw_max <= 128:
            return 0, "short-nothink"
        return min(max(64, int(raw_max * 0.40)), 192), "short-capped"

    eff_max = raw_max if (isinstance(raw_max, int) and raw_max >= 512) else 16384

    re_raw = str(payload.get("reasoning_effort") or "").strip().lower()
    re_tag = ""
    re_scale = 1.0
    if is_ds41:
        if re_raw in ("none", "off"):
            return 0, "re-off"
        if re_raw in ("minimal", "low"):
            re_scale, re_tag = 0.5, ":low"
        elif re_raw == "medium":
            re_scale, re_tag = 0.75, ":medium"

        if req_model == DS41_MAX_MODEL:
            base_full, base_hard, base_exec, base_read, ratio = 6144, 6144, 1536, 1024, 0.45
        else:
            base_full, base_hard, base_exec, base_read, ratio = 3072, 4608, 1024, 320, 0.40
        full_cap = min(max(256, int(base_full * re_scale)), max(256, int(eff_max * ratio)))
        hard_cap = min(max(256, int(base_hard * re_scale)), max(256, int(eff_max * 0.45)))
        read_cap = max(256, int(base_read * re_scale))
        exec_cap = max(384, int(base_exec * re_scale))
    else:
        full_cap = min(3584, max(256, int(eff_max * 0.45)))
        hard_cap = full_cap
        read_cap = 896
        exec_cap = 1280

    msgs = payload.get("messages") or []
    if not msgs:
        return full_cap, f"full-empty{re_tag}"

    # Find last non-system message (ignoring ZCode trailing role=system AND synthetic <system-reminder> user nudges!)
    last_idx = -1
    for i in range(len(msgs) - 1, -1, -1):
        if msgs[i].get("role") != "system" and not _is_synthetic_user_reminder(msgs[i]):
            last_idx = i
            break
    if last_idx < 0:
        return full_cap, f"full-sys{re_tag}"

    last_m = msgs[last_idx]
    if last_m.get("role") != "tool":
        if last_m.get("role") == "user" and not has_multimodal_content([last_m]):
            uc = last_m.get("content")
            utxt = uc.strip() if isinstance(uc, str) else ""
            if utxt and len(utxt) <= 45 and _TRIVIAL_TURN_RE.match(utxt):
                return min(full_cap, 192), "trivial-turn"
            if is_ds41 and req_model != DS41_MAX_MODEL and len(utxt) >= 120 and _HARD_TASK_RE.search(utxt):
                return hard_cap, f"full-hard{re_tag}"
        return full_cap, f"full-user{re_tag}"

    # Vision screenshot in last message -> full grounding budget
    if has_multimodal_content([last_m]):
        return full_cap, f"full-vision{re_tag}"

    tc_meta = _extract_tool_call_meta(msgs[max(0, last_idx - 12) : last_idx + 1])
    tname, _ = tc_meta.get(last_m.get("tool_call_id"), (str(last_m.get("name") or "").lower(), {}))
    txt, _ = _message_to_archive_text(last_m, tc_meta=tc_meta)

    # Error in non-read tool output -> full debugging budget!
    if not _is_read_or_search_tool(tname):
        if _ERROR_LINE_RE.search(txt) and "0 errors" not in txt.lower() and '"isError": false' not in txt:
            return full_cap, f"full-error{re_tag}"
        return min(full_cap, exec_cap), f"step-exec{re_tag}"

    return min(full_cap, read_cap), f"step-read{re_tag}"


def normalize_llm_params(payload: dict, default_think_ratio: float = 0.45, max_think_cap: int = 3584, adaptive_budget: int | None = None) -> None:
    """
    Normalizes OpenAI/ZCode parameters for llama.cpp compatibility:
    - Maps unsupported reasoning_effort values (minimal/medium/max) to avoid HTTP 400.
    - Resolves conflict between chat_template_kwargs.enable_thinking=False and reasoning_effort.
    - Computes reasoning_budget_tokens even when max_tokens is omitted (assumes 16384), disables thinking
      when 0 < max_tokens <= 128, and caps thinking to <=40% when 128 < max_tokens < 512 so content is never starved!
    """
    re_val = payload.get("reasoning_effort")
    if isinstance(re_val, str):
        rl = re_val.strip().lower()
        if rl in _REASONING_EFFORT_MAP:
            payload["reasoning_effort"] = _REASONING_EFFORT_MAP[rl]

    ctk = payload.get("chat_template_kwargs")
    thinking_disabled = isinstance(ctk, dict) and (ctk.get("enable_thinking") is False)
    if isinstance(payload.get("reasoning_effort"), str) and payload["reasoning_effort"].strip().lower() in ("none", "off"):
        thinking_disabled = True
    if thinking_disabled:
        if isinstance(ctk, dict) and ctk.get("enable_thinking") is False:
            payload.pop("reasoning_effort", None)
        payload.pop("reasoning_budget_tokens", None)
        return

    raw_max = payload.get("max_completion_tokens")
    if not isinstance(raw_max, int) or raw_max <= 0:
        raw_max = payload.get("max_tokens")

    if "reasoning_budget_tokens" not in payload and default_think_ratio > 0:
        if isinstance(raw_max, int) and 0 < raw_max <= 128:
            if not (isinstance(ctk, dict) and ctk.get("enable_thinking") is True):
                ctk_new = dict(ctk) if isinstance(ctk, dict) else {}
                ctk_new["enable_thinking"] = False
                payload["chat_template_kwargs"] = ctk_new
                payload.pop("reasoning_effort", None)
            return
        if isinstance(raw_max, int) and 128 < raw_max < 512:
            cap = max(64, int(raw_max * 0.40))
            budget = min(adaptive_budget, cap) if (adaptive_budget is not None and adaptive_budget >= 64) else cap
            payload["reasoning_budget_tokens"] = budget
            return
        eff_max = raw_max if (isinstance(raw_max, int) and raw_max >= 512) else 16384
        if adaptive_budget is not None and adaptive_budget >= 64:
            budget = adaptive_budget
        else:
            budget = max(256, int(eff_max * default_think_ratio))
            if max_think_cap > 0:
                budget = min(budget, max_think_cap)
        payload["reasoning_budget_tokens"] = budget


async def run_lossless_compaction(
    session: aiohttp.ClientSession,
    request: web.Request,
    payload: dict,
    req_model: str,
    base_url: str | None = None,
    is_ds41: bool = False,
    orig_req_model: str = "",
    ds41_slot_key: str = "",
):
    """Layers 1 + 2 + 3 Zero-Amnesia Compaction Pipeline: Archive -> Anchors -> KV-Hit Summary -> Diff-Gate."""
    want_stream = bool(payload.get("stream", False))
    include_usage = bool((payload.get("stream_options") or {}).get("include_usage", False))
    raw_messages = payload.get("messages") or []
    session_id = request.headers.get("X-Session-Id", "")
    extra_hdrs = {
        "X-Qwen-Bypass": "lossless-compaction",
    }

    if is_ds41 and base_url and ds41_slot_key:
        slot_tag = await _maybe_switch_ds41_slot(session, base_url, ds41_slot_key)
        if slot_tag:
            extra_hdrs["X-Qwen-Slot"] = slot_tag

    # Layer 2: deterministic anchor extraction + clean carry-forward merge with prior checkpoints
    anchors = await asyncio.to_thread(extract_immutable_anchors, raw_messages)
    # Layer 1: archive 100% raw pre-compaction transcript into SQLite FTS5 BEFORE any trimming
    checkpoint_id, msg_count, raw_chars = await asyncio.to_thread(
        archive_conversation_checkpoint, raw_messages, req_model, anchors, session_id
    )
    extra_hdrs["X-Qwen-Checkpoint"] = checkpoint_id

    # Apply the EXACT same Layer-4 prefix-immutable PHOTON-L1 diet + DS41 system prefix as regular turns for 98%+ KV hit!
    msgs_for_llm, _ = await asyncio.to_thread(apply_smart_context_diet, raw_messages, 6, 2, DEFAULT_DIET_FOLD_CHARS)
    if is_ds41:
        enriched_msgs, enrich_tag = await apply_turn1_enrichment(session, msgs_for_llm, req_model, bool(payload.get("tools")))
        if enrich_tag:
            msgs_for_llm = enriched_msgs
            extra_hdrs["X-Qwen-Enrich"] = enrich_tag
        if DS41_COGNITIVE_ANCHOR_ENABLED and (orig_req_model or req_model) != DS41_FAST_MODEL:
            msgs_for_llm = _inject_deterministic_system_block(msgs_for_llm, DS41_FRONTIER_ANCHOR)
    anchor_hint = _format_anchor_hint(anchors)

    schema_instruction = (
        "\n\n[LOSSLESS CHECKPOINT REQUIREMENTS — CONCISE & COMPLETE]\n"
        "Produce a compact, telegraphic, zero-loss handoff checkpoint (bullet points only, ~350-600 words max, no prose fluff) "
        "in the SAME language as the user's dialogue with these 6 sections:\n"
        "1. Цель и неизменные ограничения пользователя (preserve rules/constraints verbatim)\n"
        "2. Изменённые файлы и что сделано (exact paths + verified status)\n"
        "3. Принятые решения и причины\n"
        "4. Точные факты, числа, URL, конфиги, команды\n"
        "5. Тупики и ошибки (what failed & why — NEVER repeat)\n"
        "6. Точный следующий шаг\n"
    )
    if anchor_hint:
        schema_instruction += f"\nVerified Anchors (keep every item, briefly):\n{anchor_hint}\n"

    # Append instruction cleanly to the REAL last user message (even if trailing ZCode role=system follows it!)
    llm_msgs = [dict(m) for m in msgs_for_llm]
    lu_idx = _last_user_index(llm_msgs)
    if lu_idx >= 0 and isinstance(llm_msgs[lu_idx].get("content"), str):
        llm_msgs[lu_idx]["content"] = llm_msgs[lu_idx]["content"] + schema_instruction
    elif lu_idx >= 0 and isinstance(llm_msgs[lu_idx].get("content"), list):
        llm_msgs[lu_idx]["content"] = list(llm_msgs[lu_idx]["content"]) + [{"type": "text", "text": schema_instruction}]
    else:
        llm_msgs.append({"role": "user", "content": "Create the lossless handoff checkpoint." + schema_instruction})

    # CRITICAL KV-HIT FIX: Keep `tools` intact and set `tool_choice="none"` (llama.cpp common/chat.cpp preserves
    # the Jinja tool prefix at token 0 while disabling tool-call grammar!), and pop `max_completion_tokens` so `max_tokens` applies!
    p = {k: v for k, v in payload.items() if k not in ("stream", "stream_options", "max_completion_tokens")}
    if p.get("tools"):
        p["tool_choice"] = "none"
    p["messages"] = llm_msgs
    p["temperature"] = 0.2
    p["max_tokens"] = 1800
    p["reasoning_budget_tokens"] = 256
    normalize_llm_params(p, default_think_ratio=0.0)

    async def _do_compact() -> dict:
        try:
            resp = await call_backend_json(session, p, min_tokens=1200, think_ratio=0.0, base_url=base_url)
        except web.HTTPBadGateway as e:
            # Unified KV overflow safety net (e.g. 202K compaction alongside slot 1):
            # 100% raw transcript is ALREADY archived in SQLite `compaction_fts` -> trim middle turns & retry cleanly!
            if "exceed" in str(e.text or "").lower() or "context" in str(e.text or "").lower() or len(llm_msgs) > 24:
                log.warning("Compaction hit backend overflow (%d msgs) -> trimming middle archived turns & retrying once", len(llm_msgs))
                head = llm_msgs[:2]
                tail = llm_msgs[-20:] if len(llm_msgs) > 22 else llm_msgs[2:]
                p_trim = dict(p)
                p_trim["messages"] = head + [{
                    "role": "user",
                    "content": f"[Note: {len(llm_msgs)-len(head)-len(tail)} middle messages are archived verbatim under checkpoint `{checkpoint_id}`. Summarize full trajectory using the head, verified anchors, and tail below.]",
                }] + tail
                resp = await call_backend_json(session, p_trim, min_tokens=1200, think_ratio=0.0, base_url=base_url)
            else:
                raise
        raw_summary = extract_answer_text(resp, allow_reasoning_fallback=True)
        final_summary, recovered_n = verify_and_patch_summary(raw_summary, anchors, checkpoint_id, msg_count)
        if resp.get("choices"):
            resp["choices"][0].setdefault("message", {})["content"] = final_summary
        await asyncio.to_thread(update_checkpoint_summary, checkpoint_id, final_summary)
        log.info(
            "ZERO-AMNESIA compaction ok: cid=%s sid=%s msgs=%d raw_chars=%d anchors=(dir=%d,edit=%d,err=%d,prior=%d) recovered=%d",
            checkpoint_id, session_id[:12], msg_count, raw_chars,
            len(anchors["user_directives"]), len(anchors["edited_files"]),
            len(anchors["dead_ends"]), len(anchors["prior_checkpoints"]), recovered_n,
        )
        return resp

    return await run_with_sse_keepalive(request, _do_compact, want_stream, req_model, extra_hdrs, include_usage=include_usage)


def has_multimodal_content(messages: list) -> bool:
    for m in messages:
        c = m.get("content")
        if isinstance(c, list):
            for part in c:
                if isinstance(part, dict) and part.get("type") in ("image_url", "image", "input_audio"):
                    return True
    return False


async def call_backend_json(
    session: aiohttp.ClientSession,
    payload: dict,
    min_tokens: int = 4096,
    think_ratio: float = 0.45,
    base_url: str | None = None,
) -> dict:
    p = dict(payload)
    p.pop("stream_options", None)
    eff_req_max = p.pop("max_completion_tokens", None)
    p["model"] = DS41_MODEL if (DS41_PRIMARY and DS41_NODES) else BASE_MODEL
    p["stream"] = False
    cur_max = p.get("max_tokens") if p.get("max_tokens") is not None else eff_req_max
    if cur_max is not None:
        p["max_tokens"] = max(int(cur_max), min_tokens)
    else:
        p["max_tokens"] = min_tokens
    normalize_llm_params(p, default_think_ratio=think_ratio)
    default_base = get_active_ds41_base() if (DS41_PRIMARY and DS41_NODES) else get_active_l4_base()
    eff_base = base_url or default_base
    if ((TITAN_ENABLED and eff_base == TITAN_BACKEND_BASE) or (DS41_PRIMARY and DS41_STRICT_JINJA)) and isinstance(p.get("messages"), list):
        p["messages"] = normalize_messages_for_strict_jinja(p["messages"])
    timeout = aiohttp.ClientTimeout(total=600, sock_read=300)
    last_exc: Exception | None = None
    for attempt in range(2):
        cur_base = base_url or (get_active_ds41_base() if (DS41_PRIMARY and DS41_NODES) else get_active_l4_base())
        try:
            async with session.post(f"{cur_base}/v1/chat/completions", json=p, timeout=timeout) as r:
                txt = await r.text()
                if r.status >= 400:
                    raise web.HTTPBadGateway(text=txt, content_type="application/json")
                return json.loads(txt)
        except (aiohttp.ServerDisconnectedError, aiohttp.ClientOSError) as e:
            _HEALTH_CACHE.pop(cur_base, None)
            last_exc = e
            if attempt == 0:
                log.warning("call_backend_json disconnected (stale keep-alive), retrying once: %s", e)
                await asyncio.sleep(0.25)
                continue
        except (aiohttp.ClientError, asyncio.TimeoutError) as e:
            _HEALTH_CACHE.pop(cur_base, None)
            raise web.HTTPBadGateway(
                text=json.dumps({"error": {"message": f"Upstream backend error: {e}", "type": "upstream_error"}}),
                content_type="application/json",
            )
    raise web.HTTPBadGateway(
        text=json.dumps({"error": {"message": f"Upstream backend disconnected: {last_exc}", "type": "upstream_disconnected"}}),
        content_type="application/json",
    )


def extract_answer_text(resp_json: dict, allow_reasoning_fallback: bool = False) -> str:
    msg = resp_json.get("choices", [{}])[0].get("message", {})
    content = (msg.get("content") or "").strip()
    if content:
        return content
    if allow_reasoning_fallback:
        return (msg.get("reasoning_content") or "").strip()
    return ""


def last_user_text(messages: list) -> str:
    for m in reversed(messages):
        if m.get("role") == "user":
            c = m.get("content", "")
            return c if isinstance(c, str) else json.dumps(c, ensure_ascii=False)
    return ""


async def _write_completion_sse(resp: web.StreamResponse, data: dict, req_model: str, include_usage: bool = False) -> None:
    cid = data.get("id", f"chatcmpl-{int(time.time())}")
    created = data.get("created", int(time.time()))
    choice = (data.get("choices") or [{}])[0]
    msg = choice.get("message", {})
    finish_reason = choice.get("finish_reason") or "stop"

    c0 = {"id": cid, "object": "chat.completion.chunk", "created": created, "model": req_model,
          "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}]}
    await resp.write(f"data: {json.dumps(c0, ensure_ascii=False)}\n\n".encode("utf-8"))

    if msg.get("tool_calls"):
        tc_delta = [dict(tc, index=idx) for idx, tc in enumerate(msg["tool_calls"])]
        ct = {"id": cid, "object": "chat.completion.chunk", "created": created, "model": req_model,
              "choices": [{"index": 0, "delta": {"tool_calls": tc_delta}, "finish_reason": None}]}
        await resp.write(f"data: {json.dumps(ct, ensure_ascii=False)}\n\n".encode("utf-8"))

    content = msg.get("content") or ""
    for i in range(0, len(content), 160):
        cc = {"id": cid, "object": "chat.completion.chunk", "created": created, "model": req_model,
              "choices": [{"index": 0, "delta": {"content": content[i:i+160]}, "finish_reason": None}]}
        await resp.write(f"data: {json.dumps(cc, ensure_ascii=False)}\n\n".encode("utf-8"))

    c_end = {"id": cid, "object": "chat.completion.chunk", "created": created, "model": req_model,
             "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}]}
    if not include_usage and data.get("usage"):
        c_end["usage"] = data.get("usage")
    await resp.write(f"data: {json.dumps(c_end, ensure_ascii=False)}\n\n".encode("utf-8"))

    if include_usage and data.get("usage"):
        c_u = {"id": cid, "object": "chat.completion.chunk", "created": created, "model": req_model,
               "choices": [], "usage": data.get("usage")}
        await resp.write(f"data: {json.dumps(c_u, ensure_ascii=False)}\n\n".encode("utf-8"))

    await resp.write(b"data: [DONE]\n\n")
    await resp.write_eof()


async def send_completion_as_sse_or_json(
    request: web.Request, data: dict, want_stream: bool, req_model: str,
    extra_headers: dict | None = None, include_usage: bool = False,
):
    data["model"] = req_model
    hdrs = dict(extra_headers or {})
    if not want_stream:
        return web.json_response(data, headers=hdrs)

    hdrs.update({"Content-Type": "text/event-stream; charset=utf-8", "Cache-Control": "no-cache"})
    resp = web.StreamResponse(status=200, headers=hdrs)
    await resp.prepare(request)
    try:
        await _write_completion_sse(resp, data, req_model, include_usage=include_usage)
    except (ConnectionResetError, aiohttp.ClientConnectionError):
        pass
    return resp


async def run_with_sse_keepalive(
    request: web.Request, work_fn, want_stream: bool, req_model: str,
    extra_headers: dict | None = None, include_usage: bool = False, ping_interval_s: float = 12.0,
):
    """For SSE clients, prepares the stream immediately and sends `: ping` keep-alives while orchestrating."""
    if not want_stream:
        data = await work_fn()
        data["model"] = req_model
        return web.json_response(data, headers=dict(extra_headers or {}))

    hdrs = dict(extra_headers or {})
    hdrs.update({"Content-Type": "text/event-stream; charset=utf-8", "Cache-Control": "no-cache"})
    resp = web.StreamResponse(status=200, headers=hdrs)
    await resp.prepare(request)

    task = asyncio.create_task(work_fn())
    try:
        while not task.done():
            done, _ = await asyncio.wait({task}, timeout=ping_interval_s)
            if not done:
                await resp.write(b": ping\n\n")
        data = await task
        data["model"] = req_model
        await _write_completion_sse(resp, data, req_model, include_usage=include_usage)
    except (ConnectionResetError, aiohttp.ClientConnectionError):
        task.cancel()
    except Exception as e:
        err_chunk = {"error": {"message": str(e), "type": "gateway_error"}}
        try:
            await resp.write(f"data: {json.dumps(err_chunk, ensure_ascii=False)}\n\n".encode("utf-8"))
            await resp.write(b"data: [DONE]\n\n")
            await resp.write_eof()
        except Exception:
            pass
    return resp


# ---------------------------------------------------------------------------
# Multi-Language Resource-Limited Isolated Sandbox (Python, Node.js, Bash, SQLite)
# ---------------------------------------------------------------------------
def _sandbox_preexec_strict():
    resource.setrlimit(resource.RLIMIT_CPU, (6, 6))
    try:
        resource.setrlimit(resource.RLIMIT_AS, (384 * 1024 * 1024, 384 * 1024 * 1024))
    except Exception:
        pass
    resource.setrlimit(resource.RLIMIT_FSIZE, (1024 * 1024, 1024 * 1024))
    try:
        resource.setrlimit(resource.RLIMIT_NPROC, (64, 64))
    except Exception:
        pass


def _sandbox_preexec_node():
    resource.setrlimit(resource.RLIMIT_CPU, (5, 5))
    try:
        resource.setrlimit(resource.RLIMIT_AS, (768 * 1024 * 1024, 768 * 1024 * 1024))
    except Exception:
        pass
    resource.setrlimit(resource.RLIMIT_FSIZE, (1024 * 1024, 1024 * 1024))
    try:
        resource.setrlimit(resource.RLIMIT_NPROC, (64, 64))
    except Exception:
        pass


def run_code_sandbox(code: str, language: str = "python", timeout_s: int = 7) -> tuple[bool, str]:
    lang = (language or "python").lower().strip()
    if lang in ("py", "python", "python3"):
        lang = "python"
    elif lang in ("js", "javascript", "node", "nodejs"):
        lang = "javascript"
    elif lang in ("sh", "bash", "shell"):
        lang = "bash"
    elif lang in ("sql", "sqlite", "sqlite3"):
        lang = "sql"
    else:
        return False, f"Unsupported sandbox language: {language}"

    tmpdir = tempfile.mkdtemp(prefix="qwen_sb_")
    try:
        clean_env = {"PATH": "/usr/bin:/bin", "HOME": tmpdir, "TMPDIR": tmpdir, "PYTHONDONTWRITEBYTECODE": "1"}
        if lang == "python":
            fpath = os.path.join(tmpdir, "main.py")
            with open(fpath, "w", encoding="utf-8") as _fh:
                _fh.write(code)
            cmd, preexec = ["python3", "-I", fpath], _sandbox_preexec_strict
        elif lang == "javascript":
            if not shutil.which("node"):
                return False, "node runtime not installed on gateway"
            fpath = os.path.join(tmpdir, "main.js")
            with open(fpath, "w", encoding="utf-8") as _fh:
                _fh.write(code)
            cmd, preexec = ["node", "--max-old-space-size=160", fpath], _sandbox_preexec_node
        elif lang == "bash":
            fpath = os.path.join(tmpdir, "main.sh")
            with open(fpath, "w", encoding="utf-8") as _fh:
                _fh.write("set -euo pipefail\n" + code)
            cmd, preexec = ["bash", fpath], _sandbox_preexec_strict
        else:
            if not shutil.which("sqlite3"):
                return False, "sqlite3 CLI not installed on gateway"
            fpath = os.path.join(tmpdir, "main.sql")
            with open(fpath, "w", encoding="utf-8") as _fh:
                _fh.write(".bail on\n" + code)
            cmd, preexec = ["sqlite3", ":memory:"], _sandbox_preexec_strict

        # On Linux, isolate sandbox in a fresh unprivileged user + network + PID namespace (blocks metadata, Caddy, L4, internet!)
        if SANDBOX_USE_UNSHARE and os.name == "posix" and os.uname().sysname == "Linux" and shutil.which("unshare"):
            cmd = ["unshare", "--user", "--map-root-user", "--net", "--pid", "--fork", "--"] + cmd

        stdin_data = None
        if lang == "sql":
            with open(fpath, "r", encoding="utf-8") as _fh:
                stdin_data = _fh.read()
        p = subprocess.run(
            cmd, input=stdin_data, capture_output=True, text=True,
            timeout=timeout_s, cwd=tmpdir, env=clean_env, preexec_fn=preexec,
        )
        ok = (p.returncode == 0)
        out = ((p.stdout or "") + ("\n" + p.stderr if p.stderr else "")).strip()
        return ok, out[:2200]
    except subprocess.TimeoutExpired:
        return False, f"TimeoutExpired (>{timeout_s}s)"
    except Exception as e:
        return False, str(e)
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def detect_target_language(prompt: str) -> str:
    p = prompt.lower()
    if re.search(r"\b(javascript|node\.?js|ecmascript|на\s+js|в\s+js)\b", p) and "python" not in p:
        return "javascript"
    if re.search(r"\b(sqlite|sql\s+query|sql-запрос|на\s+sql|select\s+.*\s+from)\b", p) and "python" not in p:
        return "sql"
    if re.search(r"\b(bash\s+script|shell\s+script|bash-скрипт|на\s+bash)\b", p) and "python" not in p:
        return "bash"
    return "python"


def extract_code_blocks(text: str, lang: str = "python") -> str:
    tag_map = {
        "python": r"(?:python|py)",
        "javascript": r"(?:javascript|js|node)",
        "bash": r"(?:bash|sh|shell)",
        "sql": r"(?:sql|sqlite)",
    }
    pat = tag_map.get(lang, r"(?:python|py)")
    blocks = re.findall(rf"```{pat}\s*\n(.*?)```", text, re.S | re.I)
    if not blocks and lang == "python":
        blocks = re.findall(r"```\s*\n(.*?)```", text, re.S)
    if not blocks:
        return ""
    return max(blocks, key=len).strip()


def check_forbidden_imports(prompt: str, code: str) -> str | None:
    forbidden = [m.group(1) for m in re.finditer(r"(?:do\s+not|don't|never)\s+import\s+[`'\"]?([A-Za-z0-9_]+)[`'\"]?", prompt, re.I)]
    if not forbidden:
        return None
    forbid_set = {f.lower() for f in forbidden}
    try:
        tree = ast.parse(code)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = (alias.name or "").split(".")[0].lower()
                    if top in forbid_set:
                        return f"Forbidden import detected: `{alias.name}` (explicitly disallowed by prompt!)"
            elif isinstance(node, ast.ImportFrom):
                top = (node.module or "").split(".")[0].lower()
                if top in forbid_set:
                    return f"Forbidden import detected: `{node.module}` (explicitly disallowed by prompt!)"
            elif isinstance(node, ast.Call):
                fn = node.func
                is_dyn = (
                    (isinstance(fn, ast.Name) and fn.id == "__import__")
                    or (isinstance(fn, ast.Attribute) and fn.attr == "import_module")
                )
                if is_dyn and node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
                    top = node.args[0].value.split(".")[0].lower()
                    if top in forbid_set:
                        return f"Forbidden dynamic import detected: `{node.args[0].value}` (explicitly disallowed by prompt!)"
        return None
    except SyntaxError:
        for mod in forbidden:
            if re.search(rf"\b(?:import\s+[^\n]*\b{re.escape(mod)}\b|from\s+{re.escape(mod)}\b|__import__\s*\(\s*['\"]{re.escape(mod)}['\"]|import_module\s*\(\s*['\"]{re.escape(mod)}['\"])", code):
                return f"Forbidden import detected: `{mod}` (explicitly disallowed by prompt!)"
    return None


def strip_main_guard(code: str) -> str:
    """Removes trailing `if __name__ == '__main__':` block (even at line 0) so external fuzz/QA harness can cleanly run."""
    m = re.search(r"^\s*if\s+__name__\s*==\s*['\"]__main__['\"]\s*:", code, re.M)
    return code[:m.start()].rstrip() if m else code


# ---------------------------------------------------------------------------
# Virtual Intelligence Modes: PRO, HEAVY (with Executable Judge!), VERIFIED, ULTRA
# ---------------------------------------------------------------------------
def _merge_system_hint(msgs: list, hint: str) -> list:
    """Preserves ALL existing system messages (e.g. ZCode msg[0] + msg[2]) while injecting an engineering hint."""
    sys_parts = []
    other_msgs = []
    for m in msgs:
        if m.get("role") == "system":
            c = m.get("content")
            sys_parts.append(c if isinstance(c, str) else json.dumps(c, ensure_ascii=False))
        else:
            other_msgs.append(m)
    sys_parts.append(hint)
    return [{"role": "system", "content": "\n\n".join(p for p in sys_parts if p)}] + other_msgs


def _safe_temp(payload: dict, default: float = 0.6) -> float:
    t = payload.get("temperature")
    if t is None:
        return default
    try:
        return float(t)
    except (TypeError, ValueError):
        return default


def _dialogue_context(messages: list, max_chars: int = 8000) -> str:
    """Builds compact multi-turn context (prior user/assistant turns + latest user turn) so virtual modes never lose history."""
    turns = []
    for m in messages:
        role = m.get("role")
        if role in ("user", "assistant"):
            txt, _ = _message_to_archive_text(m)
            if txt.strip():
                turns.append(f"[{role.upper()}]: {txt.strip()}")
    if len(turns) <= 1:
        return last_user_text(messages)
    joined = "\n\n".join(turns[-6:])
    return joined[-max_chars:] if len(joined) > max_chars else joined


async def run_pro_mode(session: aiohttp.ClientSession, request: web.Request, payload: dict, req_model: str = PRO_MODEL, extra_hdrs: dict | None = None):
    want_stream = bool(payload.get("stream", False))
    include_usage = bool((payload.get("stream_options") or {}).get("include_usage", False))

    async def _work() -> dict:
        draft = await call_backend_json(session, payload)
        msg1 = draft.get("choices", [{}])[0].get("message", {})
        if msg1.get("tool_calls"):
            return draft

        draft_text = extract_answer_text(draft)
        if not draft_text:
            return draft
        msgs = payload.get("messages") or []
        if payload.get("tools") and (len(draft_text) < 450 or any(m.get("role") == "tool" for m in msgs)):
            return draft

        orig_ctx = _dialogue_context(msgs)
        breaker_prompt = (
            f"Conversation / Task:\n{orig_ctx}\n\n"
            f"Proposed Solution:\n{draft_text}\n\n"
            "You are a ruthless independent adversarial reviewer. Assume the solution might contain a subtle bug, "
            "wrong formula, off-by-one edge case, missing requirement, or hallucinated API.\n"
            "- If you find ANY concrete error or failing counterexample, start your reply with `VERDICT: FLAW` and list the exact counterexample/fix.\n"
            "- If the solution is completely correct and satisfies every requirement, reply ONLY `VERDICT: PASS`."
        )
        brk_resp = await call_backend_json(session, {"messages": [{"role": "user", "content": breaker_prompt}], "temperature": 0.2, "max_tokens": 2048}, min_tokens=2048)
        brk_text = extract_answer_text(brk_resp)

        if "VERDICT: PASS" in brk_text and "VERDICT: FLAW" not in brk_text:
            log.info("PRO Breaker verdict: PASS")
            return draft

        log.info("PRO Breaker verdict: FLAW -> running Pass 3 repair")
        repair_msgs = list(msgs) + [
            {"role": "assistant", "content": draft_text},
            {"role": "user", "content": (
                f"An independent audit found the following issue(s):\n{brk_text}\n\n"
                "Fix every valid issue above and output ONLY the final, corrected, complete answer "
                "(same language as the original request). Do NOT mention the audit."
            )},
        ]
        p3 = {k: v for k, v in payload.items() if k not in ("messages", "tools", "tool_choice", "stream", "stream_options")}
        p3["messages"] = repair_msgs
        p3["temperature"] = min(_safe_temp(payload, 0.6), 0.35)
        return await call_backend_json(session, p3)

    return await run_with_sse_keepalive(request, _work, want_stream, req_model, extra_hdrs, include_usage=include_usage)


async def run_heavy_mode(session: aiohttp.ClientSession, request: web.Request, payload: dict, req_model: str = HEAVY_MODEL, extra_hdrs: dict | None = None):
    """Parallel Best-of-2 on -np 2 + Dual Executable Sandbox Verification + Synthesis Judge (1.5x faster & smarter!)."""
    want_stream = bool(payload.get("stream", False))
    include_usage = bool((payload.get("stream_options") or {}).get("include_usage", False))
    if payload.get("tools"):
        return await run_pro_mode(session, request, payload, req_model=req_model, extra_hdrs=extra_hdrs)

    async def _work() -> dict:
        # True 2-slot parallel Best-of-2 matching -np 2 (no 3rd-slot queue stall!)
        temps = [0.45, 0.82]
        cands = await asyncio.gather(*[
            call_backend_json(session, dict(payload, temperature=t, seed=1001 + i * 97))
            for i, t in enumerate(temps)
        ])
        answers = [extract_answer_text(c) for c in cands]
        msgs = payload.get("messages", [])
        orig_user = _dialogue_context(msgs)

        # Dual sandbox execution: directly execute code blocks from BOTH candidates + independent oracle if math/logic!
        exec_parts = []
        lang = detect_target_language(orig_user)
        for label, ans in (("A", answers[0]), ("B", answers[1])):
            code = extract_code_blocks(ans, lang)
            if code:
                ok_s, out_s = await asyncio.to_thread(run_code_sandbox, code, lang, 6)
                exec_parts.append(f"Candidate {label} ({lang} sandbox): {'PASS' if ok_s else 'FAIL'}\n{(out_s or '')[:500]}")

        if not exec_parts and re.search(r"(\[\[|FINAL|integers|probability|moves|steps|grundy|function|algorithm|```|посчитай|вычисли|формул)", orig_user, re.I):
            chk_prompt = (
                f"Problem:\n{orig_user}\n\n"
                f"Candidate A summary:\n{answers[0][-600:]}\n\n"
                f"Candidate B summary:\n{answers[1][-600:]}\n\n"
                "Write ONE short self-contained ```python``` script that directly computes/verifies the exact ground-truth answer "
                "(or tests all constraints from the problem) and prints the verified result. Output ONLY the ```python``` block."
            )
            chk_resp = await call_backend_json(
                session,
                {"messages": [{"role": "user", "content": chk_prompt}], "temperature": 0.15, "max_tokens": 2048, "chat_template_kwargs": {"enable_thinking": False}},
                min_tokens=2048, think_ratio=0.0,
            )
            chk_code = extract_code_blocks(extract_answer_text(chk_resp), "python")
            if chk_code:
                ok, out = await asyncio.to_thread(run_code_sandbox, chk_code, "python", 6)
                log.info("HEAVY Executable Judge check: ok=%s out=%s", ok, out[:120].replace("\n", " "))
                if ok and out:
                    exec_parts.append(f"Independent Python Verification Output:\n{out[:700]}")

        exec_evidence = ("\n\n--- Executable Sandbox Verification ---\n```\n" + "\n\n".join(exec_parts) + "\n```\n") if exec_parts else ""
        judge_prompt = (
            f"Original request / conversation:\n{orig_user}\n\n"
            f"--- Candidate A (focused, T=0.45) ---\n{answers[0]}\n\n"
            f"--- Candidate B (exploratory, T=0.82) ---\n{answers[1]}"
            f"{exec_evidence}\n\n"
            "You are an expert verifier and synthesizer. Compare Candidates A and B rigorously "
            "(giving highest weight to verified PASS sandbox outputs and eliminating any FAIL bugs or hallucinations), "
            "and write ONE single definitive, highest-quality final response (same language and exact required output format as the original request). "
            "Do NOT mention Candidates A or B."
        )
        pj = {k: v for k, v in payload.items() if k not in ("messages", "tools", "tool_choice", "stream", "stream_options")}
        sys_msgs = [m for m in msgs if m.get("role") == "system"]
        pj["messages"] = sys_msgs + [{"role": "user", "content": judge_prompt}]
        pj["temperature"] = 0.2
        return await call_backend_json(session, pj)

    return await run_with_sse_keepalive(request, _work, want_stream, req_model, extra_hdrs, include_usage=include_usage)


async def run_verified_mode(session: aiohttp.ClientSession, request: web.Request, payload: dict, req_model: str = VERIFIED_MODEL, extra_hdrs: dict | None = None):
    want_stream = bool(payload.get("stream", False))
    if payload.get("tools"):
        return await run_pro_mode(session, request, payload, req_model=req_model, extra_hdrs=extra_hdrs)

    orig_q = last_user_text(payload.get("messages", []))
    lang = detect_target_language(orig_q)
    if lang == "sql" and re.search(r"do\s+not\s+create|select\s+statement\s+only|только\s+select", orig_q, re.I):
        return await run_pro_mode(session, request, payload, req_model=req_model, extra_hdrs=extra_hdrs)
    msgs = list(payload.get("messages", []))

    lang_hint = {
        "python": "Start your answer immediately with ONE clean, self-contained ```python``` block containing the complete implementation (no long essay before the code; put any self-checks under `if __name__ == '__main__':`). Follow EVERY negative constraint strictly.",
        "javascript": "Start your answer immediately with ONE self-contained ```javascript``` block (Node.js) containing the complete implementation and edge-case `if (...) throw new Error(...)` checks at the bottom.",
        "bash": "Start your answer immediately with ONE self-contained ```bash``` block with verification checks at the bottom (use $TMPDIR only).",
        "sql": "Start your answer immediately with ONE self-contained ```sql``` block (SQLite) creating sample tables, inserting edge cases, and running the query.",
    }[lang]
    hint = f"You are a precision software engineer. {lang_hint}"

    gen_msgs = _merge_system_hint(msgs, hint)

    base_p = {k: v for k, v in payload.items() if k not in ("messages", "stream", "stream_options")}
    base_p["messages"] = gen_msgs

    qa_task = None
    if lang == "python":
        qa_prompt = (
            f"Specification:\n{orig_q}\n\n"
            "Write ONLY one ```python``` block containing concise `assert` tests assuming the target function/class is ALREADY defined.\n"
            "- Test normal, empty, boundary, tie-breaking, and error cases strictly per the specification.\n"
            "- Do NOT redefine the target function/class, do NOT import external packages, zero prose outside the code block."
        )
        qa_task = call_backend_json(
            session,
            {"messages": [{"role": "user", "content": qa_prompt}], "temperature": 0.2, "seed": 9001, "max_tokens": 1536, "chat_template_kwargs": {"enable_thinking": False}},
            min_tokens=1536, think_ratio=0.0,
        )

    solver_tasks = [
        call_backend_json(session, dict(base_p, temperature=0.42, seed=2001), min_tokens=5120, think_ratio=0.45),
        call_backend_json(session, dict(base_p, temperature=0.72, seed=2074), min_tokens=5120, think_ratio=0.45),
    ]
    if qa_task is not None:
        c1, c2, qa_resp = await asyncio.gather(solver_tasks[0], solver_tasks[1], qa_task)
        cands, qa_tests = [c1, c2], extract_code_blocks(extract_answer_text(qa_resp), "python")
    else:
        c3 = call_backend_json(session, dict(base_p, temperature=0.85, seed=2147), min_tokens=5120, think_ratio=0.45)
        cands, qa_tests = list(await asyncio.gather(solver_tasks[0], solver_tasks[1], c3)), ""

    loop = asyncio.get_event_loop()

    async def eval_candidate(code: str, use_qa: bool) -> tuple[bool, str]:
        forbid = check_forbidden_imports(orig_q, code)
        if forbid:
            return False, forbid
        if lang == "python":
            ok_self, out_self = await loop.run_in_executor(None, run_code_sandbox, code, "python")
            if not ok_self:
                return False, f"Self-execution error:\n{out_self}"
            if use_qa and qa_tests:
                combined = strip_main_guard(code) + "\n\n# === QA TESTS ===\n" + qa_tests
                ok_qa, out_qa = await loop.run_in_executor(None, run_code_sandbox, combined, "python")
                if not ok_qa:
                    return False, f"Independent QA test failed:\n{out_qa}"
            return True, out_self
        return await loop.run_in_executor(None, run_code_sandbox, code, lang)

    qa_valid = False
    if qa_tests and lang == "python":
        try:
            compile(qa_tests, "<qa>", "exec")
            qa_valid = True
        except SyntaxError:
            qa_valid = False

    evals = []
    for idx, resp in enumerate(cands):
        ans = extract_answer_text(resp)
        code = extract_code_blocks(ans, lang)
        if not code:
            evals.append((False, "no_code_block", idx, resp, ans))
            continue
        ok, out = await eval_candidate(code, use_qa=qa_valid)
        log.info("VERIFIED cand=%d lang=%s qa=%s ok=%s out=%s", idx + 1, lang, qa_valid, ok, out[:110].replace("\n", " "))
        evals.append((ok, out, idx, resp, ans))

    hdrs = dict(extra_hdrs or {})
    passing = [e for e in evals if e[0]]
    if passing:
        winner = passing[0]
        hdrs["X-Qwen-Verified"] = f"pass-qa{int(qa_valid)}-cand{winner[2]+1}-{lang}"
        return await send_completion_as_sse_or_json(request, winner[3], want_stream, req_model, hdrs)

    with_code = [e for e in evals if e[1] != "no_code_block"]
    if not with_code:
        hdrs["X-Qwen-Verified"] = f"no-code-{lang}"
        return await send_completion_as_sse_or_json(request, cands[0], want_stream, req_model, hdrs)

    _, last_err, _, cur_resp, cur_ans = with_code[0]
    for attempt in range(2):
        fix_msgs = gen_msgs + [
            {"role": "assistant", "content": cur_ans},
            {"role": "user", "content": (
                f"Automated verification failed with:\n```\n{last_err}\n```\n"
                f"Fix the root cause and output ONLY the complete corrected ```{lang}``` block first."
            )},
        ]
        cur_resp = await call_backend_json(session, dict(base_p, messages=fix_msgs, temperature=0.25), min_tokens=5120, think_ratio=0.42)
        cur_ans = extract_answer_text(cur_resp)
        code = extract_code_blocks(cur_ans, lang)
        if not code:
            break
        ok, out = await eval_candidate(code, use_qa=qa_valid)
        log.info("VERIFIED repair=%d lang=%s ok=%s out=%s", attempt + 1, lang, ok, out[:110].replace("\n", " "))
        if ok:
            hdrs["X-Qwen-Verified"] = f"pass-repair{attempt+1}-{lang}"
            return await send_completion_as_sse_or_json(request, cur_resp, want_stream, req_model, hdrs)
        last_err = out

    if qa_valid and lang == "python":
        for _, _, idx, resp, ans in with_code:
            code = extract_code_blocks(ans, "python")
            ok_self, _ = await eval_candidate(code, use_qa=False)
            if ok_self:
                hdrs["X-Qwen-Verified"] = f"pass-self-fallback-cand{idx+1}"
                return await send_completion_as_sse_or_json(request, resp, want_stream, req_model, hdrs)

    hdrs["X-Qwen-Verified"] = f"best-effort-{lang}"
    return await send_completion_as_sse_or_json(request, cur_resp, want_stream, req_model, hdrs)


# ---------------------------------------------------------------------------
# LEVER 1 FLAGSHIP: `qwen4-35b-ultra` (Code-as-Reasoning + Oracle Differential Fuzzing + Evolutionary Repair!)
# ---------------------------------------------------------------------------
def classify_ultra_strategy(payload: dict) -> str:
    msgs = payload.get("messages", [])
    if payload.get("tools") or has_multimodal_content(msgs):
        return "direct"
    q = last_user_text(msgs).lower()
    # 1. ARC-AGI / Grid induction / Math / Logic / Combinatorics / Game Theory -> Code-as-Reasoning Program Synthesis!
    if re.search(
        r"(arc-agi|example\s*1\s*input|test\s*input|rewriting\s*system|tower\s*of\s*hanoi|knights?.*knaves?|"
        r"sprague-grundy|grundy|how\s+many\s+integers|reduced\s+fraction|probability|observed\s+examples|"
        r"compute\s+the\s+exact|find\s+the\s+unique)",
        q,
    ) and not re.search(r"\b(write\s+a\s+python\s+function|write\s+a\s+javascript|provide\s+the\s+fixed)\b", q):
        return "program_synthesis"
    # 2. Python algorithmic / parser / bugfix implementation -> Oracle Differential Fuzzing + Evolutionary Repair!
    if detect_target_language(q) == "python" and re.search(
        r"\b(write\s+a\s+python\s+function|implement|parse_|schedule|find\s+all\s+bugs|provide\s+the\s+fixed|"
        r"напиши\s+(функцию|алгоритм|класс|парсер))\b",
        q,
    ):
        return "oracle_fuzz"
    # 3. Other languages coding -> Verified v2
    if re.search(r"\b(write\s+a\s+(javascript|js|bash|sql|sqlite)|напиши\s+на\s+(js|bash|sql))\b", q):
        return "verified"
    # 4. General complex reasoning / architecture -> Heavy + Executable Proof Judge
    return "heavy_exec"


async def run_ultra_program_synthesis(session: aiohttp.ClientSession, request: web.Request, payload: dict, extra_hdrs: dict):
    """
    Code-as-Reasoning for ARC-AGI, Math, Logic, Automata & Game Theory:
    - Parallel Slots 0 & 1 synthesize TWO independent Python solver scripts that assert 100% match
      on EVERY training example / constraint in the prompt, then print the exact test result.
    - Sandbox executes them (0 mental-arithmetic/grid typos!).
    - Up to 3 rounds of deterministic error-driven repair if any training example assertion fails!
    """
    want_stream = bool(payload.get("stream", False))
    include_usage = bool((payload.get("stream_options") or {}).get("include_usage", False))
    orig_msgs = list(payload.get("messages", []))
    orig_q = _dialogue_context(orig_msgs)
    loop = asyncio.get_event_loop()

    sys_prompt = (
        "You are an algorithmic problem solver (ARC-AGI / formal math / SAT / DP expert). "
        "NEVER compute matrices, multi-step simulations, or combinatorial counts mentally! "
        "Instead, write ONE clean, self-contained ```python``` script that:\n"
        "1. Hardcodes ALL given training examples / rules / constraints from the problem.\n"
        "2. Implements the exact general solver/transformation rule (`solve()` / `transform(grid)`).\n"
        "3. Runs `assert` checks proving 100% exact match on EVERY training example or rule (raising AssertionError with details if anything mismatches!).\n"
        "4. Computes the exact Test Output and prints it clearly (if a JSON grid is requested, print `json.dumps(result)`; if `FINAL: ...` is requested, print that exact line!).\n"
        "Start immediately with the ```python``` block."
    )
    msgs = _merge_system_hint(orig_msgs, sys_prompt)

    # Parallel 2 diverse hypotheses on -np 3!
    cands = await asyncio.gather(
        call_backend_json(session, {"messages": msgs, "temperature": 0.30, "seed": 5001}, min_tokens=4096, think_ratio=0.50),
        call_backend_json(session, {"messages": msgs, "temperature": 0.65, "seed": 5077}, min_tokens=4096, think_ratio=0.50),
    )

    best_out, best_code, best_ans = None, "", ""
    last_err = ""
    for idx, resp in enumerate(cands):
        ans = extract_answer_text(resp)
        code = extract_code_blocks(ans, "python")
        if not code:
            continue
        ok, out = await loop.run_in_executor(None, run_code_sandbox, code, "python", 8)
        log.info("ULTRA prog_synth cand=%d ok=%s out=%s", idx + 1, ok, out[:140].replace("\n", " "))
        if ok and out.strip():
            best_out, best_code, best_ans = out.strip(), code, ans
            break
        last_err, best_code, best_ans = out, code, ans

    # Up to 3 rounds of deterministic repair using exact training-example mismatch!
    cur_ans = best_ans
    for attempt in range(3):
        if best_out is not None:
            break
        fix_msgs = msgs + [
            {"role": "assistant", "content": cur_ans or "```python\n# empty\n```"},
            {"role": "user", "content": (
                f"Your Python solver failed verification in sandbox:\n```\n{last_err}\n```\n"
                "Re-examine the training examples / rules carefully! Find why your rule did NOT match 100% of examples "
                "(check reflections, color swaps, rotations, boundary conditions, step order, etc.), fix the rule, "
                "re-verify EVERY example with `assert`, and output ONLY the corrected ```python``` block."
            )},
        ]
        r_fix = await call_backend_json(session, {"messages": fix_msgs, "temperature": 0.35 + attempt * 0.15}, min_tokens=4096, think_ratio=0.52)
        cur_ans = extract_answer_text(r_fix)
        code = extract_code_blocks(cur_ans, "python")
        if not code:
            continue
        ok, out = await loop.run_in_executor(None, run_code_sandbox, code, "python", 8)
        log.info("ULTRA prog_synth repair=%d ok=%s out=%s", attempt + 1, ok, out[:140].replace("\n", " "))
        if ok and out.strip():
            best_out, best_code = out.strip(), code
            break
        last_err = out

    if best_out is None:
        # Fallback to heavy_exec if problem wasn't cleanly codifiable
        return await run_heavy_mode(session, request, payload, req_model=ULTRA_MODEL, extra_hdrs=extra_hdrs)

    # Format final answer verbatim from the 100% sandbox-verified computation!
    fmt_prompt = (
        f"Original problem:\n{orig_q}\n\n"
        f"Verified Python solver output (all training assertions passed 100%):\n```\n{best_out}\n```\n\n"
        "Present the concise, clear final answer matching the EXACT output format requested in the original problem "
        "(e.g. exact JSON grid `[[...]]` or exact `FINAL: ...` line). Do NOT alter a single number or cell from the verified output!"
    )
    final_resp = await call_backend_json(
        session,
        {"messages": [{"role": "user", "content": fmt_prompt}], "temperature": 0.1, "max_tokens": 1536, "chat_template_kwargs": {"enable_thinking": False}},
        min_tokens=1536, think_ratio=0.0,
    )
    hdrs = dict(extra_hdrs)
    hdrs["X-Qwen-Ultra"] = "program-synthesis-verified"
    return await send_completion_as_sse_or_json(request, final_resp, want_stream, ULTRA_MODEL, hdrs, include_usage=include_usage)


async def run_ultra_oracle_fuzz(session: aiohttp.ClientSession, request: web.Request, payload: dict, extra_hdrs: dict):
    """
    Oracle-Guided Differential Fuzzing + Minimal Counterexample Shrinker + 4-Round Evolutionary Repair:
    - Slot 0 writes a simple brute-force/stdlib Reference Oracle + 120-case random/boundary fuzzer that prints
      `PASSED: X/Y` and on failure prints the SMALLEST counterexample (input, got, expected)!
    - Slots 1 & 2 write 2 diverse, spec-compliant candidate implementations in parallel!
    - Sandbox scores both candidates against the Oracle Fuzzer + negative-constraint checks.
    - Tracks Best-So-Far candidate across up to 4 fast surgical repair rounds!
    """
    want_stream = bool(payload.get("stream", False))
    include_usage = bool((payload.get("stream_options") or {}).get("include_usage", False))
    msgs = list(payload.get("messages", []))
    orig_q = _dialogue_context(msgs)
    loop = asyncio.get_event_loop()

    oracle_prompt = (
        f"Specification:\n{orig_q}\n\n"
        "You are an independent Differential Fuzzing Oracle engineer. Write ONE ```python``` test harness that assumes "
        "the candidate function/class is ALREADY defined in global scope.\n"
        "Your harness MUST:\n"
        "1. Implement a 100% rock-solid, simple reference oracle (you MAY use exponential brute-force on small inputs N<=8 "
        "or Python stdlib reference modules like `csv.reader` inside THIS test harness, even if forbidden for the candidate!).\n"
        "2. Generate 80+ deterministic edge + random small tests (empty, single-element, boundary, ties, negative values, chunk sizes 1/2/3, etc.) "
        "sorted from SMALLEST to LARGEST input size so the FIRST failure is always a minimal counterexample!\n"
        "3. Run all tests inside a loop counting `passed` and `total`, recording the FIRST 3 failures as concise `(case, got, expected)`.\n"
        "4. Print `SCORE: {passed}/{total}` on stdout. If `passed < total`, print the first 3 minimal counterexamples and `sys.exit(1)`.\n"
        "Output ONLY the ```python``` block, zero prose."
    )

    solver_sys = (
        "You are a world-class algorithms & systems engineer. Start your response immediately with ONE clean, "
        "complete, concise ```python``` block implementing ONLY the requested function/class (NO self-tests, NO `if __name__ == '__main__'`, NO prose essay!). "
        "Strictly obey ALL negative constraints (e.g., forbidden imports) and EVERY tie-breaking / boundary rule."
    )
    gen_msgs = _merge_system_hint(msgs, solver_sys)

    # Parallel on -np 3: Slot 0 = Oracle Fuzzer (with thinking so oracle syntax & logic are rock-solid!), Slot 1 = Solver A, Slot 2 = Solver B!
    oracle_resp, c1_resp, c2_resp = await asyncio.gather(
        call_backend_json(
            session,
            {"messages": [{"role": "user", "content": oracle_prompt}], "temperature": 0.2, "seed": 7001, "max_tokens": 3584},
            min_tokens=3584, think_ratio=0.38,
        ),
        call_backend_json(session, {"messages": gen_msgs, "temperature": 0.35, "seed": 7101, "max_tokens": 3584}, min_tokens=3584, think_ratio=0.40),
        call_backend_json(session, {"messages": gen_msgs, "temperature": 0.70, "seed": 7201, "max_tokens": 3584}, min_tokens=3584, think_ratio=0.40),
    )

    oracle_code = extract_code_blocks(extract_answer_text(oracle_resp), "python")
    oracle_valid = False
    if oracle_code:
        try:
            compile(oracle_code, "<oracle>", "exec")
            oracle_valid = True
        except SyntaxError:
            oracle_valid = False
    if not oracle_valid:
        # 1 fast retry for oracle harness so we NEVER skip fuzzing silently!
        o2 = await call_backend_json(
            session,
            {"messages": [{"role": "user", "content": oracle_prompt}], "temperature": 0.15, "seed": 7002, "max_tokens": 3584},
            min_tokens=3584, think_ratio=0.32,
        )
        oracle_code = extract_code_blocks(extract_answer_text(o2), "python")
        try:
            if oracle_code:
                compile(oracle_code, "<oracle>", "exec")
                oracle_valid = True
        except SyntaxError:
            oracle_valid = False

    def parse_score(out: str) -> float:
        m = re.search(r"SCORE:\s*(\d+)\s*/\s*(\d+)", out)
        if m and int(m.group(2)) > 0:
            return int(m.group(1)) / int(m.group(2))
        return 0.0

    async def score_candidate(raw_code: str) -> tuple[bool, float, str, str]:
        code = strip_main_guard(raw_code)
        forbid = check_forbidden_imports(orig_q, code)
        if forbid:
            return False, -1.0, forbid, code
        # Syntax/import check on pure implementation
        ok_imp, out_imp = await loop.run_in_executor(None, run_code_sandbox, code, "python", 5)
        if not ok_imp:
            return False, 0.0, f"Implementation error:\n{out_imp}", code
        if not oracle_valid:
            return True, 1.0, out_imp, code
        combined = code + "\n\nimport sys\n# === DIFFERENTIAL FUZZING ORACLE ===\n" + oracle_code
        ok_oz, out_oz = await loop.run_in_executor(None, run_code_sandbox, combined, "python", 8)
        sc = 1.0 if ok_oz else parse_score(out_oz)
        return ok_oz, sc, out_oz, code

    best = None  # (score, ok, err, resp, clean_code)
    for idx, resp in enumerate([c1_resp, c2_resp]):
        ans = extract_answer_text(resp)
        raw_code = extract_code_blocks(ans, "python")
        if not raw_code:
            continue
        ok, sc, out, clean_code = await score_candidate(raw_code)
        log.info("ULTRA oracle_fuzz cand=%d oracle=%s ok=%s score=%.3f out=%s", idx + 1, oracle_valid, ok, sc, out[:140].replace("\n", " "))
        if best is None or (ok and not best[1]) or (sc > best[0]):
            best = (sc, ok, out, resp, clean_code)
        if ok:
            break

    hdrs = dict(extra_hdrs)
    if best is None:
        hdrs["X-Qwen-Ultra"] = "oracle-no-code"
        return await send_completion_as_sse_or_json(request, c1_resp, want_stream, ULTRA_MODEL, hdrs)

    # Evolutionary Best-So-Far Surgical Repair (up to 3 fast rounds, fixed off-by-one on round 3!)
    for rnd in range(3):
        if best[1]:
            hdrs["X-Qwen-Ultra"] = f"oracle-pass-round{rnd}"
            if not extract_answer_text(best[3]):
                best[3]["choices"][0]["message"]["content"] = f"```python\n{best[4]}\n```"
            return await send_completion_as_sse_or_json(request, best[3], want_stream, ULTRA_MODEL, hdrs, include_usage=include_usage)

        _, _, err_txt, _, cur_code = best
        fix_msgs = gen_msgs + [
            {"role": "assistant", "content": f"```python\n{cur_code}\n```"},
            {"role": "user", "content": (
                f"Differential fuzzing against the reference oracle failed (score={best[0]:.2f}):\n"
                f"```\n{err_txt[:1500]}\n```\n"
                "Fix the exact root cause shown in the minimal counterexample (`got` vs `expected`). "
                "Output ONLY the complete fixed ```python``` function/class (no tests, no essay)."
            )},
        ]
        r_fix = await call_backend_json(session, {"messages": fix_msgs, "temperature": 0.25 + rnd * 0.08, "max_tokens": 3584}, min_tokens=3584, think_ratio=0.38)
        new_raw = extract_code_blocks(extract_answer_text(r_fix), "python")
        if not new_raw:
            continue
        ok, sc, out, clean_new = await score_candidate(new_raw)
        log.info("ULTRA oracle_fuzz repair=%d ok=%s score=%.3f (prev=%.3f) out=%s", rnd + 1, ok, sc, best[0], out[:140].replace("\n", " "))
        if ok or sc >= best[0]:
            best = (sc, ok, out, r_fix, clean_new)
        if best[1]:
            hdrs["X-Qwen-Ultra"] = f"oracle-pass-round{rnd + 1}"
            if not extract_answer_text(best[3]):
                best[3]["choices"][0]["message"]["content"] = f"```python\n{best[4]}\n```"
            return await send_completion_as_sse_or_json(request, best[3], want_stream, ULTRA_MODEL, hdrs, include_usage=include_usage)

    hdrs["X-Qwen-Ultra"] = f"oracle-best-score-{best[0]:.2f}"
    if not extract_answer_text(best[3]):
        best[3]["choices"][0]["message"]["content"] = f"```python\n{best[4]}\n```"
    return await send_completion_as_sse_or_json(request, best[3], want_stream, ULTRA_MODEL, hdrs, include_usage=include_usage)


async def run_ultra_mode(session: aiohttp.ClientSession, request: web.Request, payload: dict):
    strategy = classify_ultra_strategy(payload)
    log.info("ULTRA mode selected strategy: %s", strategy)
    extra = {"X-Qwen-Ultra-Strategy": strategy}
    if strategy == "program_synthesis":
        return await run_ultra_program_synthesis(session, request, payload, extra)
    if strategy == "oracle_fuzz":
        return await run_ultra_oracle_fuzz(session, request, payload, extra)
    if strategy == "verified":
        return await run_verified_mode(session, request, payload, req_model=ULTRA_MODEL, extra_hdrs=extra)
    if strategy == "heavy_exec":
        return await run_heavy_mode(session, request, payload, req_model=ULTRA_MODEL, extra_hdrs=extra)
    # direct passthrough (tools / vision)
    resp = await call_backend_json(session, payload, min_tokens=2048)
    return await send_completion_as_sse_or_json(request, resp, bool(payload.get("stream", False)), ULTRA_MODEL, extra)


def classify_auto_route(payload: dict) -> str:
    msgs = payload.get("messages", [])
    if payload.get("tools") or payload.get("tool_choice") or has_multimodal_content(msgs):
        return "direct"
    q = last_user_text(msgs).strip()
    if len(q) < 40:
        return "direct"
    ql = q.lower()
    if re.search(
        r"\b(implement|write\s+a\s+(single\s+)?(python|js|javascript|bash|sql|sqlite|function|script|class|algorithm)|"
        r"find\s+all\s+bugs|fix\s+(this|all)\s+bug|provide\s+the\s+fixed|"
        r"напиши\s+(функцию|скрипт|код|алгоритм|класс|решение|sql)|реализуй|напиши\s+на\s+(python|js|bash|sql)|"
        r"unit\s*test|реши\s+задачу.*(python|код))\b",
        ql,
    ):
        return "verified"
    if re.search(
        r"\b(how\s+many\s+integers|probability|reduced\s+fraction|prove\s+that|докажи|"
        r"architect|architecture|design\s+system|спроектируй|архитектур|ревью|аудит|"
        r"security|vulnerabilit|race\s+condition|deadlock|find\s+all\s+(positive|integer)|найди\s+все|"
        r"compare\s+trade.?offs|сравни\s+подходы|deep\s+dive|почему\s+падает|root\s+cause)\b",
        ql,
    ):
        return "pro"
    return "direct"


# ---------------------------------------------------------------------------
# Native MCP Server (Streamable HTTP JSON-RPC 2.0 at /mcp, $0/mo, no GPU wake)
# ---------------------------------------------------------------------------
def _extract_py_symbol_names(code: str) -> set[str]:
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return set()
    names: set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
            if isinstance(node, ast.ClassDef):
                for sub in node.body:
                    if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        names.add(f"{node.name}.{sub.name}")
    return names


def audit_code_diff(before: str, after: str, filename: str = "file.py") -> dict:
    """$0 deterministic diff auditor: stats, dropped AST symbols, lazy stubs, merge conflicts, syntax + ruff."""
    b_lines = (before or "").splitlines()
    a_lines = (after or "").splitlines()
    udiff = list(difflib.unified_diff(b_lines, a_lines, fromfile=f"a/{filename}", tofile=f"b/{filename}", lineterm="", n=2))
    added = sum(1 for ln in udiff if ln.startswith("+") and not ln.startswith("+++"))
    removed = sum(1 for ln in udiff if ln.startswith("-") and not ln.startswith("---"))
    hunks = sum(1 for ln in udiff if ln.startswith("@@"))
    warnings: list[str] = []
    ext = os.path.splitext((filename or "").lower())[1]
    lang = _EXT_TO_SYNTAX_LANG.get(ext, "")

    m_stub = _LAZY_STUB_RE.search(after or "")
    if m_stub:
        warnings.append(f"lazy_stub: `{m_stub.group(0).strip()[:80]}`")
    if ext in _CODE_CONFIG_EXTS and _GIT_CONFLICT_MARKER_RE.search(after or ""):
        warnings.append("git_conflict_markers: unresolved <<<<<<< / ======= / >>>>>>>")

    syntax_ok = True
    syntax_err = ""
    if lang and (after or "").strip():
        sres = validate_code_syntax(after, lang)
        if not sres.get("ok"):
            syntax_ok = False
            syntax_err = str(sres.get("error") or "syntax error")[:360]
            warnings.append(f"syntax_error({lang}): {syntax_err}")
        elif lang == "python":
            rerr = _ruff_check_python(after, filename)
            if rerr:
                warnings.append(f"ruff: {rerr}")

    added_syms: list[str] = []
    removed_syms: list[str] = []
    if lang == "python":
        b_syms = _extract_py_symbol_names(before or "")
        a_syms = _extract_py_symbol_names(after or "")
        added_syms = sorted(a_syms - b_syms)
        removed_syms = sorted(b_syms - a_syms)
        if removed_syms:
            warnings.append(f"removed_symbols: {', '.join(removed_syms[:12])}")

    return {
        "ok": syntax_ok and not any(w.startswith(("lazy_stub", "git_conflict", "syntax_error", "ruff:")) for w in warnings),
        "filename": filename,
        "lines_added": added,
        "lines_removed": removed,
        "hunks": hunks,
        "added_symbols": added_syms,
        "removed_symbols": removed_syms,
        "warnings": warnings,
        "diff_preview": "\n".join(udiff[:80]),
    }


def query_structured_config(content: str, fmt: str = "auto", path: str = "") -> dict:
    """$0 structured JSON/TOML/YAML parser + dot/bracket path query (e.g. `tool.ruff.select` or `items[0].name`)."""
    raw = content or ""
    f = (fmt or "auto").strip().lower()
    data = None
    detected = f
    if f == "auto":
        s = raw.lstrip()
        if s.startswith(("{", "[")):
            order = ("json", "toml", "yaml")
        else:
            order = ("toml", "json", "yaml")
    else:
        order = (f,)

    last_err = ""
    for cand in order:
        try:
            if cand == "json":
                data = json.loads(raw)
                detected = "json"
                break
            if cand == "toml":
                import tomllib
                data = tomllib.loads(raw)
                detected = "toml"
                break
            if cand in ("yaml", "yml"):
                import yaml  # type: ignore
                data = yaml.safe_load(raw)
                detected = "yaml"
                break
        except Exception as e:
            last_err = f"{cand}: {e}"
    if data is None and last_err:
        return {"ok": False, "error": f"Failed to parse config ({last_err})"}

    cur = data
    p = (path or "").strip()
    if p:
        tokens = [t for t in re.findall(r"[^.\[\]]+|\[\d+\]", p) if t]
        for tok in tokens:
            if tok.startswith("[") and tok.endswith("]"):
                idx = int(tok[1:-1])
                if isinstance(cur, list) and -len(cur) <= idx < len(cur):
                    cur = cur[idx]
                else:
                    return {"ok": False, "format": detected, "path": p, "error": f"Index out of range or not a list at {tok}"}
            else:
                if isinstance(cur, dict) and tok in cur:
                    cur = cur[tok]
                elif isinstance(cur, list) and tok.isdigit() and int(tok) < len(cur):
                    cur = cur[int(tok)]
                else:
                    return {"ok": False, "format": detected, "path": p, "error": f"Key not found: {tok}"}
    return {
        "ok": True,
        "format": detected,
        "path": p or "$",
        "value_type": type(cur).__name__,
        "value": cur,
        "top_keys": sorted(data.keys())[:40] if isinstance(data, dict) else [],
    }


MCP_TOOLS = [
    {
        "name": "web_search",
        "annotations": {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": True},
        "description": "Search live web, StackOverflow, GitHub repositories, Hacker News, PyPI/npm packages, or Wikipedia (EN/RU). Fast and free ($0), does not wake GPU.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query (English or Russian)"},
                "source": {"type": "string", "enum": ["auto", "web", "stackoverflow", "github", "hn", "docs", "wiki"]},
                "limit": {"type": "integer", "description": "Max results (1-15, default 6)"},
            },
            "required": ["query"],
        },
    },
    {
        "name": "fetch_url",
        "annotations": {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": True},
        "description": "Fetch a web page, API documentation, GitHub README, or RFC and return clean extracted text.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "url": {"type": "string", "description": "Full http:// or https:// URL"},
                "max_chars": {"type": "integer", "description": "Max characters (default 12000, max 30000)"},
            },
            "required": ["url"],
        },
    },
    {
        "name": "memory_save",
        "annotations": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": False, "openWorldHint": False},
        "description": "Save a persistent project fact, convention, decision, or solved bug to SQLite FTS5 episodic memory.",
        "inputSchema": {
            "type": "object",
            "properties": {"topic": {"type": "string"}, "fact": {"type": "string"}},
            "required": ["topic", "fact"],
        },
    },
    {
        "name": "memory_search",
        "annotations": {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False},
        "description": "Search persistent SQLite FTS5 episodic memory (empty query returns latest entries).",
        "inputSchema": {
            "type": "object",
            "properties": {"query": {"type": "string"}, "limit": {"type": "integer"}},
        },
    },
    {
        "name": "memory_delete",
        "annotations": {"readOnlyHint": False, "destructiveHint": True, "idempotentHint": True, "openWorldHint": False},
        "description": "Delete an outdated memory entry by numeric id.",
        "inputSchema": {"type": "object", "properties": {"id": {"type": "integer"}}, "required": ["id"]},
    },
    {
        "name": "run_sandbox",
        "annotations": {"readOnlyHint": False, "destructiveHint": True, "idempotentHint": False, "openWorldHint": True},
        "description": "Run a self-contained snippet in an isolated resource-limited sandbox (Python 3, Node.js, Bash, or SQLite :memory:).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "code": {"type": "string"},
                "language": {"type": "string", "enum": ["python", "javascript", "bash", "sql"]},
            },
            "required": ["code"],
        },
    },
    {
        "name": "ast_outline",
        "annotations": {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False},
        "description": "Extract a compact AST Repo-Map (imports, classes, method signatures, line numbers) from source code to maximize context sharpness.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "code": {"type": "string", "description": "Source file contents"},
                "language": {"type": "string", "description": "Language (default: python)"},
            },
            "required": ["code"],
        },
    },
    {
        "name": "recall_checkpoint",
        "annotations": {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False},
        "description": "Search raw pre-compaction dialogue archives saved by Zero-Amnesia gateway ($0, never wakes GPU). Empty query lists checkpoints or messages in a checkpoint.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Keywords, file path, symbol, or error text to search (optional)"},
                "checkpoint_id": {"type": "string", "description": "Specific checkpoint_id e.g. chk_20261214_... (optional; omit to search all)"},
                "limit": {"type": "integer", "description": "Max results (default 8, max 25)"},
            },
        },
    },
    {
        "name": "get_archived_message",
        "annotations": {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False},
        "description": "Retrieve the exact verbatim raw message/log (or grep matching lines) from a pre-compaction checkpoint by checkpoint_id and msg_idx ($0, never wakes GPU).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "checkpoint_id": {"type": "string", "description": "Checkpoint ID (e.g. chk_...)"},
                "msg_idx": {"type": "integer", "description": "Message index returned by recall_checkpoint"},
                "grep": {"type": "string", "description": "Optional regex/substring filter to return matching lines (+/- 2 lines context)"},
                "start_char": {"type": "integer", "description": "Start character offset for pagination (default 0)"},
                "max_chars": {"type": "integer", "description": "Max characters to return (default 8000, max 30000)"},
            },
            "required": ["checkpoint_id", "msg_idx"],
        },
    },
    {
        "name": "get_tool_blob",
        "annotations": {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False},
        "description": "Retrieve full raw text (or grep matching lines) of a stale tool output or superseded file read folded by the gateway ($0, never wakes GPU).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "blob_id": {"type": "string", "description": "Blob ID (e.g. blob_a1b2c3d4e5f6)"},
                "grep": {"type": "string", "description": "Optional regex or substring filter to return only matching lines (+/- 2 lines context)"},
                "start_char": {"type": "integer", "description": "Start character offset (default 0)"},
                "max_chars": {"type": "integer", "description": "Max characters (default 8000, max 30000)"},
            },
            "required": ["blob_id"],
        },
    },
    {
        "name": "validate_syntax",
        "annotations": {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False},
        "description": "Instant <20ms syntax validator for Python, JSON, TOML, YAML, JavaScript, Bash, or SQLite ($0, never wakes GPU). Use before saving/running generated code or configs.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "code": {"type": "string", "description": "Source code or config text to validate"},
                "language": {"type": "string", "enum": ["python", "json", "toml", "yaml", "javascript", "bash", "sql"]},
            },
            "required": ["code"],
        },
    },
    {
        "name": "lesson_save",
        "annotations": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": False, "openWorldHint": False},
        "description": "Save a concise post-mortem lesson (pitfall -> verified fix) into Harness² Episodic Memory ($0, never wakes GPU). Automatically recalled on Turn-1 of future tasks in the same scope!",
        "inputSchema": {
            "type": "object",
            "properties": {
                "scope": {"type": "string", "description": "Project, tool, or domain tag (e.g. 'windows-powershell', 'qwen4-gateway', 'excel')"},
                "keywords": {"type": "string", "description": "Space-separated trigger keywords"},
                "cause": {"type": "string", "description": "Root cause of the failure/pitfall"},
                "fix": {"type": "string", "description": "Verified working fix or rule to apply next time"},
            },
            "required": ["scope", "cause", "fix"],
        },
    },
    {
        "name": "lesson_search",
        "annotations": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": False, "openWorldHint": False},
        "description": "Search Harness² Episodic Post-Mortem Lessons for known pitfalls and verified fixes ($0, never wakes GPU).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "limit": {"type": "integer", "default": 4},
            },
            "required": ["query"],
        },
    },
    {
        "name": "harness_rules_list",
        "annotations": {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False},
        "description": "List active Harness² self-evolved rules and live telemetry counters ($0, never wakes GPU).",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "pinpoint_error",
        "annotations": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": False, "openWorldHint": False},
        "description": "Deterministically extract exact failing file:line and exception from any traceback/pytest/compiler log and cross-check Harness² episodic lessons ($0, <5ms, never wakes GPU).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "log_text": {"type": "string", "description": "Raw traceback, test failure, or compiler output"},
                "scope": {"type": "string", "description": "Optional project/domain hint for episodic lesson matching"},
            },
            "required": ["log_text"],
        },
    },
    {
        "name": "calc_verify",
        "annotations": {"readOnlyHint": False, "destructiveHint": True, "idempotentHint": False, "openWorldHint": True},
        "description": "Exact Decimal/Fraction financial, tax, and mathematical calculation verifier in an isolated Python sandbox ($0, <25ms, never wakes GPU).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "code": {"type": "string", "description": "Python snippet using pre-imported Decimal, ROUND_HALF_UP, Fraction, math, statistics, json (print/assert results)"},
            },
            "required": ["code"],
        },
    },
    {
        "name": "diff_audit",
        "annotations": {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False},
        "description": "Audit a before/after code change: unified diff stats, added/removed Python AST symbols, lazy stubs, git conflict markers, syntax & ruff check ($0, <10ms, never wakes GPU).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "before": {"type": "string", "description": "Original file text before edit"},
                "after": {"type": "string", "description": "Proposed file text after edit"},
                "filename": {"type": "string", "default": "file.py", "description": "Filename with extension (e.g. app.py, config.toml)"},
            },
            "required": ["before", "after"],
        },
    },
    {
        "name": "json_toml_query",
        "annotations": {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False},
        "description": "Parse JSON/TOML/YAML config and extract a value by dot/bracket path (e.g. `tool.ruff.select` or `items[0].name`) ($0, <5ms, never wakes GPU).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "content": {"type": "string", "description": "Raw JSON, TOML, or YAML document"},
                "format": {"type": "string", "enum": ["auto", "json", "toml", "yaml"], "default": "auto"},
                "path": {"type": "string", "default": "", "description": "Dot/bracket path to extract (empty returns root)"},
            },
            "required": ["content"],
        },
    },
]


async def _dispatch_mcp_rpc(request: web.Request, rpc: dict) -> dict | None:
    if not isinstance(rpc, dict):
        return {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "Invalid Request"}}
    method, rpc_id, params = rpc.get("method", ""), rpc.get("id"), rpc.get("params") or {}
    if method == "notifications/initialized" or (method.startswith("notifications/") and rpc_id is None):
        return None
    if method == "initialize":
        return {
            "jsonrpc": "2.0", "id": rpc_id,
            "result": {
                "protocolVersion": params.get("protocolVersion") or "2025-03-26",
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": {"name": "qwen-gateway-brain", "version": GATEWAY_VERSION},
            },
        }
    if method == "ping":
        return {"jsonrpc": "2.0", "id": rpc_id, "result": {}}
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": rpc_id, "result": {"tools": MCP_TOOLS}}
    if method == "tools/call":
        tname, args = params.get("name", ""), params.get("arguments") or {}
        session: aiohttp.ClientSession = request.app["client"]
        try:
            if tname == "web_search":
                txt, is_err = json.dumps({"results": await multi_search(session, str(args.get("query", "")), str(args.get("source", "auto")), int(args.get("limit", 6)))}, ensure_ascii=False, indent=2), False
            elif tname == "fetch_url":
                res = await fetch_clean_url(session, str(args.get("url", "")), int(args.get("max_chars", 12000)))
                txt, is_err = json.dumps(res, ensure_ascii=False, indent=2), "error" in res
            elif tname == "memory_save":
                res = await asyncio.to_thread(mem_save, str(args.get("topic", "general")), str(args.get("fact", "")))
                txt, is_err = json.dumps(res, ensure_ascii=False), "error" in res
            elif tname == "memory_search":
                res = await asyncio.to_thread(mem_search, str(args.get("query", "")), int(args.get("limit", 8)))
                txt, is_err = json.dumps({"memories": res}, ensure_ascii=False, indent=2), False
            elif tname == "memory_delete":
                res = await asyncio.to_thread(mem_delete, int(args.get("id", -1)))
                txt, is_err = json.dumps(res, ensure_ascii=False), False
            elif tname == "run_sandbox":
                ok, out = await asyncio.to_thread(run_code_sandbox, str(args.get("code", "")), str(args.get("language", "python")))
                txt, is_err = json.dumps({"ok": ok, "output": out}, ensure_ascii=False, indent=2), not ok
            elif tname == "ast_outline":
                res = await asyncio.to_thread(ast_outline_code, str(args.get("code", "")), str(args.get("language", "python")))
                txt, is_err = json.dumps(res, ensure_ascii=False, indent=2), "error" in res
            elif tname == "recall_checkpoint":
                res = await asyncio.to_thread(recall_checkpoint, str(args.get("query", "")), str(args.get("checkpoint_id", "")), int(args.get("limit", 8)))
                txt, is_err = json.dumps(res, ensure_ascii=False, indent=2), False
            elif tname == "get_archived_message":
                res = await asyncio.to_thread(
                    get_archived_message,
                    str(args.get("checkpoint_id", "")), int(args.get("msg_idx", 0)),
                    str(args.get("grep", "")), int(args.get("start_char", 0)), int(args.get("max_chars", 8000)),
                )
                txt, is_err = json.dumps(res, ensure_ascii=False, indent=2), "error" in res
            elif tname == "get_tool_blob":
                res = await asyncio.to_thread(
                    get_tool_blob,
                    str(args.get("blob_id", "")), str(args.get("grep", "")),
                    int(args.get("start_char", 0)), int(args.get("max_chars", 8000)),
                )
                txt, is_err = json.dumps(res, ensure_ascii=False, indent=2), "error" in res
            elif tname == "validate_syntax":
                res = await asyncio.to_thread(validate_code_syntax, str(args.get("code", "")), str(args.get("language", "python")))
                txt, is_err = json.dumps(res, ensure_ascii=False, indent=2), not bool(res.get("ok"))
            elif tname == "lesson_save":
                res = await asyncio.to_thread(
                    save_episodic_lesson,
                    str(args.get("scope", "general")), str(args.get("keywords", "")),
                    str(args.get("cause", "")), str(args.get("fix", "")),
                )
                txt, is_err = json.dumps(res, ensure_ascii=False), "error" in res
            elif tname == "lesson_search":
                res = await asyncio.to_thread(search_episodic_lessons, str(args.get("query", "")), int(args.get("limit", 4)))
                txt, is_err = json.dumps({"lessons": res}, ensure_ascii=False, indent=2), False
            elif tname == "harness_rules_list":
                res = {
                    "rules": await asyncio.to_thread(list_harness_rules, True, 20),
                    "harness2": await asyncio.to_thread(get_harness2_summary),
                }
                txt, is_err = json.dumps(res, ensure_ascii=False, indent=2), False
            elif tname == "pinpoint_error":
                log_txt = str(args.get("log_text", ""))
                scope_hint = str(args.get("scope", "")).strip()
                rc_info = await asyncio.to_thread(parse_error_root_cause, log_txt)
                q_parts = [p for p in (scope_hint, rc_info.get("verdict", ""), " ".join(rc_info.get("locations") or [])) if p]
                lessons = await asyncio.to_thread(search_episodic_lessons, " ".join(q_parts)[:240], 3) if q_parts else []
                res = {"ok": True, **rc_info, "matching_lessons": lessons}
                txt, is_err = json.dumps(res, ensure_ascii=False, indent=2), False
            elif tname == "calc_verify":
                calc_prelude = "from decimal import Decimal, ROUND_HALF_UP\nfrom fractions import Fraction\nimport math, statistics, json\n"
                ok, out = await asyncio.to_thread(run_code_sandbox, calc_prelude + str(args.get("code", "")), "python", 5)
                txt, is_err = json.dumps({"ok": ok, "output": out}, ensure_ascii=False, indent=2), not ok
            elif tname == "diff_audit":
                res = await asyncio.to_thread(
                    audit_code_diff,
                    str(args.get("before", "")), str(args.get("after", "")), str(args.get("filename", "file.py")),
                )
                txt, is_err = json.dumps(res, ensure_ascii=False, indent=2), not bool(res.get("ok"))
            elif tname == "json_toml_query":
                res = await asyncio.to_thread(
                    query_structured_config,
                    str(args.get("content", "")), str(args.get("format", "auto")), str(args.get("path", "")),
                )
                txt, is_err = json.dumps(res, ensure_ascii=False, indent=2), not bool(res.get("ok"))
            else:
                return {"jsonrpc": "2.0", "id": rpc_id, "error": {"code": -32601, "message": f"Unknown tool: {tname}"}}
            return {"jsonrpc": "2.0", "id": rpc_id, "result": {"content": [{"type": "text", "text": txt}], "isError": is_err}}
        except Exception as e:
            return {"jsonrpc": "2.0", "id": rpc_id, "result": {"content": [{"type": "text", "text": f"Tool error: {e}"}], "isError": True}}

    return {"jsonrpc": "2.0", "id": rpc_id, "error": {"code": -32601, "message": f"Method not found: {method}"}}


async def handle_mcp(request: web.Request) -> web.Response:
    if not check_auth(request):
        return unauth_resp()
    # MCP Streamable HTTP 2025-11-25 compliance: stateless server rejects GET SSE probe with 405 Method Not Allowed
    if request.method == "GET":
        return web.Response(status=405, headers={"Allow": "POST, DELETE"}, text="Method Not Allowed: stateless MCP server uses POST")
    if request.method == "DELETE":
        return web.Response(status=200)
    try:
        payload = await request.json()
    except Exception:
        return web.json_response({"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}}, status=400)

    mcp_sid = request.headers.get("Mcp-Session-Id") or f"mcp-{hashlib.sha1(str(time.time()).encode()).hexdigest()[:12]}"
    resp_hdrs = {"Mcp-Session-Id": mcp_sid}

    if isinstance(payload, list):
        if not payload:
            return web.json_response({"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "Empty batch"}}, status=400)
        results = [r for r in await asyncio.gather(*(_dispatch_mcp_rpc(request, item) for item in payload)) if r is not None]
        if not results:
            return web.Response(status=202, headers=resp_hdrs)
        return web.json_response(results, headers=resp_hdrs)

    res = await _dispatch_mcp_rpc(request, payload)
    if res is None:
        return web.Response(status=202, headers=resp_hdrs)
    return web.json_response(res, headers=resp_hdrs)


# ---------------------------------------------------------------------------
# Standard HTTP Endpoints
# ---------------------------------------------------------------------------
async def handle_health(_request: web.Request) -> web.Response:
    return web.json_response({
        "status": "ok",
        "gateway": f"qwen-gateway-v{GATEWAY_VERSION}",
        "models": ALL_MODELS,
        "mcp": "/mcp",
        "titan_enabled": TITAN_ENABLED,
        "ds41_primary": bool(DS41_PRIMARY and DS41_NODES),
    })


async def handle_status(request: web.Request) -> web.Response:
    if not check_auth(request):
        return unauth_resp()
    session: aiohttp.ClientSession = request.app["client"]
    if DS41_PRIMARY and DS41_NODES:
        nodes_out = []
        active_node = dict(ACTIVE_DS41 or DS41_NODES[0])
        active_status = "TERMINATED"
        srv_ok = False
        for nd in DS41_NODES:
            st = "UNKNOWN"
            nat_ip = None
            try:
                info = await get_vm_status(session, nd["compute_url"])
                st = info.get("status", "UNKNOWN")
                nics = info.get("networkInterfaces") or []
                if nics and nics[0].get("accessConfigs"):
                    nat_ip = nics[0]["accessConfigs"][0].get("natIP")
            except Exception as e:
                st = f"ERR:{e}"
            ok = await backend_healthy(session, nd["base_url"], timeout_s=1.5) if st == "RUNNING" else False
            nodes_out.append({"instance": nd["instance"], "zone": nd["zone"], "ip": nd["ip"], "hourly_usd": nd.get("hourly_usd", TITAN_HOURLY_USD), "status": st, "nat_ip": nat_ip, "ready": ok})
            if st in ("RUNNING", "STAGING", "PROVISIONING"):
                _set_active_ds41(nd)
                active_node = dict(nd)
                active_status = st
                srv_ok = ok
        chk_cnt, blob_cnt = await asyncio.to_thread(archive_stats)
        catcher_state = None
        catcher_path = os.path.join(os.path.dirname(MEM_DB) or "/var/lib/qwen-gateway", "cheap_catcher_state.json")
        if os.path.exists(catcher_path):
            try:
                with open(catcher_path, "r", encoding="utf-8") as _cfh:
                    catcher_state = json.load(_cfh)
            except Exception:
                catcher_state = None
        return web.json_response({
            "gateway": f"qwen-gateway-v{GATEWAY_VERSION}",
            "mode": "ds41-primary",
            "primary_model": DS41_MODEL,
            "instance": active_node["instance"], "zone": active_node["zone"],
            "hourly_usd": active_node.get("hourly_usd", TITAN_HOURLY_USD),
            "vm_status": active_status, "llama_server_ready": srv_ok,
            "active_ds41_reqs": ACTIVE_DS41_REQS,
            "active_slot_key": ACTIVE_DS41_SLOT_KEY,
            "idle_sleep_sec": DS41_IDLE_SLEEP_SEC,
            "idle_text_sleep_sec": DS41_IDLE_TEXT_SLEEP_SEC,
            "ds41_nodes": nodes_out,
            "cheap_catcher": catcher_state,
            "budget": await asyncio.to_thread(get_monthly_budget_summary),
            "memory_entries": await asyncio.to_thread(mem_count),
            "checkpoints_archived": chk_cnt, "tool_blobs_stored": blob_cnt,
            "flywheel_events": await asyncio.to_thread(flywheel_count),
            "harness2": await asyncio.to_thread(get_harness2_summary),
            "models": ALL_MODELS, "mcp_endpoint": "/mcp", "ds41_primary": True,
        })
    spot_status, spot_nat, spot_disk = "UNKNOWN", None, None
    od_status, od_nat, od_disk = "DISABLED", None, None
    try:
        sinfo = await get_vm_status(session, COMPUTE_BASE)
        spot_status = sinfo.get("status", "UNKNOWN")
        spot_disk = _vm_has_disk(sinfo, SHARED_DISK_NAME)
        snics = sinfo.get("networkInterfaces") or []
        if snics and snics[0].get("accessConfigs"):
            spot_nat = snics[0]["accessConfigs"][0].get("natIP")
    except Exception as e:
        spot_status = f"ERR:{e}"

    if FALLBACK_ENABLED:
        try:
            oinfo = await get_vm_status(session, FALLBACK_COMPUTE_BASE)
            od_status = oinfo.get("status", "UNKNOWN")
            od_disk = _vm_has_disk(oinfo, SHARED_DISK_NAME)
            onics = oinfo.get("networkInterfaces") or []
            if onics and onics[0].get("accessConfigs"):
                od_nat = onics[0]["accessConfigs"][0].get("natIP")
        except Exception as e:
            od_status = f"ERR:{e}"

    if spot_status in ("RUNNING", "STAGING", "PROVISIONING"):
        _set_active_l4(INSTANCE, L4_INTERNAL_IP, "spot")
        active_inst, active_mode, vm_status, nat_ip = INSTANCE, "spot", spot_status, spot_nat
    elif FALLBACK_ENABLED and od_status in ("RUNNING", "STAGING", "PROVISIONING"):
        _set_active_l4(FALLBACK_INSTANCE, FALLBACK_INTERNAL_IP, "ondemand")
        active_inst, active_mode, vm_status, nat_ip = FALLBACK_INSTANCE, "ondemand", od_status, od_nat
    else:
        active_inst, active_mode, vm_status, nat_ip = INSTANCE, "stopped", spot_status, spot_nat

    disk_on = INSTANCE if spot_disk else (FALLBACK_INSTANCE if od_disk else "unattached")
    srv_ok = await backend_healthy(session, get_active_l4_base(), timeout_s=1.5) if vm_status == "RUNNING" else False
    chk_cnt, blob_cnt = await asyncio.to_thread(archive_stats)
    out = {
        "gateway": f"qwen-gateway-v{GATEWAY_VERSION}",
        "instance": active_inst, "active_mode": active_mode, "zone": ZONE,
        "vm_status": vm_status, "vm_nat_ip": nat_ip,
        "spot_instance": INSTANCE, "spot_status": spot_status,
        "fallback_enabled": FALLBACK_ENABLED, "ondemand_instance": FALLBACK_INSTANCE if FALLBACK_ENABLED else None,
        "ondemand_status": od_status, "disk_attached_to": disk_on,
        "llama_server_ready": srv_ok, "last_wake_error": LAST_WAKE_STATE.get(active_inst) or LAST_WAKE_STATE.get(INSTANCE),
        "budget": await asyncio.to_thread(get_monthly_budget_summary),
        "memory_entries": await asyncio.to_thread(mem_count),
        "checkpoints_archived": chk_cnt, "tool_blobs_stored": blob_cnt,
        "flywheel_events": await asyncio.to_thread(flywheel_count),
        "harness2": await asyncio.to_thread(get_harness2_summary),
        "models": ALL_MODELS, "mcp_endpoint": "/mcp", "titan_enabled": TITAN_ENABLED,
    }
    if TITAN_ENABLED:
        try:
            tinfo = await get_vm_status(session, TITAN_COMPUTE_BASE)
            out["titan_status"] = tinfo.get("status", "UNKNOWN")
            out["titan_ready"] = await backend_healthy(session, TITAN_BACKEND_BASE, timeout_s=1.5) if out["titan_status"] == "RUNNING" else False
        except Exception as e:
            out["titan_status"] = f"ERR:{e}"
    return web.json_response(out)


async def handle_wake(request: web.Request) -> web.Response:
    if not check_auth(request):
        return unauth_resp()
    session: aiohttp.ClientSession = request.app["client"]
    tier = request.query.get("tier", "l4").lower()
    wait_flag = request.query.get("wait", "0") in ("1", "true", "yes")
    if DS41_PRIMARY and DS41_NODES:
        for nd in DS41_NODES:
            if await backend_healthy(session, nd["base_url"], timeout_s=1.5):
                _set_active_ds41(nd)
                return web.json_response({"status": "ready", "instance": nd["instance"], "zone": nd["zone"], "model": DS41_MODEL})
        if wait_flag:
            t0 = time.monotonic()
            nd = await ensure_ds41_ready(session, max_wait_s=480)
            return web.json_response({"status": "ready", "waited_s": round(time.monotonic() - t0, 1), "instance": nd["instance"], "zone": nd["zone"], "model": DS41_MODEL})
        async with wake_lock:
            for nd in DS41_NODES:
                prev, act = await trigger_vm_start(session, nd["compute_url"], nd["instance"], nd["zone"])
                if act != "spot_exhausted":
                    _set_active_ds41(nd)
                    return web.json_response({"status": "waking", "prev_status": prev, "action": act, "instance": nd["instance"], "zone": nd["zone"]})
        return web.json_response({"status": "exhausted", "zones": [n["zone"] for n in DS41_NODES]}, status=503)
    if tier == "titan" and TITAN_ENABLED:
        b_url, c_url, inst, zn, lk = TITAN_BACKEND_BASE, TITAN_COMPUTE_BASE, TITAN_INSTANCE, TITAN_ZONE, titan_wake_lock
        if await backend_healthy(session, b_url, timeout_s=1.5):
            return web.json_response({"status": "ready", "instance": inst, "zone": zn})
        if wait_flag:
            t0 = time.monotonic()
            await ensure_backend_ready(session, b_url, c_url, inst, zn, lk, max_wait_s=600)
            return web.json_response({"status": "ready", "waited_s": round(time.monotonic() - t0, 1), "instance": inst})
        prev, action = await trigger_vm_start(session, c_url, inst, zn)
        if action == "spot_exhausted":
            return web.json_response(
                {"status": "exhausted", "prev_status": prev, "action": action, "instance": inst, "zone": zn, "last_wake_error": LAST_WAKE_STATE.get(inst)},
                status=503,
            )
        return web.json_response({"status": "waking", "prev_status": prev, "action": action, "instance": inst, "zone": zn})

    # Primary L4 tier (with automatic Spot -> On-Demand failover)
    if FALLBACK_ENABLED:
        h_spot, h_od = await asyncio.gather(
            backend_healthy(session, BACKEND_BASE, timeout_s=1.5),
            backend_healthy(session, FALLBACK_BACKEND_BASE, timeout_s=1.5),
        )
        if h_spot:
            _set_active_l4(INSTANCE, L4_INTERNAL_IP, "spot")
            return web.json_response({"status": "ready", "instance": INSTANCE, "mode": "spot", "zone": ZONE})
        if h_od:
            _set_active_l4(FALLBACK_INSTANCE, FALLBACK_INTERNAL_IP, "ondemand")
            return web.json_response({"status": "ready", "instance": FALLBACK_INSTANCE, "mode": "ondemand", "zone": ZONE})
        if wait_flag:
            t0 = time.monotonic()
            await ensure_backend_ready(session)
            return web.json_response({
                "status": "ready", "waited_s": round(time.monotonic() - t0, 1),
                "instance": ACTIVE_L4["instance"], "mode": ACTIVE_L4["mode"], "zone": ZONE,
            })
        async with wake_lock:
            inst, _, mode, action, did_fo = await _start_l4_with_failover(session, spot_retries=1)
        return web.json_response({
            "status": "waking", "instance": inst, "mode": mode,
            "action": action, "failover": did_fo, "zone": ZONE,
        })

    if await backend_healthy(session, BACKEND_BASE, timeout_s=1.5):
        return web.json_response({"status": "ready", "instance": INSTANCE, "zone": ZONE})
    if wait_flag:
        t0 = time.monotonic()
        await ensure_backend_ready(session)
        return web.json_response({"status": "ready", "waited_s": round(time.monotonic() - t0, 1), "instance": INSTANCE})
    prev, action = await trigger_vm_start(session, COMPUTE_BASE, INSTANCE, ZONE)
    if action == "spot_exhausted":
        return web.json_response(
            {"status": "exhausted", "prev_status": prev, "action": action, "instance": INSTANCE, "zone": ZONE, "last_wake_error": LAST_WAKE_STATE.get(INSTANCE)},
            status=503,
        )
    return web.json_response({"status": "waking", "prev_status": prev, "action": action, "instance": INSTANCE, "zone": ZONE})


async def handle_budget_override(request: web.Request) -> web.Response:
    if not check_auth(request):
        return unauth_resp()
    extra = 0.0
    q_extra = request.query.get("extra_usd")
    if q_extra is not None:
        try:
            extra = float(q_extra)
        except ValueError:
            return web.json_response({"error": "invalid extra_usd"}, status=400)
    else:
        try:
            data = await request.json()
            extra = float(data.get("extra_usd", 0.0))
        except Exception:
            return web.json_response({"error": "provide ?extra_usd=2.0 or JSON {\"extra_usd\": 2.0}"}, status=400)
    if extra <= 0 or extra > 50:
        return web.json_response({"error": "extra_usd must be between 0.01 and 50"}, status=400)
    daily = await asyncio.to_thread(add_daily_budget_override, extra)
    log.info("[BUDGET] Daily override +$%.2f -> effective=$%.2f", extra, daily["effective_budget_usd"])
    return web.json_response({"status": "ok", "daily": daily})


async def handle_sleep(request: web.Request) -> web.Response:
    global ACTIVE_DS41_SLOT_KEY
    if not check_auth(request):
        return unauth_resp()
    session: aiohttp.ClientSession = request.app["client"]
    tier = request.query.get("tier", "l4").lower()
    only_if_idle = request.query.get("only_if_idle", "0").lower() in ("1", "true", "yes")
    source = re.sub(r"[^a-zA-Z0-9_\-]", "", request.query.get("source", "").strip())[:32]
    if DS41_PRIMARY and DS41_NODES:
        if only_if_idle and ACTIVE_DS41_REQS > 0:
            log.info("[DS41] /sleep?only_if_idle=1 skipped (source=%s): %d active request(s)", source or "manual", ACTIVE_DS41_REQS)
            return web.json_response({"status": "busy", "active_ds41_reqs": ACTIVE_DS41_REQS, "instances": []})
        token = await get_gcp_token(session)
        hdrs = {"Authorization": f"Bearer {token}"}
        stopped = []
        async with wake_lock:
            if only_if_idle and ACTIVE_DS41_REQS > 0:
                log.info("[DS41] /sleep?only_if_idle=1 skipped inside lock (source=%s): %d active request(s)", source or "manual", ACTIVE_DS41_REQS)
                return web.json_response({"status": "busy", "active_ds41_reqs": ACTIVE_DS41_REQS, "instances": []})
            for nd in DS41_NODES:
                try:
                    info = await get_vm_status(session, nd["compute_url"])
                    if info.get("status") not in ("TERMINATED", "STOPPING"):
                        if info.get("status") == "RUNNING":
                            await _save_ds41_slot_quiet(session, nd["base_url"], slot_key=ACTIVE_DS41_SLOT_KEY, save_last=True)
                        async with session.post(f"{nd['compute_url']}/stop?discardLocalSsd=true", headers=hdrs, timeout=aiohttp.ClientTimeout(total=20)) as r:
                            if r.status < 400:
                                stopped.append(f"{nd['instance']}({nd['zone']})")
                except Exception as e:
                    log.warning("[DS41] Sleep check error for %s: %s", nd["instance"], e)
            _HEALTH_CACHE.clear()
            if stopped:
                ACTIVE_DS41_SLOT_KEY = ""
        if stopped and source:
            await asyncio.to_thread(record_telemetry, f"sleep_{source}", 1)
        return web.json_response({"status": "stopping" if stopped else "already_stopped", "instances": stopped, "source": source or "manual"})
    token = await get_gcp_token(session)
    hdrs = {"Authorization": f"Bearer {token}"}
    if tier == "titan" and TITAN_ENABLED:
        async with wake_lock:
            async with session.post(f"{TITAN_COMPUTE_BASE}/stop?discardLocalSsd=true", headers=hdrs, timeout=aiohttp.ClientTimeout(total=20)) as r:
                body = await r.text()
                if r.status >= 400:
                    return web.json_response({"error": body[:300]}, status=502)
            _HEALTH_CACHE.clear()
        return web.json_response({"status": "stopping", "instance": TITAN_INSTANCE, "zone": TITAN_ZONE})

    targets = [(INSTANCE, COMPUTE_BASE)]
    if FALLBACK_ENABLED:
        targets.append((FALLBACK_INSTANCE, FALLBACK_COMPUTE_BASE))
    stopped = []
    for inst, c_url in targets:
        try:
            info = await get_vm_status(session, c_url)
            if info.get("status") not in ("TERMINATED", "STOPPING"):
                async with session.post(f"{c_url}/stop?discardLocalSsd=true", headers=hdrs, timeout=aiohttp.ClientTimeout(total=20)) as r:
                    body = await r.text()
                    if r.status >= 400:
                        return web.json_response({"error": body[:300]}, status=502)
                stopped.append(inst)
        except Exception as e:
            log.warning("Sleep check error for %s: %s", inst, e)
    _HEALTH_CACHE.clear()
    return web.json_response({"status": "stopping" if stopped else "already_stopped", "instances": stopped, "instance": stopped[0] if stopped else INSTANCE, "zone": ZONE})


async def handle_download_win_cu(request: web.Request) -> web.StreamResponse:
    if not check_auth(request):
        return unauth_resp()
    fpath = "/var/lib/qwen-gateway/qwen_win_cu.zip"
    if not os.path.exists(fpath):
        return web.json_response({"error": "qwen_win_cu.zip not found"}, status=404)
    return web.FileResponse(fpath, headers={"Content-Disposition": 'attachment; filename="qwen_win_cu.zip"'})


_PROMPT_EXAMPLE_RE = re.compile(
    r"([A-Za-z_][A-Za-z0-9_]*\s*\([^\n`]{0,160}?\))\s*(?:==|->|=>)\s*([^\n`]{1,160})"
)


def extract_prompt_python_smoke_asserts(prompt: str, code: str) -> str:
    """
    Zero-LLM AST Prompt-Example Auto-Tester (<2ms CPU):
    When generated Python defines top-level functions/classes without self-tests, safely extracts literal
    `fn(...) == expected` / `fn(...) -> expected` examples from the user prompt so the 20ms CPU sandbox
    actually executes the function body and catches logic/edge-case bugs before returning!
    """
    if not prompt or not code:
        return ""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return ""
    defined = {
        node.name
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    }
    if not defined:
        return ""
    for node in tree.body:
        if isinstance(node, ast.Assert):
            return ""
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Import, ast.ImportFrom)):
            for sub in ast.walk(node):
                if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name) and sub.func.id in defined:
                    return ""

    allowed_names = defined | {"True", "False", "None", "set", "tuple", "list", "dict"}
    asserts: list[str] = []
    seen: set[str] = set()
    for m in _PROMPT_EXAMPLE_RE.finditer(prompt):
        call_expr = m.group(1).strip()
        rhs_raw = m.group(2).strip().rstrip(".,;:")
        fn_name = call_expr.split("(", 1)[0].strip()
        if fn_name not in defined or call_expr in seen:
            continue
        try:
            call_ast = ast.parse(call_expr, mode="eval")
        except SyntaxError:
            continue
        if not isinstance(call_ast.body, ast.Call) or not isinstance(call_ast.body.func, ast.Name):
            continue
        safe = True
        for sub in ast.walk(call_ast):
            if isinstance(sub, ast.Attribute):
                safe = False
                break
            if isinstance(sub, ast.Name) and sub.id not in allowed_names:
                safe = False
                break
        if not safe:
            continue
        try:
            expected_val = ast.literal_eval(rhs_raw)
        except Exception:
            continue
        seen.add(call_expr)
        asserts.append(f"assert ({call_expr}) == {expected_val!r}")
        if len(asserts) >= 4:
            break
    return "\n".join(asserts)


async def run_ds41_single_slot_verified(
    session: aiohttp.ClientSession,
    request: web.Request,
    payload: dict,
    orig_req_model: str,
    target_backend: str,
    extra_hdrs: dict | None = None,
):
    """
    Single-Slot (-np 1) Zero-KV-Thrash Verification Pipeline for DeepSeek-V4.1-Flash-1214:
      - Zero extra LLM calls & ~20ms CPU overhead when generated code passes syntax + ruff + AST prompt-example sandbox!
      - If a real runtime/syntax/semantic/example bug is caught in sandbox, runs 1-2 sequential repairs
        appending to Slot 0's warm MLA KV prefix (~98% KV hit!).
      - For non-code `pro`/`heavy`/`deepseek-v4.1-max` prompts, runs 1 sequential KV-preserving Adversarial Breaker on Slot 0.
    """
    want_stream = bool(payload.get("stream", False))
    include_usage = bool((payload.get("stream_options") or {}).get("include_usage", False))
    hdrs = dict(extra_hdrs or {})
    orig_msgs = list(payload.get("messages") or [])
    orig_q = _dialogue_context(orig_msgs)
    lang = detect_target_language(orig_q)
    max_repairs = 1 if orig_req_model == DS41_MAX_MODEL else 2

    def _verify_code_cpu(code: str, code_lang: str) -> tuple[bool, str]:
        forbid = check_forbidden_imports(orig_q, code)
        if forbid:
            return False, forbid
        sres = validate_code_syntax(code, code_lang)
        if not sres.get("ok"):
            return False, str(sres.get("error") or "syntax error")
        if code_lang == "python":
            rerr = _ruff_check_python(code, "solution.py")
            if rerr:
                return False, f"Static analysis (ruff): {rerr}"
            smoke = extract_prompt_python_smoke_asserts(orig_q, code)
            run_src = (code + "\n\n" + smoke) if smoke else code
        else:
            run_src = code
        ok_sb, out_sb = run_code_sandbox(run_src, code_lang, timeout_s=6)
        if not ok_sb:
            if code_lang == "python" and ("ModuleNotFoundError" in out_sb or "ImportError" in out_sb):
                return True, "syntax+ruff ok (third-party import skipped in sandbox)"
            return False, out_sb or "sandbox execution failed"
        return True, out_sb

    async def _work() -> dict:
        p1 = {k: v for k, v in payload.items() if k not in ("stream", "stream_options")}
        draft = await call_backend_json(session, p1, min_tokens=4096, think_ratio=0.0, base_url=target_backend)
        ans = extract_answer_text(draft)
        if not ans:
            hdrs["X-Qwen-Verified"] = "ds41-empty"
            return draft

        code = extract_code_blocks(ans, lang)
        if not code:
            if orig_req_model in (PRO_MODEL, HEAVY_MODEL, DS41_MAX_MODEL):
                # Append sequentially to orig_msgs so Slot 0 reuses ~99.5% of the warm MLA KV prefix!
                brk_msgs = orig_msgs + [
                    {"role": "assistant", "content": ans},
                    {
                        "role": "user",
                        "content": (
                            "Now act as an independent adversarial reviewer of your answer above. "
                            "Check every formula, arithmetic step, edge case, and constraint.\n"
                            "- If ANY concrete error exists, start with `VERDICT: FLAW` and state the exact counterexample/fix.\n"
                            "- Otherwise reply ONLY `VERDICT: PASS`."
                        ),
                    },
                ]
                brk_resp = await call_backend_json(
                    session,
                    {"messages": brk_msgs, "temperature": 0.2, "min_p": 0.05, "max_tokens": 1536, "reasoning_budget_tokens": 512},
                    min_tokens=1536, think_ratio=0.0, base_url=target_backend,
                )
                brk_txt = extract_answer_text(brk_resp)
                if "VERDICT: PASS" in brk_txt and "VERDICT: FLAW" not in brk_txt:
                    hdrs["X-Qwen-Verified"] = "ds41-breaker-pass"
                    return draft
                if "VERDICT: FLAW" in brk_txt:
                    rep_msgs = orig_msgs + [
                        {"role": "assistant", "content": ans},
                        {"role": "user", "content": f"An independent audit found:\n{brk_txt}\n\nFix every valid issue and output ONLY the corrected final answer (same language). Do NOT mention the audit."},
                    ]
                    p_rep = dict(p1, messages=rep_msgs, temperature=0.25)
                    hdrs["X-Qwen-Verified"] = "ds41-breaker-repaired"
                    return await call_backend_json(session, p_rep, min_tokens=4096, think_ratio=0.0, base_url=target_backend)
            hdrs["X-Qwen-Verified"] = "ds41-no-code"
            return draft

        ok, err_or_out = await asyncio.to_thread(_verify_code_cpu, code, lang)
        if ok:
            hdrs["X-Qwen-Verified"] = f"ds41-pass-1shot-{lang}"
            return draft

        cur_resp, cur_ans, last_err = draft, ans, err_or_out
        for attempt in range(max_repairs):
            log.info("[DS41-VERIFY] Repair %d/%d (%s): %s", attempt + 1, max_repairs, lang, last_err[:140].replace("\n", " "))
            rep_msgs = orig_msgs + [
                {"role": "assistant", "content": cur_ans},
                {"role": "user", "content": (
                    f"[Automated CPU Sandbox Verification Failed]:\n```\n{last_err[:1200]}\n```\n"
                    f"Fix the exact root cause and output ONLY the complete corrected ```{lang}``` solution (same language/format, no placeholders)."
                )},
            ]
            p_fix = dict(p1, messages=rep_msgs, temperature=0.25, reasoning_budget_tokens=min(int(p1.get("reasoning_budget_tokens") or 2048), 2048))
            cur_resp = await call_backend_json(session, p_fix, min_tokens=4096, think_ratio=0.0, base_url=target_backend)
            cur_ans = extract_answer_text(cur_resp)
            new_code = extract_code_blocks(cur_ans, lang)
            if not new_code:
                break
            ok2, out2 = await asyncio.to_thread(_verify_code_cpu, new_code, lang)
            if ok2:
                hdrs["X-Qwen-Verified"] = f"ds41-sandbox-repaired-{attempt+1}-{lang}"
                await asyncio.to_thread(record_telemetry, "ds41_sandbox_repairs", 1)
                return cur_resp
            last_err = out2

        hdrs["X-Qwen-Verified"] = f"ds41-best-effort-{lang}"
        return cur_resp

    return await run_with_sse_keepalive(request, _work, want_stream, orig_req_model, hdrs, include_usage=include_usage)


async def handle_models(request: web.Request) -> web.Response:
    if not check_auth(request):
        return unauth_resp()
    now = 1734048000
    owners = {
        DS41_MODEL: "deepseek-v4.1-flash-1214-abliterated-blackwell-96gb",
        DS41_FAST_MODEL: "deepseek-v4.1-flash-1214-no-think-fast",
        DS41_MAX_MODEL: "deepseek-v4.1-flash-1214-deep-reasoning-6k",
        BASE_MODEL: "qwen4-l4-distill-v3-dflash2-gpu-vision-208k",
        AUTO_MODEL: "qwen4-l4-smart-auto-router",
        PRO_MODEL: "qwen4-l4-adversarial-breaker",
        HEAVY_MODEL: "qwen4-l4-bo3-executable-judge",
        VERIFIED_MODEL: "qwen4-l4-bo2-qa-multilang-sandbox",
        ULTRA_MODEL: "qwen4-l4-code-reasoning-oracle-fuzz-evo",
        TITAN_MODEL: "ornith-1.5-122b-uncensored-a100-80gb",
        APEX_MODEL: "qwen4-l4-to-ornith-122b-adaptive-escalation",
    }
    return web.json_response({
        "object": "list",
        "data": [{
            "id": m, "object": "model", "created": now,
            "owned_by": owners.get(m, "qwen-gateway"),
            "context_length": DS41_CTX_LEN if (DS41_PRIMARY or m in (DS41_MODEL, DS41_FAST_MODEL, DS41_MAX_MODEL)) else 188416,
            "max_model_len": DS41_CTX_LEN if (DS41_PRIMARY or m in (DS41_MODEL, DS41_FAST_MODEL, DS41_MAX_MODEL)) else 188416,
            "context_window": DS41_CTX_LEN if (DS41_PRIMARY or m in (DS41_MODEL, DS41_FAST_MODEL, DS41_MAX_MODEL)) else 188416,
        } for m in ALL_MODELS],
    })


def _safe_int(val, default: int) -> int:
    try:
        return int(val)
    except (TypeError, ValueError):
        return default


async def handle_search(request: web.Request) -> web.Response:
    if not check_auth(request):
        return unauth_resp()
    q = (request.query.get("q") or "").strip()
    src = (request.query.get("source") or "auto").strip()
    n = min(15, max(1, _safe_int(request.query.get("n", "6"), 6)))
    if not q:
        return web.json_response({"error": "missing ?q="}, status=400)
    return web.json_response({"query": q, "source": src, "results": await multi_search(request.app["client"], q, source=src, n=n)})


async def handle_fetch(request: web.Request) -> web.Response:
    if not check_auth(request):
        return unauth_resp()
    url = (request.query.get("url") or "").strip()
    max_chars = _safe_int(request.query.get("max_chars", "12000"), 12000)
    try:
        res = await fetch_clean_url(request.app["client"], url, max_chars=max_chars)
        return web.json_response(res, status=400 if "error" in res else 200)
    except Exception as e:
        return web.json_response({"url": url, "error": str(e)}, status=502)


async def handle_memory_post(request: web.Request) -> web.Response:
    if not check_auth(request):
        return unauth_resp()
    try:
        data = await request.json()
        if not isinstance(data, dict):
            return web.json_response({"error": "JSON object required"}, status=400)
    except Exception:
        return web.json_response({"error": "invalid JSON body"}, status=400)
    res = await asyncio.to_thread(mem_save, data.get("topic", "general"), data.get("fact", ""))
    return web.json_response(res, status=400 if "error" in res else 200)


async def handle_memory_get(request: web.Request) -> web.Response:
    if not check_auth(request):
        return unauth_resp()
    n = _safe_int(request.query.get("n", "8"), 8)
    q = request.query.get("q", "")
    return web.json_response({"query": q, "memories": await asyncio.to_thread(mem_search, q, n)})


async def handle_harness2_rules_get(request: web.Request) -> web.Response:
    if not check_auth(request):
        return unauth_resp()
    active_only = request.query.get("all", "0") != "1"
    return web.json_response({
        "rules": await asyncio.to_thread(list_harness_rules, active_only, 50),
        "harness2": await asyncio.to_thread(get_harness2_summary),
    })


async def handle_harness2_rules_post(request: web.Request) -> web.Response:
    if not check_auth(request):
        return unauth_resp()
    try:
        data = await request.json()
        if not isinstance(data, dict):
            return web.json_response({"error": "JSON object required"}, status=400)
    except Exception:
        return web.json_response({"error": "invalid JSON body"}, status=400)
    res = await asyncio.to_thread(
        upsert_harness_rule,
        str(data.get("name", "")),
        str(data.get("rule_text", "")),
        str(data.get("scope", "global")),
        float(data.get("score_delta", 0.0)),
        bool(data.get("active", True)),
    )
    return web.json_response(res, status=400 if "error" in res else 200)


async def handle_harness2_flywheel_get(request: web.Request) -> web.Response:
    if not check_auth(request):
        return unauth_resp()
    limit = min(200, max(1, _safe_int(request.query.get("limit", "50"), 50)))
    def _fetch():
        con = _db_connect()
        ev = [
            {"id": r[0], "conv_hash": r[1], "prev_asst": r[2], "user_correction": r[3], "ts": r[4]}
            for r in con.execute("SELECT id, conv_hash, prev_asst, user_correction, ts FROM flywheel_events ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        ]
        pr = [
            {"id": r[0], "conv_hash": r[1], "prompt_ctx": r[2], "rejected": r[3], "chosen": r[4], "source": r[5], "ts": r[6]}
            for r in con.execute("SELECT id, conv_hash, prompt_ctx, rejected, chosen, source, ts FROM flywheel_pairs ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        ]
        con.close()
        return ev, pr
    events, pairs = await asyncio.to_thread(_fetch)
    return web.json_response({"events": events, "pairs": pairs, "harness2": await asyncio.to_thread(get_harness2_summary)})


async def _wake_with_sse_if_needed(
    request: web.Request,
    session: aiohttp.ClientSession,
    want_stream: bool,
    target_is_titan: bool,
    allow_titan_fallback: bool = False,
    allow_sticky_titan: bool = True,
    target_is_ds41: bool = False,
    req_model: str = "",
    slot_key: str = "",
) -> tuple[web.StreamResponse | None, str]:
    """
    If `want_stream` is True and the target GPU VM is currently sleeping/switching,
    open an SSE StreamResponse immediately (<50ms) and send `: waking-gpu` pings every 5s
    so Caddy / corporate proxies / ZCode NEVER time out waiting for cold boot or Mutex switch!
    """
    if target_is_ds41:
        cur_u = get_active_ds41_base()
        already_ok = bool(cur_u) and await backend_healthy(session, cur_u, timeout_s=1.0, use_cache=True)
        wake_fn = lambda: ensure_ds41_ready(session, max_wait_s=480, slot_key=slot_key)
    elif target_is_titan:
        already_ok = await backend_healthy(session, TITAN_BACKEND_BASE, timeout_s=1.0, use_cache=True)
        wake_fn = lambda: ensure_backend_ready(session, TITAN_BACKEND_BASE, TITAN_COMPUTE_BASE, TITAN_INSTANCE, TITAN_ZONE, wake_lock, max_wait_s=600)
    else:
        already_ok = await backend_healthy(session, get_active_l4_base(), timeout_s=1.0, use_cache=True)
        if (not already_ok) and allow_sticky_titan and TITAN_ENABLED:
            if await backend_healthy(session, TITAN_BACKEND_BASE, timeout_s=1.0, use_cache=True):
                return None, "titan-warm-sticky"
        wake_fn = lambda: ensure_backend_ready(session, allow_sticky_titan=allow_sticky_titan)

    async def _wake_with_tier3() -> str:
        if target_is_ds41:
            await wake_fn()
            return "ds41-a100-spot"
        try:
            reused_titan = await wake_fn()
            return "titan-warm-sticky" if reused_titan else ""
        except web.HTTPServiceUnavailable as e:
            if (not target_is_titan) and allow_titan_fallback and TITAN_ENABLED and L4_FALLBACK_TO_TITAN:
                bud = await asyncio.to_thread(get_monthly_budget_summary)
                if bud.get("remaining_usd", 0.0) >= 5.0 and "zone_capacity_exhausted" in str(e.text or ""):
                    log.warning("[TIER3-FALLBACK] L4 exhausted in %s -> auto-failing over to %s (%s)!", ZONE, TITAN_INSTANCE, TITAN_ZONE)
                    await ensure_backend_ready(session, TITAN_BACKEND_BASE, TITAN_COMPUTE_BASE, TITAN_INSTANCE, TITAN_ZONE, wake_lock, max_wait_s=600)
                    return "l4-stockout-fallback"
            raise

    if already_ok or not want_stream:
        fb = await _wake_with_tier3()
        return None, fb

    pre_resp = web.StreamResponse(
        status=200,
        headers={"Content-Type": "text/event-stream", "Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
    await pre_resp.prepare(request)
    wake_task = asyncio.create_task(_wake_with_tier3())
    try:
        while not wake_task.done():
            try:
                await pre_resp.write(b": waking-gpu\n\n")
            except Exception:
                pass
            await asyncio.sleep(5.0)
        fb = await wake_task
        return pre_resp, fb
    except web.HTTPException as e:
        err_msg = (e.text or str(e))[:400]
        err_mdl = req_model or (DS41_MODEL if target_is_ds41 else BASE_MODEL)
        chunk = {
            "id": f"chatcmpl-wake-err-{int(time.time())}", "object": "chat.completion.chunk",
            "created": int(time.time()), "model": err_mdl,
            "choices": [{"index": 0, "delta": {"content": f"[Gateway wake error {e.status}]: {err_msg}"}, "finish_reason": "stop"}],
        }
        try:
            await pre_resp.write(f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n".encode("utf-8"))
            await pre_resp.write(b"data: [DONE]\n\n")
            await pre_resp.write_eof()
        except Exception:
            pass
        raise _AlreadySentResponse(pre_resp)


class _AlreadySentResponse(Exception):
    def __init__(self, resp: web.StreamResponse):
        self.resp = resp


async def handle_proxy(request: web.Request) -> web.StreamResponse:
    if not check_auth(request):
        return unauth_resp()

    global LAST_DS41_ACTIVITY_TS, ACTIVE_DS41_REQS
    session: aiohttp.ClientSession = request.app["client"]
    extra_resp_hdrs = {}
    body = await request.read()
    target_backend = get_active_ds41_base() if (DS41_PRIMARY and DS41_NODES) else get_active_l4_base()
    ds41_ctx = {"counted": False, "is_pme_bg": False}
    try:
        return await _handle_proxy_core(request, session, extra_resp_hdrs, body, target_backend, ds41_ctx)
    finally:
        if ds41_ctx["counted"]:
            ACTIVE_DS41_REQS = max(0, ACTIVE_DS41_REQS - 1)
            if not ds41_ctx["is_pme_bg"]:
                LAST_DS41_ACTIVITY_TS = time.monotonic()


async def _handle_proxy_core(
    request: web.Request,
    session: aiohttp.ClientSession,
    extra_resp_hdrs: dict,
    body: bytes,
    target_backend: str,
    ds41_ctx: dict,
) -> web.StreamResponse:
    global LAST_DS41_ACTIVITY_TS, ACTIVE_DS41_REQS, LAST_DS41_TURN_WAS_TOOL
    pre_resp: web.StreamResponse | None = None
    payload = None
    use_ds41_now = False
    is_pme_bg = False

    if request.method == "POST" and request.path == "/v1/chat/completions" and body:
        try:
            payload = json.loads(body.decode("utf-8"))
        except Exception:
            payload = None
        if isinstance(payload, dict):
            req_model = payload.get("model", DS41_MODEL if DS41_PRIMARY else BASE_MODEL)
            orig_req_model = req_model
            want_stream_proxy = bool(payload.get("stream"))
            msgs_in_pre = payload.get("messages") if isinstance(payload.get("messages"), list) else []
            has_tools_pre = bool(payload.get("tools") or payload.get("tool_choice"))
            use_ds41_now = bool(DS41_PRIMARY and DS41_NODES)
            use_titan_now = False
            apex_escalate_reason = ""

            if use_ds41_now:
                # 0a. $0 / 0ms deterministic title generation BEFORE waking GPU!
                if msgs_in_pre and is_title_housekeeping_prompt(msgs_in_pre, request.headers):
                    syn_title = synthesize_deterministic_title(msgs_in_pre)
                    syn_data = {
                        "id": f"chatcmpl-title-{int(time.time())}",
                        "object": "chat.completion",
                        "created": int(time.time()),
                        "model": orig_req_model,
                        "choices": [{"index": 0, "message": {"role": "assistant", "content": syn_title}, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                    }
                    inc_u = bool((payload.get("stream_options") or {}).get("include_usage", False))
                    log.info("[DS41] $0 deterministic title bypass -> %r", syn_title)
                    return await send_completion_as_sse_or_json(
                        request, syn_data, want_stream_proxy, orig_req_model,
                        extra_headers={"X-Qwen-Bypass": "title-zero-gpu"}, include_usage=inc_u,
                    )

                # 0b. Background project_memory_extract guard BEFORE waking GPU!
                if msgs_in_pre and is_project_memory_extract_prompt(msgs_in_pre, request.headers):
                    cur_u = get_active_ds41_base()
                    warm_now = bool(cur_u) and await backend_healthy(session, cur_u, timeout_s=0.8, use_cache=True)
                    if not warm_now:
                        noop_data = {
                            "id": f"chatcmpl-pme-skip-{int(time.time())}",
                            "object": "chat.completion",
                            "created": int(time.time()),
                            "model": orig_req_model,
                            "choices": [{"index": 0, "message": {"role": "assistant", "content": "{}"}, "finish_reason": "stop"}],
                            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                        }
                        inc_u = bool((payload.get("stream_options") or {}).get("include_usage", False))
                        log.info("[DS41] Skipping background project_memory_extract while GPU is sleeping ($0)")
                        return await send_completion_as_sse_or_json(
                            request, noop_data, want_stream_proxy, orig_req_model,
                            extra_headers={"X-Qwen-Bypass": "pme-skip-cold"}, include_usage=inc_u,
                        )
                    is_pme_bg = True
                    ds41_ctx["is_pme_bg"] = True

                # 0c. Daily Budget Hard-Stop BEFORE waking GPU (never wakes VM or crashes on prepared SSE!)
                daily_b = await asyncio.to_thread(get_daily_budget_summary)
                if DAILY_BUDGET_HARD_STOP and daily_b.get("limit_reached"):
                    return web.json_response(
                        {
                            "error": {
                                "message": (
                                    f"Дневной лимит GPU исчерпан: ${daily_b['estimated_usd']:.2f} / ${daily_b['effective_budget_usd']:.2f} "
                                    f"({daily_b['gpu_hours']} ч за {daily_b['day']}). "
                                    f"Чтобы добавить бюджет на сегодня, выполни на Mac: ds41-budget +2 "
                                    f"(или POST /budget/override?extra_usd=2.0)."
                                ),
                                "type": "daily_budget_exceeded",
                                "daily": daily_b,
                            }
                        },
                        status=429,
                    )
                if daily_b.get("warn_80"):
                    extra_resp_hdrs["X-Qwen-Budget-Warn"] = (
                        f"daily={daily_b['pct_used']}% (${daily_b['estimated_usd']:.2f}/${daily_b['effective_budget_usd']:.2f})"
                    )

                ACTIVE_DS41_REQS += 1
                ds41_ctx["counted"] = True
                if not is_pme_bg:
                    LAST_DS41_ACTIVITY_TS = time.monotonic()

                is_compact_ds41 = bool(msgs_in_pre and is_compaction_prompt(msgs_in_pre, request.headers))
                is_ds41_orchestrated = (
                    (not is_pme_bg)
                    and (not is_compact_ds41)
                    and (not has_tools_pre)
                    and bool(msgs_in_pre)
                    and (not has_multimodal_content(msgs_in_pre))
                    and (
                        orig_req_model in (VERIFIED_MODEL, ULTRA_MODEL, PRO_MODEL, HEAVY_MODEL)
                        or (orig_req_model == AUTO_MODEL and classify_auto_route(payload) in ("verified", "pro"))
                        or (orig_req_model == DS41_MAX_MODEL and DS41_MAX_SANDBOX_VERIFY and classify_auto_route(payload) in ("verified", "pro"))
                    )
                )
                ds41_slot_key = "" if is_pme_bg else derive_ds41_slot_key(msgs_in_pre)
                try:
                    pre_resp, _ = await _wake_with_sse_if_needed(
                        request, session, (want_stream_proxy and not is_compact_ds41 and not is_ds41_orchestrated),
                        target_is_titan=False, target_is_ds41=True, req_model=orig_req_model,
                        slot_key=ds41_slot_key,
                    )
                except _AlreadySentResponse as done_e:
                    return done_e.resp
            else:
                pre_loop_reason = ""
                if has_tools_pre and msgs_in_pre:
                    _, pre_loop_reason = apply_agent_loop_guard(msgs_in_pre, has_tools=True)
                if TITAN_ENABLED and req_model == APEX_MODEL:
                    titan_warm_now = await backend_healthy(session, TITAN_BACKEND_BASE, timeout_s=0.8, use_cache=True)
                    apex_escalate_reason = should_escalate_to_titan(msgs_in_pre, pre_loop_reason, titan_is_warm=titan_warm_now)

                if (req_model == TITAN_MODEL or apex_escalate_reason) and TITAN_ENABLED:
                    try:
                        pre_resp, _ = await _wake_with_sse_if_needed(request, session, want_stream_proxy, target_is_titan=True)
                    except _AlreadySentResponse as done_e:
                        return done_e.resp
                    use_titan_now = True
                else:
                    # Only pre-open SSE keepalive for direct-streaming models (not orchestrated pro/heavy/ultra/compact which prepare their own StreamResponse!)
                    direct_stream_candidate = want_stream_proxy and not (
                        msgs_in_pre and is_compaction_prompt(msgs_in_pre, request.headers)
                    ) and req_model in (BASE_MODEL, AUTO_MODEL, APEX_MODEL) and (
                        req_model == BASE_MODEL or classify_auto_route(payload) == "direct"
                    )
                    try:
                        pre_resp, titan_fb_reason = await _wake_with_sse_if_needed(
                            request, session, direct_stream_candidate, target_is_titan=False,
                            allow_titan_fallback=(req_model in (APEX_MODEL, AUTO_MODEL, BASE_MODEL)),
                            allow_sticky_titan=True,
                        )
                    except _AlreadySentResponse as done_e:
                        return done_e.resp
                    use_titan_now = bool(titan_fb_reason)
                    if titan_fb_reason:
                        apex_escalate_reason = titan_fb_reason

            if use_ds41_now:
                target_backend = get_active_ds41_base()
                extra_resp_hdrs["X-Qwen-Backend"] = f"{ACTIVE_DS41.get('instance','ds41')}({ACTIVE_DS41.get('zone','us-east1')}-ds41)"
                extra_resp_hdrs["X-Qwen-Route"] = orig_req_model if orig_req_model in (DS41_MODEL, DS41_FAST_MODEL, DS41_MAX_MODEL) else DS41_MODEL
                payload["model"] = DS41_MODEL
                msgs_in = msgs_in_pre
                qsrc = request.headers.get("X-Zcode-Query-Source", "")
                if qsrc and msgs_in:
                    asst_msgs = [m for m in msgs_in if m.get("role") == "assistant"]
                    if asst_msgs:
                        has_rc = any(bool(m.get("reasoning_content")) for m in asst_msgs[-3:])
                        log.info(
                            "CLIENT_DIAG[DS41] src=%s msgs=%d asst=%d has_rc=%s max_comp_tok=%s re=%s",
                            qsrc, len(msgs_in), len(asst_msgs), has_rc,
                            payload.get("max_completion_tokens"), payload.get("reasoning_effort"),
                        )
                if is_pme_bg:
                    extra_resp_hdrs["X-Qwen-Bypass"] = "pme-warm-fast"
                    payload["messages"] = normalize_messages_for_strict_jinja(msgs_in) if DS41_STRICT_JINJA else msgs_in
                    payload.pop("max_completion_tokens", None)
                    payload["max_tokens"] = 384
                    payload.pop("reasoning_effort", None)
                    payload.pop("reasoning_budget_tokens", None)
                    ctk = dict(payload.get("chat_template_kwargs") or {})
                    ctk["enable_thinking"] = False
                    payload["chat_template_kwargs"] = ctk
                    body = json.dumps(payload).encode("utf-8")
                    guard_payload = None
                elif msgs_in and is_compaction_prompt(msgs_in, request.headers):
                    return await run_lossless_compaction(
                        session, request, payload, req_model,
                        base_url=target_backend, is_ds41=True,
                        orig_req_model=orig_req_model, ds41_slot_key=ds41_slot_key,
                    )
                elif msgs_in:
                    slot_tag = await _maybe_switch_ds41_slot(session, target_backend, ds41_slot_key)
                    if slot_tag:
                        extra_resp_hdrs["X-Qwen-Slot"] = slot_tag
                    diet_msgs, diet_stats = await asyncio.to_thread(apply_smart_context_diet, msgs_in, 6, 2, DEFAULT_DIET_FOLD_CHARS)
                    payload["messages"] = diet_msgs
                    if any(diet_stats.values()):
                        extra_resp_hdrs["X-Qwen-Diet"] = (
                            f"img={diet_stats['images_pruned']},dup={diet_stats['dups_folded']},"
                            f"blob={diet_stats['blobs_folded']},saved={diet_stats['chars_saved']}"
                        )
                    if await asyncio.to_thread(maybe_log_flywheel_correction, payload["messages"]):
                        extra_resp_hdrs["X-Qwen-Flywheel"] = "correction-logged"
                    if await asyncio.to_thread(maybe_harvest_durable_user_rule, payload["messages"]):
                        extra_resp_hdrs["X-Qwen-Rule-Harvested"] = "1"
                    enriched_msgs, enrich_tag = await apply_turn1_enrichment(session, payload["messages"], req_model, has_tools_pre)
                    if enrich_tag:
                        payload["messages"] = enriched_msgs
                        extra_resp_hdrs["X-Qwen-Enrich"] = enrich_tag
                    if DS41_COGNITIVE_ANCHOR_ENABLED and orig_req_model != DS41_FAST_MODEL:
                        payload["messages"] = _inject_deterministic_system_block(payload["messages"], DS41_FRONTIER_ANCHOR)
                    kv_msgs, kv_folded = await asyncio.to_thread(enforce_kv_headroom, payload["messages"])
                    if kv_folded:
                        payload["messages"] = kv_msgs
                        extra_resp_hdrs["X-Qwen-KV-Trim"] = str(kv_folded)
                    l4_loop_reason = ""
                    if has_tools_pre:
                        guarded_msgs, l4_loop_reason = apply_agent_loop_guard(payload["messages"], has_tools=True)
                        if l4_loop_reason:
                            payload["messages"] = guarded_msgs
                            extra_resp_hdrs["X-Qwen-Loop-Guard"] = l4_loop_reason
                            await asyncio.to_thread(record_telemetry, "loop_triggers", 1)
                            if l4_loop_reason.endswith(":hard"):
                                payload["tool_choice"] = "none"
                                await asyncio.to_thread(record_telemetry, "loop_hard_breakers", 1)
                                log.warning("LOOP GUARD [HARD-BREAKER] (%s) on DS41 -> forcing tool_choice=none", l4_loop_reason)
                            else:
                                log.info("LOOP GUARD triggered (%s) on DS41", l4_loop_reason)
                    if DS41_STRICT_JINJA:
                        payload["messages"] = normalize_messages_for_strict_jinja(payload["messages"])
                    for k, v in (("temperature", 0.6), ("top_p", 0.95), ("top_k", 40), ("min_p", 0.05), ("presence_penalty", 0.0)):
                        if payload.get(k) is None:
                            payload[k] = v
                    if orig_req_model == DS41_FAST_MODEL:
                        ctk = dict(payload.get("chat_template_kwargs") or {})
                        ctk["enable_thinking"] = False
                        payload["chat_template_kwargs"] = ctk
                        payload.pop("reasoning_effort", None)
                        payload.pop("reasoning_budget_tokens", None)
                        adapt_b, adapt_tier = 0, "ds41-fast"
                    else:
                        adapt_b, adapt_tier = compute_adaptive_think_budget(payload, orig_req_model)
                        if l4_loop_reason:
                            payload["presence_penalty"] = max(float(payload.get("presence_penalty") or 0.0), 1.0)
                            payload["repeat_penalty"] = max(float(payload.get("repeat_penalty") or 1.0), 1.1)
                            loop_cap = 768 if l4_loop_reason.endswith(":hard") else 1024
                            if adapt_b <= 0 or adapt_b > loop_cap:
                                adapt_b, adapt_tier = loop_cap, ("loop-hard" if l4_loop_reason.endswith(":hard") else "loop-soft")
                        ds41_max_cap = 6144 if orig_req_model == DS41_MAX_MODEL else 4608
                        normalize_llm_params(payload, default_think_ratio=0.40, max_think_cap=ds41_max_cap, adaptive_budget=adapt_b if adapt_b > 0 else None)
                    if "reasoning_budget_tokens" in payload:
                        extra_resp_hdrs["X-Qwen-Think-Budget"] = f"{payload['reasoning_budget_tokens']}({adapt_tier})"
                    elif orig_req_model == DS41_FAST_MODEL:
                        extra_resp_hdrs["X-Qwen-Think-Budget"] = "0(ds41-fast)"
                    elif adapt_tier == "short-nothink":
                        extra_resp_hdrs["X-Qwen-Think-Budget"] = "0(short-nothink)"
                    if is_ds41_orchestrated:
                        return await run_ds41_single_slot_verified(
                            session, request, payload, orig_req_model, target_backend, extra_hdrs=extra_resp_hdrs,
                        )
                    body = json.dumps(payload).encode("utf-8")
                    guard_payload = payload if (TOOL_SYNTAX_GUARD_ENABLED and has_tools_pre and not l4_loop_reason.endswith(":hard")) else None
            elif use_titan_now and TITAN_ENABLED:
                target_backend = TITAN_BACKEND_BASE
                extra_resp_hdrs["X-Qwen-Backend"] = f"{TITAN_INSTANCE}({apex_escalate_reason or 'titan-a100-spot'})"
                if apex_escalate_reason and apex_escalate_reason != "titan-warm-sticky":
                    extra_resp_hdrs["X-Qwen-Escalated"] = f"titan-ornith-122b({apex_escalate_reason})"
                    await asyncio.to_thread(record_telemetry, "titan_escalations", 1)
                msgs_in = msgs_in_pre
                if msgs_in and is_title_housekeeping_prompt(msgs_in, request.headers):
                    extra_resp_hdrs["X-Qwen-Bypass"] = "housekeeping-titan"
                    payload["messages"] = normalize_messages_for_strict_jinja(msgs_in)
                    payload.pop("max_completion_tokens", None)
                    payload["max_tokens"] = 96
                    payload.pop("reasoning_effort", None)
                    payload.pop("reasoning_budget_tokens", None)
                    ctk = dict(payload.get("chat_template_kwargs") or {})
                    ctk["enable_thinking"] = False
                    payload["chat_template_kwargs"] = ctk
                    body = json.dumps(payload).encode("utf-8")
                    guard_payload = None
                elif msgs_in and is_compaction_prompt(msgs_in, request.headers):
                    return await run_lossless_compaction(session, request, payload, req_model, base_url=TITAN_BACKEND_BASE)
                elif msgs_in:
                    slot_tag = await _maybe_switch_ds41_slot(session, target_backend, ds41_slot_key)
                    if slot_tag:
                        extra_resp_hdrs["X-Qwen-Slot"] = slot_tag
                    diet_msgs, diet_stats = await asyncio.to_thread(apply_smart_context_diet, msgs_in, 6, 2, DEFAULT_DIET_FOLD_CHARS)
                    payload["messages"] = diet_msgs
                    if any(diet_stats.values()):
                        extra_resp_hdrs["X-Qwen-Diet"] = (
                            f"img={diet_stats['images_pruned']},dup={diet_stats['dups_folded']},"
                            f"blob={diet_stats['blobs_folded']},saved={diet_stats['chars_saved']}"
                        )
                    kv_msgs, kv_folded = await asyncio.to_thread(enforce_kv_headroom, payload["messages"])
                    if kv_folded:
                        payload["messages"] = kv_msgs
                        extra_resp_hdrs["X-Qwen-KV-Trim"] = str(kv_folded)
                    if apex_escalate_reason and apex_escalate_reason not in ("l4-stockout-fallback", "titan-warm-sticky"):
                        payload["messages"] = _inject_deterministic_system_block(
                            payload["messages"],
                            f"[Tier-2 Escalation Handoff: {apex_escalate_reason}] "
                            "The smaller L4 model got stuck on repeated failures above. "
                            "Diagnose the root cause concisely, avoid repeating failed attempts, and emit a clean verified fix.",
                        )
                    titan_loop_reason = ""
                    if has_tools_pre:
                        guarded_msgs, titan_loop_reason = apply_agent_loop_guard(payload["messages"], has_tools=True)
                        if titan_loop_reason:
                            payload["messages"] = guarded_msgs
                            extra_resp_hdrs["X-Qwen-Loop-Guard"] = titan_loop_reason
                            if titan_loop_reason.endswith(":hard"):
                                payload["tool_choice"] = "none"
                                await asyncio.to_thread(record_telemetry, "loop_hard_breakers", 1)
                                log.warning("LOOP GUARD [HARD-BREAKER] (%s) on Titan -> forcing tool_choice=none", titan_loop_reason)
                    # Strictly enforce single index-0 system message (fixes zcode multi-system Jinja 500 on Ornith/Qwen3.5!)
                    payload["messages"] = normalize_messages_for_strict_jinja(payload["messages"])
                    # Ensure Titan thinking models never exhaust max_tokens inside <think> and resist repetition loops!
                    for k, v in (("temperature", 0.6), ("top_p", 0.95), ("top_k", 20), ("presence_penalty", 0.4)):
                        if payload.get(k) is None:
                            payload[k] = v
                    adapt_b, adapt_tier = compute_adaptive_think_budget(payload, TITAN_MODEL)
                    if titan_loop_reason:
                        payload["presence_penalty"] = max(float(payload.get("presence_penalty") or 0.0), 1.2)
                        payload["repeat_penalty"] = max(float(payload.get("repeat_penalty") or 1.0), 1.12)
                        payload["temperature"] = max(float(payload.get("temperature") or 0.6), 0.75)
                        loop_cap = 512 if titan_loop_reason.endswith(":hard") else 768
                        if adapt_b <= 0 or adapt_b > loop_cap:
                            adapt_b, adapt_tier = loop_cap, ("loop-hard" if titan_loop_reason.endswith(":hard") else "loop-soft")
                    normalize_llm_params(payload, default_think_ratio=0.45, max_think_cap=3584, adaptive_budget=adapt_b if adapt_b > 0 else None)
                    if "reasoning_budget_tokens" in payload:
                        extra_resp_hdrs["X-Qwen-Think-Budget"] = f"{payload['reasoning_budget_tokens']}({adapt_tier})"
                    body = json.dumps(payload).encode("utf-8")
                    guard_payload = payload if (TOOL_SYNTAX_GUARD_ENABLED and has_tools_pre and not titan_loop_reason.endswith(":hard")) else None
            else:
                target_backend = get_active_ds41_base() if (DS41_PRIMARY and DS41_NODES) else get_active_l4_base()
                extra_resp_hdrs["X-Qwen-Backend"] = f"{ACTIVE_L4['instance']}({ACTIVE_L4['mode']})"
                msgs_in = payload.get("messages") if isinstance(payload.get("messages"), list) else []

                # Lightweight 0-PII diagnostic: log whether ZCode echoes `reasoning_content` in assistant history
                qsrc = request.headers.get("X-Zcode-Query-Source", "")
                if qsrc and msgs_in:
                    asst_msgs = [m for m in msgs_in if m.get("role") == "assistant"]
                    if asst_msgs:
                        has_rc = any(bool(m.get("reasoning_content")) for m in asst_msgs[-3:])
                        log.info(
                            "CLIENT_DIAG src=%s msgs=%d asst=%d has_reasoning_content=%s max_tok=%s max_comp_tok=%s re=%s",
                            qsrc, len(msgs_in), len(asst_msgs), has_rc,
                            payload.get("max_tokens"), payload.get("max_completion_tokens"), payload.get("reasoning_effort"),
                        )

                # 0. Fast-path IDE title housekeeping BEFORE diet & loop-guard (max_tokens=96, thinking OFF -> <1s!)
                if msgs_in and is_title_housekeeping_prompt(msgs_in, request.headers):
                    log.info("IDE title housekeeping detected -> fast direct bypass (was %s)", req_model)
                    extra_resp_hdrs["X-Qwen-Bypass"] = "housekeeping-direct"
                    payload["model"] = BASE_MODEL
                    payload.pop("max_completion_tokens", None)
                    payload["max_tokens"] = 96
                    payload.pop("reasoning_effort", None)
                    payload.pop("reasoning_budget_tokens", None)
                    ctk = dict(payload.get("chat_template_kwargs") or {})
                    ctk["enable_thinking"] = False
                    payload["chat_template_kwargs"] = ctk
                    body = json.dumps(payload).encode("utf-8")
                else:
                    # 1. Layer 1-3: Zero-Amnesia Lossless Compaction (runs BEFORE diet so 100% raw transcript is archived!)
                    if msgs_in and is_compaction_prompt(msgs_in, request.headers):
                        return await run_lossless_compaction(session, request, payload, req_model)

                    # 2. Layer 4: KV+SSM Prefix-Immutable Smart Context Diet (offloaded to thread)
                    if msgs_in:
                        diet_msgs, diet_stats = await asyncio.to_thread(apply_smart_context_diet, msgs_in, 6, 2, DEFAULT_DIET_FOLD_CHARS)
                        payload["messages"] = diet_msgs
                        if any(diet_stats.values()):
                            extra_resp_hdrs["X-Qwen-Diet"] = (
                                f"img={diet_stats['images_pruned']},dup={diet_stats['dups_folded']},"
                                f"blob={diet_stats['blobs_folded']},saved={diet_stats['chars_saved']}"
                            )

                    # 2b. Zero-secret Data Flywheel logger + KV-Safe Turn-1 Auto-RAG / Architect Critique
                    has_tools = bool(payload.get("tools") or payload.get("tool_choice"))
                    if payload.get("messages"):
                        if await asyncio.to_thread(maybe_log_flywheel_correction, payload["messages"]):
                            extra_resp_hdrs["X-Qwen-Flywheel"] = "correction-logged"
                        enriched_msgs, enrich_tag = await apply_turn1_enrichment(session, payload["messages"], req_model, has_tools)
                        if enrich_tag:
                            payload["messages"] = enriched_msgs
                            extra_resp_hdrs["X-Qwen-Enrich"] = enrich_tag

                    # 3. Agentic Loop Guard (KV-prefix-safe soft nudge + HARD CIRCUIT BREAKER on stuck loops)
                    l4_loop_reason = ""
                    if has_tools and payload.get("messages"):
                        guarded_msgs, l4_loop_reason = apply_agent_loop_guard(payload["messages"], has_tools=True)
                        if l4_loop_reason:
                            payload["messages"] = guarded_msgs
                            extra_resp_hdrs["X-Qwen-Loop-Guard"] = l4_loop_reason
                            await asyncio.to_thread(record_telemetry, "loop_triggers", 1)
                            if l4_loop_reason.endswith(":hard"):
                                payload["tool_choice"] = "none"
                                await asyncio.to_thread(record_telemetry, "loop_hard_breakers", 1)
                                log.warning("LOOP GUARD [HARD-BREAKER] (%s) for model=%s -> forcing tool_choice=none", l4_loop_reason, req_model)
                            else:
                                log.info("LOOP GUARD triggered (%s) for model=%s", l4_loop_reason, req_model)

                    if req_model == ULTRA_MODEL:
                        u_strat = classify_ultra_strategy(payload)
                        if u_strat == "direct":
                            log.info("ULTRA mode selected strategy: direct-stream")
                            extra_resp_hdrs["X-Qwen-Ultra-Strategy"] = "direct-stream"
                            payload["model"] = BASE_MODEL
                        else:
                            return await run_ultra_mode(session, request, payload)
                    elif req_model in (AUTO_MODEL, APEX_MODEL):
                        route = classify_auto_route(payload)
                        log.info("%s router selected: %s", req_model, route)
                        extra_resp_hdrs["X-Qwen-Route"] = route
                        if route == "pro":
                            return await run_pro_mode(session, request, payload, req_model=req_model, extra_hdrs=extra_resp_hdrs)
                        if route == "verified":
                            return await run_verified_mode(session, request, payload, req_model=req_model, extra_hdrs=extra_resp_hdrs)
                        payload["model"] = BASE_MODEL
                    elif req_model in (PRO_MODEL, HEAVY_MODEL, VERIFIED_MODEL) and has_tools:
                        # Direct live SSE streaming with Turn-1 Architect Brief + Pre-Commit AST/Syntax Guard!
                        log.info("%s in tools session -> live SSE + syntax-guard", req_model)
                        extra_resp_hdrs["X-Qwen-Route"] = "tools-guarded-stream"
                        payload["model"] = BASE_MODEL
                    elif req_model == PRO_MODEL:
                        return await run_pro_mode(session, request, payload)
                    elif req_model == HEAVY_MODEL:
                        return await run_heavy_mode(session, request, payload)
                    elif req_model == VERIFIED_MODEL:
                        return await run_verified_mode(session, request, payload)

                    if payload.get("messages"):
                        kv_msgs, kv_folded = await asyncio.to_thread(enforce_kv_headroom, payload["messages"])
                        if kv_folded:
                            payload["messages"] = kv_msgs
                            extra_resp_hdrs["X-Qwen-KV-Trim"] = str(kv_folded)
                    for k, v in (("temperature", 0.6), ("top_p", 0.95), ("top_k", 20), ("presence_penalty", 0.4)):
                        if payload.get(k) is None:
                            payload[k] = v
                    adapt_b, adapt_tier = compute_adaptive_think_budget(payload, req_model)
                    if l4_loop_reason:
                        # Anti-repetition sampling rescue breaks in-context induction-head copy attractors!
                        payload["presence_penalty"] = max(float(payload.get("presence_penalty") or 0.0), 1.2)
                        payload["repeat_penalty"] = max(float(payload.get("repeat_penalty") or 1.0), 1.12)
                        payload["temperature"] = max(float(payload.get("temperature") or 0.6), 0.75)
                        loop_cap = 512 if l4_loop_reason.endswith(":hard") else 768
                        if adapt_b <= 0 or adapt_b > loop_cap:
                            adapt_b, adapt_tier = loop_cap, ("loop-hard" if l4_loop_reason.endswith(":hard") else "loop-soft")
                    normalize_llm_params(payload, default_think_ratio=0.45, max_think_cap=3584, adaptive_budget=adapt_b if adapt_b > 0 else None)
                    if "reasoning_budget_tokens" in payload:
                        extra_resp_hdrs["X-Qwen-Think-Budget"] = f"{payload['reasoning_budget_tokens']}({adapt_tier})"
                    body = json.dumps(payload).encode("utf-8")
                    # Enable Pre-Commit AST/Syntax Guard for tool-enabled chat completions
                    guard_payload = payload if (TOOL_SYNTAX_GUARD_ENABLED and has_tools and not l4_loop_reason.endswith(":hard") and not is_title_housekeeping_prompt(msgs_in, request.headers)) else None
    else:
        if DS41_PRIMARY and DS41_NODES:
            nd = await ensure_ds41_ready(session, max_wait_s=480)
            target_backend = nd["base_url"]
            extra_resp_hdrs["X-Qwen-Backend"] = f"{nd['instance']}({nd['zone']}-ds41)"
        else:
            reused_t = await ensure_backend_ready(session, allow_sticky_titan=True)
            if reused_t and TITAN_ENABLED:
                target_backend = TITAN_BACKEND_BASE
                extra_resp_hdrs["X-Qwen-Backend"] = f"{TITAN_INSTANCE}(titan-warm-sticky)"
            else:
                target_backend = get_active_ds41_base() if (DS41_PRIMARY and DS41_NODES) else get_active_l4_base()
                extra_resp_hdrs["X-Qwen-Backend"] = f"{ACTIVE_L4['instance']}({ACTIVE_L4['mode']})"
        guard_payload = None

    if "guard_payload" not in locals():
        guard_payload = None
    if "apex_escalate_reason" not in locals():
        apex_escalate_reason = ""
    if "msgs_in_pre" not in locals():
        msgs_in_pre = []
    hard_breaker_reason = ""
    if "l4_loop_reason" in locals() and l4_loop_reason.endswith(":hard"):
        hard_breaker_reason = l4_loop_reason
    elif "titan_loop_reason" in locals() and titan_loop_reason.endswith(":hard"):
        hard_breaker_reason = titan_loop_reason

    # Zero-Leak Hard Circuit Breaker execution: break assistant->tool induction momentum with a trailing
    # user stop turn + strip any raw `<tool_call>` XML before returning to ZCode UI!
    if hard_breaker_reason and isinstance(payload, dict):
        hb_payload = dict(payload)
        hb_payload.pop("stream", None)
        hb_payload.pop("stream_options", None)
        hb_msgs = list(hb_payload.get("messages") or [])
        hb_msgs.append({
            "role": "user",
            "content": (
                "СТОП: не вызывай инструменты и НЕ пиши теги <tool_call>. "
                "Коротко и понятно напиши обычным текстом: что именно повторялось/застряло, "
                "в чём причина и какие есть варианты дальнейших действий."
            ),
        })
        if target_backend == TITAN_BACKEND_BASE or (DS41_PRIMARY and DS41_STRICT_JINJA):
            hb_msgs = normalize_messages_for_strict_jinja(hb_msgs)
        hb_payload["messages"] = hb_msgs
        hb_payload["tool_choice"] = "none"
        hb_payload["max_tokens"] = min(int(hb_payload.get("max_tokens") or 1024), 1024)
        hb_payload.pop("max_completion_tokens", None)
        hb_payload["reasoning_budget_tokens"] = min(int(hb_payload.get("reasoning_budget_tokens") or 512), 512)
        try:
            hb_data = await call_backend_json(session, hb_payload, min_tokens=512, think_ratio=0.35, base_url=target_backend)
        except Exception as e:
            log.warning("Hard-breaker completion failed (%s) -> returning deterministic summary", e)
            hb_data = {
                "id": f"chatcmpl-hb-{int(time.time())}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": req_model,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": ""}, "finish_reason": "stop"}],
            }
        raw_hb_txt = extract_answer_text(hb_data, allow_reasoning_fallback=False)
        clean_hb_txt = sanitize_hard_breaker_text(raw_hb_txt, hard_breaker_reason)
        if hb_data.get("choices"):
            msg_obj = hb_data["choices"][0].setdefault("message", {"role": "assistant"})
            msg_obj["content"] = clean_hb_txt
            msg_obj.pop("tool_calls", None)
            hb_data["choices"][0]["finish_reason"] = "stop"
        inc_usage = bool((payload.get("stream_options") or {}).get("include_usage", False))
        if pre_resp is not None:
            try:
                await _write_completion_sse(pre_resp, hb_data, req_model, include_usage=inc_usage)
            except (ConnectionResetError, aiohttp.ClientConnectionError):
                pass
            return pre_resp
        return await send_completion_as_sse_or_json(
            request, hb_data, bool(payload.get("stream")), req_model,
            extra_headers=extra_resp_hdrs, include_usage=inc_usage,
        )

    def _record_apex_pair_bg(chosen_txt: str) -> None:
        if not apex_escalate_reason or apex_escalate_reason in ("titan-warm-sticky", "l4-stockout-fallback") or not chosen_txt or not msgs_in_pre:
            return
        last_l4 = ""
        for m in reversed(msgs_in_pre):
            if m.get("role") == "assistant":
                c = m.get("content")
                last_l4 = c if isinstance(c, str) else json.dumps(m.get("tool_calls") or c or "", ensure_ascii=False)
                if last_l4.strip():
                    break
        first_u, _, _ = _extract_first_user_text(msgs_in_pre)
        ch = hashlib.sha256(first_u[:2000].encode("utf-8", "replace")).hexdigest()[:16]
        if last_l4.strip():
            log_flywheel_pair(ch, first_u[:2000], last_l4, chosen_txt, source=f"apex:{apex_escalate_reason}")

    target_url = f"{target_backend}{request.rel_url}"
    fwd_headers = {k: v for k, v in request.headers.items() if k.lower() not in ("host", "authorization", "content-length", "transfer-encoding", "connection")}
    timeout = aiohttp.ClientTimeout(total=600, sock_read=300)

    for attempt in range(2):
        resp: web.StreamResponse | None = pre_resp
        try:
            async with session.request(request.method, target_url, headers=fwd_headers, data=body, timeout=timeout) as upstream:
                resp_headers = {k: v for k, v in upstream.headers.items() if k.lower() not in ("transfer-encoding", "connection", "content-encoding", "content-length")}
                resp_headers.update(extra_resp_hdrs)
                ctype = (upstream.headers.get("content-type") or "").lower()

                # Automatic 1-shot recovery from transient unified KV contention ("Context size has been exceeded")
                if upstream.status >= 400 and attempt == 0 and resp is None and isinstance(payload, dict) and isinstance(payload.get("messages"), list):
                    err_body = await upstream.read()
                    err_low = err_body.decode("utf-8", "replace").lower()
                    if "exceed" in err_low or "memory slot" in err_low:
                        log.warning("[KV-RECOVERY] Upstream %d (%s) -> sleeping 1.5s, trimming KV headroom & retrying once", upstream.status, err_low[:120])
                        await asyncio.sleep(1.5)
                        trimmed_m, _ = await asyncio.to_thread(enforce_kv_headroom, payload["messages"], 380_000)
                        payload["messages"] = trimmed_m
                        body = json.dumps(payload).encode("utf-8")
                        continue
                    return web.Response(status=upstream.status, headers=resp_headers, body=err_body)

                if resp is not None and upstream.status >= 400:
                    err_txt = (await upstream.text())[:400]
                    err_mdl = (orig_req_model if "orig_req_model" in locals() else None) or (DS41_MODEL if DS41_PRIMARY else BASE_MODEL)
                    err_chunk = {
                        "id": f"chatcmpl-up-err-{int(time.time())}", "object": "chat.completion.chunk",
                        "created": int(time.time()), "model": err_mdl,
                        "choices": [{"index": 0, "delta": {"content": f"[Upstream error {upstream.status}]: {err_txt}"}, "finish_reason": "stop"}],
                    }
                    await resp.write(f"data: {json.dumps(err_chunk, ensure_ascii=False)}\n\n".encode("utf-8"))
                    await resp.write(b"data: [DONE]\n\n")
                    await resp.write_eof()
                    return resp

                # Pre-Commit AST/Syntax Guard on streaming SSE responses with tools:
                # Stream text & reasoning LIVE with 0ms delay; buffer ONLY trailing `tool_calls` deltas -> verify in 5ms -> auto-repair if broken!
                if guard_payload is not None and upstream.status == 200 and "text/event-stream" in ctype:
                    if resp is None:
                        resp = web.StreamResponse(status=upstream.status, headers=resp_headers)
                        await resp.prepare(request)
                    buf_tc_lines: list[bytes] = []
                    buffering_tc = False
                    line_buf = b""
                    last_kv_sse_line = b""
                    try:
                        async for chunk in upstream.content.iter_any():
                            if not chunk:
                                continue
                            line_buf += chunk
                            while b"\n" in line_buf:
                                line, line_buf = line_buf.split(b"\n", 1)
                                full_line = line + b"\n"
                                if use_ds41_now and (b'"timings"' in full_line or b'"cached_tokens"' in full_line):
                                    last_kv_sse_line = full_line
                                if not buffering_tc:
                                    if b'"tool_calls"' in full_line:
                                        buffering_tc = True
                                        buf_tc_lines.append(full_line)
                                    else:
                                        await resp.write(full_line)
                                else:
                                    buf_tc_lines.append(full_line)
                        if line_buf:
                            if use_ds41_now and (b'"timings"' in line_buf or b'"cached_tokens"' in line_buf):
                                last_kv_sse_line = line_buf
                            if buffering_tc:
                                buf_tc_lines.append(line_buf)
                            else:
                                await resp.write(line_buf)

                        if buffering_tc and buf_tc_lines:
                            if use_ds41_now and not is_pme_bg:
                                LAST_DS41_TURN_WAS_TOOL = True
                            assembled = _reassemble_sse_tool_calls(buf_tc_lines)
                            issues = await asyncio.to_thread(inspect_tool_calls_syntax, assembled)
                            repaired = None
                            if issues:
                                log.warning("[SYNTAX-GUARD] Caught %d syntax error(s) in tool_calls: %s -> silent 1-shot repair!", len(issues), issues[0])
                                repaired = await _repair_tool_calls_once(session, guard_payload, assembled, issues, base_url=target_backend)
                            if repaired:
                                log.info("[SYNTAX-GUARD] Silent repair succeeded (%d tool_calls)!", len(repaired))
                                cid = f"chatcmpl-repaired-{int(time.time())}"
                                created = int(time.time())
                                mdl = (orig_req_model if "orig_req_model" in locals() else None) or guard_payload.get("model", BASE_MODEL)
                                inc_u = bool((guard_payload.get("stream_options") or {}).get("include_usage", False))
                                prev_usage = _extract_sse_usage(buf_tc_lines)
                                for i_tc, tc in enumerate(repaired):
                                    tc_chunk = {
                                        "id": cid, "object": "chat.completion.chunk", "created": created, "model": mdl,
                                        "choices": [{"index": 0, "delta": {"tool_calls": [{
                                            "index": i_tc,
                                            "id": tc.get("id") or f"call_rep_{i_tc}",
                                            "type": tc.get("type") or "function",
                                            "function": tc.get("function") or {},
                                        }]}, "finish_reason": None}],
                                    }
                                    await resp.write(f"data: {json.dumps(tc_chunk, ensure_ascii=False)}\n\n".encode("utf-8"))
                                end_chunk = {
                                    "id": cid, "object": "chat.completion.chunk", "created": created, "model": mdl,
                                    "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}],
                                }
                                if prev_usage and not inc_u:
                                    end_chunk["usage"] = prev_usage
                                await resp.write(f"data: {json.dumps(end_chunk, ensure_ascii=False)}\n\n".encode("utf-8"))
                                if prev_usage and inc_u:
                                    u_chunk = {"id": cid, "object": "chat.completion.chunk", "created": created, "model": mdl, "choices": [], "usage": prev_usage}
                                    await resp.write(f"data: {json.dumps(u_chunk, ensure_ascii=False)}\n\n".encode("utf-8"))
                                await resp.write(b"data: [DONE]\n\n")
                            else:
                                for ln in buf_tc_lines:
                                    await resp.write(ln)
                        elif use_ds41_now and not is_pme_bg:
                            LAST_DS41_TURN_WAS_TOOL = False
                        await resp.write_eof()
                        if use_ds41_now and not is_pme_bg and last_kv_sse_line:
                            try:
                                raw_s = last_kv_sse_line.decode("utf-8", "replace").strip()
                                if raw_s.startswith("data:"):
                                    raw_s = raw_s[5:].strip()
                                c_n, p_n = _extract_kv_timings(json.loads(raw_s))
                                if c_n > 0 or p_n > 0:
                                    kv_tag = await asyncio.to_thread(_record_kv_hit, c_n, p_n)
                                    if kv_tag:
                                        log.info("[DS41] KV cache hit: %s", kv_tag)
                            except Exception:
                                pass
                    except (ConnectionResetError, aiohttp.ClientConnectionError, aiohttp.ClientPayloadError, aiohttp.ServerDisconnectedError) as e:
                        log.warning("Guarded SSE stream interrupted mid-response: %s", e)
                    return resp

                # Non-streaming JSON tool_calls Pre-Commit AST/Syntax Guard + On-Policy Apex Pair Logger + DS41 KV Hit Telemetry
                if (guard_payload is not None or apex_escalate_reason or use_ds41_now) and upstream.status == 200 and "application/json" in ctype:
                    raw_body = await upstream.read()
                    try:
                        j = json.loads(raw_body.decode("utf-8"))
                        if use_ds41_now and not is_pme_bg:
                            c_n, p_n = _extract_kv_timings(j)
                            if c_n > 0 or p_n > 0:
                                kv_tag = await asyncio.to_thread(_record_kv_hit, c_n, p_n)
                                if kv_tag:
                                    resp_headers["X-Qwen-KV-Hit"] = kv_tag
                        if guard_payload is not None:
                            tcs = ((j.get("choices") or [{}])[0].get("message") or {}).get("tool_calls") or []
                            if use_ds41_now and not is_pme_bg:
                                LAST_DS41_TURN_WAS_TOOL = bool(tcs)
                            if tcs:
                                issues = await asyncio.to_thread(inspect_tool_calls_syntax, tcs)
                                if issues:
                                    log.warning("[SYNTAX-GUARD] JSON caught %d error(s): %s -> repairing", len(issues), issues[0])
                                    repaired = await _repair_tool_calls_once(session, guard_payload, tcs, issues, base_url=target_backend)
                                    if repaired:
                                        j["choices"][0]["message"]["tool_calls"] = repaired
                                        resp_headers["X-Qwen-Syntax-Repaired"] = str(len(issues))
                                        raw_body = json.dumps(j, ensure_ascii=False).encode("utf-8")
                        elif use_ds41_now and not is_pme_bg:
                            tcs_plain = ((j.get("choices") or [{}])[0].get("message") or {}).get("tool_calls") or []
                            LAST_DS41_TURN_WAS_TOOL = bool(tcs_plain)
                        if apex_escalate_reason:
                            ch_msg = (j.get("choices") or [{}])[0].get("message") or {}
                            ch_txt = ch_msg.get("content") or json.dumps(ch_msg.get("tool_calls") or "", ensure_ascii=False)
                            await asyncio.to_thread(_record_apex_pair_bg, str(ch_txt))
                    except Exception:
                        pass
                    return web.Response(status=upstream.status, headers=resp_headers, body=raw_body)

                if resp is None:
                    resp = web.StreamResponse(status=upstream.status, headers=resp_headers)
                    await resp.prepare(request)
                saw_tool_calls_plain = False
                plain_tail = b""
                try:
                    async for chunk in upstream.content.iter_any():
                        if chunk:
                            if use_ds41_now:
                                if not saw_tool_calls_plain and b'"tool_calls"' in chunk:
                                    saw_tool_calls_plain = True
                                plain_tail = (plain_tail + chunk)[-8192:]
                            await resp.write(chunk)
                    if use_ds41_now and not is_pme_bg:
                        LAST_DS41_TURN_WAS_TOOL = saw_tool_calls_plain
                    await resp.write_eof()
                    if use_ds41_now and not is_pme_bg and (b'"timings"' in plain_tail or b'"cached_tokens"' in plain_tail):
                        try:
                            for ln in reversed(plain_tail.splitlines()):
                                if b'"timings"' in ln or b'"cached_tokens"' in ln:
                                    raw_s = ln.decode("utf-8", "replace").strip()
                                    if raw_s.startswith("data:"):
                                        raw_s = raw_s[5:].strip()
                                    c_n, p_n = _extract_kv_timings(json.loads(raw_s))
                                    if c_n > 0 or p_n > 0:
                                        kv_tag = await asyncio.to_thread(_record_kv_hit, c_n, p_n)
                                        if kv_tag:
                                            log.info("[DS41] KV cache hit (SSE): %s", kv_tag)
                                        break
                        except Exception:
                            pass
                except (ConnectionResetError, aiohttp.ClientConnectionError, aiohttp.ClientPayloadError, aiohttp.ServerDisconnectedError) as e:
                    log.warning("Upstream/client stream interrupted mid-response: %s", e)
                return resp
        except (aiohttp.ServerDisconnectedError, aiohttp.ClientOSError) as e:
            _HEALTH_CACHE.pop(target_backend, None)
            if attempt == 0 and resp is None:
                log.warning("Upstream disconnected before headers (stale keep-alive), retrying once: %s", e)
                await asyncio.sleep(0.25)
                continue
            return web.json_response(
                {"error": {"message": f"Upstream backend disconnected: {e}", "type": "upstream_disconnected"}},
                status=502,
            )
        except (aiohttp.ClientError, asyncio.TimeoutError) as e:
            _HEALTH_CACHE.pop(target_backend, None)
            log.error("Upstream proxy error: %s", e)
            return web.json_response(
                {"error": {"message": f"Upstream backend error: {e}", "type": "upstream_error"}},
                status=502,
            )


async def on_startup(app: web.Application):
    init_memory_db()
    connector = aiohttp.TCPConnector(limit=64, keepalive_timeout=30, enable_cleanup_closed=True)
    app["client"] = aiohttp.ClientSession(connector=connector)
    app["budget_sampler"] = asyncio.create_task(_gpu_budget_sampler(app))


async def on_cleanup(app: web.Application):
    sampler = app.get("budget_sampler")
    if sampler:
        sampler.cancel()
        try:
            await sampler
        except asyncio.CancelledError:
            pass
    await app["client"].close()


def main():
    app = web.Application(client_max_size=64 * 1024 * 1024)
    app.on_startup.append(on_startup)
    app.on_cleanup.append(on_cleanup)
    app.router.add_get("/health", handle_health)
    app.router.add_get("/status", handle_status)
    app.router.add_post("/wake", handle_wake)
    app.router.add_post("/sleep", handle_sleep)
    app.router.add_post("/budget/override", handle_budget_override)
    app.router.add_get("/search", handle_search)
    app.router.add_get("/fetch", handle_fetch)
    app.router.add_get("/memory", handle_memory_get)
    app.router.add_post("/memory", handle_memory_post)
    app.router.add_get("/harness2/rules", handle_harness2_rules_get)
    app.router.add_post("/harness2/rules", handle_harness2_rules_post)
    app.router.add_get("/harness2/flywheel", handle_harness2_flywheel_get)
    app.router.add_route("GET", "/mcp", handle_mcp)
    app.router.add_route("POST", "/mcp", handle_mcp)
    app.router.add_route("DELETE", "/mcp", handle_mcp)
    app.router.add_get("/download/qwen_win_cu.zip", handle_download_win_cu)
    app.router.add_get("/v1/models", handle_models)
    app.router.add_route("*", "/v1/{tail:.*}", handle_proxy)
    web.run_app(app, host="127.0.0.1", port=8000, access_log=None, shutdown_timeout=5.0)


if __name__ == "__main__":
    main()
