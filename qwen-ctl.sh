#!/usr/bin/env bash
# 1-click CLI control for Qwen4-35B-A3B Abliterated on NVIDIA L4 Spot via Always-Free Gateway
set -euo pipefail

BASE="${QWEN_GATEWAY_URL:-https://your-gateway.example.com}"
SCRIPT_DIR="$(cd -- "$(dirname -- "$0")" && pwd)"
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$SCRIPT_DIR/windows_cu" python3 -c 'import sys; from gateway_http import gateway_base; gateway_base(sys.argv[1])' "$BASE"
# Ignore .curlrc: no implicit redirects or insecure TLS options.
gateway_curl() { command curl -q --proto '=https' --proto-redir '=https' --max-redirs 0 "$@"; }
KEY="${QWEN_API_KEY:-}"
if [ -z "$KEY" ] && [ -f "$HOME/.config/qwen4-gateway/api_key" ]; then
  KEY="$(tr -d '\r\n' < "$HOME/.config/qwen4-gateway/api_key")"
fi
if [ -z "$KEY" ]; then
  echo "ERROR: set QWEN_API_KEY or create ~/.config/qwen4-gateway/api_key (chmod 600)" >&2
  exit 1
fi
CMD="${1:-status}"

case "$CMD" in
  status)
    gateway_curl -sS -H "Authorization: Bearer $KEY" "$BASE/status" | python3 -m json.tool
    ;;
  wake)
    WAIT="${2:-0}"
    gateway_curl -sS -X POST -H "Authorization: Bearer $KEY" "$BASE/wake?wait=$WAIT" | python3 -m json.tool
    ;;
  sleep)
    gateway_curl -sS -X POST -H "Authorization: Bearer $KEY" "$BASE/sleep" | python3 -m json.tool
    ;;
  models)
    gateway_curl -sS -H "Authorization: Bearer $KEY" "$BASE/v1/models" | python3 -m json.tool
    ;;
  search)
    shift
    Q=$(python3 -c 'import urllib.parse, sys; print(urllib.parse.quote(" ".join(sys.argv[1:])))' "$@")
    gateway_curl -sS -H "Authorization: Bearer $KEY" "$BASE/search?q=$Q&n=6" | python3 -m json.tool
    ;;
  mem-save)
    TOPIC="${2:?Usage: $0 mem-save <topic> <fact>}"
    shift 2
    FACT="$*"
    PAYLOAD=$(python3 -c 'import json, sys; print(json.dumps({"topic": sys.argv[1], "fact": sys.argv[2]}))' "$TOPIC" "$FACT")
    gateway_curl -sS -X POST -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" -d "$PAYLOAD" "$BASE/memory" | python3 -m json.tool
    ;;
  mem-search)
    shift || true
    Q=$(python3 -c 'import urllib.parse, sys; print(urllib.parse.quote(" ".join(sys.argv[1:])))' "$@")
    gateway_curl -sS -H "Authorization: Bearer $KEY" "$BASE/memory?q=$Q&n=8" | python3 -m json.tool
    ;;
  diag)
    GCLOUD="${GCLOUD_BIN:-$HOME/.local/share/google-cloud-sdk/bin/gcloud}"
    echo "=== GATEWAY /status ==="
    STATUS_JSON=$(gateway_curl -sS -H "Authorization: Bearer $KEY" "$BASE/status")
    echo "$STATUS_JSON" | python3 -m json.tool
    echo "=== GATEWAY RECENT DIAGNOSTICS (DS41 / CLIENT_DIAG / COMPACTION / LOOP GUARD / SYNTAX-GUARD) ==="
    "$GCLOUD" compute ssh qwen-gateway --zone=us-central1-a --project=my-gcp-project --command='
      sudo journalctl -u qwen-wake-proxy -n 150 --no-pager | grep -E "\[DS41\]|CLIENT_DIAG|ZERO-AMNESIA|LOOP GUARD|SYNTAX-GUARD|PHOTON-L2|housekeeping|Backend wake|ERROR|WARNING" | tail -n 20 || true
      free -m
    ' 2>/dev/null
    echo "=== DS41 LIVE METRICS (VRAM / RAM / KV-HIT / DSPARK) ==="
    read -r ACTIVE_VM ACTIVE_ZONE < <(echo "$STATUS_JSON" | python3 -c '
import json, sys
d = json.load(sys.stdin)
vm = d.get("active_instance") or d.get("instance") or "ds41-usc1-b"
zn = d.get("active_zone") or d.get("zone") or "us-central1-b"
for nd in (d.get("ds41_nodes") or []):
    if nd.get("status") in ("RUNNING", "STAGING", "PROVISIONING"):
        vm = nd.get("instance") or vm
        zn = nd.get("zone") or zn
        break
print(vm, zn)
' 2>/dev/null || echo "ds41-usc1-b us-central1-b")
    echo "Active GPU VM: $ACTIVE_VM (zone: $ACTIVE_ZONE)"
    "$GCLOUD" compute ssh "$ACTIVE_VM" --zone="$ACTIVE_ZONE" --project=my-gcp-project --command='
      nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu --format=csv,noheader
      free -m
      PID=$(pgrep -x llama-server | head -n1 || true)
      [ -n "$PID" ] && ps -o pid,etime,rss,%mem,cmd -p "$PID" | head -n 2
      curl -sf --max-time 3 http://127.0.0.1:8080/metrics 2>/dev/null | python3 -c "
import sys
m = {}
for ln in sys.stdin:
    if ln.startswith(\"llamacpp:\"):
        k, v = ln.split()[:2]
        try: m[k] = float(v)
        except: pass
pt, pc = m.get(\"llamacpp:prompt_tokens_total\",0), m.get(\"llamacpp:prompt_tokens_cached_total\",0)
gt, gsec = m.get(\"llamacpp:tokens_predicted_total\",0), m.get(\"llamacpp:tokens_predicted_seconds_total\",0)
dn = m.get(\"llamacpp:draft_tokens_total\", m.get(\"llamacpp:n_tokens_drafted\", 0))
da = m.get(\"llamacpp:draft_tokens_accepted_total\", m.get(\"llamacpp:n_tokens_drafted_accepted\", 0))
print(f\"  decode_avg={gt/gsec if gsec else 0:.2f} tok/s ({int(gt)} tok) | KV_cache_ratio={100*pc/(pc+pt) if (pc+pt) else 0:.1f}% | DSpark_acc={100*da/dn if dn else 0:.1f}% ({int(da)}/{int(dn)})\")
" || true
    ' 2>/dev/null || echo "($ACTIVE_VM in $ACTIVE_ZONE is sleeping/offline)"
    ;;
  zones)
    GCLOUD="${GCLOUD_BIN:-$HOME/.local/share/google-cloud-sdk/bin/gcloud}"
    echo "=== RTX PRO 6000 (g4-standard-48) ZONES (us-central1 / us-west1 / us-east1) ==="
    "$GCLOUD" compute accelerator-types list --filter="name=nvidia-rtx-pro-6000" --project=my-gcp-project \
      --format="table(zone,name)" 2>/dev/null | grep -E "ZONE|us-central1|us-west1|us-east1" || true
    echo ""
    echo "Primary Spot node: ds41-usc1-b in us-central1-b (\$1.7846/hr, same region as qwen-gateway)."
    echo "Cheap Spot catcher (\$1.1648/hr): us-west1-{a,b,c} & us-east1-{b,d} (auto-managed by ds41-cheap-catcher.timer)."
    ;;
  quotas)
    bash "$(dirname "$0")/deploy/provision_titan.sh" --check --profile "${2:-4xl4-96gb}" || true
    ;;
  *)
    echo "Usage: $0 {status|wake [1]|sleep|models|search <query>|mem-save <topic> <fact>|mem-search [query]|diag|zones|quotas [4xl4-96gb|a100-80gb]}"
    exit 1
    ;;
esac
