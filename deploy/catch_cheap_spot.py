#!/usr/bin/env python3
"""
24/7 Autonomous $1.1648/hr Spot GPU Catcher + Zero-Ingress HF Seeder for qwen-gateway.

Runs on qwen-gateway via systemd timer (ds41-cheap-catcher.timer, every 5 min, $0/mo):
  1. Only probes while fallback GPU (ds41-usc1-b) is TERMINATED (respects GPUS_ALL_REGIONS=1).
  2. Tries all 5 $1.1648/hr zones (us-west1-{a,b,c}, us-east1-{b,d}).
  3. On first win: stops GPU VM immediately ($0/hr), launches n2-standard-8 Spot seeder
     in that region to pull 241.55 GiB directly from HuggingFace ($0 ingress!) into the
     pre-created regional bucket (gs://my-llm-models-{usw1|use1}).
  4. Once seeder prints SEED_ALL_8_FILES_VERIFIED_OK and powers off: deletes seeder,
     prepends the $1.1648/hr node BEFORE ds41-usc1-b in zz-ds41.conf, restarts gateway
     (when idle), and permanently disables ds41-cheap-catcher.timer!
"""
import fcntl
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections import OrderedDict

PROJECT = "my-gcp-project"
COMPUTE_SA = "491058652645-compute@developer.gserviceaccount.com"
ACCEL_IMAGE = "projects/ubuntu-os-accelerator-images/global/images/ubuntu-accelerator-2404-amd64-with-nvidia-595-v20261205"
UBUNTU_IMAGE = "projects/ubuntu-os-cloud/global/images/family/ubuntu-2404-lts-amd64"
META_TOKEN_URL = "http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token"
STATE_PATH = "/var/lib/qwen-gateway/cheap_catcher_state.json"
STOCKOUT_MARKER_PATH = "/var/lib/qwen-gateway/cheap_stockout.json"
LOCK_PATH = "/run/ds41-cheap-catcher.lock"
DROPIN_PATH = "/etc/systemd/system/qwen-wake-proxy.service.d/zz-ds41.conf"
FALLBACK_NODE = ("ds41-usc1-b", "us-central1-b", "10.0.2.20", "1.7846")
SRC_BIN_BUCKET = "gs://my-llm-models-usc1/bin"

# Priority order: us-west1 first (3 zones, 22:00-07:00 PST = Moscow workday!), then us-east1 (2 zones)
TARGET_ZONES = [
    ("us-west1-a", "us-west1", "usw1"),
    ("us-west1-b", "us-west1", "usw1"),
    ("us-west1-c", "us-west1", "usw1"),
    ("us-east1-b", "us-east1", "use1"),
    ("us-east1-d", "us-east1", "use1"),
]


def log(msg: str) -> None:
    print(f"[cheap-catcher] {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {msg}", flush=True)


def get_token() -> str:
    req = urllib.request.Request(META_TOKEN_URL, headers={"Metadata-Flavor": "Google"})
    with urllib.request.urlopen(req, timeout=5) as r:
        return json.loads(r.read().decode())["access_token"]


def gce_req(token: str, method: str, path: str, body: dict | None = None, timeout: int = 30) -> tuple[int, dict]:
    url = f"https://compute.googleapis.com/compute/v1/projects/{PROJECT}/{path.lstrip('/')}"
    data = json.dumps(body).encode("utf-8") if body is not None else None
    hdrs = {"Authorization": f"Bearer {token}"}
    if data is not None:
        hdrs["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read().decode("utf-8", "replace")
            return r.status, (json.loads(raw) if raw.strip() else {})
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", "replace")
        try:
            obj = json.loads(raw)
        except Exception:
            obj = {"raw": raw[:400]}
        return e.code, obj


def wait_zone_op(token: str, zone: str, op_name: str, max_s: int = 90) -> dict:
    t0 = time.monotonic()
    while time.monotonic() - t0 < max_s:
        code, op = gce_req(token, "GET", f"zones/{zone}/operations/{op_name}")
        if code == 200 and op.get("status") == "DONE":
            return op
        time.sleep(2.0)
    return {"status": "TIMEOUT"}


def load_state() -> dict:
    if os.path.exists(STATE_PATH):
        try:
            with open(STATE_PATH, "r", encoding="utf-8") as _sf:
                return json.load(_sf)
        except Exception:
            pass
    return {"phase": "hunting", "attempts": 0, "last_probe_utc": None}


def save_state(st: dict) -> None:
    os.makedirs(os.path.dirname(STATE_PATH), exist_ok=True)
    tmp = STATE_PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(st, f, ensure_ascii=False, indent=2)
    os.replace(tmp, STATE_PATH)


def build_gpu_bootstrap_script(bucket: str) -> str:
    return f"""#!/usr/bin/env bash
set -euo pipefail
BUCKET="{bucket}"
if [ ! -f /var/lib/ds41-bootstrap.done ]; then
  exec > >(tee -a /var/log/ds41-bootstrap.log) 2>&1
  echo "[ds41-bootstrap] $(date -u +%H:%M:%SZ) First boot setup from ${{BUCKET}}..."
  if ! gcloud storage ls "${{BUCKET}}/bin/ds41_boot_start.sh" >/dev/null 2>&1; then
    echo "[ds41-bootstrap] Bucket ${{BUCKET}}/bin not seeded yet; deferring setup to next boot."
    exit 0
  fi
  mkdir -p /usr/local/bin /var/cache/ds41-slots /mnt/nvme /var/lib
  gcloud storage cp "${{BUCKET}}/bin/ds41_boot_start.sh" /usr/local/bin/ds41_boot_start.sh
  gcloud storage cp "${{BUCKET}}/bin/ds41_watchdog.sh" /usr/local/bin/ds41_watchdog.sh
  gcloud storage cp "${{BUCKET}}/bin/llama-server" /usr/local/bin/llama-server
  gcloud storage cp "${{BUCKET}}/bin/llama-cli" /usr/local/bin/llama-cli
  gcloud storage cp "${{BUCKET}}/bin/gcs-fast-pull" /usr/local/bin/gcs-fast-pull 2>/dev/null || true
  chmod 0755 /usr/local/bin/ds41_boot_start.sh /usr/local/bin/ds41_watchdog.sh /usr/local/bin/llama-server /usr/local/bin/llama-cli
  [ -f /usr/local/bin/gcs-fast-pull ] && chmod 0755 /usr/local/bin/gcs-fast-pull

  cat >/etc/systemd/system/ds41-server.service <<EOF
[Unit]
Description=DeepSeek-V4.1-Flash-1214 Abliterated llama-server (Blackwell 96GB)
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
Environment=DS41_BUCKET=${{BUCKET}}
Environment=DS41_FIT_TARGET=3072
Environment=DS41_SLOT_DIR=/var/cache/ds41-slots
ExecStart=/usr/local/bin/ds41_boot_start.sh
Restart=on-failure
RestartSec=5
LimitNOFILE=65535
OOMScoreAdjust=-500

[Install]
WantedBy=multi-user.target
EOF

  cat >/etc/systemd/system/ds41-watchdog.service <<EOF
[Unit]
Description=DS41 10-min safety-net idle poweroff watchdog

[Service]
Type=oneshot
Environment=DS41_IDLE_SEC=600
ExecStart=/usr/local/bin/ds41_watchdog.sh
EOF

  cat >/etc/systemd/system/ds41-watchdog.timer <<EOF
[Unit]
Description=Run DS41 safety-net watchdog every 60s

[Timer]
OnBootSec=180
OnUnitActiveSec=60
Unit=ds41-watchdog.service

[Install]
WantedBy=timers.target
EOF

  systemctl daemon-reload
  systemctl enable ds41-server.service ds41-watchdog.timer
  date -u +%Y-%m-%dT%H:%M:%SZ >/var/lib/ds41-bootstrap.done
  systemctl start ds41-server.service ds41-watchdog.timer
  echo "[ds41-bootstrap] $(date -u +%H:%M:%SZ) DONE & STARTED!"
fi
"""


def build_seeder_script(bucket: str) -> str:
    return f"""#!/usr/bin/env bash
set -euo pipefail
trap 'rc=$?; echo "[seeder] EXIT rc=${{rc}} -> powering off temporary seeder VM to protect budget"; sync; sleep 2; /sbin/poweroff -f || /sbin/poweroff || true' EXIT
exec > >(tee -a /var/log/ds41-seeder.log /dev/console) 2>&1

BUCKET="{bucket}"
SRC_BIN="{SRC_BIN_BUCKET}"
MNT="/mnt/seed"

echo "[seeder] $(date -u +%H:%M:%SZ) Mounting local NVMe SSD..."
NV_DEV=$(ls -1 /dev/disk/by-id/google-local-nvme-ssd-* 2>/dev/null | head -n1 | xargs -r readlink -f || true)
if [ -z "$NV_DEV" ]; then
  NV_DEV=$(lsblk -dn -o NAME,TYPE,SIZE | awk '$2=="disk" && $1 ~ /^nvme/ && $3 ~ /^(37[0-9]|38[0-9])G/ {{print "/dev/"$1}}' | head -n1)
fi
mkdir -p "$MNT"
if ! mountpoint -q "$MNT"; then
  mkfs.ext4 -F -m 0 -T largefile4 "$NV_DEV" >/dev/null
  mount -o discard,defaults,noatime "$NV_DEV" "$MNT"
fi

echo "[seeder] $(date -u +%H:%M:%SZ) Syncing tiny bin/ from ${{SRC_BIN}} -> ${{BUCKET}}/bin/..."
gcloud storage cp -n \\
  "${{SRC_BIN}}/llama-server" \\
  "${{SRC_BIN}}/llama-cli" \\
  "${{SRC_BIN}}/gcs-fast-pull" \\
  "${{SRC_BIN}}/ds41_runtime_libs.tar.gz" \\
  "${{SRC_BIN}}/ds41_boot_start.sh" \\
  "${{SRC_BIN}}/ds41_watchdog.sh" \\
  "${{SRC_BIN}}/ds41_args.env" \\
  "${{BUCKET}}/bin/"
gcloud storage cp -n \\
  "${{SRC_BIN}}/llama-server-v660" \\
  "${{SRC_BIN}}/llama-cli-v660" \\
  "${{SRC_BIN}}/gcs-fast-pull-v3" \\
  "${{SRC_BIN}}/gcs-lazy-engram" \\
  "${{SRC_BIN}}/ds41_runtime_libs_v660.tar.gz" \\
  "${{BUCKET}}/bin/" 2>/dev/null || true

export DEBIAN_FRONTEND=noninteractive
apt-get update -qq && apt-get install -y -qq aria2 >/dev/null

seed_one() {{
  local url="$1"
  local fname="$2"
  local expected_bytes="$3"
  if gcloud storage ls -l "${{BUCKET}}/${{fname}}" 2>/dev/null | grep -q "${{expected_bytes}}"; then
    echo "[seeder] SKIP (already verified ${{expected_bytes}}B): ${{fname}}"
    return 0
  fi
  echo "[seeder] $(date -u +%H:%M:%SZ) Downloading ${{fname}} (${{expected_bytes}}B) from HF ($0 ingress)..."
  rm -f "${{MNT}}/${{fname}}" "${{MNT}}/${{fname}}.aria2"
  aria2c -x 16 -s 16 -k 16M --file-allocation=none --max-tries=5 --retry-wait=5 \\
    --console-log-level=warn --summary-interval=60 \\
    -d "$MNT" -o "$fname" "$url"
  local actual
  actual=$(stat -c%s "${{MNT}}/${{fname}}")
  if [ "$actual" != "$expected_bytes" ]; then
    echo "[seeder] ERROR: size mismatch ${{fname}}: got ${{actual}} expected ${{expected_bytes}}"
    exit 1
  fi
  echo "[seeder] $(date -u +%H:%M:%SZ) Uploading ${{fname}} -> ${{BUCKET}}/${{fname}}..."
  CLOUDSDK_STORAGE_PARALLEL_COMPOSITE_UPLOAD_ENABLED=True \\
  CLOUDSDK_STORAGE_PARALLEL_COMPOSITE_UPLOAD_THRESHOLD=150M \\
  CLOUDSDK_STORAGE_PROCESS_COUNT=16 \\
  CLOUDSDK_STORAGE_THREAD_COUNT=8 \\
    gcloud storage cp "${{MNT}}/${{fname}}" "${{BUCKET}}/${{fname}}"
  rm -f "${{MNT}}/${{fname}}"
  echo "[seeder] $(date -u +%H:%M:%SZ) DONE ${{fname}}"
}}

seed_one "https://huggingface.co/mrfakename/DeepSeek-V4.1-Flash-1214-abliterated-GGUF/resolve/main/abliteration-lora.gguf" "abliteration-lora.gguf" "6647584"
seed_one "https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF/resolve/main/UD-IQ1_M/DeepSeek-V4.1-Flash-1214-UD-IQ1_M-00001-of-00005.gguf" "DeepSeek-V4.1-Flash-1214-UD-IQ1_M-00001-of-00005.gguf" "5782365"
seed_one "https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF/resolve/main/mmproj-BF16.gguf" "mmproj-BF16.gguf" "972208288"
seed_one "https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF/resolve/main/dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf" "dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf" "7976914912"

(
  seed_one "https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF/resolve/main/UD-IQ1_M/DeepSeek-V4.1-Flash-1214-UD-IQ1_M-00002-of-00005.gguf" "DeepSeek-V4.1-Flash-1214-UD-IQ1_M-00002-of-00005.gguf" "49707334240"
  seed_one "https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF/resolve/main/UD-IQ1_M/DeepSeek-V4.1-Flash-1214-UD-IQ1_M-00004-of-00005.gguf" "DeepSeek-V4.1-Flash-1214-UD-IQ1_M-00004-of-00005.gguf" "40803169120"
) &
PID1=$!
(
  seed_one "https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF/resolve/main/UD-IQ1_M/DeepSeek-V4.1-Flash-1214-UD-IQ1_M-00003-of-00005.gguf" "DeepSeek-V4.1-Flash-1214-UD-IQ1_M-00003-of-00005.gguf" "49292779104"
  seed_one "https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF/resolve/main/UD-IQ1_M/DeepSeek-V4.1-Flash-1214-UD-IQ1_M-00005-of-00005.gguf" "DeepSeek-V4.1-Flash-1214-UD-IQ1_M-00005-of-00005.gguf" "110595290592"
) &
PID2=$!
wait "$PID1"
wait "$PID2"

echo "SEED_OK $(date -u +%Y-%m-%dT%H:%M:%SZ)" | gcloud storage cp - "${{BUCKET}}/bin/SEED_OK.txt"
# Stamp GCE instance metadata so compute-only-scope gateway can verify SEED_OK even after poweroff
ZONE_SELF=$(curl -sf -H "Metadata-Flavor: Google" http://metadata.google.internal/computeMetadata/v1/instance/zone | awk -F/ '{{print $NF}}' || true)
NAME_SELF=$(curl -sf -H "Metadata-Flavor: Google" http://metadata.google.internal/computeMetadata/v1/instance/name || true)
if [ -n "$ZONE_SELF" ] && [ -n "$NAME_SELF" ]; then
  gcloud compute instances add-metadata "$NAME_SELF" --zone="$ZONE_SELF" --metadata="seed-status=SEED_OK" --quiet || true
fi
echo "SEED_ALL_8_FILES_VERIFIED_OK"
sync
sleep 3
/sbin/poweroff
"""


def launch_seeder(token: str, zone: str, short: str, bucket: str) -> str | None:
    seeder_name = f"{short}-gcs-seeder"
    # Delete stale stopped seeder if present
    c_chk, info = gce_req(token, "GET", f"zones/{zone}/instances/{seeder_name}")
    if c_chk == 200:
        if info.get("status") in ("RUNNING", "STAGING", "PROVISIONING"):
            return seeder_name
        _, del_op = gce_req(token, "DELETE", f"zones/{zone}/instances/{seeder_name}")
        if del_op.get("name"):
            wait_zone_op(token, zone, del_op["name"], max_s=60)

    body = {
        "name": seeder_name,
        "machineType": f"zones/{zone}/machineTypes/n2-standard-8",
        "scheduling": {
            "provisioningModel": "SPOT",
            "instanceTerminationAction": "STOP",
            "onHostMaintenance": "TERMINATE",
        },
        "disks": [
            {
                "boot": True,
                "autoDelete": True,
                "initializeParams": {
                    "sourceImage": UBUNTU_IMAGE,
                    "diskSizeGb": "15",
                    "diskType": f"zones/{zone}/diskTypes/pd-standard",
                },
            },
            {
                "type": "SCRATCH",
                "interface": "NVME",
                "autoDelete": True,
                "initializeParams": {"diskType": f"zones/{zone}/diskTypes/local-ssd"},
            },
        ],
        "networkInterfaces": [
            {
                "network": f"projects/{PROJECT}/global/networks/default",
                "subnetwork": f"projects/{PROJECT}/regions/{zone.rsplit('-', 1)[0]}/subnetworks/default",
                "accessConfigs": [{"type": "ONE_TO_ONE_NAT", "name": "External NAT"}],
            }
        ],
        "serviceAccounts": [
            {
                "email": COMPUTE_SA,
                "scopes": [
                    "https://www.googleapis.com/auth/devstorage.read_write",
                    "https://www.googleapis.com/auth/compute",
                ],
            }
        ],
        "metadata": {"items": [{"key": "startup-script", "value": build_seeder_script(bucket)}]},
    }
    code, resp = gce_req(token, "POST", f"zones/{zone}/instances", body=body)
    if code >= 400:
        log(f"Seeder create failed in {zone} ({code}): {str(resp)[:260]}")
        return None
    op = wait_zone_op(token, zone, resp.get("name", ""), max_s=90)
    if op.get("error"):
        log(f"Seeder op error in {zone}: {op['error']}")
        return None
    log(f"Launched temporary seeder {seeder_name} in {zone} -> {bucket}")
    return seeder_name


def gateway_is_idle() -> bool:
    try:
        with open("/etc/qwen-gateway/api_key", "r", encoding="utf-8") as _kf:
            key = _kf.read().strip()
        req = urllib.request.Request("http://127.0.0.1:8000/status", headers={"Authorization": f"Bearer {key}"})
        with urllib.request.urlopen(req, timeout=5) as r:
            st = json.loads(r.read().decode())
            return int(st.get("active_ds41_reqs") or 0) == 0
    except Exception:
        return True


def _merge_dropin_env(path: str, updates: dict[str, str]) -> str:
    env_map: OrderedDict[str, str] = OrderedDict()
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as _fh:
                for raw in _fh:
                    s = raw.strip()
                    if s.startswith("Environment=") and "=" in s[12:]:
                        k, v = s[12:].split("=", 1)
                        env_map[k.strip()] = v.strip()
        except Exception:
            pass
    for k, v in updates.items():
        env_map[k] = v
    lines = ["[Service]"] + [f"Environment={k}={v}" for k, v in env_map.items()]
    return "\n".join(lines) + "\n"


def _build_gpu_instance_body(gpu_name: str, zone: str, region: str, bucket: str) -> dict:
    return {
        "name": gpu_name,
        "machineType": f"zones/{zone}/machineTypes/g4-standard-48",
        "scheduling": {
            "provisioningModel": "SPOT",
            "instanceTerminationAction": "STOP",
            "onHostMaintenance": "TERMINATE",
        },
        "disks": [
            {
                "boot": True,
                "autoDelete": True,
                "initializeParams": {
                    "sourceImage": ACCEL_IMAGE,
                    "diskSizeGb": "20",
                    "diskType": f"zones/{zone}/diskTypes/hyperdisk-balanced",
                    "provisionedIops": "3000",
                    "provisionedThroughput": "140",
                },
            },
        ] + [
            {
                "type": "SCRATCH",
                "interface": "NVME",
                "autoDelete": True,
                "initializeParams": {"diskType": f"zones/{zone}/diskTypes/local-ssd"},
            }
            for _ in range(4)
        ],
        "networkInterfaces": [{
            "network": f"projects/{PROJECT}/global/networks/default",
            "subnetwork": f"projects/{PROJECT}/regions/{region}/subnetworks/default",
        }],
        "tags": {"items": ["qwen-backend"]},
        "serviceAccounts": [
            {"email": COMPUTE_SA, "scopes": ["https://www.googleapis.com/auth/devstorage.read_only"]}
        ],
        "metadata": {"items": [{"key": "startup-script", "value": build_gpu_bootstrap_script(bucket)}]},
    }


def _bucket_has_seed_ok(token: str, bucket: str) -> bool:
    bkt_name = str(bucket or "").replace("gs://", "").strip("/")
    if not bkt_name:
        return False
    try:
        greq = urllib.request.Request(
            f"https://storage.googleapis.com/storage/v1/b/{bkt_name}/o/bin%2FSEED_OK.txt?alt=media",
            headers={"Authorization": f"Bearer {token}"},
        )
        with urllib.request.urlopen(greq, timeout=10) as gr:
            return gr.status == 200 and "SEED_OK" in gr.read().decode("utf-8", "replace")
    except Exception:
        return False


def _instance_has_seed_ok_meta(inst_info: dict | None) -> bool:
    """Check GCE instance metadata seed-status=SEED_OK (readable via compute-only scope even on TERMINATED VMs)."""
    if not isinstance(inst_info, dict):
        return False
    items = (inst_info.get("metadata") or {}).get("items") or []
    for item in items:
        if isinstance(item, dict) and item.get("key") == "seed-status" and "SEED_OK" in str(item.get("value") or ""):
            return True
    return False


def activate_cheap_node(st: dict) -> bool:
    if not gateway_is_idle():
        log("Gateway has active DS41 request -> postponing activation restart to next tick")
        return False
    gpu_name = st["gpu_name"]
    gpu_zone = st["gpu_zone"]
    gpu_ip = st["gpu_ip"]
    fb_name, fb_zone, fb_ip, fb_rate = FALLBACK_NODE
    updates = OrderedDict([
        ("DS41_PRIMARY", "1"),
        ("DS41_NODES", f"{gpu_name}:{gpu_zone}:{gpu_ip}:1.1648,{fb_name}:{fb_zone}:{fb_ip}:{fb_rate}"),
        ("DS41_STRICT_JINJA", "0"),
        ("DS41_PORT", "8080"),
        ("FIXED_MONTHLY_USD", "12.68"),
        ("DS41_LOW_HOURLY_USD", "1.1648"),
        ("TITAN_HOURLY_USD", "1.7846"),
        ("DAILY_BUDGET_USD", "4.20"),
        ("DAILY_BUDGET_HARD_STOP", "1"),
        ("DS41_IDLE_SLEEP_SEC", "240"),
        ("DS41_IDLE_TEXT_SLEEP_SEC", "180"),
        ("DS41_SLOT_CACHE_ENABLED", "1"),
    ])
    conf = _merge_dropin_env(DROPIN_PATH, updates)
    with open(DROPIN_PATH, "w", encoding="utf-8") as f:
        f.write(conf)
    subprocess.run(["systemctl", "daemon-reload"], check=True)
    subprocess.run(["systemctl", "restart", "qwen-wake-proxy"], check=True)
    st["phase"] = "active"
    st["activated_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    save_state(st)
    log(f"ACTIVATED $1.1648/hr primary {gpu_name} ({gpu_zone}, {gpu_ip}) ahead of {fb_name} (timer kept active as stockout guardian).")
    return True


def rehome_stocked_out_cheap_node(token: str, st: dict, marker_path: str = STOCKOUT_MARKER_PATH) -> str:
    """
    Zero-extra-disk intra-region Spot zone hopping:
    When the active $1.1648/hr node hits STOCKOUT and all GPUs are idle/TERMINATED,
    probe sibling zones in the ALREADY-SEEDED region (e.g. us-west1-b/c), create+stop the new VM,
    delete the old stocked-out VM ($0 extra Hyperdisk!), and update zz-ds41.conf cleanly.
    """
    if not os.path.exists(marker_path):
        return "healthy_noop"
    if not gateway_is_idle():
        return "yielded_to_active_gateway"

    old_name = str(st.get("gpu_name") or "")
    old_zone = str(st.get("gpu_zone") or "")
    region = str(st.get("region") or "")
    short = str(st.get("short") or "")
    bucket = str(st.get("bucket") or "")
    if not (old_name and old_zone and region and short and bucket):
        return "invalid_state"

    fb_name, fb_zone, _, _ = FALLBACK_NODE
    for chk_name, chk_zone in ((old_name, old_zone), (fb_name, fb_zone)):
        c_v, vinfo = gce_req(token, "GET", f"zones/{chk_zone}/instances/{chk_name}")
        if c_v == 200 and vinfo.get("status") not in ("TERMINATED",):
            log(f"[rehome] GPU {chk_name} is {vinfo.get('status')} -> skipping rehome tick")
            return "skipped_gpu_busy"

    seed_verified = bool(st.get("seed_verified_utc")) or _bucket_has_seed_ok(token, bucket)
    if not seed_verified:
        log(f"[rehome] Bucket {bucket} missing SEED_OK (no seed_verified_utc and GCS check failed) -> skipping rehome")
        return "bucket_not_seeded"

    siblings = [z for z, reg, _ in TARGET_ZONES if reg == region and z != old_zone]
    for cand_zone in siblings:
        if not gateway_is_idle():
            return "yielded_to_active_gateway"
        new_name = f"ds41-{short}-{cand_zone.split('-')[-1]}"
        c_ex, ex_info = gce_req(token, "GET", f"zones/{cand_zone}/instances/{new_name}")
        if c_ex == 200:
            new_ip = (ex_info.get("networkInterfaces") or [{}])[0].get("networkIP", "")
            if ex_info.get("status") not in ("TERMINATED", "STOPPING"):
                _, sop = gce_req(token, "POST", f"zones/{cand_zone}/instances/{new_name}/stop?discardLocalSsd=true")
                if sop.get("name"):
                    wait_zone_op(token, cand_zone, sop["name"], max_s=90)
        else:
            code, resp = gce_req(token, "POST", f"zones/{cand_zone}/instances", body=_build_gpu_instance_body(new_name, cand_zone, region, bucket))
            if code >= 400:
                log(f"[rehome] [{cand_zone}] HTTP {code}: {str(resp)[:140]}")
                continue
            op = wait_zone_op(token, cand_zone, resp.get("name", ""), max_s=90)
            if op.get("error"):
                errs = op["error"].get("errors") or [{}]
                log(f"[rehome] [{cand_zone}] {errs[0].get('code', 'ERR')}")
                continue
            _, vminfo = gce_req(token, "GET", f"zones/{cand_zone}/instances/{new_name}")
            new_ip = (vminfo.get("networkInterfaces") or [{}])[0].get("networkIP", "")
            _, sop = gce_req(token, "POST", f"zones/{cand_zone}/instances/{new_name}/stop?discardLocalSsd=true")
            if sop.get("name"):
                wait_zone_op(token, cand_zone, sop["name"], max_s=90)

        # Delete old stocked-out VM so Hyperdisk count stays identical ($0.00/mo extra fixed cost!)
        c_del, del_op = gce_req(token, "DELETE", f"zones/{old_zone}/instances/{old_name}")
        if c_del < 400 and del_op.get("name"):
            wait_zone_op(token, old_zone, del_op["name"], max_s=60)

        st.update({
            "gpu_name": new_name,
            "gpu_zone": cand_zone,
            "gpu_ip": new_ip,
            "last_probe_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "last_result": f"rehomed_{old_zone}->{cand_zone}",
        })
        try:
            os.remove(marker_path)
        except OSError:
            pass
        activate_cheap_node(st)
        log(f"[rehome] SUCCESS: {old_name} ({old_zone}) -> {new_name} ({cand_zone}, {new_ip}) using existing {bucket}!")
        return st["last_result"]

    st["last_probe_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    st["last_result"] = "sibling_zones_also_stockout"
    save_state(st)
    return "sibling_zones_also_stockout"


def main() -> int:
    dry_run = "--dry-run" in sys.argv
    lock_fd = open(LOCK_PATH, "w")
    try:
        fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        log("Another catcher tick is already running; skipping.")
        return 0

    st = load_state()
    if st.get("phase") == "active":
        if dry_run:
            log(f"Dry-run check: active cheap node {st.get('gpu_name')} ({st.get('gpu_zone')}), stockout_marker={os.path.exists(STOCKOUT_MARKER_PATH)}.")
            return 0
        if not os.path.exists(STOCKOUT_MARKER_PATH):
            return 0
        token = get_token()
        res = rehome_stocked_out_cheap_node(token, st)
        log(f"Active stockout guardian result: {res}")
        return 0

    token = get_token()

    # Phase 2: Monitor running seeder until SEED_ALL_8_FILES_VERIFIED_OK (with 45m wall-clock cap + retry limit!)
    MAX_SEED_RETRIES = 4
    SEEDER_TIMEOUT_SEC = 2700
    if st.get("phase") == "seeding":
        szone = st["seeder_zone"]
        sname = st["seeder_name"]
        c_s, sinfo = gce_req(token, "GET", f"zones/{szone}/instances/{sname}")
        c_ser, ser = gce_req(token, "GET", f"zones/{szone}/instances/{sname}/serialPort?port=1") if c_s == 200 else (404, {})
        contents = ser.get("contents", "") if c_ser == 200 else ""
        # Terminated GCE VMs return HTTP 400 on serialPort -> check GCE metadata (compute scope) & GCS bin/SEED_OK.txt!
        meta_seed_ok = c_s == 200 and _instance_has_seed_ok_meta(sinfo)
        gcs_seed_ok = _bucket_has_seed_ok(token, str(st.get("bucket") or ""))
        started_ts = float(st.get("seeder_started_ts") or time.time())
        timed_out = (c_s == 200 and sinfo.get("status") == "RUNNING" and (time.time() - started_ts) > SEEDER_TIMEOUT_SEC)
        if meta_seed_ok or gcs_seed_ok or "SEED_ALL_8_FILES_VERIFIED_OK" in contents:
            log(f"Seeder {sname} confirmed SEED_OK (meta={meta_seed_ok}, gcs={gcs_seed_ok})! Deleting temporary seeder...")
            _, del_op = gce_req(token, "DELETE", f"zones/{szone}/instances/{sname}")
            if del_op.get("name"):
                wait_zone_op(token, szone, del_op["name"], max_s=60)
            st["seed_verified_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            st["phase"] = "ready_to_activate"
            save_state(st)
        elif timed_out or c_s == 404 or sinfo.get("status") == "TERMINATED":
            if timed_out:
                log(f"Seeder {sname} exceeded {SEEDER_TIMEOUT_SEC}s wall-clock cap -> force-deleting hung seeder VM!")
                _, del_op = gce_req(token, "DELETE", f"zones/{szone}/instances/{sname}")
                if del_op.get("name"):
                    wait_zone_op(token, szone, del_op["name"], max_s=60)
            retries = int(st.get("seed_retries") or 0) + 1
            st["seed_retries"] = retries
            st["last_probe_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            if retries > MAX_SEED_RETRIES:
                log(f"Seeder {sname} exceeded MAX_SEED_RETRIES={MAX_SEED_RETRIES} -> pausing catcher to protect GCP budget!")
                if c_s == 200:
                    gce_req(token, "DELETE", f"zones/{szone}/instances/{sname}")
                st["phase"] = "seed_failed_paused"
                st["last_result"] = f"seed_failed_after_{retries}_retries"
                save_state(st)
                subprocess.run(["systemctl", "disable", "--now", "ds41-cheap-catcher.timer"], check=False)
                return 1
            log(f"Seeder {sname} stopped/timed-out before SEED_ALL_8_FILES_VERIFIED_OK (retry {retries}/{MAX_SEED_RETRIES}) -> relaunching...")
            new_s = launch_seeder(token, szone, st["short"], st["bucket"])
            if new_s:
                st["seeder_name"] = new_s
                st["seeder_started_ts"] = int(time.time())
            save_state(st)
            return 0
        else:
            st["last_probe_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            save_state(st)
            log(f"Seeder {sname} still {sinfo.get('status')} (waiting for HF->GCS completion)...")
            return 0

    if st.get("phase") == "ready_to_activate":
        activate_cheap_node(st)
        return 0

    # Phase 1: Hunting — NEVER probe if gateway has active requests or fallback GPU is running (GPUS_ALL_REGIONS=1!)
    if not dry_run and not gateway_is_idle():
        log("Gateway has active DS41 request -> skipping hunt tick to preserve GPUS_ALL_REGIONS=1")
        st["last_probe_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        st["last_result"] = "yielded_to_active_gateway"
        save_state(st)
        return 0

    fb_name, fb_zone, _, _ = FALLBACK_NODE
    c_fb, fb_info = gce_req(token, "GET", f"zones/{fb_zone}/instances/{fb_name}")
    if c_fb == 200 and fb_info.get("status") not in ("TERMINATED",):
        log(f"Fallback GPU {fb_name} is {fb_info.get('status')} -> skipping hunt tick to preserve GPUS_ALL_REGIONS=1")
        st["last_probe_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        st["last_result"] = f"skipped_gpu_busy({fb_info.get('status')})"
        save_state(st)
        return 0

    st["attempts"] = int(st.get("attempts") or 0) + 1
    st["last_probe_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    if dry_run:
        log("Dry-run check: token OK, fallback VM status readable, Compute API authorized.")
        st["last_result"] = "dry_run_ok"
        save_state(st)
        return 0

    zone_results = {}
    for zone, region, short in TARGET_ZONES:
        if not gateway_is_idle():
            log(f"Gateway became active before {zone} -> yielding GPUS_ALL_REGIONS immediately")
            st["last_result"] = "yielded_to_active_gateway"
            save_state(st)
            return 0
        gpu_name = f"ds41-{short}-{zone.split('-')[-1]}"
        bucket = f"gs://my-llm-models-{short}"
        # Check if already created from an earlier interrupted run
        c_ex, ex_info = gce_req(token, "GET", f"zones/{zone}/instances/{gpu_name}")
        if c_ex == 200:
            gpu_ip = (ex_info.get("networkInterfaces") or [{}])[0].get("networkIP", "")
            log(f"Found existing {gpu_name} ({zone}, {gpu_ip}, {ex_info.get('status')}) -> ensuring stopped & launching seeder")
            if ex_info.get("status") not in ("TERMINATED", "STOPPING"):
                gce_req(token, "POST", f"zones/{zone}/instances/{gpu_name}/stop?discardLocalSsd=true")
            sname = launch_seeder(token, zone, short, bucket)
            if sname:
                st.update({
                    "phase": "seeding", "gpu_name": gpu_name, "gpu_zone": zone, "gpu_ip": gpu_ip,
                    "region": region, "short": short, "bucket": bucket,
                    "seeder_name": sname, "seeder_zone": zone,
                    "seeder_started_ts": int(time.time()), "seed_retries": 0,
                    "last_result": f"caught_{zone}",
                })
                save_state(st)
                return 0

        body = _build_gpu_instance_body(gpu_name, zone, region, bucket)
        code, resp = gce_req(token, "POST", f"zones/{zone}/instances", body=body)
        if code >= 400:
            err_msg = str((resp.get("error") or {}).get("message") or resp)[:140]
            zone_results[zone] = f"http_{code}:{err_msg}"
            log(f"  [{zone}] HTTP {code}: {err_msg}")
            continue
        op = wait_zone_op(token, zone, resp.get("name", ""), max_s=90)
        if op.get("error"):
            errs = op["error"].get("errors") or [{}]
            ecode = errs[0].get("code", "ERR")
            zone_results[zone] = ecode
            log(f"  [{zone}] {ecode}")
            continue

        # WON!! Immediately stop GPU VM so it costs $0/hr while bucket seeds!
        _, vminfo = gce_req(token, "GET", f"zones/{zone}/instances/{gpu_name}")
        gpu_ip = (vminfo.get("networkInterfaces") or [{}])[0].get("networkIP", "")
        log(f"WON $1.1648/hr Spot VM {gpu_name} in {zone} (IP={gpu_ip})!! Stopping immediately ($0/hr)...")
        _, stop_op = gce_req(token, "POST", f"zones/{zone}/instances/{gpu_name}/stop?discardLocalSsd=true")
        if stop_op.get("name"):
            wait_zone_op(token, zone, stop_op["name"], max_s=90)

        sname = launch_seeder(token, zone, short, bucket)
        st.update({
            "phase": "seeding" if sname else "hunting",
            "gpu_name": gpu_name,
            "gpu_zone": zone,
            "gpu_ip": gpu_ip,
            "region": region,
            "short": short,
            "bucket": bucket,
            "seeder_name": sname or "",
            "seeder_zone": zone,
            "seeder_started_ts": int(time.time()),
            "seed_retries": 0,
            "caught_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "last_result": f"caught_{zone}",
        })
        save_state(st)
        return 0

    st["last_result"] = "all_5_stockout"
    st["last_zone_results"] = zone_results
    save_state(st)
    log(f"Attempt #{st['attempts']}: all 5 $1.1648/hr zones currently stockout; will retry next tick.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
