#!/usr/bin/env bash
# Boot-time NVMe RAID0 formatter + vm.dirty_ratio=80 + 50-Gbps Go GCS DirectPath gRPC pull + Lazy Engram FUSE (Shard 5) + llama-server v661 launcher.
set -euo pipefail

DS41_BOOT_VER="663"
BUCKET="${DS41_BUCKET:-gs://my-llm-models-usc1}"
NVME_MNT="/mnt/nvme"
MODEL_DIR="${NVME_MNT}/models"
ENGRAM_FILE="DeepSeek-V4.1-Flash-1214-UD-IQ1_M-00005-of-00005.gguf"
ENGRAM_MNT="${NVME_MNT}/engram-mnt"
SLOT_CACHE_DIR="${DS41_SLOT_DIR:-/var/cache/ds41-slots}"
mkdir -p "$SLOT_CACHE_DIR"

# Sweep legacy unbounded ds41_slot_*.bin files and cap bounded ring files to DS41_SLOT_MAX_SESSIONS (<=5)
rm -f "${SLOT_CACHE_DIR}"/ds41_slot_*.bin 2>/dev/null || true
ls -1t "${SLOT_CACHE_DIR}"/ds41_ring_*.bin 2>/dev/null | tail -n +$(( ${DS41_SLOT_MAX_SESSIONS:-5} + 1 )) | xargs -r rm -f || true

# Start background NVMe flush immediately (5% = 8.8 GiB) while allowing 50% dirty burst so DirectPath peaks at 8 GiB/s AND llama-server loads cleanly in ~6s!
sysctl -w vm.dirty_ratio=50 vm.dirty_background_ratio=5 >/dev/null 2>&1 || true
ulimit -l unlimited 2>/dev/null || true

echo "[ds41-boot] v${DS41_BOOT_VER} | bucket=${BUCKET} | FUSE=$(ls -l /dev/fuse 2>&1 || echo none)"

echo "[ds41-boot] === 1. Formatting & mounting Local NVMe SSD(s) ==="
if ! mountpoint -q "$NVME_MNT"; then
  # Match ONLY GCP local NVMe scratch disks (NEVER touch Hyperdisk/PD boot disk nvme0n1!)
  NV_DEVS=$(ls -1 /dev/disk/by-id/google-local-nvme-ssd-* 2>/dev/null | xargs -n1 readlink -f | sort -u || true)
  if [ -z "$NV_DEVS" ]; then
    NV_DEVS=$(lsblk -dn -o NAME,TYPE,SIZE | awk '$2=="disk" && $1 ~ /^nvme/ && $3 ~ /^(37[0-9]|38[0-9])G/ {print "/dev/"$1}' | sort -u)
  fi
  if [ -z "$NV_DEVS" ]; then
    echo "[ds41-boot] ERROR: No Local NVMe SSD found!" >&2
    exit 1
  fi
  NV_CNT=$(echo "$NV_DEVS" | wc -w | tr -d ' ')
  mkdir -p "$NVME_MNT"
  if [ "$NV_CNT" -gt 1 ] && command -v mdadm >/dev/null 2>&1; then
    if [ ! -b /dev/md0 ]; then
      mdadm --create --verbose /dev/md0 --level=0 --raid-devices="$NV_CNT" --run $NV_DEVS
    fi
    mkfs.ext4 -F -m 0 -T largefile4 /dev/md0 >/dev/null
    mount -o discard,defaults,noatime /dev/md0 "$NVME_MNT"
  else
    FIRST_NV=$(echo "$NV_DEVS" | head -n1)
    mkfs.ext4 -F -m 0 -T largefile4 "$FIRST_NV" >/dev/null
    mount -o discard,defaults,noatime "$FIRST_NV" "$NVME_MNT"
  fi
fi
mkdir -p "$MODEL_DIR"
df -h "$NVME_MNT"

echo "[ds41-boot] === 2. Syncing args, llama-server v660, gcs-fast-pull v3, gcs-lazy-engram & runtime libs ==="
gcloud storage cp "${BUCKET}/bin/ds41_args.env" /run/ds41_args.env 2>/dev/null || true
[ -f /run/ds41_args.env ] && source /run/ds41_args.env

WANT_BIN_VER="${DS41_BIN_VER:-661}"
CUR_BIN_VER=$(cat /usr/local/bin/.ds41_bin_ver 2>/dev/null || echo "")
if [ ! -x /usr/local/bin/llama-server ] || [ ! -x /usr/local/bin/gcs-fast-pull ] || [ ! -x /usr/local/bin/gcs-lazy-engram ] || [ "$CUR_BIN_VER" != "$WANT_BIN_VER" ]; then
  echo "[ds41-boot] Upgrading binaries (${CUR_BIN_VER:-none} -> ${WANT_BIN_VER})..."
  if gcloud storage cp "${BUCKET}/bin/llama-server-v660" /usr/local/bin/llama-server.new 2>/dev/null; then
    chmod 0755 /usr/local/bin/llama-server.new && mv -f /usr/local/bin/llama-server.new /usr/local/bin/llama-server
  elif [ ! -x /usr/local/bin/llama-server ]; then
    gcloud storage cp "${BUCKET}/bin/llama-server" /usr/local/bin/llama-server && chmod 0755 /usr/local/bin/llama-server
  fi
  if gcloud storage cp "${BUCKET}/bin/llama-cli-v660" /usr/local/bin/llama-cli.new 2>/dev/null; then
    chmod 0755 /usr/local/bin/llama-cli.new && mv -f /usr/local/bin/llama-cli.new /usr/local/bin/llama-cli
  fi
  if gcloud storage cp "${BUCKET}/bin/gcs-fast-pull-v3" /usr/local/bin/gcs-fast-pull.new 2>/dev/null || \
     gcloud storage cp "${BUCKET}/bin/gcs-fast-pull" /usr/local/bin/gcs-fast-pull.new 2>/dev/null; then
    chmod 0755 /usr/local/bin/gcs-fast-pull.new && mv -f /usr/local/bin/gcs-fast-pull.new /usr/local/bin/gcs-fast-pull
  fi
  if gcloud storage cp "${BUCKET}/bin/gcs-lazy-engram" /usr/local/bin/gcs-lazy-engram.new 2>/dev/null; then
    chmod 0755 /usr/local/bin/gcs-lazy-engram.new && mv -f /usr/local/bin/gcs-lazy-engram.new /usr/local/bin/gcs-lazy-engram
  fi
  if gcloud storage cp "${BUCKET}/bin/ds41_runtime_libs_v660.tar.gz" /tmp/ds41_runtime_libs.tar.gz 2>/dev/null; then
    tar -xzf /tmp/ds41_runtime_libs.tar.gz -C /usr/local/lib/
    rm -f /tmp/ds41_runtime_libs.tar.gz
    ldconfig
  fi
  echo "$WANT_BIN_VER" >/usr/local/bin/.ds41_bin_ver
fi

gcloud storage cp "${BUCKET}/bin/ds41_watchdog.sh" /usr/local/bin/ds41_watchdog.sh 2>/dev/null && chmod 0755 /usr/local/bin/ds41_watchdog.sh || true
if ! ldconfig -p | grep -q libcublas.so.13 || ! ldconfig -p | grep -q libgomp.so.1; then
  echo "[ds41-boot] Installing CUDA 13.5 + libgomp runtime libs into /usr/local/lib..."
  gcloud storage cp "${BUCKET}/bin/ds41_runtime_libs.tar.gz" /tmp/ds41_runtime_libs.tar.gz
  tar -xzf /tmp/ds41_runtime_libs.tar.gz -C /usr/local/lib/
  rm -f /tmp/ds41_runtime_libs.tar.gz
  ldconfig
fi

echo "[ds41-boot] === 3. Pulling DeepSeek-V4.1-Flash-1214 from ${BUCKET} -> ${MODEL_DIR} (\$0 intra-region, DirectPath gRPC) ==="
T0=$(date +%s)
USE_LAZY_ENGRAM="${DS41_LAZY_ENGRAM:-1}"
if [ "$USE_LAZY_ENGRAM" = "1" ] && [ -x /usr/local/bin/gcs-lazy-engram ] && [ -e /dev/fuse ] && [ ! -f "${MODEL_DIR}/${ENGRAM_FILE}" -o -L "${MODEL_DIR}/${ENGRAM_FILE}" ]; then
  echo "[ds41-boot] Fast path: pulling Shards 1-4 + DSpark + mmproj + LoRA (138.5 GiB) + mounting Shard 5 (103 GiB Engram) via Lazy FUSE!"
  /usr/local/bin/gcs-fast-pull \
    -bucket "$BUCKET" \
    -dest "$MODEL_DIR" \
    -suffix .gguf \
    -exclude "00005-of-00005" \
    -workers "${DS41_PULL_WORKERS:-64}" \
    -chunk-mb "${DS41_PULL_CHUNK_MB:-64}" \
    -transport "${DS41_PULL_TRANSPORT:-auto}" \
    -grpc-pool "${DS41_PULL_GRPC_POOL:-16}"

  if ! mountpoint -q "$ENGRAM_MNT"; then
    mkdir -p "$ENGRAM_MNT"
    rm -f /run/gcs-lazy-engram.ready
    /usr/local/bin/gcs-lazy-engram \
      -bucket "$BUCKET" \
      -object "$ENGRAM_FILE" \
      -mount "$ENGRAM_MNT" \
      -cache "${NVME_MNT}/engram-cache.bin" \
      -ready-file /run/gcs-lazy-engram.ready \
      -bg-delay 20 \
      -bg-workers 8 >/var/log/gcs-lazy-engram.log 2>&1 &
    for _ in $(seq 1 40); do
      [ -f /run/gcs-lazy-engram.ready ] && break
      sleep 0.25
    done
  fi
  if [ -r "${ENGRAM_MNT}/${ENGRAM_FILE}" ]; then
    ln -sfn "${ENGRAM_MNT}/${ENGRAM_FILE}" "${MODEL_DIR}/${ENGRAM_FILE}"
    echo "[ds41-boot] Lazy Engram FUSE mounted cleanly ($(cat /var/log/gcs-lazy-engram.log 2>/dev/null | head -n 1))!"
  else
    echo "[ds41-boot] Lazy Engram FUSE fallback -> pulling Shard 5 directly..."
    rm -f "${MODEL_DIR}/${ENGRAM_FILE}"
    /usr/local/bin/gcs-fast-pull -bucket "$BUCKET" -dest "$MODEL_DIR" -suffix .gguf -only "00005-of-00005" -workers 64 -chunk-mb 64 -transport "${DS41_PULL_TRANSPORT:-auto}" -grpc-pool 16
  fi
elif [ -x /usr/local/bin/gcs-fast-pull ]; then
  /usr/local/bin/gcs-fast-pull \
    -bucket "$BUCKET" \
    -dest "$MODEL_DIR" \
    -suffix .gguf \
    -workers "${DS41_PULL_WORKERS:-64}" \
    -chunk-mb "${DS41_PULL_CHUNK_MB:-64}" \
    -transport "${DS41_PULL_TRANSPORT:-auto}" \
    -grpc-pool "${DS41_PULL_GRPC_POOL:-16}" || {
    echo "[ds41-boot] gcs-fast-pull fallback to gcloud storage cp..."
    CLOUDSDK_STORAGE_CHECK_HASHES=never \
    CLOUDSDK_STORAGE_SLICED_OBJECT_DOWNLOAD_MAX_COMPONENTS=32 \
    CLOUDSDK_STORAGE_PROCESS_COUNT=16 \
    CLOUDSDK_STORAGE_THREAD_COUNT=8 \
      gcloud storage cp -n "${BUCKET}/*.gguf" "${MODEL_DIR}/"
  }
else
  CLOUDSDK_STORAGE_CHECK_HASHES=never \
  CLOUDSDK_STORAGE_SLICED_OBJECT_DOWNLOAD_MAX_COMPONENTS=32 \
  CLOUDSDK_STORAGE_PROCESS_COUNT=16 \
  CLOUDSDK_STORAGE_THREAD_COUNT=8 \
    gcloud storage cp -n "${BUCKET}/*.gguf" "${MODEL_DIR}/"
fi
T1=$(date +%s)
echo "[ds41-boot] GCS->NVMe pull complete in $((T1 - T0))s"
ls -lh "${MODEL_DIR}/"
df -h "$NVME_MNT"

MODEL_FILE="${MODEL_DIR}/${DS41_MAIN_FILE:-DeepSeek-V4.1-Flash-1214-UD-IQ1_M-00001-of-00005.gguf}"
LORA_FILE="${MODEL_DIR}/${DS41_LORA_FILE:-abliteration-lora.gguf}"
MMPROJ_FILE="${MODEL_DIR}/${DS41_MMPROJ_FILE:-mmproj-BF16.gguf}"
DSPARK_FILE="${MODEL_DIR}/${DS41_DSPARK_FILE:-dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf}"

EXTRA_ARGS=(${DS41_EXTRA_ARGS:-})
if [ -f "$LORA_FILE" ] && [ "${DS41_USE_LORA:-1}" = "1" ]; then
  EXTRA_ARGS+=(--lora "$LORA_FILE")
fi
if [ -f "$MMPROJ_FILE" ] && [ "${DS41_USE_VISION:-1}" = "1" ]; then
  EXTRA_ARGS+=(--mmproj "$MMPROJ_FILE" --image-max-tokens 1536)
fi
if [ -f "$DSPARK_FILE" ] && [ "${DS41_USE_DSPARK:-1}" = "1" ]; then
  echo "[ds41-boot] Speculative drafter: $(basename "$DSPARK_FILE")"
  EXTRA_ARGS+=(--spec-type draft-dspark -md "$DSPARK_FILE" -ngld 99)
  if /usr/local/bin/llama-server --help 2>&1 | grep -q -- '--spec-draft-n-max'; then
    EXTRA_ARGS+=(--spec-draft-n-max "${DS41_DRAFT_MAX:-16}")
  fi
  if /usr/local/bin/llama-server --help 2>&1 | grep -q -- '--spec-draft-p-min'; then
    EXTRA_ARGS+=(--spec-draft-p-min "${DS41_DRAFT_P_MIN:-0.50}")
  fi
fi

# Explicit dynamic GPU MoE expert LRU cache (bypasses --moe-cache-fit's dflash measurement limitation!)
if [ "${DS41_USE_MOE_CACHE:-1}" = "1" ] && /usr/local/bin/llama-server --help 2>&1 | grep -q -- '--moe-cache-mib'; then
  MOE_MIB="${DS41_MOE_CACHE_MIB:-62000}"
  MOE_CPU="${DS41_MOE_CACHE_CPU_SHARE:-0.0}"
  echo "[ds41-boot] Enabling explicit dynamic GPU MoE LRU cache (-cmoe --moe-cache-mib ${MOE_MIB} --moe-cache-cpu-share ${MOE_CPU})"
  EXTRA_ARGS+=(-cmoe --moe-cache-mib "$MOE_MIB" --moe-cache-cpu-share "$MOE_CPU")
  FIT_ARGS=(--fit off)
else
  FIT_ARGS=(--fit on --fit-target "${DS41_FIT_TARGET:-8192}")
fi

# Zero-boot-latency background VRAM check + DDR5 page-cache pre-warm of Shards 2-4
(
  for _ in $(seq 1 90); do
    if curl -sf --max-time 2 http://127.0.0.1:8080/health | grep -q '"ok"'; then
      echo "[ds41-boot] Post-ready GPU VRAM status:"
      nvidia-smi --query-gpu=name,memory.used,memory.free,memory.total --format=csv,noheader 2>/dev/null || true
      echo "[ds41-boot] Post-ready DDR5 page-cache pre-warm of Shards 2-4 started..."
      ionice -c 3 nice -n 15 cat \
        "${MODEL_DIR}/DeepSeek-V4.1-Flash-1214-UD-IQ1_M-00002-of-00005.gguf" \
        "${MODEL_DIR}/DeepSeek-V4.1-Flash-1214-UD-IQ1_M-00003-of-00005.gguf" \
        "${MODEL_DIR}/DeepSeek-V4.1-Flash-1214-UD-IQ1_M-00004-of-00005.gguf" >/dev/null 2>&1 || true
      echo "[ds41-boot] DDR5 page-cache pre-warm of Shards 2-4 complete!"
      break
    fi
    sleep 2
  done
) &

echo "[ds41-boot] === 4. Launching llama-server v${DS41_BOOT_VER} (Blackwell sm_120a, load-mode=${DS41_LOAD_MODE:-mmap}, lazy=on, ${FIT_ARGS[*]}) ==="
exec /usr/local/bin/llama-server \
  -m "$MODEL_FILE" \
  --alias deepseek-v4.1-flash-1214 \
  --host 0.0.0.0 --port 8080 \
  --load-mode "${DS41_LOAD_MODE:-mmap}" --lazy-mode on \
  -fa 1 "${FIT_ARGS[@]}" \
  -c "${DS41_CTX:-212992}" -np "${DS41_NP:-1}" \
  -b "${DS41_BATCH:-2048}" -ub "${DS41_UBATCH:-1024}" \
  -ctk "${DS41_CTK:-q8_0}" -ctv "${DS41_CTV:-q8_0}" \
  --cache-ram 8192 --cache-reuse 256 \
  --slot-save-path "$SLOT_CACHE_DIR" \
  --threads "${DS41_THREADS:-24}" --threads-batch "${DS41_THREADS_BATCH:-48}" \
  --temp 0.6 --top-p 0.95 --top-k 40 --min-p 0.05 \
  --jinja --metrics \
  "${EXTRA_ARGS[@]}"
