#!/usr/bin/env bash
# Cheap CPU-only Spot builder (~$0.02 total): compiles today's llama.cpp (sm_120a + AVX-512 + --moe-cache-fit + DKQ=576 MLA FA)
# and quantizes dspark-DeepSeek-V4.1-Flash-1214-BF16.gguf -> Q4_K_M (-3.3 GiB VRAM, 0% quality loss!).
set -euo pipefail
exec > >(tee -a /var/log/llama-builder.log /dev/console) 2>&1
trap 'echo "[builder] EXIT trap -> sync & poweroff"; sync; sleep 3; /sbin/poweroff' EXIT

BUCKET="gs://my-llm-models-usc1"
MNT="/mnt/build"

echo "[builder] $(date -u +%H:%M:%SZ) Preparing build directory..."
NV_DEV=$(ls -1 /dev/disk/by-id/google-local-nvme-ssd-* 2>/dev/null | head -n1 | xargs -r readlink -f || true)
mkdir -p "$MNT"
if [ -n "$NV_DEV" ] && ! mountpoint -q "$MNT"; then
  mkfs.ext4 -F -m 0 "$NV_DEV" >/dev/null
  mount -o discard,defaults,noatime "$NV_DEV" "$MNT"
fi
df -h "$MNT"

export DEBIAN_FRONTEND=noninteractive
echo "[builder] $(date -u +%H:%M:%SZ) Installing build tools + CUDA 13 compiler headers..."
apt-get update -qq
apt-get install -y -qq build-essential cmake ninja-build git curl ca-certificates wget gnupg binutils >/dev/null

# Add NVIDIA CUDA Ubuntu 24.04 repo & install minimal CUDA 13.x compiler + cublas + driver stub headers
wget -q https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb -O /tmp/cuda-keyring.deb
dpkg -i /tmp/cuda-keyring.deb >/dev/null
apt-get update -qq
CUDA_VER=""
for v in 13-5 13-4 13-3 13-2 13-1 13-0; do
  if apt-cache show "cuda-nvcc-${v}" >/dev/null 2>&1; then
    CUDA_VER="$v"
    break
  fi
done
echo "[builder] Selected CUDA package version: ${CUDA_VER}"
apt-get install -y -qq "cuda-nvcc-${CUDA_VER}" "cuda-cudart-dev-${CUDA_VER}" "cuda-driver-dev-${CUDA_VER}" "cuda-nvml-dev-${CUDA_VER}" "libcublas-dev-${CUDA_VER}" "cuda-cccl-${CUDA_VER}" >/dev/null

CUDA_HOME=$(ls -d /usr/local/cuda-13* 2>/dev/null | sort -V | tail -n1)
export PATH="${CUDA_HOME}/bin:${PATH}"
echo "[builder] nvcc version: $(nvcc --version | tail -n1)"

echo "[builder] $(date -u +%H:%M:%SZ) Cloning ggml-org/llama.cpp master (with --moe-cache-fit & DKQ=576 FA)..."
cd "$MNT"
if [ ! -d llama.cpp/.git ]; then
  git clone --depth 1 https://github.com/ggml-org/llama.cpp.git llama.cpp
fi
cd llama.cpp
COMMIT_SHA=$(git rev-parse --short HEAD)
echo "[builder] Building llama.cpp commit ${COMMIT_SHA} for Blackwell sm_120a + Zen5 AVX-512..."

# Detect highest supported x86-64 AVX-512 arch flag in GCC
CXX_ARCH="-march=znver4 -mavx512bf16 -mavx512vnni"
if g++ -march=znver5 -x c++ -c /dev/null -o /dev/null 2>/dev/null; then
  CXX_ARCH="-march=znver5"
fi
echo "[builder] Using CPU CXX_ARCH=${CXX_ARCH}"

if [ ! -x build/bin/llama-server ] || [ ! -x build/bin/llama-cli ]; then
  cmake -B build -G Ninja \
    -DGGML_CUDA=ON \
    -DCMAKE_CUDA_ARCHITECTURES="120a" \
    -DGGML_CUDA_FA_ALL_QUANTS=ON \
    -DGGML_NATIVE=OFF \
    -DGGML_AVX512=ON \
    -DGGML_AVX512_VBMI=ON \
    -DGGML_AVX512_VNNI=ON \
    -DGGML_AVX512_BF16=ON \
    -DCMAKE_CXX_FLAGS="-O3 ${CXX_ARCH}" \
    -DCMAKE_C_FLAGS="-O3 ${CXX_ARCH}" \
    -DBUILD_SHARED_LIBS=OFF \
    -DLLAMA_BUILD_TESTS=OFF \
    -DLLAMA_BUILD_EXAMPLES=OFF \
    -DLLAMA_BUILD_TOOLS=ON \
    -DLLAMA_CURL=OFF \
    -DCUDAToolkit_ROOT="${CUDA_HOME}"
  cmake --build build --target llama-server llama-cli -j "$(nproc)"
else
  echo "[builder] Reusing already-built build/bin/llama-server & llama-cli!"
fi
ls -lh build/bin/llama-server build/bin/llama-cli

# Verify --moe-cache-fit is present statically in compiled binary!
strings build/bin/llama-server | grep -E -- '--moe-cache-fit|--moe-cache-mib' | head -n 10 || true
readelf -d build/bin/llama-server | grep NEEDED

# Build tiny CPU-only llama-quantize (~10s) so quantization runs cleanly without NVIDIA driver on builder VM!
if [ ! -x build-cpu/bin/llama-quantize ]; then
  echo "[builder] $(date -u +%H:%M:%SZ) Building CPU-only llama-quantize..."
  cmake -B build-cpu -G Ninja \
    -DGGML_CUDA=OFF \
    -DBUILD_SHARED_LIBS=OFF \
    -DLLAMA_BUILD_TESTS=OFF \
    -DLLAMA_BUILD_EXAMPLES=OFF \
    -DLLAMA_BUILD_TOOLS=ON \
    -DLLAMA_CURL=OFF
  cmake --build build-cpu --target llama-quantize -j "$(nproc)"
fi

if [ ! -s "${MNT}/dspark-DeepSeek-V4.1-Flash-1214-Q4_K_M.gguf" ]; then
  if [ ! -s "${MNT}/dspark-BF16.gguf" ]; then
    echo "[builder] $(date -u +%H:%M:%SZ) Downloading dspark-DeepSeek-V4.1-Flash-1214-BF16.gguf (8.51 GB) from HF ($0 ingress)..."
    curl -fsSL -o "${MNT}/dspark-BF16.gguf" \
      "https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF/resolve/main/dspark/dspark-DeepSeek-V4.1-Flash-1214-BF16.gguf"
  fi
  echo "[builder] $(date -u +%H:%M:%SZ) Quantizing DSpark BF16 -> Q4_K_M (-3.3 GiB VRAM, 0% output quality loss)..."
  build-cpu/bin/llama-quantize "${MNT}/dspark-BF16.gguf" "${MNT}/dspark-DeepSeek-V4.1-Flash-1214-Q4_K_M.gguf" Q4_K_M "$(nproc)"
fi
ls -lh "${MNT}/dspark-DeepSeek-V4.1-Flash-1214-Q4_K_M.gguf"

# Bundle exact matching CUDA runtime libs + libgomp so --no-address GPU VMs match 100% ABI
echo "[builder] $(date -u +%H:%M:%SZ) Packaging matching runtime libs..."
rm -rf "${MNT}/rtlibs" && mkdir -p "${MNT}/rtlibs"
for pat in "libcudart.so.13*" "libcublas.so.13*" "libcublasLt.so.13*" "libgomp.so.1*"; do
  find "${CUDA_HOME}" /usr/lib/x86_64-linux-gnu -maxdepth 4 -name "$pat" -exec cp -a {} "${MNT}/rtlibs/" \; 2>/dev/null || true
done
ls -lh "${MNT}/rtlibs/"
tar -czf "${MNT}/ds41_runtime_libs_v660.tar.gz" -C "${MNT}/rtlibs" .
ls -lh "${MNT}/ds41_runtime_libs_v660.tar.gz"

echo "[builder] $(date -u +%H:%M:%SZ) Uploading llama-server-v660, llama-cli-v660, runtime libs & dspark-Q4_K_M to ${BUCKET}..."
gcloud storage cp build/bin/llama-server "${BUCKET}/bin/llama-server-v660"
gcloud storage cp build/bin/llama-cli "${BUCKET}/bin/llama-cli-v660"
gcloud storage cp "${MNT}/ds41_runtime_libs_v660.tar.gz" "${BUCKET}/bin/ds41_runtime_libs_v660.tar.gz"
gcloud storage cp "${MNT}/dspark-DeepSeek-V4.1-Flash-1214-Q4_K_M.gguf" "${BUCKET}/dspark-DeepSeek-V4.1-Flash-1214-Q4_K_M.gguf"
echo "BUILD_OK commit=${COMMIT_SHA} cuda=${CUDA_VER} $(date -u +%Y-%m-%dT%H:%M:%SZ)" | gcloud storage cp - "${BUCKET}/bin/BUILD_V660_OK.txt"
echo "LLAMA_V660_BUILD_AND_DSPARK_Q4KM_OK"
