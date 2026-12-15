#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BIN_DIR="${SCRIPT_DIR}/../better_uv/bin"
mkdir -p "${BIN_DIR}"
ARCH="$(uname -m)"
if [[ "${ARCH}" == "aarch64" || "${ARCH}" == "arm64" ]]; then
  OUT="${BIN_DIR}/better_uv_pack_linux_arm64.so"
else
  OUT="${BIN_DIR}/better_uv_pack_linux_x64.so"
fi
g++ -O3 -std=c++17 -fPIC -shared -pthread -DBUV_PACK_EXPORTS \
    -Wall -Wextra -Wpedantic -Wno-unused-parameter \
    "${SCRIPT_DIR}/better_uv_pack_core.cpp" \
    "${SCRIPT_DIR}/better_uv_pack_vulkan.cpp" \
    "${SCRIPT_DIR}/better_uv_unwrap_core.cpp" \
    -ldl -o "${OUT}"
echo "[SUCCESS] Built ${OUT}"
