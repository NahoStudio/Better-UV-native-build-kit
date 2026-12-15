#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BIN_DIR="${SCRIPT_DIR}/../better_uv/bin"
mkdir -p "${BIN_DIR}"
ARCH="$(uname -m)"
if [[ "${ARCH}" == "arm64" ]]; then
  OUT="${BIN_DIR}/better_uv_pack_macos_arm64.dylib"
else
  OUT="${BIN_DIR}/better_uv_pack_macos_x64.dylib"
fi
clang++ -O3 -std=c++17 -fPIC -dynamiclib -pthread -DBUV_PACK_EXPORTS \
    -Wall -Wextra -Wno-unused-parameter \
    "${SCRIPT_DIR}/better_uv_pack_core.cpp" \
    "${SCRIPT_DIR}/better_uv_pack_vulkan.cpp" \
    "${SCRIPT_DIR}/better_uv_unwrap_core.cpp" \
    -o "${OUT}"
echo "[SUCCESS] Built ${OUT}"
