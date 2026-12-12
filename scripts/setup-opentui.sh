#!/usr/bin/env bash
set -euo pipefail

OPENTUI_VERSION="0.9.17"
ROOT_DIR="$(cd -- "$(dirname -- "$0")/.." && pwd)"
OUT_DIR="${OPENTUI_LIB_DIR:-$ROOT_DIR/.opentui-lib}"
FORCE_PREBUILT="${1:-}"

if [ -f "$OUT_DIR/opentui.h" ] && { [ -f "$OUT_DIR/libopentui.a" ] || [ -f "$OUT_DIR/opentui-static.lib" ]; } && [ "$FORCE_PREBUILT" != "--force" ]; then
  echo "OpenTUI native library already prepared in $OUT_DIR"
  exit 0
fi

mkdir -p "$OUT_DIR"
OS="$(uname -s)"
ARCH="$(uname -m)"

case "${OS}-${ARCH}" in
  Darwin-arm64)  PLATFORM="aarch64-macos"; RELEASE="darwin-arm64" ;;
  Darwin-x86_64) PLATFORM="x86_64-macos";  RELEASE="darwin-x64" ;;
  Linux-x86_64)  PLATFORM="x86_64-linux";  RELEASE="linux-x64" ;;
  Linux-aarch64) PLATFORM="aarch64-linux"; RELEASE="linux-arm64" ;;
  *) echo "Unsupported platform: ${OS}-${ARCH}" >&2; exit 1 ;;
esac

if [ "$FORCE_PREBUILT" != "--prebuilt" ] && command -v zig >/dev/null 2>&1; then
  ZIG_VER="$(zig version 2>/dev/null || true)"
  if [[ "$ZIG_VER" == 0.17.* ]]; then
    TMP="$(mktemp -d)"
    trap 'rm -rf "$TMP"' EXIT
    echo "Building lean OpenTUI v${OPENTUI_VERSION} (-Dvideo=false -Doptimize=ReleaseSmall) with Zig ${ZIG_VER}..."
    git clone --depth 1 --branch "v${OPENTUI_VERSION}" https://github.com/anomalyco/opentui.git "$TMP/opentui"
    (
      cd "$TMP/opentui/packages/native"
      sh scripts/prepare-zig-deps.sh
      zig build -Dvideo=false -Doptimize=ReleaseSmall
    )
    SRC="$TMP/opentui/packages/native/lib/$PLATFORM"
    cp "$SRC/libopentui.a" "$SRC/opentui.h" "$OUT_DIR/"
    ls -lh "$OUT_DIR/libopentui.a" "$OUT_DIR/opentui.h"
    exit 0
  fi
fi

echo "Zig 0.17.x not found (or --prebuilt requested); downloading official OpenTUI v${OPENTUI_VERSION} archive for ${RELEASE}..."
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
URL="https://github.com/anomalyco/opentui/releases/download/v${OPENTUI_VERSION}/opentui-native-v${OPENTUI_VERSION}-${RELEASE}.zip"
curl -fsSL "$URL" -o "$TMP/opentui.zip"
unzip -qo "$TMP/opentui.zip" -d "$OUT_DIR"
rm -f "$OUT_DIR/libopentui.dylib" "$OUT_DIR/libopentui.so"
ls -lh "$OUT_DIR/libopentui.a" "$OUT_DIR/opentui.h"
