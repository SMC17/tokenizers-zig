#!/usr/bin/env bash
# Reproduce the GitHub Actions release build locally with the pinned Zig version.
# Builds ReleaseSafe tokenize and diff-dump for the flake.nix targets.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PINNED_ZIG="0.16.0"
TARGETS=(
  x86_64-linux
  aarch64-linux
  x86_64-macos
  aarch64-macos
)
ARTIFACTS=(tokenize diff-dump)

if ! command -v zig >/dev/null 2>&1; then
  echo "release_check: zig is not on PATH" >&2
  exit 1
fi

ZIG_VERSION="$(zig version)"
if [[ "$ZIG_VERSION" != "$PINNED_ZIG" ]]; then
  echo "release_check: expected Zig ${PINNED_ZIG}, found ${ZIG_VERSION}" >&2
  exit 1
fi

echo "release_check: Zig ${ZIG_VERSION}"

echo "release_check: zig build"
zig build

echo "release_check: zig build test --summary all"
zig build test --summary all

OUT="${ROOT}/zig-out/release"
rm -rf "$OUT"
mkdir -p "$OUT"

for target in "${TARGETS[@]}"; do
  prefix="${OUT}/${target}"
  echo "release_check: zig build -Doptimize=ReleaseSafe -Dtarget=${target} --prefix ${prefix}"
  zig build -Doptimize=ReleaseSafe -Dtarget="${target}" --prefix "${prefix}"
  for bin in "${ARTIFACTS[@]}"; do
    path="${prefix}/bin/${bin}"
    if [[ ! -f "$path" ]]; then
      echo "release_check: missing artifact ${path}" >&2
      exit 1
    fi
    echo "release_check: ${target} ${bin} $(wc -c < "$path") bytes"
  done
done

echo "release_check: zig build -Doptimize=ReleaseSafe"
zig build -Doptimize=ReleaseSafe

if command -v python3 >/dev/null 2>&1; then
  echo "release_check: python3 tools/check_wordpiece.py"
  python3 tools/check_wordpiece.py
fi

echo "release_check: ok"
