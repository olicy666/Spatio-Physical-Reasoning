#!/usr/bin/env bash
# Fetch the official MuJoCo Menagerie Franka Emika Panda model (Apache-2.0)
# into assets/franka_emika_panda/ for the 7-DoF Franka simulation suite.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TARGET_DIR="${FRANKA_PANDA_DIR:-$REPO_ROOT/assets/franka_emika_panda}"

if [[ -f "$TARGET_DIR/panda.xml" ]]; then
  echo "[OK] Official franka_emika_panda assets already exist at: $TARGET_DIR"
  exit 0
fi

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

echo "[INFO] Sparse-cloning franka_emika_panda from google-deepmind/mujoco_menagerie..."
git clone --depth 1 --filter=blob:none --sparse \
  https://github.com/google-deepmind/mujoco_menagerie.git "$TMP_DIR/menagerie"
git -C "$TMP_DIR/menagerie" sparse-checkout set franka_emika_panda

mkdir -p "$(dirname "$TARGET_DIR")"
mv "$TMP_DIR/menagerie/franka_emika_panda" "$TARGET_DIR"
echo "[OK] Installed franka_emika_panda assets -> $TARGET_DIR"
