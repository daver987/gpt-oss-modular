#!/usr/bin/env bash
set -euo pipefail

echo "[gpt-oss-modular] Post-install starting..."

# ---------- basic workspace layout ----------
export WORKSPACE=/workspace
mkdir -p "${WORKSPACE}"
cd "${WORKSPACE}"

# ---------- Hugging Face cache (new-style envs only) ----------
# HF_TOKEN is assumed to be already provided by the runtime environment.
export HF_HOME="${WORKSPACE}/.huggingface"
mkdir -p "${HF_HOME}"

# Enable high-performance Xet-based transfers (replacement for old hf_transfer env)
export HF_XET_HIGH_PERFORMANCE=1

echo "[gpt-oss-modular] HF_HOME=${HF_HOME}"
echo "[gpt-oss-modular] HF_XET_HIGH_PERFORMANCE=${HF_XET_HIGH_PERFORMANCE}"

# ---------- install pixi if missing (no pip) ----------
if ! command -v pixi >/dev/null 2>&1; then
  echo "[gpt-oss-modular] Installing pixi..."
  # Official pixi installer (non-interactive)
  curl -fsSL https://pixi.sh/install.sh | bash

  # Ensure pixi is on PATH for this session
  export PATH="$HOME/.pixi/bin:$PATH"

  # Best effort: make pixi available to future shells in this runtime
  if [ -w "$HOME/.bashrc" ]; then
    if ! grep -q 'HOME/.pixi/bin' "$HOME/.bashrc" 2>/dev/null; then
      echo 'export PATH="$HOME/.pixi/bin:$PATH"' >> "$HOME/.bashrc"
    fi
  fi
else
  echo "[gpt-oss-modular] pixi already installed"
  # Still ensure its bin dir is on PATH
  if [ -d "$HOME/.pixi/bin" ]; then
    export PATH="$HOME/.pixi/bin:$PATH"
  fi
fi

echo "[gpt-oss-modular] PATH=${PATH}"

# ---------- clone your repo ----------
if [ ! -d gpt-oss-modular ]; then
  echo "[gpt-oss-modular] Cloning repo..."
  git clone https://github.com/daver987/gpt-oss-modular.git
else
  echo "[gpt-oss-modular] Repo already exists, skipping clone"
fi

cd gpt-oss-modular

# ---------- prepare kernel output dir (but DO NOT build kernels) ----------
mkdir -p packages/mojo-kernels/kernels/dist

# ---------- prime the pixi environment (no kernel builds) ----------
# This just solves & downloads the env defined in pixi.toml.
# If it's already solved, this should be quick.
echo "[gpt-oss-modular] Running 'pixi install' (no kernel build)..."
pixi install

# ---------- helper env file for notebooks ----------
# You can source this in a notebook cell to get the same env:
#   %%bash
#   source /workspace/gpt-oss-modular/.colab_env.sh
cat > "${WORKSPACE}/gpt-oss-modular/.colab_env.sh" << 'EOF'
# Colab helper env for gpt-oss-modular

export WORKSPACE=/workspace
export HF_HOME=/workspace/.huggingface
export HF_XET_HIGH_PERFORMANCE=1
export PATH="$HOME/.pixi/bin:$PATH"

cd /workspace/gpt-oss-modular
EOF

echo "[gpt-oss-modular] Post-install complete."
