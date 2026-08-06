#!/usr/bin/env bash
# Reproduce the working environment for PB2_RLC.
#
# Usage:
#   conda create -n mjc python=3.10 -y
#   conda activate mjc
#   bash setup_env.sh
#
# Tested with Python 3.10 and CUDA 12.1.
set -e

# --- PyTorch (CUDA 12.1) ---
conda install -y pytorch torchvision torchaudio pytorch-cuda=12.1 -c pytorch -c nvidia

# --- Core simulators ---
pip install packaging
pip install dm_control
pip install mujoco

# --- gym version dance (packaging quirk: bootstrap 0.21, then upgrade to 0.22) ---
pip install --upgrade "gym==0.21"
pip install "setuptools==66" "wheel==0.38.4"
pip install --upgrade "gym==0.22.0"
pip install gymnasium_robotics

# --- Config / logging / misc ---
pip install "git+https://github.com/facebookresearch/hydra@0.11_branch"
pip install tb-nightly termcolor wandb matplotlib pygame
pip install -U scikit-learn

# --- Vendored dm_control -> gym adapter ---
pip install -e custom_dmc2gym

# --- Optional: Meta-World (only needed for Meta-World envs; NOT used by the paper) ---
# pip install metaworld

echo
echo "Environment ready. The bundled rlkit and custom_dmcontrol are imported"
echo "directly from the repo root and need no separate install."
