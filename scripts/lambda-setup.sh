#!/usr/bin/env bash
# Lambda Cloud instance setup for CuTeDSL-Puzzles
# Run once after launching a new instance:
#   curl -sSL <raw-github-url> | bash
#   or: bash scripts/lambda-setup.sh
set -euo pipefail

REPO_URL="${REPO_URL:-git@github.com:YOUR_USERNAME/cutedsl-puzzles.git}"

echo "=== CuTeDSL-Puzzles Lambda Setup ==="

# 1. Install uv (fast Python package manager)
if ! command -v uv &>/dev/null; then
    echo "Installing uv..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
    source "$HOME/.local/bin/env" 2>/dev/null || export PATH="$HOME/.local/bin:$PATH"
fi
echo "uv: $(uv --version)"

# 2. Clone repo (skip if already exists)
if [ ! -d "$HOME/cutedsl-puzzles" ]; then
    echo "Cloning repo..."
    git clone "$REPO_URL" "$HOME/cutedsl-puzzles"
fi
cd "$HOME/cutedsl-puzzles"

# 3. Install deps from lockfile (reproducible)
echo "Installing dependencies..."
uv sync

# 4. Verify
echo ""
echo "=== Verification ==="
nvidia-smi --query-gpu=name --format=csv,noheader
python -c "import torch; print(f'PyTorch {torch.__version__}, CUDA available: {torch.cuda.is_available()}')"
python -c "import cutlass; print('CuTeDSL OK')"

echo ""
echo "=== Ready! ==="
echo "  cd ~/cutedsl-puzzles"
echo "  source .venv/bin/activate"
echo "  python puzzles/p01_hello_thread.py"
