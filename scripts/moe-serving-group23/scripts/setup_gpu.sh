#!/bin/bash
# One-time GPU setup on Perlmutter (docs/gpu/setup.md step 1), as one re-runnable script.
# Every step checks whether it's already done, so after a dropped session just run it again.
#
# Run on a LOGIN node (no salloc needed), ideally inside tmux, from the repo checkout:
#   tmux new -s setup
#   bash scripts/setup_gpu.sh               # wheel install (default)
#   bash scripts/setup_gpu.sh --editable    # editable vLLM from $WORKSPACE/vllm instead
#   bash scripts/setup_gpu.sh --skip-model  # everything except the ~57 GB model download
#
# Layout it expects / creates:
#   $WORKSPACE/cs5470-ep   this repo (WORKSPACE = the folder containing it)
#   $WORKSPACE/vllm        vLLM source at v0.33.0 (cloned if missing)
#   $PSCRATCH/cs5470-ep    conda env
#   $PSCRATCH/huggingface  model cache; $PSCRATCH/data dataset
set -eo pipefail   # no -u: conda activate scripts reference unset vars

VLLM_VERSION=0.33.0
MODEL=Qwen/Qwen3-30B-A3B
DATASET_URL=https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered/resolve/main/ShareGPT_V3_unfiltered_cleaned_split.json

EDITABLE=0; SKIP_MODEL=0
for arg in "$@"; do
  case $arg in
    --editable) EDITABLE=1 ;;
    --skip-model) SKIP_MODEL=1 ;;
    -h|--help) sed -n '2,15p' "$0"; exit 0 ;;
    *) echo "unknown option: $arg" >&2; exit 2 ;;
  esac
done

step() { echo; echo "==> $*"; }
die() { echo "ERROR: $*" >&2; exit 1; }

[ -n "${PSCRATCH:-}" ] || die "\$PSCRATCH is not set; run this on Perlmutter"

REPO=$(cd "$(dirname "$0")/.." && pwd)
WORKSPACE=$(dirname "$REPO")
ENV=$PSCRATCH/cs5470-ep
echo "repo:      $REPO"
echo "workspace: $WORKSPACE"
echo "env:       $ENV"

step "Checking ~/.local for packages that would override the env"
if ls ~/.local/lib/python3.* >/dev/null 2>&1; then
  ls -d ~/.local/lib/python3.*
  echo "WARNING: the folders above can shadow env packages. If you didn't install them on purpose:"
  echo "         rm -rf ~/.local/lib/python3.* ~/.cache/pip   (not done automatically)"
else
  echo "clean"
fi

step "vLLM source at $WORKSPACE/vllm (v$VLLM_VERSION)"
if [ ! -d "$WORKSPACE/vllm/.git" ]; then
  git clone https://github.com/vllm-project/vllm.git "$WORKSPACE/vllm"
fi
git -C "$WORKSPACE/vllm" fetch --tags --quiet
git -C "$WORKSPACE/vllm" checkout --quiet "v$VLLM_VERSION"
echo "at $(git -C "$WORKSPACE/vllm" describe --tags)"

step "Conda env at $ENV"
type module >/dev/null 2>&1 || source /etc/profile
module load conda
eval "$(conda shell.bash hook)"
if [ ! -x "$ENV/bin/python" ]; then
  rm -rf "$ENV"   # leftover from an interrupted create
  echo "creating (several minutes on a login node is normal)..."
  conda create -y --prefix "$ENV" --override-channels -c conda-forge python=3.12
else
  echo "exists"
fi

step "Saving env vars into the env"
conda env config vars set -p "$ENV" \
  WORKSPACE="$WORKSPACE" PYTHONNOUSERSITE=1 \
  HF_HOME="$PSCRATCH/huggingface" PIP_CACHE_DIR="$PSCRATCH/pip-cache" \
  XDG_CACHE_HOME="$PSCRATCH/.cache" FLASHINFER_WORKSPACE_BASE="$PSCRATCH" VLLM_CACHE_ROOT="$PSCRATCH/.cache/vllm" \
  VLLM_TUNED_CONFIG_FOLDER="$REPO/configs/moe_tuning" >/dev/null
conda deactivate 2>/dev/null || true
conda activate "$ENV"
[ "$(command -v python)" = "$ENV/bin/python" ] || die "python is $(command -v python), expected $ENV/bin/python"
echo "WORKSPACE=$WORKSPACE"
echo "HF_HOME=$HF_HOME"
echo "VLLM_TUNED_CONFIG_FOLDER=$VLLM_TUNED_CONFIG_FOLDER"

step "Installing vLLM $VLLM_VERSION"
installed=$(python -c "import vllm; print(vllm.__version__)" 2>/dev/null || true)
if [ "$installed" = "$VLLM_VERSION" ] && [ "$EDITABLE" = 0 ]; then
  echo "already installed"
else
  python -m pip install --upgrade pip
  if [ "$EDITABLE" = 1 ]; then
    (cd "$WORKSPACE/vllm" && VLLM_USE_PRECOMPILED=1 python -m pip install -e .)
  else
    python -m pip install "vllm==$VLLM_VERSION"
  fi
fi
python -c "import vllm, torch; print('vllm', vllm.__version__, vllm.__file__); print('torch', torch.__version__, 'cuda', torch.version.cuda)"

step "Hugging Face CLI"
command -v hf >/dev/null || python -m pip install -U "huggingface_hub[cli]"
hf version 2>/dev/null || hf --version || true

if [ "$SKIP_MODEL" = 0 ]; then
  step "Downloading $MODEL (~57 GB into $HF_HOME; resumes if interrupted)"
  hf download "$MODEL"
else
  step "Skipping model download (--skip-model)"
fi

step "ShareGPT dataset"
mkdir -p "$PSCRATCH/data"
wget -c -q --show-progress -P "$PSCRATCH/data" "$DATASET_URL"
sha256sum "$PSCRATCH/data/ShareGPT_V3_unfiltered_cleaned_split.json"
echo "(record that hash in workloads/sharegpt/README.md if it isn't there yet)"

step "Done"
cat <<EOF
Every new shell:
  module load conda && conda activate $ENV
  cd $REPO

Next: allocate a node (docs/gpu/setup.md step 2), then follow any docs/gpu/c<N>.md.
EOF
