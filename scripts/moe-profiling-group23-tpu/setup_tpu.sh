#!/bin/bash
# One-time setup on a fresh Cloud TPU v6e VM (docs/tpu/setup.md steps 4-5), as one re-runnable script.
# Every step checks whether it's already done, so after a dropped SSH session just run it again.
#
# Run ON THE VM, inside tmux, from the repo checkout:
#   tmux new -s run
#   git clone https://github.com/tanisharajgor/cs5470-ep.git && cd cs5470-ep
#   bash scripts/setup_tpu.sh               # everything
#   bash scripts/setup_tpu.sh --skip-model  # everything except the ~57 GB model download
#
# Pin the same vllm-tpu for the whole team: VLLM_TPU_VERSION=<x.y.z> bash scripts/setup_tpu.sh
# (unset = latest; the version installed is printed at the end and recorded in every run_meta.json).
#
# Creates: ~/vllm-env (Python 3.12 venv with vllm-tpu, the HF CLI and xprof), ~/data (ShareGPT),
# ~/.cache/huggingface (model).
set -eo pipefail

MODEL=Qwen/Qwen3-30B-A3B
DATASET_URL=https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered/resolve/main/ShareGPT_V3_unfiltered_cleaned_split.json
ENV=$HOME/vllm-env

SKIP_MODEL=0
for arg in "$@"; do
  case $arg in
    --skip-model) SKIP_MODEL=1 ;;
    -h|--help) sed -n '2,15p' "$0"; exit 0 ;;
    *) echo "unknown option: $arg" >&2; exit 2 ;;
  esac
done

step() { echo; echo "==> $*"; }
die() { echo "ERROR: $*" >&2; exit 1; }

[ "$(uname)" = Linux ] || die "run this on the TPU VM, not your laptop"   # the JAX check below confirms the chips
REPO=$(cd "$(dirname "$0")/.." && pwd)
echo "repo: $REPO"
echo "env:  $ENV"

step "uv"
if ! command -v uv >/dev/null; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
# shellcheck disable=SC1091
[ -f "$HOME/.local/bin/env" ] && source "$HOME/.local/bin/env"
uv --version

step "Python 3.12 venv at $ENV"
[ -x "$ENV/bin/python" ] || uv venv --python 3.12 "$ENV"
# shellcheck disable=SC1091
source "$ENV/bin/activate"
[ "$(command -v python)" = "$ENV/bin/python" ] || die "python is $(command -v python), expected $ENV/bin/python"

step "vllm-tpu ${VLLM_TPU_VERSION:-(latest)}"
if python -c "import vllm" 2>/dev/null && [ -z "${VLLM_TPU_VERSION:-}" ]; then
  echo "already installed"
else
  uv pip install "vllm-tpu${VLLM_TPU_VERSION:+==$VLLM_TPU_VERSION}"
fi

step "Hugging Face CLI, xprof (trace conversion), matplotlib"
uv pip install -U "huggingface_hub[cli]" xprof matplotlib

step "Checking that JAX sees the TPU chips"
python - <<'EOF'
import jax
devs = jax.devices()
print(len(devs), "devices:", *devs, sep="\n  ")
assert devs and devs[0].platform == "tpu", "JAX does not see a TPU"
EOF

if [ "$SKIP_MODEL" = 0 ]; then
  step "Downloading $MODEL (~57 GB into ~/.cache/huggingface; resumes if interrupted)"
  hf download "$MODEL"
else
  step "Skipping model download (--skip-model)"
fi

step "ShareGPT dataset"
mkdir -p "$HOME/data"
wget -c -q --show-progress -P "$HOME/data" "$DATASET_URL"
sha256sum "$HOME/data/ShareGPT_V3_unfiltered_cleaned_split.json"

step "Done"
python -c "import vllm; print('vllm', vllm.__version__)"
uv pip list 2>/dev/null | grep -iE '^(vllm-tpu|tpu-inference|jax|jaxlib|libtpu) ' || true
cat <<EOF
Every new shell:
  source $ENV/bin/activate && cd $REPO

Next: any docs/tpu/c<N>.md, e.g.
  python scripts/run_workload.py --platform tpu --config C1 --dry-run
EOF
