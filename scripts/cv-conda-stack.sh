#!/usr/bin/env bash
# Computer Vision model stack without Docker: conda envs + tmux sessions.
#
#   scripts/cv-conda-stack.sh setup    # create the conda envs, JWT secret, backend key, registry
#   scripts/cv-conda-stack.sh start    # render registry, GPU ownership preflight, start every service
#   scripts/cv-conda-stack.sh stop     # kill this stack's tmux sessions (only those)
#   scripts/cv-conda-stack.sh status   # sessions + /health of every service
#
# gpu003 profile (docs/computer-vision/gpu003-conda.md): each GPU service runs on
# the card config/gpu-policy.gpu003.yaml gives it (planner LLM + OCR on card 2,
# the three detectors and vision-video on card 3); the document rasterizer and the
# gateway run on CPU. Everything binds 127.0.0.1; reach the gateway through an SSH tunnel. The
# backends accept only requests carrying BACKEND_API_KEY, which the gateway sends.
# The planner listens on a Unix socket in a mode-0700 directory instead: vLLM's
# key check skips its routes outside /v1 (e.g. /invocations).
# Weights, caches and envs live under CV_ROOT, never in $HOME.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SELF="$REPO/scripts/cv-conda-stack.sh"

CV_ROOT=/gpt-lab/long/computer-vision
CONDA_SH="$HOME/miniconda3/etc/profile.d/conda.sh"
GPU_POLICY="$REPO/config/gpu-policy.gpu003.yaml"
CV_PLANNER_MODEL="mistralai/Mistral-7B-Instruct-v0.3"
CV_PLANNER_REVISION="c170c708c41dac9275d15a8fff4eca08d52bab71" # docs/computer-vision-model-lock.yaml

ENVS="$CV_ROOT/envs"
SECRET_FILE="$CV_ROOT/gateway.env"
BACKEND_KEY_FILE="$CV_ROOT/backend.env"
REGISTRY="$CV_ROOT/registry.yaml"
LOGS="$CV_ROOT/logs"
PLANNER_SOCK="$CV_ROOT/run/vision-planner.sock"

# service -> "conda-env port" (the planner has a socket, PLANNER_SOCK, not a port)
service() {
  case "$1" in
    vision-planner) echo "vision-planner -" ;;
    vision-ocr) echo "vision-ocr 8120" ;;
    vision-detection) echo "vision-detection 8121" ;;
    vision-grounding-dino) echo "vision-detection 8124" ;;
    vision-yolox) echo "vision-detection 8125" ;;
    vision-video) echo "vision-detection 8128" ;;
    document-rasterizer) echo "document-rasterizer 8130" ;;
    model-gateway) echo "model-gateway 9000" ;;
    *) return 1 ;;
  esac
}
# Services in the gateway registry (vision-video has routes, not models). Start
# order: the planner claims its vLLM memory share before OCR loads.
MODELS=(vision-planner vision-ocr vision-detection vision-grounding-dino vision-yolox vision-video)
ORDER=("${MODELS[@]}" document-rasterizer model-gateway)

port() { local s; s="$(service "$1")"; echo "${s#* }"; }
session() { echo "cv-$1"; }
# The GPU UUIDs the policy gives a service (comma-separated); empty for CPU services.
card() {
  "$ENVS/model-gateway/bin/python" -c 'import sys, yaml
w = yaml.safe_load(open(sys.argv[1]))["workloads"].get(sys.argv[2])
print(",".join(w["allowed_gpu_uuids"]) if w else "")' "$GPU_POLICY" "$1"
}

activate() {
  # shellcheck disable=SC1090
  source "$CONDA_SH"
  conda activate "$ENVS/$1"
}

cache_env() {
  # HOME too: PaddleOCR, torch.hub, vLLM and triton all default to ~/.cache-like dirs.
  export HOME="$CV_ROOT/home" XDG_CACHE_HOME="$CV_ROOT/cache"
  export HF_HOME="$CV_ROOT/models/hf" TORCH_HOME="$CV_ROOT/models/torch"
  export PADDLE_PDX_CACHE_HOME="$CV_ROOT/models/paddle" PIP_CACHE_DIR="$CV_ROOT/cache/pip"
  export TMPDIR="$CV_ROOT/tmp"
  mkdir -p "$HOME" "$XDG_CACHE_HOME" "$HF_HOME" "$TORCH_HOME" "$PADDLE_PDX_CACHE_HOME" "$TMPDIR"
}

make_env() { # name python pip-args...
  local name="$1" py="$2"
  shift 2
  if [[ -x "$ENVS/$name/bin/python" ]]; then
    echo "env $name exists"
  else
    conda create -y -p "$ENVS/$name" --override-channels -c conda-forge "python=$py" pip
  fi
  "$ENVS/$name/bin/python" -m pip install "$@"
}

cmd_setup() {
  mkdir -p "$ENVS" "$LOGS" "$CV_ROOT/outputs" "$CV_ROOT/assets"
  # shellcheck disable=SC1090
  source "$CONDA_SH"
  cache_env
  local s="$REPO/services"
  make_env model-gateway 3.11 -r "$REPO/model-gateway/requirements.txt"
  # paddlepaddle-gpu 2.6.2 (CUDA 12.0 build) dlopens the CUDA/cuDNN libraries; the
  # nvidia-* wheels supply them and `run vision-ocr` puts them on LD_LIBRARY_PATH.
  make_env vision-ocr 3.10 -r "$s/vision-ocr/requirements.txt" paddlepaddle-gpu==2.6.2 \
    "nvidia-cuda-runtime-cu12==12.0.*" "nvidia-cublas-cu12==12.0.*" "nvidia-cudnn-cu12==8.9.*" \
    "nvidia-cufft-cu12==11.0.*" "nvidia-curand-cu12==10.3.*" "nvidia-cusolver-cu12==11.4.*" \
    "nvidia-cusparse-cu12==12.0.*" "nvidia-cuda-nvrtc-cu12==12.0.*"
  # Paddle dlopens the unversioned names (libcudnn.so); the wheels ship only libX.so.N.
  local lib
  for lib in "$ENVS"/vision-ocr/lib/python3.10/site-packages/nvidia/*/lib/lib*.so.[0-9]*; do
    [[ -e "${lib%.so.*}.so" ]] || ln -s "$(basename "$lib")" "${lib%.so.*}.so"
  done
  make_env document-rasterizer 3.11 -r "$s/document-rasterizer/requirements.txt"
  make_env vision-detection 3.11 -r "$s/vision-detection/requirements.txt" \
    -r "$s/vision-grounding-dino/requirements.txt" -r "$s/vision-yolox/requirements.txt"
  "$ENVS/vision-detection/bin/python" -m pip install --no-deps --no-build-isolation "yolox==0.3.0"
  # vision-video's tracker. --no-deps: it requires opencv-python, which would sit
  # beside opencv-python-headless; its other requirements are in the files above.
  "$ENVS/vision-detection/bin/python" -m pip install --no-deps "trackers==2.7.2"
  # Versions from docs/computer-vision-model-lock.yaml. The PyPI vllm/torch wheels are
  # CUDA 13 builds (driver >= 580), as is gpu004's pip freeze; the cu129 builds run on
  # gpu003's driver 550 through CUDA 12 minor-version compatibility.
  make_env vision-planner 3.12 \
    "vllm @ https://github.com/vllm-project/vllm/releases/download/v0.26.0/vllm-0.26.0+cu129-cp38-abi3-manylinux_2_28_x86_64.whl" \
    "torch==2.11.0+cu129" "torchvision==0.26.0+cu129" "torchaudio==2.11.0+cu129" \
    "torchcodec==0.15.0+cu129" "transformers==5.14.1" --extra-index-url https://download.pytorch.org/whl/cu129

  new_secret "$SECRET_FILE" MODEL_GATEWAY_JWT_SECRET
  new_secret "$BACKEND_KEY_FILE" BACKEND_API_KEY
  render_registry
}

new_secret() { # file VAR: write VAR=<random> to a mode-0600 file unless it has one
  if [[ ! -s "$1" ]]; then
    (umask 077 && "$ENVS/model-gateway/bin/python" -c \
      'import secrets, sys; print(sys.argv[1] + "=" + secrets.token_urlsafe(48))' "$2" >"$1")
    echo "wrote new $2 to $1"
  fi
  chmod 600 "$1"
}

render_registry() {
  "$ENVS/model-gateway/bin/python" "$REPO/scripts/render-host-registry.py" \
    --services "$(IFS=,; echo "${MODELS[*]}")" \
    "$REPO/model-gateway/registry.yaml" "$REGISTRY"
}

# Runs one service in the foreground; `start` wraps this in a tmux session, so the
# environment comes from here and not from the (long-lived) tmux server.
cmd_run() {
  local name="$1" env port card
  service "$name" >/dev/null || { echo "unknown service: $name" >&2; exit 1; }
  read -r env port <<<"$(service "$name")"
  card="$(card "$name")"
  activate "$env"
  cache_env
  export CUDA_VISIBLE_DEVICES="$card" PYTHONPATH="$REPO/services/vision-common:$REPO/services"
  export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True GATEWAY_ASSETS_ROOT="$CV_ROOT/assets"
  # Backends require BACKEND_API_KEY and the gateway sends it; refuse to start
  # without it rather than run a backend open to every local account.
  set -a
  # shellcheck disable=SC1090
  source "$BACKEND_KEY_FILE"
  set +a
  [[ -n "${BACKEND_API_KEY:-}" ]] || { echo "no BACKEND_API_KEY in $BACKEND_KEY_FILE; run setup" >&2; exit 1; }
  case "$name" in
    vision-planner)
      # vLLM's own key check; env, not --api-key, so the key stays out of `ps`.
      export VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_API_KEY="$BACKEND_API_KEY"
      mkdir -p "${PLANNER_SOCK%/*}"
      chmod 700 "${PLANNER_SOCK%/*}"
      rm -f "$PLANNER_SOCK" # left behind when tmux kill-session ends vLLM
      exec vllm serve "$CV_PLANNER_MODEL" --revision "$CV_PLANNER_REVISION" \
        --uds "$PLANNER_SOCK" --max-model-len 8192 --gpu-memory-utilization 0.5 ;;
    vision-ocr)
      local libs
      libs="$(python -c 'import glob, nvidia, os; print(":".join(sorted(glob.glob(os.path.join(nvidia.__path__[0], "*", "lib")))))')"
      export LD_LIBRARY_PATH="$libs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" ;;
    model-gateway)
      set -a
      # shellcheck disable=SC1090
      source "$SECRET_FILE"
      set +a
      export MODEL_REGISTRY_PATH="$REGISTRY" OUTPUT_ROOT="$CV_ROOT/outputs"
      export GATEWAY_PUBLIC_BASE_URL=http://localhost:9000 GATEWAY_TIMEOUT_SECONDS=600
      export DOCUMENT_RASTERIZER_URL=http://127.0.0.1:8130 VLLM_UDS="$PLANNER_SOCK"
      # POST /assets takes the uploaded videos too; the video bound is 100 MB.
      export GATEWAY_MAX_ASSET_BYTES=104857600
      cd "$REPO/model-gateway"
      exec uvicorn main:app --host 127.0.0.1 --port "$port" ;;
  esac
  cd "$REPO/services/$name"
  exec uvicorn main:app --host 127.0.0.1 --port "$port"
}

cmd_start() {
  mkdir -p "$LOGS"
  local name s card
  render_registry # picks up registry changes from a git pull
  for name in "${ORDER[@]}"; do
    s="$(session "$name")"
    if tmux has-session -t "=$s" 2>/dev/null; then echo "$s already running"; continue; fi
    card="$(card "$name")"
    if [[ -n "$card" ]]; then
      # Fail closed when a foreign process sits on this service's card.
      "$ENVS/model-gateway/bin/python" "$REPO/scripts/check-gpu-ownership.py" \
        --policy "$GPU_POLICY" --target-service "$name" --json \
        --metrics-path "$CV_ROOT/metrics/gpu_ownership.prom"
    fi
    tmux new-session -d -s "$s" "'$SELF' run $name >>'$LOGS/$name.log' 2>&1"
    echo "started $s (log $LOGS/$name.log)"
    [[ "$name" == vision-planner ]] && wait_health vision-planner 300
  done
  for name in "${ORDER[@]}"; do wait_health "$name" 120 || true; done
}

# Where a service listens: the planner's socket, else its localhost /health URL.
address() { if [[ "$1" == vision-planner ]]; then echo "$PLANNER_SOCK"; else echo "http://127.0.0.1:$(port "$1")/health"; fi; }

healthy() {
  if [[ "$1" == vision-planner ]]; then
    curl -fsS -o /dev/null --unix-socket "$PLANNER_SOCK" http://localhost/health 2>/dev/null
  else
    curl -fsS -o /dev/null "$(address "$1")" 2>/dev/null
  fi
}

wait_health() { # name attempts(2s)
  local i
  for ((i = 0; i < $2; i++)); do
    healthy "$1" && { echo "$1 ready"; return 0; }
    sleep 2
  done
  echo "$1 not ready after $(($2 * 2))s; see $LOGS/$1.log" >&2
  return 1
}

cmd_stop() {
  local name s
  for name in "${ORDER[@]}"; do
    s="$(session "$name")"
    if tmux has-session -t "=$s" 2>/dev/null; then tmux kill-session -t "=$s" && echo "stopped $s"; fi
  done
}

cmd_status() {
  local name state
  for name in "${ORDER[@]}"; do
    state=down
    tmux has-session -t "=$(session "$name")" 2>/dev/null && state=session
    healthy "$name" && state=healthy
    printf '%-22s %-8s %s\n' "$name" "$state" "$(address "$name")"
  done
}

case "${1:-}" in
  setup) cmd_setup ;;
  start) cmd_start ;;
  stop) cmd_stop ;;
  status) cmd_status ;;
  run) cmd_run "${2:?service name}" ;;
  *) echo "usage: $0 setup|start|stop|status|run <service>" >&2; exit 1 ;;
esac
