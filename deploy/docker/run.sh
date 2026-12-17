#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

usage() {
  printf 'Usage: %s {--cpu|--gpu} [--local] [up | ask "prompt" | status | logs [service] | down]\n' "$0"
  printf 'Start CPU: %s --cpu up\nStart NVIDIA GPU: %s --gpu up\n' "$0" "$0"
  printf 'Use --local to build or reuse an image from this checkout.\n'
}

compose() {
  docker compose "${COMPOSE_FILES[@]}" "$@"
}

fail() {
  printf 'BloomBee: %s\n' "$*" >&2
  exit 1
}

bootstrap_address() {
  local container started peer
  container=$(compose ps -q bootstrap)
  if [[ -z "$container" ]]; then
    return 1
  fi
  started=$(docker inspect -f '{{.State.StartedAt}}' "$container")

  for ((attempt = 0; attempt < 45; attempt++)); do
    if [[ $(docker inspect -f '{{.State.Running}}' "$container") != true ]]; then
      break
    fi
    # Read this start's announcement so an old log cannot satisfy readiness.
    peer=$(docker logs --since "$started" "$container" 2>&1 |
      sed -nE 's|.*\/tcp/31340/p2p/([a-zA-Z0-9]+).*|\1|p' | tail -n 1)
    if [[ -n "$peer" ]]; then
      printf '/dns4/bootstrap/tcp/31340/p2p/%s\n' "$peer"
      return 0
    fi
    sleep 1
  done
  return 1
}

ask() {
  compose run --rm --no-deps -T client timeout 120 python sim/ask_client.py \
    --model "$BLOOMBEE_MODEL" --initial-peers "$BLOOMBEE_BOOTSTRAP" \
    --dht-prefix "$BLOOMBEE_DHT_PREFIX" --device cpu --dtype float32 \
    --max-cache-tokens "$BLOOMBEE_CACHE_TOKENS" "$@"
}

COMPOSE_FILES=(-f "$SCRIPT_DIR/compose.cpu.yaml")
case "${1:-}" in
  --cpu)
    IMAGE_FLAVOR=cpu
    BLOOMBEE_WORKER_DEVICE=cpu
    BLOOMBEE_WORKER_DTYPE=float32
    ;;
  --gpu)
    IMAGE_FLAVOR=cu128
    COMPOSE_FILES+=(-f "$SCRIPT_DIR/compose.gpu.yaml")
    BLOOMBEE_WORKER_DEVICE=cuda
    BLOOMBEE_WORKER_DTYPE=bfloat16
    ;;
  ''|-h|--help|help) usage; exit 0 ;;
  *) usage >&2; exit 2 ;;
esac
shift
export BLOOMBEE_WORKER_DEVICE BLOOMBEE_WORKER_DTYPE

LOCAL_IMAGE=0
if [[ "${1:-}" == --local ]]; then
  LOCAL_IMAGE=1
  shift
fi

COMMAND="${1:-up}"
if [[ $# -gt 0 ]]; then shift; fi
case "$COMMAND" in
  up|down|status) [[ $# -eq 0 ]] || { usage >&2; exit 2; } ;;
  ask) [[ $# -eq 1 && -n "${1:-}" ]] || { usage >&2; exit 2; } ;;
  logs) ;;
  -h|--help|help) usage; exit 0 ;;
  *) usage >&2; exit 2 ;;
esac

command -v docker >/dev/null || fail 'Install Docker with Docker Compose to continue.'
docker compose version >/dev/null 2>&1 || fail 'Docker Compose is required.'
docker info >/dev/null 2>&1 || fail 'Start Docker, then run this command again.'

if [[ "$LOCAL_IMAGE" == 1 ]]; then
  build_info=$(DRY_RUN=1 TAG_SHA=0 IMAGE= "$SCRIPT_DIR/build.sh" "$IMAGE_FLAVOR")
  BLOOMBEE_DEPLOY_IMAGE=$(awk '$1 == "image:" { print $2 }' <<< "$build_info")
else
  release_tag="${BLOOMBEE_RELEASE_TAG:-v0.1.0-rc.1}"
  BLOOMBEE_DEPLOY_IMAGE="ghcr.io/pahansan/bloombee-enterprise:$release_tag-$IMAGE_FLAVOR"
fi
BLOOMBEE_MODEL=Qwen/Qwen3-0.6B
BLOOMBEE_DHT_PREFIX=Qwen/Qwen3-0-6B
BLOOMBEE_CACHE_TOKENS=256
export BLOOMBEE_DEPLOY_IMAGE BLOOMBEE_MODEL BLOOMBEE_DHT_PREFIX BLOOMBEE_CACHE_TOKENS

case "$COMMAND" in
  up)
    if ! docker image inspect "$BLOOMBEE_DEPLOY_IMAGE" >/dev/null 2>&1; then
      if [[ "$LOCAL_IMAGE" == 1 ]]; then
        printf 'Building %s. The first build can take several minutes.\n' "$BLOOMBEE_DEPLOY_IMAGE"
        DRY_RUN=0 TAG_SHA=0 PUSH_BY_DIGEST_TO= IMAGE="$BLOOMBEE_DEPLOY_IMAGE" "$SCRIPT_DIR/build.sh" "$IMAGE_FLAVOR"
      else
        printf 'Pulling %s from GHCR.\n' "$BLOOMBEE_DEPLOY_IMAGE"
        docker pull "$BLOOMBEE_DEPLOY_IMAGE"
      fi
    fi

    if [[ "$IMAGE_FLAVOR" == cu128 ]]; then
      if ! compose run --rm --no-deps -T worker timeout 30 python -c '
import torch

torch.cuda.init()
if not torch.cuda.is_bf16_supported(including_emulation=False):
    raise SystemExit("The CUDA worker requires native BF16 support.")
torch.ones(1, device="cuda", dtype=torch.bfloat16).sum().item()
print(f"CUDA ready on {torch.cuda.get_device_name(0)} (BF16).")
'; then
        fail 'CUDA check failed. Check the NVIDIA driver, NVIDIA Container Toolkit, and GPU BF16 support.'
      fi
    fi

    compose run --rm --no-deps -T model-cache
    compose up -d bootstrap
    if ! BLOOMBEE_BOOTSTRAP=$(bootstrap_address); then
      compose logs --tail 50 bootstrap >&2
      fail 'Bootstrap did not announce its address.'
    fi
    export BLOOMBEE_BOOTSTRAP

    compose up -d worker
    if ! compose run --rm --no-deps -T client timeout 150 python sim/wait_ready.py \
        --initial-peers "$BLOOMBEE_BOOTSTRAP" --dht-prefix "$BLOOMBEE_DHT_PREFIX" \
        --layers 28 --timeout 120; then
      compose logs --tail 50 worker >&2
      fail 'The worker did not report all 28 layers ready.'
    fi

    if ! answer=$(ask --prompt 'The capital of France is' --raw --max-new-tokens 8); then
      fail 'The test request failed.'
    fi
    if [[ -z "$answer" || "$answer" == '(empty response)' ]]; then
      fail 'The test request returned an empty answer.'
    fi
    printf '\nBloomBee is ready. Test response: %s\n' "$answer"
    ;;
  ask)
    if ! BLOOMBEE_BOOTSTRAP=$(bootstrap_address); then
      fail 'Bootstrap is unavailable. Run up with the same mode first.'
    fi
    export BLOOMBEE_BOOTSTRAP
    ask --prompt "$1" --max-new-tokens 32
    ;;
  status) compose ps ;;
  logs) compose logs --tail 100 "$@" ;;
  down) compose down ;;
esac
