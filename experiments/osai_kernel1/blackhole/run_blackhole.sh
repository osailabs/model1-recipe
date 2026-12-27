#!/usr/bin/env bash
set -euo pipefail

# Run OSAI-Kernel-1 Blackhole P150a engine or OpenAI API server inside tt-metalium Docker.
# Usage:
#   ./run_blackhole.sh --verify-layer0 --model-dir /home/user/models/osai-kernel1-grpo-v2
#   ./run_blackhole.sh --bench --batch-size 1,8 --weight-dtype bfp8
#   ./run_blackhole.sh serve --host 0.0.0.0 --port 8000 --max-batch 8

IMAGE="${TT_DOCKER_IMAGE:-ghcr.io/tenstorrent/tt-metal/tt-metalium-ubuntu-22.04-release-amd64:latest-rc}"
CACHE_HOST_DIR="${HOME}/.cache/tt-metal-cache"
mkdir -p "${CACHE_HOST_DIR}"

SCRIPT_DIR="experiments/osai_kernel1/blackhole"
ENTRYPOINT_SCRIPT="/home/user/model1-recipe/${SCRIPT_DIR}/ttnn_engine.py"
if [[ $# -gt 0 ]]; then
  case "$1" in
    serve|serve_openai.py|*/serve_openai.py)
      ENTRYPOINT_SCRIPT="/home/user/model1-recipe/${SCRIPT_DIR}/serve_openai.py"
      shift
      ;;
    ttnn_engine.py|*/ttnn_engine.py)
      ENTRYPOINT_SCRIPT="/home/user/model1-recipe/${SCRIPT_DIR}/ttnn_engine.py"
      shift
      ;;
  esac
fi

ARGS_ESCAPED=""
if [[ $# -gt 0 ]]; then
  printf -v ARGS_ESCAPED " %q" "$@"
fi

exec docker run --rm \
  --privileged \
  --volume=/dev/hugepages-1G:/dev/hugepages-1G \
  --volume="${HOME}:/home/user" \
  --volume="${CACHE_HOST_DIR}:/root/.cache/tt-metal-cache" \
  --device=/dev/tenstorrent:/dev/tenstorrent \
  --network=host \
  --security-opt label=disable \
  --entrypoint /bin/bash \
  "${IMAGE}" \
  -lc "PYTHONPATH=/home/user/model1-recipe:/home/user/muse_p150a/pydeps python3 ${ENTRYPOINT_SCRIPT}${ARGS_ESCAPED}"
