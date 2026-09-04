#!/usr/bin/env bash
#
# Start the docrag stack.
#
#   scripts/run_services.sh              build and start everything
#   scripts/run_services.sh down         stop
#   scripts/run_services.sh logs colpali follow one service's logs
#
# Any other arguments are passed straight to `docker compose up`.
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

# --env-file is not optional. With only -f, compose takes its project directory
# from the compose file's location, so it looks for docker/.env and never reads
# the repo-root .env -- every ${VAR:?} in the file then fails.
# (--project-directory . would fix that but re-anchor the ../models and
# ../storage volume paths one level above the repo, so don't use it.)
COMPOSE=(docker compose --env-file .env -f docker/compose.yaml)

case "${1:-up}" in
  down) shift; exec "${COMPOSE[@]}" down "$@" ;;
  logs) shift; exec "${COMPOSE[@]}" logs -f --tail=100 "$@" ;;
  up)   shift || true ;;
esac

[[ -f .env ]] || {
  echo "No .env. Create one:" >&2
  echo "  cp .env.example .env" >&2
  echo "  python -c 'import secrets; print(secrets.token_urlsafe(32))'  # x2" >&2
  exit 1
}

# ColPali v1.3 is a LoRA adapter, so the service needs the adapter *and* the
# 5.8 GB base. Without both, colpali starts and then dies on load.
[[ -f models/colpali-v1.3/adapter/adapter_model.safetensors ]] || {
  echo "Weights not exported. Run:" >&2
  echo "  uv run python scripts/export_colpali_weights.py" >&2
  exit 1
}

# colpali requests an nvidia device and refuses to serve on CPU. Note that a
# missing entry here is not conclusive: this host injects devices via CDI and
# reports no "nvidia" runtime, yet colpali loads onto cuda:0 fine. So this is a
# hint for when the GPU turns out to be unavailable, not a gate.
docker info --format '{{json .Runtimes}}' 2>/dev/null | grep -q nvidia || {
  echo "Note: docker reports no 'nvidia' runtime. That is fine if this host uses CDI."
  echo "If colpali later fails with a device or CPU-fallback error, register it:"
  echo "  sudo nvidia-ctk runtime configure --runtime=docker && sudo systemctl restart docker"
  echo "  (the restart bounces every running container on this host)"
  echo
}

"${COMPOSE[@]}" up -d --build "$@"

echo
"${COMPOSE[@]}" ps --format 'table {{.Service}}\t{{.State}}\t{{.Status}}'
echo
echo "colpali loads ~6 GB of weights on first boot; give it a minute."
echo "Check with:  scripts/test_health.sh"
