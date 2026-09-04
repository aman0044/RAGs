#!/usr/bin/env bash
#
# Check the health of every docrag service.
#
#   scripts/test_health.sh          check once
#   scripts/test_health.sh --wait   retry until ready (or 300s), for use after a start
#
# Exits 0 only if both public services report ready, so it works as a gate.
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

RETRIEVAL_URL="${DOCRAG_RETRIEVAL_URL:-http://localhost:8000}"
INGESTION_URL="${DOCRAG_INGESTION_URL:-http://localhost:8003}"
COLPALI_URL="${DOCRAG_COLPALI_HEALTH_URL:-http://localhost:8001}"
WAIT_TIMEOUT="${DOCRAG_WAIT_TIMEOUT:-300}"

if [[ -t 1 ]]; then
  RED=$'\033[31m'; GREEN=$'\033[32m'; DIM=$'\033[2m'; OFF=$'\033[0m'
else
  RED=''; GREEN=''; DIM=''; OFF=''
fi

# `readyz` is the endpoint that matters: retrieval's asserts colpali's weights
# are resident on the GPU, not merely that it answers. A model offloaded to CPU
# returns 200 from healthz while running ~100x slower.
check_one() {
  local name="$1" url="$2" code body
  body=$(curl -sS --max-time 15 -w '\n%{http_code}' "$url/readyz" 2>/dev/null) || {
    printf '  %sDOWN%s %-10s unreachable at %s\n' "$RED" "$OFF" "$name" "$url"
    return 1
  }
  code=$(tail -n1 <<<"$body")
  body=$(sed '$d' <<<"$body")

  local checks=""
  if command -v jq >/dev/null 2>&1; then
    checks=$(jq -c '.checks // {}' <<<"$body" 2>/dev/null || true)
  fi

  if [[ "$code" == "200" ]]; then
    printf '  %sOK%s   %-10s %s\n' "$GREEN" "$OFF" "$name" "$checks"
    return 0
  fi
  printf '  %sFAIL%s %-10s HTTP %s %s\n' "$RED" "$OFF" "$name" "$code" "$checks"
  return 1
}

# colpali is internal -- no host port in some setups -- so its absence here is
# not itself a failure. Its GPU residency is still the most useful single fact
# about this stack, so report it when reachable.
report_colpali() {
  local body
  body=$(curl -sS --max-time 10 "$COLPALI_URL/healthz" 2>/dev/null) || {
    printf '  %s--   colpali    not published on %s (fine if intentional)%s\n' \
      "$DIM" "$COLPALI_URL" "$OFF"
    return 0
  }
  if command -v jq >/dev/null 2>&1; then
    # GPU memory too: this process runs under a deliberate cap, so headroom is
    # the number you want when an ingest starts failing with OOM.
    printf '  %s--   colpali    %s%s\n' "$DIM" \
      "$(jq -c '{model, device, resident_on_gpu,
                 gpu_gib: "\(.gpu_memory_reserved_gib // "?")/\(.gpu_memory_limit_gib // "uncapped")"}' \
         <<<"$body")" "$OFF"
  else
    printf '  %s--   colpali    %s%s\n' "$DIM" "$body" "$OFF"
  fi
}

# Queue depth and lock count are not in any /readyz, but they are what tells
# you whether ingestion is moving. A lock count that stays above zero while the
# queue does not shrink is the signature of jobs arq will not re-run.
report_queue() {
  local redis=docrag-redis-1
  docker inspect "$redis" >/dev/null 2>&1 || return 0
  local queued locks
  queued=$(docker exec "$redis" redis-cli --raw ZCARD arq:queue 2>/dev/null || echo "?")
  locks=$(docker exec "$redis" sh -c \
    'redis-cli --raw KEYS "arq:in-progress:*" | grep -c . || true' 2>/dev/null || echo "?")
  printf '  %s--   queue      %s queued, %s in-progress lock(s)%s\n' \
    "$DIM" "$queued" "$locks" "$OFF"
}

check_all() {
  local failed=0
  check_one retrieval "$RETRIEVAL_URL" || failed=1
  check_one ingestion "$INGESTION_URL" || failed=1
  report_colpali
  report_queue
  return "$failed"
}

if [[ "${1:-}" == "--wait" ]]; then
  echo "Waiting up to ${WAIT_TIMEOUT}s for the stack to become ready..."
  deadline=$((SECONDS + WAIT_TIMEOUT))
  while ((SECONDS < deadline)); do
    if check_all; then
      echo
      echo "${GREEN}All services ready.${OFF}"
      exit 0
    fi
    printf '%s  retrying in 5s...%s\n\n' "$DIM" "$OFF"
    sleep 5
  done
  echo
  echo "${RED}Still not ready after ${WAIT_TIMEOUT}s.${OFF}  scripts/run_services.sh logs colpali"
  exit 1
fi

echo "Service health:"
if check_all; then
  echo
  echo "${GREEN}All services ready.${OFF}"
  exit 0
fi
echo
echo "${RED}Not ready.${OFF}  scripts/run_services.sh logs   # or add --wait to poll"
exit 1
