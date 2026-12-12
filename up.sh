#!/bin/bash

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
[ -f "$SCRIPT_DIR/.env" ] && set -a && . "$SCRIPT_DIR/.env" && set +a

case "${1:-help}" in
  up)
    BACKEND="${LLAMA_BACKEND:-cuda}"
    case "$BACKEND" in
      vulkan) OVERRIDE="docker-compose.vulkan.yml" ;;
      cuda)   OVERRIDE="docker-compose.cuda.yml" ;;
      *)      echo "Unknown LLAMA_BACKEND: $BACKEND (expected 'cuda' or 'vulkan')"; exit 1 ;;
    esac
    EXTRA=()
    EXTRAS=""
    [ "${RADIANCE:-0}" = 1 ] && EXTRA+=(-f docker-compose.radiance.yml) && EXTRAS="$EXTRAS + radiance"
    [ "${PAITON:-0}" = 1 ] && EXTRA+=(-f docker-compose.paiton.yml) && EXTRAS="$EXTRAS + paiton"
    echo "Starting with backend: $BACKEND$EXTRAS"
    docker compose -f docker-compose.yml -f "$OVERRIDE" "${EXTRA[@]}" up -d --build
    ;;
  down)
    BACKEND="${LLAMA_BACKEND:-cuda}"
    EXTRA=()
    [ "${RADIANCE:-0}" = 1 ] && EXTRA+=(-f docker-compose.radiance.yml)
    [ "${PAITON:-0}" = 1 ] && EXTRA+=(-f docker-compose.paiton.yml)
    docker compose -f docker-compose.yml -f "docker-compose.${BACKEND}.yml" "${EXTRA[@]}" down
    ;; 
  *)
    echo "Usage: $0 {up|down}"
    echo ""
    echo "  up      Start containers (default: cuda backend)"
    echo "  down    Stop containers"
    echo ""
    echo "  LLAMA_BACKEND=vulkan $0 up   # Vulkan backend"
    echo "  PAITON=1 $0 up               # + the Paiton backend (AMD RDNA4)"
    echo "  RADIANCE=1 $0 up             # + the radiance backend"
    ;;
esac
