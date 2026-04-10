#!/usr/bin/env bash
# ─── ech0 Deployment Script ───
# Usage: ./scripts/deploy.sh [environment]
#   environment: staging | production (default: staging)

set -euo pipefail

ENVIRONMENT="${1:-staging}"
IMAGE_NAME="ech0"
TAG="$(git rev-parse --short HEAD 2>/dev/null || echo 'latest')"
FULL_IMAGE="${IMAGE_NAME}:${TAG}"

# ─── Colors ───
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

log()  { echo -e "${GREEN}[deploy]${NC} $*"; }
warn() { echo -e "${YELLOW}[warn]${NC} $*"; }
err()  { echo -e "${RED}[error]${NC} $*" >&2; }

# ─── Pre-flight checks ───
preflight() {
    log "Running pre-flight checks..."

    if [ ! -f ".env" ]; then
        err ".env file not found — run 'make env' first"
        exit 1
    fi

    if ! command -v docker &>/dev/null; then
        err "Docker is not installed"
        exit 1
    fi

    if ! docker info &>/dev/null; then
        err "Docker daemon is not running"
        exit 1
    fi

    # Verify required env vars
    source .env 2>/dev/null || true
    if [ -z "${HF_TOKEN:-}" ]; then
        warn "HF_TOKEN not set — gated model downloads will fail"
    fi

    log "Pre-flight checks passed ✓"
}

# ─── Build ───
build() {
    log "Building ${FULL_IMAGE}..."
    docker build -t "${FULL_IMAGE}" -t "${IMAGE_NAME}:latest" .
    log "Build complete ✓"
}

# ─── Deploy ───
deploy() {
    log "Deploying to ${ENVIRONMENT}..."

    case "${ENVIRONMENT}" in
        staging)
            log "Starting services in staging mode..."
            docker compose --profile train down 2>/dev/null || true
            docker compose --profile train up -d
            ;;
        production)
            log "Starting services in production mode..."
            docker compose --profile train down 2>/dev/null || true
            docker compose --profile train up -d
            ;;
        *)
            err "Unknown environment: ${ENVIRONMENT}"
            err "Usage: $0 [staging|production]"
            exit 1
            ;;
    esac

    log "Deployment complete ✓"
    log "Image: ${FULL_IMAGE}"
    log "Environment: ${ENVIRONMENT}"
}

# ─── Health check ───
healthcheck() {
    log "Waiting for services to be healthy..."
    local retries=10
    local wait=5

    for i in $(seq 1 $retries); do
        if docker compose ps --format json 2>/dev/null | grep -q '"running"'; then
            log "Services are healthy ✓"
            return 0
        fi
        warn "Attempt $i/$retries — waiting ${wait}s..."
        sleep $wait
    done

    err "Services did not become healthy within $((retries * wait))s"
    docker compose logs --tail=50
    exit 1
}

# ─── Main ───
main() {
    log "═══════════════════════════════════════"
    log " ech0 Deployment — ${ENVIRONMENT}"
    log "═══════════════════════════════════════"

    preflight
    build
    deploy
    healthcheck

    log ""
    log "🎉 ech0 deployed successfully!"
    log "   Image:       ${FULL_IMAGE}"
    log "   Environment: ${ENVIRONMENT}"
    log "   Logs:        make logs"
    log "   Stop:        make down"
}

main "$@"
