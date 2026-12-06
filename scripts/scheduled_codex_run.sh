#!/usr/bin/env bash
set -euo pipefail

export PATH="/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:${HOME}/.local/bin:${PATH:-}"

REPO_DIR="/Users/leokas/developer/south-estonian-nlp/LE-wordnet"
LOG_DIR="${REPO_DIR}/output/logs"
LOCK_DIR="/tmp/lewn-codex-run.lock"
PID_FILE="${LOCK_DIR}/pid"

mkdir -p "${LOG_DIR}"
STAMP="$(date +%Y%m%d_%H%M%S)"
LOG_FILE="${LOG_DIR}/codex_run_${STAMP}.log"
LATEST_LINK="${LOG_DIR}/codex_run_latest.log"
ln -sfn "${LOG_FILE}" "${LATEST_LINK}"

exec > >(tee -a "${LOG_FILE}") 2>&1

echo "============================================================"
echo "Scheduled LE-WordNet Codex run triggered at $(date '+%Y-%m-%d %H:%M:%S %Z')"
echo "============================================================"

# Prevent overlapping runs against lewn.db
if ! mkdir "${LOCK_DIR}" 2>/dev/null; then
    if [[ -f "${PID_FILE}" ]] && kill -0 "$(cat "${PID_FILE}")" 2>/dev/null; then
        echo "Another LE-WordNet Codex run is already active (PID $(cat "${PID_FILE}")). Exiting."
        exit 0
    fi
    echo "Removing stale lock directory."
    rm -rf "${LOCK_DIR}"
    mkdir "${LOCK_DIR}"
fi

echo $$ > "${PID_FILE}"
cleanup() {
    rm -rf "${LOCK_DIR}"
}
trap cleanup EXIT INT TERM

cd "${REPO_DIR}"

# Keep system awake while the run is actively executing
set +e
/usr/bin/caffeinate -i -s make run-codex
EXIT_CODE=$?
set -e

echo "============================================================"
echo "Scheduled LE-WordNet Codex run finished at $(date '+%Y-%m-%d %H:%M:%S %Z') (exit=${EXIT_CODE})"
echo "============================================================"
exit "${EXIT_CODE}"
