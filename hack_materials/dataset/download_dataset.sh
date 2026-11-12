#!/usr/bin/env bash
# Download and extract the Avito ML Cup 2026 competition dataset.
#
# Usage:
#   ./download_dataset.sh                 # download into this directory
#   ./download_dataset.sh /path/to/dir    # download into another directory
#
# Options (env vars):
#   FORCE=1      continue even if free space is below the recommended minimum
#   KEEP_ZIP=1   keep competition.zip after successful extraction
#
# The download is resumable: re-run the script after a network failure.
set -euo pipefail

URL="https://storage.yandexcloud.net/avitotech-mlcup-2026/competition.zip"
EXPECTED_SIZE=19246962474          # bytes, from HTTP Content-Length
MIN_FREE_GB=45                     # zip (~17.9 GiB) + extracted (~19.9 GiB)
KEEP_ZIP="${KEEP_ZIP:-0}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEST_DIR="${1:-$SCRIPT_DIR}"
ZIP_PATH="$DEST_DIR/competition.zip"
DATASET_DIR="$DEST_DIR/competition"

mkdir -p "$DEST_DIR"

free_kb="$(df -Pk "$DEST_DIR" | awk 'NR==2 {print $4}')"
free_gb=$(( free_kb / 1024 / 1024 ))

echo "Destination:    $DEST_DIR"
echo "Free space:     ${free_gb} GB"
echo "Archive size:   ${EXPECTED_SIZE} bytes (~19.25 GB)"
echo "Extracted size: ~19.85 GiB"
echo "Recommended:    >= ${MIN_FREE_GB} GB free"
echo

if (( free_gb < MIN_FREE_GB )); then
  echo "ERROR: not enough free space."
  echo "Free at least ${MIN_FREE_GB} GB, or set FORCE=1 to try anyway."
  if [[ "${FORCE:-0}" != "1" ]]; then
    exit 1
  fi
  echo "FORCE=1: continuing despite low disk space."
fi

download_curl() {
  local resume="$1"
  local args=(
    -L --fail --progress-bar
    --retry 10 --retry-delay 5 --retry-connrefused
  )
  if [[ "$resume" == "1" ]]; then
    args+=(-C -)
  fi
  curl "${args[@]}" -o "$ZIP_PATH" "$URL"
}

echo "Downloading..."
if [[ -f "$ZIP_PATH" ]]; then
  current_size="$(stat -c '%s' "$ZIP_PATH")"
  echo "Existing file: ${current_size} bytes"

  if (( current_size == EXPECTED_SIZE )); then
    echo "Archive already complete, skipping download."
  elif (( current_size > EXPECTED_SIZE )); then
    echo "Existing file is larger than expected; removing and restarting."
    rm -f "$ZIP_PATH"
    download_curl 0
  else
    echo "Resuming from ${current_size} bytes..."
    download_curl 1
  fi
else
  download_curl 0
fi

final_size="$(stat -c '%s' "$ZIP_PATH")"
if (( final_size != EXPECTED_SIZE )); then
  echo
  echo "ERROR: size mismatch: got ${final_size}, expected ${EXPECTED_SIZE}."
  echo "Re-run the script to resume, or delete the archive and download again."
  exit 1
fi

echo
echo "Archive OK: ${final_size} bytes."

echo "Extracting..."
unzip -q -o "$ZIP_PATH" -d "$DEST_DIR"

if [[ ! -f "$DATASET_DIR/readme.md" ]]; then
  echo "ERROR: extraction failed: $DATASET_DIR/readme.md not found."
  exit 1
fi

if [[ "$KEEP_ZIP" != "1" ]]; then
  rm -f "$ZIP_PATH"
  echo "Removed competition.zip to free space (set KEEP_ZIP=1 to keep it)."
fi

echo
echo "Done."
echo "Dataset root: $DATASET_DIR"
du -sh "$DATASET_DIR" 2>/dev/null || true
echo "Next: see ../../hack_docs/07_baselines.md"
