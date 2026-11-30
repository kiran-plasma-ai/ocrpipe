#!/usr/bin/env bash
# Start a local llama.cpp server for the default OCR backend.
#
#   ./scripts/fetch-surya.sh      # once, downloads models/surya/*.gguf
#   ./scripts/serve-surya.sh      # then run this in its own terminal
#
# Environment:
#   LLAMA_SERVER     path to llama-server (default: llama-server on PATH)
#   LLAMA_LIB_DIR    directory with llama.cpp shared libraries (optional)
#   SURYA_MODEL_DIR  model directory (default: models/surya)
#   PORT             server port (default: 8892)
#   NGL              GPU layers (default: 99; use 0 for CPU)
#   CTX              context size (default: 24576)
set -euo pipefail
cd "$(dirname "$0")/.."

MODEL_DIR=${SURYA_MODEL_DIR:-models/surya}
SERVER=${LLAMA_SERVER:-llama-server}
PORT=${PORT:-8892}
NGL=${NGL:-99}
CTX=${CTX:-24576}

if [[ -n "${LLAMA_LIB_DIR:-}" ]]; then
    export LD_LIBRARY_PATH="$LLAMA_LIB_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi

if ! command -v "$SERVER" >/dev/null 2>&1 && [[ ! -x "$SERVER" ]]; then
    echo "error: llama-server not found. Install llama.cpp and put llama-server on PATH," >&2
    echo "       or set LLAMA_SERVER=/path/to/llama-server." >&2
    exit 1
fi
for f in surya-2.5-Q8_0.gguf surya-2.5-mmproj.gguf; do
    if [[ ! -s "$MODEL_DIR/$f" ]]; then
        echo "error: missing $MODEL_DIR/$f. Run ./scripts/fetch-surya.sh first." >&2
        exit 1
    fi
done

exec "$SERVER" \
    -m "$MODEL_DIR/surya-2.5-Q8_0.gguf" \
    --mmproj "$MODEL_DIR/surya-2.5-mmproj.gguf" \
    -ngl "$NGL" \
    -fa auto \
    -c "$CTX" \
    --jinja \
    --image-min-tokens 1024 \
    --alias surya-2.5 \
    --parallel 1 \
    --host 127.0.0.1 \
    --port "$PORT" \
    --timeout 600
