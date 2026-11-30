#!/usr/bin/env bash
# Regenerate samples/reference/ from the fetched sample documents.
#
# Requires the OCR server on 127.0.0.1:8892 and samples/local/ populated by
# samples/fetch.sh. See samples/reference/README.md.
set -euo pipefail
cd "$(dirname "$0")/.."

if ! curl -sf http://127.0.0.1:8892/health >/dev/null 2>&1; then
    echo "error: no OCR server on 127.0.0.1:8892. Run ./scripts/serve-surya.sh first." >&2
    exit 1
fi

shopt -s nullglob
files=(samples/local/*.pdf samples/local/*.jpg)
if (( ${#files[@]} == 0 )); then
    echo "error: samples/local/ is empty. Run ./samples/fetch.sh first." >&2
    exit 1
fi

mkdir -p samples/reference
for f in "${files[@]}"; do
    stem=$(basename "$f")
    stem=${stem%.*}
    echo "== $stem"
    python -m ocrpipe.cli "$f" --out "samples/reference/$stem"
done
