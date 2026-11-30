#!/usr/bin/env bash
# Download the default OCR model (Surya OCR 2.5 GGUF, Q8_0) into models/surya.
#
# The weights are not distributed with this repository. They are published by
# Datalab under the OpenRAIL license:
#   https://huggingface.co/datalab-to/surya-ocr-2.5-gguf
set -euo pipefail
cd "$(dirname "$0")/.."

DEST=${SURYA_MODEL_DIR:-models/surya}
BASE=https://huggingface.co/datalab-to/surya-ocr-2.5-gguf/resolve/main
FILES=(surya-2.5-Q8_0.gguf surya-2.5-mmproj.gguf)

mkdir -p "$DEST"
for name in "${FILES[@]}"; do
    if [[ -s "$DEST/$name" ]]; then
        echo "have $DEST/$name"
        continue
    fi
    echo "downloading $name"
    curl -fL --retry 3 --retry-delay 2 -o "$DEST/$name.part" "$BASE/$name"
    if [[ "$(head -c 4 "$DEST/$name.part")" != "GGUF" ]]; then
        echo "error: $name is not a GGUF file (check the license or the URL)" >&2
        rm -f "$DEST/$name.part"
        exit 1
    fi
    mv "$DEST/$name.part" "$DEST/$name"
done

echo
ls -lh "$DEST"
echo
echo "Model ready. Start the server with:"
echo "  ./scripts/serve-surya.sh"
echo "License: https://huggingface.co/datalab-to/surya-ocr-2.5-gguf (OpenRAIL)"
