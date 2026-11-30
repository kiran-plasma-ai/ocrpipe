#!/usr/bin/env bash
# Fetch the public-domain sample documents into samples/local/.
#
# The scans are not distributed with this repository. This script downloads
# the source files and extracts the referenced page ranges with Poppler.
# Source and license details are in samples/ATTRIBUTION.md.
set -euo pipefail
cd "$(dirname "$0")"

DEST=local
mkdir -p "$DEST"

for tool in curl pdfseparate pdfunite; do
    if ! command -v "$tool" >/dev/null 2>&1; then
        echo "error: $tool is required (install poppler-utils and curl)" >&2
        exit 1
    fi
done

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

download() {
    local url=$1 out=$2
    echo "downloading $out"
    curl -fL --retry 3 --retry-delay 2 -o "$out" "$url"
}

# Philologiai Közlöny 2 (1872), printed pages 17-19 = PDF pages 30-32.
download "https://archive.org/download/Philologiai_Kozlony_2_1872/PhK_2_1872.pdf" "$tmp/phk.pdf"
pdfseparate -f 30 -l 32 "$tmp/phk.pdf" "$tmp/phk-%d.pdf"
pdfunite "$tmp"/phk-*.pdf "$DEST/hu_1872_philologiai_kozlony_pp17-19.pdf"

# Vári Rezső, A classica-philologia encyclopaediája (1906),
# printed pages XIII-XV = PDF pages 20-22.
download "https://archive.org/download/Vari_A_classica-philologia_1906/Vari_A_classica-philologia_encyclopaediaja_1906.pdf" "$tmp/vari.pdf"
pdfseparate -f 20 -l 22 "$tmp/vari.pdf" "$tmp/vari-%d.pdf"
pdfunite "$tmp"/vari-*.pdf "$DEST/hu_1906_vari_classica_philologia_pp13-15.pdf"

# Kőszénbánya és Téglagyár Társulat brochure, c. 1900, PDF pages 1-2.
download "https://archive.org/download/koszenbanya-1900-a/Koszenbanya%201900A.pdf" "$tmp/koszenbanya.pdf"
pdfseparate -f 1 -l 2 "$tmp/koszenbanya.pdf" "$tmp/koszenbanya-%d.pdf"
pdfunite "$tmp"/koszenbanya-*.pdf "$DEST/hu_1900_koszenbanya_cover.pdf"

# Ady Endre membership form, page 1 (1907).
download "https://upload.wikimedia.org/wikipedia/commons/1/1b/Ady_Endre_felv%C3%A9teli_k%C3%A9relme_a_szabadk%C5%91m%C5%B1vess%C3%A9gbe%2C_1._oldal.jpg" \
    "$DEST/hu_1907_ady_endre_form.jpg"

echo
ls -lh "$DEST"
echo
echo "Try the clean print sample:"
echo "  python -m ocrpipe.cli samples/local/hu_1906_vari_classica_philologia_pp13-15.pdf --out out/sample"
