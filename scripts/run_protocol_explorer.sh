#!/usr/bin/env bash
set -euo pipefail

video="${1:-C-yeast.mov}"
out="${2:-outputs_c}"
video_id="${3:-C-yeast}"

python3 scripts/protocol_explorer.py run \
  --video "$video" \
  --out "$out" \
  --video-id "$video_id" \
  --dense \
  --dense-interval 3 \
  --analyze-dense \
  --analyzer curated_c_yeast

python3 scripts/protocol_explorer.py validate --out "$out"

echo
echo "Open the private viewer:"
echo "  $out/viewer/index.html"
