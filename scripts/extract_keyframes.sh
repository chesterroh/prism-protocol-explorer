#!/usr/bin/env bash
set -euo pipefail
video="${1:-C-yeast.mov}"
outdir="${2:-frames_c/keyframes_c}"
mkdir -p "$outdir"
# Usage examples:
#   scripts/extract_keyframes.sh C-yeast.mov frames_c/keyframes_c 00:01:05 00:01:07
#   scripts/extract_keyframes.sh C-yeast.mov frames_c/keyframes_c 65 67
start="${3:-0}"
end="${4:-10}"
ffmpeg -hide_banner -loglevel error -ss "$start" -to "$end" -i "$video" -vf "fps=2,scale=1280:-1" -q:v 2 "$outdir/key_%04d.jpg"
echo "Wrote keyframes to $outdir"
