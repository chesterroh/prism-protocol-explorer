# PRISM Protocol Explorer

Local-first evidence extraction for private lab-procedure videos.

This repository contains a workshop prototype for turning a lab video into:

- sampled-frame manifests;
- beginner-friendly equipment/tooltips;
- timestamped visual observations;
- bounding-box overlays in a private local viewer;
- visible text / numeric readout tables;
- frame-to-frame delta summaries;
- protocol-relevant event tables; and
- a draft, evidence-grounded protocol reconstruction.

The current implementation includes a `curated_c_yeast` analyzer for the PRISM workshop C-yeast clip. It is a reviewed, clip-specific baseline for demonstrating the pipeline while a generic VLM/OCR analyzer is improved.

## Submitted results

Public-safe intermediate experiment results are included in:

```text
results/c_yeast_curated/
```

That folder contains text-only JSON/CSV/Markdown outputs: observations, dense observations, deltas, device/tooltips, numeric readouts, protocol events, the pipeline summary, and a draft evidence reconstruction. It intentionally excludes all private video, audio, frames, crops, screenshots, thumbnails, contact sheets, and viewer assets.

## Privacy and publication rules

Do **not** commit or publish workshop videos, extracted frames, screenshots, crops, thumbnails, contact sheets, audio, or generated viewers that reproduce private media.

This repo is intended to publish code, methods, and text-only derived results. The `.gitignore` intentionally excludes local media/output folders such as `C-yeast.mov`, `frames_c/`, and `outputs_c/`.

## Requirements

- Python 3.9+
- `ffmpeg` and `ffprobe` on `PATH`
- Optional: `OPENAI_API_KEY` if using `--analyzer openai`

No required Python package dependencies are used for the local curated/manual pipeline.

## Quick start

Place your private video locally, then run:

```bash
scripts/run_protocol_explorer.sh C-yeast.mov outputs_c C-yeast
```

Or call the CLI directly:

```bash
python3 scripts/protocol_explorer.py run \
  --video C-yeast.mov \
  --out outputs_c \
  --video-id C-yeast \
  --dense \
  --dense-interval 3 \
  --analyze-dense \
  --analyzer curated_c_yeast
```

Validate the generated evidence bundle:

```bash
python3 scripts/protocol_explorer.py validate --out outputs_c
```

Open the private local viewer:

```bash
python3 -m http.server 8765 --bind 127.0.0.1 --directory outputs_c
```

Then visit:

```text
http://127.0.0.1:8765/viewer/index.html
```

## Useful commands

Search text-only local evidence:

```bash
python3 scripts/protocol_explorer.py ask \
  "what values appear on the cell density meter?" \
  --out outputs_c
```

Print the VLM prompt/schema:

```bash
python3 scripts/protocol_explorer.py prompt
```

Run optional OpenAI vision analysis:

```bash
OPENAI_API_KEY=... python3 scripts/protocol_explorer.py run \
  --video C-yeast.mov \
  --out outputs_c_openai \
  --video-id C-yeast \
  --analyzer openai
```

Dense VLM analysis can be expensive. Use `--dense --analyze-dense` only when you are ready for the extra API calls.

## Current C-yeast evidence baseline

The curated C-yeast analyzer currently validates the following visible cell-density-meter values:

- `01:20` — `0.00`
- `01:30` — `0.00`
- `01:42` / `01:45` — dense-frame corroboration of `0.00`
- `02:10` — `0.37`
- `02:12` / `02:15` — dense-frame corroboration of `0.37`
- `02:20` — `0.60`
- `02:21` — dense-frame corroboration of `0.60`

These are visible instrument readouts from video evidence. They do not by themselves prove sample identity or constitute a validated wet-lab protocol.

## Repository layout

```text
scripts/protocol_explorer.py      Main CLI pipeline
scripts/export_public_results.py  Sanitizer for public-safe text result export
scripts/run_protocol_explorer.sh  One-command local C-yeast run
scripts/extract_keyframes.sh      Optional private keyframe extraction helper
results/c_yeast_curated/          Public-safe submitted intermediate results
PROTOCOL_EXPLORER.md              Detailed pipeline notes
docs/PUBLISHING.md                Public-release checklist
```
