# Protocol Explorer

Local-first prototype for turning a private lab video into beginner-friendly, evidence-grounded protocol exploration artifacts.

## What it does

Given a video such as `C-yeast.mov`, the pipeline:

1. samples orientation frames every 10 seconds;
2. optionally samples dense frames every 3 seconds;
3. creates structured observations with equipment/tooltips, bounding boxes, visible text, numeric readouts, interactions, and confidence labels;
4. computes frame-to-frame delta descriptions;
5. writes CSV/JSON evidence tables;
6. builds a private static HTML viewer with bounding-box tooltips and local evidence search;
7. creates a draft protocol reconstruction that cites timestamped evidence and flags uncertainty.

## Privacy rule

Workshop media and extracted frames are private. Do not publish the sampled frames, screenshots, thumbnails, viewer folder, or anything that enables access to those media artifacts without data-owner approval.

Public-safe outputs are code, methods, text-only observations, and derived tables that do not include or reproduce frames.

## Run

```bash
scripts/run_protocol_explorer.sh C-yeast.mov outputs_c C-yeast
```

Or directly:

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

Validate:

```bash
python3 scripts/protocol_explorer.py validate --out outputs_c
```

Open the private viewer:

```text
outputs_c/viewer/index.html
```

Search the extracted evidence locally:

```bash
python3 scripts/protocol_explorer.py ask "what OD value appears on the device?" --out outputs_c
```

Export public-safe text-only results for repo submission:

```bash
python3 scripts/export_public_results.py \
  --input outputs_c \
  --output results/c_yeast_curated
```

## Important outputs

- `outputs_c/orientation_observations.json`
- `outputs_c/device_tooltips.json`
- `outputs_c/frame_deltas.json`
- `outputs_c/dense_observations.json`
- `outputs_c/dense_frame_deltas.json`
- `outputs_c/numeric_readouts.csv`
- `outputs_c/protocol_events.csv`
- `outputs_c/draft_protocol.md`
- `outputs_c/viewer/index.html`
- `outputs_c/vlm_prompts.jsonl`

For public submission, use the sanitized copies under `results/c_yeast_curated/`.
Those files remove local frame paths and exclude all video/frame/viewer assets.

## Analyzer modes

### `curated_c_yeast`

Default for this C-yeast workshop run. It records timestamp-specific observations that were visually reviewed from the sampled frames, including corrected bounding boxes and confirmed meter readouts (`0.00`, `0.37`, `0.60`). It is still clip-specific evidence documentation, not a generic detector and not a validated wet-lab protocol.

### `manual_seed`

Legacy scaffold mode. It creates conservative evidence-shaped placeholder observations for `C-yeast.mov` without requiring an API key. Do not use it for final results.

### `openai`

Optional VLM mode:

```bash
OPENAI_API_KEY=... python3 scripts/protocol_explorer.py run \
  --video C-yeast.mov \
  --out outputs_c_openai \
  --video-id C-yeast \
  --analyzer openai
```

Dense VLM analysis can be expensive. Use `--dense --analyze-dense` only when you are ready to spend tokens.

## Next build step

Compare the curated C-yeast evidence against a real VLM/OCR pass, then add object continuity across dense frames before investing in a polished UX.
