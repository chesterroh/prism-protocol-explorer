# Publishing checklist

Use this checklist before pushing or sharing the repository.

## Must not be published

- Workshop videos or audio (`*.mov`, `*.mp4`, `*.wav`, etc.)
- Extracted frames, crops, screenshots, thumbnails, contact sheets, or local viewers
- Output folders that include frame paths or reproduced media (`frames*/`, `outputs*/`)
- API keys, `.env` files, or private local paths that reveal sensitive locations

## Public-safe by default

- Source code
- CLI commands and methods
- Text-only derived observations/results that do not include or reproduce frames
- Documentation explaining limitations and uncertainty

The committed `results/c_yeast_curated/` bundle was exported with
`scripts/export_public_results.py`, which strips local paths and private media
references before publication.

## Recommended pre-push checks

```bash
git status --short --ignored
python3 -m py_compile scripts/protocol_explorer.py
python3 scripts/protocol_explorer.py --help
python3 scripts/protocol_explorer.py run --help
```

If any private media/output appears under staged files, unstage it immediately:

```bash
git restore --staged <path>
```

## Data-use note

The PRISM workshop videos and extracted visual artifacts are private workshop materials. Keep local generated media private unless you have explicit written approval from the data owner.
