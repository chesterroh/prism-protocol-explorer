#!/usr/bin/env python3
"""Export public-safe text results from a private Protocol Explorer run.

The generated workshop output directory contains private media-adjacent data:
frame paths, viewer image paths, local filesystem paths, and an HTML viewer that
references extracted frames. This script copies only text/JSON/CSV/Markdown
results and strips fields that could point to private visual artifacts.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence


DROP_KEYS = {
    "frame_path_private",
    "viewer_image_path",
    "first_seen_frame",
    "evidence_refs",
    "viewer",
    "video",
    "out_dir",
}


JSON_FILES = [
    "pipeline_summary.json",
    "orientation_observations.json",
    "dense_observations.json",
    "combined_observations.json",
    "device_tooltips.json",
    "frame_deltas.json",
    "dense_frame_deltas.json",
]

CSV_FILES = [
    "numeric_readouts.csv",
    "protocol_events.csv",
]

MARKDOWN_FILES = [
    ("draft_protocol.md", "draft_protocol.md"),
]


def sanitize(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: sanitize(item) for key, item in value.items() if key not in DROP_KEYS}
    if isinstance(value, list):
        return [sanitize(item) for item in value]
    return value


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def export_json_files(input_dir: Path, output_dir: Path) -> List[str]:
    exported: List[str] = []
    for name in JSON_FILES:
        src = input_dir / name
        if not src.exists():
            continue
        write_json(output_dir / name, sanitize(read_json(src)))
        exported.append(name)
    return exported


def export_csv_files(input_dir: Path, output_dir: Path) -> List[str]:
    exported: List[str] = []
    for name in CSV_FILES:
        src = input_dir / name
        if not src.exists():
            continue
        with src.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            fieldnames = [field for field in (reader.fieldnames or []) if field not in DROP_KEYS]
            rows = [{key: row.get(key, "") for key in fieldnames} for row in reader]
        dst = output_dir / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        with dst.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        exported.append(name)
    return exported


def export_markdown_files(input_dir: Path, output_dir: Path) -> List[str]:
    exported: List[str] = []
    for src_name, dst_name in MARKDOWN_FILES:
        src = input_dir / src_name
        if src.exists():
            shutil.copyfile(src, output_dir / dst_name)
            exported.append(dst_name)
    return exported


def write_readme(output_dir: Path, exported: Sequence[str]) -> None:
    summary = {}
    summary_path = output_dir / "pipeline_summary.json"
    if summary_path.exists():
        summary = read_json(summary_path)
    readme = f"""# Public-safe C-yeast intermediate results

This directory contains text-only intermediate results exported from the local
Protocol Explorer run.

No video clips, audio, extracted frames, crops, screenshots, thumbnails, contact
sheets, or local viewer assets are included.

## Run summary

- Analyzer: `{summary.get("analyzer", "unknown")}`
- Orientation observations: `{summary.get("orientation_frames", "unknown")}`
- Dense observations: `{summary.get("dense_observations", "unknown")}`
- Numeric readouts: `{summary.get("numeric_readouts", "unknown")}`
- Protocol events: `{summary.get("protocol_events", "unknown")}`

## Included files

{chr(10).join(f"- `{name}`" for name in exported)}

## Interpretation limits

These files document visible evidence from a private workshop video. They do not
include sample identities unless visually supported, and they are not a validated
wet-lab protocol.
"""
    (output_dir / "README.md").write_text(readme, encoding="utf-8")


def assert_no_private_markers(output_dir: Path) -> None:
    forbidden = [
        "/Users/",
        "frame_path_private",
        "viewer_image_path",
        "first_seen_frame",
        "evidence_refs",
        "explorer_frames/",
        "<img",
        "data:image",
        ".jpg",
        ".jpeg",
        ".png",
        ".mov",
        ".mp4",
        ".wav",
    ]
    offenders: List[str] = []
    for path in output_dir.rglob("*"):
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        for marker in forbidden:
            if marker in text:
                offenders.append(f"{path}: contains {marker}")
    if offenders:
        raise SystemExit("Private media/path markers found:\n" + "\n".join(offenders))


def main() -> None:
    parser = argparse.ArgumentParser(description="Export public-safe Protocol Explorer text results")
    parser.add_argument("--input", default="outputs_c", help="Private local output directory")
    parser.add_argument("--output", default="results/c_yeast_curated", help="Public-safe results directory")
    args = parser.parse_args()

    input_dir = Path(args.input)
    output_dir = Path(args.output)
    if not input_dir.exists():
        raise SystemExit(f"Input directory does not exist: {input_dir}")
    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    exported = []
    exported.extend(export_json_files(input_dir, output_dir))
    exported.extend(export_csv_files(input_dir, output_dir))
    exported.extend(export_markdown_files(input_dir, output_dir))
    write_readme(output_dir, exported)
    assert_no_private_markers(output_dir)

    print(json.dumps({"output": str(output_dir), "files": exported + ["README.md"]}, indent=2))


if __name__ == "__main__":
    main()
