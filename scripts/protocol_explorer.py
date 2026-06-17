#!/usr/bin/env python3
"""
Local-first protocol explorer pipeline.

This script intentionally keeps the first prototype dependency-light:
- ffmpeg/ffprobe do video sampling and metadata extraction.
- Python stdlib writes JSON/CSV/Markdown/HTML artifacts.
- A curated_c_yeast analyzer creates reviewed, timestamp-specific baseline
  annotations for the workshop C-yeast clip.
- A manual_seed analyzer remains available only as placeholder scaffolding.
- An optional OpenAI Responses API analyzer can be enabled with --analyzer openai.

The workshop videos and extracted frames are private artifacts. Do not publish the
viewer directory or sampled frames without explicit data-owner approval.
"""

from __future__ import annotations

import argparse
import base64
import csv
import json
import math
import mimetypes
import os
import re
import shutil
import subprocess
import sys
import textwrap
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


DEFAULT_VIDEO_ID = "C-yeast"
DEFAULT_MODEL = os.environ.get("PROTOCOL_EXPLORER_MODEL", "gpt-5.5")


class PipelineError(RuntimeError):
    """Raised for user-fixable pipeline failures."""


@dataclass(frozen=True)
class VideoInfo:
    duration: float
    width: int
    height: int
    fps: Optional[float]


def run_command(cmd: Sequence[str], *, capture: bool = True) -> str:
    try:
        result = subprocess.run(
            list(cmd),
            check=True,
            text=True,
            stdout=subprocess.PIPE if capture else None,
            stderr=subprocess.PIPE if capture else None,
        )
    except FileNotFoundError as exc:
        raise PipelineError(f"Missing executable: {cmd[0]}") from exc
    except subprocess.CalledProcessError as exc:
        stderr = exc.stderr or ""
        stdout = exc.stdout or ""
        details = (stderr or stdout).strip()
        raise PipelineError(f"Command failed: {' '.join(cmd)}\n{details}") from exc
    return result.stdout if capture else ""


def ensure_tools() -> None:
    for tool in ("ffmpeg", "ffprobe"):
        if not shutil.which(tool):
            raise PipelineError(f"{tool} is required but was not found in PATH")


def ffprobe_video(video: Path) -> VideoInfo:
    raw = run_command(
        [
            "ffprobe",
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            str(video),
        ]
    )
    data = json.loads(raw)
    duration = float(data.get("format", {}).get("duration") or 0.0)
    video_stream = next((s for s in data.get("streams", []) if s.get("codec_type") == "video"), None)
    if not video_stream:
        raise PipelineError(f"No video stream found in {video}")
    width = int(video_stream.get("width") or 0)
    height = int(video_stream.get("height") or 0)
    fps = parse_fps(video_stream.get("avg_frame_rate") or video_stream.get("r_frame_rate"))
    return VideoInfo(duration=duration, width=width, height=height, fps=fps)


def parse_fps(value: Optional[str]) -> Optional[float]:
    if not value or value == "0/0":
        return None
    if "/" in value:
        numerator, denominator = value.split("/", 1)
        denominator_float = float(denominator)
        if denominator_float == 0:
            return None
        return float(numerator) / denominator_float
    return float(value)


def format_timestamp(seconds: float) -> str:
    seconds = max(0.0, float(seconds))
    total = int(round(seconds))
    minutes = total // 60
    secs = total % 60
    return f"{minutes:02d}:{secs:02d}"


def timestamp_for_filename(seconds: float) -> str:
    return f"{seconds:06.2f}".replace(".", "p")


def sample_timestamps(duration: float, interval: float) -> List[float]:
    if interval <= 0:
        raise PipelineError("Sampling interval must be positive")
    if duration <= 0:
        return [0.0]
    count = int(math.floor(duration / interval))
    timestamps = [round(i * interval, 2) for i in range(count + 1)]
    # Avoid trying to sample beyond the last decodable frame.
    return [min(t, max(0.0, duration - 0.05)) for t in timestamps]


def extract_frame(video: Path, timestamp: float, out_path: Path, width: int = 1280) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    run_command(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-ss",
            f"{timestamp:.2f}",
            "-i",
            str(video),
            "-frames:v",
            "1",
            "-vf",
            f"scale={width}:-2",
            "-q:v",
            "2",
            "-y",
            str(out_path),
        ]
    )


def sample_frames(video: Path, out_dir: Path, interval: float, video_id: str, pass_name: str) -> List[Dict[str, Any]]:
    info = ffprobe_video(video)
    frames_dir = out_dir / "explorer_frames" / pass_name
    frames_dir.mkdir(parents=True, exist_ok=True)
    manifest: List[Dict[str, Any]] = []
    for index, ts in enumerate(sample_timestamps(info.duration, interval)):
        filename = f"{video_id}_{pass_name}_{index:04d}_t{timestamp_for_filename(ts)}.jpg"
        path = frames_dir / filename
        extract_frame(video, ts, path)
        manifest.append(
            {
                "video_id": video_id,
                "pass": pass_name,
                "frame_index": index,
                "timestamp_seconds": ts,
                "timestamp": format_timestamp(ts),
                "frame_path": str(path),
                "frame_path_private": str(path.resolve()),
                "viewer_image_path": f"../explorer_frames/{pass_name}/{filename}",
                "source_video_private": str(video.resolve()),
                "source_width": info.width,
                "source_height": info.height,
                "source_duration_seconds": round(info.duration, 3),
            }
        )
    return manifest


def write_manifest_csv(manifest: Sequence[Dict[str, Any]], path: Path) -> None:
    if not manifest:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "video_id",
        "pass",
        "frame_index",
        "timestamp_seconds",
        "timestamp",
        "frame_path",
        "source_video_private",
        "source_width",
        "source_height",
        "source_duration_seconds",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in manifest:
            writer.writerow({key: row.get(key, "") for key in fieldnames})


def slugify(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")


def bbox(x1: float, y1: float, x2: float, y2: float) -> List[float]:
    return [round(x1, 4), round(y1, 4), round(x2, 4), round(y2, 4)]


TOOLTIPS: Dict[str, str] = {
    "cell density meter / spectrophotometer": (
        "An optical instrument used to estimate how cloudy a liquid culture is. "
        "In yeast work, a visible OD or density value can indicate culture growth or sample concentration."
    ),
    "cuvette": (
        "A small clear rectangular tube placed in a spectrophotometer or density meter. "
        "It holds the liquid sample while the instrument reads optical density."
    ),
    "micropipette": (
        "A handheld adjustable liquid-transfer tool. Pipette settings and tip placement matter because they determine volume and sample identity."
    ),
    "pipette tip": (
        "A disposable plastic tip attached to a micropipette. Tip changes can indicate separation between samples or reagents."
    ),
    "pipette tip box": (
        "A lidded box of disposable pipette tips. Seeing a pipette near the box often marks setup for a liquid-transfer step."
    ),
    "cuvette rack": (
        "A rack that holds cuvettes upright. Position/order can encode which sample is being measured."
    ),
    "ice bucket": (
        "A container for keeping samples or reagents cold. Cold handling can matter for cell viability or reaction timing."
    ),
    "tube rack": (
        "A rack that organizes microcentrifuge tubes or culture tubes. Tube position and labels help track sample continuity."
    ),
    "flask or reagent bottle": (
        "A container for liquid culture, media, or reagent. Labels, volume marks, and liquid appearance can provide protocol details."
    ),
    "tablet protocol screen": (
        "A tablet displaying notes or instructions. It may contain human-readable protocol text, timers, or labels useful for OCR extraction."
    ),
    "timer/calculator": (
        "A small bench device that may be used for timing or calculations. Visible numbers should be captured but not over-interpreted."
    ),
    "sticky note": (
        "A temporary handwritten note. In this clip it appears to be used for recording instrument readouts, but exact text should be treated carefully."
    ),
    "gloved hand": (
        "A gloved hand manipulating lab objects. Hand-object interactions are often the best visual signal for protocol steps."
    ),
    "unknown bench device": (
        "A visible lab device whose identity is uncertain from the sampled frame. Keep it labeled as unknown until a clearer frame confirms it."
    ),
}


def make_object(
    label: str,
    object_id: str,
    box: List[float],
    *,
    confidence: str = "medium",
    identity_status: str = "inferred",
    evidence_text: str = "",
    validity_status: str = "placeholder",
    bbox_source: str = "manual_seed",
) -> Dict[str, Any]:
    return {
        "object_id": object_id,
        "label": label,
        "bbox": box,
        "tooltip_explanation": TOOLTIPS.get(label, TOOLTIPS["unknown bench device"]),
        "evidence_text": evidence_text or f"Visible object consistent with {label}.",
        "confidence": confidence,
        "identity_status": identity_status,
        "validity_status": validity_status,
        "bbox_source": bbox_source,
    }


def manual_seed_observation(frame: Dict[str, Any]) -> Dict[str, Any]:
    """Evidence-shaped starter observations for the C-yeast workshop clip.

    These are intentionally conservative. They are not a substitute for a VLM/OCR
    pass; they bootstrap the viewer and data model when no API key is available.
    """

    t = float(frame["timestamp_seconds"])
    timestamp = frame["timestamp"]
    objects: List[Dict[str, Any]] = []
    visible_text: List[Dict[str, Any]] = []
    numeric_readouts: List[Dict[str, Any]] = []
    interactions: List[Dict[str, Any]] = []
    scene_summary = "First-person bench view of a laboratory procedure with instruments, racks, liquid containers, and a tablet/protocol screen."
    likely_context = "Yeast transformation / culture-handling workflow context from file name and workshop prompt; exact step should be verified from evidence."
    confidence = "low"

    # Common bench objects seen across the clip.
    objects.extend(
        [
            make_object(
                "tablet protocol screen",
                "tablet_protocol_screen",
                bbox(0.56, 0.05, 0.98, 0.48),
                confidence="medium",
                identity_status="observed",
                evidence_text="Bright rectangular screen with protocol-like text appears on the right side of many frames.",
            ),
            make_object(
                "ice bucket",
                "ice_bucket",
                bbox(0.26, 0.40, 0.52, 0.86),
                confidence="medium",
                identity_status="observed",
                evidence_text="White insulated bucket/cooler on the bench.",
            ),
        ]
    )

    if t < 35:
        scene_summary = (
            "Bench orientation view: instrument area, tablet/protocol screen, ice bucket, racks, "
            "and liquid-handling supplies are visible, but no clear protocol action is captured at this sampling point."
        )
        objects.extend(
            [
                make_object(
                    "unknown bench device",
                    "left_bench_device",
                    bbox(0.02, 0.02, 0.32, 0.34),
                    confidence="low",
                    identity_status="unknown",
                    evidence_text="Large device visible on the left; sampled frame is not enough to identify it reliably.",
                ),
                make_object(
                    "tube rack",
                    "tube_rack",
                    bbox(0.33, 0.58, 0.55, 0.91),
                    confidence="medium",
                    identity_status="inferred",
                    evidence_text="Rack-like object holding small labware near the center of the bench.",
                ),
            ]
        )
        confidence = "low"

    elif 35 <= t < 50:
        scene_summary = (
            "Active liquid-handling segment: a gloved hand and micropipette/cuvette setup are visible near a green rack, "
            "suggesting sample preparation for an optical density or cell-density read."
        )
        objects.extend(
            [
                make_object(
                    "micropipette",
                    "micropipette",
                    bbox(0.35, 0.18, 0.62, 0.54),
                    confidence="medium",
                    identity_status="observed",
                    evidence_text="Handheld pipette-shaped tool is positioned over/near a cuvette.",
                ),
                make_object(
                    "cuvette",
                    "cuvette_in_hand",
                    bbox(0.42, 0.38, 0.52, 0.70),
                    confidence="medium",
                    identity_status="observed",
                    evidence_text="Clear rectangular vessel held during pipetting.",
                ),
                make_object(
                    "cuvette rack",
                    "green_cuvette_rack",
                    bbox(0.47, 0.58, 0.66, 0.86),
                    confidence="medium",
                    identity_status="observed",
                    evidence_text="Green rack holding cuvette-like vessels.",
                ),
                make_object(
                    "gloved hand",
                    "gloved_hand",
                    bbox(0.24, 0.28, 0.52, 0.76),
                    confidence="medium",
                    identity_status="observed",
                    evidence_text="Gloved hand holds labware while liquid-handling occurs.",
                ),
            ]
        )
        interactions.append(
            {
                "interaction_id": f"pipetting_cuvette_{int(t)}",
                "description": "Gloved hand appears to manipulate a cuvette while a micropipette dispenses or transfers liquid.",
                "objects_involved": ["micropipette", "cuvette_in_hand", "green_cuvette_rack"],
                "protocol_relevance": "Potential sample preparation immediately before a density/OD measurement.",
                "confidence": "medium",
            }
        )
        visible_text.append(
            {
                "text": "McClure Lab",
                "source": "ice bucket label",
                "bbox": bbox(0.26, 0.48, 0.47, 0.64),
                "confidence": "low",
                "notes": "Label-like text appears on bucket in nearby frames; verify with OCR/crop.",
            }
        )
        confidence = "medium"

    elif 50 <= t < 68:
        scene_summary = (
            "Liquid-handling continues around flasks or bottles. A pipette/hand appears near an open or foil-covered container, "
            "which may indicate addition or transfer of liquid."
        )
        objects.extend(
            [
                make_object(
                    "micropipette",
                    "micropipette",
                    bbox(0.31, 0.15, 0.57, 0.49),
                    confidence="medium",
                    identity_status="observed",
                    evidence_text="Pipette-shaped tool near a flask/bottle opening.",
                ),
                make_object(
                    "flask or reagent bottle",
                    "flask_or_bottle_1",
                    bbox(0.16, 0.44, 0.38, 0.89),
                    confidence="medium",
                    identity_status="observed",
                    evidence_text="Bottle/flask with liquid or label is visible on the bench.",
                ),
                make_object(
                    "flask or reagent bottle",
                    "flask_or_bottle_2",
                    bbox(0.38, 0.43, 0.56, 0.86),
                    confidence="medium",
                    identity_status="observed",
                    evidence_text="Second bottle/flask or foil-covered container near the pipette.",
                ),
                make_object(
                    "timer/calculator",
                    "timer_calculator",
                    bbox(0.62, 0.60, 0.82, 0.86),
                    confidence="low",
                    identity_status="inferred",
                    evidence_text="Small rectangular device with display/buttons; exact use unclear.",
                ),
            ]
        )
        interactions.append(
            {
                "interaction_id": f"pipetting_flask_{int(t)}",
                "description": "Pipette/hand is positioned near a flask or bottle opening, consistent with a liquid transfer.",
                "objects_involved": ["micropipette", "flask_or_bottle_2"],
                "protocol_relevance": "Potential reagent/sample addition. Volume and identity are not readable from this sampled frame.",
                "confidence": "low",
            }
        )
        confidence = "medium"

    elif 68 <= t < 100:
        scene_summary = (
            "Instrument-readout segment: a small optical density/cell-density style device is visible on the bench, "
            "with a display that appears to show a zero-like value in sampled frames."
        )
        objects.extend(
            [
                make_object(
                    "cell density meter / spectrophotometer",
                    "ultrospec_cell_density_meter",
                    bbox(0.48, 0.34, 0.82, 0.79),
                    confidence="medium",
                    identity_status="inferred",
                    evidence_text="Small white instrument resembles an Ultrospec/cell-density meter in nearby frames.",
                ),
                make_object(
                    "cuvette",
                    "cuvette_near_meter",
                    bbox(0.44, 0.42, 0.53, 0.74),
                    confidence="low",
                    identity_status="inferred",
                    evidence_text="Clear vessel near the optical device; verify in dense frames.",
                ),
            ]
        )
        # Manual readout is based on prior crop inspection from nearby frames.
        if 70 <= t <= 92:
            numeric_readouts.append(
                {
                    "value": "0.00",
                    "unit": "",
                    "source": "instrument display",
                    "bbox": bbox(0.57, 0.48, 0.74, 0.59),
                    "confidence": "medium",
                    "notes": "Display appears zeroed/blanked in this segment; verify with high-resolution crop/OCR.",
                }
            )
            visible_text.append(
                {
                    "text": "0.00",
                    "source": "instrument display",
                    "bbox": bbox(0.57, 0.48, 0.74, 0.59),
                    "confidence": "medium",
                    "notes": "Likely numeric readout on optical density/cell-density meter.",
                }
            )
            interactions.append(
                {
                    "interaction_id": f"instrument_readout_{int(t)}",
                    "description": "Instrument display is visible and appears to show 0.00.",
                    "objects_involved": ["ultrospec_cell_density_meter"],
                    "protocol_relevance": "Likely blanking/zeroing or a recorded density/OD value; sample identity is not confirmed.",
                    "confidence": "medium",
                }
            )
        confidence = "medium"

    else:
        scene_summary = (
            "Later bench view with the same laboratory objects; sampled frame does not show enough detail for a new confirmed protocol step."
        )
        objects.extend(
            [
                make_object(
                    "cell density meter / spectrophotometer",
                    "ultrospec_cell_density_meter",
                    bbox(0.48, 0.34, 0.82, 0.79),
                    confidence="low",
                    identity_status="inferred",
                    evidence_text="Optical device may still be visible, but the sampled frame should be reviewed before making a step claim.",
                ),
                make_object(
                    "flask or reagent bottle",
                    "flask_or_bottle_1",
                    bbox(0.15, 0.43, 0.39, 0.90),
                    confidence="low",
                    identity_status="observed",
                    evidence_text="Bottle/flask remains visible on bench.",
                ),
            ]
        )
        confidence = "low"

    return {
        "video_id": frame["video_id"],
        "pass": frame["pass"],
        "frame_index": frame["frame_index"],
        "timestamp_seconds": frame["timestamp_seconds"],
        "timestamp": timestamp,
        "frame_path_private": frame["frame_path_private"],
        "viewer_image_path": frame["viewer_image_path"],
        "source_analyzer": "manual_seed",
        "scene_summary": scene_summary,
        "likely_context": likely_context,
        "detected_objects": objects,
        "visible_text": visible_text,
        "numeric_readouts": numeric_readouts,
        "interactions": interactions,
        "confidence": confidence,
        "uncertainty_notes": [
            "Manual seed observations are conservative scaffolding. Run a VLM/OCR pass before treating them as final.",
            "Bounding boxes are approximate and meant for tooltip exploration, not measurement.",
        ],
    }


def curated_object(
    label: str,
    object_id: str,
    box: List[float],
    *,
    confidence: str = "high",
    identity_status: str = "observed",
    evidence_text: str = "",
) -> Dict[str, Any]:
    return make_object(
        label,
        object_id,
        box,
        confidence=confidence,
        identity_status=identity_status,
        evidence_text=evidence_text,
        validity_status="agent_reviewed",
        bbox_source="curated_visual_review",
    )


def curated_readout(
    value: str,
    box: List[float],
    *,
    confidence: str = "high",
    notes: str = "",
    source: str = "cell density meter display",
) -> Dict[str, Any]:
    return {
        "value": value,
        "unit": "",
        "source": source,
        "bbox": box,
        "confidence": confidence,
        "notes": notes,
        "validity_status": "agent_reviewed",
        "evidence_source": "curated_visual_review",
    }


def curated_text(
    text: str,
    source: str,
    box: List[float],
    *,
    confidence: str = "high",
    notes: str = "",
) -> Dict[str, Any]:
    return {
        "text": text,
        "source": source,
        "bbox": box,
        "confidence": confidence,
        "notes": notes,
        "validity_status": "agent_reviewed",
        "evidence_source": "curated_visual_review",
    }


def curated_interaction(
    interaction_id: str,
    description: str,
    objects: Sequence[str],
    relevance: str,
    *,
    confidence: str = "high",
) -> Dict[str, Any]:
    return {
        "interaction_id": interaction_id,
        "description": description,
        "objects_involved": list(objects),
        "protocol_relevance": relevance,
        "confidence": confidence,
        "validity_status": "agent_reviewed",
        "evidence_source": "curated_visual_review",
    }


def add_cell_density_meter(objects: List[Dict[str, Any]], box: List[float], *, confidence: str = "high") -> None:
    objects.append(
        curated_object(
            "cell density meter / spectrophotometer",
            "ultrospec_10_cell_density_meter",
            box,
            confidence=confidence,
            evidence_text="White bench instrument labeled McClure Lab / Ultrospec 10 Cell Density Meter is visible.",
        )
    )


def add_cuvette_rack(objects: List[Dict[str, Any]], box: List[float], *, confidence: str = "high") -> None:
    objects.append(
        curated_object(
            "cuvette rack",
            "green_cuvette_rack",
            box,
            confidence=confidence,
            evidence_text="Green rack holding multiple clear rectangular cuvettes.",
        )
    )


def add_ice_bucket(objects: List[Dict[str, Any]], box: List[float], *, confidence: str = "high") -> None:
    objects.append(
        curated_object(
            "ice bucket",
            "red_ice_bucket",
            box,
            confidence=confidence,
            evidence_text="Red ice bucket with visible ice and the handwritten label 'McClure Lab'.",
        )
    )


def add_tablet(objects: List[Dict[str, Any]], box: List[float], *, confidence: str = "medium") -> None:
    objects.append(
        curated_object(
            "tablet protocol screen",
            "tablet_protocol_screen",
            box,
            confidence=confidence,
            evidence_text="Tablet screen displays protocol-like text, though most text is overexposed or unreadable.",
        )
    )


def add_pipette(objects: List[Dict[str, Any]], box: List[float], *, confidence: str = "high") -> None:
    objects.append(
        curated_object(
            "micropipette",
            "black_micropipette",
            box,
            confidence=confidence,
            evidence_text="Handheld black/white micropipette is visible on the bench or in hand.",
        )
    )


def add_tip_box(objects: List[Dict[str, Any]], box: List[float], *, confidence: str = "high") -> None:
    objects.append(
        curated_object(
            "pipette tip box",
            "blue_pipette_tip_box",
            box,
            confidence=confidence,
            identity_status="observed",
            evidence_text="Open plastic tip box with blue rack and white pipette tips.",
        )
    )


def add_flasks(objects: List[Dict[str, Any]], left_box: Optional[List[float]] = None, right_box: Optional[List[float]] = None) -> None:
    if left_box:
        objects.append(
            curated_object(
                "flask or reagent bottle",
                "left_foil_capped_flask",
                left_box,
                confidence="high",
                evidence_text="Foil-capped flask/bottle containing amber/yellow liquid.",
            )
        )
    if right_box:
        objects.append(
            curated_object(
                "flask or reagent bottle",
                "right_foil_capped_flask",
                right_box,
                confidence="high",
                evidence_text="Foil-capped flask/bottle containing amber/yellow liquid.",
            )
        )


def curated_c_yeast_observation(frame: Dict[str, Any]) -> Dict[str, Any]:
    """Curated visual-review annotations for the C-yeast workshop clip.

    This is not a generic analyzer. It records facts reviewed from the sampled
    frames for this one video so the current page shows useful, non-placeholder
    results while the VLM/OCR analyzer is being improved.
    """

    t = int(round(float(frame["timestamp_seconds"])))
    pass_name = frame["pass"]
    timestamp = frame["timestamp"]
    objects: List[Dict[str, Any]] = []
    visible_text: List[Dict[str, Any]] = []
    numeric_readouts: List[Dict[str, Any]] = []
    interactions: List[Dict[str, Any]] = []
    summary = "Reviewed frame from C-yeast bench video; no protocol-critical visual change was confirmed at this timestamp."
    context = "Yeast/culture measurement workflow context; statements below are visual observations from sampled frames, not a validated wet-lab protocol."
    confidence = "medium"

    # Orientation frames drive the page. These boxes are timestamp-specific.
    if pass_name == "orientation":
        if t == 0:
            summary = "Bench overview: tablet protocol screen, red ice bucket, green cuvette rack with cuvettes, two foil-capped flasks, and an Ultrospec-style cell density meter are visible."
            add_tablet(objects, bbox(0.31, 0.31, 0.48, 0.76), confidence="medium")
            add_ice_bucket(objects, bbox(0.55, 0.34, 0.83, 0.66))
            add_cuvette_rack(objects, bbox(0.72, 0.71, 0.90, 0.82))
            add_flasks(objects, bbox(0.55, 0.72, 0.64, 0.92), bbox(0.65, 0.72, 0.73, 0.92))
            add_cell_density_meter(objects, bbox(0.86, 0.43, 1.00, 0.69), confidence="medium")
        elif t == 10:
            summary = "Bench overview is clearer: tablet, red ice bucket labeled McClure Lab, calculator/timer, two foil-capped flasks, cuvette rack, and cell density meter are visible."
            add_tablet(objects, bbox(0.20, 0.31, 0.38, 0.77), confidence="medium")
            add_ice_bucket(objects, bbox(0.46, 0.39, 0.80, 0.79))
            add_flasks(objects, bbox(0.43, 0.75, 0.52, 1.00), bbox(0.52, 0.75, 0.61, 1.00))
            add_cell_density_meter(objects, bbox(0.84, 0.61, 0.99, 0.92), confidence="high")
            add_cuvette_rack(objects, bbox(0.61, 0.91, 0.82, 1.00), confidence="medium")
        elif t == 20:
            summary = "Scientist holds two foil-capped flasks/bottles with amber liquid up to the camera; labels are present but not reliably readable."
            add_tablet(objects, bbox(0.22, 0.29, 0.38, 0.73), confidence="low")
            add_ice_bucket(objects, bbox(0.48, 0.43, 0.77, 0.81))
            add_flasks(objects, bbox(0.36, 0.39, 0.51, 0.82), bbox(0.53, 0.36, 0.68, 0.78))
            add_cell_density_meter(objects, bbox(0.84, 0.56, 0.99, 0.82), confidence="medium")
            interactions.append(
                curated_interaction(
                    "flasks_presented_to_camera",
                    "Two foil-capped flasks/bottles containing amber liquid are held up in front of the camera.",
                    ["left_foil_capped_flask", "right_foil_capped_flask"],
                    "Labels and liquid appearance may identify samples/media, but labels are not reliably readable in this frame.",
                    confidence="high",
                )
            )
        elif t == 30:
            summary = "Scientist holds a micropipette near an open pipette-tip box; cell density meter, ice bucket, cuvette rack, and flasks remain on the bench."
            add_ice_bucket(objects, bbox(0.07, 0.35, 0.43, 0.72))
            add_cell_density_meter(objects, bbox(0.53, 0.44, 0.66, 0.68), confidence="high")
            add_cuvette_rack(objects, bbox(0.27, 0.84, 0.51, 0.94))
            add_tip_box(objects, bbox(0.73, 0.54, 0.90, 0.86))
            add_pipette(objects, bbox(0.77, 0.36, 0.98, 0.84), confidence="medium")
            interactions.append(
                curated_interaction(
                    "pipette_near_tip_box",
                    "A micropipette is held near an open pipette-tip box.",
                    ["black_micropipette", "blue_pipette_tip_box"],
                    "Likely preparation for liquid transfer; no volume setting is readable.",
                    confidence="medium",
                )
            )
        elif t == 40:
            summary = "Micropipette tip is positioned at a cuvette held over the green cuvette rack; this appears to be sample transfer into or out of a cuvette."
            add_tablet(objects, bbox(0.00, 0.32, 0.08, 0.71), confidence="low")
            add_ice_bucket(objects, bbox(0.18, 0.22, 0.55, 0.62))
            add_cell_density_meter(objects, bbox(0.61, 0.31, 0.77, 0.58), confidence="high")
            add_cuvette_rack(objects, bbox(0.46, 0.60, 0.61, 0.70))
            add_pipette(objects, bbox(0.52, 0.06, 0.94, 0.59))
            objects.append(
                curated_object(
                    "cuvette",
                    "cuvette_in_hand",
                    bbox(0.48, 0.55, 0.54, 0.75),
                    evidence_text="Clear cuvette is held by gloved hand near the green rack.",
                )
            )
            objects.append(curated_object("gloved hand", "left_gloved_hand", bbox(0.25, 0.47, 0.54, 0.85), evidence_text="Black-gloved hand holds the cuvette."))
            visible_text.append(curated_text("McClure Lab", "red ice bucket label", bbox(0.27, 0.45, 0.47, 0.52), confidence="medium"))
            interactions.append(
                curated_interaction(
                    "pipette_tip_at_cuvette",
                    "Micropipette tip is positioned at the opening of a cuvette held over the cuvette rack.",
                    ["black_micropipette", "cuvette_in_hand", "green_cuvette_rack"],
                    "Visual evidence for cuvette/sample preparation before or during cell-density measurement.",
                    confidence="high",
                )
            )
        elif t == 50:
            summary = "Bench reset view: tablet, red ice bucket, flasks, green cuvette rack, cell density meter, tip box, and a pipette resting near the lower-right edge are visible."
            add_tablet(objects, bbox(0.08, 0.25, 0.27, 0.66), confidence="medium")
            add_ice_bucket(objects, bbox(0.34, 0.25, 0.71, 0.63))
            add_flasks(objects, bbox(0.29, 0.62, 0.39, 0.88), bbox(0.39, 0.62, 0.48, 0.88))
            add_cuvette_rack(objects, bbox(0.53, 0.73, 0.77, 0.84))
            add_cell_density_meter(objects, bbox(0.76, 0.39, 0.92, 0.68), confidence="high")
            add_tip_box(objects, bbox(0.94, 0.58, 1.00, 0.85), confidence="low")
            add_pipette(objects, bbox(0.65, 0.86, 0.91, 1.00), confidence="low")
        elif t == 60:
            summary = "Scientist's hand is near a cuvette on the green rack; a micropipette rests over the tip box to the right; cell density meter remains visible."
            add_ice_bucket(objects, bbox(0.09, 0.24, 0.43, 0.67))
            add_cell_density_meter(objects, bbox(0.50, 0.29, 0.66, 0.56), confidence="high")
            add_cuvette_rack(objects, bbox(0.16, 0.78, 0.43, 0.90))
            add_tip_box(objects, bbox(0.76, 0.43, 0.91, 0.78))
            add_pipette(objects, bbox(0.57, 0.58, 1.00, 0.81), confidence="high")
            objects.append(curated_object("cuvette", "cuvette_in_rack", bbox(0.38, 0.72, 0.45, 0.86), confidence="medium", evidence_text="A clear cuvette is being handled at the green rack."))
            interactions.append(
                curated_interaction(
                    "cuvette_handled_at_rack",
                    "Gloved hand handles or places a cuvette in the green cuvette rack.",
                    ["cuvette_in_rack", "green_cuvette_rack"],
                    "Supports object continuity for cuvette/sample handling.",
                    confidence="medium",
                )
            )
        elif t == 70:
            summary = "Cell density meter is in use area; hand/finger touches the instrument near the display, but no reliable numeric value is readable in this sampled frame."
            add_ice_bucket(objects, bbox(0.06, 0.17, 0.40, 0.58))
            add_cuvette_rack(objects, bbox(0.21, 0.61, 0.49, 0.74))
            add_cell_density_meter(objects, bbox(0.43, 0.56, 0.66, 0.96), confidence="high")
            add_tip_box(objects, bbox(0.68, 0.38, 0.87, 0.72))
            add_pipette(objects, bbox(0.60, 0.57, 0.99, 0.78), confidence="high")
        elif t == 80:
            summary = "Cell density meter display is readable and shows 0.00; a gloved hand is near the meter."
            add_tablet(objects, bbox(0.00, 0.32, 0.06, 0.75), confidence="low")
            add_ice_bucket(objects, bbox(0.12, 0.20, 0.47, 0.58))
            add_cuvette_rack(objects, bbox(0.28, 0.56, 0.51, 0.68))
            add_cell_density_meter(objects, bbox(0.49, 0.52, 0.68, 0.89), confidence="high")
            add_tip_box(objects, bbox(0.74, 0.40, 0.92, 0.75))
            add_pipette(objects, bbox(0.66, 0.53, 0.97, 0.75), confidence="medium")
            numeric_readouts.append(curated_readout("0.00", bbox(0.545, 0.685, 0.62, 0.755), notes="Read directly from the cell-density meter display."))
            visible_text.append(curated_text("0.00", "cell density meter display", bbox(0.545, 0.685, 0.62, 0.755)))
            interactions.append(
                curated_interaction(
                    "cell_density_meter_zero_visible",
                    "Cell density meter display is visible and reads 0.00.",
                    ["ultrospec_10_cell_density_meter"],
                    "Likely a blank/zero state or a recorded OD/cell-density reading; sample identity is not visible in this frame.",
                    confidence="high",
                )
            )
        elif t == 90:
            summary = "Cell density meter display shows 0.00 while a gloved finger presses a button on the instrument."
            add_ice_bucket(objects, bbox(0.07, 0.16, 0.40, 0.54))
            add_cuvette_rack(objects, bbox(0.24, 0.48, 0.52, 0.61))
            add_cell_density_meter(objects, bbox(0.45, 0.44, 0.65, 0.83), confidence="high")
            add_tip_box(objects, bbox(0.71, 0.32, 0.89, 0.63))
            add_pipette(objects, bbox(0.64, 0.47, 0.96, 0.73), confidence="medium")
            numeric_readouts.append(curated_readout("0.00", bbox(0.525, 0.59, 0.60, 0.685), notes="Read directly from the cell-density meter display."))
            visible_text.append(curated_text("0.00", "cell density meter display", bbox(0.525, 0.59, 0.60, 0.685)))
            interactions.append(
                curated_interaction(
                    "meter_button_pressed_zero",
                    "Gloved finger presses a button on the cell density meter while the display reads 0.00.",
                    ["ultrospec_10_cell_density_meter"],
                    "Likely blanking/zeroing or confirming a zero reading.",
                    confidence="high",
                )
            )
        elif t == 100:
            summary = "Scientist holds a clear cuvette near the cell density meter; the display is partly obscured and not reliable."
            add_ice_bucket(objects, bbox(0.07, 0.36, 0.39, 0.74))
            add_cuvette_rack(objects, bbox(0.27, 0.77, 0.52, 0.90), confidence="medium")
            add_cell_density_meter(objects, bbox(0.39, 0.75, 0.57, 1.00), confidence="medium")
            add_tip_box(objects, bbox(0.68, 0.55, 0.82, 0.80))
            add_pipette(objects, bbox(0.60, 0.80, 0.98, 1.00), confidence="medium")
            objects.append(curated_object("cuvette", "cuvette_held_near_meter", bbox(0.49, 0.25, 0.58, 0.58), confidence="high", evidence_text="Clear cuvette held up by gloved hand near the cell density meter."))
            objects.append(curated_object("gloved hand", "right_gloved_hand", bbox(0.50, 0.10, 0.93, 0.68), confidence="high", evidence_text="Gloved hand holds the cuvette."))
            interactions.append(
                curated_interaction(
                    "cuvette_held_near_meter",
                    "Clear cuvette is held near the cell density meter after earlier zero readings.",
                    ["cuvette_held_near_meter", "ultrospec_10_cell_density_meter"],
                    "Supports continuity that a cuvette/sample is being measured or prepared for measurement.",
                    confidence="high",
                )
            )
        elif t == 110:
            summary = "Motion-blurred bench frame; cuvette rack, ice bucket, meter, flasks, and tip box are visible but no reliable readout or action can be extracted."
            add_tablet(objects, bbox(0.00, 0.33, 0.12, 0.79), confidence="low")
            add_ice_bucket(objects, bbox(0.17, 0.22, 0.53, 0.62), confidence="medium")
            add_cell_density_meter(objects, bbox(0.58, 0.50, 0.78, 0.90), confidence="low")
            add_tip_box(objects, bbox(0.76, 0.39, 0.93, 0.75), confidence="low")
        elif t == 120:
            summary = "Scientist writes on a sticky note; cell density meter is partly visible at right but its display is not reliable in this frame."
            add_tablet(objects, bbox(0.25, 0.14, 0.42, 0.51), confidence="low")
            add_ice_bucket(objects, bbox(0.56, 0.15, 0.88, 0.46))
            add_flasks(objects, bbox(0.49, 0.50, 0.59, 0.73), bbox(0.61, 0.50, 0.70, 0.74))
            add_cuvette_rack(objects, bbox(0.68, 0.51, 0.89, 0.61))
            add_cell_density_meter(objects, bbox(0.86, 0.52, 1.00, 0.94), confidence="medium")
            objects.append(curated_object("sticky note", "measurement_sticky_note", bbox(0.37, 0.78, 0.52, 1.00), confidence="medium", evidence_text="Scientist writes on a yellow sticky note. Text is only partly readable."))
            interactions.append(
                curated_interaction(
                    "writing_measurement_note",
                    "Scientist writes on a yellow sticky note near the meter.",
                    ["measurement_sticky_note"],
                    "Likely recording measurement values, but exact note text is not fully readable in this frame.",
                    confidence="medium",
                )
            )
        elif t == 130:
            summary = "Cell density meter display is readable and shows 0.37; scientist writes on a sticky note nearby."
            add_tablet(objects, bbox(0.00, 0.20, 0.16, 0.66), confidence="low")
            add_ice_bucket(objects, bbox(0.18, 0.00, 0.61, 0.31))
            add_flasks(objects, bbox(0.19, 0.46, 0.31, 0.66), bbox(0.31, 0.42, 0.44, 0.63))
            add_cuvette_rack(objects, bbox(0.42, 0.41, 0.65, 0.52))
            add_cell_density_meter(objects, bbox(0.64, 0.36, 0.84, 0.75), confidence="high")
            add_pipette(objects, bbox(0.80, 0.49, 0.99, 0.70), confidence="medium")
            objects.append(curated_object("sticky note", "measurement_sticky_note", bbox(0.46, 0.58, 0.61, 0.78), confidence="medium", evidence_text="Yellow sticky note with handwritten measurement text; exact sample label partly readable only."))
            numeric_readouts.append(curated_readout("0.37", bbox(0.70, 0.465, 0.78, 0.54), notes="Read directly from the cell-density meter display."))
            visible_text.append(curated_text("0.37", "cell density meter display", bbox(0.70, 0.465, 0.78, 0.54)))
            interactions.append(
                curated_interaction(
                    "meter_reads_037_note_written",
                    "Cell density meter reads 0.37 while the scientist writes a note.",
                    ["ultrospec_10_cell_density_meter", "measurement_sticky_note"],
                    "Visual evidence for a recorded measurement value.",
                    confidence="high",
                )
            )
        elif t == 140:
            summary = "Cell density meter display is readable and shows 0.60; scientist continues writing measurement notes."
            add_tablet(objects, bbox(0.00, 0.10, 0.20, 0.46), confidence="low")
            add_ice_bucket(objects, bbox(0.26, 0.00, 0.64, 0.27))
            add_flasks(objects, bbox(0.22, 0.44, 0.34, 0.64), bbox(0.34, 0.39, 0.47, 0.61))
            add_cuvette_rack(objects, bbox(0.43, 0.34, 0.67, 0.45))
            add_cell_density_meter(objects, bbox(0.67, 0.35, 0.87, 0.73), confidence="high")
            add_pipette(objects, bbox(0.80, 0.47, 0.99, 0.72), confidence="medium")
            objects.append(curated_object("sticky note", "measurement_sticky_note", bbox(0.46, 0.58, 0.62, 0.77), confidence="medium", evidence_text="Yellow sticky note with handwritten measurement values."))
            numeric_readouts.append(curated_readout("0.60", bbox(0.725, 0.51, 0.785, 0.575), notes="Read directly from the cell-density meter display."))
            visible_text.append(curated_text("0.60", "cell density meter display", bbox(0.725, 0.51, 0.785, 0.575)))
            interactions.append(
                curated_interaction(
                    "meter_reads_060_note_written",
                    "Cell density meter reads 0.60 while the scientist writes a note.",
                    ["ultrospec_10_cell_density_meter", "measurement_sticky_note"],
                    "Visual evidence for a second recorded measurement value.",
                    confidence="high",
                )
            )

    # Dense frames supply extra readout/event evidence where the display is clear.
    else:
        if t in {102, 105}:
            summary = "Dense frame: cell density meter display is readable and shows 0.00 while cuvette/sample handling occurs nearby."
            add_cell_density_meter(objects, bbox(0.43, 0.62, 0.66, 1.00), confidence="high")
            objects.append(curated_object("cuvette", f"cuvette_dense_{t}", bbox(0.50, 0.25, 0.60, 0.56), confidence="medium", evidence_text="Clear cuvette held above/near the meter."))
            numeric_readouts.append(curated_readout("0.00", bbox(0.505, 0.745, 0.57, 0.865), confidence="medium", notes="Read from dense frame; display is visible but partly affected by hand/camera angle."))
            visible_text.append(curated_text("0.00", "cell density meter display", bbox(0.505, 0.745, 0.57, 0.865), confidence="medium"))
            interactions.append(curated_interaction(f"dense_zero_readout_{t}", "Cell density meter display reads 0.00 during cuvette/sample handling.", ["ultrospec_10_cell_density_meter"], "Additional evidence for zero/blank meter state.", confidence="medium"))
        elif t in {132, 135}:
            summary = "Dense frame: cell density meter display is readable and shows 0.37."
            add_cell_density_meter(objects, bbox(0.46, 0.43, 0.64, 0.84), confidence="high")
            numeric_readouts.append(curated_readout("0.37", bbox(0.485, 0.55, 0.595, 0.675), notes="Read directly from dense frame display."))
            visible_text.append(curated_text("0.37", "cell density meter display", bbox(0.485, 0.55, 0.595, 0.675)))
            interactions.append(curated_interaction(f"dense_037_readout_{t}", "Cell density meter display reads 0.37.", ["ultrospec_10_cell_density_meter"], "Corroborates the 0.37 measurement seen in the orientation frame.", confidence="high"))
        elif t == 141:
            summary = "Dense frame: cell density meter display is readable and shows 0.60 while notes are being written."
            add_cell_density_meter(objects, bbox(0.63, 0.34, 0.83, 0.74), confidence="high")
            objects.append(curated_object("sticky note", "measurement_sticky_note", bbox(0.43, 0.56, 0.57, 0.76), confidence="medium", evidence_text="Yellow sticky note with handwritten measurement values."))
            numeric_readouts.append(curated_readout("0.60", bbox(0.705, 0.49, 0.775, 0.56), notes="Read directly from dense frame display."))
            visible_text.append(curated_text("0.60", "cell density meter display", bbox(0.705, 0.49, 0.775, 0.56)))
            interactions.append(curated_interaction("dense_060_readout_141", "Cell density meter display reads 0.60 while notes are being written.", ["ultrospec_10_cell_density_meter", "measurement_sticky_note"], "Corroborates the 0.60 measurement seen in the orientation frame.", confidence="high"))
        elif t in {36, 39, 42, 45, 48}:
            summary = "Dense frame: cuvette and micropipette/sample handling segment; exact transferred volume is not readable."
            add_cuvette_rack(objects, bbox(0.50, 0.58, 0.72, 0.75), confidence="medium")
            add_pipette(objects, bbox(0.58, 0.05, 0.98, 0.55), confidence="medium")
            objects.append(curated_object("cuvette", f"cuvette_dense_{t}", bbox(0.38, 0.50, 0.50, 0.76), confidence="medium", evidence_text="Clear cuvette handled near the green rack."))
            if t == 42:
                interactions.append(curated_interaction("dense_pipette_at_cuvette_42", "Micropipette tip is positioned at/near a cuvette.", ["black_micropipette", f"cuvette_dense_{t}"], "Corroborates cuvette/sample transfer segment.", confidence="medium"))

    if objects or visible_text or numeric_readouts or interactions:
        confidence = "high" if any(item.get("confidence") == "high" for item in objects + numeric_readouts + interactions) else "medium"
    else:
        confidence = "low"

    return {
        "video_id": frame["video_id"],
        "pass": frame["pass"],
        "frame_index": frame["frame_index"],
        "timestamp_seconds": frame["timestamp_seconds"],
        "timestamp": timestamp,
        "frame_path_private": frame["frame_path_private"],
        "viewer_image_path": frame["viewer_image_path"],
        "source_analyzer": "curated_c_yeast",
        "validity_status": "agent_reviewed" if (objects or visible_text or numeric_readouts or interactions) else "no_confirmed_extraction",
        "scene_summary": summary,
        "likely_context": context,
        "detected_objects": objects,
        "visible_text": visible_text,
        "numeric_readouts": numeric_readouts,
        "interactions": interactions,
        "confidence": confidence,
        "uncertainty_notes": [
            "Curated from sampled frames for this specific video; not a generic detector.",
            "Do not convert these observations into operational wet-lab instructions without official protocol validation.",
        ],
    }


VLM_PROMPT = """\
You are analyzing a private lab-procedure video frame for a beginner-facing protocol explorer.

Return strict JSON only. Do not include markdown. Do not guess biological protocol
steps that are not visible in the image.

Focus on:
- equipment/devices/consumables visible in the frame
- bounding boxes for protocol-relevant objects as normalized [x1,y1,x2,y2]
- beginner-friendly tooltip explanation for each detected object
- visible text/OCR and numeric readouts
- hand-object interactions
- visual-only facts that could improve a protocol
- uncertainty and confidence

Use this JSON schema:
{
  "scene_summary": "one or two sentences",
  "likely_context": "high-level context, with uncertainty",
  "detected_objects": [
    {
      "object_id": "stable_snake_case_id",
      "label": "object/device name or unknown bench device",
      "bbox": [0.0, 0.0, 1.0, 1.0],
      "tooltip_explanation": "beginner explanation: what it is and why it matters",
      "evidence_text": "what visible evidence supports this identity",
      "confidence": "low|medium|high",
      "identity_status": "observed|inferred|unknown"
    }
  ],
  "visible_text": [
    {
      "text": "exact visible text if readable",
      "source": "display|label|tablet|other",
      "bbox": [0.0, 0.0, 1.0, 1.0],
      "confidence": "low|medium|high",
      "notes": "uncertainty notes"
    }
  ],
  "numeric_readouts": [
    {
      "value": "exact number as shown",
      "unit": "unit if visible, else empty string",
      "source": "instrument display|pipette setting|label|timer|other",
      "bbox": [0.0, 0.0, 1.0, 1.0],
      "confidence": "low|medium|high",
      "notes": "what the number may represent, if supported"
    }
  ],
  "interactions": [
    {
      "interaction_id": "stable_snake_case_id",
      "description": "visible action only",
      "objects_involved": ["object_id"],
      "protocol_relevance": "why this could matter",
      "confidence": "low|medium|high"
    }
  ],
  "confidence": "low|medium|high",
  "uncertainty_notes": ["list of missing/uncertain details"]
}
"""


def write_vlm_prompt_manifest(frames: Sequence[Dict[str, Any]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        for frame in frames:
            handle.write(
                json.dumps(
                    {
                        "custom_id": f"{frame['video_id']}:{frame['pass']}:{frame['frame_index']:04d}",
                        "timestamp": frame["timestamp"],
                        "timestamp_seconds": frame["timestamp_seconds"],
                        "frame_path_private": frame["frame_path_private"],
                        "prompt": VLM_PROMPT,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )


def call_openai_vision(frame_path: Path, prompt: str, model: str) -> Dict[str, Any]:
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise PipelineError("OPENAI_API_KEY is required for --analyzer openai")

    mime_type = mimetypes.guess_type(str(frame_path))[0] or "image/jpeg"
    image_b64 = base64.b64encode(frame_path.read_bytes()).decode("ascii")
    payload = {
        "model": model,
        "input": [
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": prompt},
                    {"type": "input_image", "image_url": f"data:{mime_type};base64,{image_b64}"},
                ],
            }
        ],
        "max_output_tokens": 1800,
    }
    request = urllib.request.Request(
        "https://api.openai.com/v1/responses",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            raw = response.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise PipelineError(f"OpenAI API error {exc.code}: {body}") from exc
    except urllib.error.URLError as exc:
        raise PipelineError(f"OpenAI API connection failed: {exc}") from exc

    data = json.loads(raw)
    output_text = data.get("output_text") or extract_output_text(data)
    if not output_text:
        raise PipelineError(f"OpenAI response did not include output_text for {frame_path}")
    return parse_json_object(output_text)


def extract_output_text(response: Dict[str, Any]) -> str:
    chunks: List[str] = []
    for item in response.get("output", []):
        for content in item.get("content", []) if isinstance(item, dict) else []:
            if isinstance(content, dict) and content.get("type") in {"output_text", "text"}:
                chunks.append(content.get("text", ""))
    return "\n".join(chunks).strip()


def parse_json_object(text: str) -> Dict[str, Any]:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?", "", cleaned).strip()
        cleaned = re.sub(r"```$", "", cleaned).strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if not match:
            raise
        return json.loads(match.group(0))


def analyze_frames(
    frames: Sequence[Dict[str, Any]],
    *,
    analyzer: str,
    model: str,
    out_dir: Path,
    sleep_seconds: float = 0.0,
) -> List[Dict[str, Any]]:
    pass_name = frames[0]["pass"] if frames else "frames"
    write_vlm_prompt_manifest(frames, out_dir / f"vlm_prompts_{pass_name}.jsonl")
    observations: List[Dict[str, Any]] = []
    for frame in frames:
        if analyzer == "manual_seed":
            observation = manual_seed_observation(frame)
        elif analyzer == "curated_c_yeast":
            observation = curated_c_yeast_observation(frame)
        elif analyzer == "openai":
            payload = call_openai_vision(Path(frame["frame_path_private"]), VLM_PROMPT, model)
            observation = normalize_vlm_observation(frame, payload, analyzer=f"openai:{model}")
            if sleep_seconds:
                time.sleep(sleep_seconds)
        else:
            raise PipelineError(f"Unsupported analyzer: {analyzer}")
        observations.append(observation)
    return observations


def normalize_vlm_observation(frame: Dict[str, Any], payload: Dict[str, Any], *, analyzer: str) -> Dict[str, Any]:
    return {
        "video_id": frame["video_id"],
        "pass": frame["pass"],
        "frame_index": frame["frame_index"],
        "timestamp_seconds": frame["timestamp_seconds"],
        "timestamp": frame["timestamp"],
        "frame_path_private": frame["frame_path_private"],
        "viewer_image_path": frame["viewer_image_path"],
        "source_analyzer": analyzer,
        "scene_summary": payload.get("scene_summary", ""),
        "likely_context": payload.get("likely_context", ""),
        "detected_objects": payload.get("detected_objects", []) or [],
        "visible_text": payload.get("visible_text", []) or [],
        "numeric_readouts": payload.get("numeric_readouts", []) or [],
        "interactions": payload.get("interactions", []) or [],
        "confidence": payload.get("confidence", "low"),
        "uncertainty_notes": payload.get("uncertainty_notes", []) or [],
    }


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def labels(observation: Dict[str, Any]) -> List[str]:
    return sorted({obj.get("label", "") for obj in observation.get("detected_objects", []) if obj.get("label")})


def text_values(observation: Dict[str, Any]) -> List[str]:
    values: List[str] = []
    for item in observation.get("visible_text", []):
        if item.get("text"):
            values.append(str(item["text"]))
    for item in observation.get("numeric_readouts", []):
        if item.get("value"):
            unit = item.get("unit") or ""
            values.append(f"{item['value']}{(' ' + unit) if unit else ''}")
    return sorted(set(values))


def interaction_descriptions(observation: Dict[str, Any]) -> List[str]:
    return [i.get("description", "") for i in observation.get("interactions", []) if i.get("description")]


def compute_deltas(observations: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    deltas: List[Dict[str, Any]] = []
    for before, after in zip(observations, observations[1:]):
        before_labels = set(labels(before))
        after_labels = set(labels(after))
        before_text = set(text_values(before))
        after_text = set(text_values(after))
        before_interactions = set(interaction_descriptions(before))
        after_interactions = set(interaction_descriptions(after))
        added_objects = sorted(after_labels - before_labels)
        removed_objects = sorted(before_labels - after_labels)
        added_text = sorted(after_text - before_text)
        removed_text = sorted(before_text - after_text)
        added_interactions = sorted(after_interactions - before_interactions)
        removed_interactions = sorted(before_interactions - after_interactions)

        summary_parts: List[str] = []
        if added_objects:
            summary_parts.append("newly emphasized objects: " + ", ".join(added_objects))
        if removed_objects:
            summary_parts.append("objects no longer emphasized: " + ", ".join(removed_objects))
        if added_text:
            summary_parts.append("new visible text/numbers: " + ", ".join(added_text))
        if added_interactions:
            summary_parts.append("new interaction: " + "; ".join(added_interactions))
        if not summary_parts:
            summary_parts.append("no major structured change detected at this sampling interval")

        deltas.append(
            {
                "video_id": before["video_id"],
                "timestamp_a": before["timestamp"],
                "timestamp_b": after["timestamp"],
                "timestamp_a_seconds": before["timestamp_seconds"],
                "timestamp_b_seconds": after["timestamp_seconds"],
                "changed_objects": {
                    "added": added_objects,
                    "removed": removed_objects,
                },
                "changed_text": {
                    "added": added_text,
                    "removed": removed_text,
                },
                "changed_numbers": {
                    "added": [value for value in added_text if re.search(r"\d", value)],
                    "removed": [value for value in removed_text if re.search(r"\d", value)],
                },
                "interaction_change": {
                    "added": added_interactions,
                    "removed": removed_interactions,
                },
                "protocol_relevance": infer_delta_relevance(added_objects, added_text, added_interactions),
                "delta_summary": f"{before['timestamp']} → {after['timestamp']}: " + "; ".join(summary_parts) + ".",
                "confidence": combine_confidence(before.get("confidence"), after.get("confidence")),
            }
        )
    return deltas


def infer_delta_relevance(objects: Sequence[str], text: Sequence[str], interactions: Sequence[str]) -> str:
    if text:
        return "Potentially important because visible text/numeric readouts changed."
    if interactions:
        return "Potentially important because hand-object interaction changed."
    if any("spectrophotometer" in obj or "density" in obj or "cuvette" in obj for obj in objects):
        return "Potentially important because measurement-related objects appeared."
    return "Contextual scene transition; review before turning into a protocol step."


def combine_confidence(a: Optional[str], b: Optional[str]) -> str:
    rank = {"low": 0, "medium": 1, "high": 2}
    reverse = {0: "low", 1: "medium", 2: "high"}
    return reverse[min(rank.get(a or "low", 0), rank.get(b or "low", 0))]


def write_device_tooltips(observations: Sequence[Dict[str, Any]], path: Path) -> List[Dict[str, Any]]:
    seen: Dict[str, Dict[str, Any]] = {}
    for observation in observations:
        for obj in observation.get("detected_objects", []):
            key = obj.get("object_id") or slugify(obj.get("label", "unknown"))
            existing = seen.get(key)
            candidate = {
                **obj,
                "first_seen_timestamp": observation.get("timestamp"),
                "first_seen_frame": observation.get("viewer_image_path"),
            }
            if not existing or confidence_score(candidate.get("confidence")) > confidence_score(existing.get("confidence")):
                seen[key] = candidate
    devices = sorted(seen.values(), key=lambda item: (item.get("first_seen_timestamp", ""), item.get("label", "")))
    write_json(path, devices)
    return devices


def confidence_score(value: Optional[str]) -> int:
    return {"low": 0, "medium": 1, "high": 2}.get(value or "low", 0)


def write_numeric_readouts(observations: Sequence[Dict[str, Any]], path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    seen: set = set()
    for obs in observations:
        for item in obs.get("numeric_readouts", []):
            key = (round(float(obs.get("timestamp_seconds", 0.0)), 2), item.get("value", ""), item.get("source", ""))
            if key in seen:
                continue
            seen.add(key)
            rows.append(
                {
                    "video_id": obs.get("video_id"),
                    "timestamp": obs.get("timestamp"),
                    "timestamp_seconds": obs.get("timestamp_seconds"),
                    "value": item.get("value", ""),
                    "unit": item.get("unit", ""),
                    "source": item.get("source", ""),
                    "confidence": item.get("confidence", ""),
                    "validity_status": item.get("validity_status", obs.get("validity_status", "")),
                    "source_analyzer": obs.get("source_analyzer", ""),
                    "evidence_source": item.get("evidence_source", ""),
                    "notes": item.get("notes", ""),
                    "bbox": json.dumps(item.get("bbox", [])),
                    "frame_path_private": obs.get("frame_path_private", ""),
                }
            )
    write_csv(
        path,
        rows,
        [
            "video_id",
            "timestamp",
            "timestamp_seconds",
            "value",
            "unit",
            "source",
            "confidence",
            "validity_status",
            "source_analyzer",
            "evidence_source",
            "notes",
            "bbox",
            "frame_path_private",
        ],
    )
    return rows


def build_protocol_events(observations: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    events: List[Dict[str, Any]] = []
    seen: set = set()
    for obs in observations:
        for interaction in obs.get("interactions", []):
            values_extracted = "; ".join(
                f"{item.get('value', '')}{(' ' + item.get('unit', '')) if item.get('unit') else ''}".strip()
                for item in obs.get("numeric_readouts", [])
                if item.get("value")
            )
            key = (
                round(float(obs.get("timestamp_seconds", 0.0)), 2),
                interaction.get("description", ""),
                values_extracted,
            )
            if key in seen:
                continue
            seen.add(key)
            events.append(
                {
                    "video_id": obs.get("video_id"),
                    "timestamp_start": obs.get("timestamp"),
                    "timestamp_end": obs.get("timestamp"),
                    "action_observed": interaction.get("description", ""),
                    "objects_involved": ", ".join(interaction.get("objects_involved", [])),
                    "values_extracted": values_extracted,
                    "evidence_refs": obs.get("frame_path_private", ""),
                    "protocol_implication": interaction.get("protocol_relevance", ""),
                    "confidence": interaction.get("confidence", obs.get("confidence", "low")),
                    "validity_status": interaction.get("validity_status", obs.get("validity_status", "")),
                    "source_analyzer": obs.get("source_analyzer", ""),
                    "evidence_source": interaction.get("evidence_source", ""),
                    "uncertainty_notes": " | ".join(obs.get("uncertainty_notes", [])),
                }
            )
        if obs.get("numeric_readouts") and not obs.get("interactions"):
            values = "; ".join(item.get("value", "") for item in obs.get("numeric_readouts", []) if item.get("value"))
            key = (round(float(obs.get("timestamp_seconds", 0.0)), 2), "numeric_display", values)
            if key in seen:
                continue
            seen.add(key)
            events.append(
                {
                    "video_id": obs.get("video_id"),
                    "timestamp_start": obs.get("timestamp"),
                    "timestamp_end": obs.get("timestamp"),
                    "action_observed": f"Numeric display/readout visible: {values}",
                    "objects_involved": ", ".join(labels(obs)),
                    "values_extracted": values,
                    "evidence_refs": obs.get("frame_path_private", ""),
                    "protocol_implication": "Capture as possible measurement/readout; confirm sample identity and meaning.",
                    "confidence": obs.get("confidence", "low"),
                    "validity_status": obs.get("validity_status", ""),
                    "source_analyzer": obs.get("source_analyzer", ""),
                    "evidence_source": "; ".join(
                        sorted({item.get("evidence_source", "") for item in obs.get("numeric_readouts", []) if item.get("evidence_source")})
                    ),
                    "uncertainty_notes": " | ".join(obs.get("uncertainty_notes", [])),
                }
            )
    return events


def write_protocol_events(events: Sequence[Dict[str, Any]], path: Path) -> None:
    write_csv(
        path,
        events,
        [
            "video_id",
            "timestamp_start",
            "timestamp_end",
            "action_observed",
            "objects_involved",
            "values_extracted",
            "evidence_refs",
            "protocol_implication",
            "confidence",
            "validity_status",
            "source_analyzer",
            "evidence_source",
            "uncertainty_notes",
        ],
    )


def write_csv(path: Path, rows: Sequence[Dict[str, Any]], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})


def write_protocol_markdown(
    orientation_observations: Sequence[Dict[str, Any]],
    evidence_observations: Sequence[Dict[str, Any]],
    deltas: Sequence[Dict[str, Any]],
    events: Sequence[Dict[str, Any]],
    path: Path,
) -> None:
    lines: List[str] = [
        "# Draft Protocol Reconstruction",
        "",
        "> Generated from private video observations. This is evidence documentation, not validated wet-lab instruction. Validate against the official protocol and lab-safety review before use.",
        "",
        "## High-level orientation",
        "",
    ]
    for obs in orientation_observations:
        lines.append(f"- **{obs['timestamp']}** — {obs.get('scene_summary', '').strip()} _(confidence: {obs.get('confidence', 'low')})_")

    lines.extend(["", "## Numeric/text readouts", ""])
    numeric_rows = [
        (obs, item)
        for obs in evidence_observations
        for item in obs.get("numeric_readouts", [])
        if item.get("value")
    ]
    if numeric_rows:
        seen_numeric: set = set()
        for obs, item in numeric_rows:
            unit = f" {item.get('unit')}" if item.get("unit") else ""
            key = (round(float(obs.get("timestamp_seconds", 0.0)), 2), item.get("value"), item.get("source"))
            if key in seen_numeric:
                continue
            seen_numeric.add(key)
            lines.append(
                f"- **{obs['timestamp']}** — `{item.get('value')}{unit}` from {item.get('source', 'visible source')} "
                f"(confidence: {item.get('confidence', 'low')}; notes: {item.get('notes', '')})"
            )
    else:
        lines.append("- No numeric readouts extracted yet.")

    lines.extend(["", "## Protocol-relevant observed events", ""])
    if events:
        for event in events:
            lines.append(
                f"- **{event['timestamp_start']}** — {event['action_observed']} "
                f"→ {event['protocol_implication']} _(confidence: {event['confidence']})_"
            )
    else:
        lines.append("- No protocol events extracted yet.")

    lines.extend(["", "## Frame-to-frame deltas", ""])
    for delta in deltas:
        lines.append(f"- {delta['delta_summary']} _{delta['protocol_relevance']}_")

    lines.extend(
        [
            "",
            "## Missing or uncertain details to resolve",
            "",
            "- Confirm exact experiment step names against the ground-truth protocol text.",
            "- Confirm sample identities and object continuity for cuvettes/tubes/flasks.",
            "- Run higher-resolution OCR/crops for any instrument displays, tablet text, labels, pipette settings, or timers.",
            "- Treat curated observations as clip-specific evidence; confirm sample identities, step names, and any operational protocol details against the official protocol.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def write_viewer(
    observations: Sequence[Dict[str, Any]],
    deltas: Sequence[Dict[str, Any]],
    devices: Sequence[Dict[str, Any]],
    numeric_rows: Sequence[Dict[str, Any]],
    events: Sequence[Dict[str, Any]],
    out_path: Path,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "observations": observations,
        "deltas": deltas,
        "devices": devices,
        "numeric_readouts": numeric_rows,
        "events": events,
    }
    json_data = json_for_script(data)
    html_doc = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Protocol Explorer</title>
  <style>
    :root {{
      --bg: #0d1117;
      --panel: #161b22;
      --panel-2: #21262d;
      --text: #e6edf3;
      --muted: #8b949e;
      --accent: #58a6ff;
      --warn: #f2cc60;
      --good: #56d364;
      --border: #30363d;
    }}
    body {{
      margin: 0;
      font-family: ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      background: var(--bg);
      color: var(--text);
    }}
    header {{
      padding: 18px 24px;
      border-bottom: 1px solid var(--border);
      background: linear-gradient(90deg, #111827, #0d1117);
    }}
    header h1 {{ margin: 0 0 6px; font-size: 24px; }}
    header p {{ margin: 0; color: var(--muted); max-width: 1000px; }}
    main {{
      display: grid;
      grid-template-columns: minmax(280px, 360px) minmax(500px, 1fr);
      min-height: calc(100vh - 86px);
    }}
    aside {{
      border-right: 1px solid var(--border);
      background: var(--panel);
      overflow-y: auto;
      padding: 14px;
    }}
    .content {{ padding: 18px; overflow: auto; }}
    .frame-button {{
      display: block;
      width: 100%;
      text-align: left;
      border: 1px solid var(--border);
      background: var(--panel-2);
      color: var(--text);
      border-radius: 10px;
      padding: 10px;
      margin-bottom: 10px;
      cursor: pointer;
    }}
    .frame-button.active {{ outline: 2px solid var(--accent); }}
    .timestamp {{ color: var(--accent); font-weight: 700; }}
    .muted {{ color: var(--muted); }}
    .viewer {{
      position: relative;
      max-width: 1180px;
      border: 1px solid var(--border);
      border-radius: 12px;
      overflow: hidden;
      background: #000;
    }}
    .viewer img {{ display: block; width: 100%; height: auto; }}
    .box {{
      position: absolute;
      border: 2px solid var(--accent);
      background: rgba(88, 166, 255, 0.08);
      border-radius: 6px;
      cursor: help;
    }}
    .box[data-confidence="low"] {{ border-color: var(--warn); background: rgba(242, 204, 96, 0.08); }}
    .box[data-confidence="high"] {{ border-color: var(--good); background: rgba(86, 211, 100, 0.08); }}
    .box-label {{
      position: absolute;
      left: 0;
      top: -24px;
      white-space: nowrap;
      background: rgba(13, 17, 23, 0.92);
      border: 1px solid var(--border);
      padding: 2px 6px;
      border-radius: 6px;
      font-size: 12px;
    }}
    .tooltip {{
      display: none;
      position: absolute;
      z-index: 10;
      left: 0;
      top: 100%;
      width: min(320px, 42vw);
      background: #010409;
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 10px;
      font-size: 13px;
      line-height: 1.4;
      box-shadow: 0 10px 24px rgba(0, 0, 0, .35);
    }}
    .box:hover .tooltip {{ display: block; }}
    .panel {{
      border: 1px solid var(--border);
      border-radius: 12px;
      background: var(--panel);
      padding: 14px;
      margin-top: 14px;
    }}
    .grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
      gap: 12px;
    }}
    table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
    th, td {{ border-bottom: 1px solid var(--border); padding: 8px; vertical-align: top; }}
    th {{ text-align: left; color: var(--muted); }}
    input {{
      width: 100%;
      box-sizing: border-box;
      padding: 10px;
      border-radius: 8px;
      border: 1px solid var(--border);
      background: #010409;
      color: var(--text);
    }}
    .result-item {{ padding: 8px 0; border-bottom: 1px solid var(--border); }}
    .readout-strip {{
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      margin-top: 8px;
    }}
    .readout-pill {{
      border: 1px solid var(--border);
      border-radius: 999px;
      background: #010409;
      padding: 8px 10px;
      font-size: 13px;
    }}
    .readout-pill strong {{ color: #ffa657; font-size: 15px; }}
    code {{ color: #ffa657; }}
  </style>
</head>
<body>
  <header>
    <h1>Protocol Explorer</h1>
    <p>Private local viewer for sampled lab-video evidence. Boxes and tooltips are evidence aids; low-confidence identities should be verified with VLM/OCR or expert review.</p>
  </header>
  <main>
    <aside>
      <h2>Timeline</h2>
      <div id="timeline"></div>
    </aside>
    <section class="content">
      <div id="selected"></div>
      <div class="panel">
        <h2>Confirmed numeric readouts</h2>
        <p class="muted">Fast view of reviewed instrument values. Full table remains below.</p>
        <div id="readoutSummary"></div>
      </div>
      <div class="grid">
        <div class="panel">
          <h2>Ask the evidence</h2>
          <p class="muted">Local keyword search over extracted observations. The later Codex/agent layer can replace this with richer Q&A.</p>
          <input id="search" placeholder="Try: OD, cuvette, pipette, 0.00, delta, uncertain" />
          <div id="searchResults"></div>
        </div>
        <div class="panel">
          <h2>Devices / tooltips</h2>
          <div id="devices"></div>
        </div>
      </div>
      <div class="panel">
        <h2>Numeric readouts</h2>
        <div id="numeric"></div>
      </div>
      <div class="panel">
        <h2>Protocol events</h2>
        <div id="events"></div>
      </div>
      <div class="panel">
        <h2>Deltas</h2>
        <div id="deltas"></div>
      </div>
    </section>
  </main>
  <script id="protocol-data" type="application/json">{json_data}</script>
  <script>
    const DATA = JSON.parse(document.getElementById('protocol-data').textContent);
    let selectedIndex = 0;

    function esc(value) {{
      return String(value ?? '').replace(/[&<>"']/g, c => ({{'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}}[c]));
    }}

    function renderTimeline() {{
      const root = document.getElementById('timeline');
      root.innerHTML = DATA.observations.map((obs, idx) => `
        <button class="frame-button ${{idx === selectedIndex ? 'active' : ''}}" onclick="selectFrame(${{idx}})">
          <div><span class="timestamp">${{esc(obs.timestamp)}}</span> <span class="muted">confidence: ${{esc(obs.confidence)}}</span></div>
          <div>${{esc(obs.scene_summary).slice(0, 160)}}${{obs.scene_summary.length > 160 ? '…' : ''}}</div>
        </button>
      `).join('');
    }}

    function selectFrame(idx) {{
      selectedIndex = idx;
      renderTimeline();
      renderSelected();
    }}

    function renderSelected() {{
      const obs = DATA.observations[selectedIndex];
      const boxes = (obs.detected_objects || []).map(obj => {{
        const b = obj.bbox || [0,0,0,0];
        const left = Math.max(0, Math.min(100, b[0] * 100));
        const top = Math.max(0, Math.min(100, b[1] * 100));
        const width = Math.max(0, Math.min(100 - left, (b[2] - b[0]) * 100));
        const height = Math.max(0, Math.min(100 - top, (b[3] - b[1]) * 100));
        return `<div class="box" data-confidence="${{esc(obj.confidence)}}" style="left:${{left}}%;top:${{top}}%;width:${{width}}%;height:${{height}}%">
          <div class="box-label">${{esc(obj.label)}} · ${{esc(obj.confidence)}}</div>
          <div class="tooltip">
            <strong>${{esc(obj.label)}}</strong><br/>
            <span class="muted">status: ${{esc(obj.identity_status)}} · confidence: ${{esc(obj.confidence)}} · validation: ${{esc(obj.validity_status || '')}} · bbox: ${{esc(obj.bbox_source || '')}}</span>
            <p>${{esc(obj.tooltip_explanation)}}</p>
            <p><strong>Evidence:</strong> ${{esc(obj.evidence_text)}}</p>
          </div>
        </div>`;
      }}).join('');
      document.getElementById('selected').innerHTML = `
        <h2><span class="timestamp">${{esc(obs.timestamp)}}</span> Orientation frame</h2>
        <div class="viewer">
          <img src="${{esc(obs.viewer_image_path)}}" alt="Private sampled frame at ${{esc(obs.timestamp)}}" />
          ${{boxes}}
        </div>
        <div class="panel">
          <h3>Scene summary</h3>
          <p>${{esc(obs.scene_summary)}}</p>
          <p class="muted">${{esc(obs.likely_context || '')}}</p>
          <h3>Interactions</h3>
          ${{(obs.interactions || []).length ? '<ul>' + obs.interactions.map(i => `<li>${{esc(i.description)}} <span class="muted">(${{esc(i.confidence)}})</span></li>`).join('') + '</ul>' : '<p class="muted">No interaction extracted for this sampled frame.</p>'}}
          <h3>Visible text / numbers</h3>
          ${{((obs.visible_text || []).length || (obs.numeric_readouts || []).length) ? '<ul>' + [...(obs.visible_text || []).map(t => `<li>Text: <code>${{esc(t.text)}}</code> from ${{esc(t.source)}} (${{esc(t.confidence)}})</li>`), ...(obs.numeric_readouts || []).map(n => `<li>Number: <code>${{esc(n.value)}}${{n.unit ? ' ' + esc(n.unit) : ''}}</code> from ${{esc(n.source)}} (${{esc(n.confidence)}})</li>`)].join('') + '</ul>' : '<p class="muted">No visible text/numbers extracted for this sampled frame.</p>'}}
        </div>`;
    }}

    function renderDevices() {{
      document.getElementById('devices').innerHTML = '<ul>' + DATA.devices.map(d => `
        <li><strong>${{esc(d.label)}}</strong> <span class="muted">first seen ${{esc(d.first_seen_timestamp)}} · ${{esc(d.confidence)}}</span><br/>
        ${{esc(d.tooltip_explanation)}}</li>
      `).join('') + '</ul>';
    }}

    function renderReadoutSummary() {{
      const root = document.getElementById('readoutSummary');
      if (!DATA.numeric_readouts.length) {{
        root.innerHTML = '<p class="muted">No numeric readouts extracted.</p>';
        return;
      }}
      root.innerHTML = '<div class="readout-strip">' + DATA.numeric_readouts.map(n => `
        <div class="readout-pill">
          <span class="timestamp">${{esc(n.timestamp)}}</span>
          <strong>${{esc(n.value)}}${{n.unit ? ' ' + esc(n.unit) : ''}}</strong>
          <span class="muted"> · ${{esc(n.confidence)}} · ${{esc(n.source)}}</span>
        </div>
      `).join('') + '</div>';
    }}

    function renderTable(rootId, rows, columns) {{
      const root = document.getElementById(rootId);
      if (!rows.length) {{
        root.innerHTML = '<p class="muted">No rows extracted yet.</p>';
        return;
      }}
      root.innerHTML = '<table><thead><tr>' + columns.map(c => `<th>${{esc(c)}}</th>`).join('') + '</tr></thead><tbody>' +
        rows.map(row => '<tr>' + columns.map(c => `<td>${{esc(row[c])}}</td>`).join('') + '</tr>').join('') +
        '</tbody></table>';
    }}

    function renderDeltas() {{
      document.getElementById('deltas').innerHTML = '<ul>' + DATA.deltas.map(d => `
        <li><strong>${{esc(d.timestamp_a)}} → ${{esc(d.timestamp_b)}}</strong>: ${{esc(d.delta_summary)}}<br/><span class="muted">${{esc(d.protocol_relevance)}}</span></li>
      `).join('') + '</ul>';
    }}

    function searchableRows() {{
      const rows = [];
      DATA.observations.forEach(obs => rows.push({{kind:'frame', time: obs.timestamp, text: JSON.stringify(obs)}}));
      DATA.deltas.forEach(d => rows.push({{kind:'delta', time: `${{d.timestamp_a}}→${{d.timestamp_b}}`, text: JSON.stringify(d)}}));
      DATA.events.forEach(e => rows.push({{kind:'event', time: e.timestamp_start, text: JSON.stringify(e)}}));
      DATA.numeric_readouts.forEach(n => rows.push({{kind:'number', time: n.timestamp, text: JSON.stringify(n)}}));
      return rows;
    }}

    function renderSearch() {{
      const q = document.getElementById('search').value.trim().toLowerCase();
      const root = document.getElementById('searchResults');
      if (!q) {{
        root.innerHTML = '<p class="muted">Type a keyword to search extracted evidence.</p>';
        return;
      }}
      const hits = searchableRows().filter(row => row.text.toLowerCase().includes(q)).slice(0, 20);
      root.innerHTML = hits.length ? hits.map(row => `
        <div class="result-item"><strong>${{esc(row.kind)}} @ ${{esc(row.time)}}</strong><br/>${{esc(row.text).slice(0, 360)}}${{row.text.length > 360 ? '…' : ''}}</div>
      `).join('') : '<p class="muted">No evidence row matched that query.</p>';
    }}

    renderTimeline();
    renderSelected();
    renderReadoutSummary();
    renderDevices();
    renderTable('numeric', DATA.numeric_readouts, ['timestamp','value','unit','source','confidence','validity_status','source_analyzer','notes']);
    renderTable('events', DATA.events, ['timestamp_start','action_observed','objects_involved','values_extracted','protocol_implication','confidence','validity_status']);
    renderDeltas();
    document.getElementById('search').addEventListener('input', renderSearch);
    renderSearch();
  </script>
</body>
</html>
"""
    out_path.write_text(html_doc, encoding="utf-8")


def json_for_script(data: Any) -> str:
    """Serialize JSON safely for a raw-text <script type=application/json> tag."""

    return (
        json.dumps(data, ensure_ascii=False)
        .replace("&", "\\u0026")
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def run_pipeline(args: argparse.Namespace) -> Dict[str, Any]:
    ensure_tools()
    video = Path(args.video)
    if not video.exists():
        raise PipelineError(f"Video not found: {video}")
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    orientation_manifest = sample_frames(video, out_dir, args.orientation_interval, args.video_id, "orientation")
    write_manifest_csv(orientation_manifest, out_dir / "orientation_frame_manifest.csv")

    dense_manifest: List[Dict[str, Any]] = []
    dense_observations: List[Dict[str, Any]] = []
    dense_deltas: List[Dict[str, Any]] = []
    if args.dense:
        dense_manifest = sample_frames(video, out_dir, args.dense_interval, args.video_id, "dense")
        write_manifest_csv(dense_manifest, out_dir / "dense_frame_manifest.csv")

    write_vlm_prompt_manifest(orientation_manifest + dense_manifest, out_dir / "vlm_prompts.jsonl")

    observations = analyze_frames(
        orientation_manifest,
        analyzer=args.analyzer,
        model=args.model,
        out_dir=out_dir,
        sleep_seconds=args.api_sleep,
    )
    write_json(out_dir / "orientation_observations.json", observations)

    if args.dense and args.analyze_dense:
        dense_observations = analyze_frames(
            dense_manifest,
            analyzer=args.analyzer,
            model=args.model,
            out_dir=out_dir,
            sleep_seconds=args.api_sleep,
        )
        write_json(out_dir / "dense_observations.json", dense_observations)
        dense_deltas = compute_deltas(dense_observations)
        write_json(out_dir / "dense_frame_deltas.json", dense_deltas)

    all_observations = observations + dense_observations
    if dense_observations:
        all_observations = sorted(all_observations, key=lambda item: (item["timestamp_seconds"], item["pass"]))
        write_json(out_dir / "combined_observations.json", all_observations)

    deltas = compute_deltas(observations)
    write_json(out_dir / "frame_deltas.json", deltas)

    devices = write_device_tooltips(observations, out_dir / "device_tooltips.json")
    numeric_rows = write_numeric_readouts(all_observations, out_dir / "numeric_readouts.csv")
    events = build_protocol_events(all_observations)
    write_protocol_events(events, out_dir / "protocol_events.csv")
    write_protocol_markdown(observations, all_observations, deltas, events, out_dir / "draft_protocol.md")
    write_viewer(observations, deltas, devices, numeric_rows, events, out_dir / "viewer" / "index.html")

    summary = {
        "video": str(video),
        "out_dir": str(out_dir),
        "analyzer": args.analyzer,
        "orientation_frames": len(orientation_manifest),
        "dense_frames": len(dense_manifest),
        "dense_observations": len(dense_observations),
        "dense_deltas": len(dense_deltas),
        "observations": len(observations),
        "combined_observations": len(all_observations),
        "devices": len(devices),
        "deltas": len(deltas),
        "numeric_readouts": len(numeric_rows),
        "protocol_events": len(events),
        "viewer": str((out_dir / "viewer" / "index.html").resolve()),
        "privacy_note": "Do not publish sampled frames/viewer for restricted workshop media.",
    }
    write_json(out_dir / "pipeline_summary.json", summary)
    return summary


def validate_outputs(out_dir: Path) -> Dict[str, Any]:
    required = [
        "orientation_frame_manifest.csv",
        "orientation_observations.json",
        "device_tooltips.json",
        "frame_deltas.json",
        "numeric_readouts.csv",
        "protocol_events.csv",
        "draft_protocol.md",
        "viewer/index.html",
        "vlm_prompts.jsonl",
        "pipeline_summary.json",
    ]
    missing = [name for name in required if not (out_dir / name).exists()]
    if missing:
        raise PipelineError(f"Missing expected outputs: {', '.join(missing)}")
    observations = json.loads((out_dir / "orientation_observations.json").read_text(encoding="utf-8"))
    deltas = json.loads((out_dir / "frame_deltas.json").read_text(encoding="utf-8"))
    devices = json.loads((out_dir / "device_tooltips.json").read_text(encoding="utf-8"))
    summary = json.loads((out_dir / "pipeline_summary.json").read_text(encoding="utf-8"))
    html_text = (out_dir / "viewer" / "index.html").read_text(encoding="utf-8")
    with (out_dir / "numeric_readouts.csv").open(newline="", encoding="utf-8") as handle:
        numeric_rows = list(csv.DictReader(handle))
    with (out_dir / "protocol_events.csv").open(newline="", encoding="utf-8") as handle:
        event_rows = list(csv.DictReader(handle))
    if not observations:
        raise PipelineError("orientation_observations.json is empty")
    if len(deltas) != max(0, len(observations) - 1):
        raise PipelineError("frame_deltas.json row count does not match observations - 1")
    for obs in observations:
        for obj in obs.get("detected_objects", []):
            box = obj.get("bbox")
            if not (isinstance(box, list) and len(box) == 4 and all(isinstance(v, (int, float)) for v in box)):
                raise PipelineError(f"Invalid bbox for object {obj.get('object_id')} at {obs.get('timestamp')}")
            if not all(0 <= float(v) <= 1 for v in box):
                raise PipelineError(f"Out-of-range bbox for object {obj.get('object_id')} at {obs.get('timestamp')}: {box}")
            if summary.get("analyzer") == "curated_c_yeast":
                if obj.get("validity_status") == "placeholder":
                    raise PipelineError(f"Placeholder object leaked into curated output: {obj.get('object_id')}")
                if not obj.get("bbox_source"):
                    raise PipelineError(f"Missing bbox_source for object {obj.get('object_id')} at {obs.get('timestamp')}")
        if summary.get("analyzer") == "curated_c_yeast":
            if obs.get("source_analyzer") != "curated_c_yeast":
                raise PipelineError(f"Unexpected analyzer on observation at {obs.get('timestamp')}: {obs.get('source_analyzer')}")
    numeric_values = {row.get("value", "") for row in numeric_rows}
    if summary.get("analyzer") == "curated_c_yeast":
        expected_values = {"0.00", "0.37", "0.60"}
        missing_values = sorted(expected_values - numeric_values)
        if missing_values:
            raise PipelineError(f"Curated output is missing expected reviewed meter values: {', '.join(missing_values)}")
        if not event_rows:
            raise PipelineError("Curated output produced no protocol events")
        for row in numeric_rows:
            if row.get("validity_status") != "agent_reviewed":
                raise PipelineError(f"Numeric row is not agent_reviewed: {row}")
    if "Protocol Explorer" not in html_text:
        raise PipelineError("viewer/index.html does not look like the expected viewer")
    data_match = re.search(r'<script id="protocol-data" type="application/json">(.*?)</script>', html_text, flags=re.S)
    if not data_match:
        raise PipelineError("viewer/index.html is missing embedded protocol-data JSON")
    try:
        viewer_data = json.loads(data_match.group(1))
    except json.JSONDecodeError as exc:
        raise PipelineError(f"viewer/index.html embedded protocol-data JSON is invalid: {exc}") from exc
    if len(viewer_data.get("observations", [])) != len(observations):
        raise PipelineError("viewer embedded observations do not match orientation observations")
    if len(viewer_data.get("numeric_readouts", [])) != len(numeric_rows):
        raise PipelineError("viewer embedded numeric_readouts do not match CSV rows")
    return {
        "status": "ok",
        "analyzer": summary.get("analyzer"),
        "observations": len(observations),
        "deltas": len(deltas),
        "devices": len(devices),
        "numeric_readouts": len(numeric_rows),
        "numeric_values": sorted(numeric_values),
        "protocol_events": len(event_rows),
        "viewer_bytes": len(html_text.encode("utf-8")),
    }


def ask_evidence(out_dir: Path, query: str, limit: int = 8) -> Dict[str, Any]:
    """Tiny local evidence search.

    This is deliberately not a free-form lab assistant. It returns rows from the
    extracted evidence bundle so the later Codex/agent layer has a safe baseline.
    """

    stopwords = {
        "what",
        "where",
        "when",
        "which",
        "how",
        "the",
        "this",
        "that",
        "does",
        "did",
        "was",
        "were",
        "appears",
        "appear",
        "shown",
        "show",
        "value",
        "values",
    }
    query_terms = [
        term
        for term in re.findall(r"[a-zA-Z0-9.]+", query.lower())
        if len(term) > 1 and term not in stopwords
    ]
    query_lower = query.lower()
    if not query_terms:
        query_terms = [term for term in re.findall(r"[a-zA-Z0-9.]+", query.lower()) if len(term) > 1]
    rows: List[Dict[str, Any]] = []

    def add_rows(kind: str, records: Iterable[Dict[str, Any]], time_key: str = "timestamp") -> None:
        for record in records:
            snippet = compact_record_snippet(kind, record)
            lower = snippet.lower()
            score = sum(lower.count(term) for term in query_terms)
            if kind == "numeric_readout" and any(term in query_lower for term in ("od", "number", "numeric", "readout", "display", "value", "values")):
                score += 5
            if kind == "event" and any(term in {"step", "action", "event", "interaction"} for term in query_terms):
                score += 3
            if kind == "device" and any(term in {"device", "equipment", "tool", "instrument"} for term in query_terms):
                score += 3
            if score:
                rows.append(
                    {
                        "kind": kind,
                        "timestamp": record.get(time_key) or record.get("timestamp_start") or record.get("timestamp_a", ""),
                        "score": score,
                        "snippet": snippet,
                    }
                )

    observations_path = out_dir / "combined_observations.json"
    if not observations_path.exists():
        observations_path = out_dir / "orientation_observations.json"
    add_rows("observation", json.loads(observations_path.read_text(encoding="utf-8")))
    add_rows("delta", json.loads((out_dir / "frame_deltas.json").read_text(encoding="utf-8")), "timestamp_a")
    if (out_dir / "dense_frame_deltas.json").exists():
        add_rows("dense_delta", json.loads((out_dir / "dense_frame_deltas.json").read_text(encoding="utf-8")), "timestamp_a")
    add_rows("device", json.loads((out_dir / "device_tooltips.json").read_text(encoding="utf-8")), "first_seen_timestamp")

    if (out_dir / "protocol_events.csv").exists():
        with (out_dir / "protocol_events.csv").open(newline="", encoding="utf-8") as handle:
            add_rows("event", csv.DictReader(handle), "timestamp_start")
    if (out_dir / "numeric_readouts.csv").exists():
        with (out_dir / "numeric_readouts.csv").open(newline="", encoding="utf-8") as handle:
            add_rows("numeric_readout", csv.DictReader(handle), "timestamp")

    rows.sort(key=lambda item: (-item["score"], str(item["timestamp"]), item["kind"]))
    hits = rows[:limit]
    return {
        "query": query,
        "answer_policy": "Evidence search only. If a fact is not in these rows, inspect the referenced timestamps/frames or run VLM/OCR.",
        "hits": hits,
    }


def compact_record_snippet(kind: str, record: Dict[str, Any]) -> str:
    if kind == "numeric_readout":
        unit = f" {record.get('unit')}" if record.get("unit") else ""
        return (
            f"{record.get('timestamp')}: {record.get('value')}{unit} from {record.get('source')} "
            f"(confidence {record.get('confidence')}). {record.get('notes', '')}"
        ).strip()
    if kind == "event":
        return (
            f"{record.get('timestamp_start')}: {record.get('action_observed')} "
            f"Implication: {record.get('protocol_implication')} Confidence: {record.get('confidence')}."
        ).strip()
    if kind in {"delta", "dense_delta"}:
        return record.get("delta_summary", "")
    if kind == "device":
        return (
            f"{record.get('label')} first seen {record.get('first_seen_timestamp')} "
            f"({record.get('confidence')}): {record.get('tooltip_explanation')}"
        ).strip()
    if kind == "observation":
        objects = ", ".join(labels(record)[:8])
        numbers = ", ".join(text_values(record)[:6])
        suffix = f" Objects: {objects}." if objects else ""
        if numbers:
            suffix += f" Text/numbers: {numbers}."
        return f"{record.get('timestamp')}: {record.get('scene_summary')}{suffix}".strip()
    return json.dumps(record, ensure_ascii=False)[:500]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build a private local protocol-explorer evidence bundle from a lab video.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest="command")

    run = subparsers.add_parser("run", help="Run the complete local pipeline")
    run.add_argument("--video", default="C-yeast.mov", help="Input video path")
    run.add_argument("--out", default="outputs_c", help="Output directory")
    run.add_argument("--video-id", default=DEFAULT_VIDEO_ID, help="Stable video identifier")
    run.add_argument("--orientation-interval", type=float, default=10.0, help="Seconds between orientation frames")
    run.add_argument("--dense", action="store_true", help="Also sample dense frames for later evidence pass")
    run.add_argument("--dense-interval", type=float, default=3.0, help="Seconds between dense frames when --dense is set")
    run.add_argument(
        "--analyze-dense",
        action="store_true",
        help="Also analyze dense frames. Useful with curated/manual analyzers; can be expensive with API analyzers.",
    )
    run.add_argument(
        "--analyzer",
        choices=["curated_c_yeast", "manual_seed", "openai"],
        default="curated_c_yeast",
        help="Analyzer to use for orientation frames",
    )
    run.add_argument("--model", default=DEFAULT_MODEL, help="OpenAI model for --analyzer openai")
    run.add_argument("--api-sleep", type=float, default=0.0, help="Sleep between API calls")
    run.set_defaults(func=lambda ns: print(json.dumps(run_pipeline(ns), indent=2)))

    validate = subparsers.add_parser("validate", help="Validate generated output bundle")
    validate.add_argument("--out", default="outputs_c", help="Output directory")
    validate.set_defaults(func=lambda ns: print(json.dumps(validate_outputs(Path(ns.out)), indent=2)))

    ask = subparsers.add_parser("ask", help="Search the local evidence bundle")
    ask.add_argument("query", help="Question or keyword query")
    ask.add_argument("--out", default="outputs_c", help="Output directory")
    ask.add_argument("--limit", type=int, default=8, help="Maximum hits")
    ask.set_defaults(func=lambda ns: print(json.dumps(ask_evidence(Path(ns.out), ns.query, ns.limit), indent=2, ensure_ascii=False)))

    prompt = subparsers.add_parser("prompt", help="Print the VLM prompt/schema used by the pipeline")
    prompt.set_defaults(func=lambda ns: print(VLM_PROMPT))

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.command:
        parser.print_help()
        return 2
    try:
        args.func(args)
        return 0
    except PipelineError as exc:
        print(f"protocol_explorer: error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
