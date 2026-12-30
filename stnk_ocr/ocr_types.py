"""Shared OCR primitives and dataclasses used across adapters and parsers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from stnk_ocr.stnk_normalizer import DocumentType, RawStnkField

EngineName = Literal["deepseek", "rapidocr"]
RotationDegrees = Literal[0, 90, 180, 270]


@dataclass(frozen=True)
class OcrToken:
    """Detected text box from local OCR with optional [x_min, y_min, x_max, y_max] bounds."""

    text: str
    bbox: tuple[float, float, float, float] | None = None
    confidence: float = 1.0


@dataclass(frozen=True)
class OrientedImage:
    """Auto-oriented upright JPEG payload and pixel bounds produced during STNK OCR."""

    jpeg_bytes: bytes
    width: int
    height: int
    rotation_cw: RotationDegrees


@dataclass(frozen=True)
class StnkExtractionResult:
    """Structured STNK field extraction output returned by OcrVisionPort."""

    fields: dict[str, RawStnkField]
    engine_used: EngineName
    raw_tokens: tuple[OcrToken, ...] = ()
    warning: str | None = None
    is_new_vehicle_doc: bool = False
    has_partial_identity_marker: bool = False
    oriented_image: OrientedImage | None = None
    document_type: DocumentType = "UNKNOWN"
    warna_tnkb: str | None = None


def cluster_tokens_by_row(
    tokens: list[OcrToken],
    *,
    min_row_height: float = 12.0,
    min_y_gap: float = 14.0,
) -> list[list[OcrToken]]:
    """Group box-bearing OCR tokens into top-to-bottom horizontal rows."""
    sorted_tokens = sorted(
        (tok for tok in tokens if tok.bbox is not None),
        key=lambda t: (
            (t.bbox[1] + t.bbox[3]) / 2.0 if t.bbox else 0.0,
            t.bbox[0] if t.bbox else 0.0,
        ),
    )
    row_groups: list[list[OcrToken]] = []
    for tok in sorted_tokens:
        if tok.bbox is None:
            continue
        cy = (tok.bbox[1] + tok.bbox[3]) / 2.0
        row_h = max(min_row_height, tok.bbox[3] - tok.bbox[1])
        placed = False
        for grp in reversed(row_groups):
            ref = grp[0]
            if ref.bbox is None:
                continue
            ref_cy = (ref.bbox[1] + ref.bbox[3]) / 2.0
            if abs(cy - ref_cy) <= max(min_y_gap, row_h * 0.6):
                grp.append(tok)
                placed = True
                break
        if not placed:
            row_groups.append([tok])
    for grp in row_groups:
        grp.sort(key=lambda t: t.bbox[0] if t.bbox else 0.0)
    return row_groups
