"""Document 0/90/180/270 orientation detection, rotation, and bbox clamping."""

from __future__ import annotations

import io
from collections.abc import Mapping, Sequence
from typing import Any, Literal

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from stnk_ocr.media_storage import pil_to_normalized_jpeg
from stnk_ocr.ocr_types import RotationDegrees

_ELONGATED_ASPECT_MIN = 1.35


def rotate_pil_cw(img: Image.Image, degrees_cw: RotationDegrees) -> Image.Image:
    """Return a copy of PIL image rotated clockwise by 0, 90, 180, or 270 degrees."""
    if degrees_cw == 90:
        return img.transpose(Image.Transpose.ROTATE_270)
    if degrees_cw == 180:
        return img.transpose(Image.Transpose.ROTATE_180)
    if degrees_cw == 270:
        return img.transpose(Image.Transpose.ROTATE_90)
    return img.copy()


def rotate_jpeg_bytes_cw(
    image_bytes: bytes,
    degrees_cw: RotationDegrees,
    *,
    quality: int = 85,
) -> tuple[bytes, int, int]:
    """Orient EXIF, rotate clockwise by degrees_cw, and encode RGB JPEG bytes."""
    with Image.open(io.BytesIO(image_bytes)) as src:
        transposed = ImageOps.exif_transpose(src)
        rotated: Image.Image | None = None
        try:
            rotated = rotate_pil_cw(transposed, degrees_cw)
            max_edge = max(1, max(rotated.size))
            return pil_to_normalized_jpeg(rotated, max_long_edge_px=max_edge, quality=quality)
        finally:
            if rotated is not None:
                rotated.close()
            if transposed is not src:
                transposed.close()


def _read_exif_orientation(img: Image.Image) -> int:
    try:
        return int(img.getexif().get(274, 1))
    except (TypeError, ValueError):
        return 1


def decode_image_to_bgr(
    image_bytes: bytes,
) -> tuple[np.ndarray[Any, Any], int, int, bool] | None:
    """Decode image bytes (EXIF-transposed) into BGR ndarray, size, and exif_transposed flag."""
    try:
        with Image.open(io.BytesIO(image_bytes)) as src:
            exif_transposed = _read_exif_orientation(src) != 1
            transposed = ImageOps.exif_transpose(src)
            rgb: Image.Image | None = None
            try:
                rgb = transposed.convert("RGB") if transposed.mode != "RGB" else transposed
                width, height = rgb.size
                bgr = np.ascontiguousarray(np.asarray(rgb, dtype=np.uint8)[:, :, ::-1])
                return bgr, width, height, exif_transposed
            finally:
                if rgb is not None and rgb is not transposed:
                    rgb.close()
                if transposed is not src:
                    transposed.close()
    except (UnidentifiedImageError, OSError, ValueError):
        return None


def rotate_source_jpeg_and_size(
    raw_bytes: bytes,
    degrees_cw: RotationDegrees,
    *,
    quality: int = 92,
) -> tuple[bytes, int, int, int, int]:
    """Read EXIF-transposed source size, rotate JPEG clockwise, and return old/new sizes."""
    with Image.open(io.BytesIO(raw_bytes)) as src:
        transposed = ImageOps.exif_transpose(src)
        try:
            orig_w, orig_h = transposed.size
        finally:
            if transposed is not src:
                transposed.close()
    rotated_bytes, new_w, new_h = rotate_jpeg_bytes_cw(
        raw_bytes, degrees_cw, quality=quality
    )
    return rotated_bytes, orig_w, orig_h, new_w, new_h


def clamp_bbox_to_image(
    bbox: tuple[float, float, float, float] | None,
    width: int,
    height: int,
) -> tuple[float, float, float, float] | None:
    """Clamp [x1, y1, x2, y2] bbox into [0, width] x [0, height], dropping empty boxes."""
    if bbox is None or width <= 0 or height <= 0:
        return None
    x1 = max(0.0, min(float(width), float(bbox[0])))
    y1 = max(0.0, min(float(height), float(bbox[1])))
    x2 = max(0.0, min(float(width), float(bbox[2])))
    y2 = max(0.0, min(float(height), float(bbox[3])))
    if x2 <= x1 or y2 <= y1:
        return None
    return (x1, y1, x2, y2)


def rotate_bbox_cw(
    bbox: tuple[float, float, float, float] | None,
    *,
    orig_width: int,
    orig_height: int,
    degrees_cw: RotationDegrees,
) -> tuple[float, float, float, float] | None:
    """Transform and clamp an [x1, y1, x2, y2] bbox after clockwise rotation."""
    if bbox is None or orig_width <= 0 or orig_height <= 0:
        return None
    x1, y1, x2, y2 = (float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]))
    if degrees_cw == 90:
        transformed = (orig_height - y2, x1, orig_height - y1, x2)
        new_w, new_h = orig_height, orig_width
    elif degrees_cw == 180:
        transformed = (orig_width - x2, orig_height - y2, orig_width - x1, orig_height - y1)
        new_w, new_h = orig_width, orig_height
    elif degrees_cw == 270:
        transformed = (y1, orig_width - x2, y2, orig_width - x1)
        new_w, new_h = orig_height, orig_width
    else:
        transformed = (x1, y1, x2, y2)
        new_w, new_h = orig_width, orig_height
    return clamp_bbox_to_image(transformed, new_w, new_h)


def transform_field_meta_bboxes(
    raw_meta: Mapping[str, object],
    *,
    orig_width: int,
    orig_height: int,
    degrees_cw: RotationDegrees,
    target_page: Literal[1, 2] = 1,
) -> dict[str, object]:
    """Return a copy of raw field_meta with bboxes on target_page transformed for rotation."""
    updated: dict[str, object] = {}
    for key, entry in raw_meta.items():
        if not isinstance(entry, dict):
            updated[key] = entry
            continue
        entry_page = entry.get("page_index")
        effective_page: Literal[1, 2] = 2 if entry_page == 2 else 1
        next_entry = dict(entry)
        if effective_page != target_page:
            updated[key] = next_entry
            continue
        raw_bbox = next_entry.get("bbox")
        if isinstance(raw_bbox, (list, tuple)) and len(raw_bbox) == 4:
            try:
                coords = (
                    float(raw_bbox[0]),
                    float(raw_bbox[1]),
                    float(raw_bbox[2]),
                    float(raw_bbox[3]),
                )
            except (TypeError, ValueError):
                next_entry["bbox"] = None
            else:
                rotated_bbox = rotate_bbox_cw(
                    coords,
                    orig_width=orig_width,
                    orig_height=orig_height,
                    degrees_cw=degrees_cw,
                )
                next_entry["bbox"] = list(rotated_bbox) if rotated_bbox is not None else None
        updated[key] = next_entry
    return updated


def is_vertical_text_layout(boxes: Sequence[tuple[float, float, float, float]]) -> bool:
    """Return True when detected text boxes are predominantly oriented vertically."""
    horiz_count = 0
    vert_count = 0
    horiz_area = 0.0
    vert_area = 0.0
    for x1, y1, x2, y2 in boxes:
        w = max(0.0, x2 - x1)
        h = max(0.0, y2 - y1)
        if w <= 0.0 or h <= 0.0:
            continue
        if max(w, h) / max(1.0, min(w, h)) < _ELONGATED_ASPECT_MIN:
            continue
        area = w * h
        if w >= h:
            horiz_count += 1
            horiz_area += area
        else:
            vert_count += 1
            vert_area += area
    if vert_count >= 3 and vert_count > horiz_count and vert_area > horiz_area * 1.25:
        return True
    return horiz_count == 0 and vert_count >= 2


def decide_180_flip(
    cls_votes: Sequence[tuple[str, float]],
    *,
    min_score: float = 0.75,
    min_votes: int = 4,
    majority_ratio: float = 0.70,
) -> bool:
    """Decide whether horizontal text is upside-down without false-flipping mixed pages."""
    c0 = 0
    c180 = 0
    for label, score in cls_votes:
        if float(score) < min_score:
            continue
        if str(label) == "180":
            c180 += 1
        elif str(label) == "0":
            c0 += 1
    if c0 == 0 and c180 >= 2:
        return True
    total = c0 + c180
    return c180 >= min_votes and total > 0 and (c180 / total) >= majority_ratio


def decide_vertical_rotation_cw(
    cls_votes_after_90_cw: Sequence[tuple[str, float]],
    *,
    min_score: float = 0.70,
) -> Literal[90, 270]:
    """Choose 90 vs 270 CW upright rotation from cls votes on +90 CW test crops."""
    confident = [
        (str(lbl), float(sc))
        for lbl, sc in cls_votes_after_90_cw
        if float(sc) >= min_score
    ]
    votes = (
        confident
        if confident
        else [(str(lbl), float(sc)) for lbl, sc in cls_votes_after_90_cw]
    )
    score_0 = sum(sc for lbl, sc in votes if lbl == "0")
    score_180 = sum(sc for lbl, sc in votes if lbl == "180")
    return 270 if score_180 > score_0 else 90


def _ensure_cls_loaded(engine: Any) -> Any:
    text_cls = getattr(engine, "text_cls", None)
    if text_cls is None:
        loader = getattr(engine, "_load_cls_model", None)
        if callable(loader):
            loader()
            text_cls = getattr(engine, "text_cls", None)
    return text_cls


def _extract_cls_votes(raw_cls: Any) -> list[tuple[str, float]]:
    entries = getattr(raw_cls, "cls_res", raw_cls)
    if not isinstance(entries, (list, tuple)):
        return []
    votes: list[tuple[str, float]] = []
    for item in entries:
        if isinstance(item, (list, tuple)) and len(item) >= 2:
            votes.append((str(item[0]), float(item[1])))
    return votes


def _select_crops(
    bgr: np.ndarray[Any, Any],
    boxes: Sequence[tuple[float, float, float, float]],
    *,
    vertical: bool,
    max_crops: int,
) -> list[np.ndarray[Any, Any]]:
    img_h, img_w = bgr.shape[:2]
    scored_boxes: list[tuple[float, int, int, int, int]] = []
    for box in boxes:
        clamped = clamp_bbox_to_image(box, img_w, img_h)
        if clamped is None:
            continue
        x1, y1, x2, y2 = clamped
        w = x2 - x1
        h = y2 - y1
        if (h > w) != vertical:
            continue
        if max(w, h) < 12.0 or min(w, h) < 8.0:
            continue
        scored_boxes.append((w * h, int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))))

    scored_boxes.sort(key=lambda item: item[0], reverse=True)
    crops: list[np.ndarray[Any, Any]] = []
    for _, ix1, iy1, ix2, iy2 in scored_boxes[:max_crops]:
        if ix2 - ix1 < 8 or iy2 - iy1 < 8:
            continue
        crop = bgr[iy1:iy2, ix1:ix2]
        if vertical:
            crop = np.ascontiguousarray(np.rot90(crop, k=-1))
        crops.append(crop)
    return crops


def detect_rotation_from_boxes(
    engine: Any,
    bgr: np.ndarray[Any, Any],
    boxes: Sequence[tuple[float, float, float, float]],
    *,
    max_crops: int = 24,
) -> RotationDegrees:
    """Detect clockwise rotation (0, 90, 180, 270) needed to orient document upright."""
    if not boxes or getattr(bgr, "size", 0) == 0:
        return 0
    text_cls = _ensure_cls_loaded(engine)
    if not callable(text_cls):
        return 0

    if is_vertical_text_layout(boxes):
        crops = _select_crops(bgr, boxes, vertical=True, max_crops=max_crops)
        if not crops:
            return 90
        votes = _extract_cls_votes(text_cls(crops))
        return decide_vertical_rotation_cw(votes)

    crops = _select_crops(bgr, boxes, vertical=False, max_crops=max_crops)
    if not crops:
        return 0
    votes = _extract_cls_votes(text_cls(crops))
    return 180 if decide_180_flip(votes) else 0
