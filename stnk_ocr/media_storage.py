"""Shared image normalization and safe relative path resolution utilities."""

from __future__ import annotations

import io
from pathlib import Path

from PIL import Image, ImageOps


def pil_to_normalized_jpeg(
    img: Image.Image, *, max_long_edge_px: int, quality: int = 85
) -> tuple[bytes, int, int]:
    """Orient, flatten transparency, cap long edge, and encode as RGB JPEG."""
    transposed = ImageOps.exif_transpose(img)
    rgb: Image.Image | None = None
    resized: Image.Image | None = None
    try:
        if transposed.mode in {"RGBA", "LA", "PA"}:
            background = Image.new("RGB", transposed.size, (255, 255, 255))
            alpha_source = transposed.convert("RGBA")
            try:
                background.paste(alpha_source, mask=alpha_source.getchannel("A"))
            finally:
                alpha_source.close()
            rgb = background
        elif transposed.mode != "RGB":
            rgb = transposed.convert("RGB")
        else:
            rgb = transposed

        width, height = rgb.size
        longest = max(width, height)
        target = rgb
        if longest > max_long_edge_px:
            ratio = max_long_edge_px / float(longest)
            new_size = (max(1, int(round(width * ratio))), max(1, int(round(height * ratio))))
            resized = rgb.resize(new_size, Image.Resampling.LANCZOS)
            target = resized
            width, height = resized.size

        out = io.BytesIO()
        target.save(out, format="JPEG", quality=quality, optimize=True)
        return out.getvalue(), width, height
    finally:
        if resized is not None:
            resized.close()
        if rgb is not None and rgb is not transposed:
            rgb.close()
        if transposed is not img:
            transposed.close()


def resolve_safe_media_path(media_dir: Path, rel_path: str | None) -> Path | None:
    """Resolve a stored relative media path safely inside media_dir."""
    if not rel_path:
        return None
    root = media_dir.resolve()
    candidate = (root / rel_path).resolve()
    if not candidate.is_relative_to(root):
        return None
    return candidate
