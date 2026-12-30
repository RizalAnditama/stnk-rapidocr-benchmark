"""Runtime configuration for STNK RapidOCR extraction and benchmarking."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


@dataclass(frozen=True)
class OcrConfig:
    """Paths and optional DeepSeek fallback settings for STNK OCR extraction."""

    data_dir: Path
    deepseek_api_key: str = ""
    deepseek_base_url: str = "https://api.deepseek.com"
    deepseek_model: str = "deepseek-flash"
    deepseek_reasoning_effort: str = "none"

    @classmethod
    def from_env(cls) -> OcrConfig:
        """Build default configuration rooted on the repository data directory."""
        data_dir = Path(os.environ.get("STNK_OCR_DATA_DIR", str(REPO_ROOT / "data")))
        return cls(
            data_dir=data_dir,
            deepseek_api_key=os.environ.get("DEEPSEEK_API_KEY", "").strip(),
            deepseek_base_url=os.environ.get(
                "STNK_OCR_DEEPSEEK_BASE_URL", "https://api.deepseek.com"
            ).rstrip("/"),
            deepseek_model=os.environ.get("STNK_OCR_DEEPSEEK_MODEL", "deepseek-flash").strip()
            or "deepseek-flash",
            deepseek_reasoning_effort=os.environ.get(
                "STNK_OCR_DEEPSEEK_REASONING_EFFORT", "none"
            ).strip(),
        )
