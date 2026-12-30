"""Run the reproducible RapidOCR C-03 benchmark from config/benchmark_config.yaml."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import cast

import yaml

from stnk_ocr.config import OcrConfig
from stnk_ocr.ocr_benchmark import (
    BenchmarkMode,
    format_benchmark_summary,
    run_benchmark,
)
from stnk_ocr.ocr_port import HybridOcrVisionAdapter

REPO_ROOT = Path(__file__).resolve().parent.parent


def main(argv: list[str] | None = None) -> int:
    """Load config/benchmark_config.yaml and run the C-03 RapidOCR benchmark."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "config" / "benchmark_config.yaml",
        help="Path to YAML benchmark configuration.",
    )
    args = parser.parse_args(argv)

    raw_cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    manifest_path = REPO_ROOT / str(raw_cfg["corpus"]["samples_manifest"])
    bench_cfg = raw_cfg["benchmark"]

    ocr_cfg = OcrConfig.from_env()
    port = HybridOcrVisionAdapter(ocr_cfg)
    report = run_benchmark(
        manifest_path,
        port,
        run_name=str(bench_cfg["run_name"]),
        mode=cast(BenchmarkMode, str(bench_cfg["mode"])),
        offline_mode=bool(bench_cfg["offline"]),
        auto_escalate=bool(bench_cfg["auto_escalate"]),
        output_dir=REPO_ROOT / str(bench_cfg["output_dir"]),
    )
    print(format_benchmark_summary(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
