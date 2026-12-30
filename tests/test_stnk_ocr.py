"""Unit tests for STNK RapidOCR orientation, parsing, normalization, and C-03 benchmark."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from scripts.generate_synthetic_stnk_corpus import generate_corpus, verify_input_checksums
from stnk_ocr.ocr_benchmark import (
    BENCHMARK_STRATA,
    BenchmarkSample,
    SampleEvaluation,
    compute_stratum_metrics,
    evaluate_benchmark_gates,
    levenshtein_distance,
    load_benchmark_manifest,
    run_benchmark,
)
from stnk_ocr.ocr_port import EngineName, OcrToken, StnkExtractionResult
from stnk_ocr.stnk_normalizer import STNK_FIELD_NAMES, RawStnkField, normalize_stnk_fields
from stnk_ocr.stnk_orientation import (
    clamp_bbox_to_image,
    decide_180_flip,
    decide_vertical_rotation_cw,
    is_vertical_text_layout,
    rotate_bbox_cw,
)
from stnk_ocr.stnk_parser import parse_stnk_ocr_tokens


class _FakeOcrPort:
    def __init__(
        self,
        *,
        rapid_by_bytes: dict[bytes, StnkExtractionResult] | None = None,
        deepseek_by_bytes: dict[bytes, StnkExtractionResult] | None = None,
    ) -> None:
        self._rapid = rapid_by_bytes or {}
        self._deepseek = deepseek_by_bytes or {}
        self.calls: list[tuple[EngineName, bytes]] = []

    def extract_stnk(
        self, image_bytes: bytes, *, engine: EngineName
    ) -> StnkExtractionResult:
        self.calls.append((engine, image_bytes))
        if engine == "deepseek":
            return self._deepseek[image_bytes]
        return self._rapid[image_bytes]


def _raw_fields(
    values: dict[str, tuple[str | None, float, tuple[float, float, float, float] | None]]
) -> dict[str, RawStnkField]:
    return {
        k: RawStnkField(value=v, confidence=c, bbox=b, raw_text=v)
        for k, (v, c, b) in values.items()
    }


def test_orientation_heuristics_and_bbox_rotation() -> None:
    vert_boxes = [(10.0, 20.0, 30.0, 140.0), (50.0, 20.0, 70.0, 160.0), (90.0, 30.0, 110.0, 150.0)]
    horiz_boxes = [(20.0, 10.0, 140.0, 30.0), (20.0, 50.0, 160.0, 70.0), (30.0, 90.0, 150.0, 110.0)]
    assert is_vertical_text_layout(vert_boxes) is True
    assert is_vertical_text_layout(horiz_boxes) is False

    assert decide_180_flip([("180", 0.92), ("180", 0.89), ("180", 0.91), ("180", 0.95)]) is True
    assert decide_180_flip([("0", 0.92), ("0", 0.89), ("180", 0.80)]) is False
    assert decide_vertical_rotation_cw([("0", 0.91), ("0", 0.88)]) == 90
    assert decide_vertical_rotation_cw([("180", 0.91), ("180", 0.88)]) == 270

    rot = rotate_bbox_cw((10.0, 20.0, 50.0, 40.0), orig_width=200, orig_height=100, degrees_cw=90)
    assert rot == (60.0, 10.0, 80.0, 50.0)
    assert clamp_bbox_to_image((-5.0, 10.0, 250.0, 90.0), 200, 100) == (0.0, 10.0, 200.0, 90.0)


def test_bilingual_stnk_parser_and_normalizer() -> None:
    tokens = [
        OcrToken("NRKB", (40, 40, 110, 64), 0.95),
        OcrToken("B 1001 SYN", (330, 40, 470, 64), 0.95),
        OcrToken("NAMA PEMILIK", (40, 110, 200, 134), 0.95),
        OcrToken("PT CONTOH LOGISTIK", (330, 110, 570, 134), 0.94),
        OcrToken("NAME OF OWNER", (40, 138, 190, 158), 0.90),
        OcrToken("NOMOR RANGKA", (700, 110, 860, 134), 0.95),
        OcrToken("MHSYN000000001001", (1020, 110, 1270, 134), 0.93),
        OcrToken("ALAMAT", (40, 180, 130, 204), 0.95),
        OcrToken("JL CONTOH NO 1", (330, 180, 550, 204), 0.92),
        OcrToken("NOMOR MESIN", (700, 180, 880, 204), 0.95),
        OcrToken("ENSYN00005001", (1020, 180, 1220, 204), 0.93),
        OcrToken("MERK", (40, 250, 110, 274), 0.95),
        OcrToken("T0YOTA", (330, 250, 430, 274), 0.91),
        OcrToken("TIPE", (40, 310, 110, 334), 0.95),
        OcrToken("AVANZA 1.3 G", (330, 310, 500, 334), 0.93),
        OcrToken("JENIS", (40, 370, 110, 394), 0.95),
        OcrToken("MOBIL PENUMPANG", (330, 370, 520, 394), 0.94),
        OcrToken("MODEL", (40, 430, 110, 454), 0.95),
        OcrToken("MINIBUS", (330, 430, 440, 454), 0.94),
        OcrToken("TAHUN PEMBUATAN", (40, 490, 250, 514), 0.95),
        OcrToken("2022", (330, 490, 400, 514), 0.96),
        OcrToken("WARNA", (700, 250, 780, 274), 0.95),
        OcrToken("H1TAM", (1020, 250, 1100, 274), 0.92),
    ]
    parsed = parse_stnk_ocr_tokens(tokens)
    norm = normalize_stnk_fields(
        parsed.fields,
        slice_digits=4,
        is_new_vehicle_doc=parsed.is_new_vehicle_doc,
        has_partial_identity_marker=parsed.has_partial_identity_marker,
        document_type=parsed.document_type,
    )
    assert norm.document_type == "STNK"
    assert norm.fields["polisi"] == "B 1001 SYN"
    assert norm.fields["merk_type"] == "TOYOTA AVANZA 1.3 G"
    assert norm.fields["jenis_model"] == "MOBIL PENUMPANG"
    assert norm.fields["warna"] == "HITAM"
    assert norm.fields["no_rangka"] == "1001"
    assert norm.fields["no_mesin"] == "5001"
    assert norm.raw_ocr_metadata["full_no_rangka"] == "MHSYN000000001001"
    assert norm.needs_escalation is False


def test_benchmark_metrics_gates_and_hybrid_routing(tmp_path: Path) -> None:
    assert levenshtein_distance("B 1009 SYN", "B 1001 SYN") == 1
    box = (10.0, 10.0, 80.0, 30.0)
    b_clean = b"clean-img"
    b_deg = b"deg-img"

    gt_clean = {
        "nama": "PT SATU",
        "alamat": "JL SATU",
        "polisi": "B 1001 SYN",
        "merk_type": "TOYOTA AVANZA",
        "jenis_model": "MOBIL PENUMPANG",
        "tahun": "2022",
        "warna": "HITAM",
        "no_rangka": "1001",
        "no_mesin": "5001",
    }
    gt_deg = {**gt_clean, "polisi": "B 3001 SYN", "no_rangka": "3001", "no_mesin": "7001"}

    s_clean = BenchmarkSample("stnk_clean_001", "stnk_clean", "images/c.jpg", 1, gt_clean)
    s_deg = BenchmarkSample("stnk_degraded_001", "stnk_degraded", "images/d.jpg", 2, gt_deg)
    (tmp_path / "images").mkdir()
    (tmp_path / "images" / "c.jpg").write_bytes(b_clean)
    (tmp_path / "images" / "d.jpg").write_bytes(b_deg)
    manifest_path = tmp_path / "manifest.jsonl"
    manifest_path.write_text(
        json.dumps(s_clean.to_dict()) + "\n" + json.dumps(s_deg.to_dict()) + "\n",
        encoding="utf-8",
    )

    port = _FakeOcrPort(
        rapid_by_bytes={
            b_clean: StnkExtractionResult(
                engine_used="rapidocr",
                fields=_raw_fields({k: (v, 0.96, box) for k, v in gt_clean.items()}),
            ),
            b_deg: StnkExtractionResult(
                engine_used="rapidocr",
                fields=_raw_fields(
                    {
                        **{k: (v, 0.92, box) for k, v in gt_deg.items()},
                        "no_mesin": (None, 0.0, None),
                    }
                ),
            ),
        },
        deepseek_by_bytes={
            b_deg: StnkExtractionResult(
                engine_used="deepseek",
                fields=_raw_fields({k: (v, 0.94, None) for k, v in gt_deg.items()}),
            )
        },
    )

    report = run_benchmark(
        manifest_path,
        port,
        run_name="unit_hybrid",
        mode="hybrid",
        offline_mode=False,
        auto_escalate=True,
        output_dir=tmp_path / "runs",
    )
    assert report.sample_count == 2
    assert report.overall.escalation_rate == 0.5
    assert report.overall.zero_edit_rate == 1.0
    assert (tmp_path / "runs" / "unit_hybrid.json").is_file()
    assert (tmp_path / "runs" / "unit_hybrid.md").is_file()

    empty_gates, ft_open = evaluate_benchmark_gates(compute_stratum_metrics([]), {}, [])
    assert ft_open is False
    assert all(not g.passed for g in empty_gates)
    assert isinstance(SampleEvaluation, type)


def test_generate_synthetic_corpus_and_checksum_validation(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parent.parent
    verified = verify_input_checksums(repo_root / "metadata" / "checksums.sha256", repo_root)
    assert set(verified) == {
        "config/benchmark_config.yaml",
        "metadata/samples.tsv",
        "metadata/sources.tsv",
    }

    (tmp_path / "metadata").mkdir()
    (tmp_path / "config").mkdir()
    (tmp_path / "metadata" / "samples.tsv").write_bytes(
        (repo_root / "metadata" / "samples.tsv").read_bytes()
    )
    (tmp_path / "metadata" / "sources.tsv").write_bytes(
        (repo_root / "metadata" / "sources.tsv").read_bytes()
    )
    manifest_out = tmp_path / "data" / "raw" / "synthetic_c03" / "manifest.jsonl"
    (tmp_path / "config" / "benchmark_config.yaml").write_text(
        f"""corpus:
  seed: 20261230
  image_width: 1400
  image_height: 900
  jpeg_quality: 92
  samples_manifest: {manifest_out.as_posix()}
""",
        encoding="utf-8",
    )
    lines = []
    for rel in ("config/benchmark_config.yaml", "metadata/samples.tsv", "metadata/sources.tsv"):
        digest = hashlib.sha256((tmp_path / rel).read_bytes()).hexdigest()
        lines.append(f"{digest}  {rel}")
    sums = tmp_path / "metadata" / "checksums.sha256"
    sums.write_text("\n".join(lines) + "\n", encoding="utf-8")

    generated = generate_corpus(
        config_path=tmp_path / "config" / "benchmark_config.yaml",
        samples_tsv=tmp_path / "metadata" / "samples.tsv",
        checksums_path=sums,
        repo_root=tmp_path,
    )
    samples = load_benchmark_manifest(generated)
    assert len(samples) == 14
    assert {s.stratum for s in samples} == set(BENCHMARK_STRATA)
    for field_name in STNK_FIELD_NAMES:
        assert all(field_name in s.ground_truth for s in samples)

    (tmp_path / "metadata" / "samples.tsv").write_text("tampered\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Checksum mismatch"):
        verify_input_checksums(sums, tmp_path)
