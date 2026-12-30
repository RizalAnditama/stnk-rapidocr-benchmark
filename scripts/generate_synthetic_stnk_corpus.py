"""Generate deterministic synthetic STNK/BPKB corpus from metadata/samples.tsv."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from pathlib import Path
from typing import Literal, cast

import matplotlib as mpl
import yaml
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from stnk_ocr.ocr_benchmark import BenchmarkSample, BenchmarkStratum
from stnk_ocr.ocr_types import RotationDegrees
from stnk_ocr.stnk_normalizer import STNK_FIELD_NAMES
from stnk_ocr.stnk_orientation import rotate_pil_cw

REPO_ROOT = Path(__file__).resolve().parent.parent

_MODEL_BY_JENIS: dict[str, str] = {
    "MOBIL PENUMPANG": "MINIBUS",
    "MOBIL BARANG": "PICK UP",
    "SEPEDA MOTOR": "SCOOTER",
}


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_input_checksums(checksums_path: Path, repo_root: Path) -> list[str]:
    """Verify SHA-256 checksums of committed configuration and metadata inputs."""
    if not checksums_path.is_file():
        raise FileNotFoundError(f"Missing checksums manifest: {checksums_path}")
    verified: list[str] = []
    for line_no, raw_line in enumerate(
        checksums_path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            raise ValueError(f"Malformed checksum line {line_no}: {raw_line!r}")
        expected_hash, rel_path = parts[0].strip().lower(), parts[1].strip()
        target = (repo_root / rel_path).resolve()
        if not target.is_file():
            raise FileNotFoundError(f"Checksummed input missing: {rel_path}")
        actual_hash = _sha256_file(target)
        if actual_hash != expected_hash:
            raise ValueError(
                f"Checksum mismatch for {rel_path}: expected {expected_hash}, got {actual_hash}"
            )
        verified.append(rel_path)
    return verified


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        Path(mpl.get_data_path()) / "fonts" / "ttf" / "DejaVuSans-Bold.ttf",
        Path(mpl.get_data_path()) / "fonts" / "ttf" / "DejaVuSans.ttf",
        Path("C:/Windows/Fonts/arial.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
    ]
    for candidate in candidates:
        if candidate.is_file():
            return ImageFont.truetype(str(candidate), size=size)
    return ImageFont.load_default(size=size)


def _render_stnk_image(
    row: dict[str, str],
    *,
    width: int,
    height: int,
    rng: random.Random,
) -> Image.Image:
    stratum = row["stratum"]
    is_degraded = row["degraded"].strip().lower() == "true"
    rotation_cw = cast(RotationDegrees, int(row["rotation_cw"]))
    bg = (232, 234, 238) if is_degraded else (250, 250, 248)
    ink = (75, 78, 82) if is_degraded else (20, 22, 26)

    img = Image.new("RGB", (width, height), bg)
    draw = ImageDraw.Draw(img)
    title_font = _load_font(30)
    body_font = _load_font(25)

    merk, _, tipe = row["merk_type"].partition(" ")
    jenis_canon = row["jenis_model"].strip()
    model_sub = _MODEL_BY_JENIS.get(jenis_canon, "MINIBUS")

    if stratum == "identitas_partial":
        draw.text((70, 50), "II. IDENTITAS KENDARAAN", fill=ink, font=title_font)
        draw.text((70, 100), f"NOMOR REGISTRASI : {row['polisi']}", fill=ink, font=body_font)
        lines = [
            f"1. MEREK : {merk}",
            f"2. TIPE : {tipe or merk}",
            f"3. JENIS : {jenis_canon}",
            f"4. MODEL : {model_sub}",
            f"5. TAHUN PEMBUATAN : {row['tahun']}",
            f"6. WARNA : {row['warna']}",
        ]
        y = 185
        for line in lines:
            draw.text((70, y), line, fill=ink, font=body_font)
            y += 90
    else:
        if stratum == "profit_dealer":
            header = "DOKUMEN PERSYARATAN REGISTRASI PERTAMA - FAKTUR KENDARAAN"
        else:
            header = "SURAT TANDA NOMOR KENDARAAN BERMOTOR (SINTETIS)"
        draw.text((60, 40), header, fill=ink, font=title_font)

        left_lines = [
            f"NOMOR REGISTRASI : {row['polisi']}",
            f"NAMA PEMILIK : {row['nama']}",
            f"ALAMAT : {row['alamat']}",
            f"MERK : {merk}",
            f"TIPE : {tipe or merk}",
            f"JENIS : {jenis_canon}",
            f"MODEL : {model_sub}",
            f"TAHUN PEMBUATAN : {row['tahun']}",
        ]
        right_lines = [
            f"WARNA : {row['warna']}",
            f"NOMOR RANGKA : MHSYN00000000{row['no_rangka']}",
            f"NOMOR MESIN : ENSYN0000{row['no_mesin']}",
        ]
        y = 120
        for line in left_lines:
            draw.text((60, y), line, fill=ink, font=body_font)
            y += 88
        y = 160
        for line in right_lines:
            draw.text((760, y), line, fill=ink, font=body_font)
            y += 110

    if is_degraded:
        for _ in range(180):
            x0 = rng.randint(0, width - 20)
            y0 = rng.randint(0, height - 4)
            draw.line((x0, y0, x0 + rng.randint(4, 18), y0), fill=(175, 175, 175), width=1)
        img = img.filter(ImageFilter.GaussianBlur(radius=1.35))

    if rotation_cw != 0:
        rotated = rotate_pil_cw(img, rotation_cw)
        img.close()
        return rotated
    return img


def generate_corpus(
    *,
    config_path: Path,
    samples_tsv: Path,
    checksums_path: Path,
    repo_root: Path,
) -> Path:
    """Verify input checksums and generate synthetic C-03 STNK corpus and manifest.jsonl."""
    verify_input_checksums(checksums_path, repo_root)
    config_data = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    corpus_cfg = config_data["corpus"]

    seed = int(corpus_cfg["seed"])
    width = int(corpus_cfg["image_width"])
    height = int(corpus_cfg["image_height"])
    quality = int(corpus_cfg["jpeg_quality"])
    manifest_rel = str(corpus_cfg["samples_manifest"])
    manifest_path = (repo_root / manifest_rel).resolve()
    output_dir = manifest_path.parent
    images_dir = output_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(seed)
    samples: list[BenchmarkSample] = []
    generated_hashes: list[str] = []

    with samples_tsv.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        for idx, row in enumerate(reader, start=1):
            sample_id = row["sample_id"].strip()
            stratum = cast(BenchmarkStratum, row["stratum"].strip())
            rel_img = f"images/{sample_id}.jpg"
            img_path = output_dir / rel_img
            img = _render_stnk_image(row, width=width, height=height, rng=rng)
            try:
                img.save(img_path, format="JPEG", quality=quality)
            finally:
                img.close()

            rel_from_root = img_path.relative_to(repo_root).as_posix()
            generated_hashes.append(f"{_sha256_file(img_path)}  {rel_from_root}")
            ground_truth = {field: row[field].strip() for field in STNK_FIELD_NAMES}
            slice_digits: Literal[4, 6] = 6 if int(row["slice_digits"]) == 6 else 4
            samples.append(
                BenchmarkSample(
                    sample_id=sample_id,
                    stratum=stratum,
                    image_rel_path=rel_img,
                    source_record_id=idx,
                    ground_truth=ground_truth,
                    slice_digits=slice_digits,
                )
            )

    manifest_lines = [json.dumps(s.to_dict(), ensure_ascii=False) for s in samples]
    manifest_path.write_text("\n".join(manifest_lines) + "\n", encoding="utf-8")
    (output_dir / "README.md").write_text(
        "# Synthetic C-03 Corpus\n\n"
        "Generated automatically by `scripts/generate_synthetic_stnk_corpus.py`. "
        "Do not edit or commit.\n",
        encoding="utf-8",
    )

    processed_dir = repo_root / "data" / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)
    (processed_dir / "synthetic_c03_checksums.sha256").write_text(
        "\n".join(generated_hashes) + "\n",
        encoding="utf-8",
    )
    return manifest_path


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint to verify input checksums and generate synthetic STNK images."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "config" / "benchmark_config.yaml",
        help="Path to benchmark configuration YAML.",
    )
    parser.add_argument(
        "--samples",
        type=Path,
        default=REPO_ROOT / "metadata" / "samples.tsv",
        help="Path to metadata/samples.tsv.",
    )
    parser.add_argument(
        "--checksums",
        type=Path,
        default=REPO_ROOT / "metadata" / "checksums.sha256",
        help="Path to metadata/checksums.sha256.",
    )
    args = parser.parse_args(argv)
    manifest_path = generate_corpus(
        config_path=args.config,
        samples_tsv=args.samples,
        checksums_path=args.checksums,
        repo_root=REPO_ROOT,
    )
    print(f"Verified inputs and generated synthetic C-03 corpus at {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
