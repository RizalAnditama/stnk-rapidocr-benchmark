# STNK RapidOCR Benchmark

Reproducible, local-first Indonesian vehicle registration (STNK/BPKB) OCR extraction pipeline using **RapidOCR**, automatic `0/90/180/270` orientation correction, spatial token parsing, deterministic field normalization, and stratified C-03 benchmarking.

Author: Rizal Anditama (`muhammad.anditama@students.yarsi.ac.id`)

## Publication

None yet. This repository is the public reproducible research capstone showcasing the RapidOCR extraction and C-03 benchmark pipeline on PII-free synthetic data.

## Reproduce the results

Requirements: [Pixi](https://pixi.prefix.dev/latest/) (or Docker) and an internet connection for initial package and RapidOCR ONNX model download. Works on Linux and Windows.

```bash
git clone https://github.com/RizalAnditama/stnk-rapidocr-benchmark.git
cd stnk-rapidocr-benchmark
pixi install --locked
pixi run reproduce
```

`pixi run reproduce` runs:
1. `prepare-data`: verifies `metadata/checksums.sha256` and renders the deterministic synthetic STNK/BPKB corpus under `data/raw/synthetic_c03/`.
2. `benchmark`: runs `HybridOcrVisionAdapter` (offline `rapidocr` mode) across all five C-03 strata via `scripts/run_repro_benchmark.py` and `config/benchmark_config.yaml`.
3. `report`: renders `reports/report.qmd` with Quarto into `reports/report.html` using freshly computed metrics, tables, and figures.

Other entry points: `pixi run test` (unit tests), `pixi run lint` (em-dash guard, Ruff, Mypy), `pixi task list`. A GitHub Action (`.github/workflows/reproduce.yml`) verifies both `pixi install --locked && pixi run reproduce` and the `ubuntu:24.04` Docker container on every push and pull request.

## Container

Build and run inside the exact Ubuntu 24.04 userland pinned to `pixi.lock`:

```bash
docker build --platform linux/amd64 -f containers/Dockerfile \
  --build-arg ENV_NAME=default -t stnk-rapidocr-benchmark:0.1.0 .
docker run --rm --platform linux/amd64 -v "$PWD":/work -w /work \
  --user "$(id -u):$(id -g)" -e HOME=/tmp stnk-rapidocr-benchmark:0.1.0 \
  bash -c "python -m scripts.generate_synthetic_stnk_corpus && python -m scripts.run_repro_benchmark && quarto render reports/report.qmd"
```

See `containers/apptainer.def` for HPC/Apptainer usage.

## Hardware

Designed to run reproducibly on standard 2-4 core CPU Linux or Windows machines (`ubuntu-latest` CI runner using CPU `onnxruntime`, ~1 GB RAM, ~1.2 GB disk for environment + RapidOCR ONNX models, under 1 minute runtime for the 14-sample synthetic benchmark). Optional CUDA GPU acceleration is supported by `HybridOcrVisionAdapter` when `onnxruntime-gpu` is installed on a local GPU host.

## Outputs

| Path | Content |
|------|---------|
| `reports/report.html` | Rendered Quarto report with RapidOCR accuracy, latency, gates, and software versions |
| `results/ocr_benchmark/01_rapidocr_synthetic.json` | Machine-readable per-stratum and per-sample C-03 benchmark metrics |
| `results/ocr_benchmark/01_rapidocr_synthetic.md` | Markdown C-03 benchmark scorecard |
| `data/raw/synthetic_c03/` | Generated PII-free synthetic STNK/BPKB images and `manifest.jsonl` |

## Data

Because real vehicle registration scans contain sensitive personally identifiable information (owner names, addresses, plate numbers, and chassis/engine numbers), this public repository contains **no real vehicle or personal data**. Instead, `metadata/samples.tsv` and `metadata/sources.tsv` define 14 PII-free synthetic STNK/BPKB samples stratified across all five C-03 evaluation categories (`stnk_clean`, `stnk_rot90`, `stnk_degraded`, `profit_dealer`, `identitas_partial`), checksummed in `metadata/checksums.sha256` and rendered deterministically by `scripts/generate_synthetic_stnk_corpus.py`.

## Repository contents

| Path | Purpose |
|------|---------|
| `stnk_ocr/` | RapidOCR adapter, 0/90/180/270 orientation detector, spatial parser, deterministic normalizer, C-03 evaluator |
| `config/` | Benchmark YAML configuration (`benchmark_config.yaml`) |
| `containers/` | `Dockerfile` (built from `pixi.lock`) and Apptainer recipe |
| `metadata/` | Synthetic sample table (`samples.tsv`), data sources (`sources.tsv`), SHA-256 checksums (`checksums.sha256`) |
| `scripts/` | Synthetic corpus generator, benchmark CLI, em-dash check |
| `notebooks/` | Exploratory Jupyter notebook (`explore-rapidocr.ipynb`, outputs cleared) |
| `reports/` | Quarto report source (`report.qmd`) |
| `docs/` | Architecture and reproducibility decision log |
| `tests/` | Unit tests for orientation, parsing, normalization, C-03 metrics/gates, and checksum validation |
| `data/`, `results/` | Generated data and benchmark scorecards (gitignored) |

## Cite

See `CITATION.cff` (GitHub shows a "Cite this repository" button).

## License

Code: MIT, see `LICENSE`. Report text and figures: CC BY 4.0.

## Contact

Questions and issues: open an issue on <https://github.com/RizalAnditama/stnk-rapidocr-benchmark/issues>.
