"""Stratified C-03 STNK OCR benchmark evaluator and pass-gate reporter."""

from __future__ import annotations

import json
import math
import re
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, cast

from stnk_ocr.media_storage import resolve_safe_media_path
from stnk_ocr.ocr_port import EngineName, OcrVisionPort, StnkExtractionResult
from stnk_ocr.stnk_normalizer import (
    STNK_FIELD_NAMES,
    NormalizedStnkRecord,
    RawStnkField,
    clean_stnk_field_value,
    normalize_stnk_fields,
)

BenchmarkStratum = Literal[
    "stnk_clean",
    "stnk_rot90",
    "stnk_degraded",
    "profit_dealer",
    "identitas_partial",
]
BenchmarkMode = Literal["rapidocr", "deepseek", "hybrid"]

BENCHMARK_STRATA: tuple[BenchmarkStratum, ...] = (
    "stnk_clean",
    "stnk_rot90",
    "stnk_degraded",
    "profit_dealer",
    "identitas_partial",
)
VALID_MODES: frozenset[str] = frozenset({"rapidocr", "deepseek", "hybrid"})
CRITICAL_FIELDS: tuple[str, ...] = ("polisi", "no_rangka", "no_mesin")
REQUIRED_STNK_FIELDS: tuple[str, ...] = (
    "nama",
    "polisi",
    "merk_type",
    "jenis_model",
    "no_rangka",
    "no_mesin",
)
_VALID_STRATA: frozenset[str] = frozenset(BENCHMARK_STRATA)
_RUN_NAME_RE = re.compile(r"^[A-Za-z0-9._-]+$")


def _parse_slice_digits(raw_value: object, *, strict: bool) -> Literal[4, 6]:
    if raw_value is None:
        if strict:
            raise ValueError("slice_digits cannot be null")
        return 4
    if isinstance(raw_value, bool) or not isinstance(raw_value, (int, float, str)):
        if strict:
            raise ValueError(f"Invalid slice_digits: {raw_value!r}")
        return 4
    try:
        parsed = int(raw_value)
    except (TypeError, ValueError) as exc:
        if strict:
            raise ValueError(f"Invalid slice_digits: {raw_value!r}") from exc
        return 4
    if parsed == 6:
        return 6
    if parsed == 4 or not strict:
        return 4
    raise ValueError(f"Unsupported slice_digits {parsed}; expected 4 or 6")


def _require_non_empty_str(data: Mapping[str, Any], key: str) -> str:
    raw = data.get(key)
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"Benchmark sample {key!r} must be a non-empty string")
    return raw.strip()


@dataclass(frozen=True)
class BenchmarkSample:
    """Single benchmark image and its verified 9-field ground truth."""

    sample_id: str
    stratum: BenchmarkStratum
    image_rel_path: str
    source_record_id: int
    ground_truth: dict[str, str]
    slice_digits: Literal[4, 6] = 4

    def to_dict(self) -> dict[str, object]:
        """Serialize sample metadata for JSONL manifest storage."""
        return {
            "sample_id": self.sample_id,
            "stratum": self.stratum,
            "image_rel_path": self.image_rel_path,
            "source_record_id": self.source_record_id,
            "ground_truth": dict(self.ground_truth),
            "slice_digits": self.slice_digits,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> BenchmarkSample:
        """Deserialize and validate a sample entry from manifest JSONL."""
        sample_id = _require_non_empty_str(data, "sample_id")
        image_rel_path = _require_non_empty_str(data, "image_rel_path")

        stratum_raw = data.get("stratum")
        if not isinstance(stratum_raw, str) or stratum_raw not in _VALID_STRATA:
            raise ValueError(f"Unsupported benchmark stratum: {stratum_raw!r}")

        raw_rec_id = data.get("source_record_id")
        if isinstance(raw_rec_id, bool) or not isinstance(raw_rec_id, int):
            raise ValueError(f"Invalid source_record_id: {raw_rec_id!r}")

        raw_gt = data.get("ground_truth")
        if not isinstance(raw_gt, Mapping):
            raise ValueError("Benchmark sample ground_truth must be a mapping")
        missing_keys = [field for field in STNK_FIELD_NAMES if field not in raw_gt]
        if missing_keys:
            raise ValueError(f"Benchmark sample missing ground_truth keys: {missing_keys}")
        ground_truth = {
            field: clean_stnk_field_value(
                str(raw_gt[field]) if raw_gt[field] is not None else None
            )
            for field in STNK_FIELD_NAMES
        }
        slice_digits = _parse_slice_digits(data.get("slice_digits", 4), strict=True)
        return cls(
            sample_id=sample_id,
            stratum=cast(BenchmarkStratum, stratum_raw),
            image_rel_path=image_rel_path,
            source_record_id=raw_rec_id,
            ground_truth=ground_truth,
            slice_digits=slice_digits,
        )


def load_benchmark_manifest(manifest_path: Path) -> list[BenchmarkSample]:
    """Load and validate frozen BenchmarkSample entries from a JSONL manifest."""
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Benchmark manifest not found: {manifest_path}")
    samples: list[BenchmarkSample] = []
    seen_ids: set[str] = set()
    lines = manifest_path.read_text(encoding="utf-8").splitlines()
    for line_no, raw_line in enumerate(lines, start=1):
        text = raw_line.strip()
        if not text:
            continue
        try:
            payload = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Manifest line {line_no}: invalid JSON ({exc})") from exc
        if not isinstance(payload, dict):
            raise ValueError(f"Manifest line {line_no}: entry must be a JSON object")
        try:
            sample = BenchmarkSample.from_dict(payload)
        except ValueError as exc:
            raise ValueError(f"Manifest line {line_no}: {exc}") from exc
        if sample.sample_id in seen_ids:
            raise ValueError(
                f"Manifest line {line_no}: duplicate sample_id {sample.sample_id!r}"
            )
        seen_ids.add(sample.sample_id)
        samples.append(sample)
    return samples


@dataclass(frozen=True)
class SampleEvaluation:
    """Per-sample extraction, exact match, CER, latency split, and bbox results."""

    sample_id: str
    stratum: BenchmarkStratum
    engine_used: EngineName
    escalated: bool
    latency_ms: float
    predicted_fields: dict[str, str]
    field_matches: dict[str, bool]
    field_edit_distances: dict[str, int]
    field_gt_lengths: dict[str, int]
    zero_edit_required: bool
    present_gt_fields: int
    boxed_present_fields: int
    warning: str | None = None
    local_latency_ms: float | None = None
    deepseek_latency_ms: float | None = None
    local_field_matches: dict[str, bool] | None = None


@dataclass(frozen=True)
class BenchmarkGateResult:
    """Outcome of one quantitative C-03 benchmark pass/fail gate."""

    name: str
    passed: bool
    detail: str


@dataclass(frozen=True)
class StratumMetrics:
    """Aggregated accuracy, CER, bbox coverage, escalation, latency, and gates."""

    sample_count: int
    field_exact_match: dict[str, float]
    critical_cer: dict[str, float | None]
    zero_edit_rate: float
    bbox_coverage_rate: float
    escalation_rate: float
    latency_p50_ms: float
    latency_p95_ms: float
    latency_mean_ms: float
    gates: list[BenchmarkGateResult]
    gate_passed: bool


@dataclass(frozen=True)
class BenchmarkReport:
    """Complete C-03 benchmark scorecard across overall, strata, and pass gates."""

    run_name: str
    mode: BenchmarkMode
    offline_mode: bool
    auto_escalate: bool
    created_at_utc: str
    sample_count: int
    cold_start_ms: float | None
    local_warm_p95_ms: float | None
    deepseek_p95_ms: float | None
    overall: StratumMetrics
    by_stratum: dict[str, StratumMetrics]
    gates: list[BenchmarkGateResult]
    finetune_gate_open: bool
    samples: list[SampleEvaluation]

    def to_dict(self) -> dict[str, object]:
        """Serialize full report to JSON-compatible dictionary."""
        return asdict(self)


def levenshtein_distance(source: str, target: str) -> int:
    """Compute exact Levenshtein edit distance between two strings."""
    if source == target:
        return 0
    if len(source) < len(target):
        source, target = target, source
    if not target:
        return len(source)

    previous = list(range(len(target) + 1))
    for i, sc in enumerate(source):
        current = [i + 1]
        for j, tc in enumerate(target):
            cost = 0 if sc == tc else 1
            current.append(min(current[-1] + 1, previous[j + 1] + 1, previous[j] + cost))
        previous = current
    return previous[-1]


def _percentile(sorted_values: Sequence[float], pct: float) -> float:
    if not sorted_values:
        return 0.0
    idx = max(0, min(len(sorted_values) - 1, math.ceil((pct / 100.0) * len(sorted_values)) - 1))
    return float(sorted_values[idx])


def _validate_run_config(mode: str, offline_mode: bool) -> BenchmarkMode:
    if mode not in VALID_MODES:
        raise ValueError(f"Unsupported benchmark mode: {mode!r}")
    if mode == "deepseek" and offline_mode:
        raise ValueError("Cannot run deepseek-only benchmark while offline_mode=True")
    return cast(BenchmarkMode, mode)


def _merge_fallback_boxes(
    primary: Mapping[str, RawStnkField],
    fallback_boxes: Mapping[str, tuple[float, float, float, float] | None],
) -> dict[str, RawStnkField]:
    merged: dict[str, RawStnkField] = {}
    for field_name in STNK_FIELD_NAMES:
        raw_field = primary.get(field_name, RawStnkField())
        bbox = raw_field.bbox if raw_field.bbox is not None else fallback_boxes.get(field_name)
        merged[field_name] = RawStnkField(
            value=raw_field.value,
            confidence=raw_field.confidence,
            bbox=bbox,
            raw_text=raw_field.raw_text,
        )
    return merged


def evaluate_benchmark_sample(
    sample: BenchmarkSample,
    image_bytes: bytes,
    ocr_port: OcrVisionPort,
    *,
    mode: BenchmarkMode,
    offline_mode: bool = False,
    auto_escalate: bool = True,
) -> SampleEvaluation:
    """Run extraction + normalization on one sample and score per-field metrics."""
    validated_mode = _validate_run_config(mode, offline_mode)
    gt_clean = {
        field: clean_stnk_field_value(sample.ground_truth.get(field))
        for field in STNK_FIELD_NAMES
    }

    escalated = False
    warning: str | None = None
    local_latency_ms: float | None = None
    deepseek_latency_ms: float | None = None
    local_field_matches: dict[str, bool] | None = None
    engine_used: EngineName
    normalized: NormalizedStnkRecord

    if validated_mode == "deepseek":
        ds_started = time.perf_counter()
        try:
            ds_res = ocr_port.extract_stnk(image_bytes, engine="deepseek")
            normalized = normalize_stnk_fields(
                ds_res.fields,
                slice_digits=sample.slice_digits,
                is_new_vehicle_doc=ds_res.is_new_vehicle_doc,
                has_partial_identity_marker=ds_res.has_partial_identity_marker,
            )
            engine_used = ds_res.engine_used
            warning = ds_res.warning
        except Exception as exc:
            normalized = normalize_stnk_fields({}, slice_digits=sample.slice_digits)
            engine_used = "deepseek"
            warning = f"DeepSeek error: {exc}"
        deepseek_latency_ms = round((time.perf_counter() - ds_started) * 1000.0, 2)
    else:
        local_started = time.perf_counter()
        try:
            rapid_res = ocr_port.extract_stnk(image_bytes, engine="rapidocr")
        except Exception as exc:
            rapid_res = StnkExtractionResult(
                fields={},
                engine_used="rapidocr",
                warning=f"RapidOCR error: {exc}",
            )
        normalized = normalize_stnk_fields(
            rapid_res.fields,
            slice_digits=sample.slice_digits,
            is_new_vehicle_doc=rapid_res.is_new_vehicle_doc,
            has_partial_identity_marker=rapid_res.has_partial_identity_marker,
            document_type=rapid_res.document_type,
            warna_tnkb=rapid_res.warna_tnkb,
        )
        local_latency_ms = round((time.perf_counter() - local_started) * 1000.0, 2)
        local_field_matches = {
            field: clean_stnk_field_value(normalized.fields.get(field)) == gt_clean[field]
            for field in STNK_FIELD_NAMES
        }
        engine_used = rapid_res.engine_used
        warning = rapid_res.warning

        if (
            validated_mode == "hybrid"
            and auto_escalate
            and not offline_mode
            and normalized.needs_escalation
        ):
            rapid_boxes = {
                name: detail.bbox for name, detail in normalized.field_meta.items()
            }
            ds_image_bytes = (
                rapid_res.oriented_image.jpeg_bytes
                if rapid_res.oriented_image is not None
                else image_bytes
            )
            ds_started = time.perf_counter()
            try:
                ds_res = ocr_port.extract_stnk(ds_image_bytes, engine="deepseek")
                merged = _merge_fallback_boxes(ds_res.fields, rapid_boxes)
                normalized = normalize_stnk_fields(
                    merged,
                    slice_digits=sample.slice_digits,
                    is_new_vehicle_doc=ds_res.is_new_vehicle_doc,
                    has_partial_identity_marker=ds_res.has_partial_identity_marker,
                    document_type=rapid_res.document_type,
                    warna_tnkb=rapid_res.warna_tnkb,
                )
                engine_used = ds_res.engine_used
                warning = ds_res.warning
                escalated = True
            except Exception as exc:
                warning = f"DeepSeek escalation failed ({exc}); using RapidOCR output."
            deepseek_latency_ms = round((time.perf_counter() - ds_started) * 1000.0, 2)
        elif (
            validated_mode == "hybrid"
            and offline_mode
            and normalized.needs_escalation
            and not warning
        ):
            warning = "Offline Mode active: DeepSeek escalation skipped."

    latency_ms = round((local_latency_ms or 0.0) + (deepseek_latency_ms or 0.0), 2)

    predicted_fields = {
        field: clean_stnk_field_value(normalized.fields.get(field))
        for field in STNK_FIELD_NAMES
    }
    field_matches = {
        field: predicted_fields[field] == gt_clean[field] for field in STNK_FIELD_NAMES
    }

    field_edit_distances: dict[str, int] = {}
    field_gt_lengths: dict[str, int] = {}
    for field in CRITICAL_FIELDS:
        gt_val = gt_clean[field]
        if gt_val == "-":
            field_edit_distances[field] = 0
            field_gt_lengths[field] = 0
        else:
            pred_cmp = "" if predicted_fields[field] == "-" else predicted_fields[field]
            field_edit_distances[field] = levenshtein_distance(pred_cmp, gt_val)
            field_gt_lengths[field] = len(gt_val)

    zero_edit_required = all(field_matches[field] for field in REQUIRED_STNK_FIELDS)
    present_gt_fields = sum(1 for field in STNK_FIELD_NAMES if gt_clean[field] != "-")
    boxed_present_fields = sum(
        1
        for field in STNK_FIELD_NAMES
        if gt_clean[field] != "-" and normalized.field_meta[field].bbox is not None
    )

    return SampleEvaluation(
        sample_id=sample.sample_id,
        stratum=sample.stratum,
        engine_used=engine_used,
        escalated=escalated,
        latency_ms=latency_ms,
        predicted_fields=predicted_fields,
        field_matches=field_matches,
        field_edit_distances=field_edit_distances,
        field_gt_lengths=field_gt_lengths,
        zero_edit_required=zero_edit_required,
        present_gt_fields=present_gt_fields,
        boxed_present_fields=boxed_present_fields,
        warning=warning,
        local_latency_ms=local_latency_ms,
        deepseek_latency_ms=deepseek_latency_ms,
        local_field_matches=local_field_matches,
    )


def _evaluate_single_stratum_gates(
    stratum: BenchmarkStratum,
    field_exact_match: Mapping[str, float],
    evaluations: Sequence[SampleEvaluation],
) -> list[BenchmarkGateResult]:
    if not evaluations:
        return [BenchmarkGateResult(name="stratum_non_empty", passed=False, detail="0 samples")]

    target_em = 0.95 if stratum in {"stnk_clean", "stnk_rot90"} else 0.90
    gate_name = (
        "critical_exact_match_ge_95"
        if stratum in {"stnk_clean", "stnk_rot90"}
        else "critical_exact_match_ge_90"
    )
    scores = {field: field_exact_match[field] for field in CRITICAL_FIELDS}
    crit_passed = all(score >= target_em for score in scores.values())
    crit_detail = ", ".join(f"{k}={v:.1%}" for k, v in scores.items())

    gates: list[BenchmarkGateResult] = [
        BenchmarkGateResult(name=gate_name, passed=crit_passed, detail=crit_detail)
    ]

    local_times = [ev.local_latency_ms for ev in evaluations if ev.local_latency_ms is not None]
    if local_times:
        local_p95 = round(_percentile(sorted(local_times), 95.0), 2)
        gates.append(
            BenchmarkGateResult(
                name="local_p95_latency_le_1500ms",
                passed=local_p95 <= 1500.0,
                detail=f"p95={local_p95:.1f} ms (target <= 1500.0 ms)",
            )
        )

    ds_times = [ev.deepseek_latency_ms for ev in evaluations if ev.deepseek_latency_ms is not None]
    if ds_times:
        ds_p95 = round(_percentile(sorted(ds_times), 95.0), 2)
        gates.append(
            BenchmarkGateResult(
                name="deepseek_p95_latency_le_5000ms",
                passed=ds_p95 <= 5000.0,
                detail=f"p95={ds_p95:.1f} ms (target <= 5000.0 ms)",
            )
        )
    return gates


def compute_stratum_metrics(
    evaluations: Sequence[SampleEvaluation],
    *,
    stratum: BenchmarkStratum | None = None,
) -> StratumMetrics:
    """Aggregate per-field exact match, CER, bbox coverage, escalation, latency, and gates."""
    n = len(evaluations)
    if n == 0:
        empty_gates = [
            BenchmarkGateResult(name="non_empty", passed=False, detail="0 samples")
        ]
        return StratumMetrics(
            sample_count=0,
            field_exact_match={field: 0.0 for field in STNK_FIELD_NAMES},
            critical_cer={field: None for field in CRITICAL_FIELDS},
            zero_edit_rate=0.0,
            bbox_coverage_rate=0.0,
            escalation_rate=0.0,
            latency_p50_ms=0.0,
            latency_p95_ms=0.0,
            latency_mean_ms=0.0,
            gates=empty_gates,
            gate_passed=False,
        )

    field_exact_match = {
        field: round(sum(1 for ev in evaluations if ev.field_matches[field]) / n, 4)
        for field in STNK_FIELD_NAMES
    }

    critical_cer: dict[str, float | None] = {}
    for field in CRITICAL_FIELDS:
        total_dist = sum(ev.field_edit_distances[field] for ev in evaluations)
        total_len = sum(ev.field_gt_lengths[field] for ev in evaluations)
        critical_cer[field] = round(total_dist / total_len, 4) if total_len > 0 else None

    zero_edit_rate = round(sum(1 for ev in evaluations if ev.zero_edit_required) / n, 4)
    total_present = sum(ev.present_gt_fields for ev in evaluations)
    total_boxed = sum(ev.boxed_present_fields for ev in evaluations)
    bbox_coverage_rate = round(total_boxed / total_present, 4) if total_present > 0 else 1.0
    escalation_rate = round(sum(1 for ev in evaluations if ev.escalated) / n, 4)

    sorted_lat = sorted(ev.latency_ms for ev in evaluations)
    gates = (
        _evaluate_single_stratum_gates(stratum, field_exact_match, evaluations)
        if stratum is not None
        else []
    )
    gate_passed = all(g.passed for g in gates) if gates else False

    return StratumMetrics(
        sample_count=n,
        field_exact_match=field_exact_match,
        critical_cer=critical_cer,
        zero_edit_rate=zero_edit_rate,
        bbox_coverage_rate=bbox_coverage_rate,
        escalation_rate=escalation_rate,
        latency_p50_ms=round(_percentile(sorted_lat, 50.0), 2),
        latency_p95_ms=round(_percentile(sorted_lat, 95.0), 2),
        latency_mean_ms=round(sum(sorted_lat) / n, 2),
        gates=gates,
        gate_passed=gate_passed,
    )


def _compute_latency_splits(
    evaluations: Sequence[SampleEvaluation],
) -> tuple[float | None, float | None, float | None]:
    local_times: list[float] = []
    ds_times: list[float] = []
    for ev in evaluations:
        if ev.local_latency_ms is not None:
            local_times.append(ev.local_latency_ms)
        elif ev.engine_used == "rapidocr" and not ev.escalated:
            local_times.append(ev.latency_ms)

        if ev.deepseek_latency_ms is not None:
            ds_times.append(ev.deepseek_latency_ms)
        elif ev.engine_used == "deepseek" or ev.escalated:
            ds_times.append(ev.latency_ms)

    cold_start_ms = local_times[0] if local_times else None
    warm_local = local_times[1:] if len(local_times) > 1 else []
    local_warm_p95_ms = (
        round(_percentile(sorted(warm_local), 95.0), 2) if warm_local else None
    )
    deepseek_p95_ms = round(_percentile(sorted(ds_times), 95.0), 2) if ds_times else None
    return cold_start_ms, local_warm_p95_ms, deepseek_p95_ms


def evaluate_benchmark_gates(
    overall: StratumMetrics,
    by_stratum: Mapping[str, StratumMetrics],
    evaluations: Sequence[SampleEvaluation],
    *,
    mode: BenchmarkMode = "hybrid",
) -> tuple[list[BenchmarkGateResult], bool]:
    """Evaluate objective C-03 pass gates and the dataset/fine-tuning decision gate."""
    if not evaluations or overall.sample_count == 0:
        empty_gates = [
            BenchmarkGateResult(name=name, passed=False, detail="No samples evaluated")
            for name in (
                "clean_rot90_critical_exact_match_ge_95",
                "overall_critical_exact_match_ge_90",
                "escalation_rate_le_30",
                "local_warm_p95_latency_le_1500ms",
                "deepseek_p95_latency_le_5000ms",
            )
        ]
        return empty_gates, False

    clean_m = by_stratum.get("stnk_clean")
    rot90_m = by_stratum.get("stnk_rot90")
    clean_ok = bool(
        clean_m is not None
        and clean_m.sample_count > 0
        and all(clean_m.field_exact_match[f] >= 0.95 for f in CRITICAL_FIELDS)
    )
    rot90_ok = bool(
        rot90_m is not None
        and rot90_m.sample_count > 0
        and all(rot90_m.field_exact_match[f] >= 0.95 for f in CRITICAL_FIELDS)
    )
    cr_passed = clean_ok and rot90_ok

    def _fmt_stratum(label: str, metrics: StratumMetrics | None) -> str:
        if metrics is None or metrics.sample_count == 0:
            return f"{label}=missing"
        vals = ", ".join(f"{f}={metrics.field_exact_match[f]:.1%}" for f in CRITICAL_FIELDS)
        return f"{label}[{vals}]"

    cr_detail = f"{_fmt_stratum('stnk_clean', clean_m)} | {_fmt_stratum('stnk_rot90', rot90_m)}"

    overall_scores = {f: overall.field_exact_match[f] for f in CRITICAL_FIELDS}
    overall_passed = all(score >= 0.90 for score in overall_scores.values())
    overall_detail = ", ".join(f"{k}={v:.1%}" for k, v in overall_scores.items())

    if mode != "hybrid":
        esc_passed = False
        esc_detail = (
            f"Hybrid routing inactive (mode={mode}; escalation_rate={overall.escalation_rate:.1%})"
        )
    else:
        esc_passed = overall.escalation_rate <= 0.30
        esc_detail = f"escalation_rate={overall.escalation_rate:.1%} (target <= 30.0%)"

    _, local_warm_p95_ms, deepseek_p95_ms = _compute_latency_splits(evaluations)
    if local_warm_p95_ms is None:
        local_lat_passed = False
        local_lat_detail = "Insufficient warm local samples"
    else:
        local_lat_passed = local_warm_p95_ms <= 1500.0
        local_lat_detail = f"warm_p95={local_warm_p95_ms:.1f} ms (target <= 1500.0 ms)"

    if deepseek_p95_ms is None:
        ds_lat_passed = mode in {"rapidocr", "hybrid"}
        ds_lat_detail = "N/A (0 DeepSeek calls)"
    else:
        ds_lat_passed = deepseek_p95_ms <= 5000.0
        ds_lat_detail = f"p95={deepseek_p95_ms:.1f} ms (target <= 5000.0 ms)"

    gates = [
        BenchmarkGateResult(
            name="clean_rot90_critical_exact_match_ge_95",
            passed=cr_passed,
            detail=cr_detail,
        ),
        BenchmarkGateResult(
            name="overall_critical_exact_match_ge_90",
            passed=overall_passed,
            detail=overall_detail,
        ),
        BenchmarkGateResult(
            name="escalation_rate_le_30",
            passed=esc_passed,
            detail=esc_detail,
        ),
        BenchmarkGateResult(
            name="local_warm_p95_latency_le_1500ms",
            passed=local_lat_passed,
            detail=local_lat_detail,
        ),
        BenchmarkGateResult(
            name="deepseek_p95_latency_le_5000ms",
            passed=ds_lat_passed,
            detail=ds_lat_detail,
        ),
    ]

    clean_local_maps = [
        ev.local_field_matches
        for ev in evaluations
        if ev.stratum == "stnk_clean" and ev.local_field_matches is not None
    ]
    if clean_local_maps:
        n_clean = len(clean_local_maps)
        rangka_em = sum(1 for lm in clean_local_maps if lm["no_rangka"]) / n_clean
        mesin_em = sum(1 for lm in clean_local_maps if lm["no_mesin"]) / n_clean
        finetune_gate_open = rangka_em < 0.90 or mesin_em < 0.90
    elif mode != "deepseek" and clean_m is not None and clean_m.sample_count > 0:
        finetune_gate_open = (
            clean_m.field_exact_match["no_rangka"] < 0.90
            or clean_m.field_exact_match["no_mesin"] < 0.90
        )
    else:
        finetune_gate_open = False

    return gates, finetune_gate_open


def format_benchmark_summary(report: BenchmarkReport) -> str:
    """Format a Markdown benchmark scorecard using ASCII hyphens."""
    lines: list[str] = [
        f"# C-03 Benchmark Scorecard - {report.run_name}",
        "",
        f"- Mode: `{report.mode}` | Offline: `{report.offline_mode}` | "
        f"Auto-Escalate: `{report.auto_escalate}` | Samples: `{report.sample_count}`",
        f"- Timestamp (UTC): `{report.created_at_utc}`",
        f"- Overall Latency P50: `{report.overall.latency_p50_ms} ms` | "
        f"Overall Latency P95: `{report.overall.latency_p95_ms} ms`",
        f"- Cold-start local: `{report.cold_start_ms} ms` | "
        f"Local warm P95: `{report.local_warm_p95_ms} ms` | "
        f"DeepSeek P95: `{report.deepseek_p95_ms} ms`",
        f"- Overall Zero-Edit Rate (6 required): `{report.overall.zero_edit_rate:.1%}` | "
        f"Bbox Coverage: `{report.overall.bbox_coverage_rate:.1%}` | "
        f"Escalation Rate: `{report.overall.escalation_rate:.1%}`",
        f"- Fine-Tuning / Additional Dataset Gate Open: `{report.finetune_gate_open}`",
        "",
        "## Overall Pass / Fail Gates",
        "",
        "| Gate | Status | Detail |",
        "|---|---|---|",
    ]
    for gate in report.gates:
        status = "PASS" if gate.passed else "FAIL"
        lines.append(f"| `{gate.name}` | {status} | {gate.detail} |")

    lines.extend(
        [
            "",
            "## Overall Per-Field Exact Match & Critical CER",
            "",
            "| Field | Exact Match | Critical CER |",
            "|---|---|---|",
        ]
    )
    for field in STNK_FIELD_NAMES:
        em = f"{report.overall.field_exact_match[field]:.1%}"
        cer_val = report.overall.critical_cer.get(field)
        cer_str = f"{cer_val:.2%}" if cer_val is not None else "-"
        lines.append(f"| `{field}` | {em} | {cer_str} |")

    lines.extend(
        [
            "",
            "## Breakdown by Stratum (Critical Metrics, CER, Latency & Gate Status)",
            "",
            "| Stratum | N | polisi EM (CER) | no_rangka EM (CER) | no_mesin EM (CER) | "
            "Zero-Edit | Bbox Cov | Esc Rate | P50 (ms) | P95 (ms) | Gate |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
    )

    def _fmt_crit(m: StratumMetrics, field: str) -> str:
        em_s = f"{m.field_exact_match[field]:.1%}"
        cer_v = m.critical_cer.get(field)
        cer_s = f"{cer_v:.1%}" if cer_v is not None else "-"
        return f"{em_s} ({cer_s})"

    for stratum in BENCHMARK_STRATA:
        m = report.by_stratum.get(stratum)
        if m is None:
            continue
        gate_label = "PASS" if m.gate_passed else "FAIL"
        lines.append(
            f"| `{stratum}` | {m.sample_count} | "
            f"{_fmt_crit(m, 'polisi')} | "
            f"{_fmt_crit(m, 'no_rangka')} | "
            f"{_fmt_crit(m, 'no_mesin')} | "
            f"{m.zero_edit_rate:.1%} | "
            f"{m.bbox_coverage_rate:.1%} | "
            f"{m.escalation_rate:.1%} | "
            f"{m.latency_p50_ms:.1f} | "
            f"{m.latency_p95_ms:.1f} | "
            f"{gate_label} |"
        )

    lines.extend(
        [
            "",
            "## Per-Stratum All-9-Field Exact Match",
            "",
            "| Stratum | " + " | ".join(STNK_FIELD_NAMES) + " |",
            "|---|" + "|".join("---:" for _ in STNK_FIELD_NAMES) + "|",
        ]
    )
    for stratum in BENCHMARK_STRATA:
        m = report.by_stratum.get(stratum)
        if m is None:
            continue
        vals = " | ".join(f"{m.field_exact_match[f]:.1%}" for f in STNK_FIELD_NAMES)
        lines.append(f"| `{stratum}` | {vals} |")

    lines.append("")
    return "\n".join(lines)


def _validate_run_name(run_name: str) -> str:
    cleaned = run_name.strip()
    if (
        not cleaned
        or cleaned in {".", ".."}
        or not _RUN_NAME_RE.match(cleaned)
        or cleaned != run_name
    ):
        raise ValueError(f"Invalid benchmark run_name: {run_name!r}")
    return cleaned


def run_benchmark(
    manifest_path: Path,
    ocr_port: OcrVisionPort,
    *,
    run_name: str,
    mode: BenchmarkMode = "rapidocr",
    offline_mode: bool = False,
    auto_escalate: bool = True,
    output_dir: Path | None = None,
) -> BenchmarkReport:
    """Execute a full benchmark run over a manifest and compute scorecard metrics."""
    validated_mode = _validate_run_config(mode, offline_mode)
    safe_run_name = _validate_run_name(run_name)

    samples = load_benchmark_manifest(manifest_path)
    manifest_root = manifest_path.parent.resolve()

    evaluations: list[SampleEvaluation] = []
    for sample in samples:
        img_path = resolve_safe_media_path(manifest_root, sample.image_rel_path)
        if img_path is None:
            raise ValueError(
                f"Benchmark image path escapes manifest directory: {sample.image_rel_path}"
            )
        if not img_path.is_file():
            raise FileNotFoundError(
                f"Missing benchmark image for {sample.sample_id}: {sample.image_rel_path}"
            )
        image_bytes = img_path.read_bytes()
        evaluations.append(
            evaluate_benchmark_sample(
                sample,
                image_bytes,
                ocr_port,
                mode=validated_mode,
                offline_mode=offline_mode,
                auto_escalate=auto_escalate,
            )
        )

    by_stratum: dict[str, StratumMetrics] = {}
    for stratum in BENCHMARK_STRATA:
        subset = [ev for ev in evaluations if ev.stratum == stratum]
        if subset:
            by_stratum[stratum] = compute_stratum_metrics(subset, stratum=stratum)

    raw_overall = compute_stratum_metrics(evaluations)
    cold_start_ms, local_warm_p95_ms, deepseek_p95_ms = _compute_latency_splits(evaluations)
    gates, finetune_gate_open = evaluate_benchmark_gates(
        raw_overall, by_stratum, evaluations, mode=validated_mode
    )
    overall = StratumMetrics(
        sample_count=raw_overall.sample_count,
        field_exact_match=raw_overall.field_exact_match,
        critical_cer=raw_overall.critical_cer,
        zero_edit_rate=raw_overall.zero_edit_rate,
        bbox_coverage_rate=raw_overall.bbox_coverage_rate,
        escalation_rate=raw_overall.escalation_rate,
        latency_p50_ms=raw_overall.latency_p50_ms,
        latency_p95_ms=raw_overall.latency_p95_ms,
        latency_mean_ms=raw_overall.latency_mean_ms,
        gates=gates,
        gate_passed=all(g.passed for g in gates) if gates else False,
    )

    report = BenchmarkReport(
        run_name=safe_run_name,
        mode=validated_mode,
        offline_mode=offline_mode,
        auto_escalate=auto_escalate,
        created_at_utc=datetime.now(UTC).isoformat(),
        sample_count=len(evaluations),
        cold_start_ms=cold_start_ms,
        local_warm_p95_ms=local_warm_p95_ms,
        deepseek_p95_ms=deepseek_p95_ms,
        overall=overall,
        by_stratum=by_stratum,
        gates=gates,
        finetune_gate_open=finetune_gate_open,
        samples=evaluations,
    )

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        json_path = resolve_safe_media_path(output_dir, f"{safe_run_name}.json")
        md_path = resolve_safe_media_path(output_dir, f"{safe_run_name}.md")
        if json_path is None or md_path is None:
            raise ValueError(f"Output path escapes directory for run_name: {safe_run_name!r}")
        json_path.write_text(
            json.dumps(report.to_dict(), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        md_path.write_text(format_benchmark_summary(report), encoding="utf-8")

    return report
