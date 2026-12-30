"""Spatial Indonesian STNK & BPKB OCR token parser preserving pixel bounding boxes."""

from __future__ import annotations

import re
from dataclasses import dataclass, replace

from stnk_ocr.ocr_types import EngineName, OcrToken, StnkExtractionResult, cluster_tokens_by_row
from stnk_ocr.stnk_normalizer import PROFIT_OCR_PATTERN, DocumentType, RawStnkField

_PLATE_FALLBACK_RE = re.compile(r"\b([A-Z]{1,2}\s+\d{1,4}\s+[A-Z]{1,3})\b")
_PROFIT_FALLBACK_RE = re.compile(rf"\b({PROFIT_OCR_PATTERN})\b")
_NEW_VEHICLE_DOC_RE = re.compile(
    r"\b(?:INVOICE|DELIVERY\s+(?:ORDER|MEMO)|FAKTUR)\b", re.IGNORECASE
)
_PARTIAL_IDENTITY_DOC_RE = re.compile(
    r"\b(?:IDENTITAS\s+KENDARAAN|VEHICLE\s+IDENTITY)\b", re.IGNORECASE
)
_VIN_FALLBACK_RE = re.compile(r"\b([A-HJ-NPR-Z0-9]{17})\b")
_ADDRESS_NOISE_RE = re.compile(r"\b(?:JL|JALAN|RT|RW|KEL|KEC|KAB|KOTA|DESA|DS|GG)\b", re.I)
_NON_ALNUM_RE = re.compile(r"[^A-Z0-9]")
_YEAR_RE = re.compile(r"\b(?:19|20)\d{2}\b")

_IDENTITAS_HEADER_RE = re.compile(
    r"\b(?:[IL1]{1,2}\s*\.\s*)?IDENTITAS\s+KENDARAAN\b", re.IGNORECASE
)
_IDENTITAS_STRICT_HEADER_RE = re.compile(
    r"\b[IL1]{2}\s*\.\s*IDENTITAS\s+KENDARAAN\b", re.IGNORECASE
)
_NUMBERED_BPKB_LABEL_RE = re.compile(
    r"^\s*\d{1,2}\s*\.\s*(?:MERE?K|TIPE|TYPE|ISI\s+SILINDER|SILINDER|JENIS|MODEL|TAHUN|WARNA|BAHAN\s+BAKAR)\b",
    re.IGNORECASE,
)
_STNK_KEYWORD_RE = re.compile(
    r"\b(?:STNK|SURAT\s+TANDA\s+NOMOR\s+KENDARAAN|NRKB|NOMOR\s+REGISTRASI|"
    r"NOMOR\s+POLISI|NO\.?\s*POLISI|NAMA\s+PEMILIK)\b",
    re.IGNORECASE,
)

_NUM_PREFIX = r"(?:\d{1,2}\s*[.)]?\s*)?"

_POLISI_PAT = r"(?:NRKB|NOMOR\s+REGISTRASI|NO\.?\s*REGISTRASI|(?:NOMOR|NO\.?)\s*POL(?:ISI)?)"
_NAMA_PAT = r"(?:NAMA\s+PEMILIK|NAMA(?!\s+(?:APM|IMPORTIR)))"
_MERK_PAT = r"MERE?K(?:\s*[/&]\s*(?:TIPE|TYPE))?"
_TIPE_PAT = (
    r"(?:TIPE(?!\s+DAGANG)(?:\s*(?:&|/|DAN)\s*TIPE\s+DAGANG)?|"
    r"TYPE(?:\s*(?:&|/)\s*TRADE\s+NAME)?)"
)
_JENIS_PAT = r"JENIS(?:\s*[/&]\s*MODEL)?"
_MODEL_PAT = r"MODEL"
_TAHUN_PEMBUATAN_PAT = r"TAHUN\s+PEMBUATAN"
_WARNA_TNKB_PAT = r"WARNA\s+TNKB"
_RANGKA_PAT = r"(?:NOMOR|NO\.?)\s*RANGKA(?:\s*/\s*(?:NIK|VIN)){0,2}"
_MESIN_PAT = r"(?:NOMOR|NO\.?)\s*MESIN(?:\s*/\s*MOTOR(?:\s+PENGGERAK)?|\s*/\s*PENGGERAK)?"
_BPKB_PAT = r"(?:NOMOR|NO\.?)\s*BPKB"

_ORD = _NUM_PREFIX

_LABEL_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("polisi", re.compile(rf"^{_ORD}{_POLISI_PAT}\b", re.IGNORECASE)),
    ("nama", re.compile(rf"^{_ORD}{_NAMA_PAT}\b", re.IGNORECASE)),
    ("alamat", re.compile(rf"^{_ORD}ALAMAT\b", re.IGNORECASE)),
    ("merk", re.compile(rf"^{_NUM_PREFIX}{_MERK_PAT}\b", re.IGNORECASE)),
    ("tipe", re.compile(rf"^{_NUM_PREFIX}{_TIPE_PAT}\b", re.IGNORECASE)),
    ("jenis", re.compile(rf"^{_NUM_PREFIX}{_JENIS_PAT}\b", re.IGNORECASE)),
    ("model", re.compile(rf"^{_NUM_PREFIX}{_MODEL_PAT}\b", re.IGNORECASE)),
    ("tahun_pembuatan", re.compile(rf"^{_NUM_PREFIX}{_TAHUN_PEMBUATAN_PAT}\b", re.IGNORECASE)),
    ("tahun_fallback", re.compile(rf"^{_NUM_PREFIX}TAHUN(?!\s+REGISTRASI)\b", re.IGNORECASE)),
    ("warna_tnkb", re.compile(rf"^{_NUM_PREFIX}{_WARNA_TNKB_PAT}\b", re.IGNORECASE)),
    ("warna", re.compile(rf"^{_NUM_PREFIX}WARNA(?!\s*TNKB)\b", re.IGNORECASE)),
    ("no_rangka", re.compile(rf"^{_NUM_PREFIX}{_RANGKA_PAT}\b", re.IGNORECASE)),
    ("no_mesin", re.compile(rf"^{_NUM_PREFIX}{_MESIN_PAT}\b", re.IGNORECASE)),
)

_RIGHT_COLUMN_LABEL_RE = re.compile(
    rf"^{_ORD}(?:{_RANGKA_PAT}|{_MESIN_PAT}|"
    r"WARNA(?:\s+TNKB)?|BAHAN\s+BAKAR|TAHUN\s+REGISTRASI|"
    rf"{_BPKB_PAT}|NOMOR\s+FAKTUR|NO\.?\s*FAKTUR|DOKUMEN\s+PERSYARATAN)\b",
    re.IGNORECASE,
)

_STOP_LABEL_RE = re.compile(
    rf"^{_ORD}(?:"
    r"(?:[IL1]{1,2}\s*\.\s*)?IDENTITAS\s+KENDARAAN|VEHICLE\s+IDENTITY|"
    rf"{_POLISI_PAT}|NAMA\s+APM(?:\s*/\s*IMPORTIR)?|NAMA\s+IMPORTIR|NAMA(?:\s+PEMILIK)?|ALAMAT|"
    rf"{_NUM_PREFIX}{_MERK_PAT}|{_NUM_PREFIX}TIPE\s+DAGANG|{_NUM_PREFIX}{_TIPE_PAT}|"
    rf"{_NUM_PREFIX}{_JENIS_PAT}|{_NUM_PREFIX}{_MODEL_PAT}|"
    rf"{_NUM_PREFIX}TAHUN(?:\s+(?:PEMBUATAN|REGISTRASI|PERAKITAN))?|"
    rf"{_NUM_PREFIX}(?:ISI\s+)?SILINDER(?:\s*/\s*DAYA\s+LISTRIK)?|{_NUM_PREFIX}DAYA\s+LISTRIK|"
    rf"{_NUM_PREFIX}WARNA(?:\s+TNKB)?|{_NUM_PREFIX}BAHAN\s+BAKAR|"
    rf"{_NUM_PREFIX}{_RANGKA_PAT}|{_NUM_PREFIX}{_MESIN_PAT}|"
    rf"{_BPKB_PAT}|(?:NOMOR|NO\.?)\s*(?:FAKTUR|PIB|SUT|TPT|FORM)|TANGGAL\s+FAKTUR|"
    r"DOKUMEN\s+PERSYARATAN|BERLAKU\s+SAMPAI|KODE\s+LOKASI|NO\.?\s*URUT|"
    r"(?:\d{1,2}\s*\.?\s*)?JUMLAH\s+(?:RODA|SUMBU)"
    r")\b",
    re.IGNORECASE,
)

_EXCLUDED_SECOND_TOKEN_RE: dict[str, re.Pattern[str]] = {
    "nama": re.compile(r"^(?:APM|IMPORTIR)\b", re.IGNORECASE),
    "tipe": re.compile(r"^DAGANG\b", re.IGNORECASE),
    "warna": re.compile(r"^TNKB\b", re.IGNORECASE),
    "tahun_fallback": re.compile(r"^REGISTRASI\b", re.IGNORECASE),
}

_SPLIT_COMPOUND_LABEL_RE = re.compile(
    rf"^{_ORD}(?:NAMA\s+(?:APM|IMPORTIR)|TIPE\s+DAGANG|WARNA\s+TNKB|TAHUN\s+REGISTRASI)\b",
    re.IGNORECASE,
)

_MULTIWORD_SUBTITLE_PATS: tuple[str, ...] = (
    r"(?:VEHICLE\s+)?REGISTRATION\s+(?:NUMBER|YEAR|SEQUENCE)",
    r"PLATE\s+NUMBER",
    r"LICEN[CS]E\s+PLATE\s+COLOU?R",
    r"PLATE\s+COLOU?R",
    r"NAME\s+OF\s+OWNER",
    r"OWNER(?:'S)?\s+NAME",
    r"TYPE\s*(?:&|/)\s*TRADE\s+NAME",
    r"TRADE\s+NAME",
    r"YEAR\s+OF\s+(?:MANUFACTURE|REGISTRATION|ASSEMBLY)",
    r"MANUFACTURE\s+YEAR",
    r"CYLINDER\s+CAPACITY",
    r"ENGINE\s+CAPACITY",
    r"ELECTRIC\s+POWER",
    r"CHASSIS\s+NUMBER",
    r"VEHICLE\s+IDENTIFICATION\s+NUMBER",
    r"ENGINE(?:\s*/\s*MOTOR)?\s+NUMBER",
    r"BPKB\s+NUMBER",
    r"LOCATION\s+CODE",
    r"SEQUENCE\s+NUMBER",
    r"VALID\s+UNTIL",
    r"MOTOR\s+PENGGERAK",
)

_SINGLEWORD_SUBTITLE_PATS: tuple[str, ...] = (
    r"ADDRESS",
    r"MAKE",
    r"BRAND",
    r"KIND",
    r"CATEGORY",
    r"COLOU?R",
    r"FUEL",
)

_ENGLISH_SUBTITLE_RE = re.compile(
    r"^(?:" + "|".join((*_MULTIWORD_SUBTITLE_PATS, *_SINGLEWORD_SUBTITLE_PATS)) + r")\b",
    re.IGNORECASE,
)

_COMPOUND_CONTINUATION_RE = re.compile(
    r"^(?:&|/|DAN\b|TIPE\s+DAGANG\b|DAGANG\b|MOTOR(?:\s+PENGGERAK)?\b|PENGGERAK\b|"
    r"PEMILIK\b|PEMBUATAN\b|REGISTRASI\b|TNKB\b|RANGKA\b|MESIN\b)",
    re.IGNORECASE,
)

# Split single RapidOCR lines when DBNet merges a left-column value with a right-column label.
_EMBEDDED_SPLIT_RE = re.compile(
    r"(?<=\S)\s+(?="
    + "|".join(
        (
            rf"{_RANGKA_PAT}\b",
            rf"{_MESIN_PAT}\b",
            rf"{_WARNA_TNKB_PAT}\b",
            r"WARNA\s*:",
            r"BAHAN\s+BAKAR\b",
            r"TAHUN\s+REGISTRASI\b",
            r"TAHUN\s+PERAKITAN\b",
            rf"{_BPKB_PAT}\b",
            r"BERLAKU\s+SAMPAI\b",
            r"KODE\s+LOKASI\b",
            r"ISI\s+SILINDER\b",
            r"DAYA\s+LISTRIK\b",
            *(rf"{pat}\b" for pat in _MULTIWORD_SUBTITLE_PATS),
        )
    )
    + r")",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class _TextSegment:
    text: str
    bbox: tuple[float, float, float, float] | None
    confidence: float
    x_center: float
    y_center: float


def _union_bbox(
    boxes: list[tuple[float, float, float, float] | None],
) -> tuple[float, float, float, float] | None:
    valid = [b for b in boxes if b is not None]
    if not valid:
        return None
    return (
        min(b[0] for b in valid),
        min(b[1] for b in valid),
        max(b[2] for b in valid),
        max(b[3] for b in valid),
    )


def _is_non_value(text: str) -> bool:
    stripped = text.strip(" :.-/&")
    if not stripped:
        return True
    return bool(_STOP_LABEL_RE.match(stripped) or _ENGLISH_SUBTITLE_RE.match(stripped))


def _is_pure_label(text: str) -> bool:
    return any(_split_inline_value(text, pattern) == "" for _, pattern in _LABEL_RULES)


def _split_embedded_tokens(tokens: list[OcrToken]) -> list[OcrToken]:
    expanded: list[OcrToken] = []
    for tok in tokens:
        text = tok.text
        if not text.strip():
            expanded.append(tok)
            continue
        boundaries = [m.start() for m in _EMBEDDED_SPLIT_RE.finditer(text)]
        if not boundaries:
            expanded.append(tok)
            continue
        total_len = max(1, len(text))
        cuts = [0, *boundaries, len(text)]
        for i in range(len(cuts) - 1):
            start, end = cuts[i], cuts[i + 1]
            part = text[start:end].strip()
            if not part:
                continue
            part_bbox = tok.bbox
            if tok.bbox is not None:
                x1, y1, x2, y2 = tok.bbox
                width = x2 - x1
                raw_slice = text[start:end]
                lead_ws = len(raw_slice) - len(raw_slice.lstrip())
                trail_ws = len(raw_slice) - len(raw_slice.rstrip())
                left_frac = (start + lead_ws) / total_len
                right_frac = (end - trail_ws) / total_len
                part_bbox = (
                    x1 + width * left_frac,
                    y1,
                    x1 + width * max(left_frac, right_frac),
                    y2,
                )
            expanded.append(OcrToken(text=part, bbox=part_bbox, confidence=tok.confidence))
    return expanded


def _tokens_to_segments(tokens: list[OcrToken]) -> list[_TextSegment]:
    tokens = _split_embedded_tokens(tokens)
    with_boxes = [t for t in tokens if t.text.strip() and t.bbox is not None]
    if not with_boxes:
        return [
            _TextSegment(
                text=t.text.strip(),
                bbox=None,
                confidence=float(t.confidence),
                x_center=0.0,
                y_center=float(idx),
            )
            for idx, t in enumerate(tokens)
            if t.text.strip()
        ]

    rows = cluster_tokens_by_row(with_boxes, min_row_height=10.0, min_y_gap=12.0)
    all_x = [t.bbox[2] for t in with_boxes if t.bbox is not None]
    doc_width = max(all_x) if all_x else 0.0
    gap_threshold = max(36.0, doc_width * 0.05)

    segments: list[_TextSegment] = []
    for row in rows:
        ordered = sorted(row, key=lambda t: t.bbox[0] if t.bbox else 0.0)
        chunks: list[list[OcrToken]] = [[ordered[0]]]
        for tok in ordered[1:]:
            prev = chunks[-1][-1]
            assert prev.bbox is not None and tok.bbox is not None
            x_gap = tok.bbox[0] - prev.bbox[2]
            chunk_text = " ".join(t.text.strip() for t in chunks[-1]).strip()
            tok_clean = tok.text.strip()
            combined_text = f"{chunk_text} {tok_clean}".strip()
            is_compound_cont = x_gap <= 28.0 and (
                bool(_COMPOUND_CONTINUATION_RE.match(tok_clean))
                or (
                    x_gap <= gap_threshold
                    and bool(_SPLIT_COMPOUND_LABEL_RE.match(combined_text))
                )
            )
            should_split = x_gap > gap_threshold or (
                x_gap > 14.0
                and not is_compound_cont
                and (_is_pure_label(chunk_text) or _is_non_value(tok_clean))
            )
            if should_split:
                chunks.append([tok])
            else:
                chunks[-1].append(tok)

        for chunk in chunks:
            text = " ".join(t.text.strip() for t in chunk).strip()
            bbox = _union_bbox([t.bbox for t in chunk])
            assert bbox is not None
            conf = min(float(t.confidence) for t in chunk)
            segments.append(
                _TextSegment(
                    text=text,
                    bbox=bbox,
                    confidence=conf,
                    x_center=(bbox[0] + bbox[2]) / 2.0,
                    y_center=(bbox[1] + bbox[3]) / 2.0,
                )
            )
    return segments


def _split_inline_value(text: str, pattern: re.Pattern[str]) -> str | None:
    match = pattern.match(text)
    if not match:
        return None
    tail = text[match.end() :].lstrip(" :.-/&")
    if tail:
        sub_match = _ENGLISH_SUBTITLE_RE.match(tail)
        if sub_match:
            tail = tail[sub_match.end() :].lstrip(" :.-/&")
    return tail


def _same_column_half(
    label_bbox: tuple[float, float, float, float],
    cand_bbox: tuple[float, float, float, float],
    doc_mid_x: float | None,
) -> bool:
    if doc_mid_x is None:
        return True
    return (label_bbox[0] < doc_mid_x) == (cand_bbox[0] < doc_mid_x)


def _find_adjacent_value(
    label_seg: _TextSegment,
    segments: list[_TextSegment],
    consumed: set[int],
    *,
    doc_mid_x: float | None,
) -> tuple[str, tuple[float, float, float, float] | None, float] | None:
    if label_seg.bbox is None:
        return None
    _, ly1, lx2, ly2 = label_seg.bbox
    l_height = max(10.0, ly2 - ly1)

    best_idx: int | None = None
    best_dist = float("inf")
    for idx, cand in enumerate(segments):
        if idx in consumed or cand.bbox is None:
            continue
        if _is_non_value(cand.text):
            continue
        if not _same_column_half(label_seg.bbox, cand.bbox, doc_mid_x):
            continue
        if abs(cand.y_center - label_seg.y_center) <= max(14.0, l_height * 0.85):
            if cand.bbox[0] >= label_seg.bbox[0] - 4.0 and cand.bbox[0] >= lx2 - 12.0:
                dist = cand.bbox[0] - lx2
                if dist < best_dist:
                    best_dist = dist
                    best_idx = idx

    if best_idx is None:
        return None

    consumed.add(best_idx)
    val_seg = segments[best_idx]
    cleaned = val_seg.text.lstrip(" :.-").strip()
    if not cleaned:
        return None
    return cleaned, val_seg.bbox, val_seg.confidence


def _is_valid_below_candidate(key: str, text: str) -> bool:
    if key in {"no_rangka", "no_mesin"}:
        alnum = _NON_ALNUM_RE.sub("", text.upper())
        return len(alnum) >= 5 and bool(re.search(r"\d", alnum))
    if key == "tahun_pembuatan":
        return bool(_YEAR_RE.search(text))
    return True


def _walk_column_below(
    anchor_seg: _TextSegment,
    start_idx: int,
    segments: list[_TextSegment],
    *,
    doc_mid_x: float | None,
    max_dy: float,
) -> list[tuple[int, _TextSegment]]:
    """Collect segments below `anchor_seg` in the same column before the next stop label."""
    if anchor_seg.bbox is None:
        return []
    candidates: list[tuple[int, _TextSegment]] = []
    for cand_idx in range(start_idx, len(segments)):
        cand = segments[cand_idx]
        if cand.bbox is None:
            continue
        if not _same_column_half(anchor_seg.bbox, cand.bbox, doc_mid_x):
            continue
        dy = cand.y_center - anchor_seg.y_center
        if dy <= 0.0:
            continue
        if dy > max_dy:
            break
        if _STOP_LABEL_RE.match(cand.text):
            break
        candidates.append((cand_idx, cand))
    return candidates


def _find_below_value(
    key: str,
    label_seg: _TextSegment,
    segments: list[_TextSegment],
    consumed: set[int],
    *,
    doc_mid_x: float | None,
) -> tuple[str, tuple[float, float, float, float] | None, float] | None:
    """Look directly below a label in the same column when its value wrapped to the next line."""
    if label_seg.bbox is None or key in {"alamat", "tahun_fallback"}:
        return None
    _, ly1, _, ly2 = label_seg.bbox
    l_height = max(10.0, ly2 - ly1)
    max_dy = max(75.0, l_height * 2.5)

    for idx, cand in _walk_column_below(
        label_seg, 0, segments, doc_mid_x=doc_mid_x, max_dy=max_dy
    ):
        if cand.bbox is None or idx in consumed or _ENGLISH_SUBTITLE_RE.match(cand.text):
            continue
        if cand.bbox[0] < label_seg.bbox[0] - 20.0:
            continue
        cleaned = cand.text.lstrip(" :.-").strip()
        if not cleaned or not _is_valid_below_candidate(key, cleaned):
            continue
        consumed.add(idx)
        return cleaned, cand.bbox, cand.confidence
    return None


def _combine_pair(
    first: RawStnkField | None, second: RawStnkField | None
) -> RawStnkField:
    parts: list[str] = []
    boxes: list[tuple[float, float, float, float] | None] = []
    confs: list[float] = []
    for item in (first, second):
        if item is not None and item.value and item.value.strip():
            text = item.value.strip()
            if not parts or text.upper() != parts[0].upper():
                parts.append(text)
            boxes.append(item.bbox)
            confs.append(item.confidence)
    if not parts:
        return RawStnkField()
    return RawStnkField(
        value=" ".join(parts),
        confidence=min(confs) if confs else 0.0,
        bbox=_union_bbox(boxes),
        raw_text=" ".join(parts),
    )


def _combine_merk_tipe(
    merk: RawStnkField | None, tipe: RawStnkField | None
) -> RawStnkField:
    combined = _combine_pair(merk, tipe)
    if merk is None and tipe is not None and combined.value:
        # Missing brand alongside a model/type token needs verification or DeepSeek escalation.
        return replace(combined, confidence=min(combined.confidence, 0.55))
    return combined


def _match_fallback_segment(
    segments: list[_TextSegment],
    consumed: set[int],
    pattern: re.Pattern[str],
    *,
    skip_address: bool = False,
) -> RawStnkField | None:
    for idx, seg in enumerate(segments):
        if idx in consumed or _is_non_value(seg.text):
            continue
        upper_text = seg.text.upper()
        if skip_address and _ADDRESS_NOISE_RE.search(upper_text):
            continue
        match = pattern.search(upper_text)
        if match:
            consumed.add(idx)
            return RawStnkField(
                value=match.group(1),
                confidence=min(0.75, seg.confidence),
                bbox=seg.bbox,
                raw_text=seg.text,
            )
    return None


def _compute_doc_mid_x(segments: list[_TextSegment]) -> float | None:
    boxed = [s.bbox for s in segments if s.bbox is not None]
    if not boxed:
        return None
    min_x = min(b[0] for b in boxed)
    max_x = max(b[2] for b in boxed)
    content_width = max_x - min_x
    if content_width <= 0.0:
        return None
    right_col_x0s = [
        s.bbox[0]
        for s in segments
        if s.bbox is not None
        and (s.bbox[0] - min_x) >= content_width * 0.38
        and bool(_RIGHT_COLUMN_LABEL_RE.match(s.text))
    ]
    if not right_col_x0s:
        return None
    min_right_x0 = min(right_col_x0s)
    has_left_labels = any(
        s.bbox is not None
        and (s.bbox[0] - min_x) < content_width * 0.35
        and s.bbox[0] < min_right_x0 - 80.0
        and bool(_STOP_LABEL_RE.match(s.text))
        for s in segments
    )
    if not has_left_labels:
        return None
    return max(min_x + content_width * 0.35, min_right_x0 - 16.0)


def _classify_document_type(
    segments: list[_TextSegment],
    captured: dict[str, RawStnkField],
    *,
    is_new_vehicle_doc: bool,
) -> DocumentType:
    polisi_raw = (captured["polisi"].value or "").strip().upper() if "polisi" in captured else ""
    compact_polisi = polisi_raw.replace("-", "")
    is_profit_plate = bool(compact_polisi and _PROFIT_FALLBACK_RE.fullmatch(compact_polisi))
    if is_new_vehicle_doc or is_profit_plate:
        return "PROFIT_DEALER"

    has_strict_identitas = any(_IDENTITAS_STRICT_HEADER_RE.search(seg.text) for seg in segments)
    has_identitas_header = any(_IDENTITAS_HEADER_RE.search(seg.text) for seg in segments)
    numbered_bpkb_count = sum(
        1 for seg in segments if _NUMBERED_BPKB_LABEL_RE.match(seg.text)
    )
    has_owner_or_chassis = any(
        k in captured for k in ("nama", "alamat", "no_rangka", "no_mesin")
    )
    if (
        has_strict_identitas
        or (has_identitas_header and (numbered_bpkb_count >= 2 or not has_owner_or_chassis))
        or (numbered_bpkb_count >= 2 and not has_owner_or_chassis)
    ):
        return "IDENTITAS_KENDARAAN"

    core_field_count = sum(
        1
        for k in (
            "nama",
            "alamat",
            "polisi",
            "merk",
            "tipe",
            "jenis",
            "model",
            "tahun_pembuatan",
            "warna",
            "no_rangka",
            "no_mesin",
        )
        if k in captured
    )
    if any(_STNK_KEYWORD_RE.search(seg.text) for seg in segments) or core_field_count >= 2:
        return "STNK"

    return "UNKNOWN"


def parse_stnk_ocr_tokens(
    tokens: list[OcrToken] | list[str],
    *,
    engine_used: EngineName = "rapidocr",
    warning: str | None = None,
) -> StnkExtractionResult:
    """Parse RapidOCR tokens from an Indonesian STNK or BPKB page into raw fields and bboxes."""
    normalized_tokens = [
        OcrToken(text=item) if isinstance(item, str) else item for item in tokens
    ]
    segments = _tokens_to_segments(normalized_tokens)
    doc_mid_x = _compute_doc_mid_x(segments)

    captured: dict[str, RawStnkField] = {}
    consumed: set[int] = set()

    for idx, seg in enumerate(segments):
        if idx in consumed:
            continue
        for key, pattern in _LABEL_RULES:
            tail = _split_inline_value(seg.text, pattern)
            if tail is None:
                continue
            consumed.add(idx)
            if key in captured:
                break

            val_text = tail.strip()
            val_bbox = seg.bbox
            val_conf = seg.confidence
            if not val_text:
                adj = _find_adjacent_value(seg, segments, consumed, doc_mid_x=doc_mid_x)
                if adj is not None:
                    val_text, val_bbox, val_conf = adj
                elif seg.bbox is not None:
                    below = _find_below_value(
                        key, seg, segments, consumed, doc_mid_x=doc_mid_x
                    )
                    if below is not None:
                        val_text, val_bbox, val_conf = below
                elif idx + 1 < len(segments):
                    nxt = segments[idx + 1]
                    if not _is_non_value(nxt.text):
                        consumed.add(idx + 1)
                        val_text = nxt.text.lstrip(" :.-").strip()
                        val_bbox = nxt.bbox
                        val_conf = nxt.confidence

            if key == "alamat" and val_text:
                parts = [val_text]
                boxes = [val_bbox]
                confs = [val_conf]
                if seg.bbox is None:
                    if idx + 1 < len(segments) and (idx + 1) not in consumed:
                        nxt = segments[idx + 1]
                        if not _is_non_value(nxt.text):
                            consumed.add(idx + 1)
                            parts.append(nxt.text.strip())
                            boxes.append(nxt.bbox)
                            confs.append(nxt.confidence)
                else:
                    ref_y = val_bbox[1] if val_bbox is not None else seg.y_center
                    ref_x_min = seg.bbox[0] - 20.0
                    ref_x_max = (val_bbox[2] if val_bbox else seg.bbox[2]) + 40.0
                    for cand_idx, cont in _walk_column_below(
                        seg, idx + 1, segments, doc_mid_x=doc_mid_x, max_dy=120.0
                    ):
                        if cand_idx in consumed or cont.bbox is None:
                            continue
                        if _ENGLISH_SUBTITLE_RE.match(cont.text):
                            continue
                        if cont.y_center - ref_y > 56.0:
                            break
                        if ref_x_min <= cont.bbox[0] <= ref_x_max:
                            consumed.add(cand_idx)
                            parts.append(cont.text.strip())
                            boxes.append(cont.bbox)
                            confs.append(cont.confidence)
                            ref_y = cont.bbox[1]
                val_text = " ".join(parts)
                val_bbox = _union_bbox(boxes)
                val_conf = min(confs)

            excluded_re = _EXCLUDED_SECOND_TOKEN_RE.get(key)
            if excluded_re is not None and val_text and excluded_re.match(val_text):
                val_text = ""

            if val_text:
                captured[key] = RawStnkField(
                    value=val_text,
                    confidence=val_conf,
                    bbox=val_bbox,
                    raw_text=val_text,
                )
            break

    is_new_vehicle_doc = any(_NEW_VEHICLE_DOC_RE.search(seg.text) for seg in segments)
    has_partial_identity_marker = any(
        _PARTIAL_IDENTITY_DOC_RE.search(seg.text) for seg in segments
    )

    if "polisi" not in captured:
        plate_fb = _match_fallback_segment(
            segments, consumed, _PLATE_FALLBACK_RE, skip_address=True
        )
        if plate_fb is None:
            plate_fb = _match_fallback_segment(
                segments, consumed, _PROFIT_FALLBACK_RE, skip_address=True
            )
        if plate_fb is not None:
            captured["polisi"] = plate_fb
    if "no_rangka" not in captured:
        vin_fb = _match_fallback_segment(segments, consumed, _VIN_FALLBACK_RE)
        if vin_fb is not None:
            captured["no_rangka"] = vin_fb

    document_type = _classify_document_type(
        segments, captured, is_new_vehicle_doc=is_new_vehicle_doc
    )
    raw_warna_tnkb = (
        (captured["warna_tnkb"].value or "").strip() if "warna_tnkb" in captured else ""
    )

    tahun_field = (
        captured.get("tahun_pembuatan") or captured.get("tahun_fallback") or RawStnkField()
    )
    fields: dict[str, RawStnkField] = {
        "nama": captured.get("nama", RawStnkField()),
        "alamat": captured.get("alamat", RawStnkField()),
        "polisi": captured.get("polisi", RawStnkField()),
        "merk_type": _combine_merk_tipe(captured.get("merk"), captured.get("tipe")),
        "jenis_model": _combine_pair(captured.get("jenis"), captured.get("model")),
        "tahun": tahun_field,
        "warna": captured.get("warna", RawStnkField()),
        "no_rangka": captured.get("no_rangka", RawStnkField()),
        "no_mesin": captured.get("no_mesin", RawStnkField()),
    }
    return StnkExtractionResult(
        fields=fields,
        engine_used=engine_used,
        raw_tokens=tuple(normalized_tokens),
        warning=warning,
        is_new_vehicle_doc=is_new_vehicle_doc,
        has_partial_identity_marker=has_partial_identity_marker,
        document_type=document_type,
        warna_tnkb=raw_warna_tnkb or None,
    )
