"""Deterministic STNK field normalizer, confidence cues, and 4/6-digit slicing."""

from __future__ import annotations

import difflib
import re
from dataclasses import dataclass
from typing import Literal

STNK_FIELD_NAMES: tuple[str, ...] = (
    "nama",
    "alamat",
    "polisi",
    "merk_type",
    "jenis_model",
    "tahun",
    "warna",
    "no_rangka",
    "no_mesin",
)
REQUIRED_STNK_FIELDS: frozenset[str] = frozenset(
    {"nama", "polisi", "merk_type", "jenis_model", "no_rangka", "no_mesin"}
)
PARTIAL_IDENTITY_ALLOWED_BLANK_FIELDS: frozenset[str] = frozenset(
    {"nama", "alamat", "no_rangka", "no_mesin", "merk_type"}
)
PARTIAL_IDENTITY_TRIGGER_BLANK_FIELDS: frozenset[str] = frozenset(
    {"nama", "no_rangka", "no_mesin"}
)
LOW_CONFIDENCE_THRESHOLD = 0.78
TEMPORARY_PROFIT_PLATE = "PROFIT"

FieldState = Literal["green", "amber", "red"]
DocumentType = Literal["STNK", "IDENTITAS_KENDARAAN", "PROFIT_DEALER", "UNKNOWN"]
DOCUMENT_TYPES: frozenset[str] = frozenset(
    {"STNK", "IDENTITAS_KENDARAAN", "PROFIT_DEALER", "UNKNOWN"}
)
# BPKB page 3 (II. IDENTITAS KENDARAAN) physically lacks owner, address, chassis and engine.
IDENTITAS_REQUIRED_FIELDS: frozenset[str] = frozenset({"polisi", "merk_type", "jenis_model"})

_EMPTY_MARKERS = frozenset(
    {"", "-", "--", "---", "NIHIL", "N/A", "NA", "NONE", "NULL", "KOSONG", "TIDAK ADA"}
)
_SPACE_RE = re.compile(r"\s+")
_NON_ALNUM_RE = re.compile(r"[^A-Z0-9]")
PROFIT_OCR_PATTERN = r"P[\s\-]*R[\s\-]*[O0][\s\-]*F[\s\-]*[I1L|!][\s\-]*[T7]"
_PROFIT_TYPO_RE = re.compile(rf"^{PROFIT_OCR_PATTERN}$")
_PLATE_RE = re.compile(r"^([A-Z]{1,2})\s*(\d{1,4})\s*([A-Z]{0,3})$")
_YEAR_RE = re.compile(r"\b((?:19|20)\d{2})\b")

_CANONICAL_BRANDS: frozenset[str] = frozenset(
    {
        "ALESSA",
        "ALVA",
        "BYD",
        "CATERPILLAR",
        "CHERY",
        "DAIHATSU",
        "DONGFENG",
        "FAW",
        "FORD",
        "FOTON",
        "GESITS",
        "HINO",
        "HONDA",
        "HYUNDAI",
        "ISUZU",
        "JAC",
        "KAWASAKI",
        "KIA",
        "KOBELCO",
        "KOMATSU",
        "MAZDA",
        "MERCEDES",
        "MITSUBISHI",
        "NISSAN",
        "PIAGGIO",
        "POLYTRON",
        "SCANIA",
        "SINOTRUK",
        "SUZUKI",
        "TOYOTA",
        "UD",
        "UNITED",
        "VESPA",
        "VIAR",
        "VOLVO",
        "WULING",
        "XCMG",
        "YAMAHA",
    }
)

_BRAND_TYPO_MAP: dict[str, str] = {
    "1SUZU": "ISUZU",
    "DAIHATU": "DAIHATSU",
    "DAIHATZU": "DAIHATSU",
    "H0NDA": "HONDA",
    "HONOA": "HONDA",
    "H1NO": "HINO",
    "HYUNDA1": "HYUNDAI",
    "ISUZ0": "ISUZU",
    "IZUZU": "ISUZU",
    "KAWASAK1": "KAWASAKI",
    "MITSUBHISI": "MITSUBISHI",
    "MITSUBISI": "MITSUBISHI",
    "MITSUBISH1": "MITSUBISHI",
    "NISS4N": "NISSAN",
    "SIZUKU": "SUZUKI",
    "SUZKI": "SUZUKI",
    "SUZUK1": "SUZUKI",
    "T0YOTA": "TOYOTA",
    "TOY0TA": "TOYOTA",
    "TOYATA": "TOYOTA",
    "WUL1NG": "WULING",
    "YAHAMA": "YAMAHA",
    "YAMAH4": "YAMAHA",
    "YAMAIIA": "YAMAHA",
}

_COLOR_TOKEN_MAP: dict[str, str] = {
    "ABU-ABU": "ABU ABU",
    "ABU2": "ABU ABU",
    "B1RU": "BIRU",
    "H1JAU": "HIJAU",
    "HIT4M": "HITAM",
    "KUN1NG": "KUNING",
    "MER4H": "MERAH",
    "OR4NGE": "ORANGE",
    "PUT1H": "PUTIH",
    "S1LVER": "SILVER",
    "SLIVER": "SILVER",
}


@dataclass(frozen=True)
class RawStnkField:
    """Raw extracted STNK field value with OCR confidence, pixel bbox, and page index."""

    value: str | None = None
    confidence: float = 0.0
    bbox: tuple[float, float, float, float] | None = None
    raw_text: str | None = None
    page_index: Literal[1, 2] | None = None


@dataclass(frozen=True)
class NormalizedFieldDetail:
    """Persisted inspection metadata stored per normalized STNK field."""

    value: str
    confidence: float
    state: FieldState
    bbox: tuple[float, float, float, float] | None
    raw_value: str | None
    normalization_note: str | None = None
    page_index: Literal[1, 2] | None = None

    def to_dict(self) -> dict[str, object]:
        data: dict[str, object] = {
            "value": self.value,
            "confidence": self.confidence,
            "state": self.state,
            "bbox": list(self.bbox) if self.bbox is not None else None,
            "raw_value": self.raw_value,
            "normalization_note": self.normalization_note,
        }
        if self.page_index is not None:
            data["page_index"] = self.page_index
        return data


@dataclass(frozen=True)
class NormalizedStnkRecord:
    """Complete normalized 9-field STNK payload plus raw metadata and triage cues."""

    fields: dict[str, str]
    field_meta: dict[str, NormalizedFieldDetail]
    raw_ocr_metadata: dict[str, object]
    needs_escalation: bool
    min_required_confidence: float
    is_partial_identity: bool = False
    document_type: DocumentType = "UNKNOWN"
    warna_tnkb: str | None = None


def coerce_document_type(value: object) -> DocumentType:
    """Return a valid document type, defaulting unknown or malformed values to UNKNOWN."""
    if isinstance(value, str) and value in DOCUMENT_TYPES:
        return value  # type: ignore[return-value]
    return "UNKNOWN"


def required_fields_for_document_type(document_type: DocumentType) -> frozenset[str]:
    """Return the required STNK field set for the given classified document type."""
    if document_type == "IDENTITAS_KENDARAAN":
        return IDENTITAS_REQUIRED_FIELDS
    return REQUIRED_STNK_FIELDS


def _clean_upper(value: str | None) -> str:
    if value is None:
        return "-"
    collapsed = _SPACE_RE.sub(" ", value.strip()).upper()
    if collapsed in _EMPTY_MARKERS:
        return "-"
    return collapsed


def clean_stnk_field_value(value: str | None) -> str:
    """Normalize an operator-edited STNK field value to uppercase or '-' marker."""
    return _clean_upper(value)


def is_profit_plate(value: str | None) -> bool:
    """Return True when the normalized license plate represents temporary 'PROFIT'."""
    return _clean_upper(value) == TEMPORARY_PROFIT_PLATE


def normalize_polisi_value(raw: str | None) -> tuple[str, str | None]:
    """Normalize a vehicle plate or temporary PROFIT label, returning value and optional note."""
    cleaned = _clean_upper(raw)
    if cleaned == "-":
        return "-", None
    # Check PROFIT variants before _PLATE_RE so OCR typos like PR0FIT aren't split as plates.
    if _PROFIT_TYPO_RE.match(cleaned):
        note = (
            "Koreksi No. Polisi sementara ke PROFIT"
            if cleaned != TEMPORARY_PROFIT_PLATE
            else None
        )
        return TEMPORARY_PROFIT_PLATE, note
    compact = cleaned.replace("-", " ")
    match = _PLATE_RE.match(compact)
    if match:
        normalized = " ".join(part for part in match.groups() if part)
        note = "Format No. Polisi distandardisasi" if normalized != cleaned else None
        return normalized, note
    return cleaned, None


def _normalize_merk_type(raw: str | None) -> tuple[str, str | None]:
    cleaned = _clean_upper(raw)
    if cleaned == "-":
        return "-", None
    tokens = cleaned.split(" ")
    lead = tokens[0]
    if lead in _BRAND_TYPO_MAP:
        corrected = _BRAND_TYPO_MAP[lead]
        tokens[0] = corrected
        return " ".join(tokens), f"Koreksi merek OCR: {lead} -> {corrected}"
    if lead not in _CANONICAL_BRANDS and len(lead) >= 5:
        matches = difflib.get_close_matches(lead, sorted(_CANONICAL_BRANDS), n=1, cutoff=0.80)
        if matches:
            corrected = matches[0]
            tokens[0] = corrected
            return " ".join(tokens), f"Koreksi fuzzy merek: {lead} -> {corrected}"
    return cleaned, None


def _normalize_jenis_model(raw: str | None) -> tuple[str, str | None]:
    cleaned = _clean_upper(raw)
    if cleaned == "-":
        return "-", None

    haystack = f" {cleaned} "
    canon: str | None = None
    if any(
        kw in haystack
        for kw in (
            " ALAT BERAT ",
            " EXCAVATOR ",
            " FORKLIFT ",
            " CRANE ",
            " LOADER ",
            " BULLDOZER ",
            " GRADER ",
            " COMPACTOR ",
        )
    ):
        canon = "ALAT BERAT"
    elif any(
        kw in haystack
        for kw in (
            " SEPEDA MOTOR ",
            " MOTOR RODA ",
            " SPM ",
            " SCOOTER ",
            " SKUTER ",
            " MOPED ",
            " R2 ",
        )
    ) or re.search(r"\bMOTOR\b", cleaned):
        canon = "SEPEDA MOTOR"
    elif (
        any(
            kw in haystack
            for kw in (
                " MOBIL PENUMPANG ",
                " MINIBUS ",
                " MICROBUS ",
                " SEDAN ",
                " JEEP ",
                " SUV ",
                " MPV ",
                " CITY CAR ",
                " STATION WAGON ",
                " HATCHBACK ",
                " PASSENGER ",
            )
        )
        or "PENUMPANG" in cleaned
    ):
        canon = "MOBIL PENUMPANG"
    elif (
        any(
            kw in haystack
            for kw in (
                " MOBIL BARANG ",
                " DOUBLE CABIN ",
                " DOUBLE CAB ",
                " TRUCK ",
                " TRUK ",
                " TRONTON ",
                " PICK UP ",
                " PICKUP ",
                " BOX ",
                " DUMP ",
                " TANGKI ",
                " BLIND VAN ",
                " CARGO ",
                " BEBAN ",
            )
        )
        or "BARANG" in cleaned
    ):
        canon = "MOBIL BARANG"
    elif any(kw in haystack for kw in (" MOBIL BUS ", " MICRO BUS ", " BUS ", " BIS ")):
        canon = "MOBIL BUS"
    elif "KENDARAAN KHUSUS" in cleaned:
        canon = "KENDARAAN KHUSUS"

    if canon is None:
        return cleaned, None
    note = f"Klasifikasi disamakan ke {canon}" if canon != cleaned else None
    return canon, note


def _normalize_tahun(raw: str | None) -> tuple[str, str | None]:
    cleaned = _clean_upper(raw)
    if cleaned == "-":
        return "-", None
    match = _YEAR_RE.search(cleaned)
    if match:
        year = match.group(1)
        note = "Tahun diekstrak dari teks" if year != cleaned else None
        return year, note
    return cleaned, None


def _normalize_warna(raw: str | None) -> tuple[str, str | None]:
    cleaned = _clean_upper(raw)
    if cleaned == "-":
        return "-", None
    replaced = []
    changed = False
    for token in cleaned.split(" "):
        mapped = _COLOR_TOKEN_MAP.get(token)
        if mapped is not None:
            replaced.append(mapped)
            changed = True
        else:
            replaced.append(token)
    result = _SPACE_RE.sub(" ", " ".join(replaced)).strip()
    return result, ("Koreksi ejaan warna OCR" if changed else None)


@dataclass(frozen=True)
class CodeSliceResult:
    """Normalized chassis/engine display slice, optional full code, note, and raw value."""

    displayed: str
    full_code: str | None
    note: str | None
    raw_value: str | None


def clean_full_stnk_code(raw: object) -> str | None:
    """Return an uppercase alphanumeric full chassis/engine code or None when absent."""
    if not isinstance(raw, str):
        return None
    cleaned = _clean_upper(raw)
    if cleaned == "-":
        return None
    alnum = _NON_ALNUM_RE.sub("", cleaned)
    return alnum or None


def _normalize_code_slice(raw: str | None, *, slice_digits: int) -> CodeSliceResult:
    cleaned = _clean_upper(raw)
    if cleaned == "-":
        return CodeSliceResult("-", None, None, None)
    alnum = _NON_ALNUM_RE.sub("", cleaned)
    if not alnum:
        return CodeSliceResult("-", None, None, None)
    if len(alnum) > slice_digits:
        return CodeSliceResult(
            displayed=alnum[-slice_digits:],
            full_code=alnum,
            note=f"Dipotong {slice_digits} digit terakhir dari {alnum}",
            raw_value=alnum,
        )
    return CodeSliceResult(displayed=alnum, full_code=None, note=None, raw_value=alnum)


def reconcile_stnk_code_edit(
    raw_input: str | None,
    *,
    existing_full: str | None,
    slice_digits: int = 4,
) -> CodeSliceResult:
    """Normalize an edited chassis/engine number and keep its full code synchronized."""
    effective_slice = 6 if slice_digits == 6 else 4
    sliced = _normalize_code_slice(raw_input, slice_digits=effective_slice)
    if sliced.displayed == "-" or sliced.raw_value is None:
        return CodeSliceResult("-", None, None, None)
    if sliced.full_code is not None:
        return sliced
    existing_clean = clean_full_stnk_code(existing_full)
    if existing_clean is not None and sliced.raw_value == existing_clean[-effective_slice:]:
        return CodeSliceResult(
            displayed=sliced.raw_value,
            full_code=existing_clean,
            note=None,
            raw_value=existing_clean,
        )
    return CodeSliceResult(
        displayed=sliced.raw_value,
        full_code=None,
        note=None,
        raw_value=sliced.raw_value,
    )


def normalize_stnk_fields(
    raw_fields: dict[str, RawStnkField],
    *,
    slice_digits: int = 4,
    is_new_vehicle_doc: bool = False,
    has_partial_identity_marker: bool = False,
    force_partial_identity: bool = False,
    document_type: DocumentType = "UNKNOWN",
    warna_tnkb: str | None = None,
) -> NormalizedStnkRecord:
    """Normalize raw STNK extraction into canonical STNK fields and state cues."""
    effective_slice = 6 if slice_digits == 6 else 4
    fields: dict[str, str] = {}
    field_meta: dict[str, NormalizedFieldDetail] = {}
    full_codes: dict[str, str] = {}
    required = required_fields_for_document_type(document_type)

    for name in STNK_FIELD_NAMES:
        raw_entry = raw_fields.get(name, RawStnkField())
        raw_source = raw_entry.raw_text if raw_entry.raw_text is not None else raw_entry.value
        raw_clean = raw_source.strip() if raw_source and raw_source.strip() else None

        note: str | None = None
        if name == "polisi":
            final_val, note = normalize_polisi_value(raw_entry.value)
        elif name == "merk_type":
            final_val, note = _normalize_merk_type(raw_entry.value)
        elif name == "jenis_model":
            final_val, note = _normalize_jenis_model(raw_entry.value)
        elif name == "tahun":
            final_val, note = _normalize_tahun(raw_entry.value)
        elif name == "warna":
            final_val, note = _normalize_warna(raw_entry.value)
        elif name in {"no_rangka", "no_mesin"}:
            code_res = _normalize_code_slice(raw_entry.value, slice_digits=effective_slice)
            final_val = code_res.displayed
            note = code_res.note
            if code_res.raw_value is not None:
                raw_clean = code_res.raw_value
            if code_res.full_code is not None:
                full_codes[f"full_{name}"] = code_res.full_code
        else:
            final_val = _clean_upper(raw_entry.value)

        is_missing = final_val == "-"
        conf = 0.0 if is_missing else max(0.0, min(1.0, float(raw_entry.confidence)))
        if is_missing:
            state: FieldState = "red" if name in required else "amber"
        elif conf < LOW_CONFIDENCE_THRESHOLD:
            state = "amber"
        else:
            state = "green"

        page_idx: Literal[1, 2] | None = (
            raw_entry.page_index
            if raw_entry.page_index in (1, 2)
            else (1 if raw_entry.bbox is not None else None)
        )
        fields[name] = final_val
        field_meta[name] = NormalizedFieldDetail(
            value=final_val,
            confidence=round(conf, 4),
            state=state,
            bbox=raw_entry.bbox,
            raw_value=raw_clean,
            normalization_note=note,
            page_index=page_idx,
        )

    auto_profit_applied = False
    if (
        is_new_vehicle_doc
        and fields["polisi"] == "-"
        and (fields["no_rangka"] != "-" or fields["no_mesin"] != "-")
    ):
        auto_profit_applied = True
        fields["polisi"] = TEMPORARY_PROFIT_PLATE
        field_meta["polisi"] = NormalizedFieldDetail(
            value=TEMPORARY_PROFIT_PLATE,
            confidence=0.65,
            state="amber",
            bbox=None,
            raw_value=None,
            normalization_note="Otomatis PROFIT: dokumen kendaraan baru tanpa No. Polisi",
        )

    effective_doc_type: DocumentType = document_type
    if effective_doc_type in {"UNKNOWN", "STNK"} and (
        is_new_vehicle_doc or fields["polisi"] == TEMPORARY_PROFIT_PLATE
    ):
        effective_doc_type = "PROFIT_DEALER"

    is_partial_identity = force_partial_identity or (
        (has_partial_identity_marker or effective_doc_type == "IDENTITAS_KENDARAAN")
        and fields["polisi"] != "-"
        and any(fields[f] == "-" for f in PARTIAL_IDENTITY_TRIGGER_BLANK_FIELDS)
    )
    if is_partial_identity:
        partial_allowed_blanks = (
            PARTIAL_IDENTITY_ALLOWED_BLANK_FIELDS - {"merk_type"}
            if effective_doc_type == "IDENTITAS_KENDARAAN" and not force_partial_identity
            else PARTIAL_IDENTITY_ALLOWED_BLANK_FIELDS
        )
        for partial_field in partial_allowed_blanks:
            if fields[partial_field] == "-":
                prev_detail = field_meta[partial_field]
                field_meta[partial_field] = NormalizedFieldDetail(
                    value=prev_detail.value,
                    confidence=prev_detail.confidence,
                    state="amber",
                    bbox=prev_detail.bbox,
                    raw_value=prev_detail.raw_value,
                    normalization_note=prev_detail.normalization_note,
                    page_index=prev_detail.page_index,
                )
    else:
        partial_allowed_blanks = frozenset()

    cleaned_tnkb = _clean_upper(warna_tnkb)
    persisted_tnkb = cleaned_tnkb if cleaned_tnkb != "-" else None

    escalation_fields = {
        f
        for f in required
        if not (auto_profit_applied and f == "polisi")
        and not (
            is_partial_identity and f in partial_allowed_blanks and fields[f] == "-"
        )
    }
    req_confidences = [field_meta[f].confidence for f in escalation_fields]
    min_req_conf = min(req_confidences) if req_confidences else 0.0
    needs_escalation = any(
        field_meta[f].state == "red" for f in escalation_fields
    ) or min_req_conf < LOW_CONFIDENCE_THRESHOLD

    raw_ocr_metadata: dict[str, object] = {
        **full_codes,
        "slice_digits": effective_slice,
        "document_type": effective_doc_type,
    }
    if persisted_tnkb is not None:
        raw_ocr_metadata["warna_tnkb"] = persisted_tnkb
    return NormalizedStnkRecord(
        fields=fields,
        field_meta=field_meta,
        raw_ocr_metadata=raw_ocr_metadata,
        needs_escalation=needs_escalation,
        min_required_confidence=round(min_req_conf, 4),
        is_partial_identity=is_partial_identity,
        document_type=effective_doc_type,
        warna_tnkb=persisted_tnkb,
    )
