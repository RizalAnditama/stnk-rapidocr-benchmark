"""STNK/BPKB OCR vision port and local-first RapidOCR adapter with DeepSeek fallback."""

from __future__ import annotations

import base64
import importlib
import json
import logging
import threading
from collections.abc import Sequence
from dataclasses import replace
from typing import Any, Literal, Protocol, runtime_checkable

import httpx

from stnk_ocr.config import OcrConfig
from stnk_ocr.ocr_types import (
    EngineName,
    OcrToken,
    OrientedImage,
    RotationDegrees,
    StnkExtractionResult,
)
from stnk_ocr.stnk_normalizer import STNK_FIELD_NAMES, DocumentType, RawStnkField
from stnk_ocr.stnk_orientation import (
    clamp_bbox_to_image,
    decode_image_to_bgr,
    detect_rotation_from_boxes,
    rotate_jpeg_bytes_cw,
)
from stnk_ocr.stnk_parser import parse_stnk_ocr_tokens


class OcrVisionPort(Protocol):
    """Port for STNK extraction across local RapidOCR and optional DeepSeek Vision."""

    def extract_stnk(
        self, image_bytes: bytes, *, engine: EngineName
    ) -> StnkExtractionResult: ...


@runtime_checkable
class MultiPageStnkOcrPort(OcrVisionPort, Protocol):
    """Optional extension for ports that natively batch 2 BPKB images in one Vision call."""

    def extract_stnk_pages(
        self, image_pages: Sequence[bytes], *, engine: EngineName
    ) -> StnkExtractionResult: ...


_STNK_PROMPT = (
    "Ekstrak data dari foto STNK atau dokumen kendaraan Indonesia ini "
    "menjadi JSON murni (tanpa markdown). "
    "Skema JSON wajib:\n"
    "{\n"
    '  "is_new_vehicle_doc": boolean,\n'
    '  "is_partial_identity_doc": boolean,\n'
    '  "fields": {\n'
    '    "nama": {"value": string | null, "confidence": number},\n'
    '    "alamat": {"value": string | null, "confidence": number},\n'
    '    "polisi": {"value": string | null, "confidence": number},\n'
    '    "merk_type": {"value": string | null, "confidence": number},\n'
    '    "jenis_model": {"value": string | null, "confidence": number},\n'
    '    "tahun": {"value": string | null, "confidence": number},\n'
    '    "warna": {"value": string | null, "confidence": number},\n'
    '    "no_rangka": {"value": string | null, "confidence": number},\n'
    '    "no_mesin": {"value": string | null, "confidence": number}\n'
    "  }\n"
    "}\n"
    "Aturan penting:\n"
    "1. Tulis semua value dalam HURUF KAPITAL.\n"
    "2. Gabungkan MERK/MEREK dan TIPE/TYPE (abaikan Tipe Dagang jika TIPE sudah ada) "
    "ke merk_type; gabungkan JENIS dan MODEL ke jenis_model.\n"
    "3. Baca penuh NOMOR RANGKA/NIK/VIN dan NOMOR MESIN tanpa memotong digit.\n"
    "4. Set is_new_vehicle_doc ke true bila dokumen berupa INVOICE, DELIVERY ORDER, "
    "atau FAKTUR kendaraan baru tanpa plat nomor "
    "(biarkan polisi null kecuali tertulis PROFIT).\n"
    "5. Set is_partial_identity_doc ke true bila header dokumen menunjukkan "
    "IDENTITAS KENDARAAN atau VEHICLE IDENTITY (misalnya fotokopi BPKB halaman 3).\n"
    "6. JANGAN pernah menyalin 'Nama APM/Importir' (misalnya pada DOKUMEN PERSYARATAN "
    "REGISTRASI PERTAMA) ke kolom nama pemilik; jika nama pemilik tidak tercantum, "
    "wajib isi nama dengan null dan confidence 0.0.\n"
    "7. Jika plat tertulis PROFIT, ekstrak persis 'PROFIT'.\n"
    "8. Gunakan null dan confidence 0.0 bila kolom tidak terbaca atau tidak tercantum."
)

_BPKB_DUAL_PAGE_STNK_PROMPT = (
    _STNK_PROMPT
    + "\n9. Dua gambar yang dikirim adalah Halaman 1 (Depan: Identitas Pemilik / Registrasi) "
    "dan Halaman 2 (Belakang: Identitas Kendaraan) dari satu unit BPKB/kendaraan yang sama. "
    "Gabungkan seluruh field dari kedua halaman menjadi satu objek JSON lengkap, dan set "
    "is_partial_identity_doc ke false apabila gabungan kedua halaman sudah memuat identitas "
    "pemilik dan identitas kendaraan."
)

_PAGE2_VEHICLE_FIELDS: frozenset[str] = frozenset(
    {"merk_type", "jenis_model", "tahun", "warna", "no_rangka", "no_mesin"}
)


def _has_extracted_value(field: RawStnkField) -> bool:
    val = (field.value or "").strip()
    return bool(val and val not in {"-", "--", "---"})


def _with_page_index(field: RawStnkField, page_idx: Literal[1, 2]) -> RawStnkField:
    effective_page: Literal[1, 2] | None = page_idx if field.bbox is not None else field.page_index
    return replace(field, page_index=effective_page)


def merge_stnk_page_results(
    page1: StnkExtractionResult,
    page2: StnkExtractionResult,
) -> StnkExtractionResult:
    """Merge Page 1 (owner/registration) and Page 2 (vehicle identity) BPKB OCR extractions."""
    merged_fields: dict[str, RawStnkField] = {}
    p1_is_identitas = page1.document_type == "IDENTITAS_KENDARAAN"
    p2_is_identitas = page2.document_type == "IDENTITAS_KENDARAAN"

    for field_name in STNK_FIELD_NAMES:
        f1 = page1.fields.get(field_name, RawStnkField())
        f2 = page2.fields.get(field_name, RawStnkField())
        has1 = _has_extracted_value(f1)
        has2 = _has_extracted_value(f2)

        if has1 and not has2:
            merged_fields[field_name] = _with_page_index(f1, 1)
        elif has2 and not has1:
            merged_fields[field_name] = _with_page_index(f2, 2)
        elif has1 and has2:
            if f2.confidence > f1.confidence:
                merged_fields[field_name] = _with_page_index(f2, 2)
            elif f1.confidence > f2.confidence:
                merged_fields[field_name] = _with_page_index(f1, 1)
            elif p1_is_identitas != p2_is_identitas:
                identitas_field, identitas_page = (f1, 1) if p1_is_identitas else (f2, 2)
                other_field, other_page = (f2, 2) if p1_is_identitas else (f1, 1)
                if field_name in _PAGE2_VEHICLE_FIELDS:
                    merged_fields[field_name] = _with_page_index(
                        identitas_field, 1 if identitas_page == 1 else 2
                    )
                else:
                    merged_fields[field_name] = _with_page_index(
                        other_field, 1 if other_page == 1 else 2
                    )
            else:
                merged_fields[field_name] = _with_page_index(f1, 1)
        else:
            merged_fields[field_name] = RawStnkField()

    warnings = [w for w in (page1.warning, page2.warning) if w]
    combined_warning = " | ".join(dict.fromkeys(warnings)) if warnings else None
    is_new_vehicle = page1.is_new_vehicle_doc or page2.is_new_vehicle_doc
    if (
        is_new_vehicle
        or page1.document_type == "PROFIT_DEALER"
        or page2.document_type == "PROFIT_DEALER"
    ):
        doc_type: DocumentType = "PROFIT_DEALER"
    else:
        doc_type = "STNK"

    engine_used: EngineName = (
        "deepseek"
        if page1.engine_used == "deepseek" or page2.engine_used == "deepseek"
        else "rapidocr"
    )
    return StnkExtractionResult(
        fields=merged_fields,
        engine_used=engine_used,
        raw_tokens=(*page1.raw_tokens, *page2.raw_tokens),
        warning=combined_warning,
        is_new_vehicle_doc=is_new_vehicle,
        has_partial_identity_marker=False,
        document_type=doc_type,
        warna_tnkb=page1.warna_tnkb or page2.warna_tnkb,
    )


def merge_stnk_page_sequence(pages: Sequence[StnkExtractionResult]) -> StnkExtractionResult:
    """Merge 1 or more ordered STNK/BPKB page extraction results into one."""
    if not pages:
        return StnkExtractionResult(fields={}, engine_used="rapidocr")
    merged = pages[0]
    for extra in pages[1:]:
        merged = merge_stnk_page_results(merged, extra)
    return merged


def _strip_json_fences(raw_text: str) -> str:
    text = raw_text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    return text


def _rect_from_quad(quad: object) -> tuple[float, float, float, float] | None:
    if hasattr(quad, "tolist"):
        quad = quad.tolist()
    if not isinstance(quad, (list, tuple)) or len(quad) < 4:
        return None
    try:
        xs = [float(pt[0]) for pt in quad]
        ys = [float(pt[1]) for pt in quad]
    except (TypeError, ValueError, IndexError):
        return None
    return min(xs), min(ys), max(xs), max(ys)


def _tokens_from_rapidocr(raw_result: Any) -> list[OcrToken]:
    tokens: list[OcrToken] = []
    boxes = getattr(raw_result, "boxes", None)
    txts = getattr(raw_result, "txts", None)
    scores = getattr(raw_result, "scores", None)
    if txts is not None:
        box_list = list(boxes) if boxes is not None else [None] * len(txts)
        score_list = list(scores) if scores is not None else [0.85] * len(txts)
        for box, txt, score in zip(box_list, txts, score_list, strict=False):
            text = str(txt).strip()
            if not text:
                continue
            bbox = _rect_from_quad(box)
            conf = max(0.0, min(1.0, float(score))) if score is not None else 0.85
            tokens.append(OcrToken(text=text, bbox=bbox, confidence=conf))
        return tokens

    if isinstance(raw_result, tuple) and raw_result and isinstance(raw_result[0], list):
        for entry in raw_result[0]:
            if not isinstance(entry, (list, tuple)) or len(entry) < 2:
                continue
            text = str(entry[1]).strip()
            if text:
                score = float(entry[2]) if len(entry) >= 3 and entry[2] is not None else 0.85
                tokens.append(
                    OcrToken(
                        text=text,
                        bbox=_rect_from_quad(entry[0]),
                        confidence=max(0.0, min(1.0, score)),
                    )
                )
    return tokens


def _parse_strict_bool(raw_flag: object) -> bool:
    return raw_flag is True or (isinstance(raw_flag, str) and raw_flag.strip().lower() == "true")


def _decode_stnk_deepseek_json(payload_text: str) -> StnkExtractionResult:
    parsed: dict[str, Any] = json.loads(_strip_json_fences(payload_text))
    raw_container = parsed.get("fields") if isinstance(parsed.get("fields"), dict) else parsed
    is_new_vehicle_doc = _parse_strict_bool(parsed.get("is_new_vehicle_doc"))
    has_partial_identity_marker = _parse_strict_bool(parsed.get("is_partial_identity_doc"))
    fields: dict[str, RawStnkField] = {}
    for field_name in STNK_FIELD_NAMES:
        entry = raw_container.get(field_name) if isinstance(raw_container, dict) else None
        if isinstance(entry, dict):
            raw_val = entry.get("value")
            val = str(raw_val).strip() if raw_val is not None and str(raw_val).strip() else None
            raw_conf = entry.get("confidence")
            try:
                conf = (
                    max(0.0, min(1.0, float(raw_conf)))
                    if raw_conf is not None
                    else (0.9 if val else 0.0)
                )
            except (TypeError, ValueError):
                conf = 0.9 if val else 0.0
            fields[field_name] = RawStnkField(value=val, confidence=conf, raw_text=val)
        elif isinstance(entry, str) and entry.strip():
            val = entry.strip()
            fields[field_name] = RawStnkField(value=val, confidence=0.9, raw_text=val)
        else:
            fields[field_name] = RawStnkField()
    return StnkExtractionResult(
        fields=fields,
        engine_used="deepseek",
        warning=None,
        is_new_vehicle_doc=is_new_vehicle_doc,
        has_partial_identity_marker=has_partial_identity_marker,
        document_type="PROFIT_DEALER" if is_new_vehicle_doc else "UNKNOWN",
    )


def _has_cuda_provider() -> bool:
    try:
        ort = importlib.import_module("onnxruntime")
        providers = ort.get_available_providers()
        return isinstance(providers, list) and "CUDAExecutionProvider" in providers
    except Exception:
        return False


def _extract_deepseek_error_detail(resp: httpx.Response) -> str:
    try:
        payload = resp.json()
        if isinstance(payload, dict):
            err = payload.get("error")
            if isinstance(err, dict) and isinstance(err.get("message"), str):
                msg = err["message"].strip()
                if msg:
                    return msg[:200]
            if isinstance(payload.get("detail"), str) and payload["detail"].strip():
                return str(payload["detail"]).strip()[:200]
    except Exception:
        pass
    text = (resp.text or "").strip().replace("\n", " ")
    return text[:200] if text else f"HTTP {resp.status_code}"


def _rects_from_boxes(raw_boxes: Any) -> list[tuple[float, float, float, float]]:
    if raw_boxes is None:
        return []
    return [
        rect
        for rect in (_rect_from_quad(quad) for quad in raw_boxes)
        if rect is not None
    ]


logger = logging.getLogger(__name__)


class HybridOcrVisionAdapter:
    """Routes STNK/BPKB extraction across local RapidOCR and optional DeepSeek Vision."""

    def __init__(self, config: OcrConfig) -> None:
        self._config = config
        self._rapidocr_lock = threading.Lock()
        self._rapidocr_engine: Any = None
        self._rapidocr_using_cuda = False

    def extract_stnk(
        self, image_bytes: bytes, *, engine: EngineName
    ) -> StnkExtractionResult:
        if engine == "deepseek":
            content = self._call_deepseek_json_multi([image_bytes], _STNK_PROMPT)
            return _decode_stnk_deepseek_json(content)
        return self._extract_stnk_with_rapidocr(image_bytes)

    def extract_stnk_pages(
        self, image_pages: Sequence[bytes], *, engine: EngineName
    ) -> StnkExtractionResult:
        """Extract STNK/BPKB fields across 1 or 2 paired pages."""
        if not image_pages:
            return StnkExtractionResult(fields={}, engine_used=engine)
        if len(image_pages) == 1:
            return self.extract_stnk(image_pages[0], engine=engine)
        if engine == "deepseek":
            content = self._call_deepseek_json_multi(image_pages, _BPKB_DUAL_PAGE_STNK_PROMPT)
            return _decode_stnk_deepseek_json(content)
        return merge_stnk_page_sequence(
            [self._extract_stnk_with_rapidocr(page_bytes) for page_bytes in image_pages]
        )

    def _call_deepseek_json_multi(self, image_pages: Sequence[bytes], prompt: str) -> str:
        api_key = self._config.deepseek_api_key.strip()
        if not api_key:
            raise RuntimeError("DEEPSEEK_API_KEY is not configured in the environment.")

        content_items: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
        for image_bytes in image_pages:
            b64_jpeg = base64.b64encode(image_bytes).decode("ascii")
            content_items.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{b64_jpeg}"},
                }
            )
        endpoint = f"{self._config.deepseek_base_url}/v1/chat/completions"
        request_body: dict[str, Any] = {
            "model": self._config.deepseek_model,
            "temperature": 0,
            "response_format": {"type": "json_object"},
            "messages": [{"role": "user", "content": content_items}],
        }
        reasoning_effort = self._config.deepseek_reasoning_effort.strip()
        if reasoning_effort:
            request_body["reasoning_effort"] = reasoning_effort

        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        try:
            with httpx.Client(timeout=45.0) as client:
                resp = client.post(endpoint, headers=headers, json=request_body)
                status_code = getattr(resp, "status_code", 200)
                if (
                    status_code in (400, 422)
                    and "reasoning_effort" in request_body
                    and "reasoning_effort" in str(getattr(resp, "text", "") or "").lower()
                ):
                    fallback_body = {
                        key: val for key, val in request_body.items() if key != "reasoning_effort"
                    }
                    resp = client.post(endpoint, headers=headers, json=fallback_body)
                try:
                    resp.raise_for_status()
                except httpx.HTTPStatusError as exc:
                    detail = _extract_deepseek_error_detail(exc.response)
                    raise RuntimeError(
                        f"DeepSeek Vision HTTP {exc.response.status_code}: {detail}"
                    ) from exc
                body = resp.json()
        except httpx.TimeoutException as exc:
            raise RuntimeError("DeepSeek Vision request timed out after 45s.") from exc
        except httpx.RequestError as exc:
            raise RuntimeError(f"DeepSeek Vision request failed: {exc}") from exc

        choices = body.get("choices") or []
        if not choices:
            raise RuntimeError("DeepSeek Vision returned no choices.")
        message = choices[0].get("message") or {}
        content = message.get("content")
        if not isinstance(content, str) or not content.strip():
            raise RuntimeError("DeepSeek Vision returned empty JSON content.")
        return content

    def _resolve_rapidocr_cls(self) -> Any:
        for mod_name, attr_name in (
            ("rapidocr", "RapidOCR"),
            ("rapidocr_onnxruntime", "RapidOCR"),
        ):
            try:
                module = importlib.import_module(mod_name)
                return getattr(module, attr_name)
            except (ImportError, AttributeError):
                continue
        return None

    def _build_rapidocr_engine(self, engine_cls: Any, *, use_cuda: bool) -> Any:
        model_root = (self._config.data_dir / "models" / "rapidocr").resolve()
        model_root.mkdir(parents=True, exist_ok=True)
        try:
            return engine_cls(
                params={
                    "Global.model_root_dir": str(model_root),
                    "Global.log_level": "warning",
                    "EngineConfig.onnxruntime.use_cuda": use_cuda,
                }
            )
        except TypeError:
            return engine_cls()

    def _ensure_engine_locked(self) -> tuple[Any, str | None]:
        if self._rapidocr_engine is not None:
            return self._rapidocr_engine, None
        engine_cls = self._resolve_rapidocr_cls()
        if engine_cls is None:
            return (
                None,
                "RapidOCR is not installed in the current environment.",
            )
        prefer_cuda = _has_cuda_provider()
        try:
            self._rapidocr_engine = self._build_rapidocr_engine(engine_cls, use_cuda=prefer_cuda)
            self._rapidocr_using_cuda = prefer_cuda
        except Exception:
            self._rapidocr_engine = self._build_rapidocr_engine(engine_cls, use_cuda=False)
            self._rapidocr_using_cuda = False
        return self._rapidocr_engine, None

    def _rebuild_cpu_engine_locked(self) -> None:
        engine_cls = self._resolve_rapidocr_cls()
        if engine_cls is None:
            raise RuntimeError("RapidOCR engine class unavailable during CPU fallback.")
        self._rapidocr_engine = self._build_rapidocr_engine(engine_cls, use_cuda=False)
        self._rapidocr_using_cuda = False

    def _run_engine_locked(self, image_input: Any) -> Any:
        try:
            return self._rapidocr_engine(image_input)
        except Exception:
            if not self._rapidocr_using_cuda:
                raise
            self._rebuild_cpu_engine_locked()
            return self._rapidocr_engine(image_input)

    def _run_rapidocr_tokens(self, image_bytes: bytes) -> tuple[list[OcrToken], str | None]:
        with self._rapidocr_lock:
            _, warning = self._ensure_engine_locked()
            if warning is not None:
                return [], warning
            raw_result = self._run_engine_locked(image_bytes)
        return _tokens_from_rapidocr(raw_result), None

    def _collect_candidate_boxes(
        self,
        engine: Any,
        bgr: Any,
        raw_result: Any,
        pass1_tokens: list[OcrToken],
    ) -> list[tuple[float, float, float, float]]:
        boxes = [tok.bbox for tok in pass1_tokens if tok.bbox is not None]
        if len(boxes) >= 3:
            return boxes
        extracted = _rects_from_boxes(getattr(raw_result, "boxes", None))
        if len(extracted) >= 3:
            return extracted
        boxes = extracted or boxes
        prev_det = getattr(engine, "use_det", True)
        prev_cls = getattr(engine, "use_cls", True)
        prev_rec = getattr(engine, "use_rec", True)
        try:
            det_out = engine(bgr, use_det=True, use_cls=False, use_rec=False)
        except TypeError:
            return boxes
        finally:
            updater = getattr(engine, "update_params", None)
            if callable(updater):
                updater(use_det=prev_det, use_cls=prev_cls, use_rec=prev_rec)
        return _rects_from_boxes(getattr(det_out, "boxes", None)) or boxes

    def _detect_rotation_locked(
        self,
        engine: Any,
        bgr: Any,
        raw_result: Any,
        pass1_tokens: list[OcrToken],
    ) -> RotationDegrees:
        candidate_boxes = self._collect_candidate_boxes(engine, bgr, raw_result, pass1_tokens)
        return detect_rotation_from_boxes(engine, bgr, candidate_boxes)

    def _pass1_and_detect_rotation(
        self, bgr: Any
    ) -> tuple[Any, RotationDegrees, str | None]:
        with self._rapidocr_lock:
            _, warning = self._ensure_engine_locked()
            if warning is not None:
                return None, 0, warning
            raw_result = self._run_engine_locked(bgr)
            pass1_tokens = _tokens_from_rapidocr(raw_result)
            try:
                rotation_cw = self._detect_rotation_locked(
                    self._rapidocr_engine, bgr, raw_result, pass1_tokens
                )
            except Exception:
                if self._rapidocr_using_cuda:
                    self._rebuild_cpu_engine_locked()
                    raw_result = self._rapidocr_engine(bgr)
                    pass1_tokens = _tokens_from_rapidocr(raw_result)
                    try:
                        rotation_cw = self._detect_rotation_locked(
                            self._rapidocr_engine, bgr, raw_result, pass1_tokens
                        )
                    except Exception:
                        logger.warning(
                            "Orientation detection failed after CPU fallback; keeping 0 deg",
                            exc_info=True,
                        )
                        rotation_cw = 0
                else:
                    logger.warning(
                        "Orientation detection failed on CPU; keeping 0 deg",
                        exc_info=True,
                    )
                    rotation_cw = 0
            return raw_result, rotation_cw, None

    def _extract_stnk_with_rapidocr(self, image_bytes: bytes) -> StnkExtractionResult:
        decoded = decode_image_to_bgr(image_bytes)
        if decoded is None:
            tokens, warning = self._run_rapidocr_tokens(image_bytes)
            if warning is not None:
                return StnkExtractionResult(fields={}, engine_used="rapidocr", warning=warning)
            return parse_stnk_ocr_tokens(tokens, engine_used="rapidocr")

        bgr, orig_w, orig_h, exif_transposed = decoded
        raw_result, rotation_cw, warning = self._pass1_and_detect_rotation(bgr)
        if warning is not None:
            return StnkExtractionResult(fields={}, engine_used="rapidocr", warning=warning)

        pass1_tokens = _tokens_from_rapidocr(raw_result)
        oriented_image: OrientedImage | None = None
        if rotation_cw != 0:
            oriented_bytes, final_w, final_h = rotate_jpeg_bytes_cw(image_bytes, rotation_cw)
            final_tokens, warning2 = self._run_rapidocr_tokens(oriented_bytes)
            if warning2 is not None:
                return StnkExtractionResult(fields={}, engine_used="rapidocr", warning=warning2)
            oriented_image = OrientedImage(
                jpeg_bytes=oriented_bytes,
                width=final_w,
                height=final_h,
                rotation_cw=rotation_cw,
            )
        elif exif_transposed:
            baked_bytes, final_w, final_h = rotate_jpeg_bytes_cw(image_bytes, 0)
            final_tokens = pass1_tokens
            oriented_image = OrientedImage(
                jpeg_bytes=baked_bytes,
                width=final_w,
                height=final_h,
                rotation_cw=0,
            )
        else:
            final_w, final_h = orig_w, orig_h
            final_tokens = pass1_tokens

        clamped_tokens = [
            OcrToken(
                text=tok.text,
                bbox=clamp_bbox_to_image(tok.bbox, final_w, final_h),
                confidence=tok.confidence,
            )
            for tok in final_tokens
        ]
        parsed = parse_stnk_ocr_tokens(clamped_tokens, engine_used="rapidocr")
        clamped_fields = {
            name: replace(field, bbox=clamp_bbox_to_image(field.bbox, final_w, final_h))
            for name, field in parsed.fields.items()
        }
        return StnkExtractionResult(
            fields=clamped_fields,
            engine_used=parsed.engine_used,
            raw_tokens=parsed.raw_tokens,
            warning=parsed.warning,
            is_new_vehicle_doc=parsed.is_new_vehicle_doc,
            oriented_image=oriented_image,
            document_type=parsed.document_type,
            warna_tnkb=parsed.warna_tnkb,
        )


__all__ = [
    "EngineName",
    "HybridOcrVisionAdapter",
    "MultiPageStnkOcrPort",
    "OcrToken",
    "OcrVisionPort",
    "OrientedImage",
    "RotationDegrees",
    "StnkExtractionResult",
    "_decode_stnk_deepseek_json",
    "merge_stnk_page_results",
    "merge_stnk_page_sequence",
]
