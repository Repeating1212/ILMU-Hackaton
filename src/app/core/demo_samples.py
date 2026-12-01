"""Self-contained 100% synthetic zero-PII demo document catalog for demo_sandbox mode."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from io import BytesIO
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from app.core.orchestrator import encode_debug_thumbnail


class DemoModeError(Exception):
    """Raised when demo endpoints are disabled in local_offline or sample_id is missing."""

    def __init__(
        self,
        code: str,
        message: str,
        status_code: int = 403,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code
        self.details: dict[str, Any] = dict(details or {})


@dataclass(frozen=True)
class DemoSampleEntry:
    """Single synthetic zero-PII HR document sample for judge testing."""

    sample_id: str
    title: str
    description: str
    filename: str
    content_type: str
    expected_tag: str
    expected_needs_review: bool
    challenge_tags: tuple[str, ...]
    preview_thumbnail_b64: str
    raw_bytes: bytes


def _load_font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _synth_mykad_rgb() -> np.ndarray:
    w, h = 640, 400
    img = Image.new("RGB", (w, h), color=(165, 205, 240))
    draw = ImageDraw.Draw(img)
    draw.rectangle([(4, 4), (w - 5, h - 5)], outline=(25, 75, 165), width=3)
    header_h = int(h * 0.20)
    draw.rectangle([(4, 4), (w - 5, header_h)], fill=(25, 75, 165))
    title_font, body_font, small_font = _load_font(20), _load_font(16), _load_font(14)

    draw.text((20, 24), "MALAYSIA KAD PENGENALAN MYKAD", fill=(255, 255, 255), font=title_font)
    draw.rectangle([(36, header_h + 40), (116, header_h + 100)], fill=(212, 180, 90), outline=(140, 110, 40), width=2)
    draw.rectangle([(460, header_h + 24), (612, h - 48)], fill=(120, 155, 195), outline=(45, 75, 125), width=2)
    draw.ellipse([(495, header_h + 49), (577, header_h + 119)], fill=(85, 115, 160))

    draw.text((36, header_h + 125), "990101-14-5555", fill=(15, 30, 65), font=title_font)
    draw.text((36, header_h + 165), "AHMAD BIN SAMPLE", fill=(20, 35, 70), font=body_font)
    draw.text((36, header_h + 200), "NO. 12 JALAN CONTOH, 50000 KUALA LUMPUR", fill=(25, 40, 75), font=small_font)
    draw.text((36, h - 45), "WARGANEGARA", fill=(25, 75, 165), font=body_font)
    return np.asarray(img, dtype=np.uint8)


def _synth_passport_rgb() -> np.ndarray:
    w, h = 640, 440
    img = Image.new("RGB", (w, h), color=(245, 242, 238))
    draw = ImageDraw.Draw(img)
    header_h = int(h * 0.22)
    draw.rectangle([(0, 0), (w, header_h)], fill=(140, 20, 45))
    draw.rectangle([(2, 2), (w - 3, h - 3)], outline=(140, 20, 45), width=2)
    title_font, body_font, mrz_font = _load_font(20), _load_font(15), _load_font(14)

    draw.text((22, 32), "PASPORT MALAYSIA PASSPORT MYS", fill=(255, 255, 255), font=title_font)
    draw.rectangle([(28, header_h + 24), (178, header_h + 210)], fill=(210, 205, 205), outline=(120, 40, 55), width=2)
    draw.ellipse([(68, header_h + 52), (138, header_h + 122)], fill=(155, 145, 145))

    draw.text((205, header_h + 30), "TYPE: P    CODE: MYS", fill=(40, 25, 25), font=body_font)
    draw.text((205, header_h + 72), "SURNAME: TAN", fill=(30, 20, 20), font=body_font)
    draw.text((205, header_h + 114), "GIVEN NAMES: AHMAD SAMPLE", fill=(30, 20, 20), font=body_font)
    draw.text((205, header_h + 156), "NATIONALITY: MALAYSIA", fill=(30, 20, 20), font=body_font)

    mrz_top = h - 92
    draw.rectangle([(12, mrz_top), (w - 12, h - 14)], fill=(255, 255, 255), outline=(210, 205, 205), width=1)
    draw.text((22, mrz_top + 16), "P<MYSTAN<<AHMAD<SAMPLE<<<<<<<<<<<<<<<<<<<<<<", fill=(20, 20, 20), font=mrz_font)
    draw.text((22, mrz_top + 44), "A123456789MYS9901015M3001018<<<<<<<<<<<<<<04", fill=(20, 20, 20), font=mrz_font)
    return np.asarray(img, dtype=np.uint8)


def _synth_receipt_rgb() -> np.ndarray:
    w, h = 420, 640
    img = Image.new("RGB", (w, h), color=(248, 248, 244))
    draw = ImageDraw.Draw(img)
    title_font, body_font = _load_font(18), _load_font(15)

    draw.text((70, 32), "KEDAI CONTOH SDN BHD", fill=(25, 25, 25), font=title_font)
    draw.text((100, 68), "TAX INVOICE / RESIT", fill=(35, 35, 35), font=body_font)
    draw.line([(28, 105), (w - 28, 105)], fill=(80, 80, 80), width=2)
    draw.text((32, 130), "OFFICE SUPPLIES    RM 12.00", fill=(30, 30, 30), font=body_font)
    draw.text((32, 168), "STATIONERY PACK    RM 7.50", fill=(30, 30, 30), font=body_font)
    draw.line([(28, 215), (w - 28, 215)], fill=(80, 80, 80), width=1)
    draw.text((32, 240), "SUBTOTAL           RM 19.50", fill=(30, 30, 30), font=body_font)
    draw.text((32, 276), "SST 6%             RM 1.17", fill=(30, 30, 30), font=body_font)
    draw.line([(28, 315), (w - 28, 315)], fill=(50, 50, 50), width=2)
    draw.text((32, 340), "TOTAL              RM 20.67", fill=(15, 15, 15), font=title_font)
    draw.line([(28, 385), (w - 28, 385)], fill=(80, 80, 80), width=1)
    draw.text((75, 430), "THANK YOU / TERIMA KASIH", fill=(40, 40, 40), font=body_font)
    return np.asarray(img, dtype=np.uint8)


def _synth_mc_rgb() -> np.ndarray:
    w, h = 600, 440
    img = Image.new("RGB", (w, h), color=(250, 252, 250))
    draw = ImageDraw.Draw(img)
    header_h = 74
    draw.rectangle([(0, 0), (w, header_h)], fill=(20, 120, 95))
    draw.rectangle([(3, 3), (w - 4, h - 4)], outline=(20, 120, 95), width=2)
    title_font, body_font = _load_font(20), _load_font(16)

    draw.rectangle([(24, 24), (50, 34)], fill=(255, 255, 255))
    draw.rectangle([(32, 16), (42, 42)], fill=(255, 255, 255))
    draw.text((70, 24), "KLINIK SAMPLE SDN BHD", fill=(255, 255, 255), font=title_font)
    draw.text((36, header_h + 32), "MEDICAL CERTIFICATE / SURAT CUTI SAKIT", fill=(20, 95, 75), font=title_font)
    draw.line([(36, header_h + 68), (w - 36, header_h + 68)], fill=(180, 210, 195), width=2)
    draw.text((36, header_h + 95), "PATIENT: AHMAD BIN SAMPLE", fill=(30, 40, 35), font=body_font)
    draw.text((36, header_h + 140), "UNFIT FOR DUTY FOR 2 DAYS", fill=(30, 40, 35), font=body_font)
    draw.text((36, header_h + 220), "DOCTOR SIGNATURE: DR. CONTOH", fill=(30, 40, 35), font=body_font)
    return np.asarray(img, dtype=np.uint8)


def _synth_bank_statement_rgb() -> np.ndarray:
    w, h = 640, 480
    img = Image.new("RGB", (w, h), color=(210, 212, 214))
    draw = ImageDraw.Draw(img)
    header_h = 72
    draw.rectangle([(0, 0), (w, header_h)], fill=(65, 65, 70))
    draw.rectangle([(2, 2), (w - 3, h - 3)], outline=(65, 65, 70), width=2)
    title_font, body_font = _load_font(20), _load_font(15)

    draw.text((28, 24), "SAMPLE BANK BERHAD - BANK STATEMENT", fill=(255, 255, 255), font=title_font)
    draw.text((28, header_h + 24), "PENYATA AKAUN / ACCOUNT STATEMENT", fill=(25, 25, 30), font=body_font)
    draw.text((28, header_h + 56), "ACCOUNT NUMBER: 1122-3344-5566", fill=(25, 25, 30), font=body_font)
    draw.line([(24, header_h + 92), (w - 24, header_h + 92)], fill=(90, 90, 95), width=2)
    draw.text((28, header_h + 112), "OPENING BALANCE        RM 5,000.00", fill=(20, 20, 25), font=body_font)
    draw.text((28, header_h + 148), "CREDIT DEPOSIT         RM 1,500.00", fill=(20, 20, 25), font=body_font)
    draw.text((28, header_h + 184), "DEBIT WITHDRAWAL       RM   250.00", fill=(20, 20, 25), font=body_font)
    draw.line([(24, header_h + 224), (w - 24, header_h + 224)], fill=(90, 90, 95), width=2)
    draw.text((28, header_h + 244), "CLOSING BALANCE        RM 6,250.00", fill=(15, 15, 20), font=title_font)
    return np.asarray(img, dtype=np.uint8)


def _add_glare_and_tilt(rgb: np.ndarray, angle_deg: float = 8.0) -> np.ndarray:
    h, w = rgb.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    hotspot = np.exp(-(((xx - 0.38 * w) ** 2) / (2.0 * (0.16 * w) ** 2) + ((yy - 0.35 * h) ** 2) / (2.0 * (0.16 * h) ** 2)))
    alpha = (0.75 * hotspot)[..., None]
    glared = np.clip(rgb.astype(np.float32) * (1.0 - alpha) + 255.0 * alpha, 0, 255).astype(np.uint8)

    margin = 100
    bg = (35, 35, 40)
    canvas = np.empty((h + 2 * margin, w + 2 * margin, 3), dtype=np.uint8)
    canvas[:, :] = bg
    canvas[margin : margin + h, margin : margin + w] = glared
    rot = cv2.getRotationMatrix2D(((w + 2 * margin) / 2.0, (h + 2 * margin) / 2.0), angle_deg, 1.0)
    return cv2.warpAffine(canvas, rot, (w + 2 * margin, h + 2 * margin), borderMode=cv2.BORDER_CONSTANT, borderValue=bg)


def _to_png_bytes(rgb: np.ndarray) -> bytes:
    buf = BytesIO()
    Image.fromarray(rgb, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


def _to_exif_jpeg_bytes(rgb: np.ndarray, orientation: int = 6) -> bytes:
    pil_img = Image.fromarray(rgb, mode="RGB")
    stored = pil_img.transpose(Image.Transpose.ROTATE_90) if orientation == 6 else pil_img
    exif = stored.getexif()
    exif[274] = orientation
    buf = BytesIO()
    stored.save(buf, format="JPEG", quality=92, exif=exif)
    return buf.getvalue()


@lru_cache(maxsize=1)
def _build_catalog() -> tuple[DemoSampleEntry, ...]:
    mykad_tilted = _add_glare_and_tilt(_synth_mykad_rgb(), angle_deg=8.0)
    passport_rgb = _synth_passport_rgb()
    receipt_rgb = _synth_receipt_rgb()
    mc_rgb = _synth_mc_rgb()
    bank_rgb = _synth_bank_statement_rgb()
    blurry_receipt = cv2.GaussianBlur(receipt_rgb, (21, 21), 0)

    specs = [
        (
            "sample_mykad_tilted",
            "Tilted & Glared Synthetic MyKad",
            "Synthetic Malaysian MyKad photo on a dark desk with 8-degree tilt and specular glare.",
            "sample_mykad_tilted.png",
            "image/png",
            "IC_MyKad",
            False,
            ("tilted", "glare", "nric_regex"),
            mykad_tilted,
            _to_png_bytes(mykad_tilted),
        ),
        (
            "sample_passport_rotated",
            "EXIF-Rotated Synthetic Passport",
            "Synthetic Malaysian Passport JPEG stored sideways with EXIF Orientation tag 6.",
            "sample_passport_rotated.jpg",
            "image/jpeg",
            "Passport",
            False,
            ("exif_rotated", "mrz_regex"),
            passport_rgb,
            _to_exif_jpeg_bytes(passport_rgb, orientation=6),
        ),
        (
            "sample_receipt_clean",
            "Synthetic Retail Expense Receipt",
            "Synthetic thermal tax invoice / resit with itemized RM amounts.",
            "sample_receipt_clean.png",
            "image/png",
            "Receipt",
            False,
            ("thermal_receipt", "currency_regex"),
            receipt_rgb,
            _to_png_bytes(receipt_rgb),
        ),
        (
            "sample_mc_clean",
            "Synthetic Clinic Medical Certificate",
            "Bilingual Bahasa Malaysia / English clinic MC slip stating unfit for duty.",
            "sample_mc_clean.png",
            "image/png",
            "Medical_Certificate",
            False,
            ("bilingual_bm_en", "clinic_slip"),
            mc_rgb,
            _to_png_bytes(mc_rgb),
        ),
        (
            "sample_bank_statement",
            "Synthetic Bank Account Statement",
            "Synthetic monthly bank statement with account number and opening/closing balances.",
            "sample_bank_statement.png",
            "image/png",
            "Bank_Statement",
            False,
            ("statement_table", "balance_regex"),
            bank_rgb,
            _to_png_bytes(bank_rgb),
        ),
        (
            "sample_blurry_review",
            "Severely Blurry Capture (Needs Review)",
            "Out-of-focus receipt demonstrating Stage 3 quality/confidence gating into Needs_Review.",
            "sample_blurry_review.png",
            "image/png",
            "Receipt",
            True,
            ("severe_blur", "needs_review"),
            blurry_receipt,
            _to_png_bytes(blurry_receipt),
        ),
    ]

    entries: list[DemoSampleEntry] = []
    for (
        sample_id,
        title,
        description,
        filename,
        content_type,
        expected_tag,
        expected_needs_review,
        challenge_tags,
        preview_rgb,
        raw_bytes,
    ) in specs:
        entries.append(
            DemoSampleEntry(
                sample_id=sample_id,
                title=title,
                description=description,
                filename=filename,
                content_type=content_type,
                expected_tag=expected_tag,
                expected_needs_review=expected_needs_review,
                challenge_tags=challenge_tags,
                preview_thumbnail_b64=encode_debug_thumbnail(preview_rgb, max_side=240),
                raw_bytes=raw_bytes,
            )
        )
    return tuple(entries)


def list_demo_samples() -> list[DemoSampleEntry]:
    """Return all cached synthetic demo samples."""
    return list(_build_catalog())


def get_demo_sample(sample_id: str) -> DemoSampleEntry:
    """Lookup a synthetic demo sample by ID or raise 404 DemoModeError."""
    for entry in _build_catalog():
        if entry.sample_id == sample_id:
            return entry
    raise DemoModeError(
        code="DEMO_SAMPLE_NOT_FOUND",
        message=f"Demo sample '{sample_id}' not found.",
        status_code=404,
        details={"sample_id": sample_id},
    )
