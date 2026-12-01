"""Synthetic in-memory HR document generators and pytest fixtures (zero real PII)."""

from __future__ import annotations

from io import BytesIO

import cv2
import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont


def _load_font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    """Load default font at requested size when supported by Pillow."""
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def make_mykad_img(width: int = 640, height: int = 400) -> np.ndarray:
    """Generate a synthetic blue Malaysian MyKad-style RGB image."""
    img = Image.new("RGB", (width, height), color=(165, 205, 240))
    draw = ImageDraw.Draw(img)

    # Outer border & dark blue header strip
    draw.rectangle([(4, 4), (width - 5, height - 5)], outline=(25, 75, 165), width=3)
    header_h = int(height * 0.20)
    draw.rectangle([(4, 4), (width - 5, header_h)], fill=(25, 75, 165))

    title_font = _load_font(20)
    body_font = _load_font(16)
    small_font = _load_font(14)

    draw.text((20, 24), "MALAYSIA KAD PENGENALAN MYKAD", fill=(255, 255, 255), font=title_font)

    # Synthetic smart chip on the left
    draw.rectangle([(36, header_h + 40), (116, header_h + 100)], fill=(212, 180, 90), outline=(140, 110, 40), width=2)

    # Synthetic portrait placeholder on the right
    photo_left = int(width * 0.72)
    photo_top = header_h + 24
    photo_right = width - 28
    photo_bottom = height - 48
    draw.rectangle([(photo_left, photo_top), (photo_right, photo_bottom)], fill=(120, 155, 195), outline=(45, 75, 125), width=2)
    draw.ellipse([(photo_left + 35, photo_top + 25), (photo_right - 35, photo_top + 95)], fill=(85, 115, 160))

    # Sample synthetic card text (zero real PII)
    draw.text((36, header_h + 125), "990101-14-5555", fill=(15, 30, 65), font=title_font)
    draw.text((36, header_h + 165), "AHMAD BIN SAMPLE", fill=(20, 35, 70), font=body_font)
    draw.text((36, header_h + 200), "NO. 12 JALAN CONTOH,", fill=(25, 40, 75), font=small_font)
    draw.text((36, header_h + 222), "50000 KUALA LUMPUR", fill=(25, 40, 75), font=small_font)
    draw.text((36, height - 45), "WARGANEGARA", fill=(25, 75, 165), font=body_font)

    return np.asarray(img, dtype=np.uint8)


def make_passport_img(width: int = 640, height: int = 440) -> np.ndarray:
    """Generate a synthetic Malaysian Passport biodata page RGB image."""
    img = Image.new("RGB", (width, height), color=(245, 242, 238))
    draw = ImageDraw.Draw(img)

    # Deep maroon header band spanning top ~22%
    header_h = int(height * 0.22)
    draw.rectangle([(0, 0), (width, header_h)], fill=(140, 20, 45))
    draw.rectangle([(2, 2), (width - 3, height - 3)], outline=(140, 20, 45), width=2)

    title_font = _load_font(20)
    body_font = _load_font(15)
    mrz_font = _load_font(14)

    draw.text((22, 32), "PASPORT MALAYSIA PASSPORT MYS", fill=(255, 255, 255), font=title_font)

    # Portrait box on the left
    draw.rectangle([(28, header_h + 24), (178, header_h + 210)], fill=(210, 205, 205), outline=(120, 40, 55), width=2)
    draw.ellipse([(68, header_h + 52), (138, header_h + 122)], fill=(155, 145, 145))

    # Biodata fields
    x_text = 205
    draw.text((x_text, header_h + 30), "TYPE: P", fill=(40, 25, 25), font=body_font)
    draw.text((x_text + 130, header_h + 30), "CODE: MYS", fill=(40, 25, 25), font=body_font)
    draw.text((x_text, header_h + 72), "SURNAME: TAN", fill=(30, 20, 20), font=body_font)
    draw.text((x_text, header_h + 114), "GIVEN NAMES: AHMAD SAMPLE", fill=(30, 20, 20), font=body_font)
    draw.text((x_text, header_h + 156), "NATIONALITY: MALAYSIA", fill=(30, 20, 20), font=body_font)

    # Bottom white MRZ strip
    mrz_top = height - 92
    draw.rectangle([(12, mrz_top), (width - 12, height - 14)], fill=(255, 255, 255), outline=(210, 205, 205), width=1)
    draw.text((22, mrz_top + 16), "P<MYSTAN<<AHMAD<SAMPLE<<<<<<<<<<<<<<<<<<<<<<", fill=(20, 20, 20), font=mrz_font)
    draw.text((22, mrz_top + 44), "A123456789MYS9901015M3001018<<<<<<<<<<<<<<04", fill=(20, 20, 20), font=mrz_font)

    return np.asarray(img, dtype=np.uint8)


def make_receipt_img(width: int = 420, height: int = 640) -> np.ndarray:
    """Generate a synthetic thermal paper receipt RGB image."""
    img = Image.new("RGB", (width, height), color=(248, 248, 244))
    draw = ImageDraw.Draw(img)

    title_font = _load_font(18)
    body_font = _load_font(15)

    draw.text((70, 32), "KEDAI CONTOH SDN BHD", fill=(25, 25, 25), font=title_font)
    draw.text((100, 68), "TAX INVOICE / RESIT", fill=(35, 35, 35), font=body_font)
    draw.line([(28, 105), (width - 28, 105)], fill=(80, 80, 80), width=2)

    draw.text((32, 130), "OFFICE SUPPLIES    RM 12.00", fill=(30, 30, 30), font=body_font)
    draw.text((32, 168), "STATIONERY PACK    RM 7.50", fill=(30, 30, 30), font=body_font)
    draw.line([(28, 215), (width - 28, 215)], fill=(80, 80, 80), width=1)

    draw.text((32, 240), "SUBTOTAL           RM 19.50", fill=(30, 30, 30), font=body_font)
    draw.text((32, 276), "SST 6%             RM 1.17", fill=(30, 30, 30), font=body_font)
    draw.line([(28, 315), (width - 28, 315)], fill=(50, 50, 50), width=2)

    draw.text((32, 340), "TOTAL              RM 20.67", fill=(15, 15, 15), font=title_font)
    draw.line([(28, 385), (width - 28, 385)], fill=(80, 80, 80), width=1)
    draw.text((75, 430), "THANK YOU / TERIMA KASIH", fill=(40, 40, 40), font=body_font)

    return np.asarray(img, dtype=np.uint8)


def make_mc_img(width: int = 600, height: int = 440) -> np.ndarray:
    """Generate a synthetic Malaysian Medical Certificate (MC) RGB image."""
    img = Image.new("RGB", (width, height), color=(250, 252, 250))
    draw = ImageDraw.Draw(img)

    header_h = 74
    draw.rectangle([(0, 0), (width, header_h)], fill=(20, 120, 95))
    draw.rectangle([(3, 3), (width - 4, height - 4)], outline=(20, 120, 95), width=2)

    title_font = _load_font(20)
    body_font = _load_font(16)

    # Green/white medical cross mark
    draw.rectangle([(24, 24), (50, 34)], fill=(255, 255, 255))
    draw.rectangle([(32, 16), (42, 42)], fill=(255, 255, 255))
    draw.text((70, 24), "KLINIK SAMPLE SDN BHD", fill=(255, 255, 255), font=title_font)

    draw.text((36, header_h + 32), "MEDICAL CERTIFICATE / SURAT CUTI SAKIT", fill=(20, 95, 75), font=title_font)
    draw.line([(36, header_h + 68), (width - 36, header_h + 68)], fill=(180, 210, 195), width=2)

    draw.text((36, header_h + 95), "PATIENT: AHMAD BIN SAMPLE", fill=(30, 40, 35), font=body_font)
    draw.text((36, header_h + 140), "UNFIT FOR DUTY FOR 2 DAYS", fill=(30, 40, 35), font=body_font)
    draw.text((36, header_h + 220), "DOCTOR SIGNATURE: DR. CONTOH", fill=(30, 40, 35), font=body_font)

    return np.asarray(img, dtype=np.uint8)


def make_bank_statement_img(width: int = 640, height: int = 480) -> np.ndarray:
    """Generate a synthetic formal bank account statement RGB image (zero real PII)."""
    img = Image.new("RGB", (width, height), color=(210, 212, 214))
    draw = ImageDraw.Draw(img)

    header_h = 72
    draw.rectangle([(0, 0), (width, header_h)], fill=(65, 65, 70))
    draw.rectangle([(2, 2), (width - 3, height - 3)], outline=(65, 65, 70), width=2)

    title_font = _load_font(20)
    body_font = _load_font(15)

    draw.text((28, 24), "SAMPLE BANK BERHAD - BANK STATEMENT", fill=(255, 255, 255), font=title_font)
    draw.text((28, header_h + 24), "PENYATA AKAUN / ACCOUNT STATEMENT", fill=(25, 25, 30), font=body_font)
    draw.text((28, header_h + 56), "ACCOUNT NUMBER: 1122-3344-5566", fill=(25, 25, 30), font=body_font)
    draw.line([(24, header_h + 92), (width - 24, header_h + 92)], fill=(90, 90, 95), width=2)

    draw.text((28, header_h + 112), "OPENING BALANCE        RM 5,000.00", fill=(20, 20, 25), font=body_font)
    draw.text((28, header_h + 148), "CREDIT DEPOSIT         RM 1,500.00", fill=(20, 20, 25), font=body_font)
    draw.text((28, header_h + 184), "DEBIT WITHDRAWAL       RM   250.00", fill=(20, 20, 25), font=body_font)
    draw.line([(24, header_h + 224), (width - 24, header_h + 224)], fill=(90, 90, 95), width=2)
    draw.text((28, header_h + 244), "CLOSING BALANCE        RM 6,250.00", fill=(15, 15, 20), font=title_font)

    return np.asarray(img, dtype=np.uint8)


def rgb_to_png_bytes(rgb: np.ndarray) -> bytes:
    """Encode an RGB uint8 NumPy array into PNG bytes."""
    buf = BytesIO()
    Image.fromarray(rgb, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


def make_rotated_exif_jpeg_bytes(rgb: np.ndarray, orientation: int = 6) -> bytes:
    """Encode an RGB array as JPEG with an EXIF Orientation tag requiring upright transpose."""
    if orientation not in {1, 3, 6, 8}:
        raise ValueError(f"Unsupported EXIF orientation: {orientation}")

    pil_img = Image.fromarray(rgb, mode="RGB")
    if orientation == 3:
        stored = pil_img.transpose(Image.Transpose.ROTATE_180)
    elif orientation == 6:
        stored = pil_img.transpose(Image.Transpose.ROTATE_90)
    elif orientation == 8:
        stored = pil_img.transpose(Image.Transpose.ROTATE_270)
    else:
        stored = pil_img

    exif = stored.getexif()
    exif[274] = orientation

    buf = BytesIO()
    stored.save(buf, format="JPEG", quality=92, exif=exif)
    return buf.getvalue()


def make_blurry_img(rgb: np.ndarray, ksize: int = 15) -> np.ndarray:
    """Apply Gaussian blur to simulate an out-of-focus document photo."""
    effective_ksize = max(3, ksize)
    if effective_ksize % 2 == 0:
        effective_ksize += 1
    return cv2.GaussianBlur(rgb, (effective_ksize, effective_ksize), 0)


def make_glare_img(rgb: np.ndarray, intensity: float = 0.85) -> np.ndarray:
    """Add a smooth 2D Gaussian specular glare hotspot to an RGB image."""
    clamped = float(np.clip(intensity, 0.0, 1.0))
    h, w = rgb.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    cx = 0.38 * w
    cy = 0.35 * h
    sigma_x = max(1.0, 0.16 * w)
    sigma_y = max(1.0, 0.16 * h)

    hotspot = np.exp(-(((xx - cx) ** 2) / (2.0 * sigma_x ** 2) + ((yy - cy) ** 2) / (2.0 * sigma_y ** 2)))
    alpha = (clamped * hotspot)[..., None]

    glared = rgb.astype(np.float32) * (1.0 - alpha) + 255.0 * alpha
    return np.clip(glared, 0, 255).astype(np.uint8)


def make_tilted_doc_img(
    rgb: np.ndarray,
    angle_deg: float = 8.0,
    bg_color: tuple[int, int, int] = (35, 35, 40),
) -> np.ndarray:
    """Place an RGB document on a padded dark canvas and rotate it by angle_deg."""
    h, w = rgb.shape[:2]
    margin = 120
    canvas_h = h + 2 * margin
    canvas_w = w + 2 * margin

    canvas = np.empty((canvas_h, canvas_w, 3), dtype=np.uint8)
    canvas[:, :] = bg_color
    canvas[margin : margin + h, margin : margin + w] = rgb

    center = (canvas_w / 2.0, canvas_h / 2.0)
    rot_mat = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
    return cv2.warpAffine(
        canvas,
        rot_mat,
        (canvas_w, canvas_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=bg_color,
    )


@pytest.fixture
def mykad_rgb() -> np.ndarray:
    """Return a fresh synthetic MyKad RGB image."""
    return make_mykad_img().copy()


@pytest.fixture
def passport_rgb() -> np.ndarray:
    """Return a fresh synthetic Passport RGB image."""
    return make_passport_img().copy()


@pytest.fixture
def receipt_rgb() -> np.ndarray:
    """Return a fresh synthetic Receipt RGB image."""
    return make_receipt_img().copy()


@pytest.fixture
def mc_rgb() -> np.ndarray:
    """Return a fresh synthetic Medical Certificate RGB image."""
    return make_mc_img().copy()


@pytest.fixture
def bank_statement_rgb() -> np.ndarray:
    """Return a fresh synthetic Bank Statement RGB image."""
    return make_bank_statement_img().copy()
