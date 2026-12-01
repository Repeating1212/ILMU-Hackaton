"""Tests for OcrKeywordClassifier (mocked unit tests + real offline RapidOCR)."""

from __future__ import annotations

import numpy as np

from app.classifiers.ocr_keyword import OcrKeywordClassifier
from app.core.config_loader import load_tags_config
from app.core.interfaces import PipelineContext
from app.preprocessors.ocr_view import OcrBinarizePreprocessor


class _MockOcrEngine:
    """Deterministic mock OCR engine returning canned text based on array dimensionality."""

    def __init__(self, ocr_view_text: str, color_view_text: str) -> None:
        self.ocr_view_text = ocr_view_text
        self.color_view_text = color_view_text
        self.calls: list[int] = []

    def extract(self, img: np.ndarray, min_line_score: float = 0.35) -> tuple[str, list[str], float]:
        self.calls.append(img.ndim)
        text = self.ocr_view_text if img.ndim == 2 else self.color_view_text
        lines = [line for line in text.splitlines() if line.strip()]
        return text, lines, 0.94 if lines else 0.0


class _FailingOcrEngine:
    def extract(self, img: np.ndarray, min_line_score: float = 0.35) -> tuple[str, list[str], float]:
        raise RuntimeError("Simulated OCR engine error")


def test_ocr_keyword_matches_all_tags_and_keeps_reasons_pdpa_safe(mykad_rgb: np.ndarray) -> None:
    """Injected OCR text scores matching HR tags accurately without leaking raw NRIC/MRZ PII."""
    tags_cfg = load_tags_config()

    samples = [
        ("MALAYSIA KAD PENGENALAN MYKAD\n990101-14-5555\nWARGANEGARA", "IC_MyKad", "990101-14-5555"),
        ("PASPORT MALAYSIA PASSPORT\nP<MYSTAN<<AHMAD<SAMPLE<<<<<<", "Passport", "P<MYSTAN"),
        ("TAX INVOICE RESIT\nSUBTOTAL RM 19.50\nTOTAL RM 20.67", "Receipt", "20.67"),
        ("KLINIK SAMPLE\nMEDICAL CERTIFICATE CUTI SAKIT\nUNFIT FOR DUTY", "Medical_Certificate", "CUTI SAKIT"),
        ("SAMPLE BANK\nBANK STATEMENT PENYATA AKAUN\nCLOSING BALANCE RM 6,250.00", "Bank_Statement", "6,250.00"),
    ]

    for sample_text, expected_tag, sensitive_token in samples:
        mock_engine = _MockOcrEngine(ocr_view_text=sample_text, color_view_text=sample_text)
        clf = OcrKeywordClassifier(tags_cfg, ocr_engine=mock_engine)
        ctx = PipelineContext(
            filename="doc.png",
            original_rgb=mykad_rgb.copy(),
            current_rgb=mykad_rgb.copy(),
            views={"ocr": np.zeros(mykad_rgb.shape[:2], dtype=np.uint8)},
        )
        preds = clf.classify(ctx)
        assert preds[0].tag == expected_tag
        assert preds[0].confidence >= 0.9
        assert ctx.metadata["ocr_regex_hits"][expected_tag] >= 1

        # Raw NRIC digits must never be echoed into reasons[]
        if expected_tag == "IC_MyKad":
            joined_reasons = " ".join(preds[0].reasons)
            assert sensitive_token not in joined_reasons
            assert "regex rule" in joined_reasons.lower()


def test_ocr_keyword_color_fallback_and_error_degradation(mykad_rgb: np.ndarray) -> None:
    """Sparsely extracted OCR view triggers current_rgb fallback; engine errors degrade safely."""
    tags_cfg = load_tags_config()
    mock_engine = _MockOcrEngine(
        ocr_view_text="AB",
        color_view_text="MALAYSIA KAD PENGENALAN MYKAD 990101-14-5555 WARGANEGARA",
    )
    clf = OcrKeywordClassifier(tags_cfg, min_ocr_chars=25, ocr_engine=mock_engine)
    ctx = PipelineContext(
        filename="fallback.png",
        original_rgb=mykad_rgb.copy(),
        current_rgb=mykad_rgb.copy(),
        views={"ocr": np.zeros(mykad_rgb.shape[:2], dtype=np.uint8)},
    )
    preds = clf.classify(ctx)
    assert mock_engine.calls == [2, 3]
    assert ctx.metadata["ocr_source_view"] == "current_rgb"
    assert preds[0].tag == "IC_MyKad"

    # Engine exception degrades gracefully
    broken_clf = OcrKeywordClassifier(tags_cfg, ocr_engine=_FailingOcrEngine())
    broken_ctx = PipelineContext(
        filename="broken.png",
        original_rgb=mykad_rgb.copy(),
        current_rgb=mykad_rgb.copy(),
    )
    broken_preds = broken_clf.classify(broken_ctx)
    assert broken_ctx.metadata["ocr_available"] is False
    assert len(broken_preds) == len(tags_cfg.tags)
    assert all(p.confidence == 0.0 for p in broken_preds)


def test_real_rapidocr_classifies_all_five_synthetic_hr_documents(
    mykad_rgb: np.ndarray,
    passport_rgb: np.ndarray,
    receipt_rgb: np.ndarray,
    mc_rgb: np.ndarray,
    bank_statement_rgb: np.ndarray,
) -> None:
    """Real bundled offline RapidOCR reads synthetic HR documents and ranks the right tag #1."""
    tags_cfg = load_tags_config()
    binarizer = OcrBinarizePreprocessor()
    clf = OcrKeywordClassifier(tags_cfg)

    cases = [
        ("mykad.png", mykad_rgb, "IC_MyKad"),
        ("passport.png", passport_rgb, "Passport"),
        ("receipt.png", receipt_rgb, "Receipt"),
        ("mc.png", mc_rgb, "Medical_Certificate"),
        ("bank.png", bank_statement_rgb, "Bank_Statement"),
    ]

    for filename, img, expected_tag in cases:
        ctx = PipelineContext(
            filename=filename,
            original_rgb=img.copy(),
            current_rgb=img.copy(),
        )
        ctx = binarizer.process(ctx)
        preds = clf.classify(ctx)

        assert ctx.metadata["ocr_available"] is True
        assert len(ctx.metadata["ocr_text"].strip()) > 10
        assert preds[0].tag == expected_tag
        assert preds[0].confidence > 0.4
        assert "990101-14-5555" not in " ".join(preds[0].reasons)
