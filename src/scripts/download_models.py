"""One-time helper to verify RapidOCR models and cache OpenCLIP weights locally."""

from __future__ import annotations

import argparse
import os


def main() -> None:
    parser = argparse.ArgumentParser(description="Pre-cache offline OCR and CLIP weights.")
    parser.add_argument("--model-name", default="ViT-B-32", help="OpenCLIP architecture name.")
    parser.add_argument(
        "--pretrained",
        default="laion2b_s34b_b79k",
        help="OpenCLIP pretrained tag.",
    )
    args = parser.parse_args()

    from rapidocr_onnxruntime import RapidOCR

    ocr = RapidOCR()
    print(f"RapidOCR ready (bundled ONNX models loaded): {type(ocr).__name__}")

    import open_clip

    os.environ.pop("HF_HUB_OFFLINE", None)
    model, _, preprocess = open_clip.create_model_and_transforms(
        args.model_name,
        pretrained=args.pretrained,
    )
    tokenizer = open_clip.get_tokenizer(args.model_name)
    model.eval()
    print(
        f"OpenCLIP cached & ready: model={args.model_name}, "
        f"pretrained={args.pretrained}, preprocess={type(preprocess).__name__}, "
        f"tokenizer={type(tokenizer).__name__}"
    )


if __name__ == "__main__":
    main()
