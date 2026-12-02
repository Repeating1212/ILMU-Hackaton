"""Static structure, offline hygiene, and ES module import integrity checks for src/frontend."""

from __future__ import annotations

import re
from pathlib import Path

FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"

REQUIRED_FILES = [
    "index.html",
    "assets/styles.css",
    "assets/js/dom.js",
    "assets/js/api.js",
    "assets/js/state.js",
    "assets/js/pipeline.js",
    "assets/js/demo.js",
    "assets/js/inspector.js",
    "assets/js/review.js",
    "assets/js/tags.js",
    "assets/js/main.js",
]


def test_frontend_required_files_exist() -> None:
    """All zero-build frontend assets and ES modules must exist and be non-empty."""
    for rel_path in REQUIRED_FILES:
        file_path = FRONTEND_DIR / rel_path
        assert file_path.is_file(), f"Missing frontend file: {rel_path}"
        assert file_path.read_text(encoding="utf-8").strip(), f"Empty frontend file: {rel_path}"


def test_frontend_zero_external_network_assets() -> None:
    """Frontend files must contain zero http:// or https:// external CDN/script/font URLs."""
    pattern = re.compile(r"https?://", re.IGNORECASE)
    for asset in FRONTEND_DIR.rglob("*"):
        if asset.is_file() and asset.suffix.lower() in {".html", ".css", ".js"}:
            text = asset.read_text(encoding="utf-8")
            match = pattern.search(text)
            assert match is None, (
                f"External URL found in {asset.relative_to(FRONTEND_DIR)}: {match.group(0)}"
            )


def test_frontend_asset_and_module_imports_resolve() -> None:
    """All HTML /assets/* links and JS relative ES module imports must resolve on disk."""
    index_html = (FRONTEND_DIR / "index.html").read_text(encoding="utf-8")
    asset_refs = re.findall(r'(?:href|src)="(/assets/[^"]+)"', index_html)
    assert "/assets/styles.css" in asset_refs
    assert "/assets/js/main.js" in asset_refs

    for ref in asset_refs:
        target = FRONTEND_DIR / ref.lstrip("/")
        assert target.is_file(), f"Broken asset link in index.html: {ref}"

    import_pattern = re.compile(r"""import\s+[\s\S]*?\s+from\s+["'](\.[^"']+)["']\s*;""")
    for js_file in (FRONTEND_DIR / "assets" / "js").glob("*.js"):
        source = js_file.read_text(encoding="utf-8")
        for rel_import in import_pattern.findall(source):
            resolved = (js_file.parent / rel_import).resolve()
            assert resolved.is_file(), (
                f"Broken ES import '{rel_import}' in {js_file.name}"
            )
