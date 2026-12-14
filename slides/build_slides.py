"""Build both LaTeX Beamer PDF (slides/Nhom1_MarioPPO_Slides.pdf) and PowerPoint PPTX (slides/Nhom1_MarioPPO_Slides.pptx)."""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import pymupdf
from pptx import Presentation

ROOT = Path(__file__).resolve().parent.parent
SLIDES_DIR = Path(__file__).resolve().parent
TECTONIC_EXE = shutil.which("tectonic") or r"C:\Users\nonam\miniconda3\Library\bin\tectonic.exe"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from slides.build_pptx import OUTPUT_PPTX, TOTAL_SLIDES, build_pptx
from slides.build_slide_figures import build_all as build_slide_figures


def build_beamer_pdf(render_preview: bool = False) -> Path:
    proc = subprocess.run([TECTONIC_EXE, "-X", "compile", "slides.tex"], cwd=SLIDES_DIR, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Tectonic failed compiling slides.tex (exit {proc.returncode})")

    compiled = SLIDES_DIR / "slides.pdf"
    deliverable = SLIDES_DIR / "Nhom1_MarioPPO_Slides.pdf"
    shutil.copy2(compiled, deliverable)

    doc = pymupdf.open(deliverable)
    num_pages = len(doc)
    if render_preview:
        preview_dir = SLIDES_DIR / "preview_pages"
        preview_dir.mkdir(parents=True, exist_ok=True)
        for idx, page in enumerate(doc, start=1):
            pix = page.get_pixmap(dpi=150)
            pix.save(preview_dir / f"slide_{idx:02d}.png")
    doc.close()

    if num_pages != TOTAL_SLIDES:
        raise AssertionError(f"Expected {TOTAL_SLIDES} Beamer slides, got {num_pages}")
    print(f"[build_slides] Built {deliverable.name} ({num_pages} slides)")
    return deliverable


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Beamer PDF and PPTX slides for Group 1")
    parser.add_argument("--render-preview", action="store_true", help="Render Beamer slides as PNGs for inspection")
    args = parser.parse_args()

    build_slide_figures()
    build_beamer_pdf(render_preview=args.render_preview)
    pptx_path = build_pptx(OUTPUT_PPTX)
    prs = Presentation(pptx_path)
    if len(prs.slides) != TOTAL_SLIDES:
        raise AssertionError(f"Expected {TOTAL_SLIDES} PPTX slides, got {len(prs.slides)}")
    print(f"[build_slides] Built {pptx_path.name} ({len(prs.slides)} slides)")


if __name__ == "__main__":
    main()
