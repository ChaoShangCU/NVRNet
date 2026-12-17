"""Shared figure setup: repository imports, output folder, fonts.

The paper figures use Arial. Arial is not redistributed here; put arial.ttf / arialbd.ttf in a folder and set `fonts:` in
config/paths.yaml to use it. Without it matplotlib falls back to DejaVu Sans (same layout, slightly different glyph widths).
"""
from __future__ import annotations
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
from config.paths import P  # noqa: E402


def register_fonts():
    from matplotlib import font_manager
    if P.fonts and P.fonts.is_dir():
        for f in sorted(P.fonts.glob("*.ttf")): font_manager.fontManager.addfont(str(f))


def out_dir() -> Path:
    P.figures_out.mkdir(parents=True, exist_ok=True); return P.figures_out
