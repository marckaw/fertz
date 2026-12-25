"""
The workbook's visual language, as constants.

Every colour here is read off the old TEST sheet's own fills, so two years
of muscle memory transfers unchanged. See CLAUDE.md's GUI plan and the
"Colour language" table in the exploration notes for where each one appears
on the sheet.

Tones are semantic, not literal: a ColumnSpec declares what a cell *is*
(input / toggle / output), and the model resolves that to a brush at paint
time. That indirection is what lets the whole palette be re-themed later by
editing this one file.
"""

from __future__ import annotations

from PySide6.QtGui import QBrush, QColor

# -- the sheet's four fills -------------------------------------------------

INPUT = QColor("#DDEBF7")        # light blue  -- an editable input
TOGGLE = QColor("#9BC2E6")       # medium blue -- On? and the other switches
OUTPUT = QColor("#E2EFD9")       # light green -- computed, read off
OVERRIDDEN = QColor("#FFC000")   # amber       -- deliberately overridden
BENCHMARK = QColor("#A9D08E")    # strong green -- Quality_Ideal

SECTION = QColor("#F2F2F2")      # the sheet's blank separator rows
SECTION_TEXT = QColor("#404040")

# Heat ramp for the Error/% columns, standing in for the sheet's conditional
# formatting. White at 0 (no error) through to a saturated red at 1.
HEAT_COLD = QColor("#FFFFFF")
HEAT_HOT = QColor("#F8696B")

# A value that failed its band outright -- shown on nutrient rows whose
# delivered ppm sits outside floor..ceiling.
BAD_TEXT = QColor("#9C0006")
GOOD_TEXT = QColor("#375623")

# The small corner triangle marking a cell with a flag comment (M10) --
# Excel's own comment-indicator colour, so the convention transfers.
COMMENT_INDICATOR = QColor("#C00000")

# The two solve-rate trend lines on the Console tab's rate chart (M13) --
# not a sheet colour (this is a new GUI-only widget, nothing to port), just
# two lines saturated/dark enough to read clearly against the pastel tones
# above without being mistaken for one of them.
RATE_AVG = QColor("#2E75B6")       # slope (SlopeAvg) -- solid line
RATE_CURRENT = QColor("#ED7D31")   # slope_current (SlopeCur) -- dashed line

TONES = {
    "input": INPUT,
    "toggle": TOGGLE,
    "output": OUTPUT,
    "overridden": OVERRIDDEN,
    "benchmark": BENCHMARK,
    "section": SECTION,
    "plain": None,
}


def tone_brush(tone: str) -> QBrush | None:
    """The background for a static tone, or None to leave the cell alone."""
    colour = TONES.get(tone)
    return QBrush(colour) if colour is not None else None


def clamp_heat(fraction: float) -> float:
    """A heat value held to the 0..1 ramp `heat_brush` draws."""
    return min(max(fraction, 0.0), 1.0)


def heat_brush(fraction: float) -> QBrush:
    """
    Blend HEAT_COLD -> HEAT_HOT across 0..1, mirroring the sheet's colour
    scales on the `%` columns. Values outside the range are clamped rather
    than rejected: a heat callable is a display hint, and a panel that
    momentarily reports 1.4 should look maximally hot, not raise.
    """
    fraction = clamp_heat(fraction)
    return QBrush(QColor(
        round(HEAT_COLD.red() + (HEAT_HOT.red() - HEAT_COLD.red()) * fraction),
        round(HEAT_COLD.green() + (HEAT_HOT.green() - HEAT_COLD.green()) * fraction),
        round(HEAT_COLD.blue() + (HEAT_HOT.blue() - HEAT_COLD.blue()) * fraction),
    ))


def flag_brush(hex_color: str) -> QBrush:
    """A cell's manual flag colour (M10) -- a plain, un-blended fill from
    flags.py's PALETTE, shown ahead of/instead of the tone/heat brush
    the same way a manually-coloured cell in Excel visually replaces its
    conditional formatting rather than blending with it."""
    return QBrush(QColor(hex_color))


def mono_font():
    """The workbook's log pane is fixed-width; so is ours."""
    from PySide6.QtGui import QFontDatabase
    return QFontDatabase.systemFont(QFontDatabase.FixedFont)
