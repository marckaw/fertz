"""
The Console tab's solve-rate trend chart (M13).

Reads `Session.progress_history` (a bounded `ProgressSample` deque,
appended in `Session.set_snapshot(..., live=True)`) and repaints on
`session.live_tick`/`progress_history_reset` -- it holds no state of its
own beyond the timescale selector's current choice, so there is nothing to
keep in sync by hand: every repaint reads the buffer fresh.

Both rates are robust signed improvement trends: `slope` averages up to
30 active seconds; `slope_current` covers up to 5. Positive means reducing
score, negative means worsening. Values are scaled by 1,000,000, as in
the status strip/log. The chart renders the solver's rates unchanged.

One custom-painted `QWidget` (`_RateCanvas`), following the two documented
gotchas from `views.py`'s `GroupHeaderView` (the codebase's other
hand-painted widget): a plain `QWidget` (not scroll-area-derived) paints
into `self` directly, one `QPainter` per paint pass, always closed in a
`finally: painter.end()`.
"""

from __future__ import annotations

import math

from PySide6.QtCore import QPointF, QRectF, QSettings, QSize, Qt
from PySide6.QtGui import QFontMetrics, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QVBoxLayout, QWidget

from fertz.solver import SLOPE_DISPLAY_SCALE

from . import formatting
from .session import Session
from .widgets import ComboBox

_ORG, _APP = "fertz", "fertz_gui"

# (label, window in seconds -- None means "whole run", no filter)
_WINDOWS = [("Last 30s", 30.0), ("Last 2m", 120.0), ("Last 5m", 300.0),
            ("Whole run", None)]
_DEFAULT_WINDOW_LABEL = "Whole run"
_SETTINGS_KEY = "console/timescale"

_MARGIN = 6
_AXIS_LEFT = 44
_AXIS_BOTTOM = 18
_LEGEND_HEIGHT = 16
_AXIS_LABEL_GAP = 6


def _nice_step(raw_step: float) -> float:
    """Round a step up to the nearest 1/2/5 x 10^n."""
    if raw_step <= 0:
        return 1.0
    exponent = math.floor(math.log10(raw_step))
    fraction = raw_step / 10 ** exponent
    if fraction <= 1:
        nice_fraction = 1
    elif fraction <= 2:
        nice_fraction = 2
    elif fraction <= 5:
        nice_fraction = 5
    else:
        nice_fraction = 10
    return nice_fraction * 10 ** exponent


def _format_axis_value(value: float, step: float) -> str:
    """Y-axis tick label -- bare number, no unit suffix (matches the
    status bar / solve log's existing bare-number convention for this
    SLOPE_DISPLAY_SCALE-scaled value; no unit string exists anywhere in
    the codebase for it). Decimal count is driven by the tick step so
    all labels on one axis share the same precision."""
    if step >= 100:
        decimals = 0
    elif step >= 10:
        decimals = 1
    elif step >= 1:
        decimals = 2
    elif step >= 0.1:
        decimals = 3
    else:
        decimals = 4
    return f"{value:.{decimals}f}"


def _format_elapsed(seconds: float, latest_elapsed: float) -> str:
    """X-axis tick label in actual run-elapsed time.

    All ticks use the format appropriate for the newest displayed sample,
    avoiding mixed ``80s``/``1:10`` labels when a window crosses a boundary.
    """
    seconds = max(seconds, 0.0)
    if latest_elapsed < 90:
        return f"{seconds:.0f}s"
    minutes, secs = divmod(int(seconds), 60)
    if latest_elapsed < 3600:
        return f"{minutes}:{secs:02d}"
    hours, minutes = divmod(minutes, 60)
    return f"{hours}:{minutes:02d}:{secs:02d}"


def _y_axis_ticks(y_min: float, y_span: float,
                  y_step: float) -> list[tuple[float, str]]:
    """Return the stable, formatted tick sequence for one Y axis."""
    ticks = []
    y = y_min
    while y <= y_min + y_span + 1e-9:
        ticks.append((y, _format_axis_value(y, y_step)))
        y += y_step
    return ticks


def _axis_left_margin(metrics: QFontMetrics, labels: list[str]) -> int:
    """Width needed for Y labels, their gap, and the outer canvas padding."""
    widest = max((metrics.horizontalAdvance(label) for label in labels), default=0)
    return max(_AXIS_LEFT, _MARGIN + _AXIS_LABEL_GAP + widest)


class ProgressChartWidget(QWidget):
    """Timescale selector + the rate-trend canvas below it."""

    def __init__(self, session: Session, parent=None):
        super().__init__(parent)
        self.session = session

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)

        self._timescale = ComboBox()
        for label, _seconds in _WINDOWS:
            self._timescale.addItem(label)
        saved = QSettings(_ORG, _APP).value(
            _SETTINGS_KEY, _DEFAULT_WINDOW_LABEL, type=str)
        index = self._timescale.findText(saved)
        self._timescale.setCurrentIndex(
            index if index >= 0 else len(_WINDOWS) - 1)
        self._timescale.currentIndexChanged.connect(self._on_timescale_changed)
        layout.addWidget(self._timescale)

        self._canvas = _RateCanvas(session, self._window_seconds)
        self._canvas.setToolTip(
            "Score improvement ×1,000,000 per active second. "
            "Positive = improving; negative = worsening. "
            "Robust trends over up to 30s (average) and 5s (recent); "
            "available after 1s, including initial hold. "
            "Pauses freeze the rates; objective changes restart them.")
        layout.addWidget(self._canvas)

        session.live_tick.connect(self._canvas.update)
        session.progress_history_reset.connect(self._canvas.update)

    def _window_seconds(self) -> float | None:
        return _WINDOWS[self._timescale.currentIndex()][1]

    def _on_timescale_changed(self, index: int) -> None:
        QSettings(_ORG, _APP).setValue(
            _SETTINGS_KEY, self._timescale.itemText(index))
        self._canvas.update()


class _RateCanvas(QWidget):
    """The actual painted plot -- kept as a separate inner widget so
    `ProgressChartWidget`'s own layout (selector + canvas) stays a plain
    Qt composition; only this class does any custom painting."""

    def __init__(self, session: Session, window_getter, parent=None):
        super().__init__(parent)
        self.session = session
        self._window_getter = window_getter

    def sizeHint(self) -> QSize:
        return QSize(400, 140)

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        try:
            self._paint(painter)
        finally:
            painter.end()

    def _paint(self, painter: QPainter) -> None:
        rect = self.rect()
        painter.fillRect(rect, self.palette().base())

        history = self.session.progress_history
        if not history:
            self._draw_placeholder(painter, rect, "(no run in progress)")
            return

        window = self._window_getter()
        latest_elapsed = history[-1].elapsed
        if window is None:
            samples = list(history)
        else:
            cutoff = latest_elapsed - window
            samples = [s for s in history if s.elapsed >= cutoff]
        if not samples:
            self._draw_placeholder(painter, rect, "(no samples in this window)")
            return

        ready = [s for s in samples if s.slope_ready]
        if not ready:
            self._draw_placeholder(painter, rect, "(gathering samples...)")
            return

        x_min = samples[0].elapsed
        x_span = max(samples[-1].elapsed - x_min, 1e-6)

        values = [s.slope * SLOPE_DISPLAY_SCALE for s in ready]
        values += [s.slope_current * SLOPE_DISPLAY_SCALE for s in ready]
        raw_min, raw_max = min(0.0, min(values)), max(0.0, max(values))
        if raw_max <= raw_min:
            raw_max = raw_min + 1.0
        y_step = _nice_step((raw_max - raw_min) / 2)
        y_min = math.floor(raw_min / y_step) * y_step
        y_max = math.ceil(raw_max / y_step) * y_step
        y_span = y_max - y_min
        y_ticks = _y_axis_ticks(y_min, y_span, y_step)
        axis_left = _axis_left_margin(
            QFontMetrics(self.font()), [label for _value, label in y_ticks])

        plot = QRectF(rect).adjusted(
            axis_left, _MARGIN, -_MARGIN, -(_AXIS_BOTTOM + _LEGEND_HEIGHT))
        if plot.width() <= 0 or plot.height() <= 0:
            return

        # Axis lines.
        painter.setPen(QPen(self.palette().mid().color(), 1))
        painter.drawLine(plot.bottomLeft(), plot.bottomRight())
        painter.drawLine(plot.bottomLeft(), plot.topLeft())

        self._draw_axis_labels(painter, plot, x_min, x_span, y_min, y_span,
                               y_ticks)

        # Phase-boundary markers -- a thin dotted vertical line + label at
        # the first sample of each phase change within the window.
        painter.setPen(QPen(formatting.SECTION_TEXT, 1, Qt.DotLine))
        last_phase = "<unset>"
        for sample in samples:
            if sample.phase != last_phase:
                last_phase = sample.phase
                x = plot.left() + (sample.elapsed - x_min) / x_span * plot.width()
                painter.drawLine(QPointF(x, plot.top()), QPointF(x, plot.bottom()))
                if sample.phase:
                    painter.drawText(QPointF(x + 2, plot.top() + 10), sample.phase)

        # Keep unready samples so phase/objective warmups break the lines.
        self._draw_series(painter, plot, samples,
                          lambda s: s.slope * SLOPE_DISPLAY_SCALE,
                          x_min, x_span, y_min, y_span,
                          formatting.RATE_AVG, Qt.SolidLine)
        self._draw_series(painter, plot, samples,
                          lambda s: s.slope_current * SLOPE_DISPLAY_SCALE,
                          x_min, x_span, y_min, y_span,
                          formatting.RATE_CURRENT, Qt.DashLine)

        self._draw_legend(painter, rect, plot.left())

    def _draw_series(self, painter, plot, samples, value_of, x_min, x_span,
                     y_min, y_span, color, style) -> None:
        path = QPainterPath()
        connected = False
        phase = None
        for sample in samples:
            if not sample.slope_ready:
                connected = False
                continue
            x = plot.left() + (sample.elapsed - x_min) / x_span * plot.width()
            y = plot.bottom() - (value_of(sample) - y_min) / y_span * plot.height()
            if not connected or sample.phase != phase:
                path.moveTo(x, y)
            else:
                path.lineTo(x, y)
            connected = True
            phase = sample.phase
        painter.setPen(QPen(color, 2, style))
        painter.drawPath(path)

    def _draw_axis_labels(self, painter: QPainter, plot: QRectF,
                          x_min: float, x_span: float,
                          y_min: float, y_span: float,
                          y_ticks: list[tuple[float, str]]) -> None:
        metrics = QFontMetrics(self.font())
        tick_pen = QPen(self.palette().mid().color(), 1)
        text_color = self.palette().text().color()

        # Y axis: one tick per y_step from y_min to y_max, right-aligned
        # against the tick mark.
        for y, label in y_ticks:
            py = plot.bottom() - (y - y_min) / y_span * plot.height()
            painter.setPen(tick_pen)
            painter.drawLine(QPointF(plot.left() - 4, py), QPointF(plot.left(), py))
            text_width = metrics.horizontalAdvance(label)
            painter.setPen(text_color)
            painter.drawText(
                QPointF(plot.left() - _AXIS_LABEL_GAP - text_width,
                        py + metrics.ascent() / 2 - 1),
                label)

        # X axis: 3 ticks (min/mid/max), or 1 if the window is ~empty.
        x_fracs = (0.0, 0.5, 1.0) if x_span > 1.0 else (0.0,)
        latest_elapsed = x_min + x_span
        for frac in x_fracs:
            elapsed = x_min + frac * x_span
            x = plot.left() + frac * plot.width()
            painter.setPen(tick_pen)
            painter.drawLine(QPointF(x, plot.bottom()), QPointF(x, plot.bottom() + 4))
            label = _format_elapsed(elapsed, latest_elapsed)
            text_width = metrics.horizontalAdvance(label)
            text_x = max(plot.left(), min(x - text_width / 2, plot.right() - text_width))
            painter.setPen(text_color)
            painter.drawText(
                QPointF(text_x, plot.bottom() + 4 + metrics.ascent()), label)

    def _draw_legend(self, painter: QPainter, rect, axis_left: float) -> None:
        y = rect.bottom() - _LEGEND_HEIGHT / 2
        text_color = self.palette().text().color()

        painter.setPen(QPen(formatting.RATE_AVG, 2, Qt.SolidLine))
        painter.drawLine(QPointF(axis_left, y), QPointF(axis_left + 16, y))
        painter.setPen(text_color)
        painter.drawText(QPointF(axis_left + 20, y + 4), "avg 30s")

        painter.setPen(QPen(formatting.RATE_CURRENT, 2, Qt.DashLine))
        painter.drawLine(QPointF(axis_left + 100, y), QPointF(axis_left + 116, y))
        painter.setPen(text_color)
        painter.drawText(QPointF(axis_left + 120, y + 4), "recent 5s")

    def _draw_placeholder(self, painter: QPainter, rect, text: str) -> None:
        painter.setPen(self.palette().mid().color())
        painter.drawText(rect, Qt.AlignCenter, text)
