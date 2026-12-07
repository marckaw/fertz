"""Small shared widget adaptations for known platform defects.

Qt's normal widgets remain the default everywhere.  The only exception is a
WSLg popup-surface bug: native Wayland can leave a dismissed popup painted
forever, while XWayland leaves it briefly.  On that one platform we launch
through XWayland and shrink a combo popup before Qt unmaps it, which gives
WSLg a final geometry update instead of a stale surface.

A second WSLg defect (issue #224): WSLg's compositor (Weston 1.0.79 here)
maximizes any window, X11 or native Wayland, to about 600 x 600 px whatever
the screen size, while marking it maximized. `wslg_fill_rect` gives the
rectangle a window should take instead: the Windows work area (screen less
the taskbar, which WSLg's own screen geometry does not exclude).
"""

from __future__ import annotations

import os
import platform
import subprocess
from collections.abc import MutableMapping

from PySide6.QtCore import QRect
from PySide6.QtWidgets import QApplication, QComboBox

_WORK_AREA_SCRIPT = (
    "Add-Type -AssemblyName System.Windows.Forms; "
    "$s=[System.Windows.Forms.Screen]::PrimaryScreen; "
    "$b=$s.Bounds; $w=$s.WorkingArea; "
    "\"$($b.Width) $($b.Height) $($w.X) $($w.Y) $($w.Width) $($w.Height)\"")
_work_area_cache: list[tuple[int, ...] | None] = []


def _is_wslg(environ: MutableMapping[str, str] | None = None, *,
             system: str | None = None, release: str | None = None) -> bool:
    """Whether this process has WSLg's Wayland *and* XWayland displays.

    WSL alone is not enough: an ordinary non-GUI WSL shell must not be forced
    onto an unavailable X11 backend.  ``system`` and ``release`` are optional
    test seams; production callers use the host values.
    """
    environ = os.environ if environ is None else environ
    system = platform.system() if system is None else system
    release = platform.release() if release is None else release
    is_wsl = bool(environ.get("WSL_DISTRO_NAME")
                  or "microsoft" in release.lower())
    return (system == "Linux" and is_wsl
            and bool(environ.get("DISPLAY"))
            and bool(environ.get("WAYLAND_DISPLAY")))


def is_wslg() -> bool:
    return _is_wslg()


def _windows_work_area() -> tuple[int, ...] | None:
    """(screen width, screen height, work x, y, width, height) of the primary
    Windows monitor, read once through powershell.exe (~0.5 s); None when
    the lookup fails."""
    if not _work_area_cache:
        value = None
        try:
            done = subprocess.run(
                ["powershell.exe", "-NoProfile", "-NonInteractive",
                 "-Command", _WORK_AREA_SCRIPT],
                capture_output=True, text=True, timeout=10, check=False)
            numbers = tuple(int(n) for n in done.stdout.split())
            if done.returncode == 0 and len(numbers) == 6 and min(numbers[:2]) > 0:
                value = numbers
        except (OSError, subprocess.SubprocessError, ValueError):
            value = None
        _work_area_cache.append(value)
    return _work_area_cache[0]


def wslg_fill_rect(screen_rect: QRect,
                   work_area: tuple[int, ...] | None = None) -> QRect:
    """Issue #224: the outer (frame) rectangle a WSLg window takes in place
    of a maximize. `screen_rect` is Qt's screen geometry; the Windows work
    area is scaled onto it in case WSLg's coordinates differ from Windows'.
    Without a work area, the whole Qt screen."""
    area = _windows_work_area() if work_area is None else work_area
    if not area:
        return QRect(screen_rect)
    screen_w, screen_h, x, y, w, h = area
    sx = screen_rect.width() / screen_w
    sy = screen_rect.height() / screen_h
    return QRect(screen_rect.x() + round(x * sx), screen_rect.y() + round(y * sy),
                 round(w * sx), round(h * sy))


def configure_qt_platform(environ: MutableMapping[str, str] | None = None) -> None:
    """Prefer XWayland for WSLg unless the user selected a Qt backend.

    This must run before ``QApplication`` exists: Qt chooses its QPA backend
    during application construction.  An explicitly present environment key,
    including an intentionally empty one, is never overwritten.
    """
    environ = os.environ if environ is None else environ
    if _is_wslg(environ) and "QT_QPA_PLATFORM" not in environ:
        environ["QT_QPA_PLATFORM"] = "xcb"


class ComboBox(QComboBox):
    """A normal combo box, with WSLg's XWayland popup workaround when needed."""

    def _shrink_popup_for_wslg(self) -> bool:
        app = QApplication.instance()
        return bool(app is not None and app.platformName() == "xcb"
                    and _is_wslg())

    def _prepare_popup_for_hide(self) -> None:
        """Send WSLg its final popup geometry before Qt unmaps the surface."""
        popup = self.view().window()
        if popup.isVisible():
            # WSLg can retain an unmap's final buffer.  Sending this resize
            # before Qt's normal unmap clears that stale surface.
            popup.resize(1, 1)

    def hidePopup(self) -> None:
        if self._shrink_popup_for_wslg():
            self._prepare_popup_for_hide()
        super().hidePopup()
