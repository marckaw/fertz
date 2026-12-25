"""
Issue #211 (plantz #188 step 7): EXPORT sends the mixing sheet's data to the
plantz app's Fertilizer tab. Since #223 (the user, 2026-11-26) EXPORT writes no
.html or .json file, and since #226 it sends no html either: plantz renders
the sheet from the snapshot (rows, stages, ec, notes, concentrate).

No Qt here: app.py's EXPORT handler runs `post_export` in a worker thread
and shows the `PostResult` (status line on success, a message box on
failure). Standard library only (urllib), so the frozen .exe gains no
dependency.

Posting is off by default. Target and key come from the environment:
- FERTZ_PLANTZ_URL: plantz's base URL. No default: unset or empty turns
  posting off and the EXPORT control stays disabled.
- FERTZ_PLANTZ_KEY: the same value as plantz's PLANTZ_FERTZ_KEY. Both can
  live as Windows user variables (#211). A fertz started from WSL does not
  inherit Windows variables, so when the process environment lacks one under
  WSL, `plantz_target` reads the Windows user variable through powershell.exe
  (#225; ~0.5 s per variable, so callers resolve it off the GUI thread).
  Key still unset or empty: nothing is sent and the caller says so.

Strict JSON (allow_nan=False): plantz stores the snapshot under SQLite's
json_valid, which refuses NaN and Infinity.

The request is `POST <base URL>/api/fertz/exports` with the header
`Authorization: Bearer <key>` and a JSON body {"recipe", "title",
"exported_at", "snapshot"} (`export_payload`).

plantz answers 201 {"id", "url"} with `url` a path, joined here to the base
URL; 401 (key), 413 (over 2 MB) and 422 (a bad field) carry {"error"}.
"""

from __future__ import annotations

import json
import os
import platform
import socket
import subprocess
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Callable, Mapping
from urllib.parse import urljoin

DEFAULT_URL = ""  # posting is off until FERTZ_PLANTZ_URL is set
URL_ENV = "FERTZ_PLANTZ_URL"
KEY_ENV = "FERTZ_PLANTZ_KEY"
API_PATH = "/api/fertz/exports"
TIMEOUT_S = 10.0
NO_KEY_MESSAGE = "not sent to plantz (no key set)"
NO_URL_MESSAGE = "not sent to plantz (no URL set)"
DISABLED_TOOLTIP = (
    f"Posting to plantz is off. Set {URL_ENV} (and {KEY_ENV}) to turn it on.")
WINDOWS_LOOKUP_TIMEOUT_S = 10.0


@dataclass(frozen=True)
class PostResult:
    ok: bool
    message: str
    url: str | None = None


def running_under_wsl(env: Mapping[str, str] | None = None,
                      release: str | None = None) -> bool:
    env = os.environ if env is None else env
    release = platform.release() if release is None else release
    return bool(env.get("WSL_DISTRO_NAME")) or "microsoft" in release.lower()


def windows_user_variable(name: str) -> str:
    """A Windows user environment variable, read from WSL through
    powershell.exe; "" when it is unset or the lookup fails."""
    command = f"[Environment]::GetEnvironmentVariable('{name}','User')"
    try:
        done = subprocess.run(
            ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command",
             command], capture_output=True, text=True,
            timeout=WINDOWS_LOOKUP_TIMEOUT_S, check=False)
    except (OSError, subprocess.SubprocessError):
        return ""
    return done.stdout.strip() if done.returncode == 0 else ""


def plantz_target(env: Mapping[str, str] | None = None,
                  windows_lookup: Callable[[str], str] | None = None,
                  under_wsl: bool | None = None) -> tuple[str, str]:
    """(base URL without a trailing slash, key); each is "" when unset.
    Under WSL, a value missing from `env` is read from the Windows user
    variable of the same name (#225). May block ~0.5 s per variable: call
    it off the GUI thread."""
    env = os.environ if env is None else env
    wsl = running_under_wsl(env) if under_wsl is None else under_wsl
    lookup = windows_lookup or windows_user_variable

    def setting(name: str) -> str:
        value = (env.get(name) or "").strip()
        if not value and wsl:
            value = lookup(name).strip()
        return value

    return (setting(URL_ENV) or DEFAULT_URL).rstrip("/"), setting(KEY_ENV)


def concentrate_block(formulation, result) -> dict[str, Any]:
    """Issue #226: the report plantz's sheet reads as `snapshot["concentrate"]`
    (fertz/concentrate.py). Slow (seconds: it reruns the pH block per factor
    and target), so call it off the GUI thread. A failure is reported in the
    block, not raised: the export still goes out and the sheet says why it has
    no concentrate table."""
    from fertz import concentrate
    try:
        factors, targets = concentrate.settings(formulation)
        return concentrate.concentrate_report(
            formulation, result, factors, targets)
    except Exception as exc:  # noqa: BLE001 -- see the docstring
        return {"schema": concentrate.SCHEMA,
                "unsupported_reason": f"concentrate report failed: {exc}"}


def export_payload(recipe: str, title: str, snapshot: dict[str, Any],
                   rows: list[dict[str, Any]],
                   stages: list[dict[str, Any]] | None,
                   ec: dict[str, float] | None, notes: list[str],
                   concentrate: dict[str, Any] | None = None,
                   exported_at: datetime | None = None) -> dict[str, Any]:
    """The body plantz stores: the .json snapshot plus what the sheet is
    rendered from (rows, stages, ec, notes, and the #226 concentrate block).
    No html: plantz renders the sheet (#226). `exported_at` carries this
    machine's UTC offset (plantz refuses a timestamp without one)."""
    moment = (exported_at or datetime.now()).astimezone()
    body = {**snapshot, "rows": rows, "stages": list(stages or []),
            "ec": ec, "notes": list(notes)}
    if concentrate is not None:
        body["concentrate"] = concentrate
    return {
        "recipe": recipe,
        "title": title,
        "exported_at": moment.isoformat(timespec="seconds"),
        "snapshot": body,
    }


def _error_text(exc: urllib.error.HTTPError) -> str:
    try:
        detail = json.loads(exc.read().decode("utf-8")).get("error")
    except (ValueError, AttributeError, OSError):
        detail = None
    return f"HTTP {exc.code}" + (f" ({detail})" if detail else "")


def post_export(payload: dict[str, Any], base_url: str, key: str,
                timeout: float | None = None,
                opener: Callable[..., Any] | None = None,
                ) -> PostResult:
    """POST `payload` to plantz. Never raises for a network or HTTP
    problem: the caller shows `message`; nothing is saved locally.
    `timeout` defaults to TIMEOUT_S, read per call."""
    timeout = TIMEOUT_S if timeout is None else timeout
    opener = opener or urllib.request.urlopen
    if not base_url:
        return PostResult(False, NO_URL_MESSAGE)
    if not key:
        return PostResult(False, NO_KEY_MESSAGE)
    endpoint = base_url.rstrip("/") + API_PATH
    try:
        data = json.dumps(payload, allow_nan=False).encode("utf-8")
    except (TypeError, ValueError) as exc:
        return PostResult(False, f"could not encode the export: {exc}")
    request = urllib.request.Request(
        endpoint, data=data, method="POST",
        headers={"Content-Type": "application/json",
                 "Authorization": f"Bearer {key}"})
    try:
        with opener(request, timeout=timeout) as response:
            status = response.status
            body = response.read()
    except urllib.error.HTTPError as exc:
        return PostResult(False, f"plantz refused the export: "
                                 f"{_error_text(exc)}")
    except (TimeoutError, socket.timeout):
        return PostResult(False, f"plantz did not answer within "
                                 f"{timeout:g} s ({endpoint})")
    except urllib.error.URLError as exc:
        reason = exc.reason
        if isinstance(reason, (TimeoutError, socket.timeout)):
            return PostResult(False, f"plantz did not answer within "
                                     f"{timeout:g} s ({endpoint})")
        return PostResult(False, f"could not reach plantz at {endpoint}: "
                                 f"{reason}")
    except OSError as exc:
        return PostResult(False, f"could not reach plantz at {endpoint}: "
                                 f"{exc}")
    if status != 201:
        return PostResult(False, f"plantz answered HTTP {status}, "
                                 f"expected 201")
    try:
        path = json.loads(body.decode("utf-8"))["url"]
    except (ValueError, KeyError, TypeError):
        return PostResult(True, f"sent to plantz ({base_url})", base_url)
    url = urljoin(base_url + "/", path)
    return PostResult(True, f"sent to plantz: {url}", url)
