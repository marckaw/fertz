"""
Issue #211 (plantz #188 step 7): EXPORT posts the mixing sheet's data to
plantz. A local HTTP server stands in for plantz (success, 401, a timeout); a
closed port stands in for an unreachable plantz. Since #223 EXPORT writes no
file, and since #226 it sends no html: the payload carries the snapshot and
the concentrate report (built in the post thread). #225: under WSL a key
missing from the environment is read from the Windows user variable (the URL
too; posting is off with no URL). No live
solve: Session.load() evaluates the saved recipe only.

Run: python3 test_plantz_post.py
"""

from __future__ import annotations

import json
import os
import socket
import tempfile
import threading
import time
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox

from fertz.recipes import resolve_chain
from fertz_gui import plantz_post
from fertz_gui.app import MainWindow
from fertz_gui.mixing_sheet import render_snapshot_json

KEY = "test-key"


class FakePlantz:
    """A plantz stand-in on 127.0.0.1: records each post and answers with
    `status` and `body`, after `delay` seconds."""

    def __init__(self, status=201, body=None, delay=0.0):
        self.status, self.delay = status, delay
        self.body = body if body is not None else {"id": 7, "url": "/fertilizer/exports/7"}
        self.posts: list[dict] = []
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):  # noqa: N802 -- http.server's name
                length = int(self.headers["Content-Length"])
                fake.posts.append({"path": self.path,
                                   "auth": self.headers.get("Authorization"),
                                   "type": self.headers.get("Content-Type"),
                                   "body": json.loads(self.rfile.read(length))})
                time.sleep(fake.delay)
                data = json.dumps(fake.body).encode()
                try:
                    self.send_response(fake.status)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                except OSError:
                    pass  # the client gave up (timeout case)

            def log_message(self, format, *args):  # noqa: A002 -- http.server's name
                pass

        self.server = HTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


def closed_port_url() -> str:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return f"http://127.0.0.1:{probe.getsockname()[1]}"


def test_target_defaults_and_env() -> None:
    asked: list[str] = []

    def lookup(name: str) -> str:
        asked.append(name)
        return " win-key \n"

    assert plantz_post.DEFAULT_URL == ""  # posting is off by default
    assert plantz_post.plantz_target({}, under_wsl=False) == ("", "")
    assert plantz_post.plantz_target(
        {"FERTZ_PLANTZ_URL": "http://h:1/ ", "FERTZ_PLANTZ_KEY": " k "},
        windows_lookup=lookup, under_wsl=True) == ("http://h:1", "k")
    assert asked == []  # the process environment wins
    # #225: under WSL a missing key comes from the Windows user variable.
    assert plantz_post.plantz_target({}, windows_lookup=lookup, under_wsl=True) == (
        "win-key", "win-key")
    assert asked == ["FERTZ_PLANTZ_URL", "FERTZ_PLANTZ_KEY"]
    asked.clear()
    assert plantz_post.plantz_target({"FERTZ_PLANTZ_URL": "http://h:1"},
                                     windows_lookup=lookup, under_wsl=True) == (
        "http://h:1", "win-key")
    assert asked == ["FERTZ_PLANTZ_KEY"]
    assert plantz_post.plantz_target({}, windows_lookup=lambda n: "", under_wsl=True)[1] == ""
    assert plantz_post.running_under_wsl({}, release="6.18.58.1-microsoft-standard-WSL2")
    assert plantz_post.running_under_wsl({"WSL_DISTRO_NAME": "Ubuntu"}, release="6.1")
    assert not plantz_post.running_under_wsl({}, release="6.1.0-generic")


def test_payload_carries_an_offset_and_the_sheet_inputs() -> None:
    moment = datetime(2026, 11, 20, 9, 30, tzinfo=timezone(timedelta(hours=-5)))
    payload = plantz_post.export_payload(
        "LEAFY-100", "LEAFY-100-mixing", {"gallons": 5.0, "pH": 5.8},
        [{"name": "KNO3", "qty": 1.0, "unit": "g"}], None, {"avg": 1.0}, ["note"],
        exported_at=moment)
    assert payload["exported_at"] == "2026-11-20T09:30:00-05:00"
    assert "html" not in payload
    assert datetime.fromisoformat(
        plantz_post.export_payload("r", "t", {}, [], None, None, [])["exported_at"]).tzinfo
    assert payload["snapshot"] == {"gallons": 5.0, "pH": 5.8, "rows": [{"name": "KNO3", "qty": 1.0, "unit": "g"}],
                                   "stages": [], "ec": {"avg": 1.0}, "notes": ["note"]}
    block = {"schema": 1, "factors": []}
    with_block = plantz_post.export_payload("r", "t", {}, [], None, None, [], block)
    assert with_block["snapshot"]["concentrate"] == block


def test_concentrate_block_reports_a_failure() -> None:
    """A report that raises still lets the export go out, with the reason."""
    block = plantz_post.concentrate_block(object(), object())
    assert block["schema"] == 1 and "concentrate report failed" in block["unsupported_reason"]
    json.dumps(block, allow_nan=False)


def test_post_success_and_refusals() -> None:
    payload = {"recipe": "r", "title": "t", "exported_at": "x", "snapshot": {}}
    fake = FakePlantz()
    try:
        result = plantz_post.post_export(payload, fake.url + "/", KEY)
        assert result == plantz_post.PostResult(
            True, f"sent to plantz: {fake.url}/fertilizer/exports/7", f"{fake.url}/fertilizer/exports/7"), result
        [post] = fake.posts
        assert (post["path"], post["auth"], post["type"]) == (
            "/api/fertz/exports", f"Bearer {KEY}", "application/json")
        assert post["body"] == payload

        fake.status, fake.body = 401, {"error": "missing or wrong key"}
        result = plantz_post.post_export(payload, fake.url, "wrong")
        assert result == plantz_post.PostResult(
            False, "plantz refused the export: HTTP 401 (missing or wrong key)"), result

        fake.status, fake.body = 200, {}
        assert not plantz_post.post_export(payload, fake.url, KEY).ok  # only 201 counts

        fake.status, fake.delay = 201, 1.5
        result = plantz_post.post_export(payload, fake.url, KEY, timeout=0.3)
        assert not result.ok and "did not answer within 0.3 s" in result.message, result
    finally:
        fake.close()

    result = plantz_post.post_export(payload, closed_port_url(), KEY)
    assert not result.ok and result.message.startswith("could not reach plantz at"), result

    sent = []
    result = plantz_post.post_export(payload, "http://unused", "", opener=lambda *a, **k: sent.append(a))
    assert result == plantz_post.PostResult(False, plantz_post.NO_KEY_MESSAGE) and sent == []

    result = plantz_post.post_export({**payload, "snapshot": {"x": float("nan")}}, "http://unused", KEY,
                                     opener=lambda *a, **k: sent.append(a))
    assert not result.ok and result.message.startswith("could not encode") and sent == [], result


def _export(window: MainWindow, env: dict, under_wsl: bool = False,
            windows_key: str = "") -> list:
    """Run EXPORT with `env` (and, under a pretend WSL, `windows_key` as
    the Windows user variable), wait for the post, and return the message
    boxes shown. Any Save dialog fails the test: EXPORT writes no file."""
    app = QApplication.instance()
    assert app is not None
    boxes: list = []
    real_target = plantz_post.plantz_target

    def target():
        return real_target(windows_lookup=lambda name: windows_key, under_wsl=under_wsl)

    with mock.patch.dict(os.environ, env, clear=False), \
            mock.patch.object(plantz_post, "plantz_target", target), \
            mock.patch.object(QFileDialog, "getSaveFileName",
                              side_effect=AssertionError("EXPORT opened a Save dialog")), \
            mock.patch.object(QMessageBox, "warning", side_effect=lambda *a: boxes.append(a)):
        for name in ("FERTZ_PLANTZ_URL", "FERTZ_PLANTZ_KEY"):
            if name not in env:
                os.environ.pop(name, None)
        window._plantz_thread = None
        window._export_mixing_sheet()
        thread = window._plantz_thread
        assert thread is not None
        thread.join(15)
        assert not thread.is_alive()
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:  # the queued result reaches the GUI thread
            app.processEvents()
            if "sending" not in window.statusBar().currentMessage():
                break
            time.sleep(0.02)
    return boxes


def test_export_posts_without_files() -> None:
    _app = QApplication.instance() or QApplication([])  # noqa: F841 -- keep it alive
    window = MainWindow()
    window.session.load(list(resolve_chain("data", "LEAFY-100-ACID")))
    fake = FakePlantz()
    title = window._export_default_name() + "-mixing"
    try:
        with tempfile.TemporaryDirectory() as tmp:
            os.chdir(tmp)  # a stray file write would land here
            env = {"FERTZ_PLANTZ_URL": fake.url, "FERTZ_PLANTZ_KEY": KEY}

            boxes = _export(window, env)
            assert boxes == []
            assert window.statusBar().currentMessage() == (
                f"{title}: sent to plantz: {fake.url}/fertilizer/exports/7")
            [post] = fake.posts
            body = post["body"]
            assert body["title"] == title and body["recipe"] == window._export_default_name()
            assert "html" not in body
            expected = json.loads(json.dumps(render_snapshot_json(window.session)))
            assert {k: body["snapshot"][k] for k in expected} == expected
            assert set(body["snapshot"]) - set(expected) == {
                "rows", "stages", "ec", "notes", "concentrate"}
            block = body["snapshot"]["concentrate"]  # built in the post thread
            assert block["schema"] == 1
            assert block.get("unsupported_reason") or (
                [f["factor"] for f in block["factors"]] == [1, 2, 3] and block["strengths"])
            assert body["snapshot"]["rows"] and body["snapshot"]["gallons"] is not None
            assert datetime.fromisoformat(body["exported_at"]).tzinfo is not None

            fake.status, fake.body = 401, {"error": "missing or wrong key"}
            [box] = _export(window, env)
            assert box[1] == "Not sent to plantz"
            assert box[2].startswith("plantz refused the export: HTTP 401 (missing or wrong key)")
            assert "Nothing was saved" in box[2]
            assert window.statusBar().currentMessage() == f"{title}: not sent to plantz"
            fake.status, fake.body = 201, {"id": 7, "url": "/fertilizer/exports/7"}

            # No key anywhere: nothing posted, and a box (nothing is saved).
            posts_before = len(fake.posts)
            [box] = _export(window, {"FERTZ_PLANTZ_URL": fake.url})
            assert len(fake.posts) == posts_before and "No plantz key" in box[2], box[2]

            # #225: started from WSL without the variable, the Windows key is used.
            boxes = _export(window, {"FERTZ_PLANTZ_URL": fake.url}, under_wsl=True,
                            windows_key=KEY)
            assert boxes == [] and fake.posts[-1]["auth"] == f"Bearer {KEY}"
            assert len(fake.posts) == posts_before + 1

            # No URL anywhere: nothing posted, and a box naming the variable.
            posts_before = len(fake.posts)
            [box] = _export(window, {"FERTZ_PLANTZ_KEY": KEY})
            assert len(fake.posts) == posts_before and "No plantz URL" in box[2], box[2]
            assert "FERTZ_PLANTZ_URL" in box[2]

            # Last: the single-threaded stand-in stays asleep after this one.
            fake.delay = plantz_post.TIMEOUT_S + 1
            with mock.patch.object(plantz_post, "TIMEOUT_S", 0.3):
                [box] = _export(window, env)
            assert "did not answer within 0.3 s" in box[2], box[2]
            assert os.listdir(tmp) == []
    finally:
        os.chdir(Path(__file__).parent)
        fake.close()
        window.close()


def test_export_control_follows_the_url() -> None:
    """Posting is off by default: the control stays disabled, with a tooltip
    naming the variables, until FERTZ_PLANTZ_URL is set."""
    _app = QApplication.instance() or QApplication([])  # noqa: F841
    with mock.patch.dict(os.environ, {}, clear=False), \
            mock.patch.object(plantz_post, "running_under_wsl", return_value=False):
        os.environ.pop("FERTZ_PLANTZ_URL", None)
        window = MainWindow()
        try:
            window.session.load(list(resolve_chain("data", "LEAFY-100-ACID")))
            assert not window.export_button.isEnabled()
            assert "FERTZ_PLANTZ_URL" in window.export_button.toolTip()
            os.environ["FERTZ_PLANTZ_URL"] = "http://127.0.0.1:1"
            window._resolve_plantz_available()
            assert window.export_button.isEnabled()
            assert "FERTZ_PLANTZ_URL" not in window.export_button.toolTip()
        finally:
            window.close()
    result = plantz_post.post_export({}, "", KEY)
    assert not result.ok and result.message == plantz_post.NO_URL_MESSAGE


if __name__ == "__main__":
    test_target_defaults_and_env()
    test_payload_carries_an_offset_and_the_sheet_inputs()
    test_post_success_and_refusals()
    test_export_posts_without_files()
    test_export_control_follows_the_url()
    test_concentrate_block_reports_a_failure()
    print("all plantz_post tests passed")
