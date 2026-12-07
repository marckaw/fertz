# PyInstaller spec for the fertz desktop GUI.
#
# Build on Windows Python for the Windows folder (PyInstaller builds for the
# system it runs on; the release workflow does this on a Windows runner):
#
#     uv sync --locked --all-extras --group build
#     uv run pyinstaller fertz.spec --noconfirm
#
# Produces dist/fertz/ (onedir, not onefile). No data/ folder is bundled: a
# new install seeds its per-user data folder from `fertz/seed` on first run
# (fertz/paths.py), and a data/ folder placed beside the exe still wins.
#
# `datas` bundles the window icon (app.py loads it from fertz_gui/assets/) and
# `fertz/seed`.

# -*- mode: python ; coding: utf-8 -*-

from PyInstaller.utils.hooks import collect_data_files, collect_submodules, copy_metadata

block_cipher = None

a = Analysis(
    ["gui.py"],
    pathex=[],
    binaries=[],
    datas=[
        ("fertz_gui/assets/icon.png", "fertz_gui/assets"),
        ("fertz/seed", "fertz/seed"),
        # numpy/scipy ship non-.py data (e.g. scipy's .pyi stubs, numpy's
        # distutils data) that collect_submodules() alone won't pick up.
        *collect_data_files("scipy"),
        *collect_data_files("numpy"),
        # pymoo imports moocore, which reads its own package metadata and
        # dataset files at import time.
        *copy_metadata("moocore"),
        *collect_data_files("moocore"),
    ],
    hiddenimports=[
        # pymoo picks algorithms/operators/terminations by string lookup
        # (get_algorithm(), get_termination(), ...), which PyInstaller's
        # static import scan can't see -- collect the whole package rather
        # than chase individual missing submodules.
        *collect_submodules("pymoo"),
    ],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="fertz",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,  # GUI app -- no console window
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="fertz",
)
