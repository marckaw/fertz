"""fertz.paths.data_dir(): resolution order and first-run seeding."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from fertz import paths

pytestmark = pytest.mark.fast


@pytest.fixture
def no_repo_data(monkeypatch):
    monkeypatch.setattr(paths, "_repo_data_dir", lambda: None)
    monkeypatch.delenv(paths.ENV_VAR, raising=False)


def test_explicit_beats_environment(monkeypatch, tmp_path):
    monkeypatch.setenv(paths.ENV_VAR, str(tmp_path / "env"))
    assert paths.data_dir(tmp_path / "flag") == tmp_path / "flag"


def test_environment_beats_repo_data(monkeypatch, tmp_path):
    monkeypatch.setenv(paths.ENV_VAR, str(tmp_path / "env"))
    monkeypatch.setattr(paths, "_repo_data_dir", lambda: tmp_path / "repo")
    assert paths.data_dir() == tmp_path / "env"


def test_repo_data_beats_user_folder(monkeypatch, tmp_path, no_repo_data):
    monkeypatch.setattr(paths, "_repo_data_dir", lambda: tmp_path / "repo")
    assert paths.data_dir() == tmp_path / "repo"


def test_user_folder_is_seeded_on_first_use(monkeypatch, tmp_path, no_repo_data):
    user = tmp_path / "user" / "fertz"
    monkeypatch.setattr(paths, "user_data_dir", lambda: user)
    assert paths.data_dir() == user
    assert (user / "defaults.json").is_file()
    assert (user / "products").is_dir()
    assert not (user / "annotations.json").exists()
    assert not (user / "batch_log.json").exists()
    assert not (user / "measurements").exists()


def test_seeded_folder_is_not_reseeded_or_overwritten(monkeypatch, tmp_path, no_repo_data):
    user = tmp_path / "fertz"
    monkeypatch.setattr(paths, "user_data_dir", lambda: user)
    paths.data_dir()
    edited = user / "defaults.json"
    edited.write_text(json.dumps({"edited": True}))
    (user / "scalars.json").unlink()
    assert paths.data_dir() == user
    assert json.loads(edited.read_text()) == {"edited": True}
    assert not (user / "scalars.json").exists()


def test_environment_folder_is_seeded_when_missing(monkeypatch, tmp_path):
    chosen = tmp_path / "new" / "grow2"
    monkeypatch.setenv(paths.ENV_VAR, str(chosen))
    assert paths.data_dir() == chosen
    assert (chosen / "defaults.json").is_file()


def test_environment_folder_is_seeded_when_empty(monkeypatch, tmp_path):
    monkeypatch.setenv(paths.ENV_VAR, str(tmp_path))
    assert paths.data_dir() == tmp_path
    assert (tmp_path / "products").is_dir()


def test_nonempty_folder_without_data_is_left_alone(monkeypatch, tmp_path):
    from fertz import store

    (tmp_path / "notes.txt").write_text("not fertz data")
    monkeypatch.setenv(paths.ENV_VAR, str(tmp_path))
    assert paths.data_dir() == tmp_path
    assert sorted(p.name for p in tmp_path.iterdir()) == ["notes.txt"]
    with pytest.raises(FileNotFoundError, match="no source-of-truth data"):
        store.load_spec()


def test_explicit_argument_is_never_seeded(tmp_path):
    """Library calls pass folders as given; only user settings are seeded."""
    assert paths.data_dir(tmp_path / "flag") == tmp_path / "flag"
    assert not (tmp_path / "flag").exists()


def test_prepare_seeds_a_cli_folder(tmp_path):
    assert paths.prepare(tmp_path / "cli") == tmp_path / "cli"
    assert (tmp_path / "cli" / "defaults.json").is_file()


def test_seed_never_overwrites_an_existing_file(tmp_path):
    (tmp_path / "defaults.json").write_text("{}")
    paths.seed(tmp_path)
    assert (tmp_path / "defaults.json").read_text() == "{}"
    assert (tmp_path / "scalars.json").is_file()


def test_a_seeded_folder_loads_a_saved_recipe(monkeypatch, tmp_path, no_repo_data):
    from fertz import Formulation
    from fertz.recipes import resolve_chain

    monkeypatch.setattr(paths, "user_data_dir", lambda: tmp_path / "fertz")
    formulation = Formulation.load(overrides=resolve_chain(paths.data_dir(), "LEAFY-100"))
    assert formulation.evaluate(formulation.initial_vector()).quality > 0


def test_missing_annotations_mean_none_yet(tmp_path):
    pytest.importorskip("PySide6", exc_type=ImportError)
    from fertz_gui import flags

    assert flags.load_annotations(tmp_path) == flags._empty()


def test_seed_matches_data_folder():
    """Private checkout only: refresh_seed.py and data/ don't ship."""
    root = Path(__file__).resolve().parent.parent
    if not (root / "refresh_seed.py").is_file():
        pytest.skip("not a private checkout")
    import importlib.util

    spec = importlib.util.spec_from_file_location("refresh_seed", root / "refresh_seed.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.differences() == []
