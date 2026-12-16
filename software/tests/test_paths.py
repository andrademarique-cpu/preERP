"""Repo-root resolution: one root-finder, and it does not depend on the cwd.

Needs neither mujoco nor the LFS assets, so it stays in the fast suite.
The answer comes from ``pyproject.toml``, wherever the caller is standing.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from erp.io.paths import repo_root, resolve_repo_path

PALLETIZER_XML = ("mechanical", "mujoco_assets", "MyPalletizer260", "MyPalletizer260.xml")


def test_repo_root_is_the_directory_holding_pyproject() -> None:
    root = repo_root()
    assert (root / "pyproject.toml").is_file()
    assert (root / "software" / "src" / "erp").is_dir()


def test_repo_root_does_not_depend_on_the_working_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The search starts at the module, not at ``Path.cwd()``."""
    before = repo_root()
    monkeypatch.chdir(tmp_path)
    assert repo_root() == before


def test_resolve_repo_path_reaches_outside_notebooks() -> None:
    """The palletizer XML lives under ``mechanical/``, not ``notebooks/``."""
    assert resolve_repo_path(*PALLETIZER_XML).is_file()


def test_resolve_repo_path_reports_the_full_path_when_missing() -> None:
    with pytest.raises(FileNotFoundError, match=r"nope\.xml"):
        resolve_repo_path("mechanical", "nope.xml")


def test_resolve_repo_path_allows_paths_that_do_not_exist_yet() -> None:
    """Outputs are resolved before they are written."""
    out = resolve_repo_path("data", "processed", "not-written-yet.npz", must_exist=False)
    assert out.parent.is_dir() and not out.exists()

