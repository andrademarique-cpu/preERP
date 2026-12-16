"""Locating the repo and the files inside it.

The root is the nearest ancestor holding ``pyproject.toml``. The search starts
from this module rather than from ``Path.cwd()``, so the answer does not depend
on where a notebook or script was started.

**Limitation:** this needs an editable install (``pip install -e .``) or a
checkout. Installed non-editably there is no ``pyproject.toml`` above the
package and :func:`repo_root` raises, rather than silently returning a wrong
root that would send every asset lookup somewhere plausible and empty.
"""

from pathlib import Path

__all__ = ["repo_root", "resolve_repo_path"]

# Default starting point for the upward search, resolved once at import.
_THIS_FILE = Path(__file__).resolve()


def repo_root(starting_path: Path | str | None = None) -> Path:
    """Nearest ancestor directory containing ``pyproject.toml``.

    ``starting_path`` defaults to this module's own location, so the answer
    does not depend on the caller's working directory. Pass ``Path.cwd()``
    only when you specifically mean "the repo the user is standing in".
    """
    start = _THIS_FILE if starting_path is None else Path(starting_path).resolve()
    for parent in [start, *start.parents]:
        if (parent / "pyproject.toml").is_file():
            return parent
    raise RuntimeError(
        f"Could not find the project root: no pyproject.toml at or above {start}. "
        "Install the package editably (pip install -e .) or run from a checkout."
    )


def resolve_repo_path(*parts: str | Path, must_exist: bool = True) -> Path:
    """Absolute path to something under the repo root, e.g. the arm XML.

    This is the general form and the one new code should use::

        resolve_repo_path("mechanical", "mujoco_assets",
                          "MyPalletizer260", "MyPalletizer260.xml")

    ``must_exist=False`` is for outputs that are about to be written.

    Raises
    ------
    FileNotFoundError
        When ``must_exist`` and nothing is there. The message carries the full
        path, because "file not found" against a path assembled from five
        fragments is otherwise unactionable.
    """
    path = repo_root().joinpath(*(Path(p) for p in parts))
    if must_exist and not path.exists():
        raise FileNotFoundError(f"Not found in the repo: {path}")
    return path

