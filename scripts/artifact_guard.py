"""Small safety helpers for reproducible output generation."""
from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path


def refuse_existing_outputs(
    paths: Iterable[str | Path],
    *,
    overwrite: bool = False,
    immutable_paths: Iterable[str | Path] = (),
    protected_paths: Iterable[str | Path] = (),
) -> None:
    """Refuse existing outputs unless opted in; protected outputs can never be replaced."""
    output_paths = [Path(path) for path in paths]
    protected_set = {
        Path(path).resolve(strict=False)
        for path in [*immutable_paths, *protected_paths]
    }
    protected_existing = [
        path for path in output_paths
        if path.resolve(strict=False) in protected_set and (path.exists() or path.is_symlink())
    ]
    if protected_existing:
        joined = "\n".join(f"  - {path}" for path in protected_existing)
        raise PermissionError(
            "Refusing to replace protected project artifacts:\n"
            f"{joined}\nThese files are frozen or explicitly protected and cannot be overridden."
        )

    existing = [path for path in output_paths if path.exists() or path.is_symlink()]
    if existing and not overwrite:
        joined = "\n".join(f"  - {path}" for path in existing)
        raise FileExistsError(
            "Refusing to overwrite existing output artifacts:\n"
            f"{joined}\nPass --overwrite only when intentionally regenerating these outputs."
        )