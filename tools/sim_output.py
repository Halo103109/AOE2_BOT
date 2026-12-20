"""Publish a completed simulation artifact once without clobbering other results."""
import os
from pathlib import Path
from tempfile import NamedTemporaryFile


def write_new_file(path: Path, text: str) -> None:
    """Create ``path`` exclusively; an existing file, directory or symlink (even dangling) is left as is."""
    if os.path.lexists(path):
        raise FileExistsError(path)
    # Windows O_EXCL can follow a dangling symlink. Publish a complete sibling
    # without ever opening the requested name for writing, even after a long run.
    tmp = NamedTemporaryFile(mode="w", dir=path.parent, encoding="utf8", newline="\n", delete=False)
    staged = Path(tmp.name)
    try:
        with tmp as fh:
            fh.write(text)
        if os.name == "nt":
            staged.rename(path)  # Windows rename refuses an existing destination.
            staged = None
        else:
            os.link(staged, path)
    finally:
        if staged is not None:
            staged.unlink(missing_ok=True)
