"""Locations in an MXF checkout. Serialized paths are relative to their owning bundle."""

from pathlib import Path


def checkout_root():
    package_root = Path(__file__).resolve().parent.parent
    cwd = Path.cwd()
    for path in (package_root, cwd, *cwd.parents):
        if (path / "bootstrap.sh").is_file() and (path / "locks/sources.json").is_file():
            return path
    return package_root


ROOT = checkout_root()


def project_file(relative, root=ROOT):
    relative = Path(relative)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"Expected a project-relative file: {relative}")
    path = root / relative
    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError(f"Resource escapes this checkout: {relative}")
    return path


def runtime_python(root, name):
    return project_file(Path(".runtime/envs") / name / "bin/python", root)


def relative_metadata(value, root=ROOT):
    """Serialize nested benchmark metadata with relocatable resource paths."""
    if isinstance(value, dict):
        return {key: relative_metadata(item, root) for key, item in value.items()}
    if isinstance(value, list):
        return [relative_metadata(item, root) for item in value]
    if isinstance(value, str) and value.startswith(root.as_posix() + "/"):
        return Path(value).resolve().relative_to(root).as_posix()
    return value
