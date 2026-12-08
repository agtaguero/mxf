"""Install the two Kit registry extensions required by the pinned IsaacLab experience."""

import os
from pathlib import Path
import shutil
import stat
import tempfile
import zipfile

from mxf.paths import project_file
from mxf.resources import digest, file_digest, read_lock


EXTENSIONS = Path(".runtime/isaac-extensions")


def verify_launcher(source):
    from importlib.util import find_spec

    # Finding the subpackage imports isaaclab and reads its extension.toml.
    app = find_spec("isaaclab.app")
    expected = Path(source).resolve() / "isaaclab/app"
    if (app is None or not app.origin or Path(app.origin).resolve().parent != expected
            or not (expected / "app_launcher.py").is_file()):
        raise ImportError(f"IsaacLab launcher missing from {expected}")

    # Importing AppLauncher also imports Kit. Preserve its first-launch
    # license prompt for users who have not yet accepted the agreement.
    isaacsim = find_spec("isaacsim")
    if isaacsim is None or not isaacsim.origin:
        raise ImportError("Isaac Sim is missing from the RoboDojo environment")
    agreement = Path(isaacsim.origin).parent / "kit/EULA_ACCEPTED"
    accepted = {"1", "y", "yes"}
    if (os.environ.get("OMNI_KIT_ACCEPT_EULA", "").lower() in accepted
            or agreement.is_file() and agreement.read_text().strip().lower() in accepted):
        from isaaclab.app import AppLauncher  # noqa: F401


def tree_digest(directory):
    if not directory.is_dir():
        return None
    rows = []
    for path in sorted(directory.rglob("*")):
        relative = path.relative_to(directory)
        if "__pycache__" in relative.parts or path.suffix == ".pyc":
            continue
        if path.is_symlink():
            rows.append([relative.as_posix(), "link", os.readlink(path)])
        elif path.is_file():
            rows.append([relative.as_posix(), path.stat().st_mode & 0o111, file_digest(path)])
    return digest(rows)


def install_extensions(installer):
    from mxf.bootstrap import fetch, unpack

    base = installer.root / EXTENSIONS
    base.mkdir(parents=True, exist_ok=True)
    for spec in read_lock("robodojo/kit-extensions.json", installer.root):
        target = project_file(spec["id"], base)
        if tree_digest(target) == spec["tree_sha256"]:
            continue
        archive = installer.downloads / spec["archive"]
        fetch(spec["url"], archive, spec["sha256"], spec["size"], installer.offline)
        with tempfile.TemporaryDirectory(dir=base) as tmp:
            staged = Path(tmp) / "extension"
            unpack(archive, staged)
            # Kit ZIPs preserve executable plugins and relative shared-library links.
            with zipfile.ZipFile(archive) as bundle:
                for entry in bundle.infolist():
                    if entry.is_dir():
                        continue
                    mode = entry.external_attr >> 16
                    path = project_file(entry.filename, staged)
                    if stat.S_ISLNK(mode):
                        link = path.read_text()
                        project_file(link, path.parent)
                        path.unlink()
                        path.symlink_to(link)
                    elif mode & 0o111:
                        path.chmod(0o755)
            metadata = project_file(spec["registry_metadata"], installer.root)
            shutil.copyfile(metadata, staged / "config/extension.gen.toml")
            if tree_digest(staged) != spec["tree_sha256"]:
                raise ValueError(f"Unexpected installed contents of {archive.name}")
            previous = Path(tmp) / "previous"
            if target.exists():
                target.rename(previous)
            try:
                staged.rename(target)
            except OSError:
                if previous.exists():
                    previous.rename(target)
                raise
