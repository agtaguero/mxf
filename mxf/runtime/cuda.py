"""Install the pinned Motrix CUDA runtime and the toolchain for cuRobo builds."""

import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile

from mxf.resources import Missing, read_lock, verified


def install_render_runtime(installer, site):
    """The Linux Motrix wheels dlopen libcudart using their own ELF search directory."""
    from mxf.bootstrap import fetch

    release = next(
        item for item in read_lock("cuda.json", installer.root) if "runtime_library" in item
    )
    library = release["runtime_library"]
    directory = site / "motrixsim_core.libs"
    if not directory.is_dir():
        raise Missing(f"{site.relative_to(installer.root)}/motrixsim_core.libs")
    target = directory / library["soname"]
    if verified(target, library["size"], library["sha256"]):
        return
    archive = installer.downloads / release["name"]
    fetch(release["url"], archive, release["sha256"], release["size"], installer.offline)
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        staged = Path(tmp) / target.name
        with (
            tarfile.open(archive) as packed,
            packed.extractfile(library["member"]) as src,
            staged.open("wb") as dst,
        ):
            shutil.copyfileobj(src, dst)
        if not verified(staged, library["size"], library["sha256"]):
            raise ValueError(f"Unexpected {target.name} in {release['name']}")
        staged.replace(target)


def build_environment(installer, python, env):
    from mxf.bootstrap import fetch

    target = installer.runtime / "cuda"
    if not (target / "bin/nvcc").is_file():
        with tempfile.TemporaryDirectory(dir=installer.runtime) as tmp:
            stage = Path(tmp) / "cuda"
            stage.mkdir()
            for item in read_lock("cuda.json", installer.root):
                archive = installer.downloads / item["name"]
                fetch(
                    item["url"],
                    archive,
                    item["sha256"],
                    item["size"],
                    installer.offline,
                )
                with tarfile.open(archive) as packed:
                    packed.extractall(tmp, filter="data")
                content = Path(tmp) / item["name"].removesuffix(".tar.xz")
                shutil.copytree(content, stage, symlinks=True, dirs_exist_ok=True)
            (stage / "lib64").symlink_to("lib", target_is_directory=True)
            subprocess.run([stage / "bin/nvcc", "--version"], check=True)
            stage.rename(target)
    purelib = subprocess.check_output(
        [python, "-c", "import sysconfig; print(sysconfig.get_path('purelib'))"],
        text=True,
    ).strip()
    headers = sorted((Path(purelib) / "nvidia").glob("*/include"))
    return {
        **env,
        "CUDA_HOME": str(target),
        "MAX_JOBS": env.get("MAX_JOBS", "2"),
        "PATH": os.pathsep.join([str(target / "bin"), str(python.parent), env["PATH"]]),
        "CPATH": os.pathsep.join(
            [*map(str, headers), *filter(None, [env.get("CPATH")])]
        ),
    }
