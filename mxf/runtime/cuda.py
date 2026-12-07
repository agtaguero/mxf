"""Prepare the pinned nvcc, runtime headers and C++ headers for local cuRobo builds."""

import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile

from mxf.resources import read_lock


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
