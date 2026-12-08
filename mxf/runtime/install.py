"""Build the isolated Linux runtimes and derive benchmark configuration from verified inputs."""

import importlib.metadata
import os
import re
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile
import zipfile

from mxf.paths import project_file
from mxf.resources import file_digest, read_lock


def planner_files(source, templates, *, initialize):
    result = {}
    for template in templates:
        path = source / template
        payload = (
            path.read_text().replace("${ASSETS_PATH}", ".").replace("$ASSETS_PATH", ".")
        )
        if source.name == "robotwin" and "  kinematics:" in payload:
            # cuRobo otherwise interprets relative URDFs and sphere files beneath its own distribution.
            for key in ("external_asset_path", "external_robot_configs_path"):
                line = f"    {key}: ."
                if re.search(rf"^    {key}:", payload, re.M):
                    payload = re.sub(rf"^    {key}:.*$", line, payload, flags=re.M)
                else:
                    payload = payload.replace(
                        "  kinematics:\n", "  kinematics:\n" + line + "\n", 1
                    )
        name = str(template).removesuffix("_tmp.yml") + ".yml"
        target = source / name
        current = target.read_text() if target.is_file() else None
        if current != payload and initialize:
            target.write_text(payload)
        elif current != payload:
            raise ValueError(
                f"Planner configuration differs from its pinned template: {name}"
            )
        result[name] = file_digest(target)
    return result


def prepare_assets(root, offline):
    from mxf.resources import Missing

    for benchmark, relative in (
        ("robotwin", "assets/embodiments"),
        ("robodojo", "Assets/Robots"),
    ):
        source = root / "upstream" / benchmark
        templates = sorted(
            p.relative_to(source) for p in (source / relative).rglob("*_tmp.yml")
        )
        if not templates:
            raise Missing(f"upstream/{benchmark}/{relative} planner templates")
        planner_files(source, templates, initialize=True)


def uv(installer):
    from mxf.bootstrap import UV_SHA256, UV_WHEEL, fetch

    binary = installer.runtime / "bin/uv"
    wheel = installer.downloads / UV_WHEEL.rsplit("/", 1)[-1]
    fetch(UV_WHEEL, wheel, UV_SHA256, None, installer.offline)
    with zipfile.ZipFile(wheel) as archive:
        member = next(
            name for name in archive.namelist() if name.endswith("/scripts/uv")
        )
        if not binary.is_file():
            binary.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(member) as src, binary.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            binary.chmod(0o755)
    return binary


def source_paths(root, spec):
    paths = []
    for relative in spec["local"].values():
        folder = project_file(relative, root)
        paths.append(folder / "src" if (folder / "src").is_dir() else folder)
    return paths


def pin_source_paths(root, site, spec):
    lines = []
    for package, path in zip(spec["local"], source_paths(root, spec), strict=True):
        relative = os.path.relpath(path, site)
        if canonical(package).startswith("isaaclab"):
            # IsaacLab reads extension metadata and Kit apps from its source tree.
            # CPython supplies sitedir when processing this .pth, including after a move.
            lines.append(
                "import os, sys; sys.path.insert(sys.path.index(sitedir), "
                f"os.path.normpath(os.path.join(sitedir, {relative!r})))"
            )
        else:
            lines.append(relative)
    payload = "".join(line + "\n" for line in lines)
    target = site / "mxf_sources.pth"
    if not target.exists() or target.read_text() != payload:
        target.write_text(payload)


def relocate_launchers(directory, python):
    """Make Python entry points installed by uv executable after moving the checkout."""
    if not directory.is_dir():
        return
    bins = os.fsencode(python.parent) + b"/python"
    for script in directory.iterdir():
        if script.is_symlink() or not script.is_file():
            continue
        with script.open("rb") as stream:
            prefix = stream.read(2048)
        lines = prefix.splitlines(keepends=True)
        if not lines or not lines[0].startswith(b"#!"):
            continue
        if lines[0].rstrip().startswith(b"#!" + bins):
            version, _, flags = (
                lines[0][len(b"#!") + len(bins) :].rstrip(b"\r\n").partition(b" ")
            )
            if not re.fullmatch(rb"[0-9.]*", version):
                continue
            skip = len(lines[0])
        elif (
            len(lines) >= 3
            and lines[1].startswith(b"'''exec' ")
            and bins in lines[1]
            and lines[2].strip() == b"' '''"
        ):
            flags = b""
            skip = sum(map(len, lines[:3]))
        else:
            continue
        interpreter = os.fsencode(os.path.relpath(python, directory))
        launcher = (
            b'#!/bin/sh\n\'\'\'exec\' "$(dirname -- "$(realpath -- "$0")")/'
            + interpreter
            + b'" '
            + (flags + b" " if flags else b"")
            + b'"$0" "$@"\n'
            + b"' '''\n"
        )
        with tempfile.NamedTemporaryFile(dir=directory, delete=False) as output:
            target = Path(output.name)
            output.write(launcher)
            with script.open("rb") as src:
                src.seek(skip)
                shutil.copyfileobj(src, output)
        target.chmod(script.stat().st_mode)
        target.replace(script)


def versions(site):
    return {
        canonical(dist.metadata["Name"]): dist.version
        for dist in importlib.metadata.distributions(path=[str(site)])
        if dist.metadata["Name"]
    }


def canonical(name):
    import re

    return re.sub(r"[-_.]+", "-", name).lower()


def requirements(root, spec):
    expected = {}
    for line in project_file(spec["requirements"], root).read_text().splitlines():
        if "==" in line:
            name, version = line.split("==")
        else:
            name = line.split(" @ ")[0]
            version = spec["vcs_versions"][name]
        expected[canonical(name)] = version
    return expected


def tool_environment(installer):
    env = dict(os.environ)
    for key in (
        "VIRTUAL_ENV",
        "CONDA_PREFIX",
        "PYTHONPATH",
        "UV_INDEX_URL",
        "PIP_INDEX_URL",
        "UV_EXTRA_INDEX_URL",
    ):
        env.pop(key, None)
    env.update(
        UV_CACHE_DIR=str(installer.runtime / "cache/uv"),
        UV_NO_CONFIG="1",
        UV_PYTHON_INSTALL_DIR=str(installer.runtime / "python"),
        PYTHONNOUSERSITE="1",
        UV_OFFLINE=str(installer.offline).lower(),
    )
    return env


def interpreter(installer, folder, version):
    from mxf.resources import Missing

    python = folder / "bin/python"
    local = folder / "bin" / ("python" + version.rsplit(".", 1)[0])
    if not python.exists() and local.is_file():
        python.symlink_to(local.name)
    if python.is_file():
        actual = subprocess.check_output(
            [
                python,
                "-I",
                "-S",
                "-c",
                "import platform;print(platform.python_version())",
            ],
            text=True,
        ).strip()
        if actual != version:
            raise ValueError(f"{folder.name} needs Python {version}, found {actual}")
        return python
    if version == "3.10.12":
        from mxf.bootstrap import fetch

        release = read_lock("python-3.10.json", installer.root)
        archive = installer.downloads / release["name"]
        fetch(
            release["url"],
            archive,
            release["sha256"],
            release["size"],
            installer.offline,
        )
        with tempfile.TemporaryDirectory(dir=installer.runtime) as scratch:
            with tarfile.open(archive) as packed:
                packed.extractall(scratch, filter="data")
            shutil.copytree(
                Path(scratch) / "python", folder, symlinks=True, dirs_exist_ok=True
            )
    else:
        env = tool_environment(installer)
        prefix = (
            Path(env["UV_PYTHON_INSTALL_DIR"]) / f"cpython-{version}-linux-x86_64-gnu"
        )
        if not prefix.is_dir():
            if installer.offline:
                raise Missing(f"Python {version} for environment {folder.name}")
            subprocess.run(
                [uv(installer), "python", "install", "--no-bin", version], env=env, check=True
            )
        shutil.copytree(prefix, folder, symlinks=True, dirs_exist_ok=True)
    if not python.exists():
        python.symlink_to(local.name)
    return python


def pip(installer, python, arguments, spec, *, cuda=False):
    cmd = [
        uv(installer),
        "pip",
        "install",
        "--python",
        python,
        "--break-system-packages",
        "--no-deps",
        "--index-strategy",
        "unsafe-best-match",
        "--default-index",
        "https://pypi.org/simple",
    ]
    for index in spec.get("indexes", []):
        cmd.extend(("--index", index))
    env = tool_environment(installer)
    if cuda:
        from .cuda import build_environment

        env = build_environment(installer, python, env)
        env["SETUPTOOLS_SCM_PRETEND_VERSION_FOR_NVIDIA_CUROBO"] = next(
            version
            for name, version in spec["local_versions"].items()
            if canonical(name) == "nvidia-curobo"
        )
    subprocess.run([*cmd, *arguments], cwd=installer.root, env=env, check=True)


def install_env(installer, name, spec):
    from mxf.resources import Missing

    folder = installer.runtime / "envs" / name
    python = interpreter(installer, folder, spec["python"])
    site = (
        folder / "lib" / ("python" + spec["python"].rsplit(".", 1)[0]) / "site-packages"
    )
    expected = requirements(installer.root, spec)

    def missing():
        actual = versions(site)
        return [
            name
            for name, ver in expected.items()
            if name not in actual or ver and actual[name] != ver
        ]

    gaps = missing()
    if gaps:
        if installer.offline:
            raise Missing(f"{name} packages: {', '.join(gaps)}")
        pip(
            installer,
            python,
            ["-r", project_file(spec["requirements"], installer.root)],
            spec,
        )
    local = versions(site)
    for package, rel in spec["local"].items():
        if local.get(canonical(package)) == spec["local_versions"][package]:
            continue
        if installer.offline:
            raise Missing(f"{name}: {package} from {rel}")
        native_build = canonical(package) == "nvidia-curobo"
        options = ["--no-build-isolation"] if native_build else []
        pip(
            installer,
            python,
            [*options, project_file(rel, installer.root)],
            spec,
            cuda=native_build,
        )
    local = versions(site)
    missing_local = [
        package
        for package, v in spec["local_versions"].items()
        if local.get(canonical(package)) != v
    ]
    if missing() or missing_local:
        raise ValueError(
            f"Installed distribution versions differ for {name}: {missing() + missing_local}"
        )
    if any(not path.is_dir() for path in source_paths(installer.root, spec)):
        raise Missing(f"{name}: one or more pinned Python sources missing")
    pin_source_paths(installer.root, site, spec)
    relocate_launchers(folder / "bin", python)
    if "motrixsim-core" in expected:
        from .cuda import install_render_runtime

        install_render_runtime(installer, site)
    if name == "robodojo":
        from mxf.benchmarks.robodojo.kit import install_extensions

        subprocess.run(
            [python, "-E", "-s", "-B", "-c",
             "import sys; from mxf.benchmarks.robodojo.kit import verify_launcher; verify_launcher(sys.argv[1])",
             project_file(spec["local"]["isaaclab"], installer.root)],
            cwd=installer.root, check=True,
        )
        install_extensions(installer)
    print(f"Verified environment {name} (Python {spec['python']})", flush=True)


def overlay(installer, name, spec):
    from mxf.resources import Missing

    folder = installer.runtime / "overlays" / name
    python = installer.runtime / "envs" / spec["env"] / "bin/python"
    actual = versions(folder)
    if any(actual.get(canonical(k)) != v for k, v in spec["packages"].items()):
        if installer.offline:
            raise Missing(f".runtime/overlays/{name}")
        pip(
            installer,
            python,
            ["--target", folder, *(k + "==" + v for k, v in spec["packages"].items())],
            spec,
        )
    relocate_launchers(folder / "bin", python)
    if "motrixsim-core" in spec["packages"]:
        from .cuda import install_render_runtime

        install_render_runtime(installer, folder)


def environments(installer):
    for name, spec in read_lock("environments.json", installer.root).items():
        installer.attempt(install_env, installer, name, spec)
    for name, spec in read_lock("overlays.json", installer.root).items():
        installer.attempt(overlay, installer, name, spec)
