"""Materialize the pinned releases into this checkout. Offline mode never contacts a registry."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import sys
import tarfile
import tempfile
from urllib.parse import quote
from urllib.request import Request, urlopen
import zipfile

from .paths import ROOT, project_file
from .resources import Missing, BENCHMARKS, file_digest, read_lock, verified


UV_WHEEL = (
    "https://files.pythonhosted.org/packages/0c/31/f774e18ea9282f63fb3a4f83db8b818b860fb10efda1d295e4547e993bf8/"
    "uv-0.12.13-py3-none-manylinux_2_17_x86_64.manylinux2014_x86_64.whl"
)
UV_SHA256 = "5312891392eb5b72eaca9b880e85fe3e706a2b11342e59f7a5cf0304d14d5cc5"


@contextmanager
def install_lock(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        yield


def fetch(url, destination, checksum, size, offline):
    if destination.is_file() and (size is None or destination.stat().st_size == size):
        if checksum is None or file_digest(destination) == checksum:
            return
    if offline:
        raise Missing(
            f"{destination.relative_to(ROOT)}  {size if size is not None else 'unknown'} bytes"
        )
    if not url.startswith("https://"):
        raise ValueError("Release downloads require HTTPS")
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + ".part")
    offset = partial.stat().st_size if partial.exists() else 0
    if size is not None and offset >= size:
        offset = 0
    headers = {"Range": f"bytes={offset}-"} if offset else {}
    with urlopen(Request(url, headers=headers), timeout=120) as response:
        append = bool(offset and response.status == 206)
        if append and not response.headers.get("Content-Range", "").startswith(
            f"bytes {offset}-"
        ):
            raise ValueError(f"Unexpected partial response for {destination.name}")
        with partial.open("ab" if append else "wb") as output:
            shutil.copyfileobj(response, output, length=2**20)
    if size is not None and partial.stat().st_size != size:
        raise ValueError(f"Incomplete download of {destination.name}")
    if checksum and file_digest(partial) != checksum:
        partial.unlink()
        raise ValueError(f"Checksum mismatch for {destination.name}")
    partial.replace(destination)


def unpack(archive, dest):
    """Only extract regular files and directories beneath the destination."""
    dest.mkdir(parents=True, exist_ok=True)
    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as z:
            for member in z.infolist():
                path = project_file(PurePosixPath(member.filename), dest)
                if member.is_dir():
                    continue
                path.parent.mkdir(parents=True, exist_ok=True)
                with z.open(member) as src, path.open("wb") as dst:
                    shutil.copyfileobj(src, dst, 2**20)
    else:
        with tarfile.open(archive) as tar:
            for member in tar:
                path = project_file(PurePosixPath(member.name), dest)
                if member.isdir():
                    continue
                if not member.isfile():
                    raise ValueError(f"Unexpected archive member: {member.name}")
                path.parent.mkdir(parents=True, exist_ok=True)
                with tar.extractfile(member) as src, path.open("wb") as dst:
                    shutil.copyfileobj(src, dst, 2**20)


def restore_archive(archive, folder, required, runtime):
    with tempfile.TemporaryDirectory(dir=runtime) as tmp:
        stage = Path(tmp)
        unpack(archive, stage)
        for dest, size, checksum in required:
            relative = dest.relative_to(folder)
            if not verified(stage / relative, size, checksum):
                raise ValueError(f"Archive {archive.name} differs at {relative}")
        for dest, _, _ in required:
            dest.parent.mkdir(parents=True, exist_ok=True)
            (stage / dest.relative_to(folder)).replace(dest)


class Installer:
    def __init__(self, root, offline):
        self.root, self.offline = root, offline
        self.runtime = root / ".runtime"
        self.downloads = self.runtime / "downloads"
        self.issues = []
        self.source_files = read_lock("source-files.json.gz", root)
        self.git_assets = read_lock("git-assets.json.gz", root)

    def source(self, spec):
        name = spec["destination"]
        folder = project_file(name, self.root)
        pinned = self.source_files[name]

        def matches(directory):
            for filename, checksum in pinned.items():
                file = directory / filename
                if not file.is_file() or file_digest(file) != checksum:
                    return False
            for filename, object_id in self.git_assets.get(name, {}).items():
                file = directory / filename
                if not file.is_file():
                    return False
                sha = hashlib.sha1(f"blob {file.stat().st_size}\0".encode())
                with file.open("rb") as stream:
                    for block in iter(lambda: stream.read(2**20), b""):
                        sha.update(block)
                if sha.hexdigest() != object_id:
                    return False
            return bool(pinned)

        if folder.is_dir() and matches(folder):
            return
        if folder.exists() and any(folder.iterdir()):
            raise Missing(f"{name} differs from source revision {spec['revision']}")
        if self.offline:
            raise Missing(f"{name} @ {spec['revision']}")
        folder.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
            repo = Path(tmp) / "repository"
            env = {**os.environ, "GIT_LFS_SKIP_SMUDGE": "1", "GIT_TERMINAL_PROMPT": "0"}
            subprocess.run(["git", "init", "-q", str(repo)], check=True)
            subprocess.run(
                [
                    "git",
                    "-C",
                    str(repo),
                    "fetch",
                    "--quiet",
                    "--depth=1",
                    spec["url"],
                    spec["revision"],
                ],
                env=env,
                check=True,
            )
            subprocess.run(
                ["git", "-C", str(repo), "checkout", "-q", "--detach", "FETCH_HEAD"],
                env=env,
                check=True,
            )
            if (
                subprocess.check_output(
                    ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
                ).strip()
                != spec["revision"]
            ):
                raise ValueError(f"Unexpected release for {name}")
            if not matches(repo):
                raise ValueError(f"Source digest mismatch: {name}")
            shutil.rmtree(repo / ".git")
            repo.replace(folder)

    def downloads_for(self, benchmark):
        rows = read_lock(f"{benchmark}/weights.json", self.root)
        if benchmark == "robodojo":
            rows += read_lock("robodojo/materials.json", self.root)
            release = read_lock("robodojo/asset-release.json", self.root)
            base = f"https://huggingface.co/datasets/{release['repository']}/resolve/{release['revision']}/Assets/"
            rows += [
                {
                    "path": "assets/robodojo/" + name,
                    "size": size,
                    "sha256": sha,
                    "url": base + quote(name),
                }
                for name, size, sha in read_lock("robodojo/assets.json.gz", self.root)
            ]

        def materialize(row):
            dest = project_file(row["path"], self.root)
            if not row.get("url"):
                if not verified(dest, row["size"], row["sha256"]):
                    return (row["path"], row["size"])
            else:
                try:
                    fetch(row["url"], dest, row["sha256"], row["size"], self.offline)
                except Missing:
                    return (row["path"], row["size"])
            return None

        with ThreadPoolExecutor(max_workers=3) as pool:
            missing = [result for result in pool.map(materialize, rows) if result]
        if missing:
            self.issues += [f"{name} ({size} bytes)" for name, size in missing]

    def link_assets(self):
        for name, relative in [
            ("robotwin", "assets"),
            ("robocasa", "robocasa/models/assets"),
            ("robodojo", "Assets"),
        ]:
            source = self.root / "upstream" / name
            if not source.is_dir():
                continue
            link, owned = source / relative, self.root / "assets" / name
            if link.is_symlink():
                if link.resolve() != owned.resolve():
                    raise ValueError(f"Unexpected external asset directory for {name}")
                continue
            if link.exists():
                owned.parent.mkdir(exist_ok=True)
                if owned.exists():
                    for item in link.rglob("*"):
                        if item.is_file():
                            dest = owned / item.relative_to(link)
                            if dest.is_file() and file_digest(dest) != file_digest(
                                item
                            ):
                                raise ValueError(
                                    f"Conflicting asset in {name}: {item.relative_to(link)}"
                                )
                            dest.parent.mkdir(exist_ok=True, parents=True)
                            if not dest.exists():
                                shutil.copy2(item, dest)
                    shutil.rmtree(link)
                else:
                    link.rename(owned)
            owned.mkdir(parents=True, exist_ok=True)
            link.symlink_to(
                os.path.relpath(owned, link.parent), target_is_directory=True
            )

    def archive(self, row, casa_files):
        name = row["name"]
        folder = project_file(row["destination"], self.root)
        stamp = self.runtime / "receipts" / (name + ".json")
        if row["benchmark"] == "robocasa":
            paths = read_lock("robocasa/archive-groups.json", self.root)
            prefix = paths[row["group"]] + "/"
            files = [
                (self.root / "assets/robocasa" / f, size, h)
                for f, size, h in casa_files
                if f.startswith(prefix)
            ]
        elif name == "robotwin-checkpoint.tar.gz":
            files = [
                (project_file(f["path"], self.root), f["size"], f["sha256"])
                for f in read_lock("robotwin/weights.json", self.root)
            ]
        else:
            files = [
                (folder / f, s, h)
                for f, s, h in read_lock("robotwin/assets.json.gz", self.root)
                if f.startswith(name[:-4] + "/")
            ]
        if not files:
            raise ValueError(f"Empty installed-file inventory for {name}")
        required = [(path, size, h) for path, size, h in files if not verified(path, size, h)]
        if not required:
            return
        path = self.downloads / name
        # RoboCasa publishes hashes for the extracted files, so a cached ZIP
        # must be opened before we can tell whether it needs to be fetched again.
        cached = path.is_file()
        while True:
            fetch(row["url"], path, row.get("sha256"), row.get("size"), self.offline)
            try:
                restore_archive(path, folder, required, self.runtime)
                break
            except (zipfile.BadZipFile, tarfile.ReadError, EOFError, ValueError) as err:
                if row.get("sha256"):
                    raise
                if self.offline:
                    raise Missing(f"{path.relative_to(self.root)} (invalid cached archive)") from err
                path.unlink()
                if not cached:
                    raise
                cached = False
        stamp.parent.mkdir(parents=True, exist_ok=True)
        stamp.write_text(json.dumps({"sha256": file_digest(path)}))

    def robotwin_receipt(self):
        archives = [
            row
            for row in read_lock("archives.json", self.root)
            if row["benchmark"] == "robotwin" and row["name"].endswith(".zip")
        ]
        base = self.root / "assets/robotwin"
        if not base.is_dir():
            return
        revision = archives[0]["url"].split("/resolve/")[1].split("/")[0]
        receipt = {
            "repository": "TianxingChen/RoboTwin2.0",
            "revision": revision,
            "archives": {r["name"]: [r["size"], r["sha256"]] for r in archives},
            "completed": {r["name"]: True for r in archives},
        }
        contents = {r["name"] + ".revision": revision + "\n" for r in archives}
        contents["runtime-assets.json"] = json.dumps(receipt, indent=2) + "\n"
        for name, payload in contents.items():
            target = base / name
            if not target.is_file() or target.read_text() != payload:
                target.write_text(payload)

    def run(self):
        for source in sorted(
            read_lock("sources.json", self.root),
            key=lambda r: len(Path(r["destination"]).parts),
        ):
            self.attempt(self.source, source)
        self.link_assets()
        casa_files = read_lock("robocasa/assets.json.gz", self.root)
        twin_ready = True
        for row in read_lock("archives.json", self.root):
            available = self.attempt(self.archive, row, casa_files)
            if row["benchmark"] == "robotwin" and row["name"].endswith(".zip"):
                twin_ready &= available
        if twin_ready:
            self.robotwin_receipt()
        prefixes = tuple(
            prefix + "/"
            for prefix in read_lock("robocasa/archive-groups.json", self.root).values()
        )
        for path, size, checksum in casa_files:
            if path.startswith(prefixes):
                continue
            target = project_file(Path("assets/robocasa") / path, self.root)
            if verified(target, size, checksum):
                continue
            bundled = project_file(Path("resources/robocasa") / path, self.root)
            if verified(bundled, size, checksum):
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(bundled, target)
            else:
                self.issues.append(f"assets/robocasa/{path} ({size} bytes)")
        for benchmark in BENCHMARKS:
            print(f"Verifying {benchmark} resources", flush=True)
            self.downloads_for(benchmark)
        from .runtime.install import environments, prepare_assets

        self.attempt(prepare_assets, self.root, self.offline)
        environments(self)
        if self.issues:
            listing = self.runtime / "missing.txt"
            listing.write_text("\n".join(self.issues) + "\n")
            print(
                f"Missing inputs ({len(self.issues)}). Full list: .runtime/missing.txt",
                file=sys.stderr,
            )
            for issue in self.issues[:12]:
                print(issue, file=sys.stderr)
            return 1
        (self.runtime / "missing.txt").unlink(missing_ok=True)
        print("Ready: libero, robocasa, robotwin, robodojo")
        return 0

    def attempt(self, operation, *args):
        try:
            operation(*args)
        except Missing as err:
            self.issues.append(str(err))
            return False
        return True


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--offline", action="store_true", help="Use only files in this project"
    )
    args = parser.parse_args(argv)
    with install_lock(ROOT / ".runtime/bootstrap.lock"):
        return Installer(ROOT, args.offline).run()


if __name__ == "__main__":
    raise SystemExit(main())
