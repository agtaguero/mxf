"""Portable resource identities shared by the installer and benchmark workers."""

import gzip
import hashlib
import json
from pathlib import Path

from .paths import ROOT, project_file


class Missing(Exception):
    """A release input is missing under the selected network policy."""


BENCHMARKS = ("libero", "robocasa", "robotwin", "robodojo")


def read_lock(relative, root=ROOT):
    path = project_file(Path("locks") / relative, root)
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            return json.load(stream)
    return json.loads(path.read_bytes())


def digest(value):
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        ).encode()
    ).hexdigest()


def file_digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def verified(path, size, checksum):
    return (
        path.is_file() and path.stat().st_size == size and file_digest(path) == checksum
    )


def catalog(benchmark):
    return read_lock(f"{benchmark}/tasks.json")


def source_revision(name, source=None, *, root=ROOT):
    key = f"upstream/{name}"
    if source is not None and Path(source).resolve() != project_file(key, root).resolve():
        raise ValueError(f"Unexpected source for {name}")
    rows = read_lock("sources.json", root)
    entry = next(row for row in rows if row["destination"] == key)
    return entry["revision"]


def source_matches(directory, files, git_assets):
    """Check installed source hashes and the upstream Git blob IDs of binary assets."""
    for filename, checksum in files.items():
        path = directory / filename
        if not path.is_file() or file_digest(path) != checksum:
            return False
    for filename, object_id in git_assets.items():
        path = directory / filename
        if not path.is_file():
            return False
        sha = hashlib.sha1(f"blob {path.stat().st_size}\0".encode())
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(2**20), b""):
                sha.update(block)
        if sha.hexdigest() != object_id:
            return False
    return bool(files)


def weight_files(benchmark, root=ROOT, training_seed=None):
    files = read_lock(f"{benchmark}/weights.json", root)
    if training_seed is not None:
        checkpoint = read_lock(f"{benchmark}/policy.json", root)["checkpoints"][str(training_seed)]["path"]
        files = [item for item in files if item["path"].startswith(checkpoint + "/")]
    if not files:
        raise ValueError(f"No registered checkpoint files for {benchmark} (seed {training_seed})")
    return files


def verify_weights(benchmark, root=ROOT, training_seed=None):
    for item in weight_files(benchmark, root, training_seed):
        if not verified(project_file(item["path"], root), item["size"], item["sha256"]):
            raise ValueError(f"Missing or changed checkpoint file: {item['path']}")


def policy_paths(benchmark, binding):
    if binding != read_lock(f"{benchmark}/policy.json"):
        raise ValueError(f"Unregistered {benchmark} policy binding")
    verify_weights(benchmark)
    paths = {
        name: project_file(binding[name])
        for name in ("source", "checkpoint", "tokenizer")
    }
    paths["norm"] = project_file(binding["norm"], paths["checkpoint"])
    if (
        file_digest(paths["norm"]) != binding["norm_stats_sha256"]
        or file_digest(paths["tokenizer"]) != binding["tokenizer_sha256"]
    ):
        raise ValueError(
            "Normalization or tokenizer content differs from the policy release"
        )
    return paths
