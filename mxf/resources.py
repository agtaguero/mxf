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


def source_revision(name, source=None):
    rows = read_lock("sources.json")
    key = f"upstream/{name}"
    entry = next(row for row in rows if row["destination"] == key)
    if source is not None and Path(source).resolve() != project_file(key).resolve():
        raise ValueError(f"Unexpected source for {name}")
    return entry["revision"]


def verify_weights(benchmark, root=ROOT, training_seed=None):
    for item in read_lock(f"{benchmark}/weights.json", root):
        if training_seed is not None and not item["path"].startswith(
            f"weights/robodojo-seed{training_seed}/"
        ):
            continue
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
