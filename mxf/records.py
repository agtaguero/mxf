"""Write small simulation evidence records with finite, portable numeric values."""

from contextlib import contextmanager
import hashlib
import json
import os
import tempfile


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def convert(item):
    import numpy as np
    if isinstance(item, (np.ndarray, np.generic)):
        return item.tolist()
    raise TypeError(type(item).__name__)


@contextmanager
def atomic_text(path):
    temp = tempfile.NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False)
    try:
        with temp:
            yield temp
        os.replace(temp.name, path)
    finally:
        if os.path.exists(temp.name):
            os.unlink(temp.name)


def write_json(path, value):
    with atomic_text(path) as stream:
        json.dump(value, stream, default=convert, allow_nan=False, indent=2)
        stream.write("\n")


@contextmanager
def write_array(path):
    """Publish a complete JSON array without retaining preceding physics ticks."""
    with atomic_text(path) as stream:
        stream.write("[")
        first = True

        def append(record):
            nonlocal first
            stream.write("\n" if first else ",\n")
            first = False
            stream.write(json.dumps(record, default=convert, allow_nan=False, separators=(",", ":")))

        yield append
        stream.write("\n]\n")


def read_array(path):
    """Iterate physics records from both compact and historical indented JSON arrays."""
    decoder = json.JSONDecoder()
    with path.open(encoding="utf-8") as stream:
        tail = ""

        def next_token():
            nonlocal tail
            tail = tail.lstrip()
            while not tail:
                chunk = stream.read(65536)
                if not chunk:
                    return ""
                tail = chunk.lstrip()
            return tail[0]

        if next_token() != "[":
            raise ValueError(f"Expected an array in {path}")
        tail = tail[1:]
        if next_token() != "]":
            while True:
                if next_token() != "{":
                    raise ValueError(f"Expected a physics record in {path}")
                while True:
                    try:
                        row, end = decoder.raw_decode(tail)
                        break
                    except json.JSONDecodeError:
                        chunk = stream.read(65536)
                        if not chunk:
                            raise
                        tail += chunk
                tail = tail[end:]
                yield row
                token = next_token()
                if token == "]":
                    break
                if token != ",":
                    raise ValueError(f"Missing record separator in {path}")
                tail = tail[1:]
        tail = tail[1:]
        if next_token():
            raise ValueError(f"Trailing data after physics records in {path}")
