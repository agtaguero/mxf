"""Validate the released policy RNG progression across episode boundaries."""
import json
from mxf.runtime.policy_protocol import is_sha256


def read_keys(path, seed):
    if not path.is_file():
        return []
    with path.open() as stream:
        rows = [json.loads(line) for line in stream]
    previous = [0, seed]
    for i, row in enumerate(rows, 1):
        if (row["index"] != i or row["seed"] != seed or row["before"] != previous or row["after"] == previous
                or row["actions"] != [50, 14] or not is_sha256(row["actions_sha256"])
                or len(row["after"]) != 2 or any(type(n) is not int or not 0 <= n < 2**32 for n in row["after"])):
            raise ValueError("Discontinuous inference RNG or malformed action chunk in the released checkpoint")
        previous = row["after"]
    return rows
