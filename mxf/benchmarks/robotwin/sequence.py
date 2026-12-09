"""Run the upstream serial sampler with one task instance and its cuRobo planners."""

import argparse
from pathlib import Path

from mxf.paths import ROOT
from mxf.records import write_json
from mxf.runtime.runner import read
from . import native, task
from .protocol import admit_native, validate_admissions


def sample(work):
    group = read(work, "sampling-plan.json")
    source = ROOT / "upstream/robotwin"
    native._activate(source)
    env = native._native_class(source, group["task"])()

    def run_stage(argv):
        task.run(task.parse_args(list(map(str, argv))), native_env=env)

    result = admit_native(group, work, run_stage)
    validate_admissions(group, result, native_only=True)
    write_json(work / "native-sequence.json", {"group": group, "result": result})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    sample(parser.parse_args().work)
