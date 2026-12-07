"""Launch one benchmark process against the resources in its own checkout."""

import json
import os
import subprocess

from mxf.paths import ROOT, runtime_python


def command(runtime, module, *args, overlay=None):
    python = runtime_python(ROOT, runtime)
    if not python.is_file():
        raise FileNotFoundError(f"Missing {runtime} environment. Run bash bootstrap.sh")
    path = [ROOT]
    if overlay:
        path.insert(0, ROOT / ".runtime/overlays" / overlay)
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(map(str, path)),
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "HF_HUB_OFFLINE": "1",
        "HF_DATASETS_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "WANDB_MODE": "disabled",
        "UV_OFFLINE": "1",
        "PIP_NO_INDEX": "1",
        "XDG_CACHE_HOME": str(ROOT / ".runtime/cache"),
        "HF_HOME": str(ROOT / ".runtime/cache/huggingface"),
        "MUJOCO_GL": os.environ.get("MUJOCO_GL", "egl"),
        "WGPU_BACKEND": os.environ.get("WGPU_BACKEND", "vulkan"),
    }
    env.pop("PYTHONHOME", None)
    env.pop("VIRTUAL_ENV", None)
    return [str(python), "-B", "-m", module, *map(str, args)], env


def run(runtime, module, *args, overlay=None):
    argv, env = command(runtime, module, *args, overlay=overlay)
    subprocess.run(argv, env=env, cwd=ROOT, check=True)


def read(directory, filename="result.json"):
    return json.loads((directory / filename).read_bytes())


def paired(native, target, fields, *, scored):
    for field in fields:
        if native[field] != target[field]:
            raise ValueError(f"Native and MotrixSim cases differ in {field}")
    result = {"case": {k: native[k] for k in fields}}
    if scored:
        for row in (native, target):
            if type(row.get("success")) is not bool:
                raise ValueError("An incomplete episode cannot be scored")
        result["native_success"] = native["success"]
        result["motrixsim_success"] = target["success"]
    return result
