"""Run the upstream task sampler and use its native ALOHA configuration."""
import importlib
import os
from pathlib import Path
import sys
from mxf.paths import ROOT
from mxf.resources import catalog, source_revision


def source_identity(source):
    return {"revision": source_revision("robotwin", source), "source_path": "upstream/robotwin"}


def asset_reason(source, task, kind):
    if kind not in {"clean", "randomized"}:
        return "robotwin_task_config must be clean or randomized"
    # The five native box-only tasks need no object meshes in clean mode.
    required = (["objects"] if task.get("requires_object_assets", True) or kind == "randomized" else [])
    if kind == "randomized":
        required.append("background_texture")
    for name in required:
        stamp = source / "assets" / (name + ".zip.revision")
        if not stamp.is_file() or stamp.read_text().strip() != "3dc3b798668feb99ac61cc9086d84cbcc3d79186":
            return f"Missing verified complete {name} archive for {kind}; run bash bootstrap.sh"
        if not (source / "assets" / name).is_dir():
            return f"Missing extracted {name} assets for {kind}"
    return ""


def _activate(source):
    cache = Path(os.environ.get("MXF_ROBOTWIN_CACHE", ROOT / ".cache/robotwin"))
    cache.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("TORCH_EXTENSIONS_DIR", str(cache / "torch-extensions"))
    os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(cache / "torch-inductor"))
    os.environ.setdefault("NUMBA_CACHE_DIR", str(cache / "numba"))
    os.environ.setdefault("MPLCONFIGDIR", str(cache / "matplotlib"))
    import warp
    warp.config.kernel_cache_dir = str(cache / "warp")
    sys.path.insert(0, str(source))
    # The native package eagerly reads object catalogs relative to cwd during
    # import, even for clean tasks built entirely from geometric primitives.
    previous = Path.cwd()
    try:
        os.chdir(source)
        import envs
    finally:
        os.chdir(previous)
    if Path(envs.__file__).resolve() != source / "envs/__init__.py":
        raise RuntimeError("Imported RoboTwin envs differs from the pinned checkout")
    return envs


def _native_class(source, native_id):
    previous = Path.cwd()
    try:
        os.chdir(source)
        return getattr(importlib.import_module(f"envs.{native_id}"), native_id)
    finally:
        os.chdir(previous)


def _configuration(source, spec):
    kind = spec.get("robotwin_task_config", "clean")
    if kind not in {"clean", "randomized"}:
        raise ValueError("robotwin_task_config must be clean or randomized")
    if spec.get("control_mode") not in {None, "qpos"}:
        raise ValueError("RoboTwin environment checks use native absolute qpos control")
    import yaml
    config_dir = source / "env_cfg/task_config"
    args = yaml.safe_load((config_dir / f"demo_{kind}.yml").read_text())
    embodiment = spec.get("robot_id") or args["embodiment"][0]
    registry = yaml.safe_load((config_dir / "_embodiment_config.yml").read_text())
    if embodiment not in registry:
        raise ValueError(f"Unsupported RoboTwin embodiment: {embodiment}")
    robot_path = Path(registry[embodiment]["file_path"])
    robot_path = robot_path if robot_path.is_absolute() else source / robot_path
    robot_config = yaml.safe_load((robot_path / "config.yml").read_text())
    args.update(task_name=spec["task"], task_config=f"demo_{kind}", eval_mode=True,
                render_freq=0, save_data=False, collect_data=False, eval_video_log=False,
                left_robot_file=str(robot_path), right_robot_file=str(robot_path),
                left_embodiment_config=robot_config, right_embodiment_config=robot_config,
                dual_arm_embodied=embodiment == "aloha-agilex", embodiment_dis=0.6)
    args["data_type"].update(qpos=True, endpose=True, rgb=True)
    return args, embodiment


def bind_planner_paths(stack, source):
    """Resolve cuRobo 0.7's two external search roots at process start.

    Its native join_path prepends the filesystem root when passed a relative
    base. Both relocatable planner YAML keys use the benchmark root as ".".
    """
    from unittest.mock import patch
    from curobo.cuda_robot_model import cuda_robot_generator

    original_join = cuda_robot_generator.join_path

    def resolve(base, resource):
        return original_join(str(source) if base == "." else base, resource)

    stack.enter_context(patch.object(cuda_robot_generator, "join_path", resolve))
