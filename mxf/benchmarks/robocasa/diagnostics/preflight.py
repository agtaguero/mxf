"""Compile sampled native kitchens and check their physical imports for both splits."""

from mxf.paths import ROOT

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from mxf.runtime.mjcf import bundle_xml
import hashlib
from functools import lru_cache
import inspect
import json
import os
from pathlib import Path
import re
import resource
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET

import numpy as np

from mxf.records import write_json
from mxf.runtime.memory import bind_to_parent, ensure_budget, GIB, memory_after_worker


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@lru_cache(maxsize=1)
def importer_identity():
    base = ROOT / "mxf/benchmarks/robocasa"
    modules = ("motrix.py", "drawer_feedback.py", "evaluation.py", "materials.py", "tasks.py",
               "diagnostics/conformance.py", "diagnostics/door_fixtures.py", "scoring.py")
    manifest = [(name, file_hash(base / name)) for name in modules]
    manifest.append(("native_case_sampler", hashlib.sha256(inspect.getsource(check_case).encode()).hexdigest()))
    manifest.append(("headless_reset", hashlib.sha256(inspect.getsource(headless_env).encode()).hexdigest()))
    manifest.append(("control_probe", hashlib.sha256(inspect.getsource(control_probe).encode()).hexdigest()))
    manifest.append(("native_controls", hashlib.sha256(inspect.getsource(compare_native_controls).encode()).hexdigest()))
    manifest.append(("native_rule_replay", hashlib.sha256(inspect.getsource(replay_native_rules).encode()).hexdigest()))
    return hashlib.sha256(json.dumps(manifest).encode()).hexdigest()


def control_probe(wrapper, target, scene):
    from mxf.benchmarks.robocasa.scoring import MeasuredKitchenScore, source_rules
    from mxf.benchmarks.robocasa.diagnostics.door_fixtures import DOOR_TASKS, target_cases

    actions = [[.2, -.1, .15, 0., .1, 0., 1., 0., 0., 0., 0., 0.],
               [0., 0., 0., 0., 0., 0., 0., .15, -.1, .08, .12, 1.]]
    steps, fixtures = [], {}
    try:
        with source_rules(wrapper, scene) as original:
            scorer = target.source_score = MeasuredKitchenScore(target, original)
            for action in actions:
                before = target.data.dof_pos.copy()
                obs, success, done = target.step(np.asarray(action))
                state = {k: np.asarray(v) for k, v in obs.items() if k.startswith("state.")}
                if sum(v.size for v in state.values()) != 16 or not all(np.isfinite(v).all() for v in state.values()):
                    raise ValueError("Invalid post-action PandaOmron state")
                steps.append({"action": action, "success": bool(success), "terminal": bool(done),
                              "physics_ticks": target.substeps, "proprioception_width": sum(v.size for v in state.values()),
                              "motrixsim": {"arm_rad": [j.get_dof_pos(target.data).item() for j in target.arm],
                                            "fingers_m": [j.get_dof_pos(target.data).item() for j in target.fingers],
                                            "eef_m": target.site.get_position(target.data).tolist(),
                                            "base_m": target.base.get_position(target.data).tolist(),
                                            "torso_m": target.torso.get_dof_pos(target.data).tolist()},
                              "max_dof_change": float(np.max(np.abs(target.data.dof_pos - before))), **scorer.last})
                if done:
                    break
            if scene["task"] in DOOR_TASKS:
                fixtures["door_boundaries"] = target_cases(wrapper.env, scene["task"], target, scorer)
    except Exception as error:
        return {"status": "failed", "steps": steps, "error": f"{type(error).__name__}: {error}"}
    finally:
        target.source_score = None
    return {"status": "executed", "steps": steps, **fixtures}


def compare_native_controls(wrapped, scene, probe):
    from robocasa.utils.env_utils import convert_action
    from mxf.benchmarks.robocasa.evaluation import digest
    from mxf.benchmarks.libero.native import snapshot
    from unittest.mock import patch

    observation, _ = wrapped.reset()
    env = wrapped.unwrapped.env
    sampled = {"xml_sha256": hashlib.sha256(bundle_xml(env.sim.model.get_xml()).encode()).hexdigest(),
               "initial_state_sha256": digest(np.asarray(env.sim.get_state().flatten(), dtype="<f8")),
               "instruction": observation["annotation.human.task_description"]}
    for key, value in sampled.items():
        if value != scene[key]:
            raise ValueError(f"Independent MuJoCo reset has different {key}: {value!r}, expected {scene[key]!r}")
    data = env.sim.data._data
    paired = []
    for step in probe["steps"]:
        before = data.time
        packet, writes = {}, {}
        original = env._post_action
        def capture(action):
            state = snapshot(env)
            pairs = set()
            for contact in data.contact[:data.ncon]:
                a, b = (int(i) for i in contact.geom)
                pairs.add(tuple(sorted((a, b))))
            names = env.sim.model.geom_id2name
            packet.update(action=step["action"], position=[q for v in state.values() for q in v["qpos"]],
                          velocity=[v for j in state.values() for v in j["qvel"]],
                          contacts=[[(names(i) or i) for i in pair] for pair in sorted(pairs)])
            outcome = original(action)
            after = snapshot(env)
            writes.update({name: value["qpos"] for name, value in after.items() if value["qpos"] != state[name]["qpos"]})
            return outcome
        with patch.object(env, "_post_action", capture):
            obs, _, done, truncated, info = wrapped.step(convert_action(np.asarray(step["action"])))
        if not packet:
            raise ValueError("Original Gym action bypassed the kitchen post-action hook")
        state = [np.asarray(v) for k, v in obs.items() if k.startswith("state.")]
        if sum(v.size for v in state) != 16 or not all(np.isfinite(v).all() for v in state):
            raise ValueError("Invalid original PandaOmron control observation")
        measured = {"arm_rad": [data.joint(n).qpos.item() for n in scene["arm_joints"]],
                    "fingers_m": [data.joint(n).qpos.item() for n in scene["gripper_joints"]],
                    "eef_m": data.site(scene["eef_site"]).xpos.tolist(), "base_m": data.site(scene["base_site"]).xpos.tolist(),
                    "torso_m": data.joint("mobilebase0_joint_torso_height").qpos.tolist()}
        ticks = (data.time - before) / scene["physics_dt"]
        if not np.isclose(ticks, step["physics_ticks"]) or not all(np.isfinite(v).all() for v in measured.values()):
            raise ValueError("Native control interval or joint/site readback differs")
        errors = {k: float(np.abs(np.asarray(measured[k]) - step["motrixsim"][k]).max()) for k in measured}
        paired.append({"action": step["action"], "mujoco": measured, "max_abs_difference": errors,
                       "native_rule_input": packet, "native_fixture_joints": writes,
                       "physics_ticks": round(ticks), "success": bool(info["success"]), "terminal": bool(done or truncated)})
        if done or truncated:
            break
    if len(paired) != len(probe["steps"]):
        raise ValueError("Native and target short probes terminated at different actions")
    return {"status": "executed", "reset_sha256": sampled["initial_state_sha256"], "xml_sha256": sampled["xml_sha256"],
            "steps": paired}


def replay_native_rules(wrapped, reference, paired):
    from mxf.benchmarks.libero.native import snapshot
    from mxf.benchmarks.robocasa.scoring import source_rules

    wrapped.reset()
    wrapper = wrapped.unwrapped
    results = []
    with source_rules(wrapper, {**reference, "joints": snapshot(wrapper.env)}) as score:
        for i, row in enumerate(paired["steps"], 1):
            packet = row["native_rule_input"]
            actual = score(packet)
            expected = {"success": row["success"], "done": row["terminal"], "fixture_joints": row["native_fixture_joints"]}
            if (actual["success"] != expected["success"] or actual["done"] != expected["done"]
                    or set(actual["fixture_joints"]) != set(expected["fixture_joints"]) or
                    any(not np.allclose(pos, expected["fixture_joints"][name], rtol=0, atol=1e-9)
                        for name, pos in actual["fixture_joints"].items())):
                raise ValueError(f"Different rule or fixture update on captured native action {i}: {actual} vs {expected}")
            results.append({"action": i, "success": actual["success"], "done": actual["done"],
                            "fixture_joint_writes": len(actual["fixture_joints"]),
                            "packet_sha256": hashlib.sha256(json.dumps(packet, sort_keys=True).encode()).hexdigest()})
    return {"status": "matched", "steps": results}


def reset_difference(sample, reference_file):
    original = json.loads(reference_file.read_bytes())
    if any(sample[k] != original[k] for k in ("task", "split", "seed", "xml_sha256")) or sample["joints"].keys() != original["joints"].keys():
        raise ValueError("Different kitchen, split, seed, XML or joint inventory in the reference reset")
    result = {"reference_file_sha256": file_hash(reference_file), "reference_state_sha256": original["initial_state_sha256"],
              "sample_state_sha256": sample["initial_state_sha256"]}
    for field in ("qpos", "qvel"):
        differences = {k: float(np.max(np.abs(np.asarray(v[field]) - original["joints"][k][field])))
                       for k, v in sample["joints"].items()}
        ordered = sorted(((k, v) for k, v in differences.items() if v), key=lambda x: -x[1])
        result[field] = {"joints": len(differences), "changed": len(ordered), "largest": dict(ordered[:5])}
    return result


def headless_env(task, split, seed):
    import gymnasium as gym
    import robocasa  # noqa: F401 - registers the upstream Gym task
    import robosuite
    from unittest.mock import patch
    np.random.seed(seed)
    make = robosuite.make

    def physics_only(**kwargs):
        kwargs.update(has_offscreen_renderer=False, use_camera_obs=False)
        return make(**kwargs)

    # Keep the upstream split and sampler, including all camera geometry. Only
    # the separate RGB acceptance pass needs an OpenGL context or pixel arrays.
    with patch.object(robosuite, "make", physics_only):
        return gym.make(f"robocasa/{task}", split=split, seed=seed, enable_render=False)


def check_case(task, split, seed, parent, *, compare_physics=False, reference_scene=None):
    import importlib.metadata
    from robocasa.wrappers.gym_wrapper import PandaOmronKeyConverter
    from mxf.benchmarks.robocasa.motrix import MotrixDrawer
    from mxf.benchmarks.robocasa.evaluation import export_scene

    _, cameras, _, _ = PandaOmronKeyConverter.get_camera_config()
    wrapped = headless_env(task, split, seed)
    try:
        observation, _ = wrapped.reset()
        env = wrapped.unwrapped.env
        with tempfile.TemporaryDirectory(dir=parent) as tmp:
            folder = Path(tmp)
            config = export_scene(env, observation, folder, seed, split, task)
            xml = ET.parse(folder / "scene.xml")
            asset_files = {}
            for el in xml.findall("./asset/*"):
                filename = el.get("file")
                if filename:
                    asset = Path(filename)
                    if not asset.is_absolute():
                        raise ValueError(f"Unresolved compiled asset {filename}")
                    asset_files[filename] = file_hash(asset)
            target = MotrixDrawer(folder, cameras=False, ambient_scale=4)
            try:
                ordered = sorted(asset_files.items())
                if not set(cameras) <= {camera.name for camera in target.model.cameras}:
                    raise ValueError("Missing original kitchen camera in MotrixSim")
                if not all(name in target.model.actuator_names for names in config["actuators"].values()
                           for name in names):
                    raise ValueError("Missing original PandaOmron actuator in MotrixSim")
                physical = {}
                if compare_physics:
                    from mxf.benchmarks.robocasa.diagnostics.conformance import compare_scene
                    physical = {"same_state_scene": compare_scene(env, target, folder, asset_files),
                                "control_probe": control_probe(wrapped.unwrapped, target, config),
                                "source_sha256": file_hash(Path(inspect.getfile(type(env))))}
                    physical["control_probe"]["reference"] = {k: config[k] for k in (
                        "xml_sha256", "initial_state_sha256", "instruction", "physics_dt", "arm_joints", "gripper_joints",
                        "eef_site", "base_site")}
                receipt = {
                    "status": "compiled", "xml_sha256": config["xml_sha256"],
                    "reset_sha256": config["initial_state_sha256"], "horizon": config["horizon"],
                    "horizon_source": config["horizon_source"], "instruction": config["instruction"],
                    "files": len(ordered), "asset_manifest_sha256": hashlib.sha256(
                        json.dumps(ordered, separators=(",", ":")).encode()).hexdigest(),
                    "cameras": list(cameras), "actuator_groups": config["actuators"],
                    "joints": len(config["joints"]), "reset_checks": target.reset_checks,
                    "source_meshes": env.sim.model.nmesh, "source_textures": env.sim.model.ntex,
                    "motrixsim": importlib.metadata.version("motrixsim"),
                    **({"reference_reset": reset_difference(config, reference_scene)} if reference_scene else {}),
                    **physical,
                }
            finally:
                target.close()
    finally:
        wrapped.close()
    return receipt


def run_case(args, task, split):
    from mxf.evidence import scene_discrepancies

    def outcome(value):
        probe = value.get("control_probe", {})
        if args.compare_physics and (probe.get("status") != "executed" or
                                     probe.get("native_comparison", {}).get("status") != "executed" or
                                     probe.get("same_state_rule_replay", {}).get("status") != "matched"):
            return "control_probe_failed"
        return "physical_mismatch" if args.compare_physics and scene_discrepancies(value["same_state_scene"]) else "compiled"

    dest = args.output / f"{task}.{split}.{args.seed}.json"
    if dest.exists():
        saved = json.loads(dest.read_text())
        same_reference = not args.reference_scene or saved.get("reference_reset", {}).get("reference_file_sha256") == file_hash(args.reference_scene)
        has_physics = saved.get("same_state_scene", {}).get("inertial_binding") == "native_all_bodies.v2"
        if same_reference and saved["status"] == "compiled" and saved.get("importer_sha256") == importer_identity() and (
                not args.compare_physics or (has_physics and outcome(saved) != "control_probe_failed")):
            return outcome(saved)
    with tempfile.NamedTemporaryFile(dir=dest.parent, prefix=f".{dest.stem}.", suffix=".case", delete=False) as staged:
        intermediate = Path(staged.name)
    case_args = ["--task", task, "--split", split, "--seed", str(args.seed), "--output", str(intermediate),
                 "--parent-pid", str(os.getpid())]
    case_args.extend(["--project-root", str(args.project_root.resolve())])
    runner = [str(args.python), "-B", "-m", "mxf.benchmarks.robocasa.diagnostics.preflight"]
    cmd = [*runner, "case", *case_args]
    if args.compare_physics:
        cmd.append("--compare-physics")
    if args.reference_scene:
        cmd.extend(["--reference-scene", str(args.reference_scene.resolve(strict=True))])
    env = {**os.environ, "PYTHONPATH": str(args.overlay.resolve()), "NUMBA_CACHE_DIR": str(args.cache.resolve()),
           "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "RAYON_NUM_THREADS": "1"}
    log = dest.with_suffix(".log")
    try:
        with log.open("w") as file:
            process = subprocess.run(cmd, stdout=file, stderr=subprocess.STDOUT, timeout=args.timeout, env=env)
        if process.returncode == 0:
            value = json.loads(intermediate.read_bytes())
            if value["importer_sha256"] != importer_identity():
                raise ValueError("Kitchen importer changed during the sweep")
            if args.compare_physics and value["control_probe"]["status"] == "executed":
                # The original sampler uses process-wide counters. Start each engine's
                # control probe in a fresh process, with only one live scene at a time.
                with log.open("a") as file:
                    try:
                        for mode in ("native-controls", "native-rules"):
                            native = subprocess.run([*runner, mode, *case_args], stdout=file,
                                                    stderr=subprocess.STDOUT, timeout=args.timeout, env=env)
                            if native.returncode:
                                raise RuntimeError(f"Original {mode} worker exited {native.returncode}; see {log.name}")
                            value = json.loads(intermediate.read_bytes())
                            if value["control_probe"]["status"] != "executed":
                                break
                    except (subprocess.TimeoutExpired, RuntimeError) as exc:
                        value["control_probe"].update(status="failed", error=str(exc))
            value["after_worker_exit"] = memory_after_worker()
            write_json(dest, value)
            return outcome(value)
        with log.open("rb") as stream:
            stream.seek(max(0, log.stat().st_size - 16384))
            tail = stream.read().decode(errors="replace").splitlines()
        error = next((line for line in reversed(tail) if re.match(r"^[\w.]+(?:Error|Exception):", line)),
                     f"exit {process.returncode}; see {log.name}")
    except subprocess.TimeoutExpired:
        error = f"engineering preflight timeout after {args.timeout}s"
    finally:
        intermediate.unlink(missing_ok=True)
    write_json(dest, {"task": task, "split": split, "seed": args.seed, "status": "failed",
                      "error": error[:1000], "importer_sha256": importer_identity(), "after_worker_exit": memory_after_worker()})
    return "failed"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("case", "native-controls", "native-rules", "sweep"))
    parser.add_argument("--project-root", type=Path, default=ROOT)
    parser.add_argument("--python", type=Path)
    parser.add_argument("--overlay", type=Path, default=ROOT / ".runtime/overlays/motrix-usd")
    parser.add_argument("--cache", type=Path, default=Path(".cache/robocasa-numba"))
    parser.add_argument("--task", action="append")
    parser.add_argument("--split", choices=("pretrain", "target"), action="append")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--compare-physics", action="store_true", help="Compare actual native and imported physical properties")
    parser.add_argument("--reference-scene", type=Path, help="Compare the sampled native reset with one archived scene.json")
    parser.add_argument("--parent-pid", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--timeout", type=int, default=240)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.workers < 1 or args.timeout < 1:
        parser.error("Worker count and timeout must be positive")
    if args.reference_scene and (len(args.task or []) != 1 or len(args.split or []) != 1):
        parser.error("--reference-scene requires exactly one task and split")
    limit = ensure_budget("scene")
    sys.path.insert(0, str(args.project_root.resolve()))
    if args.operation in ("case", "native-controls", "native-rules"):
        if args.parent_pid is not None:
            bind_to_parent(args.parent_pid)
        task, = args.task
        split, = args.split
        if args.operation in ("native-controls", "native-rules"):
            value = json.loads(args.output.read_bytes())
            if (value["task"], value["split"], value["seed"], value["importer_sha256"]) != (task, split, args.seed, importer_identity()):
                raise ValueError("Original control worker received a different kitchen case")
            probe = value["control_probe"]
            try:
                with headless_env(task, split, args.seed) as original:
                    if args.operation == "native-controls":
                        probe["native_comparison"] = compare_native_controls(original, probe["reference"], probe)
                        if "door_boundaries" in probe:
                            from mxf.benchmarks.robocasa.diagnostics.door_fixtures import original_cases, verify
                            boundaries = probe["door_boundaries"]
                            boundaries["mujoco"] = original_cases(original.unwrapped, task, boundaries)
                            verify(boundaries)
                    else:
                        probe["same_state_rule_replay"] = replay_native_rules(original, probe["reference"], probe["native_comparison"])
            except Exception as error:
                probe.update(status="failed", error=f"{type(error).__name__}: {error}")
            value["native_peak_rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            write_json(args.output, value)
            return
        value = check_case(task, split, args.seed, args.output.parent, compare_physics=args.compare_physics,
                           reference_scene=args.reference_scene)
        write_json(args.output, {"task": task, "split": split, "seed": args.seed, **value,
                                 "importer_sha256": importer_identity(),
                                 "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                                 "group_memory_limit_bytes": limit})
        return
    args.python = args.python or (args.project_root.resolve() / ".runtime/envs/robocasa/bin/python")
    args.cache.mkdir(parents=True, exist_ok=True)
    args.output.mkdir(parents=True, exist_ok=True)
    tasks = [r["native_id"] for r in json.loads((args.project_root / "locks/robocasa/tasks.json")
                                                .read_text())["tasks"]]
    if args.task and not set(args.task) <= set(tasks):
        parser.error("Unknown RoboCasa task")
    with ThreadPoolExecutor(max_workers=min(args.workers, max(1, limit // (3 * GIB)))) as pool:
        jobs = [pool.submit(run_case, args, task, split) for task in args.task or tasks
                for split in args.split or ("pretrain", "target")]
        outcomes = Counter(job.result() for job in jobs)
    print(json.dumps(outcomes), flush=True)
    if outcomes["failed"] or outcomes["physical_mismatch"] or outcomes["control_probe_failed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
