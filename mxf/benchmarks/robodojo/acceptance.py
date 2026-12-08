"""Audit the Verified release against its own layouts, predicates, and admitted episodes."""

import argparse
import ast
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
import sys

import numpy as np
from PIL import Image
import yaml

from mxf.episode import policy_record
from mxf.evidence import digest, finite_vector, load, require, sha
from mxf.records import read_array, write_json
from mxf.benchmarks.robodojo.verified import ASSETS, FIRST_VERIFIED, INVENTORY, LAYOUT, SOURCE, XPL, instances, object_asset
from mxf.benchmarks.robodojo.verified_binding import bound_inventory


def import_report(asset_imports, checked):
    saved = load(asset_imports)
    tested = saved["objects"]
    # Object workers consume USD bytes and the sealed importer. Both releases use the same LFS objects.
    require(saved["source"] in (FIRST_VERIFIED, SOURCE) and
            (saved["schema"], saved["assets"], saved["inventory_sha256"]) ==
            ("mxf.robodojo.object-imports.v1", ASSETS, INVENTORY) and
            saved["available"] == len(checked) and saved["tested"] == len(tested) and tested.keys() <= checked.keys(),
            "Different object import inventory")
    recipe = hashlib.sha256(json.dumps([saved["versions"], saved["importer"]], sort_keys=True).encode()).hexdigest()
    work = (asset_imports.parent / saved["receipt_directory"]).resolve(strict=True)
    require(recipe == saved["recipe_sha256"] and work.name == recipe[:16], "Different object compiler snapshot")
    for module, signature in saved["importer"].items():
        require(Path(module).name == module and sha(work / "source/mxf" / module) == signature,
                f"Modified frozen compiler module {module}")
    for name, r in tested.items():
        require(r["asset"] == name and r["sha256"] == checked[name][1] and r["status"] in ("compiled", "failed"),
                f"Object import does not match the published asset {name}")
        receipt = work / (hashlib.sha256(name.encode()).hexdigest()[:20] + ".json")
        require(sha(receipt) == r["receipt_sha256"] and load(receipt) == {k: v for k, v in r.items() if k != "receipt_sha256"},
                f"Object measurement changed for {name}")
    require(dict(Counter(r["status"] for r in tested.values())) == saved["status_counts"], "Incorrect object compiler totals")
    for name, spec in saved["versions"].get("native_colliders", {}).items():
        require(name in checked and spec["asset_sha256"] == checked[name][1], "Wrong asset for PhysX collision data")
        directory = work / "native-colliders" / spec["asset_sha256"]
        raw = directory / "native-collider.json"
        require(sha(raw) == spec["record_sha256"] and sha(directory / "native-collision-hulls.npz") == spec["hulls_sha256"] and
                load(raw)["asset_sha256"] == spec["asset_sha256"], "Modified source PhysX collider")
        if name in tested and tested[name]["status"] == "compiled":
            measure = tested[name]["native_collision_readback"]
            require(measure["compiled_hulls"] > 0 and measure["unverified_shapes"] == [] and
                    measure["sha256"] == spec["hulls_sha256"], "Missing native collision readback")
    return saved


def layout_queues(source, asset_imports=None, supplement=None):
    root, inventory, _ = bound_inventory(source)
    queues = defaultdict(list)
    published = {item["path"]: item for item in inventory}
    object_paths, instance_counts = defaultdict(set), Counter()
    checked = {}
    seen = set()
    for item in inventory:
        name = item["path"]
        match = LAYOUT.fullmatch(name)
        if not match:
            continue
        seed, config, number = int(match[1]), match[2], int(match[3])
        path = root / name
        raw = path.read_bytes()
        fingerprint = hashlib.sha256(raw).hexdigest()
        require(len(raw) == item["size_bytes"] and fingerprint == item["lfs_sha256"], f"Changed layout {name}")
        layout = json.loads(raw)
        require(isinstance(layout, dict) and layout, f"Empty layout {name}")
        queues[config, seed].append((number, fingerprint, sorted(k for k, v in layout.items() if v)))
        for (kind, category, index), instance in instances(layout):
            asset = object_asset(root, kind, category, index, instance)
            relative = asset.as_posix()
            if relative not in checked:
                expected = published.get(relative)
                require(expected is not None and (root / asset).is_file(), f"Resolved object asset is missing: {relative}")
                size, actual = (root / asset).stat().st_size, sha(root / asset)
                require(size == expected["size_bytes"] and actual == expected["lfs_sha256"],
                        f"Changed object asset {relative} in {name}")
                checked[relative] = (size, actual)
            object_paths[config, seed].add(relative)
            instance_counts[config, seed] += 1
        seen.add(name)
    actual = {p.relative_to(root).as_posix() for p in (root / "Assets/Eval_Layout/RoboDojo/arx_x5").glob("*/*.json")}
    require(actual == seen, "Published and installed layout paths differ")
    for queue in queues.values():
        queue.sort()
        require(len(queue) == len({entry[0] for entry in queue}), "Duplicate numeric layout suffix")
    by_queue = {key: {"object_instances": instance_counts[key], "distinct_object_assets": len(paths),
                      "object_manifest_sha256": hashlib.sha256(json.dumps(sorted((p, checked[p]) for p in paths),
                          separators=(",", ":")).encode()).hexdigest()} for key, paths in object_paths.items()}
    trajectories = {}
    for (config, seed), queue in queues.items():
        if config == "imitate_sorting_sequence":
            files = [f"{seed}/{i}.pkl" for i in range(len(queue))]
        elif config == "make_kong":
            files = [f"{rank}.pkl" for rank in range(4)]
        elif config == "play_tic_tac_toe":
            files = [f"{piece}_{cell}.pkl" for piece in range(4) for cell in range(9)]
        else:
            continue
        paths = [f"Assets/Traj/RoboDojo/{config}/{f}" for f in files]
        for name in paths:
            if name in trajectories:
                continue
            spec = published.get(name)
            require(spec is not None and (root / name).stat().st_size == spec["size_bytes"] and
                    sha(root / name) == spec["lfs_sha256"], f"Missing or changed original support trajectory {name}")
            trajectories[name] = (spec["size_bytes"], spec["lfs_sha256"])
        by_queue[config, seed]["support_trajectories"] = {"verified": len(paths),
            "manifest_sha256": hashlib.sha256(json.dumps([(n, trajectories[n]) for n in paths], separators=(",", ":")).encode()).hexdigest()}
    summary = {"object_instances_resolved": sum(instance_counts.values()), "distinct_object_assets_rehashed": len(checked),
               "object_asset_bytes_rehashed": sum(v[0] for v in checked.values()),
               "distinct_support_trajectories_rehashed": len(trajectories),
               "support_trajectory_bytes_rehashed": sum(v[0] for v in trajectories.values())}
    if asset_imports and asset_imports.is_file():
        baseline = import_report(asset_imports, checked)
        tested = dict(baseline["objects"])
        reports = [asset_imports]
        if supplement is not None and supplement.is_file():
            update = import_report(supplement, checked)
            require(update["objects"].keys() <= tested.keys() and all(
                    update["versions"][k] == baseline["versions"][k] for k in ("motrixsim", "usd2msd", "usd-core")),
                    "Supplement belongs to a different importer runtime or asset set")
            tested.update(update["objects"])
            reports.append(supplement)
        for key, paths in object_paths.items():
            attempts = [tested[n] for n in paths if n in tested]
            by_queue[key].update(tested_objects=len(attempts), compiled_objects=sum(r["status"] == "compiled" for r in attempts),
                                 failed_object_imports=[r["asset"] for r in attempts if r["status"] == "failed"],
                                 objects_with_mesh_differences=sum(bool(r.get("mesh_differences")) for r in attempts),
                                 unverified_shader_inputs=sorted({name for r in attempts for name in r.get("unverified_shader_inputs", ())}))
        counts = dict(Counter(r["status"] for r in tested.values()))
        summary["object_imports"] = {"report": str(asset_imports), "sha256": sha(asset_imports), "tested": len(tested),
            "source_at_measurement": baseline["source"], "asset_revision": baseline["assets"],
            "compiler_reports": [{"path": str(p), "sha256": sha(p), "source": load(p)["source"]} for p in reports],
            "versions": baseline["versions"], "status_counts": counts,
            "source_meshes": sum(r.get("native_meshes", 0) for r in tested.values()),
            "matching_triangle_topology_meshes": sum(r.get("matching_triangle_topology_meshes", 0) for r in tested.values()),
            "meshes_with_source_uvs": sum(r.get("meshes_with_source_uvs", 0) for r in tested.values()),
            "matching_triangle_uv_meshes": sum(r.get("matching_triangle_uv_meshes", 0) for r in tested.values()),
            "unique_compiled_texture_hashes": len({v for r in tested.values() for v in r.get("compiled_texture_hashes", ())}),
            "objects_with_mesh_differences": sum(bool(r.get("mesh_differences")) for r in tested.values())}
    return queues, by_queue, summary


def rule_requirements(path):
    """Inspect local task-module inheritance, including the random configuration aliases."""
    result, todo, visited = set(), [path], set()
    while todo:
        current = todo.pop()
        if current in visited:
            continue
        visited.add(current)
        for node in ast.walk(ast.parse(current.read_bytes())):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                result.add(node.func.attr)
            if (isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant) and node.value.value is True and
                    any(isinstance(t, ast.Attribute) and t.attr == "interact" for t in node.targets)):
                result.add("interactive_support_arm")
            if isinstance(node, ast.ImportFrom) and node.module and (node.level or ".tasks." in node.module):
                dependency = current.with_name(node.module.rsplit(".", 1)[-1] + ".py")
                if dependency.exists():
                    todo.append(dependency)
    return result


def scene_requirements(preview, assets, categories):
    missing = []
    if preview.get("status") != "paired_scene_preview":
        missing.append("paired_scene_preview")
    expected = assets.get("distinct_object_assets", 0)
    if not expected or assets.get("compiled_objects") != expected:
        missing.append("compiled_layout_objects")
    if assets.get("objects_with_mesh_differences"):
        missing.append("object_geometry_and_texture_coordinates")
    if not {"cameras", "active_native_instances", "fixed_frames", "rigid_reset", "mechanics"} <= preview.keys():
        missing.append("live_scene_frames_and_native_dynamics")
    if "Articulation" in categories and ("articulations" not in preview or preview["articulations"]["differences"]):
        missing.append("articulated_object_joints_and_frames")
    if preview.get("mechanics", {}).get("differences"):
        missing.append("rigid_and_drive_properties")
    shader = preview.get("gltf_readback")
    notes = preview.get("importer_notes", {})
    if not (shader or {}).get("inherited_guides_verified"):
        missing.append("inherited_guide_visibility")
    if (shader is None or shader["unverified_shader_inputs"] or shader.get("unverified_camera_mdls") or assets.get("unverified_shader_inputs") or
            "unhandled_shaders" not in notes or notes["unhandled_shaders"]):
        missing.append("original_materials")
    surfaces = preview.get("object_contact_surfaces", {})
    if (notes.get("collision_cooking_fallbacks") or notes.get("authored_combine_modes_ignored") or
            surfaces.get("unresolved_pairs") or surfaces.get("unmapped_source_shapes")):
        missing.append("original_collision_surfaces")
    if set(categories) & {"Garment", "Fluid"} or ("Dynamic" in categories and
            not preview.get("conveyor_transport", {}).get("paired_transport_matched")):
        missing.append("dynamic_scene_state")
    return missing


def check_trace(path, result, native):
    cameras = {"cam_head", "cam_left_wrist", "cam_right_wrist"}
    images, actions, forwards = {key: set() for key in cameras}, 0, 0
    stride = round(1 / (native["dt"] * native["control_hz"]))
    last = None
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            require(last is None or not (last["success"] or last["task_failed"]), "Action after terminal state")
            if row["type"] == "forward":
                forwards += 1
                require(row["forward"] == forwards and row["control_step"] == actions == (forwards - 1) * 50 and
                        digest(row["action_chunk_sha256"]) and set(row["images"]) == cameras, "Invalid policy chunk")
                finite_vector(row["state"], 14)
                for name, checksum in row["images"].items():
                    require(digest(checksum), f"Missing {name} image")
                    images[name].add(checksum)
            else:
                actions += 1
                require(row["type"] == "action" and row["control_step"] == actions and
                        row["physics_step"] == actions * stride and forwards == (actions - 1) // 50 + 1,
                        "Wrong action cadence or control-to-physics ratio")
                finite_vector(row["action"], 14)
                last = row
    require(last is not None and actions == result["policy_action_count"] and forwards == result["policy_forwards"] and
            last["success"] is result["success"] and last["task_failed"] is result["task_failed"] and
            last["episode_score"] == result["episode_score"] and last["progress_score"] == result["progress_score"] and
            all(len(values) > 1 or forwards == 1 for values in images.values()), "Stale RGB or missing terminal evidence")
    return {"actions": actions, "forwards": forwards, "physics_ticks": actions * stride,
            "distinct_images": {k: len(v) for k, v in images.items()}, "trace_sha256": sha(path)}


def original_state(native):
    keys = ("left_arm_joint_state", "left_ee_joint_state", "right_arm_joint_state", "right_ee_joint_state")
    reset = native["reset_observation"]
    require(reset["instruction"] == native["instruction"], "Native reset observation has a different instruction")
    return finite_vector(np.concatenate([np.ravel(reset["state"][name]) for name in keys]), 14)


def speed_readback(directory, native, result, *, interaction=None):
    expected = {side: np.asarray(s["drive_properties"]["max_velocity"]) for side, s in native["robots"].items()}
    reported = result["joint_velocity_limits"]
    require(set(reported) == set(expected), "Missing joint velocity limit readback")
    peaks = {side: np.zeros_like(cap) for side, cap in expected.items()}
    exceeded = Counter()
    roots = {s["prim_path"].rstrip("/") + "/": label for label, s in native["objects"].items()
             if s.get("layout_record", {}).get("label")}
    pads = {side: {s["prim_path"].replace("env_.*", "env_0") + "/" + n + "/": n for n in s.get("gripper_finger_links", ())}
            for side, s in native["robots"].items()}
    touching, pinched = Counter(), Counter()
    ticks = 0
    for ticks, row in enumerate(read_array(directory / "steps.json"), 1):
        require(row["step"] == ticks, "Nonconsecutive velocity trace")
        if interaction is not None:
            for side, pairs in row["finger_contacts"].items():
                contacts = defaultdict(set)
                for finger, geom in pairs:
                    pad = next((name for k, name in pads[side].items() if finger.startswith(k)), None)
                    actor = next((name for k, name in roots.items() if geom.startswith(k)), None)
                    if actor and pad:
                        contacts[actor].add(pad)
                touching.update(contacts.keys())
                pinched.update(k for k, fingers in contacts.items() if len(fingers) >= 2)
        for side, cap in expected.items():
            speed = np.abs(finite_vector(row["joint_velocity"][side], len(cap)))
            np.maximum(peaks[side], speed, out=peaks[side])
            exceeded[side] += int(np.any(speed > cap + 1e-4))
    require(ticks == result["steps"] and ticks > 0, "Incomplete motion trace for the velocity check")
    for side, cap in expected.items():
        require(np.array_equal(reported[side]["limits"], cap) and np.array_equal(reported[side]["peak_abs"], peaks[side])
                and abs(np.maximum(peaks[side] - cap, 0.).max() - reported[side]["max_excess"]) < 1e-6,
                f"Incorrect velocity limit summary for {side}")
    if interaction is not None:
        interaction.update(named_actor_contact_arm_ticks=dict(touching), two_pad_arm_ticks=dict(pinched),
                           physics_ticks=ticks, native_fingers=all(pads.values()))
    return {side: {"physics_ticks": ticks, "ticks_over_limit": exceeded[side], "max_excess": v["max_excess"]}
            for side, v in reported.items()}


def impact_readback(directory, native, result, *, filename="steps.json"):
    settings = native["contact_monitor_settings"]
    pairs = {tuple(sorted(pair)) for pair in native["contact_pairs"]}
    summary = result["impact_monitor"]
    require(settings["native_ready"] and {tuple(sorted(p)) for p in summary["pairs"]} == pairs,
            "Point-contact sensor inventory differs from the original monitor")
    previous, contact_ticks, peak, ticks = {}, 0, 0., 0
    for ticks, row in enumerate(read_array(directory / filename), 1):
        require(row["step"] == ticks, "Nonconsecutive point-contact samples")
        current = {}
        for event in row["point_contacts"]:
            pair = tuple(sorted(event["pair"]))
            require(pair in pairs and pair not in current and event["step"] == ticks and
                    set(event["states"]) == set(native["contact_velocity_labels"]), "Misbound point-contact sample")
            forces = np.asarray(event["forces"])
            positions = np.asarray(event["positions"])
            require(0 < len(forces) <= settings["max_contact_count"] and forces.shape == (len(positions),) and
                    positions.shape == (len(forces), 3) and np.isfinite(forces).all() and np.all(forces != 0) and
                    np.isfinite(positions).all(), "Invalid measured contact force or position")
            for label, state in event["states"].items():
                for key in ("pos", "quat", "lin", "ang", "com_local"):
                    finite_vector(state[key], 4 if key == "quat" else 3)
                require(np.allclose(state["com_local"], native["objects"][label]["rigid_state"]["com"]),
                        "Contact point velocity uses a different center of mass")
            require((event["prev_positions"], event["prev_forces"]) == previous.get(pair, ([], [])),
                    "Contact onset does not use the immediately preceding physics step")
            current[pair] = event["positions"], event["forces"]
            peak = max(peak, float(abs(forces).max()))
        contact_ticks += bool(current)
        previous = current
    require(ticks == result["steps"] == summary["ticks"] and contact_ticks == summary["contact_ticks"] and
            peak == summary["peak_normal_force_n"], "Point-contact summary differs from the physics trace")
    return {"physics_ticks": ticks, "contact_ticks": contact_ticks, "peak_normal_force_n": peak,
            "trace_sha256": sha(directory / filename)}


def support_readback(directory, native):
    record = native["support_queue"]
    path = directory / "support-initial-queue.npz"
    require(record["schema"] == "mxf.robodojo.support-queue.v1" and
            (record["task"], record["eval_seed"], record["original_env_seed"], record["layout_sha256"]) ==
            (native["task"], native["seed"], native["layout"], native["layout_sha256"]) and
            record["sha256"] == sha(path), "Different original support trajectory or layout")
    robot = native["robots"][record["arm"]]
    widths = {"arm": len(robot["arm_indices"]), "gripper": len(robot["gripper_indices"])}
    require(widths == record["widths"] and robot["type"] != "target", "Wrong support arm dimension")
    n = record["ticks"]
    with np.load(path, allow_pickle=False) as arrays:
        require(set(arrays.files) == {f"{r}_{c}" for r in widths for c in ("position", "velocity")} and
                all(a.shape == (n, widths[k.split("_")[0]]) and np.isfinite(a).all() for k, a in arrays.items()),
                "Invalid original support arm commands")
        extent = float(np.ptp(arrays["arm_position"], axis=0).max()) if n else 0.
    receipt = {"arm": record["arm"], "queued_physics_ticks": n, "joint_dimensions": widths, "sha256": sha(path),
               "queries_at_reset": record["queries_after"] - record["queries_before"], "max_joint_range_rad": extent}
    if "support_move_bank" in native:
        from mxf.benchmarks.robodojo.support import MoveBank
        bank = MoveBank(directory, native)
        with np.load(bank.path, allow_pickle=False) as arrays:
            keys = {f"{move}_{role}_{c}" for move in bank.sizes for role in widths for c in ("position", "velocity")}
            require(set(arrays.files) == keys, "Incomplete original board trajectories")
            for move, ticks in bank.sizes.items():
                for role in widths:
                    for channel in ("position", "velocity"):
                        a = arrays[f"{move}_{role}_{channel}"]
                        require(ticks > 0 and a.shape == (ticks, widths[role]) and np.isfinite(a).all(), "Invalid board move")
        receipt["reactive_moves"] = {"branches": len(bank.sizes), "physics_ticks": sum(bank.sizes.values()),
                                     "sha256": native["support_move_bank"]["sha256"]}
        if "board_hook_sha256" in native:
            file = directory / "support-board-differential.json"
            proof = load(file)
            require(sha(file) == native["board_hook_sha256"] and proof["bank_sha256"] == receipt["reactive_moves"]["sha256"] and
                    (proof["task"], proof["seed"], proof["layout_sha256"]) == (native["task"], native["seed"], native["layout_sha256"]),
                    "Board differential used a different layout or opponent")
            cases = ["empty", "player_placed", "opponent_missed", "empty", "player_placed", "opponent_placed"]
            require([r["case"] for r in proof["cases"]] == cases, "Missing original opponent cases")
            moves = []
            for row in proof["cases"]:
                signal, name = row["native"], row["case"]
                move = signal["support_move"]
                require(signal == row["adapter"] and bool(move) == (name == "player_placed") and
                        (not move or move in bank.sizes and move.startswith("p0_") and move != "p0_c0") and
                        signal["support_stability"] == {"checked": name.startswith("opponent_"), "candidate_unstable": name == "opponent_missed"}
                        and all(finite_vector(v, 7).size == 7 for v in row["poses_wxyz"].values()), "Changed original opponent decision")
                if move:
                    moves.append(move)
            require(moves[0] == moves[1], "The original opponent did not reproduce its seeded move")
            receipt["reactive_moves"].update(same_state_cases=cases, selected_move=moves[0])
    if "support_stability_sha256" in native:
        file = directory / "support-stability-differential.json"
        proof = load(file)
        require(sha(file) == native["support_stability_sha256"] and
                (proof["task"], proof["seed"], proof["layout_sha256"], proof["hook_source_sha256"]) ==
                (native["task"], native["seed"], native["layout_sha256"], record["original_hook_source_sha256"]),
                "Support stability fixtures belong to a different task or source")
        cases = [("queue_pending", False, False), ("valid_end", True, False), ("invalid_end", True, True)]
        require(len(proof["cases"]) == len(cases), "Incomplete support stability fixtures")
        for row, (name, checked, unstable) in zip(proof["cases"], cases, strict=True):
            require(row["case"] == name and row["native"] == row["adapter"] == {"checked": checked, "candidate_unstable": unstable}
                    and row["positions_wxyz"] and all(finite_vector(v, 7).size == 7 for v in row["positions_wxyz"].values()),
                    "Incorrect original support exclusion outcome or object pose")
        receipt["stability_fixtures"] = {name: {"checked": c, "candidate_unstable": u} for name, c, u in cases}
    return receipt


def support_control_readback(scene, directory, native, expected_ticks):
    """Rebuild both controllers' requested joint/velocity/limited gripper targets from the native queue."""
    record = native["support_queue"]
    support_readback(scene, native)
    side, count = record["arm"], record["ticks"]
    robot = native["robots"][side]
    arm, fingers = robot["arm_indices"], robot["gripper_indices"]
    delta = .2 * (robot["gripper_scale"][1] - robot["gripper_scale"][0])
    multiplier, bias = robot["gripper_mimic"]
    gain = np.asarray(robot["drive_properties"]["kd"])[arm] / np.asarray(robot["drive_properties"]["kp"])[arm]
    initial = record["initial_commands"]
    stride = round(1 / (native["control_hz"] * native["dt"]))
    target_result = load(directory / "result.json")
    minimum_substeps = target_result.get("support_gripper_min_substeps", target_result.get("support_gripper_substeps"))
    # Archived previews waited one policy action before issuing a fixed queue.
    target_delay = target_result.get("first_support_command_tick", stride + 1) - 1
    require(target_delay in (0, stride), "Unknown support dispatch boundary")
    raw = scene / "support-native-prefix.json"
    native_ticks = 0
    completion = {}
    native_samples, geometry = {}, {}
    bank = None
    moves = {}
    if "support_move_bank" in native:
        from mxf.benchmarks.robodojo.support import MoveBank
        bank = MoveBank(scene, native)
        if "control_probe" in target_result:
            decisions = target_result["control_probe"]["steps"]
        else:
            with (directory / "policy-steps.jsonl").open() as trace:
                decisions = [row for line in trace if (row := json.loads(line)).get("type") == "action"]
        require(len(decisions) * stride == expected_ticks, "Missing original opponent decision boundary")
        moves = {stride * i + 1: row["support_move"] for i, row in enumerate(decisions, 1) if row.get("support_move") is not None}
        require(len(moves) <= 4 and all(move in bank.sizes and move.startswith(f"p{i}_") for i, move in enumerate(moves.values())),
                "Out-of-order opponent moves")
    with np.load(scene / "support-initial-queue.npz", allow_pickle=False) as packet:
        positions, velocities, opening = packet["arm_position"], packet["arm_velocity"], packet["gripper_position"]
        grip_velocity = packet["gripper_velocity"]

    def verify(rows, target, start):
        last_gripper = np.asarray(initial["gripper"]["position"])
        ticks = 0
        active, total = None, count
        pos, vel, openings, grip_vel = positions, velocities, opening, grip_velocity
        for ticks, row in enumerate(rows, 1):
            if bank is not None and ticks in moves:
                require(active is None or ticks - 1 >= start + total, "Opponent discarded active commands")
                active, start = moves[ticks], ticks - 1
                pos, vel = bank.read(active, "arm")
                openings, grip_vel = bank.read(active, "gripper")
                total = bank.sizes[active]
            queried = ticks > start if bank is None else active is not None
            consumed = min(max(0, ticks - start), total) if queried else 0
            issued = queried and start < ticks <= start + total
            q = pos[consumed - 1] if consumed else initial["arm"]["position"]
            v = vel[consumed - 1] if consumed else initial["arm"]["velocity"]
            grip = openings[consumed - 1] if issued else last_gripper
            proof = row["support"] if target else row
            measured = proof["measured_primary_before"]
            if record["control_keys"]["gripper"].endswith("ee_joint_state"):
                limited = measured + np.clip(grip[0] - measured, -delta, delta)
                last_gripper = [limited, limited * multiplier + bias]
            else:
                last_gripper = grip
            targets = np.asarray(row["joint_targets"][side] if target else row["position"])
            require(np.allclose(targets[arm], q, atol=2e-6, rtol=0) and
                    np.allclose(targets[fingers], last_gripper, atol=2e-6, rtol=0),
                    "Support trajectory positions or source gripper clamp differ")
            if target:
                expected = targets.copy()
                expected[arm] += gain * v
                require(row["step"] == ticks and proof["consumed"] == consumed and proof["queried"] == queried
                        and proof.get("move") == active and proof["remaining"] == (total - consumed if queried else 0) and
                        np.allclose(proof["drive_commands"], expected, atol=2e-6, rtol=0), "Incorrect support PD drive commands")
                if minimum_substeps is not None:
                    drive = proof["finger_drive"]
                    n = drive["substeps"]
                    require(type(n) is int and n >= minimum_substeps and (n & (n - 1)) == 0,
                            "Invalid support gripper integration interval")
                    v_ref = grip_vel[consumed - 1] if consumed else initial["gripper"]["velocity"]
                    q_meas = finite_vector(drive["position"], len(fingers))
                    v_meas = finite_vector(drive["velocity"], len(fingers))
                    kp, kd, cap = (np.asarray(robot["drive_properties"][k])[fingers] for k in ("kp", "kd", "max_force"))
                    force = np.clip(kp * (targets[fingers] - q_meas) + kd * (v_ref - v_meas), -cap, cap)
                    require(np.all(np.abs(v_meas) <= np.asarray(robot["drive_properties"]["max_velocity"])[fingers] + 1e-6)
                            and np.allclose(drive["target_velocity"], v_ref, atol=2e-6, rtol=0)
                            and np.allclose(finite_vector(drive["force_n"], len(fingers)), force, atol=2e-5, rtol=2e-6),
                            "Support finger motor forces differ from the original force-limited PD commands")
                if ticks in native_samples and "eef_wxyz" in proof:
                    measured = native_samples[ticks]
                    q_actual = finite_vector(row["joint_position"][side], len(robot["joint_names"]))
                    eef = finite_vector(proof["eef_wxyz"], 7)
                    q_native = finite_vector(measured["joint_position"], len(q_actual))
                    end_native = finite_vector(measured["eef"], 7)
                    xyz = float(np.linalg.norm(eef[:3] - end_native[:3]))
                    geometry["max_eef_distance_m"] = max(geometry.get("max_eef_distance_m", 0.), xyz)
                    arm_error = float(np.abs(q_actual[arm] - q_native[arm]).max())
                    geometry["max_arm_joint_error_rad"] = max(geometry.get("max_arm_joint_error_rad", 0.), arm_error)
                    if xyz > .01:
                        geometry.setdefault("first_eef_over_1cm_tick", ticks)
                    peaks = geometry.setdefault("peak_object_lift_m", {})
                    for label, pose in measured["objects"].items():
                        reset_z = native["objects"][label]["position"][2]
                        obj = peaks.setdefault(label, {"native": 0., "motrixsim": 0.})
                        obj["native"] = max(obj["native"], float(finite_vector(pose, 7)[2] - reset_z))
                        obj["motrixsim"] = max(obj["motrixsim"], float(finite_vector(row["bowls"][label], 7)[2] - reset_z))
            else:
                require(row["tick"] == ticks and row["support_command"] == issued and
                        np.allclose(np.asarray(row["velocity"])[arm], v, atol=2e-6, rtol=0), "Native support velocity differs")
        return ticks

    if native.get("support_prefix_sha256"):
        prefix = load(raw)
        require(sha(raw) == native["support_prefix_sha256"] and prefix["queue_sha256"] == record["sha256"] and
                prefix["task"] == native["task"] and prefix["layout_sha256"] == native["layout_sha256"] and
                prefix["physics_ticks_per_action"] == stride, "Different original support prefix")
        native_delay = prefix.get("first_command_tick", stride + 1) - 1
        require(native_delay in (0, stride), "Unknown native support dispatch boundary")
        require(native_delay == target_delay, "The fixed trajectory starts on different physics ticks")
        native_ticks = verify(prefix["steps"], False, native_delay)
        native_samples.update({r["tick"]: r["measured"] for r in prefix["steps"] if "measured" in r})
        if prefix.get("mode") == "complete_support_trajectory":
            require(native_ticks == native_delay + stride * ((count + stride - 1) // stride) and prefix["original_stability"]["checked"] is True
                    and type(prefix["original_stability"]["candidate_unstable"]) is bool, "Incomplete original support trajectory")
            completion = {"original_stability": prefix["original_stability"]}
        else:
            require(native_ticks == 2 * stride, "Incomplete native support trajectory prefix")
    ticks = verify(read_array(directory / "steps.json"), True, target_delay)
    if geometry:
        completion["measured_trajectory"] = geometry
    require(ticks == expected_ticks and ticks > 0, "Incomplete MotrixSim support trajectory")
    if bank is not None:
        completion.update(issued_moves=list(moves.values()), enabled_moves=len(bank.sizes))
        count = sum(bank.sizes[k] for k in moves.values())
        consumed = sum(min(max(0, ticks - start + 1), bank.sizes[k]) for start, k in moves.items())
    else:
        consumed = min(max(0, ticks - target_delay), count)
    return {"native_drive_ticks": native_ticks, "target_drive_ticks": ticks, "queue_ticks": count,
            "consumed_ticks": consumed, "queue_sha256": record["sha256"],
            "target_trace_sha256": sha(directory / "steps.json"), **completion}


def particle_readback(directory, native, target):
    report = native["particle_states"]
    file = directory / "particle-states.npz"
    require(sha(file) == report["sha256"] and report["physics_ticks"] == 200, "Different native particle capture")
    measured = {}
    with np.load(file, allow_pickle=False) as arrays:
        require(len(arrays.files) == 2 * len(report["samples"]), "Particle array inventory differs")
        for label, spec in report["samples"].items():
            index = spec["array_index"]
            before, after = arrays[f"before_{index}"], arrays[f"after_{index}"]
            require(before.shape == (spec["before_points"], 3) and after.shape == (spec["after_points"], 3) and
                    min(len(before), len(after)) > 0 and np.isfinite(before).all() and np.isfinite(after).all(),
                    f"Missing native particle positions for {label}")
            measured[label] = {k: spec[k] for k in ("category", "prim", "before_points", "after_points")}
            if before.shape == after.shape:
                shift = np.asarray(after, dtype=float) - before
                measured[label]["rms_displacement_m"] = float(np.sqrt(np.mean(np.sum(shift**2, axis=1))))
                measured[label]["max_relative_change_m"] = float(np.max(np.linalg.norm(shift - shift.mean(axis=0), axis=1)))
    require(set(target["particle_state_interfaces"]) == {"SceneData", "SceneModel", "World", "query"} and
            all(n > 0 for n in target["runtime_dof_counts"].values()), "Missing target runtime inventory")
    return {"physics_ticks": report["physics_ticks"], "native_points": measured, "sha256": report["sha256"],
            "target_interfaces": target["particle_state_interfaces"], "target_dofs": target["runtime_dof_counts"]}


def placement_readback(directory, native, steps, stride):
    settings = native["placement_monitor"]
    supports = settings["supports"]
    fingers = {(v["robot"], v["finger"]) for v in settings["actors"] if "finger" in v}
    windows = iter(steps)
    total, held_windows, supported_windows, ticks = 0, 0, 0, 0
    for ticks, row in enumerate(read_array(directory / "steps.json"), 1):
        require(row["step"] == ticks, "Missing placement physics tick")
        if (ticks - 1) % stride == 0:
            held, points = set(), {name: [] for name in supports}
        pads = defaultdict(set)
        for event in row["placement_contacts"]:
            item, other = event["item"], event["other"]
            require(item in supports and np.isfinite(event["impulse_ns"]) and
                    event["impulse_ns"] >= settings["min_impulse_ns"], "Invalid placement point impulse")
            finite_vector(event["position"], 3)
            total += 1
            if isinstance(other, list):
                require(tuple(other) in fingers, "Placement contact uses an unbound finger")
                pads[item, other[0]].add(other[1])
            else:
                require(other == supports[item], "Placement contact uses a different support")
                points[item].append(event["position"])
        held.update(item for (item, _), f in pads.items() if len(f) >= 2)
        if ticks % stride == 0:
            window = next(windows, {})
            require(window.get("placement") == {"held": sorted(held), "support_points": points},
                    "Placement scorer used a different action window or point set")
            held_windows += bool(held)
            supported_windows += any(points.values())
    require(ticks and ticks % stride == 0 and next(windows, None) is None, "Incomplete placement windows")
    return {"physics_ticks": ticks, "accepted_contact_points": total, "windows_with_pinch": held_windows,
            "windows_with_support": supported_windows, "min_impulse_ns": settings["min_impulse_ns"]}


def preview_control_readback(directory, native, result):
    probe = result["control_probe"]
    if probe["status"] != "executed":
        return {k: probe[k] for k in ("status", "reason", "error") if k in probe}
    stride = round(1 / (native["dt"] * native["control_hz"]))
    steps = probe["steps"]
    support = native.get("support_queue", {})
    delay = result.get("first_support_command_tick", stride + 1) - 1
    limit = (delay + support["ticks"] + stride - 1) // stride if support.get("ticks") else 2
    if "board_reply" in probe:
        decisions = [(i, r["support_move"]) for i, r in enumerate(steps, 1) if r.get("support_move")]
        require(len(decisions) == 1 and decisions[0][1] == probe["board_reply"]["expected_move"]
                and steps[-1]["support_stability"] == {"checked": True, "candidate_unstable": False},
                "Missing or rejected physical board reply")
        issued, move = decisions[0]
        count = native["support_move_bank"]["physics_ticks"][move]
        limit = issued + (count + stride - 1) // stride
    require(stride == probe["physics_ticks_per_action"] and 1 <= len(steps) <= limit and
            np.allclose(original_state(native), finite_vector(probe["initial"], 14), rtol=0, atol=1e-5),
            "Incorrect original observation or action interval in the short control probe")
    tick = 0
    for tick, row in enumerate(read_array(directory / "steps.json"), start=1):
        require(tick == row["step"] and tick <= len(steps) * stride, "Invalid short-control physics trace")
        if tick % stride == 0:
            step = steps[tick // stride - 1]
            finite_vector(step["action"], 14)
            observed = finite_vector(step["state"], 14)
            for side, offset in (("left_arm", 0), ("right_arm", 7)):
                joints = np.array(row["joint_position"][side])[native["robots"][side]["arm_indices"]]
                require(np.allclose(observed[offset:offset+6], joints, rtol=0, atol=1e-6), "Short-control state is not measured")
            require(step["physics_step"] == tick and type(step["success"]) is bool and type(step["task_failed"]) is bool
                    and np.isfinite(step["episode_score"]), "Invalid original reward response")
            if "support_stability" in step:
                state = step["support_stability"]
                require(type(state["candidate_unstable"]) is bool and type(state["checked"]) is bool and
                        ("support_move_bank" in native or state["checked"] == (tick - delay >= support["ticks"])) and
                        (not state["candidate_unstable"] or state["checked"]), "Incorrect original support check boundary")
    archived_prefix = "first_support_command_tick" not in result and len(steps) == 2
    require(tick == stride * len(steps) == result["steps"] and
            (len(steps) == limit or archived_prefix or steps[-1]["success"] or steps[-1]["task_failed"]), "Truncated short-control trace")
    placement = {"placement_readback": placement_readback(directory, native, steps, stride)} if "placement_monitor" in native else {}
    return {"status": "executed", "actions": len(steps), "physics_ticks": tick, "trace_sha256": sha(directory / "steps.json"),
            **({"support_stability": steps[-1]["support_stability"]} if "support_stability" in steps[-1] else {}), **placement}


def board_reply_readback(scene, directory, native):
    result = load(directory / "result.json")
    probe = preview_control_readback(directory, native, result)
    require(probe["status"] == "executed" and "board_reply" in result["control_probe"],
            f"Physical board reply failed: {probe}")
    speeds = speed_readback(directory, native, result)
    require(validate_velocity_stops(native, result) and not any(s["ticks_over_limit"] for s in speeds.values()),
            "Physical board reply exceeded or lost a native joint velocity limit")
    return {"board_reply": probe, "support": support_control_readback(scene, directory, native, result["steps"]),
            "joint_velocity_limits": speeds}


def policy_state_readback(directory, native, source):
    with (directory / "policy-steps.jsonl").open() as stream:
        forwards = {r["control_step"]: r for line in stream if (r := json.loads(line))["type"] == "forward"}
    sides = ("left_arm", "right_arm")
    original = original_state(native)
    require(np.allclose(original, forwards[0]["state"], rtol=0, atol=1e-5), "Policy input differs from native reset observation")
    config = yaml.safe_load((source / "Assets/Robots/x5/robot_config.yml").read_text())
    low, high = config["gripper_scale"]
    sign = config["gripper_move"]["sign"]
    stride = round(1 / (native["dt"] * native["control_hz"]))
    pending = {s * stride: r for s, r in forwards.items() if s}
    deviation = float(np.max(np.abs(original - forwards[0]["state"])))
    for tick, row in enumerate(read_array(directory / "steps.json"), 1):
        require(row["step"] == tick, "Nonconsecutive RoboDojo physics steps")
        frame = pending.pop(tick, None)
        if frame is None:
            continue
        expected = []
        for side in sides:
            robot = native["robots"][side]
            positions = np.array(row["joint_position"][side])[robot["arm_indices"]]
            primary = row["joint_targets"][side][robot["gripper_indices"][0]]
            opening = (primary - low if sign == 1 else high - primary) / (high - low)
            expected.extend([*positions, opening])
        error = float(np.max(np.abs(np.array(expected) - frame["state"])))
        require(np.isfinite(error) and error <= 1e-5, f"Policy input differs from measured robot state at tick {tick}")
        deviation = max(deviation, error)
    require(not pending, "Missing physical measurements for policy observations")
    return {"measured_forwards": len(forwards), "max_state_error": deviation, "first_images": forwards[0]["images"],
            "physics_sha256": sha(directory / "steps.json")}


def camera_readback(scene_dir, directory, native, cameras, first_images=None):
    names = {"cam_head", "cam_left_wrist", "cam_right_wrist"}
    source = native["reset_observation"]["cameras"]
    require(set(source) == set(cameras) == names, "Incomplete dual-arm camera inventory")
    measured = {}
    for name in sorted(names):
        a, b = source[name], cameras[name]
        require(a["size"] == b["size"], f"Resolution differs for {name}")
        for parent, spec in ((scene_dir, a), (directory, b)):
            require(spec["path"] == name + ".png", "Invalid image path")
            with Image.open(parent / spec["path"]) as image:
                pixels = np.asarray(image)
                require(image.mode == "RGB" and list(image.size) == spec["size"] and
                        pixels.reshape(-1, 3).std(axis=0).max() > 1 and
                        hashlib.sha256(pixels.tobytes()).hexdigest() == spec["pixel_sha256"], f"Invalid pixels for {name}")
        if first_images is not None:
            require(first_images[name] == b["pixel_sha256"], f"Different first policy image for {name}")
        w, h = b["size"]
        f = h / (2 * np.tan(np.deg2rad(b["motrixsim_fovy_deg"]) / 2))
        k = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]])
        original, imported = finite_vector(a["world_pose_wxyz"], 7), finite_vector(b["motrixsim_world_pose_xyzw"], 7)
        pos = float(np.linalg.norm(original[:3] - imported[:3]))
        dot = abs(float(original[[4, 5, 6, 3]] @ imported[3:]))
        proj = np.asarray(a["render_projection"])
        require(proj.shape == (4, 4) and np.isfinite(proj).all() and abs(proj[2, 3]) > .99,
                f"Invalid native render projection for {name}")
        native_k = np.array([[abs(proj[0, 0]) * w / 2, 0, (1 - proj[2, 0]) * w / 2],
                             [0, abs(proj[1, 1]) * h / 2, (1 + proj[2, 1]) * h / 2], [0, 0, 1]])
        focus = float(np.max(np.abs(k - native_k)))
        require(pos <= 1e-4 and abs(1 - dot) <= 1e-5 and focus <= .01, f"Camera calibration differs at {name}: {pos}, {dot}, {focus}")
        measured[name] = {"position_m": pos, "rotation_dot": dot, "intrinsic_error_px": focus,
                          "native_pixels_sha256": a["pixel_sha256"], "target_pixels_sha256": b["pixel_sha256"]}
    return measured


def rigid_reset_readback(native, result):
    source = {k: v for k, v in native["objects"].items() if v["category"] == "Rigid"}
    target = result["rigid_reset"]
    require(set(target) == set(source), "Incomplete rigid body reset inventory")
    measured = {}
    for label, spec in source.items():
        initial, actual = spec["rigid_state"], target[label]
        imported = finite_vector(actual["pose_xyzw"], 7)
        pos = float(np.linalg.norm(imported[:3] - spec["position"]))
        dot = abs(float(imported[3:] @ np.array(spec["quaternion_wxyz"])[[1, 2, 3, 0]]))
        vel = float(np.linalg.norm(np.array(initial["com_linear_velocity"]) - actual["com_linear_velocity"]))
        omega = float(np.linalg.norm(np.array(initial["angular_velocity"]) - actual["angular_velocity"]))
        require(pos <= 1e-5 and abs(1 - dot) <= 1e-5 and vel <= 1e-5 and omega <= 1e-5, f"Rigid reset differs for {label}")
        measured[label] = {"position_m": pos, "rotation_dot": dot, "com_velocity_m_s": vel, "angular_velocity_rad_s": omega,
                           "native_mass_kg": initial["mass"], "target_root_mass_kg": actual["root_mass"]}
    return measured


def fixed_frame_readback(native, result):
    source = {k: v for k, v in native["objects"].items() if v["category"] == "Geometry"}
    frames = result["fixed_object_frames"]
    require(set(frames) == set(source), "Incomplete fixed object inventory")
    measured = {}
    for name, actual in frames.items():
        pose = finite_vector(actual["pose_wxyz"], 7)
        spec = source[name]
        distance = float(np.linalg.norm(pose[:3] - spec["position"]))
        dot = abs(float(pose[3:] @ spec["quaternion_wxyz"]))
        require(actual["anchors"] and actual["max_anchor_disagreement"] <= 1e-4 and
                distance <= 1e-4 and abs(1 - dot) <= 1e-5, f"Native and imported fixed object frames differ for {name}")
        measured[name] = {"position_m": distance, "rotation_dot": dot, "anchors": len(actual["anchors"])}
    return measured


def importer_notes(path):
    shaders, hulls, modes = {}, {}, defaultdict(set)
    with path.open(errors="replace") as stream:
        for line in stream:
            match = re.match(r"\s*- unsupported shader id (.+?)=(\d+)\s*$", line)
            if match:
                shaders[match[1]] = int(match[2])
            if "mesh cooking fallback summary:" in line:
                hulls.update({name: int(n) for name, n in re.findall(r"(\w+)=(\d+) \(e\.g\.", line)})
            match = re.search(r"physxMaterial:(\w+CombineMode) is authored but ignored in .*?#([^,]+),", line)
            if match:
                modes[match[1]].add(match[2])
    return {"unhandled_shaders": shaders, "collision_cooking_fallbacks": hulls,
            "authored_combine_modes_ignored": {k: len(v) for k, v in modes.items()}, "log_sha256": sha(path)}


def material_readback(native, result):
    expected = native["gltf_linear_colors"]
    imported = result["gltf_materials"]
    require(imported["schema"] == "mxf.robodojo.gltf-materials.v1", "Unknown glTF material receipt")
    seen = {}
    textures = 0
    unverified = set()
    for record in imported["materials"].values():
        actual = finite_vector(record["imported_linear_rgba"], 4)
        for path in record["prims"]:
            require(path in expected and np.allclose(finite_vector(expected[path], 4), actual, rtol=1e-5, atol=1e-6),
                    f"Imported base color differs from the Isaac stage at {path}")
            seen[path] = True
        textures += len(record["textures"])
        unverified.update(record["unverified_inputs"])
    require(set(seen) == set(expected), "Missing original glTF materials: " + str(sorted(set(expected) - set(seen))[:8]))
    camera = {}
    if "camera_mdl_sources" in native:
        from mxf.benchmarks.robodojo.mdl import BASE, FILES
        assigned, bound = {}, 0
        for record in imported.get("camera_mdls", {}).values():
            key = record["uri"].removeprefix(BASE)
            require(record["uri"] == BASE + key and FILES.get(key) == record["sha256"], "Different original camera MDL")
            for path in record["prims"]:
                require(native["camera_mdl_sources"].get(path) == record["uri"], "Different USD camera material assignment")
                assigned[path] = record["uri"]
            for item in record["textures"].values():
                require(FILES.get(item["file"]) == item["sha256"], "Different original camera texture")
                bound += 1
        missing = sorted(set(native["camera_mdl_sources"]) - set(assigned))
        camera = {"original_camera_mdls": len(assigned), "original_camera_textures": bound, "unverified_camera_mdls": missing}
    ground = {}
    if "ground_mdl_sources" in native:
        from mxf.benchmarks.robodojo.mdl import GROUND_BAKE, GROUND_ROLES, GROUND_SOURCE
        assigned = {}
        for record in imported.get("ground_mdls", {}).values():
            require(record["source_sha256"] == GROUND_SOURCE and record["bake_sha256"] == GROUND_BAKE and
                    set(record["textures"]) == set(GROUND_ROLES.values()), "Different compiled ground MDL inputs")
            for path in record["prims"]:
                require(native["ground_mdl_sources"].get(path) == GROUND_SOURCE, "Different USD ground material assignment")
                assigned[path] = record["bake_sha256"]
                unverified.update(path + "/" + channel for channel in record["unmapped_channels"])
        unverified.update(set(native["ground_mdl_sources"]) - set(assigned))
        ground = {"baked_ground_materials": len(assigned)}
    guides = {}
    if "inherited_guide_paths" in native:
        target = imported.get("guide_visibility", {})
        hidden = target.get("hidden_geometry", {})
        require(target.get("schema") == "mxf.robodojo.inherited-guide-visibility.v1"
                and set(hidden) == set(native["inherited_guide_paths"])
                and all(path.startswith("/") for path in hidden), "Different inherited guide visibility in the target scene")
        guides = {"inherited_guides_verified": True, "inherited_guide_count": len(hidden),
                  "hidden_geometry_count": sum(map(len, hidden.values()))}
    return {"source_materials": len(expected), "imported_materials": len(imported["materials"]),
            "checked_texture_bindings": textures, "unverified_shader_inputs": sorted(unverified), **camera, **ground, **guides}


def control_rules_readback(directory, native):
    path = directory / "native-control-differential.json"
    require(sha(path) == native["control_rule_trace_sha256"], "Modified original control-rule trace")
    proof = load(path)
    stride = round(1 / (native["control_hz"] * native["dt"]))
    require(proof["schema"] == "mxf.robodojo.native-control-rules.v1" and
            (proof["task"], proof["eval_seed"], proof["layout_sha256"], proof["physics_ticks_per_action"]) ==
            (native["task"], native["seed"], native["layout_sha256"], stride), "Different original control-rule case")
    require(digest(proof["source_sha256"]), "Missing original task source digest in the control differential")
    binding = {"source_sha256": proof["source_sha256"], "trace_sha256": sha(path)}
    if proof["status"] == "failed":
        return {"status": "failed", "error": proof["error"], "actions": len(proof["checks"]), **binding}
    checks = proof["checks"]
    require(proof["status"] == "matched" and len(checks) in (1, 2), "Incomplete original control-rule comparison")
    particles = native.get("particle_states", {}).get("samples", {})
    if particles:
        from mxf.benchmarks.robodojo.particles import score_predicates
        rules = score_predicates(native["reward_rules"])
        file = directory / "native-control-particles.npz"
        require(sha(file) == proof["world_points_sha256"], "Modified particle-rule state")
        with np.load(file, allow_pickle=False) as packet:
            used = set()
            for i, row in enumerate(checks, 1):
                points = row["state"]["particles"]
                require(points.keys() == particles.keys(), "Missing particle object in score comparison")
                queries = row["state"]["particle_predicates"]
                require(rules and [[q["name"], q["args"]] for q in queries] == rules and
                        all(q["native"] == q["adapter"] and q["native"] in (0., 1.) for q in queries),
                        "Different original particle predicate results or selection")
                for label, spec in particles.items():
                    key = f"action_{i}_sample_{spec['array_index']}"
                    cloud = packet[key]
                    require(points[label]["world_points_array"] == key and cloud.shape == (spec["after_points"], 3)
                            and np.isfinite(cloud).all(), f"Invalid particle array for {label}")
                    if spec["category"] == "Garment":
                        finite_vector(points[label]["root_pose_wxyz"], 7)
                        if "score_from_local" in points[label]:
                            basis = np.asarray(points[label]["score_from_local"])
                            matrix = np.asarray(spec["world_from_local"])
                            local = (cloud - matrix[3, :3]) @ np.linalg.inv(matrix[:3, :3])
                            require(basis.shape == (4, 3) and np.isfinite(basis).all() and
                                    np.isclose(np.linalg.norm(cloud - (local @ basis[:3] + basis[3]), axis=1).max(),
                                               points[label]["mesh_to_scoring_frame_max_m"], atol=2e-5),
                                    "Different garment physics-to-scoring frame")
                    used.add(key)
            require(set(packet.files) == used, "Different particle-rule sample inventory")
        binding["world_points_sha256"] = proof["world_points_sha256"]
        binding["particle_predicates_per_action"] = len(rules)
    for i, row in enumerate(checks, 1):
        require(row["tick"] == i * stride and row["action"] == i and row["native"] == row["adapter"] and
                set(row["state"]["objects"]) == set(native["objects"]), "Missing native state or scoring comparison")
        for side, spec in native["robots"].items():
            finite_vector(row["joint_targets"][side], len(spec["joint_names"]))
            finite_vector(row["joint_position"][side], len(spec["joint_names"]))
        for pose in row["state"]["objects"].values():
            finite_vector(pose, 7)
    require(len(checks) == 2 or checks[-1]["native"]["success"] or checks[-1]["native"]["task_failed"],
            "Missing second original control interval")
    return {"status": "matched", "actions": len(checks), "physics_ticks": checks[-1]["tick"],
            "scores": [r["native"] for r in checks], **binding}


def matches_recorded_fields(measured, saved):
    if isinstance(saved, dict):
        return isinstance(measured, dict) and all(k in measured and matches_recorded_fields(measured[k], v)
                                                  for k, v in saved.items())
    return measured == saved


def differential(diff, source, task, seed, fingerprint):
    rule = load(diff)
    require(rule["source_revision"] == SOURCE and rule["source_sha256"] == sha(source / f"task/RoboDojo/tasks/{task}.py")
            and (rule["configuration"], rule["eval_seed"], rule["layout_sha256"]) == (task, seed, fingerprint)
            and rule["driver"] == "isaac_native_state_and_motrix_state_adapter", "Different differential source or scene")
    checks = [item["case"] for item in rule["checks"]]
    require(len(checks) == len(set(checks)) and {"negative", "fresh_episode"} <= set(checks) and
            ("complete" in checks or "complete_after_three_contacts" in checks) and
            all(c["native"] == c["adapter"] for c in rule["checks"]) and
            any(c["native"]["success"] for c in rule["checks"]) and any(not c["native"]["success"] for c in rule["checks"]),
            "Incomplete native scoring differential")
    if task == "play_Xylophone":
        expected = ["negative", "wrong_key", "force_threshold", "below_speed", "held_contact"]
        for i in range(7):
            expected.extend((f"strike_{i}", f"lift_{i}"))
        require(checks == [*expected, "complete", "fresh_episode"] and
                [r["remaining_stages"] for r in rule["checks"]] == [15] * 5 + list(range(14, -1, -1)) + [15],
                "Incorrect impact, lift or reset sequence")
    if task in ("general_pickup", "match_and_pick_from_conveyor", "pick_from_conveyor_by_image"):
        if task != "pick_from_conveyor_by_image":
            violation = "distractor_lifted" if task == "general_pickup" else "first_matching_object_lifted"
            names = ["negative", "target_below_10cm", "distractor_below_5cm", "complete", "fresh_episode",
                     violation, "violation_after_putting_it_back"]
            failures = set(names[-2:])
        else:
            names = ["negative", "only_basket_lifted", "outside_basket", "below_bottom", "above_bottom_range",
                     "complete", "fresh_episode"]
            failures = set()
        require(checks == names and all(row["native"]["success"] is (row["case"] == "complete") and
                row["native"]["task_failed"] is (row["case"] in failures) for row in rule["checks"]),
                "Different original pickup predicates, threshold history or reset")
        for row in rule["checks"]:
            for pose in row["poses"].values():
                finite_vector(pose, 7)
    if task in ("hang_mugs", "hang_mugs_random"):
        names = ["negative", "close_but_axes_match_only_a_different_support", "angle_outside", "distance_outside",
                 "angle_inside", "distance_inside", "opposite_x_allowed", "complete", "fresh_episode"]
        require(checks == names and [c["native"]["success"] for c in rule["checks"]] ==
                [False, False, False, False, True, True, True, True, False], "Wrong mug handle/support pairing or boundary")
        for case in rule["checks"]:
            require(set(case["poses"]) == {"mug0", "mug1", "mug2"}, "Missing measured mug pose")
            for pose in case["poses"].values():
                finite_vector(pose, 7)
    if task in ("stack_blocks", "stack_blocks_random", "stack_blocks_by_language", "stack_bowls_random"):
        blocks = task != "stack_bowls_random"
        names = ["negative", "outside_xy_threshold", "inside_xy_threshold", "complete", "fresh_episode"]
        if blocks:
            names += ["below_minimum_height", "reversed_order"]
        partial = 20 if task == "stack_blocks_by_language" else 15
        require(checks == names and [r["native"]["progress_score"] for r in rule["checks"][:5]] == [0, 0, partial, 100, 0]
                and all(r["native"]["success"] == (r["case"] == "complete" or
                         (r["case"] == "reversed_order" and task != "stack_blocks_by_language"))
                        and not r["native"]["task_failed"] for r in rule["checks"]), "Different original stacking score or order")
        labels = [f"block_{i}" if blocks else f"bowl{i}" for i in range(3)]
        for row in rule["checks"]:
            require(set(row["poses"]) == set(labels), "Missing stacking fixture actor")
            positions = [finite_vector(row["poses"][label], 7)[:3] for label in labels]
            if row["case"] in ("inside_xy_threshold", "outside_xy_threshold"):
                sign = 1 if row["case"] == "outside_xy_threshold" else -1
                distance = np.linalg.norm((positions[1] - positions[0])[:2])
                require(np.isclose(distance, row["xy_threshold"] + sign * .001, atol=2e-5, rtol=0),
                        "Measured poses differ from the original stacking threshold fixture")
    return checks


def verify_attempt(manifest_path, source, queues, horizons, scene_directory=None, *, preceding_candidates=None):
    attempt = manifest_path.parent
    manifest = load(manifest_path)
    require(manifest["operation"] == "evaluate" and manifest["benchmark"] == "robodojo", "Incorrect operation")
    result_entry = manifest["runs"][-1]
    result = result_entry["result"]
    task, seed, layout = result["task"], result["seed"], result["layout"]
    require((manifest["task"], manifest["seed"]) == (task, seed), "Wrong selected case")
    for entry in manifest["runs"]:
        file = attempt / entry["path"]
        require(file.resolve().is_relative_to(attempt.resolve()) and sha(file) == entry["sha256"] and
                load(file) == entry["result"], "Benchmark result differs from the manifest")
    scene_directory = scene_directory or attempt / "scene"
    native = load(scene_directory / "native.json")
    if "native_state_sha256" in result:
        require(sha(scene_directory / "native.json") == result["native_state_sha256"] and
                result["native_usd_sha256"] == native["usd_sha256"], "Policy ran on a different native state")
    binding = result_entry["policy_binding"]
    layout_binding = result_entry["layout_binding"]
    queue = queues[task, seed]
    require(0 <= layout < len(queue), "Invalid candidate ordinal")
    number, fingerprint, _ = queue[layout]
    candidate = layout_binding["candidate"]
    require(native["stable"] is True and (native["task"], native["seed"], native["layout"]) == (task, seed, layout)
            and native["source_revision"] == result["source_revision"] == layout_binding["source_revision"] == SOURCE and
            layout_binding["asset_revision"] == ASSETS and layout_binding["xpolicylab_revision"] == XPL and
            layout_binding["inventory_sha256"] == INVENTORY and layout_binding["queue_size"] == len(queue) and
            candidate["filename_suffix"] == number and candidate["layout_id"] == layout and
            native["layout_sha256"] == result["layout_sha256"] == candidate["sha256"] == fingerprint and
            native["usd_sha256"] == sha(scene_directory / "scene.usdc"), "Stale source, scene or candidate binding")
    if preceding_candidates is not None:
        require(preceding_candidates == list(range(layout)), "Missing decisions for preceding ordered candidates")
    elif layout:
        rejected = [load(p) for p in sorted(attempt.parent.glob("attempt-*/candidate-rejected.json")) if p.parent < attempt]
        require([(r["task"], r["seed"], r["layout"]) for r in rejected] == [(task, seed, i) for i in range(layout)],
                "Missing native rejection for an earlier layout candidate")
    if "table_decomposition_sources" in result:
        candidates = result["table_decomposition_sources"]
        require(all(digest(v) for v in candidates.values()) and set(result["convex_table_surfaces"]) == {
            p for p, v in candidates.items() if v == "2c22a794a49ae4e62f0a461f5746e6e2ca834bb7dbaff10a66663c60e748a0fe"
        }, "Incorrect collision cooking for the sampled table mesh")
    else:
        require(bool(result.get("convex_table_surfaces")), "No readback of the table collision fix for this older run")
    require(native["native_horizon"] == horizons[task] and result["instruction"] == native["instruction"] and
            result["scorer"] == "RoboDojo.RewardManager" and
            result.get("gripper_interpolation_origin") == "last_committed" and
            binding["checkpoint_sha256"] == result["policy_identity"] and binding["policy_seed"] == binding["eval_seed"] == seed
            and binding["model_id"] == f"robodojo-pi05-seed{binding['training_seed']}" and
            policy_record(result, horizons[task], result_entry), "Unqualified physics, weights, horizon or termination")
    proof = check_trace(attempt / "motrixsim/policy-steps.jsonl", result, native)
    gates, observations = [], {}
    notes = importer_notes(attempt / "motrixsim.log")
    if result.get("joint_observation") == "measured_arm_and_committed_gripper":
        try:
            observations["rigid_reset_readback"] = rigid_reset_readback(native, result)
            if "fixed_object_frames" in result:
                observations["fixed_frame_readback"] = fixed_frame_readback(native, result)
            if "welded_inertials" in result:
                from mxf.benchmarks.robodojo.conformance import compare_mechanics
                observations["mechanics"] = compare_mechanics(native, result)
            if "articulated_objects" in result:
                from mxf.benchmarks.robodojo.conformance import compare_articulations
                observations["articulations"] = compare_articulations(native, result)
            if "native_collision_hulls" in native:
                from mxf.benchmarks.robodojo.collisions import hull_readback
                observations["native_collision_hulls"] = hull_readback(scene_directory, native, result)
            if "object_contact_surfaces" in native:
                from mxf.benchmarks.robodojo.surface_materials import sources_for_layout, verify
                surfaces, compiled = native["object_contact_surfaces"], result["object_contact_surfaces"]
                if any(s not in surfaces["shapes"] for pair in compiled["pairs"] for s in pair["source"]):
                    surfaces = sources_for_layout(scene_directory, native)
                observations["object_contact_surfaces"] = verify(surfaces, compiled)
            if "Dynamic" in native.get("layout_types", ()):
                from mxf.benchmarks.robodojo.conveyor import readback
                transport = observations["conveyor_transport"] = readback(scene_directory, attempt / "motrixsim", native, result)
                require(transport["paired_transport_matched"], "Policy layout failed the free conveyor transport comparison")
            if native.get("contact_velocity_labels"):
                observations["impact_sensor_readback"] = impact_readback(attempt / "motrixsim", native, result)
            state = policy_state_readback(attempt / "motrixsim", native, source)
            observations["state_readback"] = state
            observations["camera_readback"] = camera_readback(scene_directory, attempt / "motrixsim", native,
                result["initial_cameras"], state["first_images"])
            if "gltf_materials" in result:
                observations["material_readback"] = material_readback(native, result)
            if native.get("support_queue"):
                support = observations["support_control"] = support_control_readback(scene_directory, attempt / "motrixsim", native, result["steps"])
                stability = result.get("support_stability", {})
                require(stability.get("candidate_unstable") is False and
                        ("support_move_bank" in native or stability.get("checked") == (support["consumed_ticks"] == support["queue_ticks"])),
                        "Policy terminal omitted or contradicted the original support stability check")
            if "control_rule_trace_sha256" in native:
                observations["control_rules"] = control_rules_readback(scene_directory, native)
                require(observations["control_rules"]["source_sha256"] == sha(source / f"task/RoboDojo/tasks/{task}.py"),
                        "Control-rule comparison used a different task implementation")
        except (KeyError, OSError, ValueError) as error:
            observations["observation_error"] = str(error)
        else:
            if notes["unhandled_shaders"].get("gltf_material"):
                observations["superseded_material"] = "Original glTF object colors and textures were rendered with default materials"
            elif not observations.get("material_readback", {}).get("inherited_guides_verified"):
                observations["superseded_observation"] = "Inherited USD guide meshes were not verified in the policy cameras"
            else:
                gates.append("observation_policy")
            if result.get("robot_drive_binding") != "physx_runtime.v1":
                observations["superseded_controller"] = "USD gains preceded the PhysX runtime drive binding"
            else:
                contacts = {}
                speed = speed_readback(attempt / "motrixsim", native, result, interaction=contacts)
                observations["finger_interaction"] = contacts
                observations["joint_velocity_limits"] = speed
                if validate_velocity_stops(native, result):
                    observations["velocity_limit_binding"] = "one_sided_implicit_drives.v1"
                if (observations["mechanics"]["differences"] or observations.get("articulations", {}).get("differences")
                        or any(v["ticks_over_limit"] for v in speed.values())):
                    observations["controller_error"] = "Native mechanical properties or joint velocity limits differ"
                elif "observation_policy" in gates and observations.get("control_rules", {}).get("status") != "failed":
                    gates.append("representative_episode")
    else:
        observations["superseded_observation"] = "arm_commands_instead_of_measured_joint_positions"
    checks = []
    diff = scene_directory / "reward-differential.json"
    if diff.is_file():
        checks = differential(diff, source, task, seed, fingerprint)
        gates.append("logic_differential")
    contact = observations.get("finger_interaction", {})
    if ("representative_episode" in gates and checks and result["success"] and
            contact.get("native_fingers") and contact["named_actor_contact_arm_ticks"]):
        gates.append("interaction_controller")
    return {"task": task, "seed": seed, "layout": layout, "layout_sha256": fingerprint, "training_seed": binding["training_seed"],
            "checkpoint_sha256": binding["checkpoint_sha256"], "end_reason": result["end_reason"], **proof, "gates": gates,
            **observations, "checks": checks, "importer_notes": notes,
            "native_scene": str(scene_directory), "native_sha256": sha(scene_directory / "native.json"),
            "manifest_sha256": sha(manifest_path),
            **({"differential_sha256": sha(diff)} if checks else {})}


def validate_velocity_stops(native, result):
    from mxf.benchmarks.robodojo.conformance import VELOCITY_STOP_DAMPING
    found = False
    for side, spec in native["robots"].items():
        for i, name in enumerate(spec["joint_names"]):
            rows = result["robot_drives"][side][name].get("velocity_stops")
            if rows is None:
                return False
            cap = spec["drive_properties"]["max_velocity"][i]
            expected = [{"type": "velocity", "velocity": v, "damping": VELOCITY_STOP_DAMPING, "force_range": f}
                        for v, f in ((-cap, [0., None]), (cap, [None, 0.]))]
            require(rows == expected, f"Different solver speed stop for {side}/{name}")
            found = True
    return found


def velocity_replays(directory, verified):
    cases = [p for group in verified.values() for p in group]
    identity = ("task", "seed", "layout_sha256", "training_seed", "checkpoint_sha256")
    certified = {tuple(p[k] for k in identity) for p in cases if p.get("velocity_limit_binding") and
                 not p.get("controller_error") and p.get("joint_velocity_limits")}
    superseded = {}
    for case in cases:
        speed = case.get("joint_velocity_limits", {})
        if (case.get("velocity_limit_binding") or not any(s["ticks_over_limit"] for s in speed.values()) or
                tuple(case[k] for k in identity) not in certified):
            continue
        episode = Path(case["path"]).parent / "motrixsim"
        superseded[sha(episode / "result.json")] = case, episode
    for path in sorted(directory.glob("*/result.json")):
        replay = load(path)
        previous = superseded.get(replay["source_result_sha256"])
        if previous is None:
            continue
        case, original = previous
        native = load(Path(case["native_scene"]) / "native.json")
        require(replay["mode"] == "fixed_joint_target_replay" and replay["source_native_sha256"] == case["native_sha256"] and
                replay["source_trace_sha256"] == sha(original / "steps.json") and replay["steps"] == case["physics_ticks"] and
                all(replay[k] == native[k] for k in ("task", "seed", "layout", "layout_sha256", "dt")) and
                replay.get("source_revision", native["source_revision"]) == native["source_revision"] and
                validate_velocity_stops(native, replay), "Velocity fix replay has a different source or physical contract")
        for i, (old, new) in enumerate(zip(read_array(original / "steps.json"), read_array(path.parent / "steps.json"),
                                           strict=True), 1):
            require(old["step"] == new["step"] == i and old["joint_targets"] == new["joint_targets"],
                    "A drive target changed during the velocity fix replay")
        speeds = speed_readback(path.parent, native, replay)
        if not any(s["ticks_over_limit"] for s in speeds.values()):
            case["superseded_velocity_error"] = {"replay": str(path), "sha256": sha(path),
                "trace_sha256": sha(path.parent / "steps.json"), "original_trace_sha256": replay["source_trace_sha256"],
                "replayed_physics_ticks": replay["steps"], "joint_velocity_limits": speeds}
