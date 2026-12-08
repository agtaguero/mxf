"""Verify native/MotrixSim trace, scene, controller and scoring receipts."""

import hashlib
import json
import re

import numpy as np

from mxf.records import file_sha256 as sha


def load(path):
    return json.loads(path.read_bytes())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def finite_vector(values, width):
    a = np.asarray(values)
    require(a.shape == (width,) and a.dtype.kind in "fiu" and np.isfinite(a).all(), f"Invalid vector of width {width}")
    return a


def kitchen_controls_readback(record):
    probe = record["control_probe"]
    native = probe["native_comparison"]
    require(probe["status"] == native["status"] == "executed" and
            native["reset_sha256"] == record["reset_sha256"] == probe["reference"]["initial_state_sha256"] and
            native["xml_sha256"] == record["xml_sha256"] == probe["reference"]["xml_sha256"] and
            record["instruction"] == probe["reference"]["instruction"], "Different kitchen control initializations")
    widths = {"arm_rad": 7, "fingers_m": 2, "eef_m": 3, "base_m": 3, "torso_m": 1}
    maximum = dict.fromkeys(widths, 0.)
    actions = probe["steps"]
    require(len(actions) in (1, 2) and len(native["steps"]) == len(actions) and
            (len(actions) == 2 or actions[-1]["terminal"]), "Incomplete kitchen control pair")
    for i, (left, right) in enumerate(zip(native["steps"], actions, strict=True), 1):
        require(np.array_equal(finite_vector(left["action"], 12), finite_vector(right["action"], 12)) and
                left["physics_ticks"] == right["physics_ticks"] > 0 and right["source_post_actions"] == i and
                right["proprioception_width"] == 16 and right["success"] is right["original_success"],
                "Different kitchen action, interval or scoring call")
        require(set(left["mujoco"]) == set(right["motrixsim"]) == set(left["max_abs_difference"]) == set(widths),
                "Incomplete kitchen control measurement")
        for key, width in widths.items():
            error = float(np.abs(finite_vector(left["mujoco"][key], width) -
                                 finite_vector(right["motrixsim"][key], width)).max())
            require(error == left["max_abs_difference"][key], f"Incorrect kitchen control difference for {key}")
            maximum[key] = max(maximum[key], error)
    rule = {}
    if "same_state_rule_replay" in probe or any("native_rule_input" in step for step in native["steps"]):
        replay = probe["same_state_rule_replay"]
        require(replay["status"] == "matched" and len(replay["steps"]) == len(actions), "Incomplete original rule replay")
        for i, (observed, original) in enumerate(zip(replay["steps"], native["steps"], strict=True), 1):
            packet = original["native_rule_input"]
            require(observed["action"] == i and observed["packet_sha256"] ==
                    hashlib.sha256(json.dumps(packet, sort_keys=True).encode()).hexdigest() and
                    packet["action"] == original["action"] and observed["success"] is original["success"] and
                    observed["done"] is original["terminal"] and observed["fixture_joint_writes"] == len(original["native_fixture_joints"]),
                    "Different original kitchen replay inputs or outcomes")
        rule["matched_original_rule_actions"] = len(actions)
    if "door_boundaries" in probe:
        from mxf.benchmarks.robocasa.diagnostics.door_fixtures import verify
        rule["paired_door_boundaries"] = verify(probe["door_boundaries"])
    return {"actions": len(actions), "ticks_per_engine": sum(s["physics_ticks"] for s in actions),
            "max_abs_difference": maximum, **rule}


def digest(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


SCENE_BOUNDS = {"position_m": .0001, "rotation_entry": .0005, "moving_body_mass_kg": .0001,
                "moving_body_com_m": .0001, "moving_body_inertia_kg_m2": .0001,
                "primitive_size_m": .0001, "joint_axis": .00001, "joint_limit": .00001}


def scene_discrepancies(scene):
    issues = [name for name in ("missing", "extra_geoms", "collision_mask_mismatches") if scene[name]]
    for metric, limit in SCENE_BOUNDS.items():
        sample = scene.get(metric, {})
        if not (sample.get("count", 0) > 0 and 0 <= sample["max"] <= limit):
            issues.append(metric)
    if len(scene["cameras"]) != 3 or any(v["position_m"] > .0001 or v["rotation_entry"] > .0005 or
            v["fovy_deg"] > .001 for v in scene["cameras"].values()):
        issues.append("camera_calibration")
    return issues


def twin_gripper_response(manifest, embodiment):
    low, high = embodiment["gripper_scale"]
    command = low + .65 * (high - low)
    observed = {}
    for entry in manifest["runs"]:
        result = entry["result"]
        probe = result["short_control_probe"]
        order = probe["joint_order"]
        initial, final, targets = (finite_vector(probe[field], len(order)) for field in ("initial", "final", "drive_position"))
        fingers = {}
        for gripper in embodiment["grippers"]:
            for name, multiplier, offset in [(gripper["base"], 1., 0.), *gripper["mimic"]]:
                i = order.index(name)
                target = command * multiplier + offset
                require(abs(targets[i] - target) <= 1e-6 and
                        abs(final[i] - target) + 1e-5 < abs(initial[i] - target), f"Gripper finger did not approach its native target: {name}")
                fingers[name] = {"initial": initial[i], "target": targets[i], "final": final[i]}
        observed[result["physics_backend"]] = fingers
    return observed


def expert_contact_ids(bindings, row):
    actors, fingers = bindings["actors"], bindings["fingers"]
    raw = {frozenset(pair) for pair in row["gripper_contacts"]}
    touched = set()
    for finger, shape, owner in row["gripper_task_contacts"]:
        require(finger in fingers and owner in actors and shape in actors[owner]["shapes"] and
                frozenset((finger, shape)) in raw, "Expert contact is not bound to its physical finger and task body")
        touched.add(f"{owner}_{actors[owner]['name']}")
    return touched


def twin_trace(path, result):
    actions, forwards = 0, 0
    policy_stream = result.get("policy_stream")
    previous = policy_stream["before"]["rng"] if policy_stream else {"implementation": "threefry2x32", "key_data": [0, 0]}
    prior_forwards = policy_stream["before"]["forward_count"] if policy_stream else 0
    cameras = {name: set() for name in ("cam_high", "cam_left_wrist", "cam_right_wrist")}
    initial = None
    success = False
    physics = 0
    with path.open() as stream:
        for line in stream:
            require(not success, "Action after success")
            row = json.loads(line)
            if row["type"] == "forward":
                forwards += 1
                obs, fwd = row["observation"], row["forward"]
                require(actions == row["action_counter"] == (forwards - 1) * 50 and
                        fwd["index"] == prior_forwards + forwards and fwd["real_model_forward"] is True and
                        fwd["rng_before"] == previous and fwd["rng_after"] != previous and
                        fwd["identity_sha256"] == result["policy_identity"] and digest(fwd["observation_sha256"]) and
                        digest(fwd["actions_sha256"]), "Invalid RoboTwin policy chunk")
                previous = fwd["rng_after"]
                finite_vector(obs["state"], 14)
                if initial is None:
                    initial = obs["state"]
                require(obs["profile"] == "robotwin-aloha-agilex-joint.v1" and obs["instruction"] == result["instruction"] and
                        obs["state_order"] == ["left_arm_0:6", "left_gripper", "right_arm_0:6", "right_gripper"] and
                        obs["state_semantics"] == "native_joint_drive_targets_and_native_gripper_values" and
                        obs["joint_units"] == "radians" and obs["gripper_units"] == "native_normalized_open_fraction" and
                        set(obs["images"]) == set(cameras), "Wrong two-arm policy schema")
                for name, image in obs["images"].items():
                    require(image["shape"] == [240, 320, 3] and image["dtype"] == "uint8" and
                            image["orientation"] == "upright" and digest(image["sha256"]), f"Invalid {name} capture")
                    cameras[name].add(image["sha256"])
            else:
                actions += 1
                require(row["type"] == "action" and row["action_counter"] == actions and
                        forwards == (actions - 1) // 50 + 1 and row["physics_step"] > physics, "Invalid action cadence")
                finite_vector(row["target"], 14)
                physics, success = row["physics_step"], row["success"]
    require(actions == result["policy_action_count"] and forwards == result["policy_forwards"] and
            success is result["success"] and all(len(v) > 1 or forwards == 1 for v in cameras.values()),
            "Incomplete or stale RoboTwin trace")
    if policy_stream:
        require(previous == policy_stream["after"]["rng"] and prior_forwards + forwards == policy_stream["after"]["forward_count"],
                "Bilateral policy state differs from the recorded inference stream")
    return {"actions": actions, "forwards": forwards, "physics_ticks": physics, "initial": initial,
            "distinct_images": {k: len(v) for k, v in cameras.items()}, "trace_sha256": sha(path)}
