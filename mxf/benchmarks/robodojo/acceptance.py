"""Validate RoboDojo scene, controller and policy measurements against native recordings."""

from collections import Counter, defaultdict
import hashlib
import json

import numpy as np
from PIL import Image
import yaml

from mxf.evidence import digest, finite_vector, load, require, sha
from mxf.records import read_array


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
